"""Saving, loading and comparing with the results already stored."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from cavsim3d.solvers.frequency_domain import FrequencyDomainSolver
    from typing import Dict, List, Optional, Union
    from cavsim3d.geometry.base import BaseGeometry
from datetime import datetime
from pathlib import Path
import shutil
import numpy as np
from cavsim3d.utils.io_utils import as_saved, compute_file_hash, deep_diff, strip_keys
from cavsim3d.solvers.nedelec import hcurl_flags
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import Item
from cavsim3d.utils.views import sweep_text


def _cad_files(geometry) -> Optional[List[str]]:
    """Hashes of the CAD files a geometry is made of; None if one is gone."""
    parts = getattr(geometry, '_components', None)
    if parts:
        found = [_cad_files(entry.geometry) for entry in parts.values()]
        return None if None in found else [h for hashes in found for h in hashes]
    path = getattr(geometry, 'filepath', None)
    if not path:
        return []
    return [compute_file_hash(path)] if Path(path).is_file() else None


def _is_pec(entry: dict) -> bool:
    return 'PEC' in (entry.get('material_config') or {}).values()


def _split_record(record: List[dict]):
    """A geometry's history as ``(shape, mesh, materials)``: the operations that
    make the shape, the arguments of the last mesh and the last materials (None if
    there are none).  Materials cut out as PEC belong to the shape."""
    shape, mesh, materials = [], None, None
    for entry in strip_keys(record, {'timestamp', 'filepath', 'curve_order_reached'}):
        op = entry.get('op')
        if op == 'generate_mesh':
            mesh = entry
        elif op == 'set_materials' and not _is_pec(entry):
            materials = entry
        elif op != 'build':
            shape.append(entry)
    return shape, mesh, materials


def _same_mesh(a, b) -> bool:
    """True if two meshes have the same points, elements and region names."""
    if a is b:
        return True
    try:
        return (a.ne == b.ne and a.nv == b.nv
                and a.GetMaterials() == b.GetMaterials()
                and a.GetBoundaries() == b.GetBoundaries()
                and a.GetCurveOrder() == b.GetCurveOrder()
                and np.array_equal(a.ngmesh.Coordinates(), b.ngmesh.Coordinates()))
    except AttributeError:
        return False


class StoredResultsMixin:
    """Saving, loading and comparing with the results already stored."""

    # === Frequency domain solve ===

    # ------------------------------------------------------------------
    # solve() helpers: config comparison, rerun protection, mesh/order prep
    # ------------------------------------------------------------------

    def _compare_loaded_config(self, fmin, fmax, nsamples,
                               order, nportmodes, nedelec=None) -> List[str]:
        """Compare the requested solve against the loaded (saved) config.

        Returns a list of human-readable differences (frequency range, solver
        settings, geometry history, geometry source-file hashes) and warns if
        any are found — existing results may be invalid for the new request.
        """
        loaded = self._loaded_config or {}
        diffs: List[str] = []
        # Frequencies (only if they were previously solved)
        if loaded.get('fmin') is not None:
            if not np.isclose(fmin, loaded['fmin']):
                diffs.append(f"fmin: {loaded['fmin']} -> {fmin}")
            if not np.isclose(fmax, loaded['fmax']):
                diffs.append(f"fmax: {loaded['fmax']} -> {fmax}")
            if nsamples != loaded['nsamples']:
                diffs.append(f"nsamples: {loaded['nsamples']} -> {nsamples}")

        # Solver settings
        if order is not None and order != loaded.get('order'):
            diffs.append(f"order: {loaded.get('order')} -> {order}")
        if nedelec is not None and nedelec != loaded.get('nedelec', 'second'):
            diffs.append(f"nedelec: {loaded.get('nedelec', 'second')} -> {nedelec}")
        # The request as given (int or per-port dict); n_modes_per_port is only
        # its maximum, so a per-port request never equals it.
        spec = loaded.get('nportmodes_spec')
        if spec is None:
            spec = loaded.get('n_modes_per_port')
        if nportmodes is not None and as_saved(nportmodes) != as_saved(spec):
            diffs.append(f"nportmodes: {spec} -> {nportmodes}")

        diffs += self._geometry_diffs()
        before = _split_record(loaded.get('geometry_history') or [])[2]
        now = _split_record(self._geometry_record())[2]
        if self.geometry is not None and before != now:
            diffs.append("materials changed")
        return diffs

    def _compare_current_sweep(self, fmin, fmax, nsamples,
                               order=None, nportmodes=None, nedelec=None) -> List[str]:
        """Differences between a requested sweep and the one held in memory.

        Covers a second ``solve()`` in the same session (no saved config to
        compare against), which previously returned the old band silently.
        """
        f = self.frequencies
        if f is None or len(f) == 0:
            return []
        diffs = []
        if not np.isclose(fmin, f[0] / 1e9):
            diffs.append(f"fmin: {f[0] / 1e9} -> {fmin}")
        if not np.isclose(fmax, f[-1] / 1e9):
            diffs.append(f"fmax: {f[-1] / 1e9} -> {fmax}")
        if int(nsamples) != len(f):
            diffs.append(f"nsamples: {len(f)} -> {nsamples}")
        if order is not None and order != self.order:
            diffs.append(f"order: {self.order} -> {order}")
        if nedelec is not None and nedelec != self.nedelec:
            diffs.append(f"nedelec: {self.nedelec} -> {nedelec}")
        spec = (self._nportmodes_spec if self._nportmodes_spec is not None
                else self._n_modes_per_port)
        if nportmodes is not None and as_saved(nportmodes) != as_saved(spec):
            diffs.append(f"nportmodes: {spec} -> {nportmodes}")
        diffs += self._geometry_diffs()
        solved = getattr(self, '_solved_signature', None)
        if solved is not None and solved != self._material_signature():
            diffs.append("materials changed")
        return diffs

    # ------------------------------------------------------------------
    # Which geometry the mesh and the results belong to
    # ------------------------------------------------------------------

    def _geometry_record(self) -> List[dict]:
        """The history of the current geometry, as it is saved."""
        history = getattr(self.geometry, '_history', None)
        return as_saved(history) if isinstance(history, list) else []

    def _note_geometry(self, keep_mesh: bool = False) -> None:
        """Remember the current geometry as the one the solver's mesh belongs to.

        ``keep_mesh``: the mesh is still the earlier one, so its arguments stay
        in the record if this geometry was not meshed itself.
        """
        record = self._geometry_record()
        if keep_mesh and _split_record(record)[1] is None:
            record += [e for e in self._mesh_record or [] if e.get('op') == 'generate_mesh'][-1:]
        self._mesh_record = record
        self._mesh_files = _cad_files(self.geometry)
        self._seen = (self.geometry, getattr(self.geometry, 'mesh', None))

    def _geometry_replaced(self) -> bool:
        """True if the geometry or its mesh is another object than when last compared."""
        geo = self.geometry
        return geo is not None and self._mesh_record is not None and (
            geo is not self._seen[0] or getattr(geo, 'mesh', None) is not self._seen[1])

    def _geometry_diffs(self) -> List[str]:
        """What differs between the geometry and the one the mesh and results belong to.

        Compares how the two were made, their CAD files and, where that does not
        settle it (a class of the user's own, a shape changed by hand), their
        meshes.  Materials are compared separately: they do not need a new mesh.
        """
        geo = self.geometry
        if geo is None or self._mesh_record is None:
            return []
        shape, mesh, _ = _split_record(self._geometry_record())
        old_shape, old_mesh, _ = _split_record(self._mesh_record)
        if mesh is None and getattr(geo, 'mesh_on_demand', False) is True:
            # not meshed yet: the solver would mesh it with these
            mesh = as_saved({'op': 'generate_mesh', **geo._mesh_params,
                             **self._beam_mesh_kwargs()})
            mesh = {k: v for k, v in mesh.items() if v is not None}
        diffs = deep_diff(old_shape, shape, path="history")
        if mesh is not None and mesh != old_mesh:
            diffs += deep_diff(old_mesh or {}, mesh, path="mesh")
        if not diffs and self._geometry_replaced():
            files = _cad_files(geo)
            if None not in (files, self._mesh_files) and files != self._mesh_files:
                diffs.append("the CAD file is another one")
            own_mesh = getattr(geo, 'mesh', None)
            replayed = (self._loaded_config is not None
                        and type(geo).__module__.startswith('cavsim3d.'))
            if (not diffs and not replayed and None not in (own_mesh, self._mesh)
                    and not _same_mesh(own_mesh, self._mesh)):
                diffs.append("its mesh is another one")
            if not diffs:
                self._seen = (geo, own_mesh)
        return ["geometry changed:"] + [f"  {d}" for d in diffs] if diffs else []

    @staticmethod
    def _diff_items(diffs: List[str]) -> List[Item]:
        """The differences of a request as the lines of a message."""
        items: List[Item] = []
        for diff in diffs:
            if diff.startswith(' ') and items:
                items[-1].children.append(Item(diff.strip()))
            else:
                key, _, change = diff.rstrip(':').partition(': ')
                items.append(Item(key, change))
        return items

    def _has_valid_results(self) -> bool:
        """True if this solver already holds usable sweep results."""
        has_results = (
            (self._S_matrix is not None and self._Z_matrix is not None)
            or bool(self._S_per_domain)
            or self._Z_global_coupled is not None
            or self._foms_cache is not None
            or self._fom_cache is not None
        )
        # Results are only usable if frequencies are also present.
        if has_results and (self.frequencies is None or len(self.frequencies) == 0):
            has_results = False
        return has_results

    def _cached_results_or_none(self, diffs, compute_s_params,
                                per_domain, global_method) -> Optional[Dict]:
        """Rerun protection: return existing results instead of recomputing.

        Called only when ``rerun=False``.  Returns the cached results dict if
        valid results exist (warning if the config changed since they were
        made), or ``None`` to proceed with the compute.
        """
        if self._has_valid_results():
            if diffs:
                pr.warning("The stored results do not match this request",
                           context=self._subject(), items=self._diff_items(diffs),
                           note="They are returned as they are, because of `rerun=False`.",
                           hint="Leave `rerun` out to solve again.")
            else:
                live.line('Frequency domain', self._subject(),
                          f"stored results, {sweep_text(self.frequencies)}",
                          "rerun=True solves again")
            return self._build_results_dict(compute_s_params, per_domain,
                                            global_method)
        return None

    # =========================================================================
    # Persistence
    # =========================================================================

    def _persist(self) -> None:
        """Save after a stage, through the owning project when there is one.

        Saving only ``fds/`` left ``project.json``, the geometry and the mesh
        unwritten, so reopening the project found nothing to load.
        """
        if self._stale_on_disk and self._project_path is not None:
            # the saved results belong to an earlier geometry
            for name in ('fom', 'foms'):
                shutil.rmtree(Path(self._project_path) / 'fds' / name, ignore_errors=True)
            self._stale_on_disk = False
        if self._project_ref is not None:
            self._project_ref.save()
        elif self._project_path is not None:
            self.save()

    def save(self, path: Optional[Union[str, Path]] = None, project_name: Optional[str] = None,
             base_dir: Optional[Union[str, Path]] = None):
        """
        Save the solver state to disk.

        Parameters
        ----------
        path : Path, optional
            Specific directory to save to. If provided, overrides project_name/base_dir.
            Usually this is managed by EMProject.
        project_name : str, optional
            Name of the project.
        base_dir : str or Path, optional
            Base directory for simulations.
        """
        from cavsim3d.core.persistence import ProjectManager
        import json

        # Netlist mode: the module solver holds no global matrices/port modes
        # of its own — per-component state lives under fds/foms/<name>/ (or is
        # linked).  Only the solve config belongs at the module level.
        if self._netlist_foms is not None:
            fds_path = Path(path) if path else (Path(self._project_path) / "fds"
                                                if self._project_path else None)
            if fds_path is not None:
                from cavsim3d.solvers import netlist_persistence as npz
                fds_path.mkdir(parents=True, exist_ok=True)
                cfg = getattr(self._netlist_foms, '_config', {}) or {}
                with open(fds_path / "config.json", "w") as f:
                    json.dump(npz.as_saved(cfg), f, indent=2)
            return fds_path

        if path:
            fds_path = Path(path)
            fds_path.mkdir(parents=True, exist_ok=True)
            # Try to infer project_root as parent if it looks like a subfolder
            if fds_path.name == 'fds':
                project_path = fds_path.parent
            else:
                project_path = fds_path
            project_name = project_name or getattr(self, '_project_name', project_path.name)
        elif getattr(self, '_project_path', None):
            # If we are part of a project, save to 'fds' subfolder of the project root
            project_path = Path(self._project_path)
            fds_path = project_path / 'fds'
            fds_path.mkdir(parents=True, exist_ok=True)
            project_name = project_name or getattr(self, '_project_name', project_path.name)
        else:
            project_name = project_name or getattr(self, '_project_name', None) or "untitled"
            pm = ProjectManager(base_dir or "simulations")
            project_path = pm.prepare_project(project_name)
            fds_path = project_path / 'fds'
            fds_path.mkdir(parents=True, exist_ok=True)

        self._project_name = project_name
        self._project_path = project_path

        # 1. Config / metadata
        config = {
            "project_name": self._project_name,
            "fmin": self.frequencies[0] / 1e9 if self.frequencies is not None else None,
            "fmax": self.frequencies[-1] / 1e9 if self.frequencies is not None else None,
            "nsamples": len(self.frequencies) if self.frequencies is not None else None,
            "order": self.order,
            "nedelec": self.nedelec,
            "bc": self.bc,
            # the walls named by the geometry; null if they were given instead
            "geometry_bc": self._geometry_bc,
            "use_wave_impedance": self.use_wave_impedance,
            "is_compound": self.is_compound,
            "n_domains": self.n_domains,
            "domains": self.domains,
            "n_ports": len(self._ports),
            "ports": self._ports,
            "external_ports": self._external_ports,
            "internal_ports": self._internal_ports,
            "lossy": bool(self.C_global is not None or self.D_global is not None
                          or self.C or self.D),
            "n_modes_per_port": self._n_modes_per_port,
            # full per-port spec (int | list | dict) -- the scalar above is
            # only its maximum
            "nportmodes_spec": self._nportmodes_spec,
            "port_mode_order": self._port_mode_order,
            "z_reference": getattr(self, '_z_reference', self.Z_REFERENCE_VERSION),
            "global_matrices_assembled": self._global_matrices_assembled,
            "per_domain_matrices_assembled": self._per_domain_matrices_assembled,
            "current_global_method": self._current_global_method,
            "has_results": bool(
                self._Z_global_coupled is not None
                or self._Z_per_domain
                or self._fom_cache is not None
                or self._resonant_mode_cache
            ),
            "solver_history": self._solver_history,
            # the geometry the mesh and the results belong to: not the current one
            # if that changed since
            "geometry_history": (self._mesh_record if self._mesh_record is not None
                                 else self._geometry_record()),
            "geometry_files": self._mesh_files,
            # the beam definition the stored beam results belong to
            "beam": ({"fingerprint": self._beam_fingerprint,
                      "setup": next(iter(self._beam_tilde.values())).get('setup')}
                     if self._beam_tilde else None),
            "timestamp": datetime.now().isoformat(),
        }

        ProjectManager.save_json(fds_path, config, filename="config.json")

        # 2. Port modes - save via PortEigenmodeSolver (includes all port data).
        # A port solver whose modes are not computed yet is not saved (it would
        # be read back as ports without modes); a stale file is removed.
        port_file = fds_path / "port_modes" / "port_modes.pkl"
        ps = getattr(self, 'port_solver', None)
        if ps is not None and ps.port_modes and all(ps.port_modes.values()):
            port_file.parent.mkdir(parents=True, exist_ok=True)
            # Use the new save method that extracts raw numpy data
            ps.save_to_file(port_file)
        elif port_file.exists():
            port_file.unlink()

        # Beam: the electrostatic port solutions Phi_reg (own file: the port
        # modes do not depend on the beam)
        beam_file = fds_path / "port_modes" / "beam_port_fields.pkl"
        if self._beam_systems:
            import pickle
            from cavsim3d.solvers.beam import port_fields
            beam_file.parent.mkdir(parents=True, exist_ok=True)
            with open(beam_file, "wb") as fh:
                pickle.dump({"fingerprint": self._beam_fingerprint,
                             "systems": {k: port_fields(b)
                                         for k, b in self._beam_systems.items()}}, fh)
        elif not self._beam_tilde and beam_file.exists():
            beam_file.unlink()

        # 3. FOMs & ROMs (Hierarchical Persistence)
        if self._fom_cache is not None or self._Z_global_coupled is not None:
            fom_path = fds_path / "fom"
            self.fom.save(fom_path)

            # Nested ROM for global FOM
            if hasattr(self._fom_cache, '_rom_cache') and self._fom_cache._rom_cache is not None:
                self._fom_cache._rom_cache.save(fom_path / "rom")

        if self.is_compound and (self._foms_cache is not None or self._Z_per_domain):
            foms_path = fds_path / "foms"
            self.foms.save(foms_path)

            # Nested ROMs for per-domain FOMs
            if hasattr(self._foms_cache, '_roms_cache') and self._foms_cache._roms_cache is not None:
                self._foms_cache._roms_cache.save(foms_path / "roms")

        # 3. Save eigenmodes
        self.save_eigenmodes()

        pr.debug(f"solver saved to {fds_path}")
        return fds_path

    @classmethod
    def load_from_path(cls,
                       path: Union[str, Path],
                       geometry: Optional[BaseGeometry] = None,
                       mesh=None,
                       order: int = 3,
                       bc: Optional[str] = None) -> 'FrequencyDomainSolver':
        """
        Load a solver state from a specific directory.
        
        Parameters
        ----------
        path : Path
            The directory containing the fds/ folder or solver results.
        geometry : BaseGeometry, optional
            The geometry associated with this solver. If None, we expect 
            the mesh to be available in the parent directory or provided via geometry.
        bc : str, optional
            The conducting walls given to the project. Without it they follow the
            geometry when that is changed.
        """
        import json
        from pathlib import Path

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Solver path {path} does not exist.")
            
        with open(path / "config.json", "r") as f:
            config = json.load(f)

        # If geometry is not provided, we might have limited functionality 
        # but we can still load results and matrices.
        fds = cls(
            geometry=geometry,
            order=config.get("order", 3),
            bc=config.get("bc") or '',
            use_wave_impedance=config.get("use_wave_impedance", True),
            nedelec=config.get("nedelec", "second"),
        )
        
        # Load matrices, snapshots, etc. from 'path'
        fds.mesh = mesh  # Set mesh before loading internals
        lost = (sorted(set(config.get("internal_ports") or []) & set(fds._external_ports))
                if mesh is not None else [])
        if lost:
            # saved when a port over several solids lying side by side counted as internal
            pr.warning(f"The saved results leave out {pr.listed(lost)}",
                       context=fds._subject(),
                       note="They were saved by an older version, which took a port over "
                            "several solids for one between two domains. They are not used.",
                       hint="Call `proj.fds.solve(...)` again.")
            fds._stale_on_disk = True
        else:
            fds._load_internal(path, config)
        if bc is None:
            fds._geometry_bc = config.get("geometry_bc", fds.bc)
        fds._mesh_record = config.get("geometry_history") or []
        fds._mesh_files = config.get("geometry_files")
        fds._seen = (None, None)

        # Restore log path if log file exists on disk
        log_file = path / "solve.log"
        if log_file.exists():
            fds._log_path = str(log_file)

        return fds

    def _load_internal(self, path: Path, config: dict):
        """Internal helper to load solver state from a directory."""
        import h5py
        from cavsim3d.core.persistence import H5Serializer
        self._loaded_config = config

        # Restore state flags and topology
        self.is_compound = config.get("is_compound", self.is_compound)
        self.domains = config.get("domains", self.domains)
        self.n_domains = config.get("n_domains", len(self.domains))
        self._ports = config.get("ports", self._ports)
        self._external_ports = config.get("external_ports", self._external_ports)
        self._internal_ports = config.get("internal_ports", self._internal_ports)
        
        self._n_modes_per_port = config.get("n_modes_per_port", self._n_modes_per_port)
        self._nportmodes_spec = config.get("nportmodes_spec", self._nportmodes_spec)
        if config.get("lossy"):
            # lossy results are complex -> rebuild the per-domain spaces complex
            self._reconstruct_fes()
        _pmo = config.get("port_mode_order")
        if _pmo is not None:
            # JSON round-trips tuples as lists; restore (port_name, mode_idx).
            self._port_mode_order = [(str(p), int(m)) for p, m in _pmo]
        self._global_matrices_assembled = config.get("global_matrices_assembled", False)
        self._per_domain_matrices_assembled = config.get("per_domain_matrices_assembled", False)
        self._current_global_method = config.get("current_global_method", None)
        self._beam_fingerprint = (config.get("beam") or {}).get("fingerprint")
        
        # Robustly reconstitute frequencies from metadata right away
        f_min, f_max, n_samp = config.get("fmin"), config.get("fmax"), config.get("nsamples")
        if f_min is not None and f_max is not None and n_samp is not None:
            self.frequencies = np.linspace(f_min, f_max, n_samp) * 1e9
            
        # Determine the target result folder (fom or foms) INSIDE the fds directory
        fom_root_single = path / "fom"
        fom_root_compound = path / "foms"

        # 1. Result caches (Mirroring the hierarchy)
        # Load per-domain results for compound systems
        if fom_root_compound.exists() and self.is_compound:
            from cavsim3d.solvers.results import FOMCollection
            try:
                # FOMCollection.load handles matrix loading into self (the _fds_ref)
                self._foms_cache = FOMCollection.load(fom_root_compound, _fds_ref=self)
                if self._foms_cache:
                    self.frequencies = self._foms_cache.frequencies
                
                # Nested ROMs inside foms/roms
                roms_path = fom_root_compound / "roms"
                if roms_path.exists():
                    from cavsim3d.rom.reduction import ModelOrderReduction
                    from cavsim3d.solvers.results import ROMCollection
                    mor_loaded = ModelOrderReduction.load(roms_path, solver=self)
                    self._foms_cache._roms_cache = ROMCollection(_fds_ref=self, _mor_ref=mor_loaded)
            except Exception as e:
                pr.warning("Could not load the results of the domains",
                           context=str(fom_root_compound), exc=e)
                
        # Load global 'fom' results (exists for single structures AND compound structures with global solve)
        if fom_root_single.exists():
            from cavsim3d.solvers.results import FOMResult
            try:
                # FOMResult.load handles matrix loading into self (the _solver_ref)
                self._fom_cache = FOMResult.load(fom_root_single, _solver_ref=self)
                if self._fom_cache:
                    if self.frequencies is None:
                        self.frequencies = self._fom_cache.frequencies
                self._Z_global_coupled = self._fom_cache._Z_matrix
                self._S_global_coupled = self._fom_cache._S_matrix
                # The reported global result IS the coupled one (as after a
                # solve), so a reopened project's solve() returns S and Z too.
                if self._Z_matrix is None:
                    self._Z_matrix = self._Z_global_coupled
                if self._S_matrix is None:
                    self._S_matrix = self._S_global_coupled

                # Nested ROM inside fom/rom
                rom_path = fom_root_single / "rom"
                if rom_path.exists():
                    from cavsim3d.rom.reduction import ModelOrderReduction
                    self._fom_cache._rom_cache = ModelOrderReduction.load(rom_path, solver=self)
            except Exception as e:
                pr.warning("Could not load the full-order results",
                           context=str(fom_root_single), exc=e)

        # ------------------------------------------------------------------
        # 2. Port modes
        # ------------------------------------------------------------------
        port_dir = path / "port_modes"
        if port_dir.exists() and self.mesh is not None:
            pm_file = port_dir / "port_modes.pkl"

            try:
                if pm_file.exists():
                    # Import the PortEigenmodeSolver class
                    from cavsim3d.solvers.ports import PortEigenmodeSolver

                    # Ensure we have fes_global
                    if self._fes_global is None:
                        from ngsolve import HCurl
                        self._fes_global = HCurl(self.mesh, order=self.order, dirichlet=self.bc,
                                                 **hcurl_flags(self.nedelec))

                    # Load using the new method that reconstructs NGSolve objects
                    self.port_solver = PortEigenmodeSolver.load_from_file(
                        pm_file,
                        mesh=self.mesh,
                        fes_full=self._fes_global
                    )

                    # Projects saved before port media were persisted
                    if not self.port_solver.port_media_eps:
                        self._attach_port_media(self.port_solver)

                    # Set convenience references
                    self.port_modes = self.port_solver.port_modes
                    self.port_basis = self.port_solver.port_basis

                    # The saved ROMs were loaded (step 1) before the port
                    # modes existed: hand them the restored modes.
                    roms = [getattr(self._fom_cache, '_rom_cache', None),
                            getattr(getattr(self._foms_cache, '_roms_cache', None),
                                    '_mor_ref', None)]
                    for rom in roms:
                        if rom is not None and getattr(rom, 'port_modes', None) is None:
                            rom.port_modes = self.port_modes
            except Exception as e:
                # NgException (vector size mismatch) or other pickle errors
                pr.warning("Could not load the port modes", context=str(port_dir), exc=e,
                           note="The next solve computes them again.")
                self.port_solver = None
                self.port_modes = None
                self.port_basis = None
        
        elif port_dir.exists() and self.mesh is None:
            pr.warning("The saved port modes were not loaded: there is no mesh for them",
                       context=str(port_dir))

        # Results saved under an older reference-impedance convention
        self._z_reference = config.get("z_reference", 1)
        if self._z_reference < self.Z_REFERENCE_VERSION and self.port_solver is not None:
            self._upgrade_saved_reference()

        # 3. Load eigenmodes
        self.load_eigenmodes()

        # ------------------------------------------------------------------
        # 3. Snapshots (Legacy and Per-Domain)
        # ------------------------------------------------------------------
        # Legacy aggregated snapshots
        snap_path = path / "snapshots.h5"
        if snap_path.exists():
            with h5py.File(snap_path, "r") as fh:
                if "snapshots" in fh:
                    for key in fh["snapshots"]:
                        self.snapshots[key] = H5Serializer.load_dataset(fh[f"snapshots/{key}"])
        
        # Per-domain snapshots (loaded via FOMCollection.load/FOMResult.load usually,
        # but we ensure they are covered here if missed or for direct access)
        for domain in self.domains:
            d_snap_path = path / f"snapshots_{domain}.h5"
            if d_snap_path.exists():
                with h5py.File(d_snap_path, "r") as fh:
                    if "field_snapshots" in fh:
                        self.snapshots[domain] = H5Serializer.load_dataset(fh["field_snapshots"])


        pr.debug(f"solver loaded from {path}")

    def _clear_results(self) -> None:
        """Clear previous solve results."""
        self._Z_per_domain = {}
        self._S_per_domain = {}
        self._Z_global_coupled = None
        self._S_global_coupled = None
        # The base-class matrices back .fom and the S computation; a stale
        # global Z would otherwise survive a per-domain-only re-solve.
        self._Z_matrix = None
        self._S_matrix = None
        self._invalidate_cache()
        self._z_reference = self.Z_REFERENCE_VERSION
        self._current_global_method = None
        self.snapshots = {}
        self._residuals = {}
        # Invalidate result-object caches
        self._fom_cache = None
        self._foms_cache = None
        # Clear resonant modes
        self._resonant_mode_cache = {}
        # Beam outputs belong to the port results they were solved with
        self._clear_beam_results()
