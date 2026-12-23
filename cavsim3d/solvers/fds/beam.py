"""The beam in the full-order solve: its setup, its columns and the generalised matrices."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, List, Optional
import time
from pathlib import Path
import numpy as np
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import listed, plural


class BeamMixin:
    """The beam in the full-order solve: its setup, its columns and the generalised matrices."""

    @property
    def beam_setup(self):
        """The beams of the next solve, a :class:`~cavsim3d.solvers.beam.BeamSetup`
        with at least one beam, or None.

        A project's beams (``proj.add_beam``) are read from the project; a
        solver without a project uses the setup assigned here.
        """
        ref = getattr(self, '_project_ref', None)
        setup = (getattr(ref, 'beam_setup', None) if ref is not None
                 else getattr(self, '_beam_setup', None))
        return setup if setup else None

    @beam_setup.setter
    def beam_setup(self, setup) -> None:
        self._beam_setup = setup

    #: curve order below which a beam on curved walls is warned about
    BEAM_MIN_CURVE_ORDER = 4

    def _beam_mesh_kwargs(self) -> Dict:
        """``generate_mesh`` arguments for a mesh made by the solver: curve
        order 4 while a beam is defined."""
        if self.beam_setup is None:
            return {}
        from cavsim3d.solvers.beam import BEAM_CURVE_ORDER
        return {'curve_order': BEAM_CURVE_ORDER}

    def _warn_beam_curving(self) -> None:
        """Warn (once per mesh) if a beam is solved on curved walls that the mesh
        follows only to curve order < 4.

        E_free is large and nearly normal to the walls of a pipe around the
        beam; the facets of a curved mesh tilt it into a tangential datum of
        their own, which the beam impedance is sensitive to (a few per cent
        at curve order 2-3, below 0.1 % at 4 in the convergence study).
        """
        if getattr(self, '_beam_curving_checked', None) is self._mesh:
            return
        self._beam_curving_checked = self._mesh
        order = getattr(self.geometry, 'curve_order', None)
        if order is None or order >= self.BEAM_MIN_CURVE_ORDER:
            return
        try:
            curved = bool(np.any(self._mesh.ngmesh.Elements2D().NumPy()['curved']))
        except Exception:
            return
        if not curved:
            return
        asked = getattr(self.geometry, 'curve_order_requested', None)
        if asked is not None and asked >= self.BEAM_MIN_CURVE_ORDER:
            advice = (f"Curving to order {asked} failed on the edges of this CAD model; a "
                      "healed or simplified model may curve further.")
        else:
            advice = f"Mesh with `generate_mesh(curve_order={self.BEAM_MIN_CURVE_ORDER})`."
        pr.warning(
            f"The beam runs past curved walls that the mesh follows only to order {order}",
            context=self._subject(),
            note="The beam impedance is sensitive to the facets of the walls: errors of a "
                 "few per cent.", hint=advice)

    def _beam_affine(self, beam) -> None:
        """Beam data for reduced models (docs/theory/beam_reduction.md §12.4):
        the phase integrals at the interpolation frequencies of the sweep's band.
        Only a sweep that keeps its field snapshots can be reduced."""
        t0 = time.time()
        beam.affine = beam.affine_data(self.frequencies)
        pr.info(f"beam data for reduced models: {len(beam.affine['nodes'])} interpolation "
                f"frequencies · {live.format_duration(time.time() - t0)}")

    def _make_beam_system(self, key: str, fes, B: np.ndarray, excitation_keys,
                          region_materials: Optional[List[str]] = None):
        """Beam data of one system (None without a beam).  ``excitation_keys``
        is the system's ``(index, port, mode)`` list, the columns of ``B``."""
        setup = self.beam_setup
        if setup is None:
            return None
        from cavsim3d.solvers.beam import BeamSystem
        columns: Dict[str, List[int]] = {}
        for col, (_pm, port, _m) in enumerate(excitation_keys):
            columns.setdefault(port, []).append(col)
        materials = {m: self._material_props(m) for m in set(self.mesh.GetMaterials())}
        self._warn_beam_curving()
        t0 = time.time()
        system = BeamSystem(self, key, fes, B, columns, setup, materials, region_materials)
        crossed = [f.port for f in system.faces if any(f.crossed)]
        pr.info(f"{plural(system.n_sources, 'beam')} on {plural(system.n_paths, 'path')}, "
                f"crossing {listed(crossed) or 'no port face'} · "
                f"{live.format_duration(time.time() - t0)}")
        self._beam_systems[key] = system
        return system

    def _port_snapshots_available(self, systems: List[str]) -> bool:
        """True if each of these solved systems kept its port solutions (h_Z needs them)."""
        return all(
            self.snapshots.get(k) is not None
            and np.shape(self.snapshots[k])[1] == len(self.frequencies) * self._n_port_modes_of(k)
            for k in systems)

    def _beam_snapshots_available(self, per_domain: bool) -> bool:
        """True if the field solutions of the beam were kept, in memory or in the project."""
        from cavsim3d.solvers.beam import snapshot_file
        from cavsim3d.solvers.results import _safe_filename
        folder = self._project_path and (
            Path(self._project_path) / 'fds' / ('foms' if per_domain else 'fom'))
        return all((self._beam_raw.get(k) or {}).get('snapshots') is not None
                   or (folder and snapshot_file(folder, _safe_filename(k)).is_file())
                   for k in self._systems(per_domain))

    def _n_port_modes_of(self, key: str) -> int:
        if key == 'global':
            return 0 if self._Z_matrix is None else int(self._Z_matrix.shape[1])
        return len(self._domain_port_mode_order(key))

    def _solve_beam_only(self, per_domain: bool, store_snapshots: bool, solver_type: str,
                         iter_opts: Dict, compute_s_params: bool,
                         persist: bool = True) -> Optional[Dict]:
        """Add the beam columns to stored port results, of the domains (``per_domain``)
        or of the whole model.

        A(w) is assembled and factorised (or preconditioned) again per
        sample for the beam's right-hand sides; h_Z comes from the stored port
        solutions.  The port results themselves are not touched.
        ``persist=False`` (an imported part, opened read-only): only compute;
        the caller saves the beam results where they belong.
        """
        self._sync_and_validate_mesh()
        self._drop_beam_columns(per_domain)
        if per_domain:
            self._solve_per_domain(store_snapshots, solver_type=solver_type,
                                   iter_opts=iter_opts, beam_only=True)
        else:
            self._solve_global_coupled(store_snapshots, solver_type=solver_type,
                                       iter_opts=iter_opts, beam_only=True)
        self._compute_beam_tilde(per_domain, compute_s_params)
        if not persist:
            return None
        # the result objects in memory get the beam (their ROMs stay)
        if self._fom_cache is not None:
            self._fom_cache._beam = self._beam_tilde.get(self._fom_cache.domain)
        if self._foms_cache is not None:
            for fom in self._foms_cache:
                fom._beam = self._beam_tilde.get(fom.domain)
        self._persist()
        if getattr(self, '_checkpoint_dir', None) is None:
            from cavsim3d.solvers.sweep_checkpoint import clear_checkpoints
            clear_checkpoints(self._checkpoint_root())
        return self._build_results_dict(compute_s_params, per_domain,
                                        None if per_domain else 'coupled')

    def _clear_beam_results(self, per_domain: Optional[bool] = None) -> None:
        """Drop the beam outputs of the domains (True), of the whole model (False) or of
        both (None): in memory; save() removes their files."""
        if per_domain is None:
            self._beam_raw, self._beam_systems, self._beam_tilde = {}, {}, {}
        else:
            for store in (self._beam_raw, self._beam_systems, self._beam_tilde):
                for key in self._systems(per_domain):
                    store.pop(key, None)
        if not self._beam_tilde:
            self._beam_fingerprint = None

    def _drop_beam_columns(self, per_domain: Optional[bool] = None) -> None:
        """Drop the beam outputs of stored results (as :meth:`_clear_beam_results`), also
        from the result objects in memory; the port results stay."""
        self._drop_reduced_beam(per_domain)
        self._clear_beam_results(per_domain)
        if per_domain is not True and self._fom_cache is not None:
            self._fom_cache._beam = None
        if per_domain is not False and self._foms_cache is not None:
            for fom in self._foms_cache:
                fom._beam = None
            joined = getattr(self._foms_cache, '_concat_cache', None)
            if joined is not None and getattr(joined, '_scattering_join', False):
                # joined through the parts' S~_CSC: meaningless without the beam
                self._foms_cache._concat_cache = None
                if self._project_path:
                    import shutil
                    shutil.rmtree(Path(self._project_path) / "fds" / "foms" / "concat",
                                  ignore_errors=True)

    def _drop_reduced_beam(self, per_domain: Optional[bool] = None) -> None:
        """Drop the columns of an earlier beam from the reduced models of these results.
        What they say about the ports does not depend on the beam and stays."""
        from cavsim3d.solvers.beam import BeamSetup
        now = self.beam_setup.fingerprint() if self.beam_setup is not None else None

        def of_earlier_beam(rom) -> bool:
            return any(BeamSetup.from_dict(rb.setup).fingerprint() != now
                       for rb in getattr(rom, '_reduced_beam', {}).values())

        reduce = []
        rom = getattr(self._fom_cache, '_rom_cache', None)
        if per_domain is not True and rom is not None and of_earlier_beam(rom):
            rom._drop_beam()
            reduce.append(f"{self._typed()}.fom.reduce(tol=1e-6)")
        roms = getattr(self._foms_cache, '_roms_cache', None)
        mor = getattr(roms, '_mor_ref', None)
        if per_domain is not False and mor is not None and of_earlier_beam(mor):
            mor._drop_beam()
            roms._concat_cache = mor._concatenated = None
            if self._project_path:
                import shutil
                shutil.rmtree(Path(self._project_path) / "fds" / "foms" / "roms" / "concat",
                              ignore_errors=True)
            reduce.append(f"{self._typed()}.foms.reduce(tol=1e-6)")
        if reduce:
            pr.notice("The reduced model no longer has the beam", context=self._subject(),
                      note="It was reduced with an earlier beam. Its port results stay.",
                      hint="Run " + " and ".join(f"`{r}`" for r in reduce) +
                           (" to add the present one." if now else " for one without a beam."))

    def _beam_diffs(self, per_domain: bool, fields: bool) -> List[str]:
        """Why the stored beam results do not answer the request (empty: they do), which
        is for the domains (``per_domain``) or for the whole model.

        A beam added, changed or removed since the results were solved, or its field
        solutions missing if they are asked for (``fields``); the port results
        themselves are unaffected by the beam.
        """
        setup = self.beam_setup
        if setup is None:
            if self._beam_fingerprint is not None or self._beam_tilde:
                pr.info("the beam was removed: its results are dropped, the port results stay")
                self._drop_beam_columns()
                self._persist()          # removes the beam files
            return []
        if not self._holds(per_domain):
            return []
        if not all(k in self._beam_tilde for k in self._systems(per_domain)):
            return ["a beam was added"]
        if self._beam_fingerprint != setup.fingerprint():
            return ["the beam definition changed"]
        if fields and not self._beam_snapshots_available(per_domain):
            return ["the field solutions of the beam were not kept"]
        return []

    def _port_join_records(self, ports: List[str]):
        """``(positions, fingerprints)`` of ``ports``: what joining this model to
        another through them needs (the faces' centres and outward normals, and
        the identity of each mode), as JSON-able dicts."""
        from cavsim3d.rom.reduction import _port_geometry_record, _port_impedance_record
        ps = self.port_solver
        if ps is None or not ports:
            return None, None
        try:
            positions = _port_geometry_record(ps, ports)
            _imp, fingerprints = _port_impedance_record(ps, ports)
        except Exception:
            return None, None
        return positions or None, fingerprints or None

    def _compute_beam_tilde(self, per_domain: bool, compute_s_params: bool) -> None:
        """Generalised matrices of the domains (``per_domain``) or of the whole model,
        solved with a beam.

        Assembles Z~ = [[Z, k_Z], [h_Z, z_oc]] in the normalisation of the
        reported Z and converts it to S~_CSC = [[S, k], [h, z_b]] with the
        same reference impedances as S (docs/theory/beam_conversions.md).  TEM
        ports are rescaled to the line reference exactly as Z is
        (k_Z -> D k_Z, h_Z -> h_Z D); S~_CSC does not depend on that scaling.
        S~ and Y~ are converted from these when read.
        """
        from cavsim3d.solvers import beam as bm
        setup = self.beam_setup
        if self._beam_fingerprint not in (None, setup.fingerprint()):
            self._drop_beam_columns(not per_domain)     # the other results': an earlier beam
        for key in self._systems(per_domain):
            raw = self._beam_raw[key]
            kZ, hZ, zoc = raw['kZ'], raw['hZ'], raw['zoc']
            n_f = len(self.frequencies)
            if key == 'global':
                Z = self._Z_matrix
                n = Z.shape[1]
                labels = [f"{p}({m})" for p, m in
                          self._matrix_index_labels(n, self._n_modes_per_port or 1)]
                scale = self._reference_rescale_factors() if compute_s_params else None
                if scale is not None:
                    d = np.sqrt(scale)
                    kZ = d[None, :, None] * kZ
                    hZ = hZ * d[None, None, :]
                Zt = bm.z_tilde(Z, kZ, hZ, zoc)
                Sc = None
                zref = None
                if compute_s_params:
                    Zref = np.array([self._get_impedance_matrix(f) for f in self.frequencies])
                    Sc = bm.s_csc_from_z_tilde(Zt, Zref)
                    zref = np.array([np.diag(z) for z in Zref])
                port_modes = ([(str(p), int(m)) for p, m in self._port_mode_order]
                              if self._port_mode_order and len(self._port_mode_order) == n
                              else None)
            else:
                order = self._domain_port_mode_order(key)
                Z = self._domain_dict_to_matrix(key, self._Z_per_domain[key])
                labels = [f"{pi + 1}({m + 1})" for (pi, _pn, m) in order]
                # the per-domain Z is reported in the modes' own normalisation;
                # S~_CSC uses the line reference of TEM ports, as the per-domain S
                Zt = bm.z_tilde(Z, kZ, hZ, zoc)
                Sc = None
                zref = None
                port_modes = [(str(pn), int(m)) for (_pi, pn, m) in order]
                if compute_s_params:
                    scale = np.ones(len(order))
                    for ri, (_pi, pn, m) in enumerate(order):
                        zt = self._get_port_impedance(pn, m, self.frequencies[0])
                        zw = self._port_wave_impedance(pn, m, self.frequencies[0])
                        if zw is not None and abs(zw) > 1e-12:
                            scale[ri] = abs(zt) / abs(zw)
                    d = np.sqrt(scale)
                    Zs = Z * np.outer(d, d)[None]
                    Zref = np.array([np.diag([self._get_port_impedance(pn, m, f)
                                              for (_pi, pn, m) in order])
                                     for f in self.frequencies])
                    Sc = bm.s_csc_from_z_tilde(
                        bm.z_tilde(Zs, d[None, :, None] * kZ, hZ * d[None, None, :], zoc), Zref)
                    zref = np.array([np.diag(z) for z in Zref])
            rows, cols = bm.matrix_labels(labels, setup)
            system = self._beam_systems.get(key)
            ports = list(dict.fromkeys(p for p, _m in (port_modes or [])))
            port_records, fingerprints = self._port_join_records(ports)
            self._beam_tilde[key] = {
                'Z_tilde': Zt, 'S_csc': Sc, 'rows': rows, 'cols': cols,
                'frequencies': np.asarray(self.frequencies).copy(),
                'names': {lab: line.name for lab, line in zip(setup.path_labels, setup.paths)},
                'setup': setup.to_dict(), 'fingerprint': setup.fingerprint(),
                'summary': system.summary() if system is not None else raw.get('summary'),
                'port_modes': port_modes, 'zref': zref,
                'ports': port_records, 'fingerprints': fingerprints,
            }
            if n_f and not np.all(np.isfinite(Zt)):
                pr.warning("The generalised matrix of the beam has infinite or undefined "
                           "entries", context=(self._subject(), key))
        self._beam_fingerprint = setup.fingerprint()
