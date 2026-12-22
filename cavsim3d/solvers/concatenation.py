"""
Structure concatenation for multi-cell analysis.

A ConcatenatedSystem represents a SINGLE unified structure formed by
coupling multiple reduced-order models at internal ports. Field
reconstruction produces fields over the entire unified mesh.

Key concepts:
- Multiple ROMs are coupled via Kirchhoff constraints at internal ports
- The result is ONE structure with external ports only
- Field visualization shows the entire structure, not individual pieces
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Optional, Callable, Any
import time
import numpy as np
import scipy.linalg as sl
from cavsim3d.solvers.nedelec import hcurl_flags, kind_of

from ngsolve import HCurl, Mesh

from cavsim3d.solvers.eigen_mixin import ConcatEigenMixin
from cavsim3d.core.constants import MIN_EIGENVALUE
from cavsim3d.solvers.base import BaseEMSolver
from cavsim3d.utils.plot_mixin import PlotMixin
from cavsim3d.solvers.beam import BeamResultMixin
from cavsim3d.rom.structures import ReducedStructure
from cavsim3d.core.persistence import H5Serializer
from cavsim3d.solvers.options import (FOM_SOLVE_OPTIONS, REDUCED_SOLVE_OPTIONS,
                                      check_solve_options, reduced_sweep)
import h5py
from pathlib import Path
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import Item
from cavsim3d.utils.views import SweepResults, modes_text, sweep_text
from cavsim3d.solvers.concat.netlist import (Conn, ConnSigns, netlist_instances, netlist_joins,
                                             _warn_unresolved_join_modes)
from cavsim3d.solvers.concat.coupling import CouplingMixin
from cavsim3d.solvers.concat.ports import PortsMixin
from cavsim3d.solvers.concat.stored import StoredResultsMixin
from cavsim3d.solvers.concat.sweep import SweepMixin
from cavsim3d.solvers.concat.fields import FieldsMixin
from cavsim3d.solvers.concat.chain import ChainFieldsMixin
from cavsim3d.solvers.concat.info import InfoMixin


class ConcatenatedSystem(
        CouplingMixin,
        PortsMixin,
        StoredResultsMixin,
        SweepMixin,
        FieldsMixin,
        ChainFieldsMixin,
        InfoMixin,
        BaseEMSolver, ConcatEigenMixin, PlotMixin, BeamResultMixin):
    """
    Unified structure formed by coupling multiple reduced-order models.

    This class represents the concatenation of multiple ROMs as a SINGLE
    structure. After coupling, the system has only external ports - internal
    connections are eliminated via Kirchhoff constraints.

    Field reconstruction produces fields over the ENTIRE unified mesh,
    not individual sub-structures.

    Coupling Formulation
    --------------------
    Each ReducedStructure has:
        (A - ω² I) x = ω B u
        Z = j B^T x

    Concatenation couples internal ports via:
        F^T B_int^T x = 0

    where F is an incidence matrix encoding the connection topology.

    Parameters
    ----------
    structures : list of ReducedStructure
        The reduced-order models to concatenate. Each must have:
        - Ard, Brd: reduced system matrices
        - W, Q_L_inv: reconstruction matrices
        - fes: per-domain FEM space
        - domain: domain name matching mesh material region
    mesh : Mesh
        The unified mesh for the entire structure (required for field plots)
    fes : HCurl
        The unified FEM space covering entire mesh (required for field plots)
    port_impedance_func : callable, optional
        Function (port, mode, freq) -> impedance
    solver_ref : object, optional
        Reference to original solver

    Instances are obtained from ``concatenate()`` on a FOM or ROM collection,
    which wires up the interface connections and couples the systems.  There is
    no need to construct one directly or to call :meth:`couple` afterwards.

    Examples
    --------
    >>> # Reduce each domain, then couple the reduced models
    >>> roms = proj.fds.foms.reduce(tol=1e-6)
    >>> concat = roms.concatenate()
    >>>
    >>> # Solve and visualise the unified field
    >>> concat.solve(fmin=1, fmax=10, nsamples=1000)
    >>> concat.plot_field(freq_idx=50)  # Shows entire structure

    >>> # Full-order equivalent (validation; builds dense matrices)
    >>> concat = proj.fds.foms.concatenate()
    """

    _TITLE = 'Joined model'
    DEFAULT_MIN_EIGENVALUE = MIN_EIGENVALUE  # omega^2 of 1 MHz: below is static
    ITERATIVE_SIZE_THRESHOLD = 10000

    def __init__(
        self,
        structures: List[ReducedStructure],
        mesh: Optional[Mesh] = None,
        fes: Optional[HCurl] = None,
        port_impedance_func: Optional[Callable[[str, int, float], complex]] = None,
        port_wave_impedance_func: Optional[Callable[[str, int, float], complex]] = None,
        solver_ref: Any = None,
    ):
        super().__init__()

        self.structures = structures
        self.n_structures = len(structures)
        self._port_impedance_func = port_impedance_func or self._default_impedance
        # Wave impedance the port modes were normalised to. Needed so
        # _compute_s_from_z can rescale Z into the reported (line) reference;
        # without it the concat's Z stays in the wave normalisation.
        self._port_wave_impedance_func = port_wave_impedance_func
        self._solver_ref = solver_ref

        # Unified mesh and FEM space for the entire structure
        self.mesh = mesh
        self.fes = fes

        # Initialize with default before validation
        self._n_modes_per_port = 1

        # Try to resolve mesh/fes from available sources
        self._resolve_mesh_and_fes()

        # Validate consistent mode counts across structures (updates _n_modes_per_port)
        self._validate_mode_counts()

        # Build global port-mode indexing
        self._assign_global_port_modes()

        # Compute DOF offsets for reconstruction
        self._compute_dof_offsets()

        self.A_coupled: Optional[np.ndarray] = None
        self.B_coupled: Optional[np.ndarray] = None
        self.W_coupled: Optional[np.ndarray] = None
        # Loss operators of the coupled system (None when lossless):
        #   (A + j w C - w^2 (I - j D)) x = w B u
        self.C_coupled: Optional[np.ndarray] = None
        self.D_coupled: Optional[np.ndarray] = None

        # Caches
        self._resonant_mode_cache = {}
        self._interface_scale_cache = {}

        # DOF mapping caches (built on first use)
        self._domain_dofs: Optional[Dict[int, List[int]]] = None
        self._interface_dofs: Optional[set] = None
        self._interface_pairs: Optional[Dict[Tuple[int, int], set]] = None

        # Connection tracking
        self.connections: Optional[List[Conn]] = None
        self.n_connections: int = 0
        self._connection_signs: Optional[List[ConnSigns]] = None

        # Port classification
        self._internal_port_modes: List[int] = []
        self._external_port_modes: List[int] = []
        self._external_port_mode_names: List[Tuple[str, int]] = []
        self._external_port_mode_map: Dict[str, Tuple[int, str, int]] = {}
        self._permutation: Optional[np.ndarray] = None
        self._n_internal: int = 0
        self._n_external: int = 0

        # Domain names for reference
        self.domains = [s.domain for s in structures]

        # Snapshot storage (populated by solve())
        self._snapshots: Optional[np.ndarray] = None

        # Beam: the reduced sections' S~_CSC, joined at the frequencies of every
        # solve (docs/theory/beam_reduction.md §12.7); set by concatenate()
        self._beam_join = None
        self._beam = None

    # =========================================================================
    # Construction from a netlist's flat fds/foms/roms tree
    # =========================================================================

    @classmethod
    def from_flat_roms(cls, assembly, roms_dir,
                       from_port: str = "port2", to_port: str = "port1"):
        """Build the coupled system from a netlist's flat ``fds/foms/roms`` tree.

        Every unique section already lives as a domain in ``roms_dir``
        (``matrices/A_r_<domain>.h5`` + a merged ``structures.json``).  This
        loads them once, expands the assembly netlist (respecting repeat counts
        ``n`` and sub-assemblies), makes a lightweight per-instance copy that
        shares the reduced operators, wires consecutive connections, validates
        the joins and couples.
        """
        from cavsim3d.rom.reduction import load_reduced_structures

        roms_dir = Path(roms_dir)
        loaded, _ = load_reduced_structures(roms_dir)
        by_domain = {s.domain: s for s in loaded}

        instances = netlist_instances(assembly)

        def _instance_copy(s, domain):
            c = ReducedStructure(
                Ard=s.Ard, Brd=s.Brd, ports=list(s.ports),
                port_modes=s.port_modes, domain=domain,
                r=s.r, n_full=s.n_full, is_full_order=s.is_full_order,
                W=s.W, Q_L_inv=s.Q_L_inv, fes=s.fes, mesh=s.mesh,
                Crd=s.Crd, Drd=s.Drd)
            for attr in ("port_fingerprints", "training_band", "impedance_func",
                         "wave_impedance_func", "port_geometry", "port_media",
                         "mesh_source", "reduced_beam"):
                if hasattr(s, attr):
                    setattr(c, attr, getattr(s, attr))
            # Keep the SOURCE (base) domain so a per-section field can find its
            # saved mesh (mesh/mesh_<base>.pkl) for 3D reconstruction.
            c.base_domain = s.domain
            return c

        structures = []
        inst_keys = []
        for iname, key, base in instances:
            if base not in by_domain:
                raise KeyError(f"Part {base!r} has no reduced model in {roms_dir}: run "
                               f"proj.fds.foms.reduce(tol=1e-6) first.")
            structures.append(_instance_copy(by_domain[base], iname))
            inst_keys.append(key)

        connections = netlist_joins(assembly, structures, inst_keys, from_port, to_port)
        _warn_unresolved_join_modes(structures, connections)

        concat = cls(structures=structures,
                     mesh=structures[0].mesh, fes=structures[0].fes)
        concat.define_connections(connections)
        # Where each section's saved mesh/FES live (project/mesh/{mesh,fes}_<base>.pkl),
        # so a 3D field can later be reconstructed per section for visualization.
        try:
            _root = Path(roms_dir).parents[2]
            concat._project_mesh_dir = _root / "mesh"
            # _project_path is a READ-ONLY property proxying the parent solver,
            # so it cannot be assigned here. Record the root separately; the
            # eigenmode auto-save falls back to it.
            concat._project_root = _root
        except Exception:
            concat._project_mesh_dir = None
            concat._project_root = None
        concat.couple()
        return concat

    def _resolve_mesh_and_fes(self) -> None:
        """Resolve mesh and fes from available sources."""
        # Try to get mesh from structures
        if self.mesh is None:
            for struct in self.structures:
                if struct.mesh is not None:
                    self.mesh = struct.mesh
                    break

        # Try to get from solver_ref
        if self._solver_ref is not None:
            if self.mesh is None:
                self.mesh = getattr(self._solver_ref, 'mesh', None)
            if self.fes is None:
                # Prefer global fes for unified structure
                self.fes = getattr(self._solver_ref, '_fes_global', None)
                if self.fes is None:
                    self.fes = getattr(self._solver_ref, 'fes', None)

    def _ensure_unified_fes(self) -> None:
        """Ensure unified FES exists, creating it if necessary."""
        if self.fes is not None:
            return

        if self.mesh is None:
            raise ValueError(
                "Cannot create unified FES: no mesh available. "
                "Provide mesh to constructor or ensure structures have mesh."
            )

        # Determine polynomial order from structures or solver_ref
        order = 3  # default
        kind = 'second'
        if self._solver_ref is not None:
            order = getattr(self._solver_ref, 'order', order)
            kind = getattr(self._solver_ref, 'nedelec', kind)
        
        # Try to get from first structure's fes
        for struct in self.structures:
            if struct.fes is not None:
                order = struct.fes.globalorder
                kind = kind_of(struct.fes)
                break

        # Determine Dirichlet BC label
        bc = 'default'
        if self._solver_ref is not None:
            bc = getattr(self._solver_ref, 'bc', bc)

        from ngsolve import HCurl
        self.fes = HCurl(self.mesh, order=order, complex=True, dirichlet=bc,
                         **hcurl_flags(kind))
        pr.debug(f"finite element space: {self.fes.ndof:,} unknowns, order {order}")

    @property
    def project_sub_path(self) -> Path:
        """Relative path from project root for this concatenated system's data."""
        return self._solver_ref.project_sub_path / "concat"

    @property
    def _project_path(self):
        """Proxy project path from parent solver."""
        if self._solver_ref is not None:
            return getattr(self._solver_ref, '_project_path', None)
        return None

    def calculate_resonant_modes(self, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """Compute eigenvalues and eigenvectors for the coupled system."""
        # Check cache
        cache_key = tuple(sorted(kwargs.items()))
        if cache_key in self._resonant_mode_cache:
            return self._resonant_mode_cache[cache_key]

        from cavsim3d.solvers.frequency_domain import FrequencyDomainSolver
        eigenvalues, eigenvectors = np.linalg.eigh(self.A_coupled)
        opts = dict(kwargs)
        n_modes = opts.pop('n_modes', None)
        eigs, vecs = FrequencyDomainSolver._filter_eigenvalues(eigenvalues, eigenvectors, **opts)
        # by default only the modes near the training band (an explicit
        # min_eigenvalue replaces that window)
        window = (self._training_window() if opts.get('filter_static', True)
                  and opts.get('min_eigenvalue') is None else None)
        if window is not None:
            keep = (np.real(eigs) >= window[0]) & (np.real(eigs) <= window[1])
            eigs, vecs = eigs[keep], vecs[:, keep]
        if n_modes is not None:
            eigs, vecs = eigs[:n_modes], vecs[:, :n_modes]
        res = (eigs, vecs)

        # Update cache
        self._resonant_mode_cache[cache_key] = res
        return res

    def get_eigenmodes(self, _auto_save=True, **kwargs):
        """Standardized API for eigenmode computation with auto-save."""
        # one coupled system: domain/shift/return options do not apply
        for k in ("return_eigenvalues", "sigma", "domain", "source"):
            kwargs.pop(k, None)
        res = self.calculate_resonant_modes(**kwargs)
        
        # Populate the eigen caches so save_eigenmodes can find them
        self._init_eigen_cache()
        if isinstance(res, dict):
            for d, (eigs, vecs) in res.items():
                self._eigenvalues_cache[d] = eigs
                self._eigenvectors_cache[d] = vecs
        else:
            eigs, vecs = res
            domain_key = 'global'
            self._eigenvalues_cache[domain_key] = eigs
            self._eigenvectors_cache[domain_key] = vecs
        
        if _auto_save:
            self._auto_save_eigenmodes(res, **kwargs)
        return res

    def _auto_save_eigenmodes(self, eigenmodes, **kwargs):
        # A netlist concat proxies _project_path from a parent solver it does
        # not have; from_flat_roms records the project root instead.
        if not kwargs.get("path") and not self._project_path:
            root = getattr(self, "_project_root", None)
            if root is not None:
                kwargs["path"] = Path(root) / "fds" / "foms" / "roms" / "concat" / "eigenmodes"
        try:
            self.save_eigenmodes(**kwargs)
        except (ValueError, Exception) as e:
            pr.warning("Could not save the eigenmodes", context=self._subject(), exc=e)

    # =========================================================================
    # Frequency Domain Solution
    # =========================================================================

    @pr.chainable
    def solve(
        self,
        fmin: float = None,
        fmax: float = None,
        nsamples: int = None,
        config: Optional[Dict] = None,
        **kwargs
    ) -> Dict:
        """
        Solve the unified coupled system over a frequency range.

        ``fmin``, ``fmax`` [GHz] and ``nsamples`` give a uniform grid;
        ``frequencies=`` any array [GHz] instead (sorted, repeats dropped),
        e.g. points placed on narrow resonances. ``store_snapshots`` (default
        True) keeps the coupled solution of every frequency (n_f x r x
        external port modes); with False it is not kept or saved, and a
        field at one frequency is solved again when asked for. Other
        options: ``solver_type``, ``rerun``, ``verbose``, ``compute_s_params``.
        """
        if getattr(self, '_scattering_join', False):
            raise RuntimeError(pr.error_text(
                "This joined model has results at the full-order frequencies only",
                context=(self._subject(), sweep_text(self.frequencies)),
                note="It was joined with the beam, from the results of the parts.",
                hint="Other frequencies need reduced models: "
                     "`proj.fds.foms.reduce(tol=1e-6).concatenate()`, then solve that."))
        # 1. Merge config and kwargs (a full-order config may be reused: its
        # full-order options are accepted and have no effect here)
        cfg = (config or {}).copy()
        cfg.update(kwargs)
        check_solve_options(cfg, REDUCED_SOLVE_OPTIONS, also_accepted=FOM_SOLVE_OPTIONS,
                            where="concat.solve()")

        # 2. The frequencies: a uniform grid or any array.  NOT assigned to
        # self.frequencies until we actually solve: an early return of cached
        # results must keep the grid those results were computed on.
        new_freqs, fmin, fmax, nsamples = reduced_sweep(fmin, fmax, nsamples, cfg, kwargs,
                                                        where="concat.solve()")

        # 3. Extract other options from merged cfg
        compute_s_params = cfg.get('compute_s_params', True)
        store_snapshots = bool(cfg.get('store_snapshots', True))
        solver_type = cfg.get('solver_type', 'auto')
        verbose = cfg.get('verbose')     # None: as set for the session

        log_path = None
        if self._solver_ref and hasattr(self._solver_ref, '_project_path') and self._solver_ref._project_path:
            project_path = Path(self._solver_ref._project_path)
            sub_path = "foms/concat"
            from cavsim3d.rom.reduction import ModelOrderReduction as _MOR
            if isinstance(self._solver_ref, _MOR):
                if self._solver_ref.n_domains == 1:
                    sub_path = "fom/rom/concat"
                else:
                    sub_path = "foms/roms/concat"
            log_path = project_path / "fds" / sub_path / "solve.log"
            self._log_path = str(log_path)

        with pr.logged(log_path, verbose):
            if self.A_coupled is None:
                raise ValueError("Must call couple() first")

            # Warn if the sweep extrapolates beyond the ROMs' shared training band.
            band = getattr(self, '_training_band', None)
            if band is not None:
                lo, hi = band
                if fmin < lo - 1e-9 or fmax > hi + 1e-9:
                    pr.warning(
                        f"The sweep goes beyond the training band, {lo:.4g} to {hi:.4g} GHz",
                        context=(self._subject(), f"{fmin:.4g} to {fmax:.4g} GHz asked"),
                        note="Reduced results outside it are extrapolated and may be "
                             "inaccurate or wrong.")

            # --- Rerun protection ---
            has_results = (self._Z_matrix is not None)
            rerun = cfg.get('rerun', None)   # None: auto, True: force, False: keep stored

            # Check disk if in-memory is missing
            # (a further reduced model has no folder: the one read here is that of the
            # model it was reduced from, whose sweep is not its own)
            if (not has_results and not rerun and not getattr(self, '_reduction_level', 0)
                    and self._solver_ref and getattr(self._solver_ref, '_project_path', None)):
                project_path = Path(self._solver_ref._project_path)

                sub_path = "foms/concat"
                from cavsim3d.rom.reduction import ModelOrderReduction
                if isinstance(self._solver_ref, ModelOrderReduction):
                    if self._solver_ref.n_domains == 1:
                        sub_path = "fom/rom/concat"
                    else:
                        sub_path = "foms/roms/concat"

                concat_dir = project_path / "fds" / sub_path
                z_path = concat_dir / "z" / "z.h5"
                if z_path.exists():
                    try:
                        with h5py.File(z_path, "r") as f:
                            self._Z_matrix = H5Serializer.load_dataset(f["data"])
                        s_path = concat_dir / "s" / "s.h5"
                        if s_path.exists():
                            with h5py.File(s_path, "r") as f:
                                self._S_matrix = H5Serializer.load_dataset(f["data"])

                        snap_path = concat_dir / "snapshots" / "snapshots.h5"
                        if not snap_path.exists():
                            snap_path = concat_dir / "snapshots.h5"
                        if snap_path.exists():
                            with h5py.File(snap_path, "r") as f:
                                self.frequencies = H5Serializer.load_dataset(f["frequencies"])

                        has_results = True
                        pr.debug(f"joined results loaded from {concat_dir}")
                    except Exception as e:
                        pr.warning("Could not load the saved results of the joined model",
                                   context=str(concat_dir), exc=e, note="They are solved again.")

            if has_results and not rerun:
                stored = self.frequencies
                if rerun is False or (stored is not None and len(stored) == len(new_freqs)
                        and np.allclose(stored, new_freqs, rtol=1e-9, atol=0.0)):
                    live.line('Joined sweep', self._subject(),
                              f"stored results, {sweep_text(self.frequencies)}",
                              "rerun=True solves again")
                    self._update_beam()
                    return self._results_dict(compute_s_params)
                # A coupled reduced solve is cheap: re-solve for the new band.
                pr.info("other frequencies than those stored: solving")

            with live.progress('Joined sweep', self._subject()) as run:
                self.frequencies = new_freqs
                n_ext = self._n_external
                r = self.A_coupled.shape[0]

                if solver_type == 'auto':
                    solver_type = 'iterative' if r >= self.ITERATIVE_SIZE_THRESHOLD else 'direct'
                    pr.debug(f"{solver_type} solver: {r} unknowns")

                self._Z_matrix = np.zeros((nsamples, n_ext, n_ext), dtype=complex)
                omegas = 2 * np.pi * self.frequencies

                t0 = time.time()

                if self.is_lossy:
                    x_all = self._solve_lossy(omegas, keep=store_snapshots)
                elif solver_type == 'direct':
                    x_all = self._solve_direct(omegas, n_ext, r, keep=store_snapshots)
                else:
                    x_all = self._solve_iterative(omegas, n_ext, r, keep=store_snapshots)

                _t_concat_solve = time.time() - t0

                from cavsim3d.utils.timing import get_timing_registry
                get_timing_registry().record(
                    "concat solve", _t_concat_solve, category="CONCAT",
                    n_samples=nsamples, reduced_dofs=int(r), n_external=n_ext,
                )

                self._snapshots = np.array(x_all) if store_snapshots else None

                if compute_s_params:
                    self._compute_s_from_z()
                self._invalidate_cache()
                self._update_beam()

                # Automatic save after simulation: this sweep's results only
                self._autosave_results()

                run.summary(sweep_text(self.frequencies), modes_text(n_ext), f"{r} unknowns",
                            "with the beam" if self._beam else "")
                return self._results_dict(compute_s_params)

    def _results_dict(self, compute_s_params: bool) -> Dict:
        return SweepResults({
            "frequencies": self.frequencies,
            "Z": self._Z_matrix,
            "S": self._S_matrix if compute_s_params else None,
            "Z_dict": self.Z_dict,
            "S_dict": self.S_dict if compute_s_params else None,
        })._label('Joined sweep results', (self._subject(), sweep_text(self.frequencies)))

    # =========================================================================
    # Eigenvalue Analysis
    # =========================================================================

    @staticmethod
    def _filter_eigenvalues(
        eigenvalues: np.ndarray,
        filter_static: bool = True,
        min_eigenvalue: float = None,
        n_modes: int = None
    ) -> np.ndarray:
        if min_eigenvalue is None:
            min_eigenvalue = ConcatenatedSystem.DEFAULT_MIN_EIGENVALUE

        eigs = np.sort(np.real(eigenvalues))
        if filter_static:
            eigs = eigs[eigs > min_eigenvalue]
        if n_modes is not None:
            eigs = eigs[:n_modes]
        return eigs

    def get_eigenvalues_filtered(
        self,
        domain: str = None,
        filter_static: bool = True,
        min_eigenvalue: float = None,
        n_modes: int = None
    ) -> np.ndarray:
        """Get eigenvalues of the unified coupled system."""
        if self.A_coupled is None:
            raise ValueError("Must call couple() first")

        if domain is None or domain == 'global':
            raw = np.linalg.eigvalsh(self.A_coupled)
        else:
            for struct in self.structures:
                if struct.domain == domain:
                    raw = np.linalg.eigvalsh(struct.Ard)
                    break
            else:
                raise KeyError(f"Domain '{domain}' not found")

        return self._filter_eigenvalues(raw, filter_static, min_eigenvalue, n_modes)

    def get_resonant_frequencies(
        self,
        n_modes: int = None,
        fmin: float = None,
        filter_static: bool = True,
        fmax: float = None
    ) -> np.ndarray:
        """Resonant frequencies [Hz] of the unified structure, ascending.

        By default only the modes within 10 % of the training band's edges
        (where the joined parts' bands overlap) are listed: far from it the
        reduced models leave spurious modes.  The mode indices of
        :meth:`get_eigenmode`, :meth:`get_rq` and :meth:`get_figures_of_merit`
        count the same list.  *fmin*/*fmax* [GHz] give another band
        (``fmin=0``: every mode above the static ones).
        """
        explicit = fmin is not None or fmax is not None
        if fmin is not None:
            min_eigenvalue = (2 * np.pi * fmin * 1e9) ** 2
            filter_static = True
        else:
            min_eigenvalue = self.DEFAULT_MIN_EIGENVALUE if filter_static else None

        eigs = self.get_eigenvalues_filtered(
            filter_static=filter_static,
            min_eigenvalue=min_eigenvalue
        )
        window = self._training_window() if filter_static and not explicit else None
        if window is not None:
            eigs = eigs[(eigs >= window[0]) & (eigs <= window[1])]
        eigs_pos = eigs[eigs > 0]
        freqs = np.sqrt(eigs_pos) / (2 * np.pi)
        if fmax is not None:
            freqs = freqs[freqs <= fmax * 1e9]

        if n_modes is not None:
            freqs = freqs[:n_modes]
        return freqs

    # =========================================================================
    # Backward-compatible ROM accessor
    # =========================================================================

    @property
    def rom(self):
        """
        Backward-compatible accessor for further reduction.

        .. deprecated::
            Use ``concat.reduce()`` instead.
        """
        if not hasattr(self, '_rom_cache') or self._rom_cache is None:
            import warnings
            warnings.warn(
                "ConcatenatedSystem.rom is deprecated. Use concat.reduce() instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._rom_cache = self.reduce()
        return self._rom_cache

    # =========================================================================
    # Further Reduction
    # =========================================================================

    @pr.chainable
    def reduce(self, tol: float = 1e-6, max_rank: Optional[int] = None) -> 'ReducedConcatenatedSystem':
        if getattr(self, '_scattering_join', False):
            raise RuntimeError(pr.error_text(
                "There is nothing to reduce: the parts were joined from their results",
                context=self._subject(),
                hint="`proj.fds.foms.reduce(tol=1e-6).concatenate()` joins reduced models, "
                     "which can be reduced further."))
        return self._reduce(tol, max_rank)

    def _reduce(self, tol: float = 1e-6, max_rank: Optional[int] = None) -> 'ReducedConcatenatedSystem':
        """
        Further reduce this system via POD on solution snapshots.

        Parameters
        ----------
        tol : float
            SVD truncation tolerance
        max_rank : int, optional
            Maximum rank

        Returns
        -------
        ReducedConcatenatedSystem
            Further-reduced unified system
        """
        return reduce_concatenated_system(self, tol=tol, max_rank=max_rank)

    # =========================================================================
    # Diagnostics and Info
    # =========================================================================

    @property
    def coupled_dofs(self) -> int:
        return self.A_coupled.shape[0] if self.A_coupled is not None else 0

    def get_coupled_dimensions(self) -> Dict[str, int]:
        return {
            'n_structures': self.n_structures,
            'total_uncoupled_dofs': sum(s.r for s in self.structures),
            'coupled_dofs': self.coupled_dofs,
            'n_internal_port_modes': self._n_internal,
            'n_external_port_modes': self._n_external,
            'n_modes_per_port': self._n_modes_per_port,
            'n_connections': self.n_connections or 0,
        }

    def verify_kirchhoff(self, x_uncoupled: np.ndarray) -> float:
        """Verify constraint satisfaction on an uncoupled stacked state vector."""
        if self.connections is None:
            raise ValueError("Must call define_connections() first")

        B_blocks = [np.asarray(s.Brd) for s in self.structures]
        B_blk = sl.block_diag(*B_blocks).astype(complex, copy=False)
        B_perm = B_blk @ self._permutation.T
        B_int = B_perm[:, :self._n_internal]
        F = self._build_incidence_matrix()

        viol = F.T @ (B_int.T.conj() @ x_uncoupled)
        return float(np.max(np.abs(viol)))


# =============================================================================
# ReducedConcatenatedSystem - Further POD reduction of concatenated system
# =============================================================================

class ReducedConcatenatedSystem(ConcatenatedSystem):
    """
    Further-reduced unified system via POD.

    Created by calling reduce() on a ConcatenatedSystem after solve().
    """

    _TITLE = 'Joined model, reduced further'

    def __init__(
        self,
        parent: ConcatenatedSystem,
        A_reduced: np.ndarray,
        B_reduced: np.ndarray,
        W_reduction: np.ndarray,
        singular_values: np.ndarray,
        C_reduced: Optional[np.ndarray] = None,
        D_reduced: Optional[np.ndarray] = None,
    ):
        # Don't call parent __init__, manually copy state
        BaseEMSolver.__init__(self)

        # Copy all parent state
        self.structures = parent.structures
        self.n_structures = parent.n_structures
        self._port_impedance_func = parent._port_impedance_func
        self._port_wave_impedance_func = getattr(
            parent, '_port_wave_impedance_func', None)
        self._solver_ref = parent._solver_ref
        self.mesh = parent.mesh
        self.fes = parent.fes

        self.port_mode_map = parent.port_mode_map
        self.port_to_mode_range = parent.port_to_mode_range
        self._global_to_local = parent._global_to_local
        self.n_total_port_modes = parent.n_total_port_modes
        self._n_modes_per_port = parent._n_modes_per_port

        self.connections = parent.connections
        self.n_connections = parent.n_connections
        self._connection_signs = parent._connection_signs

        self._internal_port_modes = parent._internal_port_modes
        self._external_port_modes = parent._external_port_modes
        self._external_port_mode_names = parent._external_port_mode_names
        self._external_port_mode_map = parent._external_port_mode_map
        self._permutation = parent._permutation
        self._n_internal = parent._n_internal
        self._n_external = parent._n_external

        self._structure_dof_offsets = parent._structure_dof_offsets
        self._structure_full_dof_offsets = parent._structure_full_dof_offsets
        self._total_stacked_dofs = parent._total_stacked_dofs
        self._total_full_dofs = parent._total_full_dofs

        self.domains = parent.domains

        # Reduced system matrices
        self.A_coupled = np.asarray(A_reduced).astype(complex, copy=False)
        self.B_coupled = np.asarray(B_reduced).astype(complex, copy=False)
        self.C_coupled = C_reduced
        self.D_coupled = D_reduced

        # Projection matrices
        # W_reduction: maps from parent coupled coords to this reduced level
        self._W_this_level = np.asarray(W_reduction).astype(complex, copy=False)
        # Combined projection: uncoupled stacked -> this reduced level
        self.W_coupled = parent.W_coupled @ W_reduction
        # Store parent's W_coupled for multi-level reconstruction
        self._parent_W_coupled = parent.W_coupled

        self._singular_values = np.asarray(singular_values)
        self._parent = parent
        self._reduction_level = getattr(parent, "_reduction_level", 0) + 1
        self._parent_coupled_dofs = parent.A_coupled.shape[0] if parent.A_coupled is not None else None

        # Initialize caches
        self._resonant_mode_cache = {}
        self._interface_scale_cache = {}
        
        # DOF mapping caches (will be built on first use)
        self._domain_dofs = None
        self._interface_dofs = None
        self._interface_pairs = None

        # Snapshot storage (populated by solve())
        self._snapshots = None
        
        # Initialize result matrices
        self._Z_matrix = None
        self._S_matrix = None
        self.frequencies = None

    @property
    def singular_values(self) -> np.ndarray:
        return self._singular_values

    def _typed(self) -> str:
        return f'{self._parent._typed()}.rom'

    def _subject(self) -> str:
        return self._parent._subject()

    def _model_rows(self) -> List[Item]:
        rows = super()._model_rows()
        if self._parent_coupled_dofs:
            rows[-1] = Item('unknowns', aside=f"{self._parent_coupled_dofs:,} reduced to "
                                              f"{self.coupled_dofs}")
        return rows


# =============================================================================
# POD Reduction Function
# =============================================================================

def reduce_concatenated_system(
    concat: ConcatenatedSystem,
    tol: float = 1e-6,
    max_rank: Optional[int] = None,
) -> ReducedConcatenatedSystem:
    """
    Reduce a concatenated system via POD.

    Parameters
    ----------
    concat : ConcatenatedSystem
        System to reduce (must have solve() called)
    tol : float
        SVD truncation tolerance (relative to largest singular value)
    max_rank : int, optional
        Maximum rank for reduced system

    Returns
    -------
    ReducedConcatenatedSystem
        Further-reduced unified system
    """
    from cavsim3d.rom.reduction import check_reduce_args
    check_reduce_args(tol, max_rank)
    if concat.A_coupled is None:
        raise ValueError("System must be coupled first")
    if not concat.has_solution:
        raise concat._not_solved()

    r_current = concat.A_coupled.shape[0]

    # Collect snapshots: shape (n_freq, r_coupled, n_ext) -> (r_coupled, n_freq * n_ext)
    states = (concat._snapshots if concat._snapshots is not None
              and len(concat._snapshots) == len(concat.frequencies)
              else concat._coupled_states(concat.frequencies))
    W_snap = np.hstack([states[k] for k in range(len(states))])

    # SVD for POD basis.  A REAL basis (from [Re, Im] of the snapshots) keeps
    # the complex-symmetric structure of a lossy system under projection.
    if np.iscomplexobj(W_snap):
        W_snap = np.hstack([W_snap.real, W_snap.imag])
    U, S, _ = np.linalg.svd(W_snap, full_matrices=False)

    # Determine truncation rank
    r_new = max(1, int(np.sum(S > tol * S[0])))
    if max_rank is not None:
        r_new = min(r_new, max_rank)

    W_r = U[:, :r_new]

    # Project system
    A_reduced = W_r.T.conj() @ concat.A_coupled @ W_r
    B_reduced = W_r.T.conj() @ concat.B_coupled

    # Ensure Hermitian
    A_reduced = 0.5 * (A_reduced + A_reduced.T.conj())

    C_reduced = D_reduced = None
    if getattr(concat, 'C_coupled', None) is not None:
        C_reduced = W_r.T @ concat.C_coupled @ W_r
    if getattr(concat, 'D_coupled', None) is not None:
        D_reduced = W_r.T @ concat.D_coupled @ W_r

    pr.debug(f"singular values from {S[0]:.2e} to {S[min(r_new, len(S) - 1)]:.2e}")
    live.line('Reduction', concat._subject(),
              f"joined model, {r_current:,} unknowns reduced to {r_new}", f"tol {tol:g}")

    return ReducedConcatenatedSystem(
        parent=concat,
        A_reduced=A_reduced,
        B_reduced=B_reduced,
        W_reduction=W_r,
        singular_values=S,
        C_reduced=C_reduced,
        D_reduced=D_reduced,
    )
