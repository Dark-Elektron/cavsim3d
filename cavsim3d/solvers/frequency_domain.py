from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, List, Optional, Tuple, Union
    from ngsolve import Mesh
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from cavsim3d.solvers.eigen_mixin import FDSEigenMixin
from ngsolve import HCurl, CoefficientFunction
from cavsim3d.solvers.results import build_fom_collection
from cavsim3d.solvers.nedelec import check_kind, hcurl_flags
from cavsim3d.core.constants import MIN_EIGENVALUE
from cavsim3d.solvers.base import BaseEMSolver
from cavsim3d.solvers.ports import PortEigenmodeSolver
from cavsim3d.utils.names import is_port_name, region_pattern
from cavsim3d.solvers.options import FOM_SOLVE_OPTIONS, check_solve_options, validate_sweep
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import Item, listed, plural
from cavsim3d.utils.views import SOLVE, modes_text, sweep_text
from cavsim3d.solvers.fds.netlist import NetlistMixin
from cavsim3d.solvers.fds.beam import BeamMixin
from cavsim3d.solvers.fds.ports import PortsMixin
from cavsim3d.solvers.fds.materials import MaterialsMixin
from cavsim3d.solvers.fds.assembly import AssemblyMixin
from cavsim3d.solvers.fds.sweep import SweepMixin
from cavsim3d.solvers.fds.stored import StoredResultsMixin
from cavsim3d.solvers.fds.results import ResultsMixin
from cavsim3d.solvers.fds.plots import PlotsMixin
from cavsim3d.solvers.fds.info import InfoMixin


class FrequencyDomainSolver(
        NetlistMixin,
        BeamMixin,
        PortsMixin,
        MaterialsMixin,
        AssemblyMixin,
        SweepMixin,
        StoredResultsMixin,
        ResultsMixin,
        PlotsMixin,
        InfoMixin,
        BaseEMSolver, FDSEigenMixin):
    """
    Frequency-domain solver for electromagnetic problems.

    Handles both single-domain and compound (multi-domain) structures:

    * ``per_domain=True`` (default for compound structures) solves every
      domain on its own -- the snapshots feed ``fds.foms.reduce()``.
    * ``per_domain=False`` solves the whole mesh as one coupled system
      (``fds.fom``).

    Conventions:
    - Time convention: exp(+jωt)
    - Z-parameters: V_n = Σ_m Z_nm * I_m
    - Modes normalized to ∫|E_t|² dS = 1

    Parameters
    ----------
    geometry : BaseGeometry
        Geometry object with mesh
    order : int
        Polynomial order for finite elements
    bc : str, optional
        Boundary condition specification. If None, uses geometry.bc
    use_wave_impedance : bool
        Whether to use frequency-dependent wave impedance for S-parameters

    Examples
    --------
    >>> # Single domain solve
    >>> fds = FrequencyDomainSolver(geometry, order=3)
    >>> fds.solve(1, 10, 100)
    >>> fds.fom.plot_s()

    >>> # Compound structure: whole mesh as one coupled system
    >>> fds.solve(1, 10, 100, per_domain=False)

    >>> # Compound structure: per-domain results (for ROM training)
    >>> fds.solve(1, 10, 100, per_domain=True)
    """

    # --- Solver defaults ---
    # solver_type="auto" factorises when the factorisation fits in this share
    # of the free memory, else it solves iteratively.  Without a memory reading
    # it falls back to the number of unknowns.
    AUTO_MEMORY_SHARE = 0.6
    AUTO_DOF_THRESHOLD = 400_000
    # 'tol' is relative to the right-hand side: the preconditioned residual of
    # the start vector x = 0, whatever start vector the sweep passes.
    DEFAULT_ITERATIVE_OPTS = {
        'method': 'cocg',
        'precond': 'bddc',
        'maxsteps': 500,
        'tol': 1e-8,
        'printrates': False,
    }
    ITERATIVE_METHODS = ('cocg', 'gmres')

    def __init__(
        self,
        geometry,
        order: int = 3,
        bc: Optional[str] = None,
        use_wave_impedance: bool = True,
        nedelec: str = 'first',
    ):
        super().__init__()

        self.geometry = geometry
        self._mesh: Optional[Mesh] = None
        self.order = order
        # Nedelec element kind of every H(curl) space ('first' | 'second'; see
        # solvers.nedelec).  Set before the mesh: the mesh builds the spaces.
        self.nedelec = check_kind(nedelec)
        # _geometry_bc: the walls the geometry named, which bc follows when the
        # geometry changes; None if bc was given here, and then it stays.
        self._geometry_bc = (getattr(geometry, 'bc', None) or '') if bc is None else None
        self.bc = self._geometry_bc if bc is None else bc
        self.use_wave_impedance = use_wave_impedance
        
        # Per-domain storage (MUST be initialized before setting mesh)
        self._fes: Dict[str, HCurl] = {}
        self.M: Dict[str, sp.csr_matrix] = {}
        self.K: Dict[str, sp.csr_matrix] = {}
        self.B: Dict[str, np.ndarray] = {}
        # Loss matrices (only for lossy domains):  A(w) = K + jwC - w^2 (M - jD)
        # C = int sigma u.v,  D = int eps0 eps_r tan(delta) u.v
        self.C: Dict[str, sp.csr_matrix] = {}
        self.D: Dict[str, sp.csr_matrix] = {}

        # Global (coupled) storage
        self._fes_global: Optional[HCurl] = None
        self.M_global: Optional[sp.csr_matrix] = None
        self.K_global: Optional[sp.csr_matrix] = None
        self.B_global: Optional[np.ndarray] = None
        self.C_global: Optional[sp.csr_matrix] = None
        self.D_global: Optional[sp.csr_matrix] = None

        # Snapshots storage
        self.snapshots: Dict[str, np.ndarray] = {}

        # Project link (for automatic persistence)
        self._project_path: Optional[Path] = None
        self._project_name: Optional[str] = None
        self._project_base_dir: Optional[Union[str, Path]] = None
        self._project_ref = None
        self._loaded_config = None

        # The geometry the mesh and the results belong to (fds/stored.py): its
        # history, the hashes of its CAD files, and the geometry and its mesh
        # when they were last compared with it.
        self._mesh_record: Optional[List[dict]] = None
        self._mesh_files: Optional[List[str]] = None
        self._seen: tuple = (None, None)
        # the saved results that the next save() removes: 'fom' and/or 'foms'
        self._stale_on_disk: set = set()

        # Port modes (shared across domains).  mode_source: 'analytic' (closed
        # form for rectangular / circular / coaxial cross-sections) or
        # 'numeric' (2D eigenproblem on the port face) -- external and
        # internal ports separately.  Set through solve(mode_source=...).
        self.port_mode_source: str = 'analytic'
        self.port_mode_source_internal: str = 'analytic'
        # Reference impedance of the TEM ports in the results held: 'line' or 'wave'
        self.impedance_reference: str = 'line'
        # Quasi-TEM ports as solve() was told about them (None: from the geometry)
        self._qtem_ports = self._qtem_conductor_bbnd = self._qtem_voltage_path = None
        self.port_solver: Optional[PortEigenmodeSolver] = None
        self.port_modes: Dict[str, Dict[int, CoefficientFunction]] = None
        self.port_basis: Dict[str, Dict[int, np.ndarray]] = None
        self._n_modes_per_port: int = None
        # Per-port mode specification (int or {port: count}) and the ordered
        # (port_name, mode_idx) list defining the global Z/S matrix columns
        # when mode counts differ between ports.
        self._nportmodes_spec: Union[int, Dict[str, int]] = None
        self._port_mode_order: Optional[List[Tuple[str, int]]] = None

        # Trigger structural detection and FES reconstruction via property setter
        if geometry is not None:
            self.mesh = geometry.mesh
        else:
            self.mesh = None

        # Per-domain results (internal storage)
        self._Z_per_domain: Dict[str, Dict[str, np.ndarray]] = {}
        self._S_per_domain: Dict[str, Dict[str, np.ndarray]] = {}

        # Global results storage
        self._Z_global_coupled: Optional[np.ndarray] = None
        self._S_global_coupled: Optional[np.ndarray] = None

        # Track which method was used for current results
        self._current_global_method: Optional[str] = None
        # ... and by which convention their Z and S refer to the ports (fds/ports.py)
        self._z_reference: int = self.Z_REFERENCE_VERSION

        # Assembly state flags
        self._global_matrices_assembled: bool = False
        self._per_domain_matrices_assembled: bool = False

        # Result-object caches (built lazily via .fom / .foms)
        self._fom_cache = None
        self._foms_cache = None
        self._netlist_foms = None   # set by solve() for netlist assemblies

        # Solver history (CST-style operation log)
        self._solver_history: List[dict] = []

        # Convergence info (iterative solver residuals)
        self._residuals: Dict[str, dict] = {}
        # Sweep checkpoint folder override (see _checkpoint_root)
        self._checkpoint_dir: Optional[Path] = None

        # Reset resonant mode cache
        self._resonant_mode_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._matrix_materials = None           # those the matrices were assembled with

        # Beam excitation (solvers/beam.py): the beams of a solver without a
        # project, the beam outputs of the last solve per system ('global' or
        # a domain), their generalised matrices, and the fingerprint of the
        # beam definition they belong to
        self._beam_setup = None
        self._beam_raw: Dict[str, Dict] = {}
        self._beam_systems: Dict[str, object] = {}
        self._beam_tilde: Dict[str, Dict] = {}
        self._beam_fingerprint: Optional[str] = None

        # Validate boundary conditions
        self._validate_boundary_conditions()

    @property
    def project_sub_path(self) -> Path:
        """Relative path from project root for this solver's data."""
        if self.is_compound:
            return Path("fds") / "foms"
        return Path("fds") / "fom"

    @property
    def mesh(self) -> Optional[Mesh]:
        """NGSolve Mesh object."""
        return self._mesh

    @mesh.setter
    def mesh(self, value: Optional[Mesh]):
        """
        Set mesh and automatically (re)detect domains, ports, and (re)construct FES.
        """
        old_mesh = getattr(self, '_mesh', None)
        self._mesh = value

        if value is not None:
            if old_mesh is not None and value is not old_mesh:
                # A different mesh invalidates everything built on the old one:
                # port-mode GridFunctions and K/M/B are indexed by its DOFs.
                self._reset_discretisation()
            if self.geometry is not None:
                walls = getattr(self.geometry, 'bc', None) or ''
                if self._geometry_bc is not None and self.bc == self._geometry_bc:
                    self.bc = self._geometry_bc = walls
                self._note_geometry()
            # Update detection
            self.domains = self._detect_domains()
            self._ports = self._detect_ports()
            self.n_domains = len(self.domains)
            self._n_ports = len(self._ports)

            # Port↔domain adjacency from the mesh (which domains each port
            # boundary touches).  This is the basis for a general,
            # non-cascade structure classification.
            self._port_domain_adjacency: Dict[str, set] = \
                self._compute_port_domain_adjacency()

            self.domain_port_map = self._build_domain_port_map()

            # Internal ports = port faces shared by two or more domains (or
            # declared internal by the geometry).  A structure is compound
            # when it has multiple domains coupled through such internal
            # ports — this now covers assemblies AND split single geometries,
            # not just linear cascades.
            self._internal_ports: List[str] = self._identify_internal_ports()
            self._external_ports: List[str] = self._identify_external_ports()
            self.is_compound = self.n_domains > 1 and len(self._internal_ports) > 0
            
            # Reconstruct FES for all domains (essential for field plotting after load)
            self._reconstruct_fes()

            # Port solver for this mesh (reused if it is already bound to it)
            if self.port_solver is None or self.port_solver.mesh is not value:
                self.port_solver = self._new_port_solver()
                self.port_modes = None
                self.port_basis = None
            else:
                self._attach_port_media(self.port_solver)

            pr.info(f"{self._mesh.ne:,} elements, {plural(self.n_domains, 'domain')}, "
                    f"{plural(self._n_ports, 'port')}: {listed(self._ports)}")
        else:
            self.domains = []
            self._ports = []
            self.domain_port_map = {}
            self.n_domains = 0
            self._n_ports = 0
            self.is_compound = False
            self._external_ports = []
            self._internal_ports = []
            self._mesh_record = self._mesh_files = None
            self._reset_discretisation()

    def _reset_discretisation(self) -> None:
        """Drop FE spaces, system matrices and port modes (mesh/order changed), and what
        was asked of the ports of that mesh."""
        self._fes = {}
        self.M, self.K, self.B = {}, {}, {}
        self.C, self.D = {}, {}
        self._fes_global = None
        self.M_global = None
        self.K_global = None
        self.B_global = None
        self.C_global = None
        self.D_global = None
        self._global_matrices_assembled = False
        self._per_domain_matrices_assembled = False
        self.port_solver = None
        self.port_modes = None
        self.port_basis = None
        self._n_modes_per_port = None
        self._nportmodes_spec = None
        self._qtem_ports = self._qtem_conductor_bbnd = self._qtem_voltage_path = None
        self._eigenvalues_cache = {}
        self._eigenvectors_cache = {}

    def _new_port_solver(self) -> PortEigenmodeSolver:
        """Port solver for the current mesh/order/bc, with the port media set.

        Every construction must go through here: a port solver without
        ``port_media_eps`` treats dielectric-filled ports as vacuum.
        """
        ps = PortEigenmodeSolver(self._mesh, self.order, self.bc,
                                 nedelec=self.nedelec,
                                 mode_source=self.port_mode_source,
                                 mode_source_internal=self.port_mode_source_internal)
        self._attach_port_media(ps)
        return ps

    def _attach_port_media(self, ps: PortEigenmodeSolver) -> None:
        """Give the port solver the eps_r / mu_r of the medium at each port face."""
        ps.port_media_eps = self._compute_port_media_eps('eps_r')
        ps.port_media_mu = self._compute_port_media_eps('mu_r')

    def _reconstruct_fes(self) -> None:
        """
        Reconstruct the Finite Element Space (FES) for each domain.
        
        This is called automatically when the mesh is set, ensuring that
        per-domain snapshots can be visualized even after a project reload.
        """
        if self._mesh is None:
            self._fes = {}
            return

        for domain in self.domains:
            try:
                # A domain may map to several mesh materials (e.g. a split
                # sub-domain 'subdomain1' covers 'subdomain1/vacuum' and
                # 'subdomain1/ceramic').  Build the region from the actual
                # material list so the FES is non-empty for prefixed names.
                mesh_mats = self._get_domain_mesh_materials(domain) or [domain]
                region = self._mesh.Materials(region_pattern(mesh_mats))
                fes = HCurl(
                    self._mesh,
                    order=self.order,
                    **hcurl_flags(self.nedelec),
                    dirichlet=self.bc,
                    definedon=region,
                    complex=self._is_lossy(),
                )
                self._fes[domain] = fes
            except Exception as e:
                pr.warning("Could not rebuild the finite element space of a domain",
                           context=(self._subject(), domain), exc=e)

    def _validate_boundary_conditions(self) -> None:
        """
        Validate that boundary conditions are properly set.

        Issues warnings (not errors) for common misconfigurations so that
        the user can fix them before calling :meth:`solve`.
        """
        if self.mesh is None:
            return

        boundaries = list(self.mesh.GetBoundaries())
        ports = [b for b in boundaries if is_port_name(b)]
        unnamed = [b for b in boundaries if b in ('', None)]
        unique_boundaries = sorted(set(b for b in boundaries if b))
        not_ports = sorted({b for b in boundaries
                            if b and 'port' in b.lower() and not is_port_name(b)})
        found = Item('boundaries', ', '.join(unique_boundaries) or 'none')
        if not_ports:
            pr.warning(
                f"{listed(not_ports)} will not be {'a port' if len(not_ports) == 1 else 'ports'}",
                context=self._subject(),
                hint="The name of a port starts with 'port': 'port1', or 'port1_air' for one "
                     "face of a port made of several.")

        if not ports:
            pr.warning(
                "The mesh has no ports", context=self._subject(), items=[found],
                note="A solve computes the Z- and S-parameters between ports, so it needs "
                     "one at least.",
                hint="Call `geo.define_ports(zmin=True, zmax=True)`, then "
                     "`geo.generate_mesh()`.")

        if unnamed:
            pr.warning(
                f"{plural(len(unnamed), 'boundary face has', 'boundary faces have')} no name",
                context=self._subject(), items=[found],
                note="A face without a name is not treated as a conducting wall.",
                hint="Call `geo.define_ports()`, then `geo.generate_mesh()`.")

        if self.bc in (None, ''):
            pr.warning(
                "No boundary is a conducting wall", context=self._subject(),
                items=[found, ('bc', self.bc)],
                hint="Call `geo.define_ports()`, which makes walls of the outer faces, then "
                     "`geo.generate_mesh()`.")

    def _typed(self) -> str:
        """How this solver is typed: ``proj.fds``, or ``fds`` without a project."""
        return 'proj.fds' if self._project_path else 'fds'

    def _subject(self) -> str:
        """What a message about this solver names: its project, else its geometry."""
        return (self._project_name or (Path(self._project_path).name if self._project_path
                                       else type(self.geometry).__name__))

    # === BaseEMSolver abstract implementations ===

    # --- Result-object navigation (additive, lazy-cached) ---

    @property
    def fom(self):
        """
        Global FOM result for this solver as a :class:`~solvers.results.FOMResult`.

        Returns the coupled (global) solve result for single-solid structures,
        or the coupled global solve for multi-solid structures.

        Requires that :meth:`solve` has been called first.

        Example
        -------
        >>> fig, ax = fds.fom.plot_s()
        >>> fig, ax = fds.fom.rom.plot_s(ax=ax)
        """
        if self._fom_cache is None:
            if self._Z_matrix is None:
                raise self._no_fom()
            from cavsim3d.solvers.results import build_fom_result
            self._fom_cache = build_fom_result(self, domain='global')
        return self._fom_cache

    def _no_fom(self, error=RuntimeError, what: str = "No full-order results yet") -> Exception:
        """Why there is no result for the whole model, and the call that makes it."""
        typed = self._typed()
        if self._Z_per_domain or self._foms_cache is not None or self._netlist_foms is not None:
            parts = 'parts' if self._netlist_foms is not None else 'domains'
            whole = ('' if self._netlist_foms is not None else
                     f"; `{typed}.solve(..., per_domain=False)` solves the whole model as one")
            return error(pr.error_text(
                f"The {parts} were solved one by one: there is no result for the whole model",
                context=self._subject(),
                hint=f"`{typed}.foms` holds the results of each{whole}."))
        return self._need(what, SOLVE.format(fds=typed), error=error)

    @property
    def foms(self):
        """
        Per-domain FOM results as a :class:`~solvers.results.FOMCollection`.

        For **multi-solid** (compound) structures this is the per-solid FOM
        collection (requires ``solve(per_domain=True)``).  For an assembly
        NETLIST (components with repeat counts and/or imported projects) it is
        the per-component FOM stage — same fluent chain:
        ``fds.foms.reduce(tol).concatenate()``.

        Example
        -------
        >>> fds.foms[0].plot_s()            # first domain
        >>> fds.foms.concat.plot_s()        # concatenated FOM
        >>> fds.foms.roms.concat.rom.plot_s()  # full chain
        """
        if self._netlist_foms is not None:
            return self._netlist_foms
        asm = self._netlist_assembly()
        if asm is not None:
            # a reopened project: the sections it solved are on disk
            if self._restore_netlist_foms(asm) is not None:
                return self._netlist_foms
            typed = self._typed()
            raise self._need(
                "The parts have no full-order results yet", SOLVE.format(fds=typed),
                note=f"It solves each part once, or reads the results of an imported one; "
                     f"`{typed}.foms.reduce(tol=1e-6).concatenate()` then joins them.")
        if self._foms_cache is None:
            self._foms_cache = build_fom_collection(self)
        return self._foms_cache

    @property
    def fes(self):
        """Convenience access to the global Finite Element Space."""
        return self._fes_global

    def _sync_and_validate_mesh(self) -> None:
        """Adopt the geometry's mesh if the solver has none; fail if still none.

        Also re-initializes the port solver when the mesh exists but the
        solver state was cleared (e.g. after a reload).
        """
        geo = self.geometry
        if (self.mesh is None and geo is not None and geo.mesh is None
                and getattr(geo, 'mesh_on_demand', False)):
            # Geometries that are built without a mesh (the bodies of
            # revolution) are meshed here with their own settings if
            # generate_mesh() was never called.
            pr.info(f"no mesh yet: made with maxh={geo.maxh} m "
                    "(`generate_mesh()` before solving chooses the mesh)")
            geo.generate_mesh(**self._beam_mesh_kwargs())
        if self.mesh is None and self.geometry and self.geometry.mesh:
            self.mesh = self.geometry.mesh
            # Sync back to the project for consistency and auto-save.
            if hasattr(self, '_project_ref') and self._project_ref:
                self._project_ref.mesh = self.mesh

        if self.mesh is None:
            geo = 'proj' if self._project_path else 'geometry'
            raise self._need("No mesh yet", f"{geo}.generate_mesh(maxh=...)")

        if self.port_solver is None:
            self.port_solver = self._new_port_solver()
        else:
            # materials may have been (re)assigned since the solver was built
            self._attach_port_media(self.port_solver)

    def _take_geometry_mesh(self) -> None:
        """Take the mesh and the walls of a geometry that changed since the last
        mesh; the results of the earlier one are dropped."""
        geo = self.geometry
        stale = geo.mesh is None or geo.mesh is self._mesh
        if stale and getattr(geo, 'mesh_on_demand', False):
            geo.generate_mesh(**self._beam_mesh_kwargs())
        elif stale:
            raise self._need("The geometry changed and has no new mesh yet",
                             f"{'proj' if self._project_path else 'geometry'}"
                             ".generate_mesh(maxh=...)")
        self._discard_results()
        self.mesh = geo.mesh
        if self._project_ref is not None:
            self._project_ref._mesh = geo.mesh       # saved with the new results
        self._validate_boundary_conditions()

    def _apply_order_change(self, order: Optional[int],
                            nedelec: Optional[str] = None) -> None:
        """Switch FE order and/or Nedelec kind: rebuild FE spaces, port solver
        and matrices."""
        new_order = order is not None and order != self.order
        new_kind = nedelec is not None and nedelec != self.nedelec
        if not (new_order or new_kind):
            return
        if new_order:
            self.order = order
        if new_kind:
            self.nedelec = nedelec
        if self.mesh is not None:
            # What was asked of the ports survives an order change.
            asked = (self._nportmodes_spec, self._n_modes_per_port,
                     self._qtem_ports, self._qtem_conductor_bbnd, self._qtem_voltage_path)
            self._reset_discretisation()
            (self._nportmodes_spec, self._n_modes_per_port,
             self._qtem_ports, self._qtem_conductor_bbnd, self._qtem_voltage_path) = asked
            self._reconstruct_fes()
            self.port_solver = self._new_port_solver()

    @staticmethod
    def _validate_sweep(fmin, fmax, nsamples) -> int:
        """Reject frequency sweeps the solver cannot handle; ``nsamples`` as int."""
        return validate_sweep(fmin, fmax, nsamples)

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
        Solve frequency sweep.

        Supports passing arguments directly or via a 'config' dictionary.
        Individual keyword arguments override the config dictionary.

        Each finished frequency sample is written to ``fds/checkpoint/``; an
        interrupted sweep resumes when ``solve()`` is called again with the
        same request (only the missing samples are computed).

        A compound model is solved domain by domain (``per_domain=True``, the
        default) or as one system (``per_domain=False``).  Both results of the
        same request are kept side by side: asking for the one that is missing
        solves for it and leaves the other.

        Parameters
        ----------
        fmin : float, optional
            Minimum frequency in GHz
        fmax : float, optional
            Maximum frequency in GHz
        nsamples : int, optional
            Number of frequency samples
        config : dict, optional
            Dictionary containing solve parameters
        **kwargs :
            Individual solve parameters (order, nportmodes, store_snapshots, etc.).
            ``nedelec='first'`` (default) or ``'second'`` selects the Nedelec
            element kind: ``'first'`` has the same curls as ``'second'`` with
            about a third fewer unknowns at order 2 (see
            :mod:`cavsim3d.solvers.nedelec`).  A project saved without the
            setting was computed with ``'second'`` and keeps it.
        """
        # 1. Merge config and kwargs
        cfg = (config or {}).copy()
        cfg.update(kwargs)
        check_solve_options(cfg, FOM_SOLVE_OPTIONS, where="fds.solve()")

        # 2. Extract core parameters with defaults
        fmin = fmin if fmin is not None else cfg.get('fmin')
        fmax = fmax if fmax is not None else cfg.get('fmax')
        nsamples = nsamples if nsamples is not None else cfg.get('nsamples', 100)

        # Validate mandatory frequency range
        if fmin is None or fmax is None:
            raise ValueError("fmin and fmax must be provided (either directly or via config).")
        nsamples = self._validate_sweep(fmin, fmax, nsamples)

        # Assembly NETLIST: per-component FOM stage (each unique component is
        # run once or loaded from its saved project; imported components are
        # never recomputed).  Continue with fds.foms.reduce(tol).concatenate().
        asm_netlist = self._netlist_assembly()
        if asm_netlist is not None:
            cfg['fmin'], cfg['fmax'], cfg['nsamples'] = fmin, fmax, nsamples
            return self._solve_netlist(asm_netlist, cfg)

        # 3. Extract other options from merged cfg
        order = cfg.get('order')
        nedelec = cfg.get('nedelec')
        if nedelec is not None:
            check_kind(nedelec)
        nportmodes = cfg.get('nportmodes')
        store_snapshots = cfg.get('store_snapshots', True)
        compute_s_params = cfg.get('compute_s_params', True)
        global_method = cfg.get('global_method', 'coupled')
        # The domains one by one, or the whole model (None: see _asked_per_domain)
        per_domain_option = cfg.get('per_domain')
        if per_domain_option is None and global_method is None:
            per_domain_option = True
        solver_type = cfg.get('solver_type', 'auto')
        iterative_opts = cfg.get('iterative_opts')
        # rerun: None (default) = reuse results for the SAME request and
        # recompute automatically when anything that affects them changed;
        # True = always recompute; False = keep stored results regardless.
        rerun = cfg.get('rerun', None)
        # None: as set for the session (cavsim3d.set_verbose)
        verbose = cfg.get('verbose')

        # Port settings (None: not named; see _take_port_settings).
        # impedance_reference, for TEM ports: 'line' (CST's default, and the only one that
        # reproduces CST's Z-matrix) or 'wave' (the historical behaviour). TE/TM always use
        # the wave impedance -- they have no unique voltage/current, and CST reports no line
        # impedance for them. qTEM ports already use their power-voltage line impedance.
        # qtem_*: quasi-TEM ports (microstrip, inhomogeneous cross-sections); ports with a
        # non-uniform permittivity become quasi-TEM even if not listed
        # (_build_qtem_solve_kwargs).
        port_settings = {option: cfg.get(option) for option in self.PORT_SETTINGS}
        reference = port_settings['impedance_reference']
        if reference not in (None, 'line', 'wave'):
            raise ValueError(
                f"impedance_reference must be 'line' or 'wave', got {reference!r}")
        for val in (port_settings['mode_source'], port_settings['mode_source_internal']):
            if val not in (None, 'analytic', 'numeric'):
                raise ValueError(f"mode_source must be 'analytic' or 'numeric', got {val!r}")

        log_path = None
        if self._project_path:
            log_path = Path(self._project_path) / "fds" / "solve.log"
            self._log_path = str(log_path)

        with pr.logged(log_path, verbose):
            # --- Config comparison + rerun policy ---
            # diffs: the stored results are of another request.  missing, beam: they
            # are of this one, but do not hold all that it asks for.
            diffs, missing, beam = [], [], []
            geometry_changed = bool(self._geometry_diffs())
            if rerun is not True:
                if self._loaded_config:
                    diffs = self._compare_loaded_config(fmin, fmax, nsamples,
                                                        order, nportmodes, nedelec)
                elif self._has_valid_results():
                    diffs = self._compare_current_sweep(fmin, fmax, nsamples,
                                                        order, nportmodes, nedelec)
                diffs += self._port_setting_diffs(port_settings)
            anew = rerun is True or (rerun is None and bool(diffs))
            per_domain = self._asked_per_domain(per_domain_option, anew)
            if rerun is not True:
                missing = self._missing_results(per_domain, cfg)
                beam = self._beam_diffs(per_domain, fields=bool(cfg.get('store_snapshots')))
            differs = diffs + missing + beam

            if rerun is False or (rerun is None and not differs):
                cached = self._cached_results_or_none(
                    differs, compute_s_params, per_domain, global_method)
                if cached is not None:
                    return cached
            if beam and not (diffs or missing):
                # Only the beam is new: keep the port results, add its columns
                if self._port_snapshots_available(self._systems(per_domain)):
                    with live.progress('Frequency domain', self._subject()) as run:
                        results = self._solve_beam_only(
                            per_domain, store_snapshots, solver_type,
                            self._merge_iterative_opts(iterative_opts), compute_s_params)
                        run.summary(sweep_text(self.frequencies),
                                    "the beam only, the port results are kept")
                    return results
                pr.info("the port solutions were not stored (`store_snapshots=False`): the beam "
                        "needs them, so everything is solved again")
            # Results of the other kind stay beside the new ones: they answer the same
            # request, with the port modes and the references of the new solve.
            other = self._holds(not per_domain)
            keep = (other and not anew and bool(self.port_modes)
                    and self._z_reference == self.Z_REFERENCE_VERSION)
            stored = (self._has_valid_results()
                      or (self._loaded_config or {}).get('fmin') is not None)
            only_new = keep and not self._holds(per_domain)       # nothing is solved again
            if rerun is None and differs and stored and not only_new:
                pr.notice("The request differs from the stored results: solving again",
                          context=self._subject(), items=self._diff_items(differs),
                          note="" if keep or not other else "This drops the stored results "
                          f"of the {'whole model' if per_domain else 'domains'}.",
                          hint="`rerun=False` keeps the stored results.")

            with live.progress('Frequency domain', self._subject()) as run:
                # --- Mesh synchronization and validation ---
                if geometry_changed:
                    self._take_geometry_mesh()
                self._sync_and_validate_mesh()
                per_domain = self._asked_per_domain(per_domain_option, anew)  # of this mesh
                replaced = per_domain if keep else None        # as _clear_results() takes it

                if rerun is True or differs:
                    self._discard_results(replaced)
                if rerun is True:
                    # a forced recompute also ignores samples of an interrupted sweep
                    from cavsim3d.solvers.sweep_checkpoint import clear_checkpoints
                    clear_checkpoints(self._checkpoint_root())

                self._apply_order_change(order, nedelec)

                if not keep:
                    self.frequencies = np.linspace(fmin, fmax, nsamples) * 1e9
                    self._take_port_settings(port_settings)

                # Merge iterative options with defaults
                iter_opts = self._merge_iterative_opts(iterative_opts)

                # Normalize options for single-domain structures
                if not self.is_compound:
                    global_method = 'coupled'

                # Only the coupled global solve exists (or None for per-domain only)
                if global_method is not None and global_method != 'coupled':
                    raise ValueError(
                        f"Unknown global_method '{global_method}'. "
                        f"Use 'coupled' or None."
                    )

                # Validate options
                if global_method is None and not per_domain:
                    raise ValueError(
                        "At least one of 'per_domain=True' or 'global_method' must be specified."
                    )

                # Ensure required matrices are assembled
                self._ensure_matrices_assembled(per_domain, global_method, nportmodes=nportmodes)

                # Clear previous results
                self._clear_results(replaced)

                try:
                    # Solve per-domain if requested
                    if per_domain:
                        self._solve_per_domain(store_snapshots,
                                               solver_type=solver_type,
                                               iter_opts=iter_opts)
                    else:
                        self._solve_global_coupled(store_snapshots,
                                                   solver_type=solver_type,
                                                   iter_opts=iter_opts)
                        self._current_global_method = 'coupled'

                    # Compute S-parameters from Z
                    if compute_s_params and per_domain:
                        self._compute_per_domain_s_from_z()
                    elif compute_s_params:
                        self._compute_s_from_z()
                    if self._current_global_method == 'coupled':
                        # Keep the coupled caches identical to the reported result
                        # (_compute_s_from_z rescales TEM ports to the line reference).
                        self._Z_global_coupled = self._Z_matrix
                        self._S_global_coupled = self._S_matrix
                    if self.beam_setup is not None:
                        self._compute_beam_tilde(per_domain, compute_s_params)
                except BaseException:
                    self._clear_results(replaced)   # a part of the results is no result
                    raise

                self._invalidate_cache()

                # Record in solver history
                self._solved_signature = self._material_signature()
                self._note_geometry(keep_mesh=True)
                self._loaded_config = None       # the results are now this solve's
                self._solver_history.append({
                    'op': 'solve',
                    'fmin': fmin,
                    'fmax': fmax,
                    'nsamples': nsamples,
                    'solver_type': solver_type,
                    'global_method': global_method,
                    'per_domain': per_domain,
                    'timestamp': datetime.now().isoformat(),
                })

                self._persist()
                # the complete results are saved: the per-sample checkpoint is spent
                # (a redirected one is cleared by its owner once it has staged them)
                if getattr(self, '_checkpoint_dir', None) is None:
                    from cavsim3d.solvers.sweep_checkpoint import clear_checkpoints
                    clear_checkpoints(self._checkpoint_root())

                run.summary(*self._solve_summary(per_domain))
                return self._build_results_dict(compute_s_params, per_domain, global_method)

    def _solve_summary(self, per_domain: bool) -> List[str]:
        """What the line of a finished solve says, of the domains or of the whole model."""
        size = (sum(self._fes[d].ndof for d in self._Z_per_domain if d in self._fes)
                if per_domain else getattr(self._fes_global, 'ndof', 0))
        return [sweep_text(self.frequencies),
                plural(len(self._Z_per_domain), "domain") if per_domain else "",
                modes_text(self._n_port_modes() if per_domain
                           else self._n_port_modes_of('global')),
                f"{size:,} unknowns" if size else "",
                "with the beam" if self.beam_setup is not None else "",
                "" if not self._holds(not per_domain) else
                f"the results of the {'whole model' if per_domain else 'domains'} are kept"]

    # ====Eigenmode ====
    DEFAULT_MIN_EIGENVALUE = MIN_EIGENVALUE  # omega^2 of 1 MHz: below is static

    @staticmethod
    def _filter_eigenvalues(
        eigenvalues: np.ndarray,
        eigenvectors: Optional[np.ndarray] = None,
        filter_static: bool = True,
        min_eigenvalue: float = None,
        n_modes: int = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Filter and sort eigenvalues (and optionally eigenvectors).

        Parameters
        ----------
        eigenvalues : ndarray
            Raw eigenvalues
        eigenvectors : ndarray, optional
            Raw eigenvectors. Shape (ndof, k)
        filter_static : bool
            If True, remove static modes (eigenvalues <= min_eigenvalue)
        min_eigenvalue : float, optional
            Threshold for static mode filtering
        n_modes : int, optional
            Return only first n_modes eigenvalues

        Returns
        -------
        filtered : ndarray or tuple
            Filtered eigenvalues, or (eigenvalues, eigenvectors) if eigenvectors provided
        """
        if min_eigenvalue is None:
            min_eigenvalue = FrequencyDomainSolver.DEFAULT_MIN_EIGENVALUE

        # Sort eigenvalues
        idx_sorted = np.argsort(np.real(eigenvalues))
        eigs_sorted = np.real(eigenvalues[idx_sorted])

        # Filter static modes
        if filter_static:
            mask = eigs_sorted > min_eigenvalue
            idx_sorted = idx_sorted[mask]
            eigs_sorted = eigs_sorted[mask]

        # Limit to n_modes
        if n_modes is not None and len(eigs_sorted) > n_modes:
            idx_sorted = idx_sorted[:n_modes]
            eigs_sorted = eigs_sorted[:n_modes]

        if eigenvectors is not None:
            vecs_filtered = eigenvectors[:, idx_sorted]
            return eigs_sorted, vecs_filtered
        
        return eigs_sorted

    def _save_eigenmodes_or_warn(self) -> None:
        if not self._project_path:
            return                      # a solver without a project keeps them in memory
        try:
            self.save_eigenmodes(auto_compute=False)
        except Exception as exc:
            pr.warning("Could not save the eigenmodes", context=self._subject(), exc=exc)

    def calculate_resonant_modes(
        self,
        domain: str = None,
        filter_static: bool = True,
        min_eigenvalue: float = None,
        n_modes: int = None,
        sigma: float = None
    ) -> Union[Tuple[np.ndarray, np.ndarray], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """
        Compute eigenvalues and eigenvectors from generalized eigenvalue problem K x = λ M x.

        Parameters
        ----------
        domain : str, optional
            Specific domain or 'global'. If None, returns all domains + global.
        filter_static : bool
            If True (default), remove static modes (eigenvalues <= min_eigenvalue)
        min_eigenvalue : float, optional
            Threshold (omega^2) for static mode filtering. Default: omega^2 of 1 MHz
        n_modes : int, optional
            Number of eigenvalues to return (after filtering)
        sigma : float, optional
            Shift (in omega^2) for shift-invert mode; modes nearest to it are
            found. Default: the centre of the solved band, or ~c0/L from the
            model size when nothing has been solved yet.

        Returns
        -------
        modes : tuple or dict
            Tuple of (eigenvalues, eigenvectors) if domain is specified.
            Dict mapping domain names to (eigenvalues, eigenvectors) if domain is None.
        """
        # A single-domain structure only assembles the global system, so its
        # domain name and 'global' denote the same (K, M).
        single = self.n_domains == 1 and self.M_global is not None
        if domain is None and single:
            res = self.calculate_resonant_modes(domain='global', filter_static=filter_static,
                                               min_eigenvalue=min_eigenvalue, n_modes=n_modes, sigma=sigma)
            return {self.domains[0]: res, 'global': res}
        if single and domain == self.domains[0] and domain not in self.M:
            domain = 'global'

        self._check_materials()

        # Check cache first
        cache_key = f"{domain}_{filter_static}_{min_eigenvalue}_{n_modes}_{sigma}"
        if domain is not None and cache_key in self._resonant_mode_cache:
            return self._resonant_mode_cache[cache_key]

        # Check if matrices are available
        has_global = self.M_global is not None
        if not self.M and not has_global:
            raise self._no_matrices()

        def compute_eigs(M_mat, K_mat, fes, label: str) -> Tuple[np.ndarray, np.ndarray]:
            """Shift-invert eigenpairs of one domain/global system (free DOFs)."""
            freedofs = fes.FreeDofs()
            free_idx = np.array([i for i in range(fes.ndof) if freedofs[i]], dtype=np.int64)
            if len(free_idx) == 0:
                pr.warning("Every unknown lies on a conducting wall: there are no modes",
                           context=(self._subject(), label))
                return np.array([]), np.zeros((fes.ndof, 0))
            return self._compute_eigenpairs_sparse(
                M_mat, K_mat, free_idx, fes.ndof, n_modes=n_modes or 50, sigma=sigma,
                label='' if label == 'global' else label)

        def process_modes(raw_eigs: np.ndarray, raw_vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            """Apply filtering to raw eigenvalues and eigenvectors."""
            if len(raw_eigs) == 0:
                return raw_eigs, raw_vecs
            return self._filter_eigenvalues(raw_eigs, raw_vecs, filter_static, min_eigenvalue, n_modes)

        # Handle specific domain request
        if domain is not None:
            if domain == 'global':
                if not has_global:
                    raise self._need(
                        "The matrices of the whole model are not assembled",
                        f"{self._typed()}.assemble_matrices(assemble_global=True)",
                        error=ValueError)
                raw_eigs, raw_vecs = compute_eigs(self.M_global, self.K_global, self._fes_global, 'global')
            elif domain in self.M:
                raw_eigs, raw_vecs = compute_eigs(self.M[domain], self.K[domain], self._fes[domain], domain)
            else:
                available = list(self.M.keys()) + (['global'] if has_global else [])
                raise KeyError(f"Domain '{domain}' not found. Available: {available}")

            res = process_modes(raw_eigs, raw_vecs)
            self._resonant_mode_cache[cache_key] = res

            # Sync with standard eigen cache so save_eigenmodes works
            if len(res) == 2:
                self._init_eigen_cache()
                self._eigenvalues_cache[domain] = res[0]
                self._eigenvectors_cache[domain] = res[1]
                self._save_eigenmodes_or_warn()

            return res

        # Return all available
        results = {}

        # Per-domain resonant modes
        for d in self.domains:
            if d in self.M and d in self._fes:
                raw_eigs, raw_vecs = compute_eigs(self.M[d], self.K[d], self._fes[d], d)
                results[d] = process_modes(raw_eigs, raw_vecs)

        # Global resonant modes
        if has_global and self._fes_global is not None:
            raw_eigs, raw_vecs = compute_eigs(self.M_global, self.K_global, self._fes_global, 'global')
            results['global'] = process_modes(raw_eigs, raw_vecs)

        # Sync all with standard eigen cache and save
        self._init_eigen_cache()
        for d, res in results.items():
            if len(res) == 2:
                self._eigenvalues_cache[d] = res[0]
                self._eigenvectors_cache[d] = res[1]
        self._save_eigenmodes_or_warn()

        return results

    def get_resonant_frequencies(
            self,
            domain: str = None,
            n_modes: int = None,
            fmin: float = None,
            filter_static: bool = True
    ) -> np.ndarray:
        """
        Get resonant frequencies from eigenvalues.

        Parameters
        ----------
        domain : str, optional
            Specific domain or 'global'. Default: 'global' if available.
        n_modes : int, optional
            Number of modes to return
        fmin : float, optional
            Minimum frequency in GHz. Modes below this are filtered out.
            Default: 1 MHz (see core.constants.STATIC_MODE_CUTOFF_HZ)
        filter_static : bool
            If True (default), remove static modes (f ≈ 0).
            When fmin is specified, this is automatically True.

        Returns
        -------
        frequencies : ndarray
            Resonant frequencies in Hz, sorted ascending
        """
        # Default to global if available
        if domain is None:
            if self.M_global is not None:
                domain = 'global'
            elif self.n_domains == 1:
                domain = self.domains[0]

        # Convert fmin (GHz) to min_eigenvalue (ω²)
        # ω² = (2π * f)² where f is in Hz
        if fmin is not None:
            fmin_hz = fmin * 1e9
            min_eigenvalue = (2 * np.pi * fmin_hz) ** 2
            filter_static = True  # Implied when fmin is set
        else:
            min_eigenvalue = self.DEFAULT_MIN_EIGENVALUE if filter_static else None

        # Convert fmin to sigma for shift-invert (target slightly below fmin)
        if fmin is not None:
            # Use fmin as the shift point for eigenvalue search
            sigma = (2 * np.pi * fmin * 1e9) ** 2
        else:
            sigma = None

        modes = self.calculate_resonant_modes(
            domain=domain,
            filter_static=filter_static,
            min_eigenvalue=min_eigenvalue,
            n_modes=None,  # Don't limit here, do it after freq conversion
            sigma=sigma
        )

        if isinstance(modes, dict):
            # If dict, prefer global, else combine all
            if 'global' in modes:
                all_eigs = modes['global'][0]
            else:
                all_eigs = np.concatenate([v[0] for v in modes.values()])
        else:
            all_eigs = modes[0]

        # Convert to frequencies
        eigs_pos = all_eigs[all_eigs > 0]
        freqs = np.sqrt(eigs_pos) / (2 * np.pi)
        freqs = np.sort(freqs)

        if n_modes is not None:
            freqs = freqs[:n_modes]

        return freqs

    def reset(self) -> None:
        """Reset solver state, clearing all results but keeping geometry."""
        self._drop_results()
        live.line('Frequency domain', self._subject(),
                  "results cleared, the matrices are kept")

    def _drop_results(self) -> None:
        self._clear_results()
        self._netlist_foms = None
        self.frequencies = None
        self._invalidate_cache()

    def full_reset(self) -> None:
        """Full reset including matrices."""
        self._drop_results()

        # FE spaces, K/M/B and the loss matrices C/D, assembly flags, port
        # solver and port modes (rebuilt by the next solve)
        self._reset_discretisation()

        live.line('Frequency domain', self._subject(), "results and matrices cleared")

    def __repr__(self) -> str:
        solved = (sweep_text(self.frequencies) if self.frequencies is not None
                  else "not solved")
        return f"<FrequencyDomainSolver of {self._subject()}: {solved}>"
