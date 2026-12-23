"""Joining the parts: connections, their checks, and the coupled matrices."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple, Dict, Optional
import time
import numpy as np
import scipy.linalg as sl
from cavsim3d.core.constants import Z0
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import plural
from cavsim3d.utils.views import modes_text
from cavsim3d.solvers.concat.netlist import Conn, ConnSigns

if TYPE_CHECKING:
    from cavsim3d.solvers.concatenation import ConcatenatedSystem


class CouplingMixin:
    """Joining the parts: connections, their checks, and the coupled matrices."""

    def _validate_mode_counts(self) -> None:
        """Record a representative modes-per-port scalar.

        Per-port mode counts may now differ between ports and structures
        (e.g. a TEM port with one mode next to a TE port with several), so
        this no longer requires a uniform count.  ``_n_modes_per_port`` is
        kept only as a back-compat scalar (the most common per-port count);
        the authoritative per-port layout lives in ``port_to_mode_range`` and
        each structure's ``port_mode_pairs``.
        """
        if not self.structures:
            self._n_modes_per_port = 1
            return

        from collections import Counter
        counts = Counter()
        for struct in self.structures:
            for _port, modes in self._struct_modes_by_port(struct).items():
                counts[len(modes)] += 1
        # Most common per-port mode count (fallback to 1).
        self._n_modes_per_port = counts.most_common(1)[0][0] if counts else 1

    @staticmethod
    def _struct_modes_by_port(struct) -> Dict[str, list]:
        """{port: [mode_idx, ...]} for a structure, honouring per-port counts."""
        from collections import defaultdict
        by_port = defaultdict(list)
        for port, mode_idx in struct.port_mode_pairs:
            by_port[port].append(mode_idx)
        return by_port

    @staticmethod
    def _default_impedance(port: str, mode: int, freq: float) -> complex:
        return Z0

    def _assign_global_port_modes(self) -> None:
        """Assign global indices to each (structure, port, mode) combination."""
        offset = 0

        # (struct_idx, port_name, mode_idx) -> global_index
        self.port_mode_map: Dict[Tuple[int, str, int], int] = {}
        # global_index -> (struct_idx, port_name, mode_idx)
        self._global_to_local: Dict[int, Tuple[int, str, int]] = {}
        # (struct_idx, port_name) -> (start_global_idx, n_modes)
        self.port_to_mode_range: Dict[Tuple[int, str], Tuple[int, int]] = {}

        for struct_idx, struct in enumerate(self.structures):
            # Group the structure's (port, mode) pairs by port, preserving order,
            # so each port may carry a different number of modes.
            from collections import defaultdict
            modes_by_port: "dict[str, list]" = defaultdict(list)
            for port, mode_idx in struct.port_mode_pairs:
                modes_by_port[port].append(mode_idx)

            for port, mode_list in modes_by_port.items():
                start_idx = offset
                for mode_idx in mode_list:
                    self.port_mode_map[(struct_idx, port, mode_idx)] = offset
                    self._global_to_local[offset] = (struct_idx, port, mode_idx)
                    offset += 1
                self.port_to_mode_range[(struct_idx, port)] = (start_idx, len(mode_list))

        self.n_total_port_modes = offset

    def _compute_dof_offsets(self) -> None:
        """Compute DOF offsets for stacking structure solutions."""
        self._structure_dof_offsets: List[int] = []
        self._structure_full_dof_offsets: List[int] = []

        reduced_offset = 0
        full_offset = 0

        for struct in self.structures:
            self._structure_dof_offsets.append(reduced_offset)
            self._structure_full_dof_offsets.append(full_offset)
            reduced_offset += struct.r
            full_offset += (struct.n_full or struct.r)

        self._total_stacked_dofs = reduced_offset
        self._total_full_dofs = full_offset

    # =========================================================================
    # Connection Definition
    # =========================================================================

    def define_connections(
        self,
        connections: List[Conn],
        connection_signs: Optional[List[ConnSigns]] = None,
        validate: bool = True,
    ) -> "ConcatenatedSystem":
        """
        Define internal port connections.

        Parameters
        ----------
        connections : list
            List of ((structA, portA), (structB, portB)) tuples.
            All modes of connected ports are coupled mode-by-mode.
        connection_signs : list, optional
            Per-connection signs (signA, signB). Default: (+1, -1) for each.
        validate : bool
            Perform sanity checks if True.

        Returns
        -------
        self : ConcatenatedSystem
            For method chaining.
        """
        self.connections = list(connections)
        self.n_connections = len(self.connections)

        if connection_signs is None:
            self._connection_signs = [(+1.0, -1.0)] * self.n_connections
        else:
            if len(connection_signs) != self.n_connections:
                raise ValueError(
                    f"connection_signs length ({len(connection_signs)}) must match "
                    f"number of connections ({self.n_connections})."
                )
            self._connection_signs = [(float(a), float(b)) for a, b in connection_signs]

        # Identify internal vs external port-modes
        internal_set = set()
        for (sA_idx, pA), (sB_idx, pB) in self.connections:
            if validate:
                self._validate_connection((sA_idx, pA), (sB_idx, pB))

            # Couple all modes of the connected (interface) ports; both sides
            # carry the same number of modes (checked in _validate_connection).
            n_modes_conn = self.port_to_mode_range[(sA_idx, pA)][1]
            for mode_idx in range(n_modes_conn):
                internal_set.add(self.port_mode_map[(sA_idx, pA, mode_idx)])
                internal_set.add(self.port_mode_map[(sB_idx, pB, mode_idx)])

        self._internal_port_modes = sorted(internal_set)
        self._external_port_modes = sorted(set(range(self.n_total_port_modes)) - internal_set)
        self._n_internal = len(self._internal_port_modes)
        self._n_external = len(self._external_port_modes)

        # Build permutation matrix: reorder to [internal | external]
        perm = self._internal_port_modes + self._external_port_modes
        P = np.zeros((self.n_total_port_modes, self.n_total_port_modes))
        for new_pos, old_pos in enumerate(perm):
            P[new_pos, old_pos] = 1.0
        self._permutation = P

        # Build external port naming.  Number the distinct external ports
        # sequentially (in their global order) so each external (struct, port)
        # gets one port number regardless of how many modes it has.
        self._external_port_mode_names = []
        self._external_port_mode_map = {}
        _port_number: Dict[Tuple[int, str], int] = {}
        _next_num = 1
        for global_idx in self._external_port_modes:
            struct_idx, orig_port, mode_idx = self._global_to_local[global_idx]
            key = (struct_idx, orig_port)
            if key not in _port_number:
                _port_number[key] = _next_num
                _next_num += 1
            new_name = f"port{_port_number[key]}({mode_idx + 1})"
            self._external_port_mode_names.append((orig_port, mode_idx))
            self._external_port_mode_map[new_name] = (struct_idx, orig_port, mode_idx)
        self._n_external_ports = len(_port_number)

        # Reverse map so the structure-qualified keys used by
        # _port_mode_order ("s0:port2") can be resolved back to the external
        # port name ("port2(1)").
        self._local_to_external = {
            loc: name for name, loc in self._external_port_mode_map.items()
        }

        # Ordered (port_key, mode_idx) for the coupled Z/S matrix columns, used
        # by the base _build_dicts to label parameters correctly when ports
        # have different numbers of modes.  The composite key keeps each
        # external (structure, port) distinct so it maps to one port number.
        self._port_mode_order = [
            (f"s{si}:{op}", mi)
            for gidx in self._external_port_modes
            for (si, op, mi) in (self._global_to_local[gidx],)
        ]

        if validate:
            self._validate_connections()

        return self

    def _validate_connection(self, portA: Tuple[int, str], portB: Tuple[int, str]) -> None:
        """Validate a single connection."""
        sA_idx, pA = portA
        sB_idx, pB = portB

        if (sA_idx, pA) not in self.port_to_mode_range:
            raise KeyError(f"Unknown port: ({sA_idx}, '{pA}')")
        if (sB_idx, pB) not in self.port_to_mode_range:
            raise KeyError(f"Unknown port: ({sB_idx}, '{pB}')")

        n_modes_A = self.port_to_mode_range[(sA_idx, pA)][1]
        n_modes_B = self.port_to_mode_range[(sB_idx, pB)][1]
        domA = getattr(self.structures[sA_idx], 'domain', sA_idx)
        domB = getattr(self.structures[sB_idx], 'domain', sB_idx)
        if n_modes_A != n_modes_B:
            raise ValueError(
                "The number of port modes must match at connected interfaces. "
                f"Interface '{domA}'.{pA} has {n_modes_A} mode(s) but "
                f"'{domB}'.{pB} has {n_modes_B} mode(s). "
                "Re-run/import the connected sections with the same nportmodes "
                "on the interface ports."
            )
        # The faces must be the same.  The modes do not tell: TE10 depends on the
        # width of a guide only, TEM on no dimension at all.
        shapes = [(getattr(self.structures[i], 'port_geometry', None) or {}).get(p) or {}
                  for i, p in (portA, portB)]
        if shapes[0].get('type') == shapes[1].get('type'):
            for dim, name, tol in (('a', 'width', 1e-3), ('b', 'height', 1e-3),
                                   ('radius', 'radius', 1e-2),
                                   ('inner_radius', 'inner radius', 1e-2)):
                da, db = (s.get(dim) for s in shapes)        # None in older records
                if da and db and abs(da - db) > tol * max(da, db):
                    raise ValueError(pr.error_text(
                        f"The cross-section changes from {domA} to {domB}: "
                        f"{name} {da:.4g} m and {db:.4g} m",
                        context=(f"{pA} of {domA}", f"{pB} of {domB}"),
                        note="Parts that are joined through their port modes must meet with "
                             "the same cross-section.",
                        hint="Put the step inside one part: glue the parts at the step in an "
                             "`Assembly` and add that to the chain."))

        # Per-mode fit-check: mode k on both interfaces must be the SAME physical
        # mode (type + cutoff kc + polarization).  Matching cross-section
        # dimensions give matching kc; polarization guards against coupling e.g.
        # a cos-oriented degenerate mode to its sin partner (numeric modes).
        fpA = getattr(self.structures[sA_idx], 'port_fingerprints', None)
        fpB = getattr(self.structures[sB_idx], 'port_fingerprints', None)
        if fpA and fpB and pA in fpA and pB in fpB:
            for m in range(n_modes_A):
                a = fpA[pA].get(m)
                b = fpB[pB].get(m)
                if not a or not b:
                    continue
                bad = None
                if str(a.get("type")) != str(b.get("type")):
                    bad = f"type {a.get('type')} vs {b.get('type')}"
                elif list(a.get("indices", [])) != list(b.get("indices", [])):
                    bad = f"indices {a.get('indices')} vs {b.get('indices')}"
                else:
                    ka, kb = float(a.get("kc", 0)), float(b.get("kc", 0))
                    if abs(ka - kb) > 1e-3 * max(abs(ka), abs(kb), 1e-30):
                        bad = f"cutoff kc {ka:.6g} vs {kb:.6g} (cross-sections differ)"
                    elif abs(float(a.get("pol", 0)) - float(b.get("pol", 0))) > 1e-3:
                        bad = (f"polarization {np.degrees(a.get('pol',0)):.1f}deg vs "
                               f"{np.degrees(b.get('pol',0)):.1f}deg")
                if bad:
                    raise ValueError(
                        "Interface port modes do not correspond at "
                        f"'{domA}'.{pA} <-> '{domB}'.{pB}, mode {m}: {bad}. "
                        "The connected cross-sections must share the same mode "
                        "basis (matching dimensions and, for degenerate modes, "
                        "the same polarization/orientation convention)."
                    )

    def _validate_bands(self) -> None:
        """Warn/error on incompatible ROM training bands across structures.

        Each ROM is only valid over the frequency window its snapshots covered;
        coupling is trustworthy only in the INTERSECTION of the sections'
        bands.  Empty intersection -> error; otherwise record it for solve() to
        warn when a sweep extrapolates beyond it.
        """
        bands = [getattr(s, 'training_band', None) for s in self.structures]
        bands = [b for b in bands if b]
        self._training_band = None
        if len(bands) < 2:
            if bands:
                self._training_band = (bands[0]["fmin_GHz"], bands[0]["fmax_GHz"])
            return
        lo = max(b["fmin_GHz"] for b in bands)
        hi = min(b["fmax_GHz"] for b in bands)
        if lo >= hi:
            ranges = ", ".join(f"[{b['fmin_GHz']:.4g}, {b['fmax_GHz']:.4g}] GHz"
                               for b in bands)
            raise ValueError(
                "Sections were reduced over disjoint frequency bands and cannot "
                f"be coupled: {ranges}. A ROM is only valid over its training "
                "band; reduce all sections over a common (overlapping) range."
            )
        self._training_band = (lo, hi)
        widest = max(b["fmax_GHz"] - b["fmin_GHz"] for b in bands)
        if (hi - lo) < 0.5 * widest:
            pr.warning(
                f"The training bands of the parts overlap only from {lo:.4g} to {hi:.4g} GHz",
                context=self._subject(),
                note="Results of the joined model outside this range may be inaccurate or "
                     "wrong.")

    def _validate_connections(self) -> None:
        """Validate all connections."""
        for j, ((sA, pA), (sB, pB)) in enumerate(self.connections):
            if sA == sB and pA == pB:
                raise ValueError(f"Connection {j} connects port '{pA}' to itself")

    def _build_incidence_matrix(self) -> np.ndarray:
        """Build incidence matrix F for Kirchhoff coupling.

        One constraint column per connected (interface) port-mode; the number
        of modes can differ from connection to connection.
        """
        n_int = self._n_internal
        # Total mode-connections = sum of each connection's mode count.
        n_mode_connections = sum(
            self.port_to_mode_range[(sA_idx, pA)][1]
            for (sA_idx, pA), (_sB_idx, _pB) in self.connections
        )

        F = np.zeros((n_int, n_mode_connections))
        int_pos = {g: i for i, g in enumerate(self._internal_port_modes)}

        col = 0
        for ((sA_idx, pA), (sB_idx, pB)), (sgnA, sgnB) in zip(
            self.connections, self._connection_signs
        ):
            n_modes_conn = self.port_to_mode_range[(sA_idx, pA)][1]
            for mode_idx in range(n_modes_conn):
                gA = self.port_mode_map[(sA_idx, pA, mode_idx)]
                gB = self.port_mode_map[(sB_idx, pB, mode_idx)]
                F[int_pos[gA], col] = sgnA
                F[int_pos[gB], col] = sgnB
                col += 1

        return F

    # =========================================================================
    # Coupling
    # =========================================================================

    def couple(self, rcond_null: float = 1e-12) -> "ConcatenatedSystem":
        """
        Perform structure coupling via null-space projection.

        This creates the unified system by eliminating internal ports
        through Kirchhoff constraints.

        Returns
        -------
        self : ConcatenatedSystem
            For method chaining.
        """
        if self.connections is None:
            raise ValueError("Must call define_connections() first")

        # Physical fit-check across sections: the ROMs must share a compatible
        # (overlapping) training frequency band, else coupling is meaningless.
        self._validate_bands()
        empty = [s for s in self.structures if int(np.shape(s.Ard)[0]) == 0]
        if empty:
            raise RuntimeError(
                "The reduced model of " + ", ".join(repr(s.domain) for s in empty)
                + " has 0 DOFs, so it cannot be joined: its reduction failed. Reduce "
                "that part again.")

        with live.progress('Joining', self._subject()) as run:
            _t_couple = time.time()

            # Block-diagonal assembly of uncoupled structures
            A_blocks = [np.asarray(s.Ard) for s in self.structures]
            B_blocks = [np.asarray(s.Brd) for s in self.structures]

            A_blk = sl.block_diag(*A_blocks).astype(complex, copy=False)
            B_blk = sl.block_diag(*B_blocks).astype(complex, copy=False)

            # Loss operators (zero blocks for lossless sections)
            lossy = any(getattr(s, 'is_lossy', False) for s in self.structures)

            def _loss_blk(attr):
                blocks = [np.asarray(getattr(s, attr)) if getattr(s, attr, None) is not None
                          else np.zeros((s.r, s.r)) for s in self.structures]
                return sl.block_diag(*blocks)

            C_blk = _loss_blk('Crd') if lossy else None
            D_blk = _loss_blk('Drd') if lossy else None

            # Permute to [internal | external]
            B_perm = B_blk @ self._permutation.T
            B_int = B_perm[:, :self._n_internal]
            B_ext = B_perm[:, self._n_internal:]

            # Build and apply Kirchhoff constraints
            F = self._build_incidence_matrix()
            C = B_int @ F

            if C.shape[1] == 0:
                # No internal connections (e.g. a single-section netlist). There
                # are no Kirchhoff constraints, so the projector K and the null
                # space basis M are both the identity and KM leaves the
                # block-diagonal system untouched (verified: null_space of a (0,n)
                # matrix IS exactly I_n, and K reduces to I).
                #
                # Building them explicitly would hand 0-sized arrays to pinvh and
                # null_space. SciPy >= 1.15 tolerates that; every Python 3.9 build
                # (SciPy <= 1.13) fails deep inside LAPACK, first in eigh
                #   _flapack.error: (il>=1&&il<=n) failed ... zheevr:il=1
                # and then in the SVD workspace query
                #   ValueError: Internal work array size computation failed: -5
                KM = np.eye(A_blk.shape[0])
            else:
                # The constraint-satisfying subspace is simply a basis for
                # null(C^H). The orthogonal projector I - C(C^H C)^-1 C^H that used
                # to be applied here acts as the identity on that basis (C^H N = 0
                # => K_perp N = N, verified to ~5e-16), so building it cost a dense
                # n x n product and a pinvh for nothing.
                # C = B_int F is real, so its null space has a REAL orthonormal
                # basis.  Keeping KM real makes KM^H = KM^T: the projection is then
                # a Galerkin projection of the bilinear (complex-symmetric) lossy
                # system as well as of the Hermitian lossless one.
                C_real = np.real(C) if np.allclose(np.imag(C), 0.0) else C
                KM = sl.null_space(C_real.T.conj(), rcond=rcond_null)
                if KM.size == 0:
                    raise RuntimeError("Null space empty; constraints overconstrained.")

            # Project system onto constraint-satisfying subspace
            self.A_coupled = KM.T.conj() @ A_blk @ KM
            self.B_coupled = KM.T.conj() @ B_ext
            self.W_coupled = KM.astype(complex, copy=False)

            # Ensure Hermitian symmetry
            self.A_coupled = 0.5 * (self.A_coupled + self.A_coupled.T.conj())

            if lossy:
                self.C_coupled = KM.T @ C_blk @ KM
                self.D_coupled = KM.T @ D_blk @ KM
            else:
                self.C_coupled = self.D_coupled = None

            run.summary(plural(self.n_structures, 'part'), plural(self.n_connections, 'join'),
                        modes_text(self._n_external),
                        f"{A_blk.shape[0]} unknowns coupled to {self.A_coupled.shape[0]}")

            from cavsim3d.utils.timing import get_timing_registry
            get_timing_registry().record(
                "couple", time.time() - _t_couple, category="CONCAT",
                full_dofs=int(A_blk.shape[0]), reduced_dofs=int(self.A_coupled.shape[0]),
                n_connections=self.n_connections, n_external=self._n_external,
            )

            if hasattr(self, '_mor_ref') and self._mor_ref:
                self._mor_ref._A_r_global = self.A_coupled
                self._mor_ref._B_r_global = self.B_coupled
                self._mor_ref._W_r_global = self.W_coupled

            # Automatic save after state is synchronized
            if hasattr(self, '_solver_ref') and self._solver_ref and hasattr(self._solver_ref, '_project_ref'):
                if self._solver_ref._project_ref:
                    self._solver_ref._project_ref.save()

            return self
