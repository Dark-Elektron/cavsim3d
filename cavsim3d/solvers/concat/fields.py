"""Fields of the joined model on the mesh of the whole structure."""
from __future__ import annotations

from typing import List, Dict, Optional, Literal, Sequence
import numpy as np
from cavsim3d.solvers.nedelec import hcurl_flags, kind_of
from ngsolve import Norm, curl, BoundaryFromVolumeCF, GridFunction, HCurl, VOL
from ngsolve.webgui import Draw
from cavsim3d.core.constants import mu0
from cavsim3d.utils.names import region_pattern
import cavsim3d.utils.printing as pr
from cavsim3d.utils.views import caption
from cavsim3d.geometry.base import _display_webgui_fallback


class FieldsMixin:
    """Fields of the joined model on the mesh of the whole structure."""

    # =========================================================================
    # DOF Mapping for Field Reconstruction
    # =========================================================================

    def _domain_mesh_materials(self, domain: str) -> set:
        """The mesh materials that make up *domain*."""
        solver = self._solver_ref
        fds = getattr(solver, 'solver', solver)      # a reduction holds its solver
        if hasattr(fds, '_get_domain_mesh_materials'):
            mats = set(fds._get_domain_mesh_materials(domain))
            if mats != {domain}:
                return mats
        # no solver to ask: the materials named after the domain
        return {m for m in self.mesh.GetMaterials()
                if m == domain or m.startswith(domain + '/')} or {domain}

    def _build_domain_dof_maps(self) -> None:
        """
        Build and cache DOF mappings for all domains.
        
        Creates:
        - _domain_dofs: dict mapping struct_idx -> list of global DOF indices
        - _interface_dofs: set of DOFs shared between multiple domains
        - _interface_pairs: dict mapping (i,j) -> set of shared DOFs
        """
        if self._domain_dofs is not None:
            return  # Already built
        
        if self.mesh is None or self.fes is None:
            raise ValueError("Cannot build DOF maps: mesh or fes not available")
        
        self._domain_dofs = {}
        all_dofs_by_domain = {}
        
        for struct_idx, struct in enumerate(self.structures):
            domain_name = struct.domain
            domain_mats = self._domain_mesh_materials(domain_name)
            domain_mats_str = {str(m) for m in domain_mats}
            dofs = set()

            # Collect global DOFs belonging to this domain's elements
            for el in self.mesh.Elements(VOL):
                if str(el.mat) not in domain_mats_str:
                    continue
                for g_dof in self.fes.GetDofNrs(el):
                    if g_dof >= 0:
                        dofs.add(g_dof)

            self._domain_dofs[struct_idx] = sorted(dofs)
            all_dofs_by_domain[struct_idx] = dofs
            pr.debug(f"{domain_name}: {len(dofs):,} unknowns")
        
        # Find interface DOFs (shared between domains)
        self._interface_dofs = set()
        self._interface_pairs = {}
        
        for i in range(self.n_structures):
            for j in range(i + 1, self.n_structures):
                shared = all_dofs_by_domain[i] & all_dofs_by_domain[j]
                if shared:
                    self._interface_dofs.update(shared)
                    self._interface_pairs[(i, j)] = shared
                    self._interface_pairs[(j, i)] = shared
        
        pr.debug(f"{len(self._interface_dofs)} unknowns shared between parts")

    # =========================================================================
    # Field Reconstruction - Unified Structure (FIXED: Direct DOF Assignment)
    # =========================================================================

    @property
    def has_snapshots(self) -> bool:
        """True if the sweep kept the coupled solution of every frequency."""
        return self._snapshots is not None

    @property
    def has_solution(self) -> bool:
        """True after a sweep: the coupled solution at any of its frequencies
        is stored or can be solved again (``solve(store_snapshots=False)``)."""
        return (self.A_coupled is not None and getattr(self, 'frequencies', None) is not None
                and len(self.frequencies) > 0)

    def _state_at(self, freq_idx: int) -> np.ndarray:
        """The coupled solution (r x external port modes) at
        ``frequencies[freq_idx]``: the stored one, or solved again."""
        if not self.has_solution:
            raise self._not_solved()
        n_f = len(self.frequencies)
        if not -n_f <= freq_idx < n_f:
            raise ValueError(f"freq_idx {freq_idx} out of range [0, {n_f - 1}]")
        if self._snapshots is not None and len(self._snapshots) == n_f:
            return self._snapshots[freq_idx]
        return self._coupled_states(self.frequencies[[freq_idx]])[0]

    def _coupled_states(self, frequencies) -> np.ndarray:
        """The coupled solutions (n_f, r, external port modes) at ``frequencies`` [Hz]."""
        from cavsim3d.rom.reduction import _lossy_reduced_solve
        omegas = 2 * np.pi * np.asarray(frequencies, dtype=float)
        _, X = _lossy_reduced_solve(self.A_coupled, getattr(self, 'C_coupled', None),
                                    getattr(self, 'D_coupled', None), self.B_coupled, omegas)
        return np.array(X)

    def can_reconstruct(self) -> bool:
        """Check if field reconstruction is possible.

        Snapshots are NOT required: reconstruction maps a reduced state back
        through each section's basis (``W @ Q_L_inv``), which needs only the
        bases themselves. Requiring ``has_snapshots`` here reported False for
        systems where :meth:`reconstruct_eigenmode` and
        :meth:`reconstruct_section_field` both work.
        """
        if self.W_coupled is None:
            return False
        return all(s.can_reconstruct() for s in self.structures)

    def _reconstruct_field_from_vector(
        self,
        x_uncoupled: np.ndarray,
        scales: np.ndarray,
        interface_mode: str = 'average'
    ) -> GridFunction:
        """
        Reconstruct unified field by creating fresh per-domain FES and
        transferring DOFs element-by-element.

        A ``definedon`` FES that was stored as a reference may become stale
        after the mesh is rebuilt.  Instead of relying on cached FES objects,
        we create a fresh per-domain FES here, fill a local GridFunction, and
        copy DOF values to the global GridFunction via simultaneous
        ``GetDofNrs`` on both FES for each domain element.
        """

        if self.mesh is None:
            raise ValueError("No mesh available")
        self._ensure_unified_fes()

        # Build domain-dof info (for interface detection only)
        self._build_domain_dof_maps()

        # Determine order and BC
        order = self.fes.globalorder
        bc = 'default'
        if self._solver_ref is not None:
            bc = getattr(self._solver_ref, 'bc',
                         getattr(getattr(self._solver_ref, 'solver', None), 'bc', bc))

        # Global GridFunction
        E_gf = GridFunction(self.fes)                    # self.fes is complex
        global_vec = E_gf.vec.FV().NumPy()
        global_vec[:] = 0

        dof_values = np.zeros(self.fes.ndof, dtype=complex)
        dof_counts = np.zeros(self.fes.ndof, dtype=int)

        for struct_idx, struct in enumerate(self.structures):
            if not struct.can_reconstruct():
                raise ValueError(
                    f"Structure {struct_idx} ({struct.domain}) cannot reconstruct."
                )

            # Extract and reconstruct
            start_r = self._structure_dof_offsets[struct_idx]
            x_reduced = x_uncoupled[start_r:start_r + struct.r]
            x_full_local = struct.reconstruct(x_reduced)
            x_full_scaled = scales[struct_idx] * x_full_local

            # Create a fresh per-domain FES on the current mesh
            domain_mats = self._domain_mesh_materials(struct.domain)
            region = self.mesh.Materials(region_pattern(domain_mats))
            # complex: GridFunction(real_fes, complex=True) is a REAL vector,
            # which silently dropped the imaginary part of the coefficients
            fes_local = HCurl(self.mesh, order=order, dirichlet=bc, complex=True,
                              definedon=region, **hcurl_flags(kind_of(self.fes)))

            # Fill a local GridFunction with the reconstructed vector
            gf_local = GridFunction(fes_local)
            local_np = gf_local.vec.FV().NumPy()
            n = min(len(x_full_scaled), len(local_np))
            local_np[:n] = x_full_scaled[:n]

            # Transfer DOFs element-by-element
            for el in self.mesh.Elements(VOL):
                if str(el.mat) not in domain_mats:
                    continue
                local_dofs = fes_local.GetDofNrs(el)
                global_dofs = self.fes.GetDofNrs(el)
                for l_dof, g_dof in zip(local_dofs, global_dofs):
                    if l_dof >= 0 and g_dof >= 0:
                        dof_values[g_dof] += gf_local.vec[l_dof]
                        dof_counts[g_dof] += 1

        # Assign values (average at interfaces)
        n_interior = 0
        n_interface = 0
        for dof in range(self.fes.ndof):
            if dof_counts[dof] == 0:
                continue
            elif dof_counts[dof] == 1:
                global_vec[dof] = dof_values[dof]
                n_interior += 1
            else:
                global_vec[dof] = dof_values[dof] / dof_counts[dof]
                n_interface += 1

        pr.debug(f"field put together from {n_interior} interior + {n_interface} shared unknowns")
        return E_gf

    def _reconstruct_field(
        self,
        freq_idx: int,
        excitation_port: str,
        excitation_mode: int = 0,
        enforce_continuity: bool = True
    ) -> GridFunction:
        """
        Reconstruct the unified field over the entire structure.
        
        Parameters
        ----------
        freq_idx : int
            Frequency index
        excitation_port : str
            Name of the excited port
        excitation_mode : int
            Mode index of excitation
        enforce_continuity : bool
            If True (default), scale fields to enforce continuity at interfaces.
            
        Returns
        -------
        E_gf : GridFunction
            Reconstructed electric field over the entire unified mesh
        """
        if not self.has_solution:
            raise self._not_solved()

        if self.mesh is None:
            raise ValueError("No mesh available. Provide mesh to constructor.")

        self._ensure_unified_fes()

        if excitation_port not in self.ports:
            raise KeyError(f"Port '{excitation_port}' not found. Available: {self.ports}")
        col_idx = self.ports.index(excitation_port)

        # Map from coupled to uncoupled stacked coordinates
        x_coupled = self._state_at(freq_idx)[:, col_idx]
        x_uncoupled = self.W_coupled @ x_coupled

        # Compute interface scaling factors if needed
        if enforce_continuity and self.n_structures > 1 and self.connections:
            scales = self._compute_interface_scaling_factors(
                freq_idx, excitation_port, excitation_mode
            )
            pr.debug(f"factors that match the parts: {[f'{abs(s):.3f}' for s in scales]}")
        else:
            scales = np.ones(self.n_structures, dtype=complex)

        return self._reconstruct_field_from_vector(x_uncoupled, scales)

    # =========================================================================
    # Interface Scaling (DOF-based approach)
    # =========================================================================

    def _compute_interface_scaling_factors(
        self,
        freq_idx: int,
        excitation_port: str,
        excitation_mode: int = 0
    ) -> np.ndarray:
        """
        Compute scaling factors to enforce field continuity at interfaces.
        Uses DOF-based matching for robust scaling.
        """
        if self.n_structures == 1:
            return np.array([1.0 + 0j])
        
        # Check cache
        cache_key = (freq_idx, excitation_port, excitation_mode)
        if cache_key in self._interface_scale_cache:
            return self._interface_scale_cache[cache_key]
        
        if excitation_port not in self.ports:
            raise KeyError(f"Port '{excitation_port}' not found. Available: {self.ports}")
        col_idx = self.ports.index(excitation_port)
        
        # Get uncoupled solution
        x_coupled = self._state_at(freq_idx)[:, col_idx]
        x_uncoupled = self.W_coupled @ x_coupled
        
        # Build DOF maps
        self._build_domain_dof_maps()

        # Reconstruct into global DOF vectors and compute scales
        x_global_list = self._reconstruct_to_global_vectors(x_uncoupled)
        scales = self._propagate_interface_scales_global(x_global_list)
        
        # Cache
        self._interface_scale_cache[cache_key] = scales
        
        return scales

    def _warn_no_interface(self, a: int, b: int) -> None:
        pr.warning(f"{self.domains[a]} and {self.domains[b]} share no face",
                   context=self._subject(),
                   note="Their fields are drawn without a factor that matches them.")

    # =========================================================================
    # Field Visualization
    # =========================================================================

    def plot_field(
        self,
        freq_idx: int = 0,
        excitation_port: Optional[str] = None,
        excitation_mode: int = 0,
        component: Literal['real', 'imag', 'abs'] = 'abs',
        field_type: Literal['E', 'H'] = 'E',
        clipping: Optional[Dict] = None,
        euler_angles: Optional[Sequence[float]] = (45, -45, 0),
        enforce_continuity: bool = True,
        **kwargs
    ) -> None:
        """
        Visualize field over the entire unified structure.
        """
        if self.frequencies is None:
            raise self._not_solved()

        if freq_idx >= len(self.frequencies):
            raise ValueError(f"freq_idx {freq_idx} out of range [0, {len(self.frequencies) - 1}]")

        freq = self.frequencies[freq_idx]
        omega = 2 * np.pi * freq

        if excitation_port is None:
            if not self.ports:
                raise ValueError("No external ports available")
            excitation_port = self.ports[0]

        if excitation_port not in self.ports:
            raise ValueError(f"Port '{excitation_port}' not found. Available: {self.ports}")

        # Reconstruct unified field WITH continuity enforcement
        E_gf = self._reconstruct_field(
            freq_idx, excitation_port, excitation_mode,
            enforce_continuity=enforce_continuity
        )

        # Select field type
        if field_type == 'E':
            field_cf = E_gf
            field_label = "E"
        elif field_type == 'H':
            field_cf = (1j / (omega * mu0)) * curl(E_gf)
            field_label = "H"
        else:
            raise ValueError(f"Invalid field_type: {field_type}")

        # Select component
        if component == 'abs':
            cf_plot = Norm(field_cf)
            plot_name = f"|{field_label}|"
        elif component == 'real':
            cf_plot = field_cf.real
            plot_name = f"Re({field_label})"
        elif component == 'imag':
            cf_plot = field_cf.imag
            plot_name = f"Im({field_label})"
        else:
            raise ValueError(f"Invalid component: {component}")

        caption(f"{field_label} field", self._subject(), f"{freq / 1e9:.4f} GHz",
                f"excited at {excitation_port}, mode {excitation_mode}", component,
                "joined model")

        draw_kwargs = kwargs.copy()
        if clipping:
            draw_kwargs['clipping'] = clipping
        if euler_angles:
            draw_kwargs['euler_angles'] = list(euler_angles)

        # plot_field draws the UNIFIED structure; a netlist concat has no such
        # mesh -- use plot_section_field()/plot_eigenmode(section_idx=...).
        if self.mesh is None:
            raise ValueError(
                "This concatenated system has no unified mesh (its sections "
                "are meshed independently). Use reconstruct_section_field() "
                "or plot_eigenmode(..., section_idx=N) instead.")
        _display_webgui_fallback(Draw(BoundaryFromVolumeCF(cf_plot), self.mesh, plot_name, **draw_kwargs))

    def plot_field_at_frequency(self, freq: float, **kwargs) -> None:
        """
        Plot field at specific frequency (Hz).
        """
        if self.frequencies is None:
            raise self._not_solved()
        freq_idx = int(np.argmin(np.abs(self.frequencies - freq)))
        actual_freq = self.frequencies[freq_idx]
        if abs(actual_freq - freq) / max(freq, 1e-10) > 0.01:
            pr.info(f"the nearest solved frequency is {actual_freq / 1e9:.4f} GHz")
        self.plot_field(freq_idx=freq_idx, **kwargs)

    def reconstruct_eigenmode(
        self,
        mode_idx: int = 0,
        enforce_continuity: bool = True,
        section_idx: int = 0
    ) -> GridFunction:
        """
        Reconstruct eigenmode field over the entire structure.
        
        Parameters
        ----------
        mode_idx : int
            A mode of :meth:`get_resonant_frequencies`
        enforce_continuity : bool
            If True, scale fields to enforce continuity at interfaces

        Returns
        -------
        E_gf : GridFunction
            Reconstructed eigenmode field
        """
        if self.A_coupled is None:
            raise ValueError("System not coupled. Call couple() first.")

        if self.mesh is None:
            # A NETLIST concat has no unified mesh -- its sections live on
            # independent meshes. Reconstruct on the requested section instead.
            return self.reconstruct_section_eigenmode(
                mode_idx, section_idx=section_idx)

        self._ensure_unified_fes()
        _evals, evecs, k = self._coupled_mode(mode_idx)
        x_coupled = evecs[:, k]
        
        # Map to uncoupled coordinates
        x_uncoupled = self.W_coupled @ x_coupled
        
        # Compute scaling factors
        if enforce_continuity and self.n_structures > 1 and self.connections:
            scales = self._compute_eigenmode_scales(x_uncoupled)
            pr.debug(f"factors that match the parts: {[f'{abs(s):.3f}' for s in scales]}")
        else:
            scales = np.ones(self.n_structures, dtype=complex)
        
        return self._reconstruct_field_from_vector(x_uncoupled, scales)

    def _compute_eigenmode_scales(self, x_uncoupled: np.ndarray) -> np.ndarray:
        """Compute scaling factors for eigenmode reconstruction.

        Reconstructs each domain into a global-DOF vector using a fresh
        per-domain FES, then compares values at interface DOFs.
        """
        self._build_domain_dof_maps()

        if not self._interface_pairs:
            return np.ones(self.n_structures, dtype=complex)

        # Reconstruct each domain into global DOF space
        x_global_list = self._reconstruct_to_global_vectors(x_uncoupled)

        return self._propagate_interface_scales_global(x_global_list)

    def _reconstruct_to_global_vectors(self, x_uncoupled: np.ndarray) -> List[np.ndarray]:
        """Reconstruct each domain into a global-DOF-sized vector.

        Creates a fresh per-domain FES, fills it with the reconstructed
        local solution, then copies DOFs into a global-sized array via
        element-by-element GetDofNrs.
        """

        self._ensure_unified_fes()
        order = self.fes.globalorder
        bc = 'default'
        if self._solver_ref is not None:
            bc = getattr(self._solver_ref, 'bc',
                         getattr(getattr(self._solver_ref, 'solver', None), 'bc', bc))

        x_global_list = []
        for struct_idx, struct in enumerate(self.structures):
            start_r = self._structure_dof_offsets[struct_idx]
            x_reduced = x_uncoupled[start_r:start_r + struct.r]
            x_full_local = struct.reconstruct(x_reduced)

            domain_mats = self._domain_mesh_materials(struct.domain)
            region = self.mesh.Materials(region_pattern(domain_mats))
            fes_local = HCurl(self.mesh, order=order, dirichlet=bc, complex=True,
                              definedon=region, **hcurl_flags(kind_of(self.fes)))

            gf_local = GridFunction(fes_local)
            local_np = gf_local.vec.FV().NumPy()
            n = min(len(x_full_local), len(local_np))
            local_np[:n] = x_full_local[:n]

            x_global = np.zeros(self.fes.ndof, dtype=complex)
            for el in self.mesh.Elements(VOL):
                if str(el.mat) not in domain_mats:
                    continue
                local_dofs = fes_local.GetDofNrs(el)
                global_dofs = self.fes.GetDofNrs(el)
                for l_dof, g_dof in zip(local_dofs, global_dofs):
                    if l_dof >= 0 and g_dof >= 0:
                        x_global[g_dof] = gf_local.vec[l_dof]

            x_global_list.append(x_global)

        return x_global_list

    def _propagate_interface_scales_global(
        self, x_global_list: List[np.ndarray]
    ) -> np.ndarray:
        """Propagate scaling factors using global-DOF vectors at interfaces."""
        scales = np.ones(self.n_structures, dtype=complex)
        processed = {0}

        if not self.connections:
            return scales

        remaining = list(enumerate(self.connections))
        max_iter = len(self.connections) + 1

        for _ in range(max_iter):
            if not remaining:
                break
            made_progress = False
            still_remaining = []

            for conn_idx, ((sA, pA), (sB, pB)) in remaining:
                if sA in processed and sB not in processed:
                    ref_idx, new_idx = sA, sB
                elif sB in processed and sA not in processed:
                    ref_idx, new_idx = sB, sA
                elif sA in processed and sB in processed:
                    continue
                else:
                    still_remaining.append((conn_idx, ((sA, pA), (sB, pB))))
                    continue

                # Find shared DOFs between domains
                pair_key = (min(ref_idx, new_idx), max(ref_idx, new_idx))
                if pair_key not in self._interface_pairs:
                    self._warn_no_interface(ref_idx, new_idx)
                    scales[new_idx] = scales[ref_idx]
                    processed.add(new_idx)
                    made_progress = True
                    continue

                interface_dofs = self._interface_pairs[pair_key]
                vals_ref = x_global_list[ref_idx][list(interface_dofs)]
                vals_new = x_global_list[new_idx][list(interface_dofs)]

                # Filter near-zero
                mask = (np.abs(vals_ref) > 1e-12) | (np.abs(vals_new) > 1e-12)
                if np.any(mask):
                    vr = scales[ref_idx] * vals_ref[mask]
                    vn = vals_new[mask]
                    denom = np.vdot(vn, vn)
                    if abs(denom) > 1e-14:
                        scales[new_idx] = np.vdot(vn, vr) / denom
                    else:
                        scales[new_idx] = scales[ref_idx]
                else:
                    scales[new_idx] = scales[ref_idx]

                processed.add(new_idx)
                made_progress = True
                pr.debug(f"factor {ref_idx}->{new_idx}: {abs(scales[new_idx]):.4f}")

            remaining = still_remaining
            if not made_progress and remaining:
                pr.warning("Some parts are not connected to the others", context=self._subject(),
                           note="Their fields are drawn without a factor that matches them.")
                for _, ((sA, _), (sB, _)) in remaining:
                    for s in (sA, sB):
                        if s not in processed:
                            scales[s] = 1.0
                            processed.add(s)
                break

        return scales

    def plot_eigenmode(
        self,
        mode_idx: int = 0,
        section_idx: int = 0,
        component: Literal['real', 'imag', 'abs'] = 'abs',
        field_type: Literal['E', 'H'] = 'E',
        clipping: Optional[Dict] = None,
        euler_angles: Optional[Sequence[float]] = (45, -45, 0),
        enforce_continuity: bool = True,
        **kwargs
    ) -> None:
        """
        Visualize eigenmode over the entire unified structure.
        
        Parameters
        ----------
        mode_idx : int
            A mode of :meth:`get_resonant_frequencies`, as
            :meth:`get_eigenmode` and :meth:`get_external_q` count them
        component : {'real', 'imag', 'abs'}
            Field component to plot
        field_type : {'E', 'H'}
            Electric or magnetic field
        clipping : dict, optional
            Clipping plane specification
        euler_angles : list, optional
            View orientation
        enforce_continuity : bool
            If True, scale fields for interface continuity
        """
        evals, _evecs, k = self._coupled_mode(mode_idx)
        freq = np.sqrt(evals[k]) / (2 * np.pi)
        omega = 2 * np.pi * freq
        
        caption(f"{field_type} field of mode {mode_idx}", self._subject(),
                f"{freq / 1e9:.6g} GHz",
                self.domains[section_idx] if self.mesh is None else '', component)
        
        # Reconstruct field
        E_gf = self.reconstruct_eigenmode(
            mode_idx, enforce_continuity=enforce_continuity,
            section_idx=section_idx)
        
        # Select field type
        if field_type == 'E':
            field_cf = E_gf
            field_label = "E"
        elif field_type == 'H':
            field_cf = (1j / (omega * mu0)) * curl(E_gf)
            field_label = "H"
        else:
            raise ValueError(f"Invalid field_type: {field_type}")
        
        # Select component
        if component == 'abs':
            cf_plot = Norm(field_cf)
            plot_name = f"|{field_label}| mode {mode_idx}"
        elif component == 'real':
            cf_plot = field_cf.real
            plot_name = f"Re({field_label}) mode {mode_idx}"
        elif component == 'imag':
            cf_plot = field_cf.imag
            plot_name = f"Im({field_label}) mode {mode_idx}"
        else:
            raise ValueError(f"Invalid component: {component}")
        
        draw_kwargs = kwargs.copy()
        if clipping:
            draw_kwargs['clipping'] = clipping
        if euler_angles:
            draw_kwargs['euler_angles'] = list(euler_angles)
        
        # A netlist concat has no unified mesh; the field was reconstructed on
        # ONE section, so draw it on that section's own mesh.
        draw_mesh = self.mesh
        if draw_mesh is None:
            draw_mesh, _ = self._section_mesh_fes(section_idx)
        _display_webgui_fallback(Draw(BoundaryFromVolumeCF(cf_plot), draw_mesh, plot_name, **draw_kwargs))
    def get_reconstruction_info(self) -> Dict:
        """Get information about field reconstruction capability."""
        info = {
            'can_reconstruct': self.can_reconstruct(),
            'has_snapshots': self.has_snapshots,
            'has_mesh': self.mesh is not None,
            'has_fes': self.fes is not None,
            'structures': []
        }
        for i, struct in enumerate(self.structures):
            info['structures'].append({
                'index': i,
                'domain': struct.domain,
                'can_reconstruct': struct.can_reconstruct(),
                'has_W': struct.W is not None,
                'has_Q_L_inv': struct.Q_L_inv is not None,
                'has_fes': struct.fes is not None,
            })
        return info
