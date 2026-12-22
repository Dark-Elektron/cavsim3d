"""Fields of a chain of parts, each on its own mesh."""
from __future__ import annotations

from typing import Tuple, Optional, Literal
import numpy as np
from cavsim3d.solvers.nedelec import hcurl_flags, kind_of
from ngsolve import Norm, curl, BoundaryFromVolumeCF, GridFunction, HCurl
from cavsim3d.core.constants import mu0
from pathlib import Path
import cavsim3d.utils.printing as pr


class ChainFieldsMixin:
    """Fields of a chain of parts, each on its own mesh."""

    # =========================================================================
    # Per-section field reconstruction (netlist concat: independent meshes)
    # =========================================================================

    def _section_mesh_fes(self, section_idx: int, mesh_dir=None):
        """Load (and cache) a section's saved mesh + FE space for reconstruction.

        Netlist sections live on independent meshes saved as
        ``<project>/mesh/{mesh,fes}_<base>.pkl``.  Returns ``(mesh, fes)``.
        """
        from cavsim3d.core.persistence import load_ngsolve_pickle
        struct = self.structures[section_idx]
        if struct.mesh is not None and struct.fes is not None:
            return struct.mesh, struct.fes
        base = getattr(struct, 'base_domain', struct.domain)
        source_mesh = getattr(struct, 'mesh_source', None)   # referenced section
        mesh_dir = Path(mesh_dir) if mesh_dir is not None else getattr(
            self, '_project_mesh_dir', None)
        if mesh_dir is None and source_mesh is None:
            raise FileNotFoundError(
                "No mesh directory known for section field reconstruction. "
                "Pass mesh_dir=<project>/mesh.")
        if not hasattr(self, '_section_mesh_cache'):
            self._section_mesh_cache = {}
        if base in self._section_mesh_cache:
            mesh, fes = self._section_mesh_cache[base]
        else:
            if source_mesh is not None:
                mesh_dir = Path(source_mesh)
                mf, ff = mesh_dir / "mesh.pkl", mesh_dir / "fes.pkl"
            else:
                mf, ff = mesh_dir / f"mesh_{base}.pkl", mesh_dir / f"fes_{base}.pkl"
            if not mf.exists() or not ff.exists():
                raise FileNotFoundError(
                    f"Section '{base}' mesh/FES not found in {mesh_dir} "
                    f"(need {mf.name} and {ff.name}).")
            # refused, unread, when another NGSolve version wrote them
            mesh, fes = load_ngsolve_pickle(mf), load_ngsolve_pickle(ff)
            self._section_mesh_cache[base] = (mesh, fes)
        struct.mesh, struct.fes = mesh, fes
        return mesh, fes

    def reconstruct_section_field(
        self,
        section_idx: int = 0,
        freq_idx: int = 0,
        excitation_port: Optional[str] = None,
        excitation_mode: int = 0,
        field_type: Literal['E', 'H'] = 'E',
        component: Literal['real', 'imag', 'abs'] = 'abs',
    ):
        """Reconstruct one section's 3D field FROM THE COUPLED ROM solution.

        The coupled sweep gives the reduced state; this maps that section's
        slice back through its reduced basis (``W @ Q_L_inv``) onto the
        section's own mesh.  Returns ``(coefficient_function, mesh, label)``
        ready for ``WebguiComponent.draw`` / ``netgen.webgui.Draw``.
        """
        from ngsolve import GridFunction
        if not self.has_solution:
            raise self._not_solved()
        if not (0 <= section_idx < self.n_structures):
            raise IndexError(f"section_idx {section_idx} out of range "
                             f"[0, {self.n_structures - 1}]")
        if excitation_port is None:
            excitation_port = self.ports[0]
        if excitation_port not in self.ports:
            raise KeyError(f"Port '{excitation_port}' not found: {self.ports}")

        col = self.ports.index(excitation_port)
        x_uncoupled = self.W_coupled @ self._state_at(freq_idx)[:, col]
        struct = self.structures[section_idx]
        start = self._structure_dof_offsets[section_idx]
        x_full = struct.reconstruct(x_uncoupled[start:start + struct.r])

        mesh, fes = self._section_mesh_fes(section_idx)

        # The saved FE space is real, and `GridFunction(fes, complex=True)` is
        # not a real option -- NGSolve warns about the unknown flag and hands
        # back a REAL vector, so assigning the complex coefficients silently
        # dropped the phase. Rebuild the space as complex so the reconstructed
        # field keeps its imaginary part (only 'abs' was unaffected).
        if not fes.is_complex:
            fes = HCurl(mesh, order=fes.globalorder, complex=True,
                        dirichlet=getattr(fes, '_dirichlet', '') or '',
                        **hcurl_flags(kind_of(fes)))
        E_gf = GridFunction(fes)
        vec = E_gf.vec.FV().NumPy()
        n = min(len(vec), len(x_full))
        vec[:] = 0
        vec[:n] = x_full[:n]

        omega = 2 * np.pi * self.frequencies[freq_idx]
        field_cf = E_gf if field_type == 'E' else (1j / (omega * mu0)) * curl(E_gf)
        cf = {'abs': Norm(field_cf), 'real': field_cf.real,
              'imag': field_cf.imag}[component]
        label = f"{component}({field_type}) — {struct.domain} @ " \
                f"{self.frequencies[freq_idx] / 1e9:.3f} GHz"
        return BoundaryFromVolumeCF(cf), mesh, label

    def _section_coefficient_vectors(self, freq_idx, excitation_port=None):
        """Per-section full-order coefficient vectors from the coupled state."""
        if not self.has_solution:
            raise self._not_solved()
        if excitation_port is None:
            excitation_port = self.ports[0]
        if excitation_port not in self.ports:
            raise KeyError(f"Port '{excitation_port}' not found: {self.ports}")
        col = self.ports.index(excitation_port)
        x_uncoupled = self.W_coupled @ self._state_at(freq_idx)[:, col]
        vecs = []
        for i, struct in enumerate(self.structures):
            start = self._structure_dof_offsets[i]
            vecs.append(struct.reconstruct(x_uncoupled[start:start + struct.r]))
        return vecs

    def reconstruct_chain_field(
        self,
        freq_idx: int = 0,
        excitation_port: Optional[str] = None,
        field_type: Literal['E', 'H'] = 'E',
        component: Literal['real', 'imag', 'abs'] = 'abs',
        axis: Optional[Literal['x', 'y', 'z']] = None,
        gap: float = 0.0,
        boundary_only: bool = False,
    ):
        """Reconstruct the field over the WHOLE concatenated geometry.

        :meth:`reconstruct_section_field` returns one section at a time on its
        own mesh. This assembles every section onto a single compound mesh, so
        the coupled solution is viewable across the entire chain.

        Only valid when the sections are rigid copies of ONE reference mesh --
        the ``asm.add(name, geo, n=N)`` case. A rigid transform preserves mesh
        topology and DOF numbering, and an H(curl) DOF is invariant under it,
        so each section's coefficient vector is copied verbatim onto its placed
        copy: no interpolation and no added error.

        Returns ``(coefficient_function, compound_mesh, label)`` ready for
        ``netgen.webgui.Draw``.
        """

        vecs = self._section_coefficient_vectors(freq_idx, excitation_port)
        omega = 2 * np.pi * self.frequencies[freq_idx]
        label = (f"{component}({field_type}) - {self.n_structures}-section chain @ "
                 f"{self.frequencies[freq_idx] / 1e9:.3f} GHz")
        return self._assemble_chain(vecs, omega, field_type, component, label,
                                    axis=axis, gap=gap, boundary_only=boundary_only,
                                    caller="reconstruct_chain_field")

    def _assemble_chain(self, vecs, omega, field_type, component, label,
                        axis=None, gap=0.0, caller="reconstruct_chain_field",
                        boundary_only=False):
        """Place per-section coefficient vectors on one replicated compound mesh."""
        E_gf, comp_mesh = self._assemble_chain_gf(vecs, axis=axis, gap=gap,
                                                  caller=caller)
        field_cf = E_gf if field_type == 'E' else (1j / (omega * mu0)) * curl(E_gf)
        cf = {'abs': Norm(field_cf), 'real': field_cf.real,
              'imag': field_cf.imag}[component]
        # Return the VOLUME CoefficientFunction. Wrapping it in
        # BoundaryFromVolumeCF would keep surface values only, and an
        # accelerating mode is axial: it peaks on the beam axis and falls to
        # ~zero on the PEC wall (measured 9x axis-to-wall here), so the surface
        # view shows almost nothing while a clip plane through the axis shows
        # the real field. Pass boundary_only=True for the old surface CF.
        if boundary_only:
            cf = BoundaryFromVolumeCF(cf)
        return cf, comp_mesh, label

    def _assemble_chain_gf(self, vecs, axis=None, gap=0.0,
                           caller="reconstruct_chain_field"):
        """Compound GridFunction of the chain (vector field, complex)."""
        from ngsolve import HCurl
        from cavsim3d.utils.mesh_replication import (
            Placement, replicate_mesh, block_dof_maps, assemble_compound_field)

        n_sec = self.n_structures
        bases = {getattr(st, 'base_domain', st.domain) for st in self.structures}
        meshes = [self._section_mesh_fes(i) for i in range(n_sec)]
        ref_mesh, ref_fes = meshes[0]
        if any(m is not ref_mesh for m, _ in meshes):
            raise ValueError(
                f"{caller}() needs all sections to share one reference mesh "
                "(the repeated-section case, asm.add(..., n=N)). Found "
                f"{len(bases)} distinct section mesh(es): {sorted(bases)}.")

        # Chain along `axis`: each copy is shifted by the reference extent.
        # axis=None (the default) picks the section's LONGEST extent, which is
        # the chaining direction for a beamline component. Assuming 'z' silently
        # stacks copies across the cavity diameter when the CAD axis is x or y.
        pts = np.array([ref_mesh[v].point for v in ref_mesh.vertices])
        extents = pts.max(axis=0) - pts.min(axis=0)
        ax = int(np.argmax(extents)) if axis is None else 'xyz'.index(axis)
        span = float(extents[ax])
        placements = []
        for k in range(n_sec):
            t = [0.0, 0.0, 0.0]
            t[ax] = k * (span + gap)
            placements.append(Placement(tuple(t)))

        comp_mesh = replicate_mesh(ref_mesh, placements)
        order = ref_fes.globalorder
        kind = hcurl_flags(kind_of(ref_fes))
        comp_fes = HCurl(comp_mesh, order=order, complex=True, **kind)
        if not ref_fes.is_complex:
            ref_fes = HCurl(ref_mesh, order=order, complex=True, **kind)
        maps = block_dof_maps(ref_fes, comp_fes, ref_mesh, comp_mesh, n_sec)
        E_gf = assemble_compound_field(comp_fes, vecs, maps)
        return E_gf, comp_mesh

    def chain_axis_profile(
        self,
        mode_idx: Optional[int] = None,
        freq_idx: Optional[int] = None,
        excitation_port: Optional[str] = None,
        n_points: int = 400,
        axis: Optional[Literal['x', 'y', 'z']] = None,
        transverse: Optional[Tuple[float, float]] = None,
        gap: float = 0.0,
        enforce_continuity: bool = True,
    ):
        """On-axis longitudinal field profile along the chain.

        For an accelerating structure the quantity of interest is
        :math:`E_z(z)` on the beam axis. Give either ``mode_idx`` (a mode of
        :meth:`get_resonant_frequencies`, as :meth:`chain_eigenfrequencies`
        lists them) or ``freq_idx`` (a sample of the coupled sweep).

        Returns ``(coord, E_long, label)`` where ``coord`` is the position along
        the chain [m] and ``E_long`` the complex longitudinal component.
        Points falling outside the mesh come back as NaN.
        """
        if (mode_idx is None) == (freq_idx is None):
            raise ValueError("give exactly one of mode_idx or freq_idx")

        if mode_idx is not None:
            evals, evecs, k = self._coupled_mode(mode_idx)
            x_uncoupled = self.W_coupled @ evecs[:, k]
            scales = np.ones(self.n_structures, dtype=complex)
            if (enforce_continuity and self.n_structures > 1 and self.connections
                    and self.mesh is not None and self.fes is not None):
                scales = self._compute_eigenmode_scales(x_uncoupled)
            vecs = []
            for i, st in enumerate(self.structures):
                start = self._structure_dof_offsets[i]
                vecs.append(np.asarray(
                    st.reconstruct(x_uncoupled[start:start + st.r])) * scales[i])
            f_ghz = float(np.sqrt(evals[k]) / (2 * np.pi) / 1e9)
            label = f"eigenmode {mode_idx} @ {f_ghz:.4f} GHz"
        else:
            vecs = self._section_coefficient_vectors(freq_idx, excitation_port)
            label = f"sweep @ {self.frequencies[freq_idx] / 1e9:.4f} GHz"

        E_gf, comp_mesh = self._assemble_chain_gf(
            vecs, axis=axis, gap=gap, caller="chain_axis_profile")

        pts = np.array([comp_mesh[v].point for v in comp_mesh.vertices])
        if axis is None:
            ref_pts = np.array([m.point for m in
                                [comp_mesh[v] for v in comp_mesh.vertices]])
            ax = int(np.argmax(ref_pts.max(axis=0) - ref_pts.min(axis=0)))
        else:
            ax = 'xyz'.index(axis)
        lo, hi = float(pts[:, ax].min()), float(pts[:, ax].max())
        if transverse is None:                     # centre of the cross-section
            other = [i for i in range(3) if i != ax]
            transverse = tuple(
                float((pts[:, i].min() + pts[:, i].max()) / 2) for i in other)

        coord = np.linspace(lo, hi, n_points)
        E_long = np.full(n_points, np.nan, dtype=complex)
        others = [i for i in range(3) if i != ax]
        line = [0.0, 0.0, 0.0]
        line[others[0]], line[others[1]] = transverse
        # only points inside the mesh are located (outside -> NaN)
        from cavsim3d.solvers.figures_of_merit import inside_samples
        mask, s_eval = inside_samples(comp_mesh, ax, line, coord)
        for k in np.nonzero(mask)[0]:
            xyz = list(line)
            xyz[ax] = float(s_eval[k])
            try:
                val = E_gf(comp_mesh(*xyz))
                E_long[k] = complex(val[ax])
            except Exception:
                pass
        return coord, E_long, label

    def chain_eigenfrequencies(self, fmin_ghz=None, fmax_ghz=None):
        """Eigenfrequencies (GHz) of the coupled chain, with their mode indices.

        The modes of :meth:`get_resonant_frequencies` (those within 10 % of
        the training band's edges) between *fmin_ghz* and *fmax_ghz*.  Their
        indices count that list, as the ``mode_idx`` of
        :meth:`reconstruct_chain_eigenmode`, :meth:`chain_axis_profile` and
        :meth:`plot_eigenmode` and the ``mode_index`` of :meth:`get_eigenmode`,
        :meth:`get_rq` and :meth:`get_figures_of_merit` do.
        """
        if self.A_coupled is None:
            raise ValueError("System not coupled.")
        f = self.get_resonant_frequencies() / 1e9
        idx = np.arange(len(f))
        if fmin_ghz is not None:
            keep = f >= fmin_ghz
            f, idx = f[keep], idx[keep]
        if fmax_ghz is not None:
            keep = f <= fmax_ghz
            f, idx = f[keep], idx[keep]
        return idx, f

    def _coupled_mode(self, mode_idx: int):
        """``(evals, evecs, k)``: the eigenpairs of ``A_coupled`` above 1e-6, which
        the chain reconstruction uses, and the position among them of mode
        *mode_idx* of :meth:`get_resonant_frequencies` (a run of them, from the
        first mode near the training band on)."""
        if self.A_coupled is None:
            raise ValueError("System not coupled.")
        listed = self.get_resonant_frequencies()
        if not 0 <= int(mode_idx) < len(listed):
            raise ValueError(f"mode_idx {mode_idx} out of range: "
                             f"get_resonant_frequencies() lists {len(listed)} modes")
        evals, evecs = np.linalg.eigh(self.A_coupled)
        keep = evals > 1e-6
        evals, evecs = evals[keep], evecs[:, keep]
        first = (2 * np.pi * listed[0]) ** 2
        return evals, evecs, int(np.searchsorted(evals, first * (1 - 1e-9))) + int(mode_idx)

    def _balance_degenerate_mode(self, evals, evecs, mode_idx, tol=1e-6):
        """Pick the most evenly distributed member of a degenerate group.

        Identical cells in a chain put the chain's modes into near-exact
        degenerate groups, one member per cell. Every orthonormal basis of such
        a group is an equally valid set of eigenvectors, and ``eigh`` returns an
        arbitrary one -- in practice localised on a single cell. The exported
        field then shows one cavity lit and the rest dark, which looks like a
        reconstruction bug but is only the basis choice: for the 2-cavity
        module the accelerating doublet came back as 0.090/0.996 per cavity,
        while the sum of its two members is 0.640/0.768.

        Rotate inside the group to the combination whose energy is spread as
        evenly as possible over the sections, and return its coefficient vector
        in the eigenvector basis.
        """
        lam = float(np.real(evals[mode_idx]))
        cluster = np.flatnonzero(
            np.abs(np.real(evals) - lam) <= tol * max(abs(lam), 1e-300))
        if len(cluster) < 2:
            return evecs[:, mode_idx]

        U = self.W_coupled @ evecs[:, cluster]
        blocks = [U[self._structure_dof_offsets[i]:
                    self._structure_dof_offsets[i] + self.structures[i].r, :]
                  for i in range(self.n_structures)]
        d = len(cluster)

        def spread(a):
            """Smallest section share of the total energy; bigger is better."""
            e = np.array([float(np.sum(np.abs(B @ a) ** 2)) for B in blocks])
            tot = e.sum()
            return 0.0 if tot <= 0 else float(e.min() / tot)

        # d is one per cell, so a short random search with a shrinking local
        # step is cheaper and more robust here than pulling in an optimiser.
        rng = np.random.default_rng(0)
        best_a = np.zeros(d, dtype=complex)
        best_a[list(cluster).index(mode_idx)] = 1.0
        best = spread(best_a)
        for a in ([np.ones(d, dtype=complex)] +
                  [rng.normal(size=d) + 1j * rng.normal(size=d)
                   for _ in range(200)]):
            a = a / max(np.linalg.norm(a), 1e-300)
            v = spread(a)
            if v > best:
                best, best_a = v, a
        step = 0.5
        for _ in range(60):
            improved = False
            for _ in range(20):
                a = best_a + step * (rng.normal(size=d)
                                     + 1j * rng.normal(size=d))
                a = a / max(np.linalg.norm(a), 1e-300)
                v = spread(a)
                if v > best:
                    best, best_a, improved = v, a, True
            if not improved:
                step *= 0.6
        pr.debug(f"  chain eigenmode {mode_idx}: degenerate group of {d}, "
                 f"balanced to a {best * 100:.1f}% minimum section share "
                 f"(an even split is {100 / self.n_structures:.1f}%)")
        return evecs[:, cluster] @ best_a

    def reconstruct_chain_eigenmode(
        self,
        mode_idx: int = 0,
        field_type: Literal['E', 'H'] = 'E',
        component: Literal['real', 'imag', 'abs'] = 'abs',
        enforce_continuity: bool = True,
        axis: Optional[Literal['x', 'y', 'z']] = None,
        gap: float = 0.0,
        boundary_only: bool = False,
        balance_degenerate: bool = True,
        degeneracy_tol: float = 1e-6,
    ):
        """Reconstruct an EIGENMODE of the coupled chain over the whole geometry.

        :meth:`reconstruct_eigenmode` needs a single glued mesh, which a netlist
        of repeated sections does not have. This assembles the mode onto a
        compound mesh built by rigidly replicating the reference section, so a
        chain eigenmode can be viewed across the full structure.

        ``mode_idx`` is a mode of :meth:`get_resonant_frequencies`;
        :meth:`chain_eigenfrequencies` lists them with their frequencies.
        Returns ``(coefficient_function, compound_mesh, label)`` for
        ``netgen.webgui.Draw``.
        """
        evals, evecs, k = self._coupled_mode(mode_idx)
        coeffs = evecs[:, k]
        if balance_degenerate and self.n_structures > 1:
            coeffs = self._balance_degenerate_mode(evals, evecs, k, degeneracy_tol)
        x_uncoupled = self.W_coupled @ coeffs
        scales = np.ones(self.n_structures, dtype=complex)
        if enforce_continuity and self.n_structures > 1 and self.connections:
            # The interface rescaling compares DOFs on a unified mesh, which a
            # netlist of replicated sections does not have. The coupling has
            # already enforced continuity in the reduced space, so fall back to
            # unit scales rather than failing.
            if self.mesh is not None and self.fes is not None:
                scales = self._compute_eigenmode_scales(x_uncoupled)
            else:
                pr.debug("  chain eigenmode: no unified mesh, skipping "
                         "interface rescaling (unit scales)")

        vecs = []
        for i, struct in enumerate(self.structures):
            start = self._structure_dof_offsets[i]
            xi = struct.reconstruct(x_uncoupled[start:start + struct.r])
            vecs.append(np.asarray(xi) * scales[i])

        omega = float(np.sqrt(evals[k]))
        label = (f"{component}({field_type}) - chain eigenmode {mode_idx} @ "
                 f"{omega / (2 * np.pi) / 1e9:.4f} GHz")
        return self._assemble_chain(vecs, omega, field_type, component, label,
                                    axis=axis, gap=gap, boundary_only=boundary_only,
                                    caller="reconstruct_chain_eigenmode")

    # =========================================================================
    # Eigenmode Reconstruction and Visualization
    # =========================================================================

    def reconstruct_section_eigenmode(
        self,
        mode_idx: int = 0,
        section_idx: int = 0
    ) -> GridFunction:
        """Eigenmode of the coupled system, drawn on ONE section's own mesh.

        Netlist sections have independent meshes, so there is no single space to
        draw a chain mode on. The coupled eigenvector still spans every section;
        this slices out ``section_idx``'s reduced coordinates and lifts them
        through that section's basis.  ``mode_idx`` is a mode of
        :meth:`get_resonant_frequencies`.
        """
        from ngsolve import GridFunction
        if not (0 <= section_idx < self.n_structures):
            raise IndexError(f"section_idx {section_idx} out of range "
                             f"[0, {self.n_structures - 1}]")

        evals, evecs, k = self._coupled_mode(mode_idx)
        pr.info(f"mode {mode_idx} at {np.sqrt(evals[k]) / (2 * np.pi) / 1e9:.4f} GHz in "
                f"{self.domains[section_idx]}")

        x_uncoupled = self.W_coupled @ evecs[:, k]
        struct = self.structures[section_idx]
        start = self._structure_dof_offsets[section_idx]
        x_full = struct.reconstruct(x_uncoupled[start:start + struct.r])

        mesh, fes = self._section_mesh_fes(section_idx)
        E_gf = GridFunction(fes)
        vec = E_gf.vec.FV().NumPy()
        n = min(len(vec), len(x_full))
        vec[:] = 0
        vec[:n] = np.real(x_full[:n]) if not fes.is_complex else x_full[:n]
        return E_gf
