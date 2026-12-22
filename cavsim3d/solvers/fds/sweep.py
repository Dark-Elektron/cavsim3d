"""The frequency sweep: choice of the solver, factorisation or iteration, checkpoints."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, List, Optional
import time
from pathlib import Path
import numpy as np
from ngsolve import (HCurl, BilinearForm, LinearForm, TaskManager, curl, dx, Norm, Parameter,
                     preconditioners)
from ngsolve.krylovspace import GMResSolver, CGSolver
from cavsim3d.solvers.nedelec import hcurl_flags
from cavsim3d.core.constants import mu0, eps0
from cavsim3d.utils.names import region_pattern
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import listed, plural
from cavsim3d.solvers.fds.factorisation import (_DIRECT_SOLVER, _PARDISO_OPTIONS, _factorise,
                                                _update_in_place, _available_memory,
                                                direct_memory_estimate, _nnz)


class SweepMixin:
    """The frequency sweep: choice of the solver, factorisation or iteration, checkpoints."""

    # === Iterative solver helpers ===

    def _resolve_solver_type(self, solver_type: str, fes, nnz: Optional[int] = None) -> str:
        """Resolve 'auto': 'direct' when the factorisation fits in free memory.

        A factorisation serves every right-hand side of a sample (port modes
        and beams) and is never slowed down by a resonance, so it is preferred
        whenever it fits in ``AUTO_MEMORY_SHARE`` of the free memory; otherwise
        the sweep runs iteratively.  ``nnz`` is the number of entries of the
        system matrix (that of K).  Without a memory reading the choice falls
        back to ``AUTO_DOF_THRESHOLD`` unknowns.  Why the iterative solver was
        chosen goes into the line of the sweep (``_why_iterative``).
        """
        self._why_iterative = ''
        if solver_type != 'auto':
            return solver_type
        ndof = fes.ndof if fes is not None else 0
        free = _available_memory()
        if free is None or nnz is None:
            chosen = 'iterative' if ndof > self.AUTO_DOF_THRESHOLD else 'direct'
            limit = f"{self.AUTO_DOF_THRESHOLD:,} unknowns, free memory unknown"
            pr.info(f"{chosen} solver: {ndof:,} unknowns (the limit is {limit})")
            if chosen == 'iterative':
                self._why_iterative = f"more than {limit}"
            return chosen
        n_free = int(sum(fes.FreeDofs()))
        need = direct_memory_estimate(
            n_free, nnz, complex_=fes.is_complex,
            symmetric=self._store_symmetric('direct'), inverse=_DIRECT_SOLVER)
        chosen = 'direct' if need <= self.AUTO_MEMORY_SHARE * free else 'iterative'
        memory = (f"a factorisation needs about {need / 1e9:.1f} GB of "
                  f"{free / 1e9:.1f} GB free")
        pr.info(f"{chosen} solver: {ndof:,} unknowns, {memory}")
        if chosen == 'iterative':
            self._why_iterative = memory
        return chosen

    def _merge_iterative_opts(self, user_opts: Optional[Dict]) -> Dict:
        """Merge user-supplied iterative options with defaults."""
        opts = dict(self.DEFAULT_ITERATIVE_OPTS)
        if user_opts:
            opts.update(user_opts)
        opts['method'] = str(opts['method']).lower()
        if opts['method'] not in self.ITERATIVE_METHODS:
            raise ValueError(f"iterative_opts['method'] must be one of "
                             f"{list(self.ITERATIVE_METHODS)}, got {opts['method']!r}")
        if str(opts['precond']).lower() == 'hcurlamg':
            # measured with NGSolve 6.2.2506 and 6.2.2608, alone and as BDDC's
            # coarse solver
            raise ValueError(
                "iterative_opts['precond'] = 'hcurlamg' is not available: NGSolve's "
                "HCurlAMG crashes the process for elements above order 1 and does not "
                "converge for A(w) at order 1. Use 'bddc' (the default).")
        return opts

    def _prepare_iterative(self, fes, opts: Dict):
        """Prepare FES for iterative solve (logging only, no mesh mutation)."""
        pr.info(f"{opts['method'].upper()} with preconditioner {opts['precond']!r}, "
                f"tol {opts['tol']:g} (relative), at most {opts['maxsteps']} steps")
        return fes

    def _solve_per_domain(
        self,
        store_snapshots: bool,
        solver_type: str = 'auto',
        iter_opts: Optional[Dict] = None,
        beam_only: bool = False,
    ) -> None:
        """Solve each domain on its own: its faces to other domains are ports.

        ``beam_only``: the port results are stored; solve the beam columns
        only, with the stored port solutions for h_Z.
        """
        iter_opts = iter_opts or self._merge_iterative_opts(None)

        for domain in self.domains:
            t_domain_start = time.time()
            domain_ports = self.domain_port_map[domain]
            fes = self._fes[domain]

            # Material properties for this domain (may span multiple mesh materials)
            mesh_mats = self._get_domain_mesh_materials(domain)
            domain_materials = [(mm, *self._material_props(mm)) for mm in mesh_mats]

            st = self._resolve_solver_type(solver_type, fes, nnz=_nnz(self.K.get(domain)))
            if st == 'iterative':
                fes = self._prepare_iterative(fes, iter_opts)
                self._fes[domain] = fes

            # Excitation order: the domain's ports, each with its modes
            excitation_keys = []
            for pm, port_m in enumerate(domain_ports):
                if port_m not in self.port_modes:
                    continue
                for mode_m in sorted(self.port_modes[port_m].keys()):
                    excitation_keys.append((pm, port_m, mode_m))
            n_excitations = len(excitation_keys)
            n_freqs = len(self.frequencies)

            u, v = fes.TnT()

            def add_operator(a_form, omega):
                # A(w) = K + jwC - w^2 (M - jD), per mesh material of the domain
                for mm, eps_r, mu_r, sigma, tand in domain_materials:
                    a_form += (1 / (mu0 * mu_r)) * curl(u) * curl(v) * dx(region_pattern([mm]))
                    a_form += -omega ** 2 * (eps0 * eps_r) * u * v * dx(region_pattern([mm]))
                    if sigma:
                        a_form += 1j * omega * sigma * u * v * dx(region_pattern([mm]))
                    if tand:
                        a_form += 1j * omega ** 2 * (eps0 * eps_r * tand) * u * v * dx(region_pattern([mm]))

            beam = self._make_beam_system(domain, fes, self.B[domain], excitation_keys,
                                          region_materials=mesh_mats)
            out = self._sweep(domain, fes, self.B[domain], add_operator, st, iter_opts,
                              store_snapshots, beam=beam,
                              port_x=self.snapshots[domain] if beam_only else None)
            if beam is not None:
                self._beam_raw[domain] = out['beam']
                if store_snapshots:
                    self._beam_affine(beam)
            if beam_only:
                continue
            Z_matrix = out['Z']

            # Z as the solver's internal row-first dict
            self._Z_per_domain[domain] = {}
            for col, (pm, port_m, mode_m) in enumerate(excitation_keys):
                for row, (pn, port_n, mode_n) in enumerate(excitation_keys):
                    key = f"{pn + 1}({mode_n + 1}){pm + 1}({mode_m + 1})"
                    self._Z_per_domain[domain][key] = Z_matrix[:, row, col]

            if store_snapshots and n_excitations:
                self.snapshots[domain] = out['snapshots']

            t_elapsed = time.time() - t_domain_start
            from cavsim3d.utils.timing import get_timing_registry
            get_timing_registry().record(
                f"per-domain solve [{domain}]", t_elapsed, category="FOM",
                n_samples=n_freqs, n_dofs=int(fes.ndof), n_ports=len(domain_ports),
                solver_type=st,
            )

            self._store_residuals(domain, n_freqs, out['iters'], out['residuals'], st,
                                  iter_opts, out['methods'])

    def _solve_global_coupled(
        self,
        store_snapshots: bool,
        solver_type: str = 'auto',
        iter_opts: Optional[Dict] = None,
        beam_only: bool = False,
        ) -> None:
        """Solve the entire structure as one coupled system.

        ``beam_only``: the port results are stored; solve the beam columns
        only, with the stored port solutions for h_Z.
        """
        t_start = time.time()

        if iter_opts is None:
            iter_opts = self._merge_iterative_opts(None)

        if self._fes_global is None:
            self._assemble_global_matrices()
        elif bool(self._fes_global.is_complex) != self._is_lossy():
            # a space rebuilt on reopening is real; losses need a complex one
            self._fes_global = HCurl(self.mesh, order=self.order, **hcurl_flags(self.nedelec),
                                     complex=self._is_lossy(), dirichlet=self.bc)

        fes = self._fes_global
        st = self._resolve_solver_type(solver_type, fes, nnz=_nnz(self.K_global))

        # Build spatially-varying material CoefficientFunctions
        eps_r_cf, mu_r_cf = self._build_material_cfs()
        sigma_cf, eps_tand_cf = self._build_loss_cfs()

        if st == 'iterative':
            fes = self._prepare_iterative(fes, iter_opts)
            self._fes_global = fes

        # For global solve, use external ports only for compound structures
        target_ports = self._external_ports if self.is_compound else self._ports

        # Build excitation ordering
        excitation_keys = []
        for pm, port_m in enumerate(target_ports):
            if port_m not in self.port_modes:
                continue
            for mode_m in sorted(self.port_modes[port_m].keys()):
                excitation_keys.append((pm, port_m, mode_m))
        n_excitations = len(excitation_keys)
        n_freqs = len(self.frequencies)

        # Record the (port, mode) order of the global Z/S matrix columns so the
        # dict labels and reference impedances are correct even when ports have
        # different numbers of modes.
        self._port_mode_order = [(p, m) for (_pm, p, m) in excitation_keys]

        u, v = fes.TnT()

        def add_operator(a_form, omega):
            # A(w) = K + jwC - w^2 (M - jD) -- exactly the K/M/C/D _global
            # matrices that the ROM and eigen solvers use
            a_form += (1 / (mu0 * mu_r_cf)) * curl(u) * curl(v) * dx
            a_form += -omega ** 2 * (eps0 * eps_r_cf) * u * v * dx
            if sigma_cf is not None:
                a_form += 1j * omega * sigma_cf * u * v * dx
            if eps_tand_cf is not None:
                a_form += 1j * omega ** 2 * eps0 * eps_tand_cf * u * v * dx

        beam = self._make_beam_system('global', fes, self.B_global, excitation_keys)
        out = self._sweep('global', fes, self.B_global, add_operator, st, iter_opts,
                          store_snapshots, beam=beam,
                          port_x=self.snapshots['global'] if beam_only else None)
        if beam is not None:
            self._beam_raw['global'] = out['beam']
            if store_snapshots:
                self._beam_affine(beam)
        if beam_only:
            return
        self._Z_matrix = out['Z']

        if store_snapshots and n_excitations:
            self.snapshots["global"] = out['snapshots']

        self._Z_global_coupled = self._Z_matrix.copy()
        # Expose per-frequency solve times (freq[Hz], seconds) for reporting.
        self._freq_solve_times = list(zip([float(f) for f in self.frequencies],
                                          out['times']))

        t_elapsed = time.time() - t_start
        from cavsim3d.utils.timing import get_timing_registry
        get_timing_registry().record(
            "coupled solve", t_elapsed, category="FOM",
            n_samples=n_freqs, n_dofs=int(fes.ndof), n_ports=len(target_ports),
            solver_type=st,
        )

        self._store_residuals('global', n_freqs, out['iters'], out['residuals'], st,
                              iter_opts, out['methods'])

    def _sweep(self, key: str, fes, B: np.ndarray, add_operator, st: str,
               iter_opts: Dict, store_snapshots: bool, beam=None,
               port_x: Optional[np.ndarray] = None) -> Dict:
        """Frequency sweep of one system:  A(w) x = w b  for every column b of B.

        ``add_operator(a_form, omega)`` adds A(w) to an empty BilinearForm on
        ``fes``; ``omega`` is a number or an NGSolve ``Parameter``.  Per sample,
        one factorisation (``st='direct'``) or one preconditioner
        (``'iterative'``) serves every column.  The direct sweep re-assembles one
        form with a ``Parameter`` and updates its factorisation in place; an
        iterative solve starts from the same column's solution at the previous
        sample.
        Samples of an interrupted sweep are read back from its checkpoint.

        ``beam`` (a :class:`~cavsim3d.solvers.beam.BeamSystem`, or None) adds
        one column per beam with the same factorisation / preconditioner: the
        load f - A g for the free unknowns, then e_s = x + g (two real columns,
        Re and Im, when the system is real).  ``port_x`` (the stored port
        solutions, one column per sample and excitation) skips the port
        solves: only the beam columns are solved, and ``Z`` stays zero.

        Returns a dict: ``Z`` (n_freqs, n, n) with Z = j B^T X; ``snapshots``
        (ndof, n_freqs * n) or None; per solve ``iters``, ``residuals`` and
        ``methods``; per sample ``times``; ``total_iters`` of the solves run;
        with a beam, ``beam``: ``kZ`` (n_freqs, n, S), ``hZ`` (n_freqs, L, n),
        ``zoc`` (n_freqs, L, S), ``snapshots`` (ndof, n_freqs * S) or None and
        the beam solves' ``iters`` and ``residuals``.
        """
        n_excitations = B.shape[1]
        n_freqs = len(self.frequencies)
        x_dtype = complex if fes.is_complex else float

        # Frequency-independent right-hand sides: the columns of B
        template_vec = LinearForm(fes)
        with TaskManager():
            template_vec.Assemble()
        template_vec = template_vec.vec
        rhs_base_vectors = []
        for col in range(n_excitations):
            vec = template_vec.CreateVector()
            vec.FV().NumPy()[:] = B[:, col]   # the assembled port load, no integration
            rhs_base_vectors.append(vec)

        freedofs = fes.FreeDofs()
        free_idx = np.array([i for i in range(fes.ndof) if freedofs[i]], dtype=np.int64)
        n_free = len(free_idx)
        pr.debug(f"{fes.ndof:,} unknowns, {n_free:,} of them free; "
                 f"{plural(n_excitations, 'right-hand side')}")

        # Samples an interrupted solve of this same sweep already computed
        ckpt, restored = self._open_sweep_checkpoint(
            key if port_x is None else f"{key}_beam", fes, n_free, B,
            store_snapshots, beam=beam, port_solves=port_x is None)

        Z = np.zeros((n_freqs, n_excitations, n_excitations), dtype=complex)
        # snapshots: one column per (sample, excitation), filled in place
        snaps = (np.empty((fes.ndof, n_freqs * n_excitations), dtype=x_dtype, order='F')
                 if store_snapshots else None)

        n_src = beam.n_sources if beam is not None else 0
        if beam is not None:
            n_path = beam.n_paths
            kZ = np.zeros((n_freqs, n_excitations, n_src), dtype=complex)
            hZ = np.zeros((n_freqs, n_path, n_excitations), dtype=complex)
            zoc = np.zeros((n_freqs, n_path, n_src), dtype=complex)
            beam_snaps = (np.empty((fes.ndof, n_freqs * n_src), dtype=complex, order='F')
                          if store_snapshots else None)
            beam_iters, beam_res = [], []
            rhs_beam = template_vec.CreateVector()
            xb_prev = None     # previous sample's free parts, per beam and part

        total_iters = 0
        self._stalled = 0      # Krylov solves that stopped before they converged
        iters, residuals, methods, times = [], [], [], []
        rhs_scaled = template_vec.CreateVector()
        sol_vec = template_vec.CreateVector()

        sym = self._store_symmetric(st)
        if st == 'direct':
            # one A(w) with w a Parameter: re-assembled into the same matrix,
            # so the factorisation is updated in place from sample to sample
            omega_p = Parameter(0.0)
            a_form = BilinearForm(fes, symmetric=sym, symmetric_storage=sym)
            add_operator(a_form, omega_p)
            inv_a = None

        with live.progress('sweep', '' if key == 'global' else key) as run:
            run.expect(n_freqs, done=len(restored))
            x_prev = None          # previous sample's solutions: Krylov start vectors
            for kk, freq in enumerate(self.frequencies):
                if kk in restored and port_x is not None:
                    r = restored[kk]
                    kZ[kk], hZ[kk], zoc[kk] = r['beam_kZ'], r['beam_hZ'], r['beam_zoc']
                    if store_snapshots:
                        beam_snaps[:, kk * n_src:(kk + 1) * n_src] = r['beam_x']
                    xb_prev = None
                    times.append(r['time'])
                    continue
                if kk in restored:
                    r = restored[kk]
                    Z[kk] = r['Z']
                    iters.extend(r['iters'].tolist())
                    residuals.extend(r['res'].tolist())
                    methods.extend(['restored'] * n_excitations)
                    times.append(r['time'])
                    if store_snapshots:
                        snaps[:, kk * n_excitations:(kk + 1) * n_excitations] = r['x']
                    x_prev = r['x']
                    if beam is not None:
                        kZ[kk], hZ[kk], zoc[kk] = r['beam_kZ'], r['beam_hZ'], r['beam_zoc']
                        if store_snapshots:
                            beam_snaps[:, kk * n_src:(kk + 1) * n_src] = r['beam_x']
                        xb_prev = None
                    continue

                run.stage(f"{freq / 1e9:.5g} GHz")
                t_freq_start = time.time()
                omega = 2 * np.pi * freq

                if st == 'direct':
                    omega_p.Set(omega)
                    with TaskManager():
                        a_form.Assemble()
                        if inv_a is None or not _update_in_place(inv_a):
                            inv_a = None    # released before the new one is built
                            inv_a = _factorise(a_form.mat, freedofs)
                else:
                    a_form = BilinearForm(fes, symmetric=sym, symmetric_storage=sym)
                    add_operator(a_form, omega)
                    precond = self._assemble_with_preconditioner(
                        a_form, fes, iter_opts['precond'])

                # All excitations of this sample with the one factorisation /
                # preconditioner
                x_all = np.zeros((fes.ndof, n_excitations), dtype=x_dtype)
                if port_x is not None:
                    x_all[:] = port_x[:, kk * n_excitations:(kk + 1) * n_excitations]
                for col in (range(n_excitations) if port_x is None else ()):
                    rhs_scaled.data = omega * rhs_base_vectors[col]
                    if st == 'direct':
                        # forward/backward substitution only: the factorisation is
                        # reused.  In a TaskManager: NGSolve >= 6.2.2608 runs PARDISO
                        # on its threads, and on one thread outside it.
                        with TaskManager():
                            sol_vec.data = inv_a * rhs_scaled
                        iters.append(0)
                        residuals.append(0.0)
                        methods.append('direct')
                    else:
                        # start from the same excitation's solution at the previous
                        # sample (fewer steps than a zero start)
                        sol_vec, n_it, res, used = self._solve_system(
                            fes, a_form, rhs_scaled, precond, iter_opts,
                            None if x_prev is None else x_prev[:, col], free_idx)
                        total_iters += n_it
                        iters.append(n_it)
                        residuals.append(res)
                        methods.append(used)
                    x_all[:, col] = sol_vec.FV().NumPy()

                beam_x = None
                if beam is not None:
                    # the beam columns: A x = f - A g on the free unknowns, e_s = x + g
                    beam_x = np.zeros((fes.ndof, n_src), dtype=complex)
                    xb_now = []
                    for j in range(n_src):
                        parts = []
                        for part, (g, f_vec) in enumerate(beam.lift_and_load(j, omega)):
                            rhs_beam.FV().NumPy()[:] = f_vec
                            rhs_beam.data -= a_form.mat * g.vec
                            if st == 'direct':
                                with TaskManager():
                                    sol_vec.data = inv_a * rhs_beam
                                beam_iters.append(0)
                                beam_res.append(0.0)
                            else:
                                sol_vec, n_it, res, _used = self._solve_system(
                                    fes, a_form, rhs_beam, precond, iter_opts,
                                    None if xb_prev is None else xb_prev[j][part], free_idx)
                                total_iters += n_it
                                beam_iters.append(n_it)
                                beam_res.append(res)
                            x_free = sol_vec.FV().NumPy().copy()
                            parts.append(x_free)
                            e_part = x_free + g.vec.FV().NumPy()
                            beam_x[:, j] += e_part if part == 0 else 1j * e_part
                        xb_now.append(parts)
                    xb_prev = xb_now
                    for j in range(n_src):
                        kZ[kk, :, j] = beam.port_voltages(j, omega, beam_x[:, j])
                    zoc[kk] = beam.voltages(omega, beam_x)
                    hZ[kk] = 1j * beam.voltages(omega, x_all)
                    if store_snapshots:
                        beam_snaps[:, kk * n_src:(kk + 1) * n_src] = beam_x

                # release this sample's preconditioner before the next one is built
                # (otherwise both are held at once); the factorisation is updated
                # in place, or released before it is replaced
                precond = None

                if port_x is not None:
                    times.append(time.time() - t_freq_start)
                    ckpt.write(kk, Z[kk], None, [], [], times[-1],
                               extra=dict(beam_kZ=kZ[kk], beam_hZ=hZ[kk], beam_zoc=zoc[kk],
                                          **({'beam_x': beam_x} if store_snapshots else {})))
                    if st == 'iterative':
                        run.outcome(self._krylov_text(beam_iters[-n_src:], beam_res[-n_src:]))
                    run.advance()
                    continue

                # Z = j B^T X
                Z[kk, :, :] = 1j * (B.T @ x_all)

                if store_snapshots:
                    snaps[:, kk * n_excitations:(kk + 1) * n_excitations] = x_all
                x_prev = x_all

                times.append(time.time() - t_freq_start)
                extra = None
                if beam is not None:
                    extra = dict(beam_kZ=kZ[kk], beam_hZ=hZ[kk], beam_zoc=zoc[kk])
                    if store_snapshots:
                        extra['beam_x'] = beam_x
                ckpt.write(kk, Z[kk], x_all if store_snapshots else None,
                           iters[-n_excitations:], residuals[-n_excitations:], times[-1],
                           extra=extra)
                if st == 'iterative':
                    run.outcome(self._krylov_text(iters[-n_excitations:], residuals[-n_excitations:],
                                                  methods[-n_excitations:]))
                run.advance()

            solver = "direct solver"
            if st == 'iterative':
                steps = self._krylov_text(iters + (beam_iters if beam is not None else []))
                solver = ", ".join(t for t in ("iterative solver", steps, self._why_iterative)
                                   if t)
            run.summary(plural(n_freqs, "frequency", "frequencies"),
                        f"{len(restored)} kept from the interrupted sweep" if restored else "",
                        solver, "the beam only" if port_x is not None else "")

        if self._stalled:
            pr.warning(
                f"{plural(self._stalled, 'solve', 'solves')} of the sweep stopped before "
                f"reaching the tolerance",
                context=(self._subject(), "" if key == 'global' else key),
                items=[('tol', float(iter_opts['tol'])), ('maxsteps', iter_opts['maxsteps']),
                       ('largest residual', float(np.max(residuals or beam_res)))],
                note="Their samples are not converged.",
                hint="Raise `iterative_opts={'maxsteps': ...}`, or solve with "
                     "`solver_type='direct'`. `plot_residual(per_excitation=True)` of the "
                     "results shows which samples they are.")

        out = dict(Z=Z, snapshots=snaps, iters=iters, residuals=residuals,
                   methods=methods, times=times, total_iters=total_iters)
        if beam is not None:
            out['beam'] = dict(kZ=kZ, hZ=hZ, zoc=zoc, snapshots=beam_snaps,
                               iters=beam_iters, residuals=beam_res)
        return out

    _PRECONDITIONERS = {
        'local': lambda a: preconditioners.Local(a),
        'multigrid': lambda a: preconditioners.MultiGrid(a),
        'bddc': lambda a: preconditioners.BDDC(a),
    }

    def _assemble_with_preconditioner(self, a_form, fes, name: str):
        """Register the named preconditioner, then assemble ``a_form``.

        NGSolve preconditioners hook into element assembly, so they must be
        created BEFORE ``Assemble()``.  ``'direct'`` factorises the assembled
        matrix instead.  Unknown names fall back to ``'local'`` with a warning.
        """
        name = str(name).lower()
        precond = None
        if name != 'direct':
            if name not in self._PRECONDITIONERS:
                pr.warning(f"There is no preconditioner {name!r}: 'local' is used",
                           context=self._subject(),
                           hint="`iterative_opts={'precond': ...}` takes "
                                + listed([repr(n) for n in (*sorted(self._PRECONDITIONERS),
                                                            'direct')], "or") + ".")
                name = 'local'
            precond = self._PRECONDITIONERS[name](a_form)
        with TaskManager():
            a_form.Assemble()
            if name == 'direct':
                precond = _factorise(a_form.mat, fes.FreeDofs())
        return precond

    def _store_symmetric(self, solver_type: str) -> bool:
        """Store and factorise the (complex) symmetric A(w) as symmetric?

        For the direct solver: with PARDISO's METIS ordering (NGSolve >=
        6.2.2608), for both element kinds.  Measured on a 182k-unknown guide,
        first kind, against the full matrix: a sample took 33 % less time with
        35 % less peak memory for a complex A(w), 13 % less time with 10 % less
        memory for a real one.  Otherwise only for second-kind elements: with
        minimum-degree ordering (NGSolve 6.2.2506) the symmetric factorisation
        of first-kind elements took ~50 % longer (1.1M-unknown cavity).
        """
        return solver_type == 'direct' and (_PARDISO_OPTIONS or self.nedelec == 'second')

    @staticmethod
    def _krylov_text(steps, residuals=(), methods=()) -> str:
        """Iterative solves in words: the Krylov steps each took, the largest relative
        residual, and how many GMRES had to finish."""
        steps = np.asarray(steps)
        if not steps.size:
            return ""
        many = f" (at most {steps.max()})" if steps.max() != steps.min() else ""
        words = [f"{steps.mean():.0f} steps per solve{many}"]
        if len(residuals):
            words.append(f"residual {np.max(residuals):.1e}")
        finished = sum(m == 'cocg+gmres' for m in methods)
        if finished:
            words.append(f"{finished} finished by GMRES")
        return ", ".join(words)

    def _checkpoint_root(self) -> Optional[Path]:
        """Folder of this solver's sweep checkpoints (None: no project).

        ``<project>/fds/checkpoint`` -- unless ``_checkpoint_dir`` redirects it:
        a netlist section solved in a scratch project keeps its samples in the
        importing project, so an interrupted netlist solve resumes too.
        """
        if getattr(self, '_checkpoint_dir', None) is not None:
            return Path(self._checkpoint_dir)
        root = getattr(self, '_project_path', None)
        return Path(root) / "fds" / "checkpoint" if root else None

    def _open_sweep_checkpoint(self, key, fes, n_free, rhs, store_snapshots, beam=None,
                               port_solves: bool = True):
        """The checkpoint of this sweep and the samples it already holds.

        Samples without stored solutions do not count when snapshots are
        wanted (they were written by a solve with ``store_snapshots=False``).
        With a beam the sweep's identity includes the beam definition and the
        sign of the beam voltage, and a sample counts only with its beam outputs.
        """
        from cavsim3d.solvers.beam import BEAM_VOLTAGE_SIGN
        from cavsim3d.solvers.sweep_checkpoint import (SweepCheckpoint, rhs_signature,
                                                       sweep_fingerprint)
        folder = self._checkpoint_root()
        if folder is None:
            return SweepCheckpoint(None, key), {}
        ckpt = SweepCheckpoint(
            folder, key,
            sweep_fingerprint(self.frequencies, fes.ndof, n_free, np.shape(rhs)[1],
                              self._material_signature(),
                              beam=(f"{beam.setup.fingerprint()} v{BEAM_VOLTAGE_SIGN:+d}"
                                    if beam is not None else None)),
            rhs_signature(rhs))
        need = ('beam_kZ', 'beam_hZ', 'beam_zoc') if beam is not None else ()
        restored = {k: r for k, r in ckpt.load().items()
                    if 0 <= k < len(self.frequencies)
                    and (not port_solves or r['x'] is not None or not store_snapshots)
                    and all(r.get(n) is not None for n in need)
                    and (beam is None or not store_snapshots
                         or r.get('beam_x') is not None)}
        if restored:
            pr.info(f"Resuming an interrupted sweep: {len(restored)} of "
                    f"{len(self.frequencies)} samples read from {ckpt.folder}")
        return ckpt, restored

    def _solve_system(self, fes, a_form, f_vec, precond, opts: Dict, x0=None,
                      free_idx=None):
        """Solve ``a_form.mat * x = f_vec`` with a preconditioned Krylov method.

        ``opts['method']`` is ``'cocg'`` (conjugate gradients with the
        unconjugated product, for complex symmetric matrices -- the default)
        or ``'gmres'``.  ``opts['tol']`` is relative to the right-hand side:
        the solve stops when the preconditioned residual is ``tol`` times that
        of the zero start vector, so a warm start ``x0`` (a numpy vector; zero
        if None) saves steps without tightening the tolerance.  A COCG solve
        that breaks down or stops at ``opts['maxsteps']`` without reaching the
        tolerance is continued by GMRES from its iterate.

        Returns
        -------
        x : BaseVector
            Solution.
        iters : int
            Krylov steps, of both methods when GMRES finished a COCG solve.
        residual : float
            True relative residual ||Ax - b|| / ||b|| on the free DOFs.
        method : str
            ``'cocg'``, ``'gmres'`` or ``'cocg+gmres'``.
        """
        mat = a_form.mat
        # a Preconditioner exposes .mat; the 'direct' option already is one
        pre = getattr(precond, 'mat', precond)
        sol = f_vec.CreateVector()
        if x0 is None:
            sol[:] = 0
        else:
            sol.FV().NumPy()[:] = x0
        pf = f_vec.CreateVector()
        r = f_vec.CreateVector()
        with TaskManager():
            pf.data = pre * f_vec
        tol = float(opts['tol'])
        iters, method = 0, opts.get('method', 'cocg')
        # The solver objects count their own steps: an iteration callback would
        # make NGSolve rebuild the solution at every step.  initialize=False
        # keeps the start vector; the first residual check is the start vector,
        # not a step.
        if method == 'cocg':
            # COCG's residual measure is sqrt|r^T P r|; relative to the zero start
            ref = np.sqrt(abs(pf.InnerProduct(f_vec, conjugate=False)))
            solver = CGSolver(mat=mat, pre=pre, conjugate=False, maxiter=opts['maxsteps'],
                              atol=max(tol * ref, 1e-300), printrates=opts['printrates'])
            with TaskManager():
                solver.Solve(rhs=f_vec, sol=sol, initialize=False)
            iters = max(solver.iterations - 1, 0)
            last = solver.residuals[-1] if solver.residuals else np.inf
            if not (np.isfinite(last) and last <= solver._final_residual):
                # broke down or stopped at maxsteps: GMRES continues from the
                # iterate (from the start vector if the iterate is not finite)
                if not np.all(np.isfinite(sol.FV().NumPy())):
                    if x0 is None:
                        sol[:] = 0
                    else:
                        sol.FV().NumPy()[:] = x0
                method = 'cocg+gmres'
        if method != 'cocg':
            solver = GMResSolver(mat=mat, pre=pre, maxiter=opts['maxsteps'],
                                 atol=max(tol * Norm(pf), 1e-300),
                                 printrates=opts['printrates'])
            with TaskManager():
                solver.Solve(rhs=f_vec, sol=sol, initialize=False)
            iters += max(solver.iterations - 1, 0)
            last = solver.residuals[-1] if solver.residuals else np.inf
            if not (np.isfinite(last) and last <= solver._final_residual):
                self._stalled += 1
        if opts['printrates']:
            pr.echo()
        with TaskManager():
            r.data = mat * sol - f_vec

        # Norms on the free DOFs only (Dirichlet rows are not solved for)
        if free_idx is None:
            fd = fes.FreeDofs()
            free_idx = np.array([i for i in range(fes.ndof) if fd[i]], dtype=np.int64)
        r_norm = np.linalg.norm(r.FV().NumPy()[free_idx])
        b_norm = np.linalg.norm(f_vec.FV().NumPy()[free_idx])
        rel_res = r_norm / b_norm if b_norm > 0 else r_norm

        return sol, iters, rel_res, method

    def _store_residuals(
        self,
        key: str,
        n_freqs: int,
        freq_iters: List[int],
        freq_residuals: List[float],
        solver_type: str,
        opts: Optional[Dict] = None,
        methods: Optional[List[str]] = None,
    ) -> None:
        """Store the per-sample Krylov steps and residuals of one solve.

        ``opts`` (the iterative options) adds ``method``, ``maxsteps`` and
        ``tol``, so a plot can show which solves stopped at the step limit;
        ``methods`` (one entry per solve) counts the COCG solves that GMRES
        finished.
        """
        if not hasattr(self, '_residuals'):
            self._residuals = {}

        if freq_iters:
            n_excitations = len(freq_iters) // n_freqs
            raw_iters = np.array(freq_iters).reshape(n_freqs, n_excitations)
            raw_res = np.array(freq_residuals).reshape(n_freqs, n_excitations)
        else:
            raw_iters = np.zeros((n_freqs, 1))
            raw_res = np.zeros((n_freqs, 1))

        self._residuals[key] = {
            'frequencies': self.frequencies.copy(),
            'iterations': raw_iters.mean(axis=1),
            'residuals': raw_res.min(axis=1),
            'iterations_per_excitation': raw_iters,
            'residuals_per_excitation': raw_res,
            'solver_type': solver_type,
        }
        if solver_type == 'iterative' and opts:
            self._residuals[key]['method'] = str(opts.get('method', 'gmres'))
            self._residuals[key]['maxsteps'] = int(opts['maxsteps'])
            self._residuals[key]['tol'] = float(opts['tol'])
            self._residuals[key]['gmres_fallbacks'] = int(
                sum(m == 'cocg+gmres' for m in (methods or [])))
