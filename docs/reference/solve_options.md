# solve() options

Options of `proj.fds.solve()` (the full-order sweep) and of `solve()` on reduced and joined
models. Every option can be passed as a keyword or inside `config={...}`; keywords win.

```python
proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30, order=2, nportmodes=[2, 1])
proj.fds.solve(config=dict(fmin=1.0, fmax=3.0, nsamples=30, order=2))
```

With results in the project, an option that is left out is not compared with theirs
([How to control recomputation](../how-to/rerun_and_resume.md)). Only `nsamples` is, and every
option in a chain of repeated or imported parts: there, leaving one out stands for its default.

If a call solves again, what it leaves out is the default, except for `order`, `nedelec`,
`mode_source` and `mode_source_internal`, which stay as they were, and `nportmodes` and the
`qtem_...` options, which stay until the next mesh.

A name that is not an option raises `TypeError` and suggests the closest one
(`n_port_modes=2` → "did you mean 'nportmodes'?"). The reduced and joined models accept a
config written for the full-order solve: its full-order options have no effect there.

## Full-order solve: `proj.fds.solve()`

### Sweep

| Option | Type | Default | Meaning |
|---|---|---|---|
| `fmin`, `fmax` | float | required | band, in GHz; finite, `0 < fmin <= fmax` |
| `nsamples` | int | 100 | number of equally spaced frequencies, `fmin` and `fmax` included (a whole number >= 1) |
| `rerun` | None, bool | `None` | `None`: reuse stored results for the same request, recompute when it changed. `True`: always recompute, and drop every stored full-order result and an interrupted sweep's samples. `False`: keep stored results whatever the request |
| `verbose` | None, bool | `None` | `True`: more detail in the output of this solve, such as a line per sample. `None`: as set with `cavsim3d.set_verbose()` ([What the code prints](../how-to/output.md)) |

### Discretisation

| Option | Type | Default | Meaning |
|---|---|---|---|
| `order` | int | 3 | polynomial order of the finite elements |
| `nedelec` | `"first"`, `"second"` | `"first"` | Nédélec element kind; projects saved without the setting keep `"second"` |

### Ports

| Option | Type | Default | Meaning |
|---|---|---|---|
| `nportmodes` | int, list, dict | 1 | modes per port: one count for all, a list in `port_map()` order, or `{port: count, "default": count}` |
| `mode_source` | `"analytic"`, `"numeric"` | `"analytic"` | port modes of external ports: closed form (rectangular, circular, coaxial) or a 2D eigenproblem on the port face |
| `mode_source_internal` | `"analytic"`, `"numeric"` | `"analytic"` | the same for internal ports between parts |
| `impedance_reference` | `"line"`, `"wave"` | `"line"` | reference impedance of TEM ports; TE/TM modes always use their wave impedance |
| `qtem_ports` | list of str | auto | ports solved as quasi-TEM (inhomogeneous cross-section, e.g. microstrip); detected automatically when a port holds several materials and its faces are named per material or its conductor edges are given |
| `qtem_conductor_bbnd` | str | from the geometry | conductor edges on the port plane, e.g. `"microstrip_edges|ground_edges"` |
| `qtem_voltage_path` | – | from the geometry | integration path of the line voltage for the power-voltage impedance |

### Linear solver

| Option | Type | Default | Meaning |
|---|---|---|---|
| `solver_type` | `"auto"`, `"direct"`, `"iterative"` | `"auto"` | `"auto"`: factorise when the factorisation fits in 60 % of the free memory (estimated from the unknowns and the matrix entries), otherwise solve iteratively; `"direct"`: sparse factorisation (PARDISO; NGSolve's sparse Cholesky on macOS); `"iterative"`: Krylov solver with a preconditioner. One factorisation or preconditioner per sample serves every port mode and beam |
| `iterative_opts` | dict | `{"method": "cocg", "precond": "bddc", "maxsteps": 500, "tol": 1e-8, "printrates": False}` | settings of the iterative solver; given keys replace the defaults. `method`: `"cocg"` (conjugate gradients for complex-symmetric systems; a solve that stops at `maxsteps` or breaks down is finished by GMRES) or `"gmres"`. `tol`: relative to the right-hand side, so the start vector from the previous sample saves steps without tightening it |

<!-- not published yet:
Beams are not `solve()` options: `proj.add_beam()` defines them, and every solve then adds
their columns ([How to compute the beam impedance](../how-to/beam_impedance.md)).
-->

### Several parts or domains

| Option | Type | Default | Meaning |
|---|---|---|---|
| `per_domain` | bool | `True` | solve each part / domain on its own (the input of `foms.reduce()`); `False`: solve the whole mesh as one system. The results of both are kept for the same request. Ignored for a single part |
| `global_method` | `"coupled"`, None | `"coupled"` | `"coupled"` with `per_domain=False` solves the whole mesh; `None` keeps only per-domain results |
| `store_snapshots` | bool | `True` | keep the field solutions; needed by `reduce()` and field plots. `True` in the call: solve again if the stored results lack them |
| `compute_s_params` | bool | `True` | compute S from Z. `True` in the call: solve again if the stored results lack S |

## Reduced and joined models: `rom.solve()`, `roms.solve()`, `concat.solve()`

| Option | Type | Default | Meaning |
|---|---|---|---|
| `fmin`, `fmax`, `nsamples` | | as above | band in GHz and number of samples |
| `frequencies` | array of float | – | any frequencies in GHz, in place of `fmin`, `fmax` and `nsamples` (a call may not give both). Sorted, repeats dropped. Use it to place points on narrow resonances |
| `rerun` | None, bool | `None` | as above |
| `solver_type` | str | `"auto"` | dense solver choice for the small reduced system |
| `verbose` | None, bool | `None` | as above |
| `compute_s_params` | bool | `True` | (joined models) compute S from Z |
| `store_snapshots` | bool | `True` | keep and save the reduced solution of every frequency (frequencies × reduced unknowns × port modes). `False`: S, Z and the beam blocks only; a field at one frequency is solved again when asked for. Use `False` for long sweeps of large joined models |

## Return value

A dictionary; see [Results](results.md).
