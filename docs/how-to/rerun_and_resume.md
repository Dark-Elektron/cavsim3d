# How to control recomputation and resume a stopped sweep

Every stage saves its results as it finishes. This page shows how to reopen a project, when
`solve()` reuses those results, how to force or prevent a recomputation, and how to finish a
sweep that was interrupted.

## Reopen a saved project

Create the project with the same `name` and `base_dir`, **without** `overwrite=True`:

```python
from cavsim3d.core.em_project import EMProject

proj = EMProject(name="my_project", base_dir="./simulations")
```

The output says that the project is reopened and what it holds. The geometry, mesh, solver
results, reduced models and concatenated models are all available again, for example
`proj.fds.fom`, `proj.fds.fom.rom` or `proj.fds.foms.roms.concat`.

!!! warning
    `overwrite=True` deletes the project folder, results included. Use it only to start a
    project from scratch. A folder that is not a cavsim3d project is never deleted: the call
    raises `FileExistsError` instead.

## Let `solve()` decide (the default)

With the default `rerun=None`, `solve()` compares the request with the stored results:

```python
proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30)   # same request: returns the stored results
proj.fds.solve(fmin=1.5, fmax=3.0, nsamples=30)   # different request: recomputes
```

A change of frequency range, number of samples, element order or kind, port-mode counts,
port settings, materials or geometry counts as a different request. An option that is left
out does not, except `nsamples`, which is then 100. Before recomputing, `solve()` prints what
changed:

```text
● The request differs from the stored results: solving again
  my_project

    fmin  1.0 -> 1.5

  → rerun=False keeps the stored results.
```

If the geometry changed, the solve uses its new mesh, so mesh it first:

```python
proj.geometry = RectangularWaveguide(a=0.09, L=0.1, maxh=0.03)   # meshed when it is made
proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30)                  # solves the new guide

proj.geometry.define_ports(xmin=True, xmax=True)                 # drops the mesh
proj.generate_mesh(maxh=0.03)
proj.fds.solve(fmin=4.0, fmax=5.0, nsamples=30)
```

A script that runs again and builds the same geometry with the same mesh gets the stored
results.

`store_snapshots=True` or `compute_s_params=True` also solves again if the stored results were
made without the field solutions or the S-parameters.

The same rule applies to `rom.solve()` and `concat.solve()`. Recomputing a full-order sweep
also discards the reduced and concatenated models built from it.

## Solve per domain and in one piece

A model of several glued parts or domains can be solved domain by domain, the default, and in
one piece. The project keeps both results if they are for the same request:

```python
proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30)                      # proj.fds.foms
proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30, per_domain=False)    # proj.fds.fom
```

The second call only solves the model in one piece. The results of the domains stay, with the
models reduced and joined from them. A different request drops both results, and so does
`rerun=True`.

Without `per_domain`, a call for the same request returns what is stored: the results of the
domains, or, if there are none, those in one piece.

## Force a recomputation

```python
proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30, rerun=True)
```

`rerun=True` also discards the samples of an interrupted sweep (see below), and every other
full-order result of the model.

## Keep the stored results whatever the request

```python
res = proj.fds.solve(fmin=1.5, fmax=3.0, nsamples=30, rerun=False)
```

If the request differs, `solve()` warns that the returned results do not match it.

## Chains of repeated or imported parts

For a chain, `solve()` prints a plan with one line per part. A part solved before with the
same settings and the same geometry is reused, in the same session or after reopening:

```text
● Solve plan
  chain · repeated: cell (n=2)
  Each part is solved once, on its own; the parts are joined through their port modes.

    cell  reuse   geometry · its full-order results from an earlier solve
```

In a chain, an option that is left out does count: it stands for its default.

The reduced models can be rebuilt with another tolerance at any time; they are reduced from
the stored full-order results, and a part already reduced with the same `tol` is reused:

```python
roms = proj.fds.foms.reduce(tol=1e-6)
roms = proj.fds.foms.reduce(tol=1e-9)     # again, tighter
concat = roms.concatenate()
```

After reopening, `proj.fds.foms`, `proj.fds.foms.roms` and `proj.fds.foms.roms.concat`
(with its last sweep) are available without solving again.

## Resume an interrupted sweep

A full-order sweep writes every finished frequency sample to `fds/checkpoint/` as it goes. If
the sweep stops (a stopped kernel, a crash, a closed laptop), call `solve()` again with the
same request:

```python
proj = EMProject(name="my_project", base_dir="./simulations")   # after a kernel restart
proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30)                 # computes the missing samples only
```

A stored sample is reused only for the same frequencies, mesh, element order, port modes and
materials; the solver type may change in between. For a project of several parts, parts that
had finished are read back and the interrupted part continues. The checkpoint folder is
removed once the complete results are saved.

## Troubleshooting

- **A reopened project recomputes although nothing changed**: something in the request
  differs from the stored one: read the list of changes `solve()` prints. A common cause is an
  option written in another way, such as `nportmodes=1` in one call and `nportmodes=[1, 1]` in
  the other. In a chain, it can also be an option given in only one of the calls.
- **`Could not fully delete existing project`**: another program (or a second notebook) holds
  a file of the project open. Close it and create the project again.

**See also:** [The project folder](../explanation/project_layout.md) for what is stored where;
[solve() options](../reference/solve_options.md) for every option.
