# How to reuse and share projects

A solved and reduced project can be used as a part of another project, and a project can be
made self-contained for sharing or archiving. This page shows both.

## Use a solved project as a part

```python
part = proj.import_project("../simulations/coupler", name="coupler")
print(part)
```

```text
Imported project  coupler
  source  simulations/coupler
  used    read where it is
  holds   a reduced model
  ports   port1, port2
  valid   0.5 to 2.9 GHz
```

It shows what the source holds (a reduced model, full-order results or only a geometry), its
ports and the band its reduced model was trained on. `n=2` uses it twice. Add other parts before or after
it as usual, then run the normal pipeline:

```python
proj.fds.solve(fmin=0.5, fmax=2.9, nsamples=25)          # prints the solve plan
concat = proj.fds.foms.reduce(tol=1e-6).concatenate()
concat.solve(fmin=0.5, fmax=2.9, nsamples=2000)
```

## Read the solve plan

`solve()` prints one line per unique part before computing:

```text
● Solve plan
  chain · imported: section
  Each part is solved once, on its own; the parts are joined through their port modes.

    section  reuse     imported (reference) · its reduced model fits the request
    stub     compute   geometry · full-order solve, 25 samples
```

- `reuse`: the saved reduced model covers the request; nothing is computed for it.
- `reduce`: a full-order model exists; it is reduced in this project.
- `recompute`: the saved results do not cover the request (band, port modes). The part is
  solved again from the source's geometry, **in this project**.

The source project is never written. In a script, a `recompute` of an imported part runs
only with `rerun=True`:

```python
proj.fds.solve(fmin=0.5, fmax=3.5, nsamples=31, rerun=True)
```

## Copy instead of reference

```python
proj.import_project("../simulations/coupler", name="coupler", mode="copy")
```

A copy is independent of the source: it keeps working if the source is moved or deleted,
and it does not follow later changes to the source.

## Make a project self-contained before sharing

```python
n = proj.localize()          # copies every referenced part into the project
print(n, "part(s) copied")
```

Then share or archive the whole project folder. It can be opened elsewhere with
`EMProject(name, base_dir)`.

## When the source has changed

On reopening, a project warns if a referenced source moved or was solved again since it was
imported. Solve again to pick up the change, or `localize()` to keep the version you have.

## Open a project saved with an older NGSolve

NGSolve 6.2.2608 stores meshes differently and cannot read a mesh saved by an older
version. Such a project opens with a warning and without its mesh; its stored results
(S, Z, reduced models) are still read, so sweeps of a reduced model work as before. To
work with the mesh again, do one of the following:

- Open the project with the NGSolve it was saved with, in a separate environment:

  ```bash
  pip install ngsolve==6.2.2506
  ```

- Solve it again with the current NGSolve, which meshes it anew:

  ```python
  proj = EMProject(name, base_dir)
  proj.fds.solve(config=..., rerun=True)    # the request it was solved with
  ```

  From then on the project opens with its mesh. The new mesh can differ slightly from the
  old one, so the results can change within the discretisation error.

An imported part whose source was saved with an older NGSolve behaves the same way: its
results are read, but fields that need its mesh are not available until the source is
solved again.

**See also:** [Reuse a solved project](../tutorials/multi_part/reuse_projects.ipynb)
(tutorial); [Parts, joins and netlists](../explanation/parts_and_joins.md).
