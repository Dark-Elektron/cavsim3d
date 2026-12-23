# Changelog

Notable changes to cavsim3d. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

No version has been released yet. The entries compare with the code published on
2026-08-21.

### Added

- **Projects of several parts.** `proj.import_geometry(path, name=...)`,
  `proj.create_primitive(kind, name=...)`, `proj.import_project(path, name=...)` and
  `proj.add(name, part)` add a part; the same name replaces it, and `n=N` repeats it. The
  parts are chained in list order along `proj.main_axis` (Z unless set), and `proj.parts`
  lists them.
- **Glued and coupled parts.** Plain geometry is meshed as one conformal mesh. An imported
  or repeated part is solved once and coupled to its neighbours through the modes of the
  ports that face each other. `asm.set_mesh_strategy('glued' | 'coupled')` overrides the
  choice.
- **Reuse of solved projects.** `proj.import_project(..., mode='reference')` (the default)
  reads another project's results in place, `mode='copy'` copies them in, and
  `proj.localize()` turns references into copies. The source project is never written:
  whatever an imported part lacks is computed into the importing project, and `solve()`
  first prints a plan (reuse, reduce or recompute).
- A chain's parts are reused by the next `solve()` with the same settings and geometry,
  also after reopening (`fds/sections.json`). `proj.fds.foms.reduce()` can be called again
  with another `tol`, and reopening restores `proj.fds.foms`, `.roms` and `.roms.concat`
  with its last sweep.
- An interrupted full-order sweep resumes from the finished samples in `fds/checkpoint/`.
- `solve(rerun=None)`, the default: the stored results are returned for the same request,
  and recomputed when the request changed, with a list of what changed.
- First-kind Nédélec elements, `solve(nedelec='first')`, the default. Projects saved
  without the setting keep `'second'`.
- `solve(impedance_reference='line' | 'wave')` for TEM ports. The TE and TM modes of a
  coaxial port are referred to their own wave impedance.
- **Bodies of revolution**: the cavsim2d models `EllipticalCavity`,
  `EllipticalCavityFlatTop`, `RFGun`, `Pillbox`, `SplineCavity`, `Beampipe`, `BLA`,
  `Bellows` and `Taper` (`cavsim3d.geometry.axisymmetric`), with cavsim2d's names and
  arguments, revolved about Z. Also available as primitives, for example
  `proj.create_primitive('elliptical_cavity', ...)`.
- `set_materials()` on every geometry, not only on CAD imports.
- Eigenfrequencies of the full-order model: `proj.fds.get_resonant_frequencies()`.
- Figures of merit of an eigenmode: `get_figures_of_merit(i)` (R/Q, Eacc, peak surface
  fields, wall Q, G, Rsh, transverse kick, Q_diel), `get_rq(i)` and
  `get_cell_coupling(i_0, i_pi)`.
- Loaded and external Q of the resonances: `rom.get_external_q(fmin, fmax)`.
- `concat.port_map()` and `concat.print_port_map()`: which part (or copy) and which of
  its own ports each external port of a joined model is.
- `cavsim3d.analysis`: `network_matrix`, `port_mode_labels`, `keep_port_modes`,
  `plot_matrix`, `plot_entries` and `band_difference`, to compare S or Z with a reference.
- `from cavsim3d import EMProject`.
- `RectangularWaveguide` accepts `length=` and `CircularWaveguide` accepts `L=`, so the
  two take the same keywords.
- `Assembly.add(..., attach_port=...)` names the port of the neighbouring part to join.
- `CITATION.cff`, issue and pull-request templates, a release workflow and pre-commit
  hooks.
- **Beam excitation.** `proj.add_beam(name, x=, y=)` adds a beam (a line current of 1 A
  at the speed of light along the main axis) and `proj.add_beam_path(name, ...)` a voltage
  path without current; both are saved in `project.json`. A full-order solve then also
  assembles the generalised impedance matrix `fom.z_tilde = [[Z, k_Z], [h_Z, z_oc]]` and
  converts it to the CSC-BEAM matrix `fom.s_csc = [[S, k], [h, z_b]]`, the dimensionless
  generalised scattering matrix `fom.s_tilde` (the beam as a port with waves, referred to
  `fom.beam_zref`, 376.73 Ohm unless set) and the generalised admittance matrix
  `fom.y_tilde` (labels `b(1)`, ...; docs/theory/generalised_matrices.md derives each from
  the weak form, docs/theory/beam_conversions.md converts between them, and the conversions
  are functions of `cavsim3d.solvers.beam`). The beam voltage is
  v = -int E_z exp(+j k_b z) dz: the beam is a port oriented like the port modes, 1/2 Re(v i*)
  is the power it gives the structure, and the beam row of `s_csc` is the negative of the
  CSC-BEAM paper's. Also `fom.beam_impedance()` (Z_par = z_b),
  `fom.beam_field(i)` and the plots `plot_z_tilde()`, `plot_s_csc()`, `plot_s_tilde()`,
  `plot_beam_impedance()`. The scattered field is
  solved with the same factorisation as the port modes; the beam line need not be part of
  the mesh; materials off the beam line add a contrast load. Single parts and glued
  parts (per part or in one piece); `foms.concatenate()` joins the parts' S~_CSC at the
  faces between them. A beam added to a solved project solves only the beam columns.
  Without a beam the port results are unchanged. Files: `z_tilde/`, `s_csc/`,
  `snapshots_beam/`, `matrices/beam_<part>.h5`, `port_modes/beam_port_fields.pkl`; an
  `s_tilde/` folder of an earlier development version is read as `s_csc/`, and a `z_tilde`
  or `s_csc` file saved with v = +int E_z exp(+j k_b z) dz (no `beam_voltage_sign`) has its
  beam rows negated when read. `beta = 1` and a beam in vacuum only.
- **Beams through repeated or imported parts.** Each unique part of a chain is solved
  once with the beam where it runs through it, in the part's own frame (the beam is given
  in the first part's frame; each next part sits with its joined face centred on the face
  it joins). `proj.fds.foms.concatenate()` joins the copies through their S~_CSC, each with
  the beam's phase at its position. A part imported from a project solved without a beam
  gets its beam columns computed in the importing project from its stored port
  solutions; that project is never written.
- **Reduced models with the beam.** `fom.reduce(tol)` and `foms.reduce(tol)` reduce the
  beam column with the port columns when the full-order sweep kept its field snapshots:
  `rom.z_tilde`, `rom.s_csc`, `rom.beam_impedance()` at any frequency of the band, without the mesh.
  The PEC walls carry the beam's data as a lift; the beam's load and outputs, whose phase
  runs along the structure, are interpolated in frequency at Chebyshev points of the band
  widened by 10 % on each side (docs/theory/beam_reduction.md). `roms.concatenate()`
  joins reduced parts with the beam (repeated, imported or glued) at the frequencies of
  every `concat.solve()`.
- With a beam defined, `generate_mesh()` curves the mesh to order 4 unless `curve_order`
  is given. The solve warns when a beam runs past curved walls meshed to a lower order.
- **Transverse beam impedance.** `proj.add_transverse_beams(d)` adds two beams per
  transverse plane at +-d, and `transverse_impedance(plane)` on every result with a beam
  gives Z_perp in Ohm/m from the double difference of their impedances (Panofsky-Wenzel):
  the dipole part, without the monopole and quadrupole parts or a coupler's kick.
- `get_hom_power(current)` on every result with a beam: the power the beam leaves in each
  port mode and port, from the amplitudes of the beam current's spectral lines at the
  result's frequencies. `cavsim3d.analysis.bunch_train_spectrum()` gives the lines of a
  train of Gaussian bunches. Joined models now keep the reference impedances of their
  port modes with S~_CSC.
- The transverse kick per plane: `get_figures_of_merit()` adds `Vt_x`, `Vt_y`,
  `R/Q_t_x`, `R/Q_t_y`, `k_kick_x` and `k_kick_y` (the planes across the beam axis), and
  `get_rq()` returns the voltage with its phase as `V_complex`, so the multipole parts of
  a mixed mode can be separated from lines at opposite offsets.
- `rom.solve(frequencies=...)` and `concat.solve(frequencies=...)` take any array of
  frequencies in GHz in place of `fmin`, `fmax` and `nsamples`, for example points on the
  narrow resonances that `get_external_q()` finds.
- `rom.solve(store_snapshots=False)` and `concat.solve(store_snapshots=False)` keep and
  save S, Z and the beam blocks only, not the reduced solution of every frequency (709 MB
  for a module of two reduced cavities at 6001 frequencies). A field at one frequency is
  then solved again when asked for, and `concat.reduce()` solves the states it needs.
- **One layout for everything the code prints**: warnings, errors, notices and finished
  runs, with colour in a terminal and in Jupyter. A message names the project, the line of
  the user's code and what to do. A line at the bottom shows what a run is doing and how
  far it is; a summary replaces it when the run ends
  ([how to read and control it](docs/how-to/output.md)).
- `cavsim3d.set_output(progress=, color=, unicode=, width=)`, `cavsim3d.set_verbose()` and
  `with cavsim3d.verbose():`. Warnings have the class `cavsim3d.CavsimWarning` (a
  `UserWarning`), so they can be filtered.
- Projects, geometries, the solver, its results, the reduced and the joined models show
  what they hold and what can be called on them, with `print()` or as the last line of a
  notebook cell. `solve()` returns a dictionary that shows as a table of its contents.
- A warning when solves of an iterative sweep stop before reaching the tolerance, with how
  many did.

### Changed

- NGSolve 6.2.2608 (was 6.2.2506), which needs Python 3.10 or newer; Python 3.9 is no
  longer supported. Netgen 6.2.2608 meshes a geometry slightly differently, so results
  differ from 6.2.2506 within the discretisation error. NGSolve no longer links MKL: its
  PARDISO loads MKL from the `mkl` package at run time, which stays a dependency on Linux
  and Windows.
- The direct sweep factorises A(w) once and updates the factorisation in place at the
  next samples, orders the unknowns with METIS, refines a solution only after perturbed
  pivots (options of NGSolve 6.2.2608), and stores A(w) as symmetric with either element
  kind (first-kind matrices were stored in full). With NGSolve's defaults the upgrade made
  sweeps slower. Measured on a 155k-unknown waveguide (6 samples, 4 port modes),
  `solve()` took 12 s for a lossless model (20 s with NGSolve 6.2.2506, 41 s with
  6.2.2608's defaults) and 14 s for a lossy one (40 s, 56 s), with a peak memory of
  1.2 GB instead of 2.1 GB and 2.0 GB instead of 3.5 GB.
- A project saved with an NGSolve older than 6.2.2608 opens without its mesh, with a
  warning that says what to do. NGSolve 6.2.2608 cannot read those meshes: one of a curved
  geometry failed to load, or took all free memory. A mesh file's version is now checked
  before the file is read. The stored results and reduced models are read as before;
  `solve(rerun=True)` meshes and solves the project again, or the older NGSolve, in another
  environment, opens it unchanged.
- `solve(solver_type='auto')` is the default: a direct factorisation when it fits in 60 %
  of the free memory (estimated from the number of unknowns and matrix entries), the
  iterative solver otherwise. The default used to be `'iterative'`.
- The iterative solver is COCG (conjugate gradients for complex-symmetric systems) with a
  BDDC preconditioner; a solve that stalls is finished by GMRES.
  `iterative_opts={'method': 'gmres'}` uses GMRES throughout. `tol` (default `1e-8`) is
  relative to the right-hand side; it used to be an absolute `1e-6`.
- `rom.solve()`, `roms.solve()` and `concat.solve()` save the sweep's own results (S, Z,
  snapshots, the beam's S~_CSC) and `timing.json`, not the whole project: the full-order
  results and the reduced or coupled matrices are left as they are. A 13-frequency
  reduced sweep of the TESLA cavity took 1.1 s, almost all of it rewriting unchanged
  files; it now takes 0.1 s. The joined model of glued parts reduced per domain
  (`proj.fds.foms.roms.concat`) now saves its sweep too.

- A part placed by `Assembly.add(position=...)` stays where it is put. A gap or an overlap
  of less than 0.1 m (and half the longer part) to the part before it used to be closed
  without a message, which moved the part. Building now warns about gaps and overlaps, and
  says how large they are; only a difference of up to 1 µm is closed, as rounding.
  `after="a"` puts a part end to end with another, and `after=("a", 0.01)` leaves a gap of
  10 mm. A saved project keeps its mesh and results until it is meshed again.
- A model of several glued parts or domains keeps the results of its domains
  (`proj.fds.foms`) and of the whole model (`proj.fds.fom`, `per_domain=False`) side by
  side, if they are for the same request. A different request and `rerun=True` drop both.
- `solve()` raises `TypeError` for an option it does not know, and suggests the closest
  one (`n_port_modes=2` → "did you mean 'nportmodes'?"). Unknown options used to be
  ignored. `fmin`, `fmax` and `nsamples` are checked: finite, `0 < fmin <= fmax`, and
  `nsamples` a whole number of at least 1.
- Material properties are checked: real and finite, `eps_r` and `mu_r` above 0, `sigma`
  and `tan_delta` at least 0. A complex or text value used to become 1.
  `set_materials()` of a CAD import rejects unknown keys.
- A boundary is a port when its name starts with `port`, in any case. Any name containing
  "port" (`support_ring`) used to count; such a name now triggers a warning. Port names
  that differ only in case (`Port3`, `port3`) raise `ValueError`.
- Every named material of a mesh is a domain. When a material name contained "cell", the
  other materials used to be dropped.
- `export_touchstone()` renormalises S to 50 Ω by default (`z0=50.0`), so the file's
  `R 50` line is exact. `z0=None` writes S referenced to each port's own impedance, as
  before, and warns. The file name may be a `pathlib.Path`.
- `EMProject(name, overwrite=True)` deletes the folder only if it is a cavsim3d project;
  another folder, or a file, raises `FileExistsError`. A project name must be a single
  folder name: `""`, `"."`, `".."`, a path or an absolute path raise `ValueError`.
- `EMProject.load()` raises `FileNotFoundError` for a missing project, and `ValueError`
  with `overwrite=True`.
- Reading or plotting results that do not exist yet raises an error that names the call to
  run.
- Log output: the `cavsim3d` logger writes to the current `sys.stdout` and no longer
  propagates to the root logger. Colour is used only in a terminal or in Jupyter, and
  `NO_COLOR` and `FORCE_COLOR` are honoured. Importing the package no longer reconfigures
  `sys.stdout`.
- `get_resonant_frequencies()` of a reduced or joined model lists the resonances within
  10 % of its training band's edges; far from the band the projection has spurious
  eigenvalues. The mode indices of `get_eigenmode()`, `get_rq()`,
  `get_figures_of_merit()` and `get_external_q()` count the same list, and so do, on a
  joined model, `chain_eigenfrequencies()`, `chain_axis_profile()`,
  `reconstruct_chain_eigenmode()`, `reconstruct_eigenmode()` and `plot_eigenmode()`.
  These used to count every eigenvalue of the coupled matrix, the spurious ones below
  the band included, so the same index named another mode there. `fmin=` and `fmax=`
  list others (`fmin=0`: all).
- `NetlistSection.project` is always `None`: the scratch project a section is solved in
  is deleted once its results are copied into the project. `section.fom` reads them from
  there.
- The project folder: every stage folder holds only `matrices/`, `eigenmodes/`, `s/`,
  `z/`, `snapshots/` and the next stage's folder; parts are told apart by file name; each
  project has one `mesh/` and one `geometry/` folder.
- Port modes are identical on both faces of a join, and modes with equal cutoffs (TE20
  and TE01 when a = 2b) are numbered alike on every port.
- The notebook banner (logo, version and project name) is smaller, comes before the
  "Creating new project" line, and appears only when a project is created, not when one
  is reopened.
- The documentation notebooks leave their 3D views commented out, which keeps the
  notebooks and the site small. Uncomment them to see the geometry when running a
  notebook.
- Dependencies: `gmsh`, `tqdm`, `termcolor` and the `full` extra were removed; `dev` and
  `docs` extras were added. `requirements.txt` installs `-e .[dev]`. `threadpoolctl` is
  now a dependency.
- The POD factors the snapshot matrix as X = QR in place and passes only R to the SVD:
  about one copy of the snapshots in memory instead of several, which matters for a large
  model with a beam.
- The beam blocks of a reduced model and the joins of reduced sections run on one BLAS
  thread, and the join is computed for many frequencies at once. Measured on a module of
  eight reduced cavities on 16 cores, the join ran 10 times slower on every thread than
  on four, and about 100 times slower with three such processes at once.

### Deprecated

- `proj.n_port_modes`: the solver never read it. Pass `nportmodes` to `solve()`.
  Setting it warns.
- `proj.create_importer()`: use `proj.import_geometry()`.
- `proj.fds.import_model()`: use `proj.import_project()`.

### Removed

- Functions nothing used, among them `solver.compare_with()`, `cascade_s_matrices()`,
  `get_s_matrix()`, `get_z_matrix()`, `get_s_phase()`, `get_z_phase()` (use `S_dict`
  and `Z_dict`), `plot_eigenmodes()` (use `plot_eigenmode()`),
  `ConvergencePlotter`, `WaveImpedancePlotter`, the `..._TE11` shortcuts and
  `list_cutoff_frequencies()` of `CWGAnalytical`, `port_eigenmodes()` and
  `compare_port_eigenmodes()` of `RWGAnalytical`, and `save_parts_inventory()`,
  `show_planes_only()`, `show_colored_solids()` and `color_solids()` of imported CAD
  geometry.
- The in-memory solution cache (`SolutionCache`, `get_global_cache()`) and the geometry
  methods for it, `cache_solution()`, `get_cached_solution()` and `has_cached_solution()`.
  Nothing stored solutions in it. Finished results are read from the project folder.
- The `compute_method` option of `RectangularWaveguide` and `CircularWaveguide`, and
  `supports_analytical`. No solver read the option: `'analytical'` gave the same
  finite-element results as `'numeric'`. The closed-form S and Z of a guide are in
  `cavsim3d.analytical` (`RWGAnalytical`, `CWGAnalytical`). Saved projects open and keep
  their results.
- The tags of a geometry (`tag`, `custom_tag`, `ComponentTag`), which identified it for the
  solution cache.
- The Dockerfile, which no workflow used.

### Fixed

- **A step in a glued chain.** Where two parts of different cross-section met, the part of the
  wider end face that the other part does not cover became an external port. It is now a wall,
  and meshing says where the cross-section changes. S and Z of such chains were wrong, in one
  piece and joined.
- **Parts with several solids of one name** in a glued chain, such as two bodies `vacuum` of a
  CAD file: the matrices of its domain were assembled once per solid, so the per-domain Z and
  S, and everything reduced and joined from them, were wrong. The solve in one piece was
  right. Reopening a project with such results leaves them out and says so.
- **An assembly as a part of a chain.** `n=` inside it was ignored in a glued chain, and the
  faces between its parts were ports of the chain. It could not be solved in a chain with
  repeated or imported parts. It is now one domain, solved in one piece.
- A project saved with a mesh that has one of these faults reopens without that mesh and its
  results, and says so; `solve()` makes a new mesh.
- Repeated or imported parts of different cross-section were joined without a message if their
  modes have the same cutoff, such as TE10 of two guides of equal width. This is an error now.
- `asm.show()` before `generate_mesh()` spoiled the mesh of a glued chain: its ports, walls
  and materials had other names.
- Parts were aligned by the middle of their bounding boxes, which put a guide beside the port
  of a part with a coupler on its side. The ports are now placed middle on middle. A part with
  one flat end, such as a cap, had no length and overlapped its neighbour.
- The layout and the drawing of a chain put later parts over the copies of a repeated part.
  They also show the length of an imported project that was solved.
- `MicrostripLine` parts were glued with conducting outer walls and a separate port per
  material. Gluing them is refused, with the call that couples them.
- The sign of a quasi-TEM mode, and with it the phase of S21, was arbitrary from one solve to
  the next. The field now points along the voltage path.
- After a change of materials, `proj.fds.get_resonant_frequencies()` returned the modes of the
  former ones until the next solve, and `plot_eigenmode()` also after it. The former now asks
  for a solve, the latter shows the new mode.
- After a change of the beam, a reduced model still gave the impedance of the earlier beam.
  Its beam columns are now dropped, its port results stay.
- In a chain of repeated or imported parts, writing out a default such as `nedelec="first"`
  solved the parts again.
- A reduction that failed left a folder with only a log, which was reported as a damaged model
  on reopening.
- `solve(per_domain=True)` after a solve of the whole model, and `per_domain=False` after a
  solve of its domains, returned the stored results of the other kind, although the errors
  "No results per domain yet" and "there is no result for the whole model" recommend these
  calls. They now solve for what is missing.
- `solve()` also returned the stored results when `store_snapshots=True` asked for field
  solutions they did not have (as other messages recommend), `compute_s_params=True` for
  S, or when `impedance_reference`, `qtem_ports`, `qtem_conductor_bbnd` or
  `qtem_voltage_path` had changed. It now solves again.
- A `solve()` that left out `qtem_ports`, `qtem_conductor_bbnd` or `qtem_voltage_path` and
  changed something else, such as `nsamples`, dropped them and gave another line impedance.
  They now stay until the next mesh, as `nportmodes` does.
- A reopened project with quasi-TEM ports, solved again up to another `fmax`, used the port
  modes of the earlier `fmax`: its line impedances and S were wrong.
- After a solve for another element order was interrupted, `solve()` returned the results of
  the earlier order. Solving the domains for another band or order left the older results of
  the whole model in the project, and the reverse: reopening such a project leaves them out
  and says so.
- `proj.fds.fom.reduce()` on the whole model of several domains stopped with an unrelated
  error, or reduced the domains. It now names `proj.fds.foms.reduce()`.
- The line printed after a solve of the whole model also counted the modes of the ports
  between its domains, which that solve does not excite.
- An assembly was built with overlapping parts, without a message, when a part longer than
  half its neighbour was put between two others (`after=`, `before=`), or when
  `align_port=` named the port at the far end of a part. Parts now make room, and building
  warns if a named port is not at the joint.
- The end faces of two parts less than 1 mm apart were taken for one port between them.
- `solve()` returned results of the old geometry or mesh after a change to an existing
  project: another geometry assigned to `proj.geometry`, `geo.generate_mesh()` called
  again, another CAD file, or a part replaced by one with other wall names. It now
  recognises the change, takes the new mesh and walls, and solves again. If the changed
  geometry has no mesh yet, it says so.
- A script that runs again unchanged reuses its results also when it calls
  `proj.generate_mesh()`, and when a `Box`, an assembly position or `nportmodes` is given
  as a tuple or a numpy array. These were solved again each time.
- `geo.define_ports(zmin=True, zmax=True)`, which several warnings recommend, did nothing.
  It now makes the flat end faces ports and the other outer faces walls.
- `name_faces_by_position()` on a CAD import kept the former ports, so two faces could
  share the name `port1`, and the names were lost on reopening. The two ends are now the
  model's only ports, as with `define_ports()`.
- A port that spans several solids of a CAD file was taken for a port between two
  domains: the model had no external port, and S was empty. Results saved that way are not
  used, and reopening the project says so.
- A port named in a CAD file (as in CST exports) that spans several solids became a port on
  only one of them; the rest of the opening was a wall. It now covers the whole opening. A
  project saved before needs a new mesh for it (`proj.generate_mesh()`).
- Joining the domains of a model that is cut through several materials now warns when the
  cut carries fewer modes than propagate there.
- A port filled with several materials under one name was solved, without a word, as if
  the largest permittivity filled it. This is now a warning. If the conductor edges are
  named (`qtem_conductor_bbnd`), the port is solved as quasi-TEM.
- `Assembly.translate()` did not move a part placed by the layout, `Assembly.rotate()`
  and `flip=True` stopped with a `TypeError`, and neither `rotate()` nor `translate()` was
  kept on reopening. Both now apply to glued parts, add up over several calls, and make
  `solve()` ask for a new mesh. For coupled parts they raise a `ValueError`.
- `generate_mesh()` of an assembly that was changed after meshing, for example by another
  `add()`, meshed the old parts.
- After reopening a project and changing its materials, `reduce()` used the matrices of the
  old materials.
- A geometry without wall names stopped with an unrelated `AttributeError` instead of the
  warning that no boundary conducts.

- `concat.reduce(tol).solve()` computes its own sweep. When the joined model had stored a
  sweep at the same frequencies, that one was returned instead.
- A STEP file that could not be written, or eigenmodes that could not be saved after
  `calculate_resonant_modes()`, passed unnoticed. Both are now a warning.
- `get_resonant_frequencies()` and the `get_eigenvalues()` of several reduced domains gave
  a deprecation warning about a method the caller had not used.
- `plot_eigenvalues()` hid the error that stopped it behind "does not expose
  calculate_resonant_modes()"; it now raises the error itself.
- A project opened without its mesh warned "Could not save ROM structure metadata" each
  time its reduced model was saved; the saved metadata are now kept as they are.
- `solver_type='auto'` under-estimated the memory of a factorisation by up to 2.6 times
  for first-kind elements, so it could choose one that did not fit in memory. The
  estimate is fitted again to 19 factorisations of the new direct sweep (compact and long
  geometries, orders 1-3, both element kinds, real and complex, up to 884k unknowns), and
  lies above each of them.
- `iterative_opts={'precond': 'hcurlamg'}` crashed the Python process (NGSolve's HCurlAMG,
  above order 1). It is refused with a `ValueError` that points to `'bddc'`.
- Locating points on a line through a mesh (the beam's voltage path, the field on axis
  of the figures of merit, `chain_axis_profile()`, the voltage path of a quasi-TEM port)
  could crash the process on a curved mesh: NGSolve was asked for points just outside
  it. The stretches of the line inside the mesh now come from its crossings with the
  boundary, moved onto the curved faces, and only points inside are located.
- A square port face was taken for a coaxial one; it is detected as rectangular.
- `overwrite=True` could delete the wrong folder: `""` or `"."` deleted the base folder,
  and `".."` its parent.
- A project could not be reopened after `invalidate_results()` or `invalidate_mesh()`.
- Reducing a chain of repeated or imported parts a second time raised `KeyError`.
- A chain, and its joined model's sweep, was not restored on reopening, and every
  `solve()` recomputed its parts.
- Each part of a chain left a scratch folder in the system temp folder.
- `Assembly.connect()` ignored the target part, the ports and the gap, and a connected
  part appeared twice after reopening.
- `from cavsim3d.rom import ...` failed with a circular import in a fresh interpreter.
- Material and boundary names were read as regular expressions: a body named `Body(1)`
  or `window+flange` selected no mesh elements.
- Loading an imported project could prompt to delete the source project's results when
  the source's CAD file had changed.
- The number of propagating modes of a circular port was 0 in the TE11-only band, so the
  warning for a join that carries too few modes could not fire there.
- Numeric port modes failed on a coarse port face (`LinAlgError`, or NaN at random), or
  reported a spurious TEM mode. Port faces of up to 600 free unknowns are now solved
  exactly, and a face that resolves fewer modes than requested raises a `ValueError`
  that says what to change.
- `nsamples=4.0` crashed, and NaN or infinite frequencies were accepted.
- `reduce(max_rank=0)` crashed.
- `export_touchstone()` crashed with a `pathlib.Path`.
- `band_difference()` with default arguments returned `{}`.
- On Windows, pythonocc-core 8 (OpenCASCADE 8), the version conda-forge installs since
  2026-09-23, cannot run next to the OpenCASCADE 7.8 that NGSolve's netgen loads:
  importing ngsolve failed ("WinError 127"). The install instructions and CI pin
  `pythonocc-core=7.9`, and on Windows a mismatched pair now raises an `ImportError` that
  says which version to install.
- On Linux, pythonocc modules imported after netgen ran on netgen's OpenCASCADE instead
  of their own. Reading a STEP file then failed (`KeyError: 'OpenCASCADE Error
  [Standard_NoSuchObject] …'`, or "Wrong number or type of arguments") when the solver
  modules had been imported first, and crashed with pythonocc-core 8. netgen's
  OpenCASCADE is now loaded privately, so the two copies stay apart whatever the import
  order and version.
- `get_external_q()` over a band that crosses a port mode's cutoff listed some loaded
  resonances several times and left others out, and its `mode_index` could name one
  closed-problem mode for several resonances: the loaded problem was first solved with
  the port impedances of the band's middle. Each loaded resonance is now solved with the
  impedances at its own frequency and belongs to a different closed-problem mode, and
  the result no longer depends on the band. `refine` is now the most re-solves
  (default 10); they stop once the frequency settles.
- A reduced model reopened from disk failed in `get_resonant_frequencies()` and its
  other eigen methods, and a reduced model swept outside its band recorded that sweep as
  its training band, which the checks on joined models then used.
- `compute_error()` failed when the model and the reference had frequency grids of
  different lengths, such as a ROM swept more finely than its FOM.
- The example scripts `concatenation_example.py`, `plot_simulation_results.py` and
  `rwg/rwg_analysis.py`, and five example notebooks, failed: variables had been renamed
  to `cavsim3d.rom.…` and `cavsim3d.analytical.…`, and some calls no longer exist. The
  analytical references were also given Hz where they take GHz. `tesla.ipynb` ran only
  where its project had been saved before, and `multi_rwg.ipynb` ended in an unfinished
  line.
- A reopened project solved with port mode counts given per port
  (`nportmodes={'port1': 5, 'port2': 3}`) discarded its sweep and solved it again at every
  `solve()`: the request was compared with the largest count instead of the request
  saved. When a changed request does recompute stored results, the console now lists
  what changed.
- `get_external_q()` on a joined model with TE/TM ports (whose Z0 depends on frequency)
  computed every eigenpair of the loaded problem, of size 2r, for each group of closed
  modes and up to ten times more while refining: on four joined copies of a cavity
  (r = 1093) it had not finished after an hour. Each solve now computes the eigenpairs
  near the group's modes by shift-invert, with one factorisation of size r per shift,
  and every eigenpair only where those do not hold the group's modes (a strongly damped
  mode); a long call reports its progress. On 32 joined copies of an iris cavity
  (r = 993, 256 resonances) the call takes 50 s instead of 284 s, with the same results.
- A project whose mesh could not be curved to the order asked for recorded the order
  asked, so every reopening tried it again, failed and warned again. The order reached
  is recorded too, and a reopened mesh is curved to it directly. The warning names the
  sliver edges (micrometres long) where OCC's projection fails, and with a beam the
  solve no longer advises an order that has already failed.
- A reduction whose SVD failed (LAPACK could not allocate its workspace, and returned NaN
  singular values) gave a reduced model of 0 DOFs, reported it as complete, and saved it
  over the good one; the joins built from it then failed with "Null space empty". The
  reduction now raises `FloatingPointError` and the stored reduced model stays as it was,
  in memory and on disk. A join of a section with 0 DOFs names that section.
- A project saved with empty port modes crashed at the next solve.
- Confirmation prompts failed in scripted runs (nbconvert, papermill); with nobody to
  answer, they count as "no".
- NGSolve printed "used dof inconsistency" at every port-mode solve.
- The Jupyter banner's logo was missing after a regular (non-editable) install.
- The README's license badge said LGPL; the license is MIT.

[Unreleased]: https://github.com/Dark-Elektron/cavsim3d/commits/master
