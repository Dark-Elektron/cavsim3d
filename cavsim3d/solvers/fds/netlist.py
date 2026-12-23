"""Projects made of coupled parts: the solve plan, and each part solved, imported or reused."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, List, Optional, Tuple
import warnings
from pathlib import Path
import numpy as np
from ngsolve import CoefficientFunction
from cavsim3d.utils.names import region_pattern
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import Item, plural
from cavsim3d.utils.views import sweep_text


class NetlistMixin:
    """Projects made of coupled parts: the solve plan, and each part solved, imported or reused."""

    def _restore_netlist_foms(self, asm):
        """Rebuild the netlist FOM stage from the project's files, or None.

        None when a part has no saved results (the netlist must be solved).
        """
        if not self._project_path:
            return None
        from cavsim3d.solvers import netlist_persistence as npz
        from cavsim3d.solvers.results import NetlistFOMs
        root = Path(self._project_path)
        saved = npz.read_sections(root)
        imports = npz.read_imports(root)
        components: Dict[str, Dict] = {}
        for key in asm._component_order:
            base = asm._components[key].base_name
            if base in components:
                continue
            if base in saved["sections"] and npz.has_staged_fom(root, base):
                components[base] = dict(saved["sections"][base], kind="live")
            elif base in imports:
                rec = dict(imports[base], kind="imported")
                if rec.get("mode") == "copy" and npz.has_local_copy(root, base):
                    rec["local"] = True
                components[base] = rec
            else:
                return None
        self._netlist_foms = NetlistFOMs(asm, components, self, dict(saved["config"]))
        return self._netlist_foms

    # ------------------------------------------------------------------
    # Assembly netlists (repeat-N sections, imported projects)
    # ------------------------------------------------------------------

    def import_model(self, project_path):
        """Import an ALREADY-RUN project's saved results as a component.

        Returns an :class:`~cavsim3d.core.reuse.ImportedModel` handle that can
        be added to an :class:`Assembly` netlist like any geometry — its saved
        FOM/ROM is loaded (never recomputed) when the netlist is concatenated.

        (Named ``import_model`` because ``import`` is a reserved Python
        keyword.)

        Example
        -------
        >>> hom = proj.fds.import_model("path/to/hom_coupler_project")
        >>> asm.add("hom", hom, after="cavity")

        Deprecated: use ``proj.import_project(path, name=..., mode=...)``, which
        adds the project as a part (``mode='copy'`` matches this method).
        """
        warnings.warn(
            "fds.import_model() is deprecated: use proj.import_project(path, name=..., "
            "mode='copy' | 'reference'), which adds the project as a part.",
            DeprecationWarning, stacklevel=2)
        from cavsim3d.core.reuse import ImportedModel
        return ImportedModel(project_path)

    def _netlist_assembly(self):
        """Return the geometry if its parts are COUPLED (a netlist), else None.

        With the default strategy an assembly is coupled when a part is an
        imported project or is repeated (n > 1); plain geometry parts are glued
        into one multi-solid mesh.  ``Assembly.set_mesh_strategy`` overrides.
        """
        from cavsim3d.geometry.assembly import Assembly
        g = self.geometry
        if not isinstance(g, Assembly):
            return None
        strategy, _ = g.resolved_mesh_strategy()
        return g if strategy == 'coupled' else None

    def _solve_netlist(self, asm, cfg: Dict) -> Dict:
        """FOM stage for a netlist assembly — SINGLE fds, flat per-domain layout.

        Each UNIQUE section becomes a domain inside this project's one
        ``fds/foms`` tree (``matrices/K_<domain>.h5``, ``s/s_<domain>.h5`` …),
        its mesh files in the project's single ``mesh/`` folder
        (``mesh_<domain>.pkl``) and its geometry in ``geometry/components/``
        — exactly like a multi-solid project.  A live section is computed ONCE
        (scratch project, then staged in); an imported one is staged straight
        from its already-run project.  On disk the two are indistinguishable;
        nothing is nested as a sub-project and nothing is recomputed: a live
        section staged by an earlier solve with the same settings and the same
        geometry is reused (``fds/sections.json`` records both).

        With beams (``proj.add_beam``), every section is solved with the beams
        where they run through it, in its own frame (see
        :meth:`_netlist_beam_setups`); an imported section gets its beam
        columns computed here from its stored port solutions.  The sections
        are then joined with the beams by ``fds.foms.concatenate()``.
        """
        if not self._project_path:
            raise RuntimeError(pr.error_text(
                "Parts that are joined through their ports need a project to be solved in",
                hint="Create one with `proj = EMProject(name=..., base_dir=...)`, add the parts "
                     "to it, and call `proj.fds.solve(...)`."))
        project_root = Path(self._project_path)

        from cavsim3d.solvers import netlist_persistence as npz
        beams = self._netlist_beam_setups(asm) if self.beam_setup is not None else {}
        plan, beam_plan = self._netlist_plan(asm, cfg, beams)
        with live.progress('Frequency domain', self._subject()) as run:
            previous = npz.read_imports(project_root)
            saved = npz.read_sections(project_root)["sections"]
            components: Dict[str, Dict] = {}
            imports: Dict[str, Dict] = {}
            computed: Dict[str, Dict] = {}      # sections computed in this project
            for key in asm._component_order:
                entry = asm._components[key]
                base = entry.base_name
                if base in components:
                    continue
                comp = entry.geometry
                action = plan[base][1]
                beam = beams.get(base)
                is_import = isinstance(comp, (str, Path)) or hasattr(comp, 'project_path')
                if (action == 'reuse' and base in saved
                        and (not is_import or saved[base].get('derived_from'))):
                    # staged by an earlier solve with the same settings: reuse it
                    rec = dict(saved[base], kind="live")
                    if beam is None and rec.get('beam'):
                        # the beam was removed: its results go, the port results stay
                        npz.remove_section_beam_files(project_root, base)
                        rec['beam'] = None
                    components[base] = computed[base] = rec
                    continue
                if action == 'recompute':
                    # The imported part does not fit (or has no results): solve it
                    # here from its geometry.  Written into THIS project only.
                    from cavsim3d.geometry.base import BaseGeometry
                    src = Path(getattr(comp, 'project_path', comp))
                    geo = BaseGeometry.load_geometry(src, check_source=False)
                    if getattr(geo, 'mesh', None) is None:
                        geo.generate_mesh(**self._beam_mesh_kwargs())
                    rec = self._run_section_fom(base, geo, cfg, project_root, beam=beam)
                    rec.update(derived_from=str(src), signature=npz.project_signature(src),
                               config=npz.section_config(cfg))
                    components[base] = computed[base] = rec
                    continue
                if action == 'reduce':
                    src = Path(getattr(comp, 'project_path', comp))
                    mode = getattr(comp, 'mode', 'copy')
                    if mode == 'reference':
                        components[base] = {"kind": "imported", "mode": "reference",
                                            "source": str(src), "reduce": True,
                                            "fingerprint": comp.fingerprint()}
                    else:
                        components[base] = self._stage_imported_section(base, comp, project_root)
                        components[base]["reduce"] = True
                    imports[base] = components[base]
                elif getattr(comp, 'mode', None) == 'reference':
                    components[base] = self._reference_imported_section(base, comp)
                    imports[base] = components[base]
                elif is_import:
                    src = Path(getattr(comp, 'project_path', comp))
                    prev = previous.get(base, {})
                    same_source = (prev.get("source")
                                   and Path(prev["source"]).resolve() == src.resolve())
                    if (same_source and npz.has_local_copy(project_root, base)
                            and not (cfg.get('rerun') is True and src.exists())):
                        # A copy is a snapshot: keep using it (the source may be gone).
                        pr.info(f"{base}: the copy in this project is used")
                        components[base] = {"kind": "imported", "mode": "copy",
                                            "source": str(src), "local": True,
                                            "fingerprint": prev.get("fingerprint")}
                    else:
                        components[base] = self._stage_imported_section(
                            base, comp, project_root)
                        if hasattr(comp, 'fingerprint'):
                            components[base]["fingerprint"] = comp.fingerprint()
                    imports[base] = components[base]
                else:
                    rec = self._run_section_fom(base, comp, cfg, project_root, beam=beam)
                    rec.update(signature=npz.geometry_signature(comp),
                               config=npz.section_config(cfg))
                    components[base] = computed[base] = rec
                    continue
                # an imported section: its beam columns, if they are not there yet
                if beam is None:
                    npz.remove_section_beam_files(project_root, base)
                elif not self._imported_tilde_fits(base, comp, beam, cfg):
                    self._import_section_beam(
                        base, Path(getattr(comp, 'project_path', comp)), beam, cfg,
                        project_root)
            npz.write_imports(project_root, imports)
            npz.write_sections(project_root, cfg, computed)
            # a join of the earlier results no longer applies
            import shutil as _shutil
            _shutil.rmtree(project_root / "fds" / "foms" / "concat", ignore_errors=True)

            from cavsim3d.solvers.results import NetlistFOMs
            self._netlist_foms = NetlistFOMs(asm, components, self, dict(cfg))
            self._persist_netlist_project(cfg, project_root)
            # every section is staged: their sweep checkpoints are spent
            from cavsim3d.solvers.sweep_checkpoint import clear_checkpoints
            clear_checkpoints(self._checkpoint_root())

            copies = sum(int(e.metadata.get('n', 1)) for e in asm._components.values())
            reused = sum(plan[b][1] == 'reuse' for b in components)
            run.summary(plural(len(components), "part"),
                        f"{copies} in the chain" if copies != len(components) else "",
                        f"{reused} reused" if reused else "",
                        "with the beam" if beams else "")
        return {"netlist_sections": list(components.keys())}

    def _netlist_beam_setups(self, asm) -> Dict:
        """The beams in each part's own frame, ``{section: BeamSetup}``.

        The beams are defined in the frame of the first part.  Every next part
        sits where it is joined: the centre of its joined face on the centre of
        the face it joins (the faces that face each other along the main axis,
        as the join takes them).  The face positions come from a part's mesh,
        or from an imported project's saved port data.  All copies of a part
        must see the beams at the same place in their own frame.
        """
        from types import SimpleNamespace
        from cavsim3d.geometry.assembly import Assembly
        from cavsim3d.solvers import netlist_persistence as npz
        from cavsim3d.solvers.concat.netlist import (chain_placement, netlist_instances,
                                                     netlist_joins)
        setup = self.beam_setup
        parts: Dict[str, object] = {}
        for key in asm._component_order:
            entry = asm._components[key]
            if isinstance(entry.geometry, Assembly):
                raise NotImplementedError(
                    f"'{key}' is an assembly inside the chain: beams through coupled "
                    "parts need every part as geometry or an imported project.")
            parts.setdefault(entry.base_name, entry.geometry)
        faces = {}
        for base, comp in parts.items():
            if isinstance(comp, (str, Path)) or hasattr(comp, 'project_path'):
                src = Path(getattr(comp, 'project_path', comp))
                faces[base] = npz.port_geometry_from_project(src)
                if not faces[base]:
                    # not solved there yet: place it from its geometry
                    from cavsim3d.geometry.base import BaseGeometry
                    geo = BaseGeometry.load_geometry(src, check_source=False)
                    faces[base] = self._part_port_geometry(base, geo)
            else:
                faces[base] = self._part_port_geometry(base, comp)
        instances = netlist_instances(asm)
        structs = [SimpleNamespace(ports=list(faces[b]), port_geometry=faces[b])
                   for _i, _k, b in instances]
        joins = netlist_joins(asm, structs, [k for _i, k, _b in instances])
        local: Dict[str, object] = {}
        for (iname, _key, base), shift in zip(instances, chain_placement(structs, joins)):
            seen = setup.shifted(shift)
            if base not in local:
                local[base] = seen
            elif not local[base].same_lines(seen):
                raise NotImplementedError(
                    f"The copies of part '{base}' see the beams at different places "
                    f"(copy '{iname}' is shifted across the axis): each copy would need "
                    "its own solve. Align the parts' joined faces on one axis.")
        return local

    def _part_port_geometry(self, base: str, comp) -> Dict:
        """``{port: {center, normal}}`` of a geometry part from its mesh, as the
        port solver computes them (the face's centroid and mean normal)."""
        from ngsolve import BND, Integrate, specialcf, x, y, z
        if getattr(comp, 'mesh', None) is None:
            if getattr(comp, 'mesh_on_demand', False) or getattr(comp, 'geo', None) is not None:
                comp.generate_mesh(**self._beam_mesh_kwargs())
            else:
                raise RuntimeError(
                    f"Part '{base}' has no mesh yet: call proj.generate_mesh() first.")
        mesh = comp.mesh
        out = {}
        for port in comp.ports:
            region = mesh.Boundaries(region_pattern([port]))
            area = Integrate(CoefficientFunction(1.0), mesh, BND, definedon=region)
            if area <= 0:
                continue
            centre = [Integrate(c, mesh, BND, definedon=region) / area for c in (x, y, z)]
            n = np.array([Integrate(specialcf.normal(3)[i], mesh, BND, definedon=region)
                          for i in range(3)])
            out[port] = {"center": [float(v) for v in centre],
                         "normal": [float(v) for v in n / max(np.linalg.norm(n), 1e-300)]}
        return out

    def _netlist_plan(self, asm, cfg: Dict, beams: Optional[Dict] = None):
        """Decide, show and (if needed) gate what each unique part needs.

        Returns ``(plan, beam_plan)``.  ``plan[base] = (kind, action, reason)``
        with action one of ``compute`` (a geometry part: full-order solve),
        ``reuse`` (an imported reduced model that fits), ``reduce`` (imported
        full-order results without a reduced model) or ``recompute`` (an
        imported part that does not fit the request or has no results:
        full-order solve from its geometry).  With beams (``beams``: the
        beams in each part's frame), ``beam_plan[base]`` of an imported part is
        ``ok`` (its beam results are there) or ``beam`` (computed here from its
        stored port solutions).  Imported parts are never written to; what
        they lack is computed here.
        """
        from cavsim3d.utils.io_utils import is_interactive
        from cavsim3d.solvers import netlist_persistence as npz
        beams = beams or {}
        root = Path(self._project_path)
        previous = npz.read_imports(root)
        saved = npz.read_sections(root)["sections"]
        plan: Dict[str, Tuple[str, str, str]] = {}
        beam_plan: Dict[str, str] = {}
        for key in asm._component_order:
            entry = asm._components[key]
            base = entry.base_name
            if base in plan:
                continue
            comp = entry.geometry
            beam = beams.get(base)
            beam_fp = beam.fingerprint() if beam is not None else None
            with_beam = ", with the beam" if beam is not None else ""
            if isinstance(comp, (str, Path)) or hasattr(comp, 'project_path'):
                kind = f"imported ({getattr(comp, 'mode', 'copy')})"
                src = Path(getattr(comp, 'project_path', comp))
                rec = saved.get(base) or {}
                same_src = (rec.get('derived_from')
                            and Path(rec['derived_from']).resolve() == src.resolve())
                # computed here earlier from the source's geometry (the source
                # did not fit): reuse it while the source's geometry is the same
                if same_src and self._staged_section_fits(
                        base, rec, cfg, npz.project_signature(src)
                        if src.exists() else rec.get('signature'), beam_fp):
                    plan[base] = (kind, "reuse", "computed here from its geometry earlier")
                    continue
                action, reason = self._plan_imported_section(base, comp, cfg, previous)
                if beam is not None and action != 'recompute':
                    b_action, b_reason = self._plan_imported_beam(base, comp, cfg, beam)
                    if b_action == 'recompute':
                        action, reason = 'recompute', b_reason
                    else:
                        beam_plan[base] = b_action
                        reason += f"; {b_reason}"
                elif beam is not None:
                    reason += with_beam
                plan[base] = (kind, action, reason)
            elif self._staged_section_fits(base, saved.get(base), cfg,
                                           npz.geometry_signature(comp), beam_fp):
                plan[base] = ("geometry", "reuse",
                              "its full-order results from an earlier solve")
            else:
                plan[base] = ("geometry", "compute",
                              f"full-order solve, {cfg.get('nsamples')} samples{with_beam}")
        # With a beam the parts are joined at the full-order level: an imported
        # part's full-order results are used as they are ('reduce' only tells a
        # later foms.reduce() to reduce them)
        shown = {b: ('reuse' if b in beam_plan and a == 'reduce' else a,
                     reason.replace("full-order results, no reduced model yet",
                                    "its full-order results")
                     if b in beam_plan else reason)
                 for b, (_k, a, reason) in plan.items()}
        items = [Item(b, shown[b][0], aside=f"{kind} · {shown[b][1]}")
                 for b, (kind, _a, _r) in plan.items()]
        _strategy, why = asm.resolved_mesh_strategy()
        redo = [b for b, (_k, a, _r) in plan.items() if a == 'recompute']
        if redo and cfg.get('rerun') is not True and not is_interactive():
            raise RuntimeError(pr.error_text(
                f"{plural(len(redo), 'imported part needs', 'imported parts need')} a "
                f"full-order solve in this project", context=(self._subject(), *redo),
                items=items, note="Nobody can be asked in this session, so nothing was run.",
                hint="Pass `rerun=True` to run it."))
        pr.notice("Solve plan", context=(self._subject(), why), items=items,
                  note="Each part is solved once, on its own; the parts are joined through "
                       "their port modes.")
        return plan, beam_plan

    def _staged_section_fits(self, base: str, record: Optional[Dict], cfg: Dict,
                             signature: Optional[str], beam: Optional[str] = None) -> bool:
        """True if a live section staged earlier can be reused for ``cfg``.

        Same geometry (``signature``), same full-order solve settings, its
        files still in the project, and no ``rerun=True``; with a beam
        (``beam``: the fingerprint of the beams in the section's frame), solved
        with the same beams.  Without a beam a section solved with one fits
        (its port results do not depend on the beam).
        """
        from cavsim3d.solvers import netlist_persistence as npz
        return bool(
            record and cfg.get('rerun') is not True
            and record.get('rom_template') is not None
            and signature is not None and record.get('signature') == signature
            and record.get('config') == npz.section_config(cfg)
            and (beam is None or record.get('beam') == beam)
            and npz.has_staged_fom(Path(self._project_path), base))

    @staticmethod
    def _fit_problems(band, modes, cfg: Dict) -> List[str]:
        """Why a part trained on ``band`` (GHz) with ``modes`` per port does not
        fit the request in ``cfg`` (empty list: it fits)."""
        from cavsim3d.solvers.ports import resolve_port_mode_counts
        problems = []
        fmin, fmax = cfg.get('fmin'), cfg.get('fmax')
        if band and fmin is not None and fmax is not None:
            tol = 1e-9 * max(1.0, float(fmax))
            if float(fmin) < band[0] - tol or float(fmax) > band[1] + tol:
                problems.append(f"band {float(fmin):g}-{float(fmax):g} GHz is not "
                                f"covered by its {band[0]:g}-{band[1]:g} GHz")
        if cfg.get('nportmodes') is not None and modes:
            try:
                want = resolve_port_mode_counts(cfg['nportmodes'], list(modes))
            except ValueError:
                want = None                      # request names other ports
            short = [f"{p} has {modes[p]} < {want[p]}" for p in modes
                     if want and modes[p] < want[p]]
            if short:
                problems.append("too few port modes (" + ", ".join(short) + ")")
        return problems

    def _plan_imported_section(self, base: str, comp, cfg: Dict,
                               previous: Optional[Dict] = None) -> Tuple[str, str]:
        """``(action, reason)`` for an imported part: reuse / reduce / recompute."""
        import json as _json
        from cavsim3d.core.reuse import ImportedModel
        from cavsim3d.solvers.ports import resolve_port_mode_counts
        from cavsim3d.solvers import netlist_persistence as npz
        src = Path(getattr(comp, 'project_path', comp))

        # A copy is a snapshot: if this project already holds one of the same
        # source, judge the copy (the source may be gone).
        prev = (previous or {}).get(base, {})
        root = Path(self._project_path)
        if (getattr(comp, 'mode', 'copy') == 'copy' and prev.get('source')
                and Path(prev['source']).resolve() == src.resolve()
                and npz.has_local_copy(root, base) and cfg.get('rerun') is not True):
            flat = root / "fds" / "foms" / "roms" / "structures.json"
            entry = next((e for e in (_json.loads(flat.read_text()).get("structures", [])
                                      if flat.exists() else [])
                          if e.get("domain") == base), None)
            if entry is None:
                return 'reuse', "its local copy (reduced at the next reduce)"
            b = entry.get("band")
            problems = self._fit_problems(
                (b['fmin_GHz'], b['fmax_GHz']) if b else None,
                {p: len(m) for p, m in entry.get("port_modes", {}).items()}, cfg)
            if not problems:
                return 'reuse', "its local copy fits the request"

        if not src.exists():
            raise FileNotFoundError(
                f"Imported part '{base}': project not found at {src}. Restore it, or "
                "point the part at its new location "
                "(proj.import_project(new_path, name=...) replaces the part).")
        info = comp if isinstance(comp, ImportedModel) else ImportedModel(src, mode='copy')

        band, modes = None, None
        if info.rom_dir is not None:
            have = 'rom'
            tb = info.training_band
            band = (tb['fmin_GHz'], tb['fmax_GHz']) if tb else None
            modes = {p: len(m) for p, m in info.port_modes.items()}
        else:
            snaps = info.fom_dir / "snapshots" if info.fom_dir is not None else None
            have = ('fom' if snaps is not None and snaps.exists()
                    and any(snaps.iterdir()) else 'geometry')
            conf = src / "fds" / "config.json"
            if have == 'fom' and conf.exists():
                c = _json.loads(conf.read_text())
                if c.get('fmin') is not None and c.get('fmax') is not None:
                    band = (float(c['fmin']), float(c['fmax']))
                spec = c.get('nportmodes_spec', c.get('n_modes_per_port'))
                if c.get('ports') and spec is not None:
                    modes = resolve_port_mode_counts(spec, c['ports'])
        if have == 'geometry':
            if not info.has_geometry:
                raise ValueError(f"Imported part '{base}': {src} has neither results "
                                 "nor a geometry to compute them from.")
            return 'recompute', "no results yet: full-order solve from its geometry"

        problems = self._fit_problems(band, modes, cfg)
        if problems:
            if not info.has_geometry:
                raise ValueError(
                    f"Imported part '{base}' does not fit this request "
                    f"({'; '.join(problems)}) and {src} has no geometry to "
                    "recompute it from.")
            return 'recompute', "; ".join(problems)
        if have == 'rom':
            return 'reuse', "its reduced model fits the request"
        return 'reduce', "full-order results, no reduced model yet"

    @staticmethod
    def _reference_imported_section(base: str, comp) -> Dict:
        """Resolve a REFERENCED imported section: record where it lives and a
        fingerprint of its results; nothing is copied or recomputed."""
        src = Path(comp.project_path)
        if not src.exists():
            raise FileNotFoundError(
                f"Referenced part '{base}': project not found at {src}. Restore it, "
                "or point the part at its new location "
                "(proj.import_project(new_path, name=...) replaces the part).")
        pr.info(f"{base}: read in place from {src}")
        return {"kind": "imported", "mode": "reference", "source": str(src),
                "fingerprint": comp.fingerprint()}

    @staticmethod
    def _stage_imported_section(base: str, comp, project_root: Path) -> Dict:
        """Resolve an IMPORTED section: copy its artifacts into this project's
        flat tree, renamed to the section's index.  Never recomputes."""
        from cavsim3d.solvers import netlist_persistence as npz
        src = Path(getattr(comp, 'project_path', comp))
        if not src.exists():
            raise FileNotFoundError(
                f"Imported section '{base}': project folder not found: {src}. "
                "Restore it or re-import.")
        npz.stage_fom(src, base, project_root)
        pr.info(f"{base}: copied from {src}")
        return {"kind": "imported", "mode": "copy", "source": str(src)}

    def _plan_imported_beam(self, base: str, comp, cfg: Dict, beam) -> Tuple[str, str]:
        """``(action, reason)`` for the beams through an imported part: ``ok``
        (its beam results for these beams and frequencies are there), ``beam``
        (computed here from its stored port solutions) or ``recompute``."""
        import json as _json
        from cavsim3d.solvers import netlist_persistence as npz
        src = Path(getattr(comp, 'project_path', comp))
        if self._imported_tilde_fits(base, comp, beam, cfg):
            return 'ok', "its beam results are there"
        if not src.exists():
            raise FileNotFoundError(
                f"Imported part '{base}': its beam results are not here and its project "
                f"is not at {src}, which they are computed from. Restore it, or point "
                "the part at its new location.")
        want = np.linspace(cfg['fmin'], cfg['fmax'], int(cfg['nsamples'])) * 1e9
        conf = src / "fds" / "config.json"
        c = _json.loads(conf.read_text()) if conf.exists() else {}
        have = (np.linspace(float(c['fmin']), float(c['fmax']), int(c['nsamples'])) * 1e9
                if all(c.get(k) is not None for k in ('fmin', 'fmax', 'nsamples')) else None)
        if have is None or len(have) != len(want) or not np.allclose(have, want, rtol=1e-9,
                                                                       atol=0):
            return 'recompute', ("its full-order samples are not the requested ones "
                                 "(parts are joined with the beam at their samples)")
        if not npz.has_field_snapshots(src):
            return 'recompute', "its port solutions were not stored (the beam needs them)"
        return 'beam', "beam columns computed here from its port solutions"

    def _imported_tilde_fits(self, base: str, comp, beam, cfg: Dict) -> bool:
        """True if the beam results of an imported part answer the request: the
        S~_CSC in this project's flat tree (computed here, or copied with the
        part) or, for a part referenced in place, its own -- for these beams and
        the requested frequencies."""
        from cavsim3d.solvers import beam as bm
        from cavsim3d.solvers import netlist_persistence as npz
        want = np.linspace(cfg['fmin'], cfg['fmax'], int(cfg['nsamples'])) * 1e9
        fp = beam.fingerprint()

        def fits(path) -> bool:
            t = bm.load_tilde(path) if path is not None else None
            return bool(t is not None and t['fingerprint'] == fp
                        and t.get('zref') is not None and t.get('port_modes') is not None
                        and t.get('ports') and len(t['frequencies']) == len(want)
                        and np.allclose(t['frequencies'], want, rtol=1e-9, atol=0))

        root = Path(self._project_path)
        if fits(bm.find_csc_file(root / "fds" / "foms", base)):
            return True
        src = Path(getattr(comp, 'project_path', comp))
        return (getattr(comp, 'mode', 'copy') == 'reference' and src.exists()
                and fits(npz.source_tilde_file(src)))

    def _import_section_beam(self, base: str, src: Path, beam, cfg: Dict,
                             project_root: Path) -> None:
        """Beam columns of an imported part, computed into this project.

        The part's project is opened read-only (every write goes to a scratch
        folder): A(w) is factorised again per sample for the beams' right-hand
        sides, h_Z comes from its stored port solutions.  The results go into
        this project's flat tree under the section's name.
        """
        import tempfile as _tf
        from cavsim3d.core.em_project import EMProject
        from cavsim3d.solvers import netlist_persistence as npz
        from cavsim3d.solvers.results import _save_beam_files
        src = Path(src)
        work = Path(_tf.mkdtemp(prefix="cavsim3d_beam_"))
        try:
            proj = EMProject(name=src.name, base_dir=str(src.parent), _read_only=True,
                             _announce=False)
            fds = proj.fds
            fds._project_path = str(work)          # all writes go to the scratch folder
            fds._project_ref = None
            fds.beam_setup = beam
            fds._checkpoint_dir = Path(project_root) / "fds" / "checkpoint" / "sections" / base
            if not fds._holds(per_domain=False):
                raise ValueError(f"Imported part '{base}' ({src}) is a multi-solid project: "
                                 "import its solids one by one.")
            with live.progress('Frequency domain', base) as run:
                fds._solve_beam_only(False, cfg.get('store_snapshots', True),
                                     cfg.get('solver_type', 'auto'),
                                     fds._merge_iterative_opts(cfg.get('iterative_opts')),
                                     True, persist=False)
                run.summary(sweep_text(fds.frequencies), "the beam only")
            npz.remove_section_beam_files(project_root, base)
            _save_beam_files(Path(project_root) / "fds" / "foms", base,
                             fds._beam_tilde['global'], fds, 'global')
        finally:
            npz.remove_scratch(work)

    @staticmethod
    def _run_section_fom(base: str, comp, cfg: Dict, project_root: Path,
                         beam=None) -> Dict:
        """Compute a LIVE section's FOM in a throwaway scratch project, stage its
        files into this project and delete the scratch (also when the solve
        fails).  ``beam``: the beams in the section's frame (or None).
        Returns the section's record: what reducing it later needs
        (see ``netlist_persistence.section_record``)."""
        import tempfile as _tf
        from cavsim3d.core.em_project import EMProject
        from cavsim3d.solvers import netlist_persistence as npz
        work = Path(_tf.mkdtemp(prefix="cavsim3d_section_"))
        try:
            sub = EMProject(name=base, base_dir=str(work), overwrite=True,
                            _announce=False)
            sub.geometry = comp
            if beam is not None:
                if sub.main_axis != beam.axis:
                    sub.main_axis = beam.axis
                sub._beam = beam
            # the section's samples live in THIS project, so an interrupted
            # netlist solve resumes the section instead of starting it over
            sub.fds._checkpoint_dir = (Path(project_root) / "fds" / "checkpoint"
                                       / "sections" / base)
            sub.fds.solve(config=dict(cfg))
            sub.save()
            npz.stage_fom(work / base, base, project_root)
            record = npz.section_record(sub.fds)
        finally:
            npz.remove_scratch(work)
        record["kind"] = "live"
        return record

    def _persist_netlist_project(self, cfg: Dict, project_root: Path) -> None:
        """Persist the module project like any other: fds/config.json,
        geometry/ (assembly netlist), project.json, timing.json."""
        import json as _json
        from cavsim3d.solvers import netlist_persistence as npz
        with open(project_root / "fds" / "config.json", "w") as fh:
            _json.dump(npz.as_saved(cfg), fh, indent=2)
        if self._project_ref is not None:
            try:
                self._project_ref.save()
            except Exception as e:
                pr.warning("Could not save the whole project", context=self._subject(), exc=e)
