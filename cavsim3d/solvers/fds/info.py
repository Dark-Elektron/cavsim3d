"""What the solver shows about itself: its view, its ports and its domains."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, List, Tuple
import numpy as np
from cavsim3d.solvers.ports import PortEigenmodeSolver, group_port_faces, sorted_logical_ports
import cavsim3d.utils.printing as pr
from cavsim3d.utils.printing import Item, listed, plural
from cavsim3d.utils.views import SOLVE, shape_text, sweep_text


class InfoMixin:
    """What the solver shows about itself: its view, its ports and its domains."""

    def _unknowns_text(self) -> List[str]:
        """The size of what is solved, for the line a run leaves."""
        if self._per_domain_matrices_assembled and not self._global_matrices_assembled:
            return [f"{sum(fes.ndof for fes in self._fes.values()):,} unknowns in "
                    f"{plural(len(self._fes), 'domain')}"]
        return [f"{self._fes_global.ndof:,} unknowns"] if self._fes_global is not None else []

    # === Info and printing ===

    def _members(self) -> Dict[str, Tuple[str, ...]]:
        """What can be typed on the solver, with what it holds now."""
        whole, parts = self._Z_matrix is not None, bool(
            self._Z_per_domain or self._foms_cache or self._netlist_foms)
        if not (whole or parts):
            return {'solve': ('solve()',), 'look at': ('port_map()', 'print_port_map()')}
        return {
            'results': (('fom',) if whole else ()) + (('foms',) if parts else ()),
            'read': (('Z_dict', 'S_dict', 'export_touchstone()') if whole else ())
            + (('get_resonant_frequencies()', 'port_map()') if self._netlist_foms is None
               else ('port_map()',)),
            'plot': (('plot_s_parameters()', 'plot_z_parameters()') if whole else ())
            + (('plot_field()', 'plot_port_mode()') if self.port_modes else ()),
            'solve': ('solve()', 'reset()', 'full_reset()')}

    def _view_message(self, matrices: bool = False) -> pr.Message:
        """The solver as a view: its model, its unknowns and what it has solved;
        ``matrices`` adds the size of each system."""
        items = []
        asm = self._netlist_assembly()
        order, kind, freqs = self.order, self.nedelec, self.frequencies
        if asm is not None and self.mesh is None:
            if self._netlist_foms is None and self._project_path:
                self._restore_netlist_foms(asm)          # those of a reopened project
            if self._netlist_foms is not None:           # solved part by part
                cfg = self._netlist_foms._config
                order, kind = cfg.get('order') or order, cfg.get('nedelec') or 'first'
                if cfg.get('fmin') is not None and cfg.get('fmax') is not None:
                    freqs = np.linspace(cfg['fmin'], cfg['fmax'], int(cfg.get('nsamples') or 1)) * 1e9
            parts = [asm._components[k].base_name for k in asm._component_order]
            counts = {n: parts.count(n) for n in parts}
            items.append(Item('parts', aside=', '.join(
                n if c == 1 else f"{n} ×{c}" for n, c in counts.items())))
        else:
            names = f": {', '.join(self.domains)}" if self.is_compound else ""
            size = f" · {self.mesh.ne:,} elements" if self.mesh is not None else ""
            items.append(Item('mesh', aside=f"{plural(len(self.domains), 'domain')}{names}{size}"
                              if self.mesh is not None else "none yet"))
            if self._ports:
                inner = self._internal_ports if self.is_compound else []
                items.append(Item('ports', aside=', '.join(self._external_ports or self._ports)
                                  + (f" · between domains: {', '.join(inner)}" if inner else "")))
        if self.port_solver is not None and self.port_modes:
            items.append(Item('port modes', aside=' · '.join(self.port_solver._mode_summary())))
        items.append(Item('elements', aside=f"order {order}, Nédélec {kind} kind"))
        items += [Item(*row[:1], aside=row[1]) for row in self._unknowns_rows()]
        if self.beam_setup is not None:
            items.append(Item('beam', aside=self.beam_setup.describe()))
        solved = freqs is not None and (
            self._Z_matrix is not None or self._Z_per_domain or self._netlist_foms is not None)
        items.append(Item('results', aside=sweep_text(freqs) if solved
                          else "none yet"))
        if matrices:
            for name, M, K, B in ([(d, self.M[d], self.K[d], self.B.get(d))
                                   for d in self.domains if d in self.M]
                                  + ([('whole model', self.M_global, self.K_global,
                                       self.B_global)] if self.M_global is not None else [])):
                items.append(Item(f"matrices of {name}" if name != 'whole model' or self.M
                                  else "matrices", children=[
                    Item(key, aside=f"{shape_text(mat)} · {mat.nnz:,} nonzeros"
                         if hasattr(mat, 'nnz') else shape_text(mat))
                    for key, mat in (('K', K), ('M', M), ('B', B)) if mat is not None]))
        return self._view("Frequency-domain solver", items=items, hint="" if solved else
                          f"Run `{SOLVE.format(fds=self._typed())}`.")

    def _unknowns_rows(self) -> List[Tuple[str, str]]:
        """``[('unknowns', '3,440')]`` for a view; empty before there is a space."""
        if self._fes_global is not None:
            return [('unknowns', f"{self._fes_global.ndof:,}")]
        sizes = {d: self._fes[d].ndof for d in self.domains if d in self._fes}
        if not sizes:
            return []
        each = ', '.join(f"{d} {n:,}" for d, n in sizes.items()) if len(sizes) > 1 else ''
        return [('unknowns', f"{sum(sizes.values()):,}" + (f" · {each}" if each else ''))]

    def print_info(self) -> None:
        """Print the solver: its model, its matrices and what it has solved."""
        pr.show(self._view_message(matrices=True))

    def port_map(self) -> List[Dict]:
        """Detected ports, in the order ``nportmodes`` lists expect.

        Works straight after the geometry is assigned -- it only fits each port
        face, with no eigenvalue solve -- so a per-port mode count can be
        written against real port names and types.

        Returns
        -------
        list of dict
            ``{'index', 'port', 'geometry', 'dims_mm', 'modes'}`` per port,
            where ``modes`` names the family the port will carry (``'TEM +
            TE/TM'`` for a coaxial port, ``'TE/TM'`` otherwise).
        """

        # A NETLIST never meshes the assembly: each unique section is solved
        # standalone, so nportmodes applies per section and the ports that
        # matter are the section's own.
        asm = self._netlist_assembly()
        if asm is not None and self.mesh is None:
            rows = []
            seen = set()
            for key in asm._component_order:
                entry = asm._components[key]
                base = entry.base_name
                if base in seen:
                    continue
                seen.add(base)
                comp = entry.geometry
                mesh = getattr(comp, 'mesh', None)
                if mesh is None:
                    rows.append({'index': 0, 'section': base, 'port': '(unmeshed)',
                                 'geometry': 'unknown', 'dims_mm': '',
                                 'modes': '', 'role': 'section'})
                    continue
                sub = PortEigenmodeSolver(mesh, self.order, self.bc)
                sub.port_face_region = group_port_faces(mesh.GetBoundaries())
                for i, port in enumerate(sorted_logical_ports(sub.port_face_region)):
                    rows.append(dict(self._port_row(sub, i, port),
                                     section=base, role='section port'))
            return rows

        if self._geometry_diffs() and self.geometry.mesh not in (None, self.mesh):
            # the ports the next solve will use; the results in memory stay
            return type(self)(self.geometry, order=self.order).port_map()

        if self.mesh is None:
            raise RuntimeError(
                "No mesh yet: assign geometry (and generate_mesh) first.")
        if self.port_solver is None:
            self.port_solver = self._new_port_solver()
        ps = self.port_solver
        ps.port_face_region = group_port_faces(self.mesh.GetBoundaries())
        ports = sorted_logical_ports(ps.port_face_region)

        internal = set(getattr(self, '_internal_ports', None) or [])
        rows = []
        for i, port in enumerate(ports):
            row = self._port_row(ps, i, port)
            # A glued assembly SHARES its join, so N sections give fewer ports
            # than N x (ports per section): two 4-port cavities glue to 7, and
            # the join is internal. Its mode count still matters -- it sets how
            # well the two halves couple.
            row['role'] = 'internal (join)' if port in internal else 'external'
            rows.append(row)
        return rows

    @staticmethod
    def _port_row(ps, index: int, port: str) -> Dict:
        """One :meth:`port_map` row: geometry, size and mode family."""
        try:
            g = ps.port_geometries.get(port) or ps._detect_port_geometry(port)
            ps.port_geometries[port] = g
            kind = g.type.value
            if getattr(g, 'inner_radius', None):
                dims = (f'R_out={g.radius * 1e3:.2f} '
                        f'R_in={g.inner_radius * 1e3:.2f}')
            elif getattr(g, 'radius', None):
                dims = f'R={g.radius * 1e3:.2f}'
            else:
                dims = f'area={g.area * 1e6:.1f} mm^2'
            fam = 'TEM + TE/TM' if kind == 'coaxial' else 'TE/TM'
        except Exception as e:                        # detection is best-effort
            kind, dims, fam = 'unknown', f'({type(e).__name__})', 'TE/TM'
        return {'index': index, 'port': port, 'geometry': kind,
                'dims_mm': dims, 'modes': fam}

    def print_port_map(self) -> None:
        """Print :meth:`port_map` as a table, with the ways to give ``nportmodes``."""
        rows = self.port_map()
        sections: Dict[str, List[Dict]] = {}
        for row in rows:
            sections.setdefault(row.get('section', ''), []).append(row)

        def ports(rows):
            out = []
            for r in rows:
                dims = r['dims_mm'].replace('^2', '²')
                size = dims if not dims or 'mm' in dims or dims[0] == '(' else f"{dims} mm"
                out.append(Item(r['port'], r['geometry'], aside=' · '.join(t for t in (
                    size, f"carries {r['modes']} modes" if r['modes'] else '',
                    '' if 'section' in r else r.get('role', '')) if t)))
            return out

        def ways(names):
            some = ', '.join(f"{n!r}: 1" for n in names[:2])
            return [Item('nportmodes=1', aside="the same for every port"),
                    Item(f"nportmodes={[1] * len(names)}", aside="one entry per port, in this "
                                                                 "order"),
                    Item(f"nportmodes={{{some}, 'default': 1}}", aside="by name")]

        if '' not in sections:                  # a netlist: the ports of each part
            items = [Item(f"part {name}", children=ports(rows) + [Item('')] + ways(
                [r['port'] for r in rows])) for name, rows in sections.items()]
            note = ("Each part is solved on its own, so `nportmodes` applies to the ports of "
                    "a part, not to those of the whole chain. The ports the parts are joined "
                    "at are gone once they are concatenated.")
        else:
            names = [r['port'] for r in rows]
            inner = [r['port'] for r in rows if r.get('role', '').startswith('internal')]
            items = ports(rows) + [Item('')] + ways(names)
            note = (f"{listed(inner)} {'lies' if len(inner) == 1 else 'lie'} between two parts, "
                    f"which share the face. The number of modes there sets how well the parts "
                    f"are coupled." if inner else "")
        pr.show(pr.Message(None, "Ports", (self._subject(),), items, note=note))

    def print_port_info(self) -> None:
        """Print each port with its place in the model, its shape and its modes."""
        if not self.port_modes:
            raise self._no_port_modes()
        cutoffs = self.port_solver.get_cutoff_frequencies_dict()
        frames = self.port_solver.get_polarization_info()
        items = []
        for port in self._ports:
            geometry = self.port_solver.port_geometries.get(port)
            domains = [d for d, names in self.domain_port_map.items() if port in names]
            role = "external" if port in self._external_ports else "between domains"
            children = []
            if port in frames:
                normal = np.round(np.asarray(frames[port]['normal'], dtype=float), 6) + 0.0
                children += [Item('normal', aside=', '.join(f"{x:g}" for x in normal)),
                             Item('orientation', frames[port]['orientation_factor'])]
            children += [Item(self.port_solver.short_mode_name(port, m), fc / 1e9, 'GHz',
                              aside='cutoff frequency')
                         for m, fc in cutoffs.get(port, {}).items()]
            items.append(Item(port, geometry.describe() if geometry is not None else '',
                              aside=' · '.join((role, *domains)), children=children))
        pr.show(pr.Message(None, "Ports", (self._subject(),), items))

    def print_domain_info(self) -> None:
        """Print each domain with its ports, its unknowns and its matrices."""
        items = []
        for domain in self.domains:
            fes = self._fes.get(domain)
            names = [p + ("" if p in self._external_ports else " (between domains)")
                     for p in self.domain_port_map.get(domain, [])]
            children = [Item('ports', aside=', '.join(names) or 'none')]
            if fes is not None:
                children.append(Item('unknowns', aside=f"{fes.ndof:,}"))
            children += [Item(key, aside=f"{shape_text(store[domain])} · "
                                         f"{store[domain].nnz:,} nonzeros")
                         for key, store in (('K', self.K), ('M', self.M)) if domain in store]
            if domain in self.B:
                children.append(Item('B', aside=shape_text(self.B[domain])))
            if domain in self.snapshots:
                children.append(Item('snapshots', aside=shape_text(self.snapshots[domain])))
            if domain in self._Z_per_domain:
                children.append(Item('results', aside=sweep_text(self.frequencies)))
            items.append(Item(domain, children=children))
        if self._fes_global is not None:
            children = [Item('ports', aside=', '.join(self._external_ports)),
                        Item('unknowns', aside=f"{self._fes_global.ndof:,}")]
            if self.K_global is not None:
                children.append(Item('K', aside=f"{shape_text(self.K_global)} · "
                                                f"{self.K_global.nnz:,} nonzeros"))
            items.append(Item('whole model', children=children))
        pr.show(pr.Message(None, "Domains", (self._subject(),), items))

    def _no_matrices(self) -> Exception:
        return self._need("No matrices yet", f"{self._typed()}.solve(...)", error=ValueError,
                          note=f"`{self._typed()}.assemble_matrices()` makes them without a "
                               f"solve.")

    def _no_port_modes(self) -> Exception:
        return self._need("No port modes yet", f"{self._typed()}.solve(...)", error=ValueError,
                          note=f"`{self._typed()}.assemble_matrices(nportmodes=...)` makes them "
                               f"without a solve.")

    def _no_results(self, what: str = "No results yet") -> Exception:
        """Why the whole model has no such result, and the call that makes it."""
        if self._Z_matrix is None:
            return self._no_fom(error=ValueError, what=what)
        whole = 'per_domain=False, ' if self.is_compound else ''
        return self._need(what, f"{self._typed()}.solve(..., {whole}compute_s_params=True)",
                          error=ValueError)
