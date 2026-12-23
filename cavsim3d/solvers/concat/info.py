"""What the joined model shows about itself."""
from __future__ import annotations

from typing import List, Tuple, Dict
from pathlib import Path
import cavsim3d.utils.printing as pr
from cavsim3d.utils.printing import Item, plural
from cavsim3d.utils.views import BEAM_PLOT, BEAM_READ, modes_text, sweep_text, typed_of, subject_of


class InfoMixin:
    """What the joined model shows about itself."""

    def _typed(self) -> str:
        ref = self._solver_ref
        if ref is None:                       # a netlist's
            return 'proj.fds.foms.roms.concat'
        from cavsim3d.rom.reduction import ModelOrderReduction
        return typed_of(ref) + ('.concat' if isinstance(ref, ModelOrderReduction)
                                else '.foms.concat')

    def _subject(self) -> str:
        root = getattr(self, '_project_root', None)
        return subject_of(self._solver_ref) or (Path(root).name if root else '')

    def _not_solved(self) -> Exception:
        return self._need("The joined model is not solved yet",
                          f"{self._typed()}.solve(fmin=..., fmax=..., nsamples=...)",
                          error=ValueError)

    def _members(self) -> Dict[str, Tuple[str, ...]]:
        solved = self.frequencies is not None and self._Z_matrix is not None
        operator = self.A_coupled is not None and self.A_coupled.size > 0
        beam = solved and self.has_beam
        whole = self.mesh is not None
        return {'read': (('Z_dict', 'S_dict', 'frequencies') if solved else ())
                + ('port_map()',) + (BEAM_READ if beam else ()),
                'plot': (('plot_s()', 'plot_z()') if solved else ())
                + (('plot_field()',) if solved and whole else ())
                + (('plot_eigenmode()',) if operator else ()) + (BEAM_PLOT if beam else ()),
                'modes': ('get_resonant_frequencies()', 'get_external_q()',
                          'get_figures_of_merit()') if operator else (),
                'next': ('solve()', 'reduce()') if operator else ()}

    def _model_rows(self) -> List[Item]:
        names: Dict[str, int] = {}
        for s in getattr(self, 'structures', None) or []:
            base = getattr(s, 'base_domain', s.domain)
            names[base] = names.get(base, 0) + 1
        parts = ', '.join(n if c == 1 else f"{n} \u00d7{c}" for n, c in names.items()) \
            or ', '.join(map(str, self.domains))
        rows = [Item('parts', aside=parts),
                Item('ports', aside=' · '.join(t for t in (', '.join(self.ports),
                                                           modes_text(self._n_external)) if t))]
        if self.A_coupled is not None and self.A_coupled.size:
            rows.append(Item('unknowns', aside=f"{self.A_coupled.shape[0]:,}"))
        return rows

    def _view_message(self) -> pr.Message:
        items = self._model_rows()
        band = getattr(self, '_training_band', None)
        if band is not None:
            items.append(Item('valid', aside=f"{band[0]:.5g} to {band[1]:.5g} GHz, the band the "
                                             f"parts were reduced over"))
        solved = self.frequencies is not None
        items.append(Item('results', aside=sweep_text(self.frequencies) if solved
                          else 'none yet'))
        return self._view(self._TITLE, items=items, hint='' if solved else
                          f"Run `{self._typed()}.solve(fmin=..., fmax=..., nsamples=...)`.")

    def print_info(self) -> None:
        """Print what the joined model holds."""
        pr.show(self._view_message())

    def __repr__(self) -> str:
        return (f"<{type(self).__name__} of {self._subject()}: "
                f"{plural(len(self.domains), 'part')}>")
