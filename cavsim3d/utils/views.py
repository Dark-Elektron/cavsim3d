"""What the objects of a project show, and the words their messages share.

Every object of the pipeline (the solver, its results, reduced and joined models) is a
:class:`PipelineObject`:

* it knows how it is typed (``proj.fds.fom``), and messages name it that way;
* shown (in a notebook, or with ``print``) it says what it holds and what can be typed
  on it;
* where there is nothing to read yet, it says which call makes it
  (:meth:`PipelineObject._need`), instead of returning nothing.

:class:`SweepResults` is the dict a solve returns: shown, it is a table of what it
holds, not the arrays.
"""
from __future__ import annotations

import numpy as np

from cavsim3d.utils.printing import (Item, Message, Viewable, echo, error_text, plural,
                                     show)

#: The call that solves, as it is typed; ``{fds}`` is the solver.
SOLVE = '{fds}.solve(fmin=..., fmax=..., nsamples=...)'


def sweep_text(frequencies) -> str:
    """``'40 frequencies, 1 to 2 GHz'`` for *frequencies* in Hz."""
    f = np.sort(np.asarray(frequencies, dtype=float).ravel()) / 1e9
    if f.size == 0:
        return 'no frequencies'
    if f.size == 1:
        return f'1 frequency, {f[0]:.5g} GHz'
    return f'{f.size:,} frequencies, {f[0]:.5g} to {f[-1]:.5g} GHz'


def shape_text(array) -> str:
    """The shape of an array as it is read: ``'40 × 2 × 2'``."""
    shape = np.shape(array)
    return ' × '.join(f'{n:,}' for n in shape) if shape else 'one value'


def modes_text(count: int) -> str:
    """``'2 port modes'``."""
    return plural(count, 'port mode')


def caption(title, *context):
    """Print the line that says what a drawing shows: ``caption('E field', 'cavity',
    '1.3 GHz')``. A 3D scene in a notebook has no title of its own."""
    show(Message(None, str(title), tuple(str(c) for c in context if c not in (None, ''))))


def table(title, context, headers, rows, notes=()):
    """Print a table the user asked for: a title line like that of a view, aligned
    columns, then *notes*, a line each."""
    show(Message(None, str(title), tuple(str(c) for c in context if c not in (None, ''))))
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for row in cells:
        echo('  ' + '  '.join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    if notes:
        echo('')
        for note in notes:
            echo(f'  {note}')


def typed_of(owner, default: str = 'fds') -> str:
    """How *owner* (a solver or a model) is typed; *default* for None or a stand-in."""
    text = owner._typed() if hasattr(owner, '_typed') else None
    return text if isinstance(text, str) else default


def subject_of(owner) -> str:
    """The project *owner* belongs to; '' for None or a stand-in."""
    text = owner._subject() if hasattr(owner, '_subject') else None
    return text if isinstance(text, str) else ''


#: What can be typed on a result solved with a beam, besides its port results.
BEAM_READ = ('beam_impedance()', 'get_hom_power()', 'z_tilde', 's_csc')
BEAM_PLOT = ('plot_beam_impedance()', 'plot_z_tilde()', 'plot_s_csc()')


class PipelineObject(Viewable):
    """The base of the solver, its results and its models; see the module notes."""

    #: What can be typed on the object, for its view: ``{group: names}``.
    _MEMBERS: dict = {}

    def _typed(self) -> str:
        """How the object is typed, such as ``proj.fds.fom``."""
        raise NotImplementedError

    def _subject(self) -> str:
        """What a message about the object names: its project."""
        return ''

    def _members(self) -> dict:
        return self._MEMBERS

    def _view(self, title, context=(), items=(), hint='', note='') -> Message:
        """The view of the object: *items*, then what can be typed on it."""
        rows = list(items)
        for label, names in self._members().items():
            if names:
                if rows and rows[-1].key and not rows[-1].note:
                    rows.append(Item(''))
                rows.append(Item(label, note='  '.join(f'`{n}`' for n in names)))
        return Message(None, title, tuple(c for c in (self._subject(), *context) if c),
                       rows, hint=hint, note=note)

    def _need(self, what: str, call: str, note: str = '', error=RuntimeError,
              context=()) -> Exception:
        """The exception for a read that has nothing to read: *what* is missing
        (``'No reduced model yet'``) and the *call* that makes it, as it is typed."""
        return error(error_text(what, context=tuple(c for c in (self._subject(), *context) if c),
                                note=note, hint=f'Run `{call}` first.'))


class SweepResults(dict, Viewable):
    """The results of a solve: a dict of its arrays. Shown (in a notebook, or with
    ``print``) it is a table of what it holds; ``repr()`` is the dict's."""

    def _label(self, title, context=()):
        """Give the table a title and context; returns the dict itself."""
        self._title = title
        self._context = tuple(c for c in context if c)
        return self

    def _view_message(self) -> Message:
        items = []
        for key, value in self.items():
            if value is None:
                items.append(Item(str(key), aside='none'))
            elif key == 'frequencies':
                items.append(Item(str(key), aside=sweep_text(value)))
            elif isinstance(value, dict):
                names = list(value)
                shown = ', '.join(repr(n) for n in names[:4]) + (', ...' if len(names) > 4 else '')
                items.append(Item(str(key), aside=f'{plural(len(names), "entry", "entries")}: '
                                                  f'{shown}' if names else 'empty'))
            elif np.ndim(value):
                items.append(Item(str(key), aside=shape_text(value)))
            else:
                items.append(Item(str(key), value if isinstance(value, (int, float, bool))
                                  else str(value)))
        return Message(None, getattr(self, '_title', 'Sweep results'),
                       getattr(self, '_context', ()), items,
                       note='' if items else 'Empty.')
