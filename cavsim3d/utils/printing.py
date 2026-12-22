"""How cavsim3d talks to its user: warnings, errors, progress and views of objects.

Every message has the same shape::

    ▲ Headline: what happened, in one sentence
      context · the object it concerns · where

        key   value   aside
          note under the key, wrapped
          child  value

      → what to do next

The mark says the level: ▲ warning, ■ error, ● information, ● done. Colour only
adds to the layout: names you can type are blue, numbers cyan, strings green,
True/False/None magenta, everything secondary grey. A terminal and a notebook get
colour (notebooks render ANSI colour in their outputs). A file, a pipe or a log
gets the same layout as plain text, and an exception message is always plain.

* :func:`warning` gives a :class:`CavsimWarning` through the :mod:`warnings`
  machinery, so ``warnings.simplefilter('ignore', cavsim3d.CavsimWarning)``,
  ``'error'``, ``pytest.warns`` and ``logging.captureWarnings`` work as for any
  warning; only the way it is shown changes.
* :func:`error` reports a failure the run survives; :func:`info` adds a detail in
  verbose mode (:func:`set_verbose`); :func:`debug` writes to the log only.
* :func:`error_text` lays a message out as the text of an exception.
* :func:`set_output` overrides what is detected: colour, Unicode marks, the width,
  and the live progress line of :mod:`cavsim3d.utils.progress`.

The ``NO_COLOR`` environment variable turns colour off, ``FORCE_COLOR`` turns it on.

Whatever is shown, everything goes to the ``cavsim3d`` logger as plain text: each
message, each detail, each run and its stages. The log file of a solve
(:func:`start_file_log`, ``fds/solve.log``) listens to it, and an application can
attach a handler of its own to ``logging.getLogger('cavsim3d')``. The logger shows
nothing itself and does not propagate to the root logger.
"""
from __future__ import annotations

import ast
import atexit
import ctypes
import dataclasses
import functools
import logging
import math
import numbers
import os
import re
import shutil
import sys
import sysconfig
import textwrap
import threading
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

# Chattiness: info() prints only in verbose mode. Warnings, errors and the
# progress line show either way.
_verbose = False

# What set_output() forces; 'auto' detects it.
_overrides = {'color': 'auto', 'unicode': 'auto', 'width': 'auto', 'progress': True}


# Between INFO and WARNING: a run that ended.
MILESTONE = 25
logging.addLevelName(MILESTONE, 'DONE')

#: Everything said goes here too, as plain text; see the module notes. The null
#: handler keeps Python from printing the warnings a second time.
logger = logging.getLogger('cavsim3d')
logger.setLevel(logging.DEBUG)
logger.propagate = False
logger.addHandler(logging.NullHandler())

_LOG_LEVELS = {'warning': logging.WARNING, 'error': logging.ERROR, 'info': logging.INFO,
               'done': MILESTONE}


class CavsimWarning(UserWarning):
    """The category of every warning cavsim3d gives. Silence them all with
    ``warnings.simplefilter('ignore', cavsim3d.CavsimWarning)``.

    ``str()`` of a warning is plain text, which filters, ``pytest.warns(match=...)``
    and logging read; it is shown laid out as a :class:`Message`."""

    def __init__(self, message='', block=None):
        text = str(message)
        super().__init__(text)
        self.block = block if block is not None else _from_text('warning', text)


# ─── The message ──────────────────────────────────────────────────────────────

@dataclass
class Item:
    """One entry of a message body or a view: *key*, a *value* beside it (a string
    is prose; a number, bool, None, list or dict is data, coloured by its type),
    its *unit*, an *aside* after it, a *note* under it, and *children* indented
    one level further."""
    key: str
    value: object = ''
    unit: str = ''
    aside: str = ''
    note: str = ''
    children: list = field(default_factory=list)


@dataclass
class Message:
    """A message or a view. *level* is ``'warning'``, ``'error'``, ``'info'`` or
    ``'done'``; ``None`` makes it a view of an object: no mark, its title at the
    margin and its values in one column.

    In the headline, the context and the hint, a `name in backticks` is something
    the user can type, drawn in blue (the backticks are left out)."""
    level: str | None
    headline: str
    context: tuple = ()
    items: list = field(default_factory=list)
    hint: str = ''
    note: str = ''

    def __str__(self):
        return render(self, PLAIN)


def _as_item(entry):
    """An Item from an Item, a ``(key, value[, aside])`` tuple or a bare key."""
    if isinstance(entry, Item):
        return entry
    if isinstance(entry, tuple):
        return Item(str(entry[0]), *entry[1:])
    return Item(str(entry))


def message(level, headline, context=(), items=(), hint='', note='', exc=None):
    """A :class:`Message`, from the loose arguments the report functions take: a
    string or a tuple of strings for *context*, Items, tuples or keys for *items*,
    and an exception *exc* added as the last item."""
    if isinstance(context, str):
        context = (context,) if context else ()
    items = [_as_item(i) for i in items]
    if exc is not None:
        items.append(exception_item(exc))
    return Message(level, str(headline), tuple(str(c) for c in context if c), items,
                   str(hint or ''), str(note or ''))


def exception_item(exc):
    """An exception as an item: its type, its message beside it, and the exception
    that caused it, if any, as a child."""
    text = str(exc).strip() or repr(exc)
    first, _, rest = text.partition('\n')
    item = Item(type(exc).__name__, first, note=rest.strip())
    cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    if cause is not None and cause is not exc:
        item.children.append(exception_item(cause))
    return item


# ─── Where the text goes ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class Medium:
    """How to write for one stream: colour or not, Unicode marks or ASCII, the
    width to wrap at, and whether it is a notebook or a terminal."""
    color: bool = False
    unicode: bool = True
    width: int = 92
    notebook: bool = False
    tty: bool = False


PLAIN = Medium()
_LOG = Medium(width=10_000)          # a log keeps each paragraph on one line

_MARKS = {'warning': ('▲', '!'), 'error': ('■', 'x'), 'info': ('●', '*'), 'done': ('●', '*')}
# Bright colours (9x) explicitly: terminals and notebooks brighten only bold text,
# and the plain shades are too pale on a white background.
_MARK_SGR = {'warning': '93', 'error': '91', 'info': '94', 'done': '92'}
# Secondary text: a 256-colour mid grey. Notebooks ignore SGR 2 (dim) and draw
# SGR 90 (bright black) near-black on white; this grey reads on light and dark.
GREY = '38;5;245'
BOLD = '1'
ACCENT = '94'
NUMBER = '96'
STRING = '32'
CONST = '95'
_UNICODE_PROBE = '▲■●·→…━'


def _shell():
    ipython = sys.modules.get('IPython')
    get = getattr(ipython, 'get_ipython', None)
    return get() if callable(get) else None


def in_notebook():
    """True inside a Jupyter kernel: a notebook in JupyterLab, VS Code or the like."""
    return hasattr(_shell(), 'kernel')


_STD_HANDLES = {1: -11, 2: -12}       # file descriptor -> Windows STD_*_HANDLE
_BASH_PIPE = re.compile(r'\\(msys|cygwin)-[0-9a-f]+-pty\d+-(to|from)-master')


class _FileName(ctypes.Structure):
    """Windows' FILE_NAME_INFO: the size of the name in bytes, and the name."""
    _fields_ = [('size', ctypes.c_uint32), ('name', ctypes.c_wchar * 260)]


def _in_bash_window(stream):
    """Whether *stream* shows in a Git Bash (MSYS2, Cygwin) window. Python sees a
    pipe there, not a terminal, and only the pipe's name says what it is."""
    if os.name != 'nt':
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(_STD_HANDLES[stream.fileno()])
        info = _FileName()
        named = kernel32.GetFileInformationByHandleEx(
            handle, 2, ctypes.byref(info), ctypes.sizeof(info))       # 2: FileNameInfo
        return bool(named and _BASH_PIPE.match(info.name[:info.size // 2]))
    except (AttributeError, KeyError, ValueError, OSError):
        return False


def _as_terminal(stream):
    """Set *stream*, which shows in a Git Bash window, up as Python sets up a
    terminal: UTF-8, written line by line. For the pipe it sees there it chose the
    Windows code page, which the window does not read, and writes in blocks."""
    try:
        if not _can_encode(stream) and 'PYTHONIOENCODING' not in os.environ:
            stream.reconfigure(encoding='utf-8', errors=stream.errors)
        if not stream.line_buffering:
            stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError, OSError):
        pass


def _isatty(stream):
    try:
        return bool(stream.isatty()) or _in_bash_window(stream)
    except (AttributeError, ValueError, OSError):
        return False


_vt_ready_cache = {}
_console_restore = []


def _vt_ready(stream):
    """Whether *stream*, a terminal, reads ANSI sequences.

    A Windows console (cmd, PowerShell) prints them as ``←[93m`` unless the
    program switches its virtual-terminal processing on; this does, for the
    process's own console, and switches it back at exit. A console that refuses
    gets no colour."""
    if os.name != 'nt':
        return True
    try:
        handle_id = _STD_HANDLES.get(stream.fileno())
    except (AttributeError, ValueError, OSError):
        return False
    if handle_id is None:
        return False
    if handle_id not in _vt_ready_cache:
        _vt_ready_cache[handle_id] = _enable_vt(handle_id)
    return _vt_ready_cache[handle_id]


def _enable_vt(handle_id):
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(handle_id)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return True              # a terminal that is no console reads ANSI itself
        if mode.value & 0x0004:      # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            return True
        if not kernel32.SetConsoleMode(handle, mode.value | 0x0004):
            return False
        _console_restore.append((handle, mode.value))
        return True
    except (AttributeError, OSError):
        return False


@atexit.register
def _restore_console():
    for handle, mode in reversed(_console_restore):
        try:
            ctypes.windll.kernel32.SetConsoleMode(handle, mode)
        except (AttributeError, OSError):
            pass


def _can_encode(stream, text=_UNICODE_PROBE):
    try:
        text.encode(getattr(stream, 'encoding', None) or 'utf-8')
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def medium_for(stream=None):
    """The :class:`Medium` of *stream* (standard output by default): colour on a
    terminal that reads ANSI and in a notebook, never into a file or a pipe;
    ASCII marks where the stream cannot encode the Unicode ones; the terminal's
    width. :func:`set_output` and ``NO_COLOR`` / ``FORCE_COLOR`` override it."""
    stream = sys.stdout if stream is None else stream
    notebook = in_notebook()
    tty = _isatty(stream)
    bash = tty and not notebook and _in_bash_window(stream)
    if bash:
        _as_terminal(stream)
    color = _overrides['color']
    if color == 'auto':
        if os.environ.get('NO_COLOR'):
            color = False
        elif os.environ.get('FORCE_COLOR', '') not in ('', '0'):
            color = True
        else:
            color = notebook or (tty and _vt_ready(stream))
    unicode = _overrides['unicode']
    if unicode == 'auto':
        unicode = _can_encode(stream)
    width = _overrides['width']
    if width == 'auto':
        width = 92
        if tty and not notebook:
            # A Git Bash window does not say how wide it is; it opens at 80 columns.
            columns = shutil.get_terminal_size((80 if bash else 92, 24)).columns
            width = max(60, min(110, columns - 1))
    return Medium(bool(color), bool(unicode), int(width), notebook, tty and not notebook)


def set_output(color=None, unicode=None, width=None, progress=None):
    """Override what cavsim3d detects about where its messages go.

    Parameters
    ----------
    color : bool or 'auto', optional
        Force colour on or off; ``'auto'`` detects it again.
    unicode : bool or 'auto', optional
        ``False`` draws the marks in ASCII (``!``, ``x``, ``*``).
    width : int or 'auto', optional
        The column to wrap at; ``'auto'`` follows the terminal (92 in a notebook).
    progress : bool, optional
        ``False`` hides the live progress line and the summary line of each run.

    An argument left at ``None`` keeps its setting. Returns the settings as they
    were, to restore with ``set_output(**previous)``.
    """
    previous = dict(_overrides)
    for key, value in (('color', color), ('unicode', unicode), ('width', width),
                       ('progress', progress)):
        if value is not None:
            _overrides[key] = value
    return previous


def progress_enabled():
    return bool(_overrides['progress'])


# ─── Rendering ────────────────────────────────────────────────────────────────

def painter(medium):
    """``paint(code, text)`` for *medium*: *text* in the SGR colour *code* when the
    medium takes colour, else *text* itself."""
    def paint(code, text):
        return f'\x1b[{code}m{text}\x1b[0m' if medium.color and code and text else text
    return paint


def spans(text, base, paint, accent=ACCENT):
    """*text* painted *base*, its `backticked` parts *accent*; the backticks go."""
    parts = str(text).split('`')
    if len(parts) % 2 == 0:              # an unpaired backtick: leave the text as it is
        return paint(base, str(text)) if base else str(text)
    return ''.join(paint(accent, part) if k % 2 else (paint(base, part) if base else part)
                   for k, part in enumerate(parts))


def plural(n, one, many=None):
    """``'1 port'``, ``'3 frequencies'``: *n* with the word that fits it."""
    return f'{n} {one if n == 1 else (many or one + "s")}'


def listed(words, last='and'):
    """*words* as a sentence lists them: ``'a'``, ``'a and b'``, ``'a, b and c'``."""
    words = [str(word) for word in words]
    if len(words) < 2:
        return ''.join(words)
    return f"{', '.join(words[:-1])} {last} {words[-1]}"


def _visible(text):
    return len(re.sub(r'\x1b\[[0-9;]*m', '', text))


def format_number(x):
    """A number for reading: 6 significant digits, an exponent beyond 1e6 or below
    1e-3 (``1342.47``, ``0.0005`` -> ``5e-4``, ``1.2e10``)."""
    if isinstance(x, bool):
        return repr(x)
    if isinstance(x, numbers.Integral):
        return str(int(x))
    if isinstance(x, numbers.Complex) and not isinstance(x, numbers.Real):
        z = complex(x)
        sign = '-' if z.imag < 0 else '+'
        return f'{format_number(z.real)}{sign}{format_number(abs(z.imag))}j'
    x = float(x)
    if not math.isfinite(x):
        return str(x)
    if x == 0:
        return '0'
    if abs(x) >= 1e6 or abs(x) < 1e-3:
        mantissa, _, exponent = f'{x:.4g}'.partition('e')
        return f'{mantissa}e{int(exponent)}' if exponent else mantissa
    return f'{x:.6g}'


def format_value(value, paint, unit=''):
    """*value* as text, coloured by its type. A string is prose (with `accents`);
    anything else is data: numbers cyan, True/False/None magenta, quoted strings
    inside a list or dict green."""
    text = _data(value, paint) if not isinstance(value, str) else spans(value, None, paint)
    return text + (' ' + paint(GREY, unit) if unit and text else '')


def _data(value, paint):
    if value is None or isinstance(value, bool):
        return paint(CONST, repr(value))
    if isinstance(value, numbers.Number):
        return paint(NUMBER, format_number(value))
    if isinstance(value, str):
        return paint(STRING, repr(value))
    if isinstance(value, dict):
        inner = ', '.join(f'{paint(ACCENT, repr(k))}: {_data(v, paint)}' for k, v in value.items())
        return '{' + inner + '}'
    if isinstance(value, (list, tuple)):
        inner = ', '.join(_data(v, paint) for v in value)
        return ('[' + inner + ']') if isinstance(value, list) else ('(' + inner + ')')
    shape = getattr(value, 'shape', None)
    if shape is not None and hasattr(value, 'tolist') and len(shape) == 1 and shape[0] <= 12:
        return _data(value.tolist(), paint)
    return str(value)


def render(msg, medium=PLAIN, *, mark=True):
    """*msg* (a :class:`Message`) as text for *medium*. ``mark=False`` leaves the
    level mark out: the text of an exception, whose type says it is an error."""
    paint = painter(medium)
    sep = ' · ' if medium.unicode else ' - '
    arrow = '→' if medium.unicode else '->'
    headline = spans(msg.headline, BOLD, paint, BOLD + ';' + ACCENT)
    context = spans(sep.join(msg.context), GREY, paint)
    if msg.level is None:
        out = [headline + ('  ' + context if msg.context else '')]
        if msg.note:
            out.extend(_wrap(msg.note, 2, medium.width, paint))
        _items(out, msg.items, 2, paint, medium, column=_column(msg.items, 2))
        if msg.hint:
            out.extend(_wrap(f'{arrow} {msg.hint}', 2, medium.width, paint, hang=2))
        return '\n'.join(out)
    if mark:
        uni, ascii_ = _MARKS[msg.level]
        lead = paint(_MARK_SGR[msg.level] + ';1', uni if medium.unicode else ascii_) + ' '
        out = _wrap_head(lead, msg.headline, headline, medium.width)
    else:
        out = [headline]
    if msg.context:
        out.append('  ' + context)
    if msg.note:
        out.extend(_wrap(msg.note, 2, medium.width, paint))
    if msg.items:
        out.append('')
        _items(out, msg.items, 4, paint, medium)
    if msg.hint:
        out.append('')
        out.extend(_wrap(f'{arrow} {msg.hint}', 2, medium.width, paint, hang=2))
    return '\n'.join(out)


def _wrap_head(lead, raw, painted, width):
    """The headline after its mark; a long one wraps, its rows under its first
    word, each row bold by itself (its blue names drawn plain bold)."""
    if len(raw.replace('`', '')) + 2 <= width:
        return [lead + painted]
    rows = textwrap.wrap(raw.replace('`', ''), width=max(30, width - 2))
    bold = '\x1b[' in painted
    return [(lead if k == 0 else '  ') + (f'\x1b[1m{row}\x1b[0m' if bold else row)
            for k, row in enumerate(rows)]


def _column(items, indent):
    """(key end, value width) over a whole tree, so a view's values share a column;
    the value width counts the values that have an aside after them."""
    keyw = valw = 0
    for item in items:
        keyw = max(keyw, indent + len(item.key))
        if item.aside:
            valw = max(valw, _visible(format_value(item.value, painter(PLAIN), item.unit)))
        if item.children:
            k, v = _column(item.children, indent + 2)
            keyw, valw = max(keyw, k), max(valw, v)
    return keyw, valw


def _items(out, items, indent, paint, medium, column=None):
    """Siblings line their values up (a view lines up its whole tree), unless a
    long key would push them far out."""
    plain = painter(PLAIN)
    if column is None:
        keyw = indent + max((len(i.key) for i in items if _has_value(i) or i.aside), default=0)
        valw = max((_visible(format_value(i.value, plain, i.unit)) for i in items if i.aside),
                   default=0)
    else:
        keyw, valw = column
    aligned = keyw - indent <= 26
    for item in items:
        if not item.key and item.note and not _has_value(item) and not item.aside:
            # A paragraph among the items: grey, at their indent.
            out.extend(_wrap(item.note, indent, medium.width, paint))
            continue
        line = ' ' * indent + spans(item.key, ACCENT, paint, ACCENT)
        value = format_value(item.value, paint, item.unit)
        if value or item.aside:
            pad = keyw - indent - len(item.key) if aligned else 0
            line += ' ' * (max(pad, 0) + 2) + value
        if item.aside and not value:          # an aside alone sits in the value column
            line += spans(item.aside, GREY, paint)
        elif item.aside:
            gap = valw - _visible(format_value(item.value, plain, item.unit)) if aligned else 0
            line += ' ' * (max(gap, 0) + 3) + spans(item.aside, GREY, paint)
        out.append(line.rstrip())
        if item.note:
            out.extend(_wrap(item.note, indent + 2, medium.width, paint))
        if item.children:
            _items(out, item.children, indent + 2, paint, medium, column)


def _has_value(item):
    return not (isinstance(item.value, str) and item.value == '')


#: A space no line break falls on, in a note: ``f'{name}{GLUE}{value}'``.
GLUE = '\u00a0'


def _wrap(text, indent, width, paint, hang=0):
    """Grey text wrapped at *width*; a note that holds line breaks keeps them,
    and a :data:`GLUE` space is never broken."""
    rows = []
    for line in str(text).split('\n'):
        stripped = line.lstrip(' ').replace(' · ', GLUE + '· ')   # a row never opens on ·
        extra = len(line) - len(line.lstrip(' '))
        wrapped = textwrap.wrap(stripped, width=max(30, width - indent - extra),
                                subsequent_indent=' ' * hang) or ['']
        rows.extend(' ' * extra + r.replace(GLUE, ' ') for r in wrapped)
    return [(' ' * indent + spans(r, GREY, paint)).rstrip() for r in rows]


# ─── Text into a message ──────────────────────────────────────────────────────

_SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-Z`\'"(\[])|\s+[—–]\s+|\s+-\s+(?=[a-z])')
_PREFIX = re.compile(r"^([A-Za-z_][\w.\-/'\[\]]*(?: [\w.\-/]+){0,2}):\s+(?=\S)")


def _from_text(level, text):
    """A message from plain text: its first sentence the headline, a leading
    ``name:`` the context, the rest a grey note. A text with line breaks keeps
    them, its first line the headline."""
    text = str(text).strip()
    context = ()
    match = _PREFIX.match(text)
    if match and len(match.group(1)) <= 40 and '\n' not in match.group(1):
        context = (match.group(1),)
        text = text[match.end():]
    head, _, rest = text.partition('\n')
    if not rest:
        parts = _SENTENCE.split(text, maxsplit=1)
        head, rest = parts[0], (parts[1] if len(parts) > 1 else '')
        rest = rest[:1].upper() + rest[1:]
    head = head.strip()
    if head.endswith('.') and not head.endswith('..'):
        head = head[:-1]
    if re.match(r'^[a-z]+ ', head):
        head = head[0].upper() + head[1:]
    if head.endswith(':') and rest:
        head = head[:-1]
    return Message(level, head, context, [], '', rest.rstrip())


# ─── Writing ──────────────────────────────────────────────────────────────────

_write_lock = threading.RLock()
_live = None          # the live progress line, while one shows (cavsim3d.utils.progress)


def _set_live(line):
    global _live
    _live = line


def _printable(text, stream):
    """Downgrade characters *stream* cannot encode, instead of crashing: a Windows
    pipe is cp1252, which has no ``≈`` or ``→``."""
    encoding = getattr(stream, 'encoding', None) or 'utf-8'
    try:
        text.encode(encoding)
        return text
    except (UnicodeEncodeError, LookupError):
        return text.encode(encoding, errors='replace').decode(encoding, errors='replace')


def write(text, stream=None):
    """Write *text*, already laid out, to *stream* (standard output by default),
    clearing the live progress line first and drawing it again after."""
    stream = sys.stdout if stream is None else stream
    if stream is None:
        return
    with _write_lock:
        live = _live
        if live is not None:
            live.clear()
        try:
            stream.write(_printable(text, stream))
            stream.flush()
        except (OSError, ValueError):
            pass
        if live is not None:
            live.redraw()


def _record(msg):
    """Put the :class:`Message` *msg* in the log."""
    if logger.isEnabledFor(_LOG_LEVELS[msg.level]):
        logger.log(_LOG_LEVELS[msg.level], '%s', render(msg, _LOG, mark=False))


def show(msg, stream=None):
    """Write the :class:`Message` *msg*: warnings and errors to standard error,
    the rest to standard output. A block of several lines is followed by a blank
    line, so consecutive messages stay apart."""
    if stream is None:
        stream = sys.stderr if msg.level in ('warning', 'error') else sys.stdout
    text = render(msg, medium_for(stream))
    write(text + ('\n\n' if '\n' in text else '\n'), stream)


# ─── Warnings ─────────────────────────────────────────────────────────────────

_previous_showwarning = None


def _folder(path):
    """*path* as the start of the path of every file in it, to compare with."""
    return os.path.normcase(os.path.realpath(path)) + os.sep


_LIBRARIES = tuple(_folder(path) for path in (Path(__file__).parent.parent,
                                              sysconfig.get_path('stdlib'),
                                              sysconfig.get_path('platstdlib')))


@functools.lru_cache(maxsize=None)
def _is_library(filename):
    """Whether the code in *filename* is cavsim3d's, Python's or an installed package's,
    and so not a line the user can change."""
    path = os.path.normcase(os.path.realpath(filename))
    return (filename.startswith('<frozen ') or path.startswith(_LIBRARIES)
            or not {'site-packages', 'dist-packages'}.isdisjoint(Path(path).parts))


def _users_frame():
    """The frame of the user's line that led to this call: the innermost one outside
    the libraries, in a script, a notebook cell or a test. Where there is none, as in
    a worker thread, the frame that called :func:`warning`."""
    frame = caller = sys._getframe(2)
    while frame is not None:
        if not _is_library(frame.f_code.co_filename):
            return frame
        frame = frame.f_back
    return caller


def _location(filename, lineno):
    """``script.py:12`` for a warning raised from a script, relative to the working
    folder when inside it; None in a notebook or from a library."""
    if in_notebook() or not filename or filename.startswith('<'):
        return None
    path = Path(filename)
    if not path.is_file() or _is_library(filename):
        return None
    try:
        shown = path.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        shown = path
    return f'{shown}:{lineno}'


def _showwarning(message, category, filename, lineno, file=None, line=None):
    """Show a cavsim3d warning laid out; pass every other one on unchanged. The
    filters have run by now, so 'ignore', 'error' and 'once' still hold."""
    block = getattr(message, 'block', None) if isinstance(message, CavsimWarning) else None
    if block is None or _previous_showwarning is None:
        handler = _previous_showwarning or warnings._showwarning_orig
        return handler(message, category, filename, lineno, file, line)
    stream = file if file is not None else sys.stderr
    if stream is None:
        return
    where = _location(filename, lineno)
    if where:
        block = dataclasses.replace(block, context=tuple(block.context) + (where,))
    show(block, stream)


def _install_warning_hook():
    global _previous_showwarning
    if warnings.showwarning is not _showwarning:
        _previous_showwarning = warnings.showwarning
        warnings.showwarning = _showwarning


_install_warning_hook()


# ─── The report functions ─────────────────────────────────────────────────────

def set_verbose(flag=True):
    """Turn verbose mode on or off: a line for every stage and every inner run, with
    the time it took, and the information lines in between. Warnings, errors and the
    progress line show either way."""
    global _verbose
    _verbose = bool(flag)


def set_verbosity(verbose):
    """The earlier name of :func:`set_verbose`."""
    set_verbose(verbose)


def is_verbose():
    return _verbose


@contextmanager
def verbose(flag=True):
    """Verbose mode within a ``with`` block, turned off with ``False``; ``None`` leaves
    it as it is (the ``verbose=`` of a solve that is not given)."""
    global _verbose
    previous = _verbose
    if flag is not None:
        _verbose = bool(flag)
    try:
        yield
    finally:
        _verbose = previous


def _build(level, args, context, items, hint, note, exc):
    text = ' '.join(str(a) for a in args)
    if context or items or hint or note or exc is not None:
        return message(level, text, context, items, hint, note, exc), True
    return _from_text(level, text), False


def warning(*args, context=(), items=(), hint='', note='', exc=None,
            category=CavsimWarning):
    """Warn the user: always shown, once per message and place, and filterable.

    The first argument is the headline, or a whole text whose first sentence
    becomes the headline. *context* names what it concerns, *items* list the
    details (Items, ``(key, value)`` tuples or keys), *hint* says what to do,
    *note* explains, and *exc* adds an exception as the last item.

    *category* is a subclass of :class:`CavsimWarning` to give instead. The place is
    the user's line that led here, however deep in cavsim3d the warning is given: it
    is the line to change, and running a notebook cell again warns again.
    """
    if not args:
        return
    msg, structured = _build('warning', args, context, items, hint, note, exc)
    text = render(msg, PLAIN, mark=False) if structured else ' '.join(str(a) for a in args)
    _record(msg)
    frame = _users_frame()
    warnings.warn_explicit(category(text, msg), category, frame.f_code.co_filename,
                           frame.f_lineno, module=frame.f_globals.get('__name__'),
                           registry=frame.f_globals.setdefault('__warningregistry__', {}))


def error(*args, context=(), items=(), hint='', note='', exc=None):
    """Report a failure the run survives (the arguments as for :func:`warning`).
    A failure that stops the run raises instead, with :func:`error_text`."""
    if not args:
        return
    msg, _ = _build('error', args, context, items, hint, note, exc)
    _record(msg)
    show(msg, sys.stderr)


def info(*args, context=(), items=(), hint='', note=''):
    """A line of information: shown in verbose mode, and always in the log."""
    _say('info', args, context, items, hint, note, _verbose)


def notice(*args, context=(), items=(), hint='', note=''):
    """A line of information shown whatever the verbosity: an answer taken, a
    step left out on purpose. (A reopened project replays its steps without them.)"""
    _say('info', args, context, items, hint, note, not _hushed)


_hushed = False         # steps are being replayed: see progress.quiet


def _say(level, args, context, items, hint, note, shown):
    if not args:
        return
    msg, structured = _build(level, args, context, items, hint, note, None)
    if structured:
        _record(msg)
    else:                                      # one line of text, as it is given
        text = ' '.join(str(a) for a in args)
        logger.log(_LOG_LEVELS[level], '%s', text.replace('`', ''))
        if shown and _live is not None and '\n' not in text:
            _live.detail(text)                 # it goes under the run that says it
            return
    if shown:
        show(msg, sys.stdout)


def debug(*args):
    """A detail for the log only."""
    logger.debug('%s', ' '.join(str(a) for a in args))


def echo(*values, sep=' ', end='\n'):
    """``print()`` for text the user asked for (a table, a log): it goes above the live
    progress line and never fails on a character the stream cannot encode."""
    write(sep.join(str(v) for v in values) + end)


def error_text(headline, context=(), items=(), hint='', note='', exc=None):
    """The text of an exception, laid out like any message but plain and without
    a mark: the exception's type already says what it is."""
    return render(message('error', headline, context, items, hint, note, exc), PLAIN,
                  mark=False)


# ─── Log files ────────────────────────────────────────────────────────────────

class _LogLine(logging.Formatter):
    """One entry of a log file: when, what kind, and the text, whose further lines
    stay under the first."""

    _KINDS = {logging.DEBUG: 'detail', logging.INFO: 'info', logging.WARNING: 'warning',
              logging.ERROR: 'error', MILESTONE: 'done'}

    def format(self, record):
        kind = getattr(record, 'kind', None) or self._KINDS.get(record.levelno,
                                                                record.levelname.lower())
        text = record.getMessage().replace('\n\n', '\n')
        return f"{self.formatTime(record, '%Y-%m-%d %H:%M:%S')} {kind:<7} {text}"


_log_files = []               # the handlers of the log files that are open


def start_file_log(log_path):
    """Write everything said from here on to *log_path* too, whatever is shown.
    Returns the handler, for :func:`stop_file_log`."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(str(log_path), mode='w', encoding='utf-8')
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(_LogLine())
    logger.addHandler(handler)
    _log_files.append(handler)
    return handler


def stop_file_log(handler):
    """Close the log file of *handler*, which :func:`start_file_log` returned."""
    if handler in _log_files:
        _log_files.remove(handler)
    logger.removeHandler(handler)
    handler.close()


@contextmanager
def logged(log_path=None, talk=None):
    """Write what the block says to the file *log_path* too (None: no file), with
    verbose mode turned on or off by *talk* (None: as it is). For one solve."""
    handler = start_file_log(log_path) if log_path is not None else None
    try:
        with verbose(talk):
            yield
    finally:
        if handler is not None:
            stop_file_log(handler)


def close_all_file_logs():
    """Close every open log file. Windows keeps an open file locked, so a project
    folder with one open cannot be deleted."""
    for handler in list(_log_files):
        try:
            stop_file_log(handler)
        except (OSError, ValueError):
            pass


def read_log(log_path):
    """The text of the log file *log_path*; a sentence that says so when there is none."""
    log_path = Path(log_path)
    if log_path.exists():
        return log_path.read_text(encoding='utf-8')
    return f'No log file found at: {log_path}'


# ─── Views of objects ─────────────────────────────────────────────────────────

class Shown:
    """Text IPython shows as it is: a notebook draws its ANSI colours."""

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text

    def _repr_pretty_(self, p, cycle):
        p.text(self.text)


_CHAINABLE = set()      # names of the methods marked with chainable


def chainable(method):
    """Mark *method*, which returns an object so that calls chain
    (``proj.fds.fom.reduce(tol=1e-6)``, ``proj.import_geometry(path)``).
    When the last line of a notebook cell calls it, the object it returns is not
    shown as the cell's result: the call's own output already says what it did.
    The method itself is left as it is, so a warning it raises still names the
    line that called it."""
    _CHAINABLE.add(method.__name__)
    return method


def _returned_by_chainable():
    """Whether IPython is showing the result of a cell whose last line calls a
    chainable method. False for ``display(x)``, wherever it is called."""
    frame = sys._getframe(1)
    while frame is not None and not frame.f_code.co_filename.endswith('displayhook.py'):
        frame = frame.f_back
    if frame is None:
        return False
    try:
        source = sys.modules['IPython'].get_ipython().user_ns['_ih'][-1]
        last = ast.parse(source).body[-1]
    except (AttributeError, KeyError, IndexError, TypeError, SyntaxError, ValueError):
        return False
    call = last.value if isinstance(last, ast.Expr) else None
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr in _CHAINABLE)


class Viewable:
    """An object that shows itself as a view: ``_view_message()`` returns a
    :class:`Message` with level None. A notebook or IPython shows it, and
    ``str()`` (and so ``print()``) gives it laid out for standard output: in
    colour on a terminal or in a notebook, plain into a file or a pipe.
    ``repr()`` stays the class's own, and so does an object inside a list or a
    dict that IPython shows. A view that cannot be built falls back to
    ``repr()``: showing an object must never raise."""

    def _view_message(self):
        raise NotImplementedError

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # IPython takes the first class that defines _repr_pretty_ or __repr__, so
        # a subclass with a __repr__ (its own, or that of dict or list) would hide
        # the view unless it holds _repr_pretty_ itself.
        if '_repr_pretty_' not in cls.__dict__:
            cls._repr_pretty_ = cls._repr_pretty_

    def _ipython_display_(self):
        # Returning shows nothing; NotImplementedError hands over to _repr_pretty_.
        if not _returned_by_chainable():
            raise NotImplementedError

    def _repr_pretty_(self, p, cycle):
        if cycle or len(getattr(p, 'stack', ())) > 1:
            p.text(repr(self))           # inside a container: one line each
            return
        p.text(str(self))

    def __str__(self):
        try:
            return render(self._view_message(), medium_for(sys.stdout))
        except Exception:                # a broken view still shows the object
            return repr(self)
