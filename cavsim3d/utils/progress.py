"""A live line that shows a run is going: what runs, its stage, how long it took.

::

    ● Frequency domain cavity · assembling · 12 s

The mark pulses and a shimmer runs over the title while the run goes on. A run
that counts its steps shows the count, a bar and the time left::

    ● Frequency domain cavity · sweep 12/40 ━━━━━─────────── · 1 m 05 s · about 2 min left

When the run ends, the line gives way to its summary, which stays::

    ● Frequency domain cavity · 40 frequencies · 2 port modes · 86,004 unknowns · 3 m 20 s

Runs nest (a solve runs a sweep per part, and solves the parts of a chain). Only the
outermost draws the live line; the inner ones show in it as its stage. An inner run
directly inside the outermost leaves a line of its own when it ends, above the live
line, and that line stays too::

      ● port modes · port1 TE10 · port2 TE10 · 0.2 s
      ● sweep · 40 frequencies, 1 to 2 GHz · 3 m 12 s
    ● Frequency domain cavity · 40 frequencies · 2 port modes · 86,004 unknowns · 3 m 20 s

In verbose mode (``cavsim3d.set_verbose()``, or ``verbose=True`` of a solve) every
inner run, at any depth, leaves its line, and so does every stage, with the time it
took. Nothing that is printed is taken away when the run ends.

In a terminal the live line is redrawn in place, and text printed meanwhile goes
above it. In a notebook the run is one output, updated in place. Into a file or
a pipe nothing live is drawn: the lines are printed as the steps end.
``cavsim3d.set_output(progress=False)`` turns it all off. The log
(:data:`cavsim3d.utils.printing.logger`) gets every run and every stage either way.

Code that runs something long wraps it in :func:`progress` and reports its
stages with :meth:`Progress.stage`, or with the module function :func:`stage`
from deeper code, which does nothing when no run is showing. A stage that repeats
one step many times loops over :func:`each`, which counts them.
"""
from __future__ import annotations

import atexit
import contextvars
import logging
import multiprocessing
import re
import sys
import threading
import time
from contextlib import contextmanager

from cavsim3d.utils import printing

# The mark pulses like a heartbeat (WGL4 characters, in every console font);
# ASCII streams get the classic spinner.
_PULSE = ('·', '•', '●', '●', '•', '·')
_SPIN = ('-', '\\', '|', '/')
_TERMINAL_TICK = 0.12          # s between redraws in a terminal
_NOTEBOOK_TICK = 0.2           # s between updates of a notebook output
_BAR = 16                      # cells of the bar of a counted run
_NOTEBOOK_LINES = 100          # finished lines a notebook output shows while it runs
_ANSI = re.compile(r'\x1b\[[0-9;]*m')

_stack = []                    # the runs that show, outermost first
_cursor_hidden = False


class _Thread(threading.local):
    """The runs going on in this thread, outermost first, whether they show or not."""

    def __init__(self):
        self.runs = []


_thread = _Thread()


class Progress:
    """One run that is going on: its *title* (``'Frequency domain'``), its *subject*
    (a project's name), and, if it counts its steps, their *total*."""

    shown = True

    def __init__(self, title, subject='', total=None):
        self.title = str(title)
        self.subject = str(subject or '')
        self.total = total
        self.count = 0
        self.head_start = 0             # steps that were done before the run began
        self.stage_text = ''
        self.stage_outcome = ''
        self.summary_parts = ()
        self.start = time.perf_counter()
        self.stage_start = self.start
        self.count_start = self.start
        self.failed = False
        self.interrupted = False
        self.reason = ''
        # Set by progress(): the run around it, how deep its line goes, whether it only
        # repeats that run (same title and subject), and, if it shows, the live line.
        self.parent = None
        self.depth = 0
        self.transparent = False
        self.line = None

    def stage(self, text):
        """Say what the run is doing now (``'solving'``). In verbose mode the stage
        it ends leaves a line, with the time it took."""
        text = str(text or '')
        if text == self.stage_text:
            return
        self._end_stage()
        self.stage_text = text
        self.stage_start = time.perf_counter()

    def outcome(self, text):
        """What the stage going on came to (``'35 steps, residual 2e-9'``): it goes into
        the line the stage leaves."""
        self.stage_outcome = str(text or '')

    def advance(self, n=1, stage=None):
        """Count *n* more steps done; *stage* says what comes next."""
        self.count += n
        if stage is not None:
            self.stage(stage)

    def expect(self, total, done=0):
        """Count *total* steps from here on, or none when it is None; *done* of them
        are done already (the samples an interrupted sweep left)."""
        self.total, self.count, self.head_start = total, done, done
        self.count_start = time.perf_counter()

    def summary(self, *parts):
        """What the line says when the run ends (``'40 frequencies'``, ``'2 ports'``);
        the time the run took is added."""
        self.summary_parts = tuple(str(p) for p in parts if p not in (None, ''))

    def fail(self, reason=''):
        """Mark the run as failed without raising: its line ends in *reason*
        (``'target not reached'``) instead of a summary."""
        self.failed = True
        self.reason = str(reason or '')
        if self.transparent:            # the run around it is the same run
            self.parent.fail(reason)

    def _end_stage(self):
        if not self.stage_text:
            return
        seconds = time.perf_counter() - self.stage_start
        text = ' · '.join(t for t in (self.stage_text, self.stage_outcome) if t)
        self.stage_outcome = ''
        _log(self.depth + 1, 'stage', text, format_duration(seconds))
        if self.line is not None:
            self.line.stage_ended(self, text, seconds)

    @property
    def elapsed(self):
        return time.perf_counter() - self.start


class _Quiet(Progress):
    """A run that draws nothing: in another thread, or with progress output off."""

    shown = False


def format_duration(seconds):
    """``0.4 s``, ``12 s``, ``2 m 05 s``, ``1 h 02 m``."""
    if seconds < 9.95:
        return f'{seconds:.1f} s'
    if seconds < 59.5:
        return f'{seconds:.0f} s'
    minutes, sec = divmod(int(seconds + 0.5), 60)
    if minutes < 60:
        return f'{minutes} m {sec:02d} s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours} h {minutes:02d} m'


def _time_left(run):
    """``about 20 s left``, once a run has counted a step, and for 2 s."""
    counted_for = time.perf_counter() - run.count_start
    counted = run.count - run.head_start
    if not run.total or counted <= 0 or run.count >= run.total or counted_for < 2:
        return None
    left = counted_for / counted * (run.total - run.count)
    if left < 55:
        return f'about {max(5, 5 * round(left / 5)):.0f} s left'
    if left < 5400:
        return f'about {max(1, round(left / 60)):.0f} min left'
    return f'about {left / 3600:.1f} h left'


def _drawable():
    """Whether a run may show: progress output on, in the main thread."""
    return (printing.progress_enabled() and not printing._hushed
            and threading.current_thread() is threading.main_thread())


_LOG_LEVELS = {'run': logging.INFO, 'stage': logging.DEBUG, 'done': printing.MILESTONE,
               'failed': logging.ERROR}


def _log(depth, kind, *parts):
    """Put a line about a run in the log, indented as deep as the run is."""
    level = _LOG_LEVELS[kind]
    if printing.logger.isEnabledFor(level):
        printing.logger.log(level, '%s', '  ' * depth + ' · '.join(p for p in parts if p),
                            extra={'kind': kind})


def _sep(medium):
    return ' · ' if medium.unicode else ' - '


def _names(run, outer):
    """The title and subject *run* adds to the run *outer* around it: what is the
    same is left out, but never both."""
    title = run.title if run.title != outer.title else ''
    subject = run.subject if run.subject not in ('', outer.subject, outer.stage_text) else ''
    if not title and not subject:
        title = run.title
    return title, subject


def _words(run, outer):
    """What *run* adds to the run *outer* around it on the live line: its title
    and subject where they differ, and its stage."""
    words = []
    if run.title != outer.title:
        words.append(run.title)
    if run.subject and run.subject not in (outer.subject, outer.stage_text):
        words.append(run.subject)
    if run.stage_text:
        words.append(run.stage_text)
    return words


def _stopped(run, where):
    """What a failed run's line says in place of its summary."""
    if run.interrupted:
        return 'interrupted' + (f' during {where}' if where else '')
    if run.reason:
        return run.reason
    return 'stopped' + (f' during {where}' if where else '')


def _caused_by(exc, earlier):
    """Whether *exc* is *earlier*, or was raised while handling it."""
    seen = 0
    while exc is not None and seen < 20:
        if exc is earlier:
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def _in_rows(head, parts, medium, indent=0, timed=True):
    """A line that stays: *head*, then its *parts*, the last of them the time when it is
    *timed*. One too long for *medium* breaks at a separator and goes on under its
    first word, where the time never stands alone."""
    paint = printing.painter(medium)
    sep = paint(printing.GREY, _sep(medium))
    cells = [*parts[:-2], sep.join(parts[-2:])] if timed else list(parts)
    rows = [head]
    for k, cell in enumerate(cells):
        # A row that is not the last needs room for the separator that ends it.
        room = medium.width - (2 if k < len(cells) - 1 else 0)
        if printing._visible(rows[-1] + sep + cell) <= room:
            rows[-1] += sep + cell
        else:
            rows[-1] += paint(printing.GREY, _sep(medium).rstrip())
            rows.append(' ' * (indent + 2) + cell)
    return '\n'.join(rows)


class _Ended:
    """A line a finished step leaves above the live line: an inner run with its
    summary, or (verbose) a stage with the time it took, or a detail."""

    def __init__(self, depth, seconds, title, subject='', parts=(), stopped=None, run=True):
        self.depth = depth
        self.seconds = seconds
        self.title = title
        self.subject = subject
        self.parts = parts
        self.stopped = stopped          # what a failed run's line says, else None
        self.run = run
        self._texts = {}

    @classmethod
    def stage(cls, depth, text, seconds):
        return cls(depth, seconds, text, run=False)

    @classmethod
    def of_run(cls, run, where):
        title, subject = _names(run, run.parent)
        return cls(run.depth, run.elapsed, title, subject, run.summary_parts,
                   _stopped(run, where) if run.failed else None)

    def text(self, medium):
        key = (medium.color, medium.unicode, medium.width)
        if key not in self._texts:
            self._texts[key] = self._compose(medium)
        return self._texts[key]

    def _compose(self, medium):
        paint = printing.painter(medium)
        sep = _sep(medium)
        pad = '  ' * self.depth
        times = [] if self.seconds is None else [format_duration(self.seconds)]
        if not self.run:
            text = self.title if medium.unicode else self.title.replace(' · ', sep)
            return pad + printing.spans(sep.join([text, *times]), printing.GREY, paint)
        level = 'error' if self.stopped is not None else 'done'
        mark = paint(printing._MARK_SGR[level], printing._MARKS[level][0 if medium.unicode else 1])
        outer = '' if self.depth else printing.BOLD          # the line of an outermost run
        head = mark + ' ' + ' '.join(t for t in (
            paint(outer, self.title),
            paint(printing.ACCENT + (outer and f';{outer}'), self.subject) if self.subject
            else '') if t)
        parts = [paint(printing._MARK_SGR['error'], self.stopped)] if self.stopped else []
        parts += [paint(printing.GREY, p) for p in (*self.parts, *times)]
        return _in_rows(pad + head, parts, medium, indent=len(pad), timed=bool(times))


def _truncate(text, width):
    """*text* cut to *width* visible characters, its colour codes kept."""
    out, seen = [], 0
    for piece in re.split(r'(\x1b\[[0-9;]*m)', text):
        if _ANSI.fullmatch(piece):
            out.append(piece)
            continue
        room = width - 1 - seen
        if len(piece) > room:
            out.append(piece[:max(room, 0)] + '…')
            if '\x1b[' in text:
                out.append('\x1b[0m')
            return ''.join(out)
        out.append(piece)
        seen += len(piece)
    return ''.join(out)


class _Line:
    """How the outermost run shows: a line redrawn in a terminal, an output
    updated in a notebook, or (into a file or pipe) only the summary at the end."""

    def __init__(self, root):
        self.root = root
        self.stream = sys.stderr
        self.medium = printing.medium_for(self.stream)
        self.notebook = self.medium.notebook
        # A process started by the user's own script may share the terminal with others.
        self.live = (self.notebook or self.medium.tty) and \
            multiprocessing.parent_process() is None
        self.frame = 0
        self.on_screen = False      # the terminal line is drawn, nothing after it
        self.partial = False        # text without its line end went over it
        self.held = False           # off the screen while the user is asked something
        self.last = None
        self.handle = None
        self.guards = []
        self.stop = threading.Event()
        self.thread = None
        self.ended = []             # lines finished steps left, in the notebook output
        self.pending = None         # a failed inner run's line, until the run around it
        #                             carries on (its own line says it, if it fails too)
        self.failure = None         # (exception, the runs going on when it was raised)

    # ── composing ─────────────────────────────────────────────────────────────

    def compose(self, final=False, medium=None):
        """The line as it shows now, or (*final*) the summary, for *medium*."""
        m = medium or self.medium
        paint = printing.painter(m)
        sep = paint(printing.GREY, _sep(m))
        root = self.root
        if final:
            level = 'error' if root.failed else 'done'
            mark = paint(printing._MARK_SGR[level] + ';1',
                         printing._MARKS[level][0 if m.unicode else 1])
            title = paint(printing.BOLD, root.title)
        else:
            frames = _PULSE if m.unicode else _SPIN
            mark = paint(printing._MARK_SGR['info'] + ';1', frames[self.frame % len(frames)])
            title = self._shimmer(root.title, paint, m)
        head = f'{mark} {title}'
        if root.subject:
            head += ' ' + paint(printing.ACCENT + ';1', root.subject)
        parts = []
        if final:
            if root.failed:
                parts.append(paint(printing._MARK_SGR['error'], _stopped(root, self.where(root))))
            parts.extend(paint(printing.GREY, p) for p in root.summary_parts)
            parts.append(paint(printing.GREY, format_duration(root.elapsed)))
            return _in_rows(head, parts, m)
        # The bar and the time left follow the innermost run that counts. A window
        # too narrow for the line loses the bar first, then the time left.
        counted = _counting(_stack)
        for bar, timed in ((counted, counted), (None, counted), (None, None)):
            parts = self._parts(paint, m, bar, timed)
            line = head + ''.join(sep + p for p in parts)
            if m.notebook or printing._visible(line) <= m.width:
                return line
        return self._fit(head, parts, sep, m)

    def _parts(self, paint, medium, bar, timed):
        """What follows the title on the live line: the count and the stage of each
        run, the innermost last, then the time. *bar* is the run whose count has a
        bar and *timed* the run whose time left shows; either may be None."""
        root = self.root
        parts = []
        if root.total:
            parts.append(self._count(root, paint, medium, bar=root is bar))
        if root.stage_text:
            parts.append(paint(printing.GREY, root.stage_text))
        for child, words in self._children():
            text = paint(printing.GREY, ' '.join(words)) if words else ''
            if child.total:
                count = self._count(child, paint, medium, bar=child is bar)
                text = f'{text} {count}' if text else count
            if text:
                parts.append(text)
        left = _time_left(timed) if timed is not None else None
        tail = format_duration(root.elapsed) + (_sep(medium) + left if left else '')
        return parts + [paint(printing.GREY, tail)]

    def _children(self):
        """The inner runs, each with the words it adds to the run around it."""
        out = []
        outer = self.root
        for child in list(_stack[1:]):
            out.append((child, _words(child, outer)))
            outer = child
        return out

    def where(self, run):
        """What *run* was doing when it failed: the innermost stage of the runs
        going on inside it when the failure was raised."""
        chain = self.failure[1] if self.failure else []
        chain = chain[chain.index(run):] if run in chain else [run]
        texts = [chain[0].stage_text]
        for outer, child in zip(chain, chain[1:]):
            texts.append(' '.join(_words(child, outer)))
        return next((t for t in reversed(texts) if t), '')

    # ── lines finished steps leave ────────────────────────────────────────────

    def failing(self, run, exc):
        """Note the runs going on where a failure began (the innermost run sees it
        first; the runs around it see the same exception go by)."""
        if self.failure is None or not _caused_by(exc, self.failure[0]):
            self.failure = (exc, list(_stack))

    def stage_ended(self, run, text, seconds):
        if printing.is_verbose():
            with printing._write_lock:
                self._keep(_Ended.stage(run.depth + 1, text, seconds))

    def detail(self, text):
        """Leave a line of detail under the innermost run."""
        with printing._write_lock:
            self._keep(_Ended((_stack[-1].depth if _stack else 0) + 1, None, text, run=False))

    def run_ended(self, run, raised):
        """*run* ended: an inner run leaves its line, if it shows (directly inside
        the outermost run, or any in verbose mode)."""
        with printing._write_lock:
            shows = run.depth == 1 or printing.is_verbose()
            if raised:
                # The failure goes on to the run around it. If that run fails too,
                # its own line says where; this line shows only if it carries on.
                if run is self.root:
                    self.pending = None
                elif not run.transparent:
                    self.pending = (_Ended.of_run(run, self.where(run))
                                    if shows and not run.interrupted else None)
                return
            self._flush()
            if run is not self.root and not run.transparent and shows:
                self._keep(_Ended.of_run(run, self.where(run)))

    def _keep(self, item):
        self._flush()
        self._show(item)

    def _flush(self):
        if self.pending is not None:
            item, self.pending = self.pending, None
            self._show(item)

    def _show(self, item):
        """In a notebook the line goes into the run's output, above the live line;
        elsewhere it is printed, which in a terminal puts it above the live line."""
        if self.notebook and self.live:
            self.ended.append(item)
            self.redraw()
            return
        stream = sys.stdout
        if stream is not None:
            printing.write(item.text(printing.medium_for(stream)) + '\n', stream)

    def _block(self, text, final=False):
        """The notebook output: the lines finished steps left, then *text* (the
        live line or the summary). While the run goes on only the latest show."""
        if not self.ended:
            return text
        shown = self.ended if final else self.ended[-_NOTEBOOK_LINES:]
        lines = [item.text(self.medium) for item in shown]
        hidden = len(self.ended) - len(shown)
        if hidden:
            earlier = printing.plural(hidden, 'earlier line')
            lines.insert(0, printing.painter(self.medium)(printing.GREY, f'… {earlier}'))
        return '\n'.join(lines + [text])

    def _shimmer(self, title, paint, medium):
        """The title in bold, a blue band three letters wide running over it."""
        if not medium.color:
            return title
        at = self.frame % (len(title) + 6) - 3
        blue = f'{printing.BOLD};{printing.ACCENT}'
        return ''.join(paint(blue if abs(k - at) <= 1 else printing.BOLD, ch)
                       for k, ch in enumerate(title))

    def _count(self, run, paint, medium, bar=True):
        done = min(run.count, run.total)
        count = paint(printing.NUMBER, f'{done}/{run.total}')
        if not bar:
            return count
        filled = round(_BAR * done / run.total)
        full, empty = ('━', '─') if medium.unicode else ('#', '-')
        return (f'{count} ' + paint(printing._MARK_SGR['info'], full * filled)
                + paint(printing.GREY, empty * (_BAR - filled)))

    def _fit(self, head, parts, sep, medium):
        """The line within the terminal's width (a line that wraps cannot be
        redrawn): the deepest stages go first, the time stays."""
        line = head + ''.join(sep + p for p in parts)
        while len(parts) > 1 and printing._visible(line) > medium.width:
            del parts[-2]
            line = head + ''.join(sep + p for p in parts)
        if printing._visible(line) > medium.width:
            line = _truncate(line, medium.width)
        return line

    # ── drawing ───────────────────────────────────────────────────────────────

    def begin(self):
        global _cursor_hidden
        if not self.live:
            return
        if self.notebook:
            # Deferred: IPython is optional; only a notebook kernel gets here.
            from IPython.display import display
            self.handle = display(printing.Shown(self.compose()), display_id=True)
            tick = _NOTEBOOK_TICK
        else:
            for name in ('stdout', 'stderr'):
                stream = getattr(sys, name)
                if printing._isatty(stream) and not isinstance(stream, _Guard):
                    guard = _Guard(stream, self)
                    setattr(sys, name, guard)
                    self.guards.append((name, guard, stream))
            self._write('\x1b[?25l')
            _cursor_hidden = True
            self.redraw()
            tick = _TERMINAL_TICK
        # The ticker runs in this context, so a notebook update goes to this cell.
        context = contextvars.copy_context()
        self.thread = threading.Thread(target=context.run, args=(self._tick, tick),
                                       name='cavsim3d-progress', daemon=True)
        self.thread.start()

    def _tick(self, tick):
        while not self.stop.wait(tick):
            with printing._write_lock:
                self.frame += 1
                self.redraw()

    def _write(self, text):
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):
            self.live = False

    def clear(self):
        """Take the terminal line away, for text to print in its place."""
        if self.live and self.on_screen and not self.notebook:
            self._write('\r\x1b[2K')
            self.on_screen = False

    def redraw(self):
        if not self.live or self.partial or self.held:
            return
        if not self.notebook:
            self.medium = printing.medium_for(self.stream)      # its width may change
        text = self.compose()
        if self.notebook:
            text = self._block(text)
        if text == self.last and (self.on_screen or self.notebook):
            return
        self.last = text
        if self.notebook:
            try:
                self.handle.update(printing.Shown(text))
            except Exception:       # a frontend that cannot update: stop trying
                self.live = False
            return
        # Auto-wrap off while the line is written: in a window narrower than the
        # line, each redraw would leave a copy of it behind.
        self._write('\r\x1b[2K\x1b[?7l' + printing._printable(text, self.stream)
                    + '\x1b[?7h')
        self.on_screen = True

    def finish(self):
        """Stop drawing and leave the summary in the line's place."""
        global _cursor_hidden
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
        with printing._write_lock:
            for name, guard, stream in self.guards:
                if getattr(sys, name) is guard:
                    setattr(sys, name, stream)
            if self.notebook and self.live:
                try:
                    text = self._block(self.compose(final=True), final=True)
                    self.handle.update(printing.Shown(text))
                    return
                except Exception:
                    pass
            if self.live and not self.notebook:
                if self.partial:
                    self._write('\n')
                self.clear()
                self._write('\x1b[?25h')
                _cursor_hidden = False
            self.live = False
            stream = sys.stderr if self.root.failed else sys.stdout
            if stream is None:
                return
            text = self.compose(final=True, medium=printing.medium_for(stream))
            try:
                stream.write(printing._printable(text, stream) + '\n')
                stream.flush()
            except (OSError, ValueError):
                pass


class _Guard:
    """Standard output or error while the live line shows in a terminal: what is
    written there goes above the line, which is drawn again under it."""

    def __init__(self, stream, line):
        self._stream = stream
        self._line = line

    def write(self, text):
        with printing._write_lock:
            line = self._line
            line.clear()
            written = self._stream.write(text)
            try:
                self._stream.flush()
            except (OSError, ValueError):
                pass
            if text:
                line.partial = not text.endswith('\n')
            line.redraw()
            return written

    def writelines(self, lines):
        for text in lines:
            self.write(text)

    def __getattr__(self, name):
        return getattr(self._stream, name)


@atexit.register
def _show_cursor():
    if _cursor_hidden:
        try:
            sys.__stderr__.write('\x1b[?25h')
            sys.__stderr__.flush()
        except (OSError, ValueError, AttributeError):
            pass


@contextmanager
def progress(title, subject='', *, total=None):
    """Show that *title* (``'Frequency domain'``) runs on *subject* while the block runs.

    Yields a :class:`Progress`: call ``.stage('assembling')`` as the run moves on,
    ``.advance()`` after each of *total* steps, and ``.summary('40 frequencies', ...)``
    for the line left when it ends. Inside another run it shows as that run's
    stage, and when it ends it leaves a line of its own above the live line if
    it runs directly inside the outermost (any run, in verbose mode).
    """
    run = (Progress if _drawable() else _Quiet)(title, subject, total)
    runs = _thread.runs
    outermost = run.shown and not _stack
    parent = _stack[-1] if run.shown and _stack else (runs[-1] if runs else None)
    if parent is not None:
        run.parent = parent
        run.transparent = (run.title, run.subject) == (parent.title, parent.subject)
        run.depth = parent.depth + (0 if run.transparent else 1)
        # what the run around it was doing is over: this run says what goes on now
        while not run.transparent and parent.transparent:
            parent.stage('')
            parent = parent.parent
        if not run.transparent:
            parent.stage('')
    name = f'{run.title} {run.subject}'.strip()
    if not run.transparent:
        _log(run.depth, 'run', name)
    runs.append(run)
    if run.shown:
        run.line = line = _Line(run) if outermost else run.parent.line
        _stack.append(run)
        if outermost:
            printing._set_live(line)
            line.begin()
    raised = False
    try:
        yield run
    except GeneratorExit:
        raise
    except BaseException as exc:
        raised = True
        run.failed = True
        run.interrupted = isinstance(exc, KeyboardInterrupt)
        if run.shown:
            line.failing(run, exc)
        raise
    finally:
        if not run.failed:
            run._end_stage()
        if not run.transparent:
            _log(run.depth, 'failed' if run.failed else 'done', name,
                 _stopped(run, run.stage_text) if run.failed else '',
                 *run.summary_parts, format_duration(run.elapsed))
        if run in runs:
            runs.remove(run)
        if run.shown:
            if run in _stack:
                _stack.remove(run)
            line.run_ended(run, raised)
            if outermost:
                printing._set_live(None)
                line.finish()


@contextmanager
def paused():
    """Take the live line off the screen while the user is asked something (an
    ``input()`` prompt), and draw it again after the answer."""
    line = printing._live
    if line is None:
        yield
        return
    with printing._write_lock:
        line.clear()
        line.held = True
    try:
        yield
    finally:
        with printing._write_lock:
            line.held = False
            line.partial = False         # the answer ended its line
            line.redraw()


@contextmanager
def quiet():
    """Run the block without its lines and notices, for steps that are not news: a
    reopened project replays how it was built. Warnings still show."""
    before, printing._hushed = printing._hushed, True
    try:
        yield
    finally:
        printing._hushed = before


def line(title, subject='', *parts):
    """Leave one line in the style of a run that ended, for something done at once
    (``Project cavity · created in ...``): under the run that is going on, or alone."""
    parts = tuple(str(p) for p in parts if p not in (None, ''))
    runs = _thread.runs
    depth = runs[-1].depth + 1 if runs else 0
    _log(depth, 'done', f'{title} {subject}'.strip(), *parts)
    if not _drawable():
        return
    item = _Ended(depth, None, title, subject, parts)
    if _stack:
        with printing._write_lock:
            if depth == 1 or printing.is_verbose():
                _stack[0].line._keep(item)
    else:
        printing.write(item.text(printing.medium_for(sys.stdout)) + '\n')


def stage(text):
    """Say what the innermost run is doing now; nothing when none is going on."""
    if _thread.runs:
        _thread.runs[-1].stage(text)


def advance(n=1, stage=None):
    """Count *n* more steps done on the innermost run that counts its steps; nothing
    when none does. A loop deep in the code counts this way on the run around it."""
    run = counting()
    if run is not None:
        run.advance(n, stage)


def current():
    """The innermost run going on in this thread, or None."""
    return _thread.runs[-1] if _thread.runs else None


def counting():
    """The innermost run going on in this thread that counts its steps, or None."""
    return _counting(_thread.runs)


def _counting(runs):
    return next((run for run in reversed(runs) if run.total), None)


def each(items):
    """Iterate over *items*, counting them on the innermost run while the loop goes
    on: for a stage that repeats one step (``mode fields 3/8``). It leaves no line of
    its own, and a run that counts its steps already keeps its own count."""
    items = list(items)
    run = current()
    if run is None or run.total:
        yield from items
        return
    run.expect(len(items))
    mine = run.count_start
    try:
        for item in items:
            yield item
            run.advance()
    finally:
        if run.count_start == mine:         # and not the count of a later loop
            run.expect(None)


def track(items, title, subject='', *, label=str, summary=''):
    """Iterate over *items*, counting them on a progress line; each item's
    *label* shows as the stage while it is worked on, and *summary*
    (``'200 frequencies'``) is what the run's line says when it ends."""
    items = list(items)
    with progress(title, subject, total=len(items)) as run:
        run.summary(summary)
        for item in items:
            run.stage(label(item))
            yield item
            run.advance()
