"""What cavsim3d prints: the message layout, the warning hook, the progress line and
the views of its objects."""
import functools
import io
import os
import re
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest

import cavsim3d  # noqa: F401  (pythonocc loads before netgen)
from cavsim3d.utils import printing
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import (GLUE, PLAIN, CavsimWarning, Item, Medium, error, info,
                                     message, render, verbose, warning)
from cavsim3d.utils.views import SweepResults


@pytest.fixture
def plain_output(monkeypatch):
    """Messages as they go into a file: no colour, Unicode marks, 92 columns."""
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.setenv('NO_COLOR', '1')
    previous = printing.set_output(color='auto', unicode='auto', width='auto', progress=True)
    yield
    printing.set_output(**previous)


# --- the layout ---------------------------------------------------------------


def test_a_message_reads_headline_context_items_hint():
    msg = message('warning', 'Something happened', context=('cav', 'run.py:3'),
                  items=[Item('mesh', 15, 'mm', aside='coarse'), Item('order', 2)],
                  hint='Run `cav.eigenmode.run()` again.', note='It may matter.')
    assert render(msg, PLAIN) == (
        '▲ Something happened\n'
        '  cav · run.py:3\n'
        '  It may matter.\n'
        '\n'
        '    mesh   15 mm   coarse\n'
        '    order  2\n'
        '\n'
        '  → Run cav.eigenmode.run() again.')


def test_without_unicode_the_marks_are_ascii():
    msg = message('error', 'Failed', context=('a', 'b'), hint='Fix it.')
    text = render(msg, Medium(unicode=False))
    assert text.startswith('x Failed\n  a - b')
    assert text.endswith('-> Fix it.')


def test_colour_paints_names_numbers_and_secondary_text():
    msg = message('warning', 'Read `cav.eigenmode`', context=('cav',),
                  items=[Item('freq', 1300.5, 'MHz')])
    text = render(msg, Medium(color=True))
    assert '\x1b[93;1m▲' in text                       # the mark
    assert '\x1b[1;94mcav.eigenmode' in text           # a typeable name in the headline
    assert '\x1b[38;5;245mcav' in text                 # secondary text is grey
    assert '\x1b[96m1300.5' in text                    # a number


def test_an_exception_item_names_its_cause():
    try:
        try:
            raise OSError('disk full')
        except OSError as inner:
            raise RuntimeError('save failed') from inner
    except RuntimeError as exc:
        msg = message('error', 'Could not save', exc=exc)
    text = render(msg, PLAIN)
    assert 'RuntimeError  save failed' in text and 'OSError  disk full' in text


def test_a_glued_pair_never_breaks_and_no_row_opens_on_a_separator():
    note = ' · '.join(f'parameter_{k}{GLUE}{k}.25' for k in range(30))
    rows = printing._wrap(note, 2, 60, printing.painter(PLAIN))
    assert all(not row.strip().startswith('·') for row in rows)
    joined = ' '.join(r.strip() for r in rows)
    assert all(f'parameter_{k} {k}.25' in joined for k in range(30))


def test_plain_text_becomes_headline_context_and_note():
    msg = printing._from_text('warning', 'cav: Something failed. Details follow here.')
    assert (msg.headline, msg.context, msg.note) == ('Something failed', ('cav',),
                                                     'Details follow here.')


# --- warnings and errors ------------------------------------------------------


def test_a_warning_is_a_filterable_cavsim_warning_with_its_layout(plain_output):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        warning('Results are stale', context=('cav',), hint='Run it again.')
    (w,) = caught
    assert issubclass(w.category, CavsimWarning)
    assert str(w.message) == 'Results are stale\n  cav\n\n  → Run it again.'
    assert w.message.block.headline == 'Results are stale'
    with warnings.catch_warnings():
        warnings.simplefilter('error', CavsimWarning)
        with pytest.raises(CavsimWarning, match='Results are stale'):
            warning('Results are stale', hint='Run it again.')


def test_a_warning_names_the_users_line_however_deep_it_is_given(plain_output):
    """That is the line to change: not one of cavsim3d's, nor of a library in between."""
    from cavsim3d.geometry.primitives import RectangularWaveguide
    box = RectangularWaveguide(a=0.1, L=0.06, maxh=0.06)
    through_a_library = functools.singledispatch(lambda pattern: box.set_local_mesh_refinement(
        pattern, 0.01))

    def lines_below(call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            call()
        (w,) = caught
        assert os.path.samefile(w.filename, __file__)
        return w.lineno - call.__code__.co_firstlineno

    assert lines_below(lambda: box.set_local_mesh_refinement('no such face', 0.01)) == 0
    through_a_library.register(int, lambda n: None)
    with pytest.warns(CavsimWarning, match='No face or solid is named'):
        through_a_library('no such face')


def test_a_warning_from_a_thread_of_its_own_names_no_line_of_the_user(plain_output):
    """A worker thread's stack holds no line of the user's."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        worker = threading.Thread(target=warning, args=('From a worker',))
        worker.start()
        worker.join()
    (w,) = caught
    assert str(w.message) == 'From a worker'
    assert printing._location(w.filename, w.lineno) is None


def test_the_hook_lays_out_cavsim_warnings_and_leaves_others_alone(plain_output, monkeypatch):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        warning('Laid out', context=('cav',))
    out = io.StringIO()
    printing._showwarning(caught[0].message, CavsimWarning, __file__, 1, file=out)
    assert out.getvalue().startswith('▲ Laid out\n  cav')
    # Any other warning goes to the handler that was there before, untouched.
    passed = []
    monkeypatch.setattr(printing, '_previous_showwarning',
                        lambda *args: passed.append(args))
    plain = UserWarning('plain')
    printing._showwarning(plain, UserWarning, __file__, 7, file=io.StringIO())
    assert passed and passed[0][0] is plain and passed[0][1] is UserWarning


def test_errors_go_to_stderr(capsys, plain_output):
    error('The sweep failed', context=('cav',), hint='Start again.')
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err.startswith('■ The sweep failed\n  cav')


def test_info_shows_only_in_verbose_mode(capsys, plain_output):
    info('A step starts')
    assert capsys.readouterr().out == ''
    with verbose(True):
        info('A step starts')
    assert capsys.readouterr().out.startswith('● A step starts')


# --- the progress line --------------------------------------------------------


def _lines(text):
    """Printed lines with their times taken out, which change from run to run."""
    return [re.sub(r' · \d+\.\d s$', '', line) for line in text.splitlines()]


def _tune():
    """A tune as cavsim3d runs one: the solver's run around the process's own (the
    same title and subject), a run per stage, a run per secant step."""
    with live.progress('Tune', 'tesla') as root:
        with live.progress('Tune', 'tesla'):
            with live.progress('mid-cell', 'Req_m') as stage:
                for k in range(2):
                    with live.progress(f'step {k}', f'Req_m {100 + k}') as step:
                        live.stage('meshing')
                        live.stage('solving')
                        step.summary(f'{1299 + k:.2f} MHz')
                stage.summary('103.378', '1300.00 MHz', '2 steps')
        root.summary('Req_m 103.378', '1300.00 MHz')


def test_in_a_pipe_a_run_leaves_its_summary(capsys, plain_output):
    with live.progress('Eigenmode', 'cav') as run:
        live.stage('solving')
        run.summary('1300.00 MHz', 'R/Q 100.0 Ohm')
    out = capsys.readouterr().out
    assert re.fullmatch(r'● Eigenmode cav · 1300\.00 MHz · R/Q 100\.0 Ohm · \d+\.\d s\n', out)


def test_a_long_summary_goes_on_under_its_first_word(capsys, plain_output):
    printing.set_output(width=60)
    with live.progress('Study', 'all') as outer:
        with live.progress('Eigenmode', 'tesla') as run:
            run.summary('1293.76 MHz', 'R/Q 231.0 Ohm', 'ff 100.0 %', 'monopole + dipole')
        outer.summary('1 cavity')
    rows = capsys.readouterr().out.splitlines()
    assert rows == ['  ● Eigenmode tesla · 1293.76 MHz · R/Q 231.0 Ohm ·',
                    '    ff 100.0 % · monopole + dipole · 0.0 s',
                    '● Study all · 1 cavity · 0.0 s']


@pytest.mark.parametrize('width', range(30, 100, 5))
def test_no_row_of_a_summary_is_wider_than_the_window(width):
    parts = ['1293.76 MHz', 'R/Q 231.0 Ohm', 'ff 100.0 %', 'monopole + dipole', '12 s']
    text = live._in_rows('● Eigenmode tesla', parts, Medium(width=width))
    rows = text.split('\n')
    assert all(len(row) <= width for row in rows)
    assert not any(row.strip() == '12 s' for row in rows)           # the time has company
    assert ' '.join(text.split()) == ' · '.join(['● Eigenmode tesla', *parts])


def test_a_run_inside_another_leaves_its_line_above_the_summary(capsys, plain_output):
    with live.progress('Study', 'all', total=2) as outer:
        for name in ('a', 'b'):
            with live.progress('Eigenmode', name) as run:
                live.stage('solving')
                run.summary(f'{name} done')
            live.advance()
        assert outer.count == 2
        outer.summary('2 cavities')
    assert _lines(capsys.readouterr().out) == ['  ● Eigenmode a · a done',
                                               '  ● Eigenmode b · b done',
                                               '● Study all · 2 cavities']


def test_deeper_runs_and_stages_leave_lines_in_verbose_mode(capsys, plain_output):
    _tune()
    # The run that repeats the one around it leaves no line; nor do the steps,
    # one level deeper, nor any stage.
    assert _lines(capsys.readouterr().out) == [
        '  ● mid-cell Req_m · 103.378 · 1300.00 MHz · 2 steps',
        '● Tune tesla · Req_m 103.378 · 1300.00 MHz']
    with verbose(True):
        _tune()
    assert _lines(capsys.readouterr().out) == [
        '      meshing',
        '      solving',
        '    ● step 0 Req_m 100 · 1299.00 MHz',
        '      meshing',
        '      solving',
        '    ● step 1 Req_m 101 · 1300.00 MHz',
        '  ● mid-cell Req_m · 103.378 · 1300.00 MHz · 2 steps',
        '● Tune tesla · Req_m 103.378 · 1300.00 MHz']


def test_a_failed_run_says_where_it_stopped(capsys, plain_output):
    with pytest.raises(ValueError):
        with live.progress('Tune', 'cav'):
            live.stage('mid-cell, Req')
            raise ValueError('no convergence')
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err.startswith('■ Tune cav') and 'stopped during mid-cell, Req' in captured.err


def test_a_failure_that_goes_on_leaves_one_line_naming_where_it_began(capsys, plain_output):
    with pytest.raises(ValueError):
        with live.progress('Tune', 'cav'):
            with live.progress('mid-cell', 'Req_m'):
                with live.progress('step 3', 'Req_m 103.4'):
                    live.stage('solving')
                    raise ValueError('singular matrix')
    captured = capsys.readouterr()
    assert captured.out == ''
    assert _lines(captured.err) == ['■ Tune cav · stopped during step 3 Req_m 103.4 solving']


def test_a_failure_caught_inside_leaves_its_line(capsys, plain_output):
    with live.progress('Study', 'all') as outer:
        for name in ('a', 'b'):
            try:
                with live.progress('Eigenmode', name):
                    live.stage('solving')
                    if name == 'a':
                        raise RuntimeError('mesh failed')
            except RuntimeError:
                pass
        outer.summary('2 cavities')
    with live.progress('Tune', 'cav'):
        with live.progress('mid-cell', 'Req_m') as stage:
            stage.fail('target not reachable')
    assert _lines(capsys.readouterr().out) == [
        '  ■ Eigenmode a · stopped during solving',
        '  ● Eigenmode b',
        '● Study all · 2 cavities',
        '  ■ mid-cell Req_m · target not reachable',
        '● Tune cav']


def test_a_run_that_repeats_the_one_around_it_passes_its_failure_on(capsys, plain_output):
    with live.progress('Tune', 'cav'):
        with live.progress('Tune', 'cav') as same:
            same.fail('no tuned design')
    captured = capsys.readouterr()
    assert (_lines(captured.err), captured.out) == (['■ Tune cav · no tuned design'], '')


def test_a_notebook_output_keeps_the_lines_and_shows_the_latest_while_it_runs(plain_output):
    line = live._Line(live.Progress('Study', 'all'))
    line.medium = PLAIN
    line.ended = [live._Ended(1, 1.0, 'Eigenmode', f'cav_{k}', ('1300.00 MHz',))
                  for k in range(live._NOTEBOOK_LINES + 5)]
    final = line._block('● Study all · 2 s', final=True).splitlines()
    assert final[0] == '  ● Eigenmode cav_0 · 1300.00 MHz · 1.0 s'
    assert final[-1] == '● Study all · 2 s' and len(final) == live._NOTEBOOK_LINES + 6
    running = line._block('● Study all · 1 s').splitlines()
    assert running[0] == '… 5 earlier lines' and len(running) == live._NOTEBOOK_LINES + 2


def test_track_counts_its_items(capsys, plain_output):
    seen = [f for f in live.track([1.0, 2.0, 3.0], 'sweep', 'm=0', label=lambda f: f'{f} MHz')]
    assert seen == [1.0, 2.0, 3.0]
    assert capsys.readouterr().out.startswith('● sweep m=0')


def test_a_loop_counts_on_the_run_around_it(plain_output):
    with live.progress('Study', 'all', total=2) as outer:
        with live.progress('Eigenmode', 'tesla') as run:
            seen = []
            for _ in live.each('abc'):
                seen.append((run.count, run.total, live.counting() is run))
            assert seen == [(0, 3, True), (1, 3, True), (2, 3, True)]
            assert run.total is None
            for _ in live.each('abc'):
                break
            assert run.total is None
        for _ in live.each('abc'):                  # a run with a count keeps it
            assert (outer.count, outer.total) == (0, 2)
    assert list(live.each('abc')) == ['a', 'b', 'c']              # and without any run


@pytest.mark.parametrize('width, tail', [
    (73, ' · solving 1/4 ━━━━──────────── · 40 s · about 30 s left'),
    (72, ' · solving 1/4 · 40 s · about 30 s left'),
    (55, ' · solving 1/4 · 40 s'),
    (37, ' · 40 s')])
def test_a_narrow_window_keeps_what_says_most(plain_output, width, tail):
    """The bar goes first, then the time left; the stage used to go before either."""
    # As cavsim3d runs it: the solver's run around the process's own, named alike.
    with live.progress('Eigenmode', 'tesla') as root, live.progress('Eigenmode', 'tesla') as run:
        run.stage('solving')
        run.expect(4)
        run.advance()
        root.start -= 40
        run.count_start -= 10
        line = root.line.compose(medium=Medium(width=width))
    assert line == '· Eigenmode tesla' + tail
    assert len(line) <= width


def test_without_progress_nothing_is_drawn(capsys, plain_output):
    printing.set_output(progress=False)
    with live.progress('Eigenmode', 'cav') as run:
        run.summary('done')
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('seconds, text', [(0.42, '0.4 s'), (12.2, '12 s'),
                                           (125, '2 m 05 s'), (3720, '1 h 02 m')])
def test_durations_read_at_a_glance(seconds, text):
    assert live.format_duration(seconds) == text


def test_quiet_hides_lines_and_notices_but_not_warnings(capsys, plain_output):
    with live.quiet():
        live.line('Part', 'cell')
        printing.notice('A step was left out')
        with live.progress('Mesh', 'cell'):
            pass
        with pytest.warns(CavsimWarning, match='Careful'):
            warning('Careful')
    assert capsys.readouterr().out == ''
    live.line('Part', 'cell', '30 elements')
    assert capsys.readouterr().out == '● Part cell · 30 elements\n'


# --- views ----------------------------------------------------------------------

def test_the_results_of_a_solve_show_as_a_table_and_stay_a_dict(plain_output):
    f = np.linspace(1e9, 2e9, 5)
    results = SweepResults({'frequencies': f, 'Z': np.zeros((5, 2, 2)), 'S': None})
    results._label('Sweep results', ('guide',))
    assert str(results) == ('Sweep results  guide\n'
                            '  frequencies  5 frequencies, 1 to 2 GHz\n'
                            '  Z            5 × 2 × 2\n'
                            '  S            none')
    assert isinstance(results, dict) and results['frequencies'] is f


CFG = dict(fmin=1.8, fmax=2.4, nsamples=3, order=1, nportmodes=1)


@pytest.fixture(scope='module')
def guide(tmp_path_factory):
    """A solved, reduced single part."""
    from cavsim3d import EMProject
    p = EMProject('guide', base_dir=tmp_path_factory.mktemp('guide'))
    p.create_primitive('rwg', name='box', a=0.1, L=0.06667, maxh=0.06)
    p.fds.solve(**CFG)
    p.fds.fom.reduce(tol=1e-6).solve(1.8, 2.4, 5)
    return p


@pytest.fixture(scope='module')
def chain(tmp_path_factory):
    """Two glued parts, solved, reduced, joined, and reduced again."""
    from cavsim3d import EMProject
    p = EMProject('chain', base_dir=tmp_path_factory.mktemp('chain'))
    for name in ('left', 'right'):
        p.create_primitive('rwg', name=name, a=0.1, L=0.05, maxh=0.06)
    p.generate_mesh(maxh=0.06)
    p.fds.solve(**CFG)
    joined = p.fds.foms.reduce(tol=1e-6).concatenate()
    joined.solve(1.8, 2.4, 5)
    p.further = joined.reduce(tol=1e-8)
    return p


@pytest.fixture(scope='module')
def repeated(tmp_path_factory):
    """One part used twice, solved on its own, reduced and joined."""
    from cavsim3d import EMProject
    p = EMProject('repeated', base_dir=tmp_path_factory.mktemp('repeated'))
    p.create_primitive('rwg', name='cell', n=2, a=0.1, L=0.05, maxh=0.06)
    p.fds.solve(**CFG)
    p.fds.foms.reduce(tol=1e-6).concatenate().solve(1.8, 2.4, 5)
    return p


OBJECTS = [
    ('guide', 'p', 'Project  guide'), ('guide', 'p.geometry', 'RectangularWaveguide'),
    ('guide', 'p.fds', 'Frequency-domain solver  guide'),
    ('guide', 'p.fds.fom', 'Full-order results  guide'),
    ('guide', 'p.fds.fom.rom', 'Reduced model  guide'),
    ('chain', 'p', 'Project  chain'), ('chain', 'p.geometry', 'Assembly'),
    ('chain', 'p.fds', 'Frequency-domain solver  chain'),
    ('chain', 'p.fds.foms', 'Full-order results of each domain  chain'),
    ('chain', 'p.fds.foms[0]', 'Full-order results  chain'),
    ('chain', 'p.fds.foms.roms', 'Reduced models of each domain  chain'),
    ('chain', 'p.fds.foms.roms.concat', 'Joined model  chain'),
    ('chain', 'p.further', 'Joined model, reduced further  chain'),
    ('repeated', 'p.fds', 'Frequency-domain solver  repeated'),
    ('repeated', 'p.fds.foms', 'Full-order results of each part  repeated'),
    ('repeated', 'p.fds.foms.roms', 'Reduced models of each part  repeated'),
    ('repeated', 'p.fds.foms.roms.concat', 'Joined model  repeated'),
]


@pytest.mark.parametrize('model, code, title', OBJECTS)
def test_an_object_shows_what_it_holds_and_names_only_what_it_has(request, plain_output, model,
                                                                  code, title):
    obj = eval(code, {'p': request.getfixturevalue(model)})
    text = obj._view_message()                    # str() would hide an error behind repr()
    assert str(obj).startswith(title)
    names = re.findall(r'`([A-Za-z_]\w*)(?=[(`])', ' '.join(
        i.note for i in text.items if i.note.startswith('`')))
    assert names
    for name in names:
        assert hasattr(type(obj), name) or hasattr(obj, name), f'{code}.{name}'


@pytest.mark.parametrize('model', ['guide', 'chain', 'repeated'])
def test_a_reopened_project_says_one_line_and_shows_its_results(request, capsys, plain_output,
                                                                model):
    from cavsim3d import EMProject
    p = request.getfixturevalue(model)
    capsys.readouterr()
    q = EMProject(p.name, base_dir=p.base_dir)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith(f'● Project {model} · reopened · ')
    assert 'solved' in lines[0]
    assert 'none yet' not in str(q.fds)
    if model != 'guide':
        concat = q.fds.foms.roms.concat
        concat._view_message()
        assert str(concat).startswith(f'Joined model  {model}')


def test_before_a_solve_a_read_names_the_call_to_run(tmp_path, plain_output):
    from cavsim3d import EMProject
    p = EMProject('empty', base_dir=tmp_path)
    with pytest.raises(RuntimeError, match=r'proj\.import_geometry\(path\)'):
        p.fds
    assert 'none yet' in str(p)
    p.create_primitive('rwg', name='box', a=0.1, L=0.06667, maxh=0.06)
    with pytest.raises(RuntimeError, match=r'Run proj\.fds\.solve\('):
        p.fds.fom
    with pytest.raises(ValueError, match=r'Run proj\.fds\.solve\('):
        p.fds.plot_s_parameters()


def test_a_further_reduced_model_solves_its_own_sweep(chain, capsys, plain_output):
    """It once took the sweep saved for the model it was reduced from."""
    chain.further.solve(1.8, 2.4, 5)
    assert 'stored results' not in capsys.readouterr().out
    np.testing.assert_allclose(chain.further._Z_matrix, chain.fds.foms.roms.concat._Z_matrix,
                               rtol=1e-6)


# --- what a notebook cell shows -----------------------------------------------

_CELLS = r"""
import sys
from IPython.core.interactiveshell import InteractiveShell

shell = InteractiveShell.instance()
shell.run_cell('''
import sys, tempfile
import cavsim3d
from cavsim3d.utils.views import SweepResults
proj = cavsim3d.EMProject('cells', base_dir=tempfile.mkdtemp(dir='.'))
results = SweepResults(Z=1.0)
''', store_history=True).raise_error()
for name, code in {
        'project': 'proj',
        'chained': "proj.create_primitive('rwg', name='box', a=0.1, L=0.06667, maxh=0.06)",
        'chained, then named': "g = proj.geometry\ng",
        'solver': 'proj.fds',
        'inside a list': '[proj.fds]',
        'results': 'results',
        'warned': "sys.stderr = sys.stdout\ng.set_local_mesh_refinement('nothing', 0.1);",
        'run again': "g.set_local_mesh_refinement('nothing', 0.1);",
        'and again': "g.set_local_mesh_refinement('nothing', 0.1);",
}.items():
    print(f'<<{name}>>')
    shell.run_cell(code, store_history=True).raise_error()
print('<<end>>')
"""


@pytest.fixture(scope='module')
def cells(tmp_path_factory):
    """What IPython shows for each cell, in a session of its own."""
    pytest.importorskip('IPython')
    folder = tmp_path_factory.mktemp('cells')
    script = folder / 'cells.py'
    script.write_text(_CELLS, encoding='utf-8')
    env = {**os.environ, 'IPYTHONDIR': str(folder), 'NO_COLOR': '1', 'PYTHONIOENCODING': 'utf-8',
           'PYTHONPATH': os.pathsep.join(p for p in sys.path if p)}
    run = subprocess.run([sys.executable, str(script)], capture_output=True, cwd=folder,
                         env=env, timeout=300)
    out = run.stdout.decode('utf-8').replace('\r\n', '\n')
    assert '<<end>>' in out, out + run.stderr.decode('utf-8', 'replace')
    parts = re.split(r'<<(.+?)>>\n', out)
    # the shell writes its bare prompt also for a result that shows nothing
    return {name: re.sub(r'^Out\[\d+\]:[ ]*\n?', '', text, flags=re.M).strip()
            for name, text in zip(parts[1::2], parts[2::2])}


@pytest.mark.parametrize('name, start', [
    ('project', 'Project  cells'), ('chained, then named', 'RectangularWaveguide'),
    ('solver', 'Frequency-domain solver  cells'), ('results', 'Sweep results')])
def test_an_object_at_the_end_of_a_cell_shows_its_view(cells, name, start):
    """IPython takes the first class with a __repr__, so a short repr, and that of
    dict, would hide the views."""
    assert start in cells[name]


def test_a_chained_call_at_the_end_of_a_cell_shows_no_result(cells):
    assert re.fullmatch(r'● Part box · RectangularWaveguide · \d+ elements', cells['chained'])


def test_a_cell_run_again_warns_again(cells):
    """Python shows a warning once per place, so the place is the user's line."""
    for name in ('warned', 'run again', 'and again'):
        assert cells[name].startswith("▲ No face or solid is named 'nothing'"), name


def test_objects_inside_a_list_show_short(cells):
    assert cells['inside a list'].startswith('[<')


# --- terminals ------------------------------------------------------------------

_IN_A_WINDOW = """
import cavsim3d
from cavsim3d.utils import progress as live
from cavsim3d.utils.printing import medium_for, warning
import sys
print('width', medium_for(sys.stdout).width, 'tty', medium_for(sys.stdout).tty)
warning('Careful', context='cav')
with live.progress('Eigenmode', 'demo') as run:
    run.stage('solving')
    run.summary('1300.00 MHz')
"""


@pytest.mark.skipif(os.name != 'nt', reason='Git Bash is a Windows program')
@pytest.mark.parametrize('name, window', [('msys-1888ae32e00d56aa-pty3-to-master-nat', True),
                                          ('msys-1888ae32e00d56aa-pipe-0x12', False)])
def test_a_git_bash_window_counts_as_a_terminal(tmp_path, name, window):
    """Python sees a pipe in a Git Bash window (``MSYS=disable_pcon``, the
    installer's default), so it showed there in ASCII, without colour or a
    progress line. Only the pipe's name says what it is."""
    import _winapi
    import msvcrt
    import threading
    path = rf'\\.\pipe\{name}-{os.getpid()}'
    # inbound, one instance, default buffers: the reading end is ours
    server = _winapi.CreateNamedPipe(path, 0x1, 0, 1, 0, 65536, 0, 0)
    client = open(path, 'wb', buffering=0)
    env = {k: v for k, v in os.environ.items()
           if k not in ('NO_COLOR', 'FORCE_COLOR', 'PYTHONIOENCODING', 'PYTHONUTF8', 'COLUMNS')}
    env['PYTHONPATH'] = os.pathsep.join(p for p in sys.path if p)
    received = []

    def read():
        with open(msvcrt.open_osfhandle(server, os.O_RDONLY), 'rb', buffering=0) as end:
            try:
                while chunk := end.read(65536):
                    received.append(chunk)
            except OSError:                      # the writing end closed
                pass

    reader = threading.Thread(target=read)
    reader.start()
    try:
        child = subprocess.run([sys.executable, '-c', _IN_A_WINDOW], stdout=client,
                               stderr=client, cwd=tmp_path, env=env, timeout=300)
    finally:
        client.close()
        reader.join(timeout=30)
    data = b''.join(received)
    assert child.returncode == 0, data
    if window:
        text = data.decode('utf-8')              # what the window reads
        assert 'width 79 tty True' in text       # it opens at 80 columns
        assert '\x1b[93;1m▲' in text and '●' in text
        assert '\x1b[?25l' in text and '\x1b[?25h' in text      # the live line showed
    else:
        assert b'\x1b' not in data and b'tty False' in data
        assert b'* Eigenmode demo - 1300.00 MHz' in data


class _Terminal(io.StringIO):
    encoding = 'utf-8'

    def isatty(self):
        return True


def test_the_live_line_never_wraps(monkeypatch, plain_output):
    """In a window narrower than the line, each redraw left a copy of it behind."""
    screen = _Terminal()
    monkeypatch.setattr(sys, 'stderr', screen)
    monkeypatch.setattr(sys, 'stdout', screen)
    with live.progress('Eigenmode', 'demo') as run:
        run.stage('solving')
        run.line.redraw()                        # as its timer does
    drawn = [part for part in screen.getvalue().split('\r\x1b[2K') if 'solving' in part]
    assert drawn and all(part.startswith('\x1b[?7l') and part.endswith('\x1b[?7h')
                         for part in drawn)


def test_the_live_line_follows_the_width_of_the_window(monkeypatch, plain_output):
    columns = [100]
    monkeypatch.setattr(printing.shutil, 'get_terminal_size',
                        lambda fallback=None: os.terminal_size((columns[0], 24)))
    monkeypatch.setattr(sys, 'stderr', _Terminal())
    monkeypatch.setattr(sys, 'stdout', sys.stderr)
    with live.progress('Eigenmode', 'demo') as run:
        assert run.line.medium.width == 99
        columns[0] = 70
        run.line.redraw()
        assert run.line.medium.width == 69
