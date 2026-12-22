# How to read and control what the code prints

Warnings, errors and finished runs share one layout, in a terminal, in a notebook and in the
log files. This page explains how to read it, get more or less of it, and filter warnings.

## Read a message

A mark and a headline come first, then the details, indented. `▲` is a warning, `■` an error,
and `●` a run that finished or a piece of information. The line after `→` says what to do:

```text
▲ The stored results do not match this request
  my_project · study.py:9
  They are returned as they are, because of rerun=False.

    fmin  1.8 -> 1.7

  → Leave rerun out to solve again.
```

The second line names the project and, in a script, the line of your code that led to the
message.

## Follow a run

While a run goes on, a line at the bottom shows what it is doing, how far it is and for how
long. When the run ends, a summary replaces it. The direct steps of a run leave a line each,
indented, above the summary:

```text
  ● port modes · port1, port2: TE10 · cutoff 1.499 GHz · 0.9 s
  ● sweep · 4 frequencies · direct solver · 7.5 s
● Frequency domain my_project · 4 frequencies, 1.8 to 2.6 GHz · 2 port modes ·
  95 unknowns · 8.5 s
```

`solve()` that finds its results in the project says `stored results` instead.

## Get more detail

Verbose mode adds a line for every step inside a step, the time each stage took, and notes
the code writes along the way. It is off by default:

```python
import cavsim3d

cavsim3d.set_verbose(True)          # from here on
with cavsim3d.verbose():            # or only inside the block
    proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30)

proj.fds.solve(fmin=1.0, fmax=3.0, nsamples=30, verbose=True)   # or for one solve
```

The log of a solve always holds the full detail: `proj.fds.fom.print_log()`.

## Get less, or change how it looks

```python
cavsim3d.set_output(progress=False)     # no progress line and no summaries
cavsim3d.set_output(color=False)        # no colour
cavsim3d.set_output(unicode=False)      # ASCII marks: ! x *
```

Colour also follows the environment variables `NO_COLOR`, which turns it off, and
`FORCE_COLOR`, which turns it on. Output into a file or a pipe has no colour.

## Filter warnings

The warnings are Python warnings of the class `cavsim3d.CavsimWarning`, so the `warnings`
module filters them:

```python
import warnings

warnings.filterwarnings("ignore", category=cavsim3d.CavsimWarning)
```

## Ask an object what it holds

Print a project, a geometry, the solver or any result to see what it holds and what can be
called on it:

```python
print(proj)
print(proj.fds)
print(proj.fds.fom.rom)
```

In a notebook, the name alone on the last line of a cell does the same. Where there is
nothing to read or plot yet, the error names the call that makes it.

**See also:** [How to control recomputation](rerun_and_resume.md);
[solve() options](../reference/solve_options.md).
