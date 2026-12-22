"""cavsim3d - 3D RF structure analysis.

>>> from cavsim3d import EMProject
>>> proj = EMProject(name="my_project", base_dir="./simulations")

``set_output`` and ``set_verbose`` say what is shown while it runs, and
``CavsimWarning`` is the category of its warnings.
"""

__version__ = "0.1.0"

__all__ = ["CavsimWarning", "EMProject", "__version__", "set_output", "set_verbose", "verbose"]

from cavsim3d._netgen_occt import keep_netgen_occt_private
from cavsim3d.utils.printing import CavsimWarning, set_output, set_verbose, verbose

keep_netgen_occt_private()
del keep_netgen_occt_private


def __getattr__(name):
    # Imported on first use, so ``import cavsim3d`` does not load the solver
    # stack (NGSolve, pythonocc).
    if name == "EMProject":
        from cavsim3d.core.em_project import EMProject
        return EMProject
    raise AttributeError(f"module 'cavsim3d' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"EMProject"})
