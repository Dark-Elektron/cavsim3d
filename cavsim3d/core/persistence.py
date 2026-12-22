"""
Persistence module for cavsim3d.
Handles HDF5 serialization and project management.
"""

from __future__ import annotations
import json
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union, TypeVar
import h5py
import numpy as np
import scipy.sparse as sp
import pickle

import cavsim3d.utils.printing as pr
# Import OCC modules as early as possible to avoid DLL conflicts with NGSolve on Windows
# Some OCC modules share DLLs that NGSolve also bundles (e.g. TKSTEP, TKIGES)
try:
    import OCC.Core.STEPControl  # noqa: F401  (load order, see above)
    import OCC.Core.IGESControl  # noqa: F401
    import OCC.Core.BRepAlgoAPI  # noqa: F401
    import OCC.Core.BOPAlgo  # noqa: F401
except ImportError:
    pass

# Import NGSolve only if available (needed for mesh/fes persistence)
try:
    import ngsolve as ngs
except ImportError:
    ngs = None

if TYPE_CHECKING:
    import ngsolve

T = TypeVar('T')

# Netgen 6.2.2608 changed how a mesh is archived.  A mesh pickled before it
# does not load after it when it carries a curved geometry: MemoryError, or
# memory taken without bound.  A pickle from the other side of this version is
# therefore never unpickled (load_ngsolve_pickle).
MESH_ARCHIVE_CHANGE = (6, 2, 2608)

_VERSION_RE = re.compile(rb"v(\d+)\.(\d+)\.(\d+)(?:-(\d+))?")


class MeshVersionError(RuntimeError):
    """A pickled NGSolve mesh or space that this NGSolve version cannot read."""


def _version_text(v) -> str:
    return ".".join(str(x) for x in v[:3])


def pickle_version(path: Union[str, Path]) -> Optional[tuple]:
    """Netgen version that wrote the NGSolve pickle at ``path``, as a tuple, or
    None if the file has no version record.

    ngcore ends every NGSolve pickle with the versions of the libraries that
    wrote it and the minimum versions needed to read it; the newest of these
    is the writer's.  Only the end of the file is read, nothing is unpickled.
    """
    path = Path(path)
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 4096))
        tail = f.read()
    found = [tuple(int(g or 0) for g in m.groups()) for m in _VERSION_RE.finditer(tail)]
    return max(found) if found else None


def running_ngsolve_version() -> Optional[tuple]:
    """Version of the imported NGSolve as a tuple, None without NGSolve."""
    version = getattr(ngs, "__version__", None)
    if not isinstance(version, str):
        return None
    m = _VERSION_RE.search(b"v" + version.encode())
    return tuple(int(g or 0) for g in m.groups()) if m else None


def load_ngsolve_pickle(path: Union[str, Path]):
    """Unpickle an NGSolve mesh or finite element space from ``path``.

    Raises :class:`MeshVersionError`, without unpickling, when the file was
    written on the other side of ``MESH_ARCHIVE_CHANGE`` than the running
    NGSolve.
    """
    path = Path(path)
    written, running = pickle_version(path), running_ngsolve_version()
    if written is not None and running is not None:
        old_file = written < MESH_ARCHIVE_CHANGE
        if old_file != (running < MESH_ARCHIVE_CHANGE):
            w, r = _version_text(written), _version_text(running)
            if old_file:
                raise MeshVersionError(
                    f"{path} was saved with NGSolve {w}, whose meshes NGSolve {r} "
                    f"cannot read (a curved one fails to load, and can take all free "
                    f"memory). Open the project with NGSolve {w} (pip install "
                    f"ngsolve=={w}, in another environment), or mesh and solve it "
                    f"again with NGSolve {r}.")
            raise MeshVersionError(
                f"{path} was saved with NGSolve {w}, which NGSolve {r} cannot read. "
                f"Open the project with NGSolve {w} or newer.")
    with open(path, "rb") as f:
        return pickle.load(f)


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


class H5Serializer:
    """Helper for HDF5 serialization of numpy and scipy objects."""

    COMPLEX_DTYPE = np.dtype([('real', '<f8'), ('imag', '<f8')])

    @staticmethod
    def to_complex_h5(arr: np.ndarray) -> np.ndarray:
        """Convert complex numpy array to HDF5-compatible compound type."""
        if not np.iscomplexobj(arr):
            return arr
        
        h5_arr = np.empty(arr.shape, dtype=H5Serializer.COMPLEX_DTYPE)
        h5_arr['real'] = arr.real
        h5_arr['imag'] = arr.imag
        return h5_arr

    @staticmethod
    def from_complex_h5(arr: np.ndarray) -> np.ndarray:
        """Convert HDF5 compound type back to complex numpy array."""
        if arr.dtype != H5Serializer.COMPLEX_DTYPE:
            return arr
        return arr['real'] + 1j * arr['imag']

    @classmethod
    def save_dataset(cls, group: h5py.Group, name: str, data: Any):
        """Save any supported data type to HDF5 group."""
        if data is None:
            return

        if isinstance(data, (np.ndarray, list)):
            data_np = np.asarray(data)
            if name in group:
                del group[name]
            if np.iscomplexobj(data_np):
                group.create_dataset(name, data=cls.to_complex_h5(data_np))
            else:
                group.create_dataset(name, data=data_np)
        
        elif sp.issparse(data):
            cls.save_sparse_csr(group, name, data)
        
        elif isinstance(data, dict):
            if name in group:
                del group[name]
            subgroup = group.create_group(name)
            for k, v in data.items():
                cls.save_dataset(subgroup, k, v)
        
        else:
            # Fallback for scalars
            group.attrs[name] = data

    @classmethod
    def load_dataset(cls, item: Union[h5py.Group, h5py.Dataset]) -> Any:
        """Load data from HDF5 item."""
        if isinstance(item, h5py.Dataset):
            data = item[()]
            if item.dtype == cls.COMPLEX_DTYPE:
                return cls.from_complex_h5(data)
            return data
        
        elif isinstance(item, h5py.Group):
            # Check if it's a sparse matrix
            if 'data' in item and 'indices' in item and 'indptr' in item:
                return cls.load_sparse_csr(item)
            
            # Otherwise it's a nested dict
            res = {}
            for k, v in item.items():
                res[k] = cls.load_dataset(v)
            # Mix in attributes
            for k, v in item.attrs.items():
                res[k] = v
            return res
        
        return None

    @classmethod
    def save_sparse_csr(cls, group: h5py.Group, name: str, mtx: sp.csr_matrix):
        """Save scipy CSR matrix to HDF5."""
        if not sp.isspmatrix_csr(mtx):
            mtx = mtx.tocsr()
        
        if name in group:
            del group[name]
        subgroup = group.create_group(name)
        cls.save_dataset(subgroup, 'data', mtx.data)
        subgroup.create_dataset('indices', data=mtx.indices)
        subgroup.create_dataset('indptr', data=mtx.indptr)
        subgroup.create_dataset('shape', data=np.array(mtx.shape))
        subgroup.attrs['type'] = 'sparse_csr'

    @classmethod
    def load_sparse_csr(cls, group: h5py.Group) -> sp.csr_matrix:
        """Load scipy CSR matrix from HDF5 group."""
        data = cls.load_dataset(group['data'])
        indices = group['indices'][()]
        indptr = group['indptr'][()]
        shape = group['shape'][()]
        return sp.csr_matrix((data, indices, indptr), shape=tuple(shape))


class ProjectManager:
    """
    Manages simulation directory lifecycle and metadata.
    """

    def __init__(self, base_dir: Union[str, Path] = "simulations"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def prepare_project(self, project_name: str) -> Path:
        """
        Prepare project directory. Handles existing projects.
        """
        project_path = self.base_dir / project_name
        
        if project_path.exists():
            pr.echo(f"Project '{project_name}' already exists at {project_path}")
            pr.echo("Options:")
            pr.echo(" [L] Load existing data")
            pr.echo(" [R] Rerun (OVERWRITE existing data)")
            pr.echo(" [N] New name (Rename current project)")
            
            choice = input("Select option [L/R/N]: ").strip().upper()
            
            if choice == 'R':
                pr.echo(f"Overwriting project '{project_name}'...")
                shutil.rmtree(project_path)
                project_path.mkdir()
            elif choice == 'N':
                new_name = input("Enter new project name: ").strip()
                return self.prepare_project(new_name)
            elif choice == 'L':
                pr.echo(f"Loading from '{project_name}'...")
                return project_path
            else:
                pr.echo("Invalid choice, defaulting to Load.")
                return project_path

        project_path.mkdir(parents=True, exist_ok=True)
        return project_path

    @staticmethod
    def save_json(path: Path | str, data: Dict[str, Any], filename: str = "metadata.json"):
        """Save dictionary to JSON with NumPy support."""
        path = Path(path)
        if path.is_file():
            # If path points to a file, use its directory or its own path
            target_path = path
        else:
            path.mkdir(parents=True, exist_ok=True)
            target_path = path / filename
            
        with open(target_path, "w") as f:
            json.dump(data, f, indent=4, cls=NumpyEncoder)

    @staticmethod
    def save_config(path: Path, config: Dict[str, Any]):
        """Save project configuration to JSON."""
        ProjectManager.save_json(path, config, filename="config.json")

    @staticmethod
    def load_config(path: Path) -> Dict[str, Any]:
        """Load project configuration from JSON."""
        config_path = path / "config.json"
        if not config_path.exists():
            return {}
        with open(config_path, "r") as f:
            return json.load(f)

    @staticmethod
    def save_ngs_mesh(path: Path, mesh: 'ngsolve.Mesh'):
        """Save NGSolve mesh to file using pickle."""
        if ngs is None or mesh is None:
            return
        mesh_path = path / "mesh.pkl"
        with open(mesh_path, "wb") as f:
            pickle.dump(mesh, f)

    @staticmethod
    def load_ngs_mesh(path: Path) -> Optional['ngsolve.Mesh']:
        """Load NGSolve mesh from file using pickle."""
        if ngs is None:
            return None
        
        # Try .pkl first
        mesh_path = path / "mesh.pkl"
        if mesh_path.exists():
            return load_ngsolve_pickle(mesh_path)

        # Fallback to .vol
        mesh_path = path / "mesh.vol"
        if mesh_path.exists():
            return ngs.Mesh(str(mesh_path))
            
        return None

    @staticmethod
    def save_ngs_fes(path: Path, fes: 'ngsolve.FESpace'):
        """Save NGSolve FESpace to file using pickle."""
        if ngs is None or fes is None:
            return
        fes_path = path / "fes.pkl"
        with open(fes_path, "wb") as f:
            pickle.dump(fes, f)

    @staticmethod
    def load_ngs_fes(path: Path) -> Optional['ngsolve.FESpace']:
        """Load NGSolve FESpace from file using pickle."""
        if ngs is None:
            return None
        fes_path = path / "fes.pkl"
        if not fes_path.exists():
            return None
        return load_ngsolve_pickle(fes_path)
