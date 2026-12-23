"""Saving and loading the joined model and its sweep."""
from __future__ import annotations

from typing import TYPE_CHECKING, Tuple, Optional, Union, Any
import numpy as np
from cavsim3d.core.persistence import H5Serializer, ProjectManager
import h5py
import json
from pathlib import Path
from datetime import datetime

if TYPE_CHECKING:
    from cavsim3d.solvers.concatenation import ConcatenatedSystem


class StoredResultsMixin:
    """Saving and loading the joined model and its sweep."""

    # =========================================================================
    # Persistence
    # =========================================================================

    def save(self, path: Union[str, Path], results_only: bool = False):
        """
        Save ConcatenatedSystem data to disk.

        ``results_only=True`` writes what a sweep produced -- S/Z, the
        snapshots and the beam's S~_CSC -- and leaves the coupled matrices, the
        eigenmodes and the metadata, which change only with the coupling (a
        folder without them is saved in full).
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if results_only and not (path / "metadata.json").exists():
            results_only = False                 # never saved in full: do it now

        # Subfolders
        s_path_dir = path / "s"
        z_path_dir = path / "z"
        snap_path_dir = path / "snapshots"
        eig_path_dir = path / "eigenmodes"
        for p in [s_path_dir, z_path_dir, snap_path_dir, eig_path_dir]:
            p.mkdir(parents=True, exist_ok=True)

        # 1. Save coupled matrices to modular files
        mat_path = path / "matrices"
        mat_path.mkdir(parents=True, exist_ok=True)
        
        if self.A_coupled is not None and not results_only:
            with h5py.File(mat_path / "A.h5", "a") as fa, \
                 h5py.File(mat_path / "B.h5", "a") as fb, \
                 h5py.File(mat_path / "W.h5", "a") as fw:
                H5Serializer.save_dataset(fa, "data", self.A_coupled)
                H5Serializer.save_dataset(fb, "data", self.B_coupled)
                if self.W_coupled is not None:
                    H5Serializer.save_dataset(fw, "data", self.W_coupled)
        for name, mat in (("C", getattr(self, 'C_coupled', None)),
                          ("D", getattr(self, 'D_coupled', None))):
            if mat is not None and not results_only:
                with h5py.File(mat_path / f"{name}.h5", "a") as fl:
                    H5Serializer.save_dataset(fl, "data", mat)

        # 2. Save S and Z results
        if self._Z_matrix is not None:
            with h5py.File(z_path_dir / "z.h5", "a") as f:
                H5Serializer.save_dataset(f, "data", self._Z_matrix)
        if self._S_matrix is not None:
            with h5py.File(s_path_dir / "s.h5", "a") as f:
                H5Serializer.save_dataset(f, "data", self._S_matrix)

        # 3. Save frequencies and snapshots
        with h5py.File(snap_path_dir / "snapshots.h5", "a") as f:
            if hasattr(self, 'frequencies') and self.frequencies is not None:
                H5Serializer.save_dataset(f, "frequencies", self.frequencies)
            if "coupled_snapshots" in f:
                del f["coupled_snapshots"]          # an earlier sweep's
            if self._snapshots is not None:
                H5Serializer.save_dataset(f, "coupled_snapshots", self._snapshots)

        # 4. Save eigenmodes
        if not results_only:
            self.save_eigenmodes()

        # 5. Beam: S~_CSC of the joined model
        from cavsim3d.solvers import beam as _bm
        tilde_file = _bm.tilde_file(path, 'CSC')
        _bm.remove_legacy_csc(path)
        if getattr(self, '_beam', None):
            _bm.save_tilde(tilde_file, self._beam, 'CSC')
        elif tilde_file.exists():
            tilde_file.unlink()

        if results_only:
            return
        metadata = {
            "n_structures": self.n_structures,
            "domains": self.domains,
            "n_connections": self.n_connections,
            "n_internal": self._n_internal,
            "n_external": self._n_external,
            "n_modes_per_port": self._n_modes_per_port,
            # joined through the parts' S~_CSC (beam): no matrices
            "scattering_join": bool(getattr(self, '_scattering_join', False)),
            "timestamp": datetime.now().isoformat()
        }
        ProjectManager.save_json(path, metadata)

    @classmethod
    def load(cls, path: Union[str, Path], solver_ref=None) -> "ConcatenatedSystem":
        """Load ConcatenatedSystem from disk."""
        path = Path(path)
        with open(path / "metadata.json", "r") as f:
            metadata = json.load(f)
        
        # Create skeleton
        cs = cls.__new__(cls)
        cs._solver_ref = solver_ref
        cs._beam_join = None
        cs.C_coupled = cs.D_coupled = None
        cs.n_structures = metadata["n_structures"]
        cs.domains = metadata["domains"]
        cs.n_connections = metadata["n_connections"]
        cs._n_internal = metadata["n_internal"]
        cs._n_external = metadata["n_external"]
        cs._n_modes_per_port = metadata["n_modes_per_port"]
        
        # Initialize caches
        cs._resonant_mode_cache = {}
        cs._interface_scale_cache = {}
        cs._domain_dofs = None
        cs._interface_dofs = None
        cs._interface_pairs = None

        # The parts and their ports are not saved with the joined model
        cs.mesh = cs.connections = None
        cs.structures = []
        cs._external_port_mode_map = {}
        
        # Initialize result dicts for PlotMixin
        cs._S_dict = None
        cs._Z_dict = None
        
        # 1. Load matrices from modular files or legacy matrices.h5
        mat_path = path / "matrices"
        cs.A_coupled = cs.B_coupled = cs.W_coupled = None
        cs._scattering_join = bool(metadata.get("scattering_join", False))
        if mat_path.exists() and (mat_path / "A.h5").exists():
            with h5py.File(mat_path / "A.h5", "r") as f:
                cs.A_coupled = H5Serializer.load_dataset(f["data"])
            with h5py.File(mat_path / "B.h5", "r") as f:
                cs.B_coupled = H5Serializer.load_dataset(f["data"])
            if (mat_path / "W.h5").exists():
                with h5py.File(mat_path / "W.h5", "r") as f:
                    cs.W_coupled = H5Serializer.load_dataset(f["data"])
            for name in ("C", "D"):
                fp = mat_path / f"{name}.h5"
                val = None
                if fp.exists():
                    with h5py.File(fp, "r") as f:
                        val = H5Serializer.load_dataset(f["data"])
                setattr(cs, f"{name}_coupled", val)
        elif (path / "matrices.h5").exists():
            with h5py.File(path / "matrices.h5", "r") as f:
                cs.A_coupled = H5Serializer.load_dataset(f["A_coupled"])
                cs.B_coupled = H5Serializer.load_dataset(f["B_coupled"])
                cs.W_coupled = H5Serializer.load_dataset(f["W_coupled"])

        # 2. Load Z and S
        cs.frequencies = None
        cs._Z_matrix = None
        cs._S_matrix = None
        
        z_path = path / "z" / "z.h5"
        if not z_path.exists():
            z_path = path / "z.h5"
        if z_path.exists():
            with h5py.File(z_path, "r") as f:
                cs._Z_matrix = H5Serializer.load_dataset(f["data"]) if "data" in f else None
                
        s_path = path / "s" / "s.h5"
        if not s_path.exists():
            s_path = path / "s.h5"
        if s_path.exists():
            with h5py.File(s_path, "r") as f:
                cs._S_matrix = H5Serializer.load_dataset(f["data"]) if "data" in f else None

        # 3. Load snapshots and frequencies
        cs._snapshots = {}
        snap_path = path / "snapshots" / "snapshots.h5"
        if not snap_path.exists():
            snap_path = path / "snapshots.h5"
        if snap_path.exists():
            with h5py.File(snap_path, "r") as f:
                if cs.frequencies is None:
                    cs.frequencies = H5Serializer.load_dataset(f["frequencies"]) if "frequencies" in f else None
                
                if "field_snapshots" in f:
                    group = f["field_snapshots"]
                    for domain in metadata.get("structure_domains", []):
                        if domain in group:
                            cs._snapshots[domain] = H5Serializer.load_dataset(group[domain])

        # Restore log path if it exists on disk
        if solver_ref and hasattr(solver_ref, '_project_path') and solver_ref._project_path:
            log_file = path / "solve.log"
            if log_file.exists():
                cs._log_path = str(log_file)

        # Beam: S~_CSC of the joined model (Z~ is converted from it when read)
        from cavsim3d.solvers import beam as _bm
        t = _bm.load_tilde(_bm.find_csc_file(path))
        cs._beam = (None if t is None else
                    {'S_csc': t['data'], 'Z_tilde': None, 'rows': t['rows'],
                     'cols': t['cols'], 'frequencies': t['frequencies'],
                     'names': t['names'], 'setup': t['setup'],
                     'fingerprint': t['fingerprint'], 'summary': t['summary'],
                     'zref': t.get('zref')})

        return cs

    def load_results(self, path: Union[str, Path]) -> bool:
        """Attach the sweep (Z, S, frequencies, snapshots) saved in ``path``.

        Only results that fit this coupled system are taken (as many external
        port modes, snapshots of its size).  Returns True if attached.
        """
        path = Path(path)
        z_file = path / "z" / "z.h5"
        snap_file = path / "snapshots" / "snapshots.h5"
        if not (z_file.exists() and snap_file.exists()):
            return False
        with h5py.File(z_file, "r") as f:
            Z = H5Serializer.load_dataset(f["data"]) if "data" in f else None
        S = None
        if (path / "s" / "s.h5").exists():
            with h5py.File(path / "s" / "s.h5", "r") as f:
                S = H5Serializer.load_dataset(f["data"]) if "data" in f else None
        with h5py.File(snap_file, "r") as f:
            freqs = (H5Serializer.load_dataset(f["frequencies"])
                     if "frequencies" in f else None)
            snaps = (H5Serializer.load_dataset(f["coupled_snapshots"])
                     if "coupled_snapshots" in f else None)
        n_ext = self._n_external
        if (Z is None or freqs is None or np.ndim(Z) != 3 or Z.shape[1] != n_ext
                or Z.shape[0] != len(freqs)):
            return False
        if S is not None and np.shape(S) != np.shape(Z):
            S = None
        if snaps is not None and (np.ndim(snaps) != 3 or snaps.shape[0] != len(freqs)
                                  or snaps.shape[1] != self.A_coupled.shape[0]):
            snaps = None
        self._Z_matrix, self._S_matrix = Z, S
        self.frequencies = freqs
        self._snapshots = snaps
        self._invalidate_cache()
        return True

    def _results_dir(self) -> Tuple[Optional[Path], Any]:
        """(folder, project) where this joined model's sweep is saved: its own
        folder when it has one (a netlist's), else that of the stage it was
        joined from -- only for the joined model the project holds.  (None,
        None) when it is not saved."""
        if getattr(self, '_save_dir', None) is not None:
            return Path(self._save_dir), None
        ref = self._solver_ref
        if ref is None:
            return None, None
        from cavsim3d.rom.reduction import ModelOrderReduction
        if isinstance(ref, ModelOrderReduction):
            base = ref._results_dir()
            fds = getattr(ref, 'solver', None)
            if base is None or getattr(ref, '_concatenated', None) is not self:
                return None, None
            return base / "concat", getattr(fds, '_project_ref', None)
        project = getattr(ref, '_project_ref', None)
        root = getattr(ref, '_project_path', None)
        held = [getattr(getattr(ref, name, None), '_concat_cache', None)
                for name in ('_foms_cache', '_netlist_foms')]
        if project is None or root is None or not any(h is self for h in held):
            return None, None
        return Path(root) / "fds" / "foms" / "concat", project

    def _autosave_results(self) -> None:
        """Write a sweep's results into this joined model's folder, and the
        timing analysis -- not the whole project, which the sweep leaves
        unchanged."""
        path, project = self._results_dir()
        if path is None or getattr(project, '_read_only', False):
            return
        self.save(path, results_only=True)
        if project is not None:
            project.save_timing()
