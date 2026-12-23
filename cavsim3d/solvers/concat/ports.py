"""The external ports of the joined model and their impedances."""
from __future__ import annotations

from typing import List, Dict, Any
import re
import numpy as np
import cavsim3d.utils.printing as pr
from cavsim3d.utils.printing import Item
from cavsim3d.utils.views import modes_text


class PortsMixin:
    """The external ports of the joined model and their impedances."""

    # =========================================================================
    # BaseEMSolver Interface
    # =========================================================================

    @property
    def n_ports(self) -> int:
        return self._n_external

    @property
    def n_external_ports(self) -> int:
        # Distinct external ports (counted once regardless of their mode count).
        n = getattr(self, '_n_external_ports', None)
        if n is not None:
            return n
        return self._n_external // max(self._n_modes_per_port, 1)

    @property
    def n_modes_per_port(self) -> int:
        return self._n_modes_per_port

    @property
    def ports(self) -> List[str]:
        return list(self._external_port_mode_map.keys())

    def port_map(self) -> List[Dict[str, Any]]:
        """Where each external port of the joined model comes from.

        The ports where parts join are gone; the others are numbered part by
        part, in each part's own port order.

        Returns
        -------
        list of dict
            ``{'port', 'part', 'part_port', 'modes'}`` per external port, in
            matrix order: its name here, the part it belongs to (a copy of a
            repeated part is ``'<name>_<copy>'``), that part's own name for the
            port, and the number of modes it carries.
        """
        rows: Dict[str, Dict[str, Any]] = {}
        for name, (s, port, _mode) in self._external_port_mode_map.items():
            here = name.split("(")[0]
            row = rows.setdefault(here, {"port": here, "part": self.structures[s].domain,
                                         "part_port": port, "modes": 0})
            row["modes"] += 1
        return list(rows.values())

    def print_port_map(self) -> None:
        """Print :meth:`port_map` as a table."""
        rows = [Item(row["port"], row["part"], aside=f"its {row['part_port']} · "
                                                     f"{modes_text(row['modes'])}")
                for row in self.port_map()]
        pr.show(pr.Message(None, "Ports of the joined model", (self._subject(),), rows))

    def _impedance_for(self, struct_idx: int, port: str, mode: int, freq: float) -> complex:
        """Port wave impedance, preferring the structure's OWN impedance
        function (attached by import/load — sections from different projects
        may carry different media/cross-sections)."""
        func = getattr(self.structures[struct_idx], 'impedance_func', None)
        if func is not None:
            return func(port, mode, freq)
        return self._port_impedance_func(port, mode, freq)

    def _resolve_external_port(self, port, mode: int = 0):
        """Accept either an external name ("port2(1)") or the composite key
        used by _port_mode_order ("s0:port2"), and return the external name."""
        if port in self._external_port_mode_map:
            return port
        if f"{port}({int(mode) + 1})" in self._external_port_mode_map:
            return f"{port}({int(mode) + 1})"
        m = re.match(r'^s(\d+):(.+)$', str(port))
        if m:
            loc = (int(m.group(1)), m.group(2), int(mode))
            return getattr(self, '_local_to_external', {}).get(loc)
        return None

    def _get_port_impedance(self, port: str, mode: int, freq: float) -> complex:
        key = self._resolve_external_port(port, mode)
        if key is None:
            raise KeyError(f"Port '{port}' not found. Available: {self.ports}")
        struct_idx, orig_port, orig_mode = self._external_port_mode_map[key]
        return self._impedance_for(struct_idx, orig_port, orig_mode, freq)

    def _port_wave_impedance(self, port, mode: int, freq: float):
        """Wave impedance the coupled port basis inherited from its section.

        Resolved through the same external-port map as the reference impedance,
        so a section imported from another project keeps its own medium.
        """
        key = self._resolve_external_port(port, mode)
        if key is None:
            return None
        struct_idx, orig_port, orig_mode = self._external_port_mode_map[key]
        # Prefer the SECTION's own function: a concat rebuilt by from_flat_roms
        # gets no global wave-impedance func, but each reloaded structure
        # carries one. Testing the global one first skipped the rescale
        # entirely on the netlist path.
        func = (getattr(self.structures[struct_idx], 'wave_impedance_func', None)
                or self._port_wave_impedance_func)
        if func is None:
            return None
        try:
            return func(orig_port, orig_mode, freq)
        except Exception:
            return None

    def _get_impedance_matrix(self, freq: float) -> np.ndarray:
        Z0_diag = []
        for global_idx in self._external_port_modes:
            struct_idx, port_name, mode_idx = self._global_to_local[global_idx]
            Zw = self._impedance_for(struct_idx, port_name, mode_idx, freq)
            Z0_diag.append(Zw)
        return np.diag(Z0_diag)
