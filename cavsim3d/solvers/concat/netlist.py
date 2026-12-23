"""Parts and joins of an assembly, as the coupling needs them."""
from __future__ import annotations

from typing import List, Tuple, Optional
import numpy as np
import cavsim3d.utils.printing as pr


# Connection specification: ((struct_idx, port_name), (struct_idx, port_name))
Conn = Tuple[Tuple[int, str], Tuple[int, str]]
ConnSigns = Tuple[float, float]  # (signA, signB) e.g. (+1,-1)

_AXIS_IDX = {'X': 0, 'Y': 1, 'Z': 2}


def netlist_instances(assembly) -> List[Tuple[str, str, str]]:
    """``(instance, component key, section)`` of every copy of every part of a
    coupled assembly, in chain order (repeat counts and sub-assemblies
    expanded; the copies of a part ``key`` with ``n > 1`` are ``key_1``,
    ``key_2``, ...)."""
    instances = []

    def _flatten(asm, prefix=""):
        for key in asm._component_order:
            entry = asm._components[key]
            comp = entry.geometry
            if entry.metadata.get("flip"):
                raise NotImplementedError(
                    f"'{key}' is flipped, but it is coupled through port modes "
                    "(imported or repeated). flip is supported for parts glued "
                    "into one mesh; a coupled part must be solved in the "
                    "orientation it is used.")
            n = int(entry.metadata.get("n", 1))
            for i in range(n):
                suffix = f"_{i + 1}" if n > 1 else ""
                iname = f"{prefix}{key}{suffix}"
                if isinstance(comp, type(asm)):
                    _flatten(comp, prefix=iname + "/")
                else:
                    instances.append((iname, key, entry.base_name))

    _flatten(assembly)
    if not instances:
        raise ValueError("Assembly contains no components.")
    return instances


def netlist_joins(assembly, structures, inst_keys: List[str],
                  from_port: str = "port2", to_port: str = "port1") -> List[Conn]:
    """``((i, port), (i + 1, port))``: how each copy joins the next.

    Parts follow the list order along the main axis, so part i joins part
    i+1 through the port of i that faces +axis and the port of i+1 that faces
    -axis -- whatever those ports are called.  Ports named explicitly
    (align_port) are used as given; without saved port positions the default
    names (``from_port`` -> ``to_port``) apply.  ``structures[i]`` has the
    ``ports`` and ``port_geometry`` (centres, outward normals) of copy i.
    """
    axis_idx = _AXIS_IDX.get(str(getattr(assembly, "main_axis", "Z")).upper(), 2)
    conns = {(c.from_key, c.to_key): c for c in getattr(assembly, "_connections", [])}
    connections = []
    for i in range(len(structures) - 1):
        c = conns.get((inst_keys[i], inst_keys[i + 1]))
        if c is not None and c.explicit:
            fp, tp = c.from_port, c.to_port
        else:
            fp = _facing_port(structures[i], axis_idx, +1)
            tp = _facing_port(structures[i + 1], axis_idx, -1)
            if fp is None or tp is None:
                fp, tp = ((c.from_port, c.to_port) if c is not None
                          else (from_port, to_port))
        connections.append(((i, fp), (i + 1, tp)))
    return connections


def chain_placement(structures, connections: List[Conn]) -> List[np.ndarray]:
    """Where each copy sits in the first one's frame: the translation that
    puts the centres of the two faces of every join on each other.

    ``structures[i].port_geometry[port]['center']`` are the face centres in
    copy i's own frame; joins run from copy i to copy i + 1.
    """
    shift = [np.zeros(3)]
    for (i, fp), (j, tp) in connections:
        gi = (getattr(structures[i], 'port_geometry', None) or {}).get(fp)
        gj = (getattr(structures[j], 'port_geometry', None) or {}).get(tp)
        if not gi or not gj or gi.get('center') is None or gj.get('center') is None:
            raise ValueError(
                f"The positions of ports '{fp}' and '{tp}' are not known, so the parts "
                "cannot be placed for the beam: solve the parts again.")
        while len(shift) <= j:
            shift.append(None)
        shift[j] = shift[i] + np.asarray(gi['center'], float) - np.asarray(gj['center'], float)
    return shift


def _facing_port(struct, axis_idx: int, direction: int) -> Optional[str]:
    """Port of ``struct`` whose outward normal points along ``direction`` x axis.

    Among several such ports the one furthest out along the axis is taken.
    None when the structure has no saved port positions.
    """
    best = None
    for p, g in (getattr(struct, 'port_geometry', None) or {}).items():
        if p not in struct.ports:
            continue
        try:
            facing = direction * float(g['normal'][axis_idx])
            reach = direction * float(g['center'][axis_idx])
        except (KeyError, TypeError, IndexError):
            continue
        if facing > 0.9 and (best is None or reach > best[1]):
            best = (p, reach)
    return best[0] if best else None


def _n_propagating(geom: dict, fmax_hz: float, eps: float = 1.0,
                   mu: float = 1.0) -> Optional[int]:
    """Waveguide modes above cutoff at ``fmax_hz`` for a circular, rectangular
    or coaxial port (coaxial higher modes approximated); None if unknown."""
    from scipy.special import jn_zeros, jnp_zeros
    from cavsim3d.core.constants import c0
    k = 2 * np.pi * fmax_hz * np.sqrt(eps * mu) / c0
    typ = str(geom.get('type') or '').lower()
    if typ == 'circular' and geom.get('radius'):
        R = float(geom['radius'])
        count = 0
        for m in range(40):
            te = jnp_zeros(m, 20) / R          # TE_mn (excludes the trivial zero)
            tm = jn_zeros(m, 20) / R           # TM_mn
            n_m = int(np.sum(te < k) + np.sum(tm < k))
            if n_m == 0 and m > 0:
                # From m = 1 on, the lowest cutoff of each order rises with m.
                # m = 0 is passed over: its lowest (TM01) is above TE11's.
                break
            count += n_m * (1 if m == 0 else 2)
        return count
    if typ == 'rectangular' and geom.get('a') and geom.get('b'):
        a, b = float(geom['a']), float(geom['b'])
        mmax, nmax = int(k * a / np.pi) + 1, int(k * b / np.pi) + 1
        count = 0
        for m in range(mmax + 1):
            for n in range(nmax + 1):
                if (m, n) == (0, 0):
                    continue
                if np.pi * np.hypot(m / a, n / b) < k:
                    count += 1 + (1 if m > 0 and n > 0 else 0)   # TE (+ TM)
        return count
    if typ == 'coaxial' and geom.get('radius') and geom.get('inner_radius'):
        ro, ri = float(geom['radius']), float(geom['inner_radius'])
        count = 1                                                  # TEM
        m = 1
        while 2 * m / (ro + ri) < k:                               # TE_m1 (approx.)
            count += 2
            m += 1
        if np.pi / (ro - ri) < k:                                  # TM_01 (approx.)
            count += 1
        return count
    return None


def _warn_unresolved_join_modes(structures, connections, cut: bool = False) -> None:
    """Warn when a join carries fewer modes than propagate at the band's top.

    A mode that is not carried sees a magnetic wall at the join and is fully
    reflected there, so the coupled result is wrong wherever it propagates.
    With ``cut`` the joins are cuts of one model through several materials: both
    sides are one port, and the count is that of the largest permittivity.
    """
    seen = set()
    for (ia, pa), (ib, pb) in connections:
        for s, p in ((structures[ia], pa), (structures[ib], pb))[:1 if cut else 2]:
            key = (getattr(s, 'base_domain', s.domain), p)
            if key in seen:
                continue
            seen.add(key)
            geom = (getattr(s, 'port_geometry', None) or {}).get(p)
            band = getattr(s, 'training_band', None)
            if not geom or not band:
                continue
            media = (getattr(s, 'port_media', None) or {}).get(p, {})
            n_prop = _n_propagating(geom, float(band['fmax_GHz']) * 1e9,
                                    media.get('eps', 1.0), media.get('mu', 1.0))
            n_have = len(s.port_modes.get(p, {}))
            if cut and n_prop and n_have < n_prop:
                pr.warning(
                    f"Few port modes at a cut through several materials: {n_have} of {n_prop}",
                    context=(p, f"below {band['fmax_GHz']:g} GHz"),
                    note="The field there is made up of the modes of an evenly filled "
                         "cross-section. Those left out are reflected at the cut.",
                    hint=f"Solve with `nportmodes={{{p!r}: {n_prop}, ...}}`, or cut where the "
                         f"cross-section holds one material.")
            elif n_prop and n_have < n_prop:
                pr.warning(
                    f"Fewer port modes than propagate at a join: {n_have} of {n_prop}",
                    context=(key[0], p, f"below {band['fmax_GHz']:g} GHz"),
                    note="The others are reflected at the join.",
                    hint=f"Solve that part with `nportmodes={{{p!r}: {n_prop}, ...}}`.")
