from abc import ABC, abstractmethod
import re
from typing import Dict, List, Optional, Tuple, Literal, Any, Union
import numpy as np
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime
from ngsolve import Mesh, BND, Integrate, specialcf
from netgen.occ import OCCGeometry, X, Y, Z
from ngsolve.webgui import Draw

import cavsim3d.utils.printing as pr
import cavsim3d.utils.progress as live
from cavsim3d.utils.io_utils import json_default
from cavsim3d.utils.names import is_port_name, region_pattern


MATERIAL_DEFAULTS = {"eps_r": 1.0, "mu_r": 1.0, "sigma": 0.0, "tan_delta": 0.0}


def validate_material_properties(material: str, props: dict) -> None:
    """Check one material's property values; raise ValueError if unusable.

    Every value must be a real, finite number; ``eps_r`` and ``mu_r`` must be
    > 0, ``sigma`` [S/m] and ``tan_delta`` >= 0 (a negative loss describes a
    source).  Unknown keys are left to the caller.
    """
    for prop, value in props.items():
        if prop not in MATERIAL_DEFAULTS:
            continue
        if (isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))):
            hint = ""
            if isinstance(value, (complex, np.complexfloating)):
                hint = (" Give a lossy dielectric as eps_r (the real part) and "
                        "tan_delta: eps = eps0 eps_r (1 - j tan_delta).")
            raise ValueError(f"Material {material!r}: {prop} must be a real number, "
                             f"got {value!r}.{hint}")
        v = float(value)
        if not np.isfinite(v):
            raise ValueError(f"Material {material!r}: {prop} must be finite, got {v}.")
        if prop in ('eps_r', 'mu_r') and v <= 0:
            raise ValueError(f"Material {material!r}: {prop} must be > 0, got {v}.")
        if prop in ('sigma', 'tan_delta') and v < 0:
            raise ValueError(
                f"Material {material!r}: {prop} must be >= 0, got {v} -- a negative "
                f"value describes a source, not a loss.")


#: Largest standalone scene (bytes) embedded as a static fallback; a larger one
#: (fields on meshes of ~50k elements and up) would bloat the notebook by tens
#: of megabytes, so a short note is embedded instead.
WEBGUI_FALLBACK_MAX_BYTES = 8_000_000


def _display_webgui_fallback(scene):
    """Add a hidden HTML fallback for static documentation rendering.

    Generates a standalone WebGUI HTML viewer and attaches it as a hidden
    cell output.  In live Jupyter the widget renders normally; in MkDocs
    the CSS rule ``.webgui-fallback { display: block !important }`` reveals
    the fallback while the plain-text widget repr is hidden.  Scenes larger
    than :data:`WEBGUI_FALLBACK_MAX_BYTES` get a note instead of a copy.
    """
    if scene is None:
        return
    try:
        import html as _html_mod
        from IPython.display import display, HTML
        html_content = scene.GenerateHTML()
        if len(html_content) > WEBGUI_FALLBACK_MAX_BYTES:
            display(HTML(
                '<div class="webgui-fallback" style="display:none"><p><em>'
                f'This 3D view ({len(html_content) / 1e6:.0f} MB) is too large to '
                'embed in a static page. Run the notebook to see it.</em></p></div>'
            ))
            return
        escaped = _html_mod.escape(html_content)
        display(HTML(
            f'<div class="webgui-fallback" style="display:none">'
            f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:500px;border:none;border-radius:12px;">'
            f'</iframe></div>'
        ))
    except Exception:
        pass


def tiny_edges(shape, rel: float = 1e-5) -> List[Tuple[float, Tuple[float, float, float]]]:
    """``[(length [m], midpoint), ...]`` of the edges of *shape* shorter than
    *rel* times its bounding-box diagonal, shortest first.

    Sliver edges (micrometres long, left where CAD splines and fillets meet)
    are where OCC's point projection fails when a mesh is curved past order 2.
    """
    try:
        lo, hi = shape.bounding_box
        diag = float(np.linalg.norm([hi.x - lo.x, hi.y - lo.y, hi.z - lo.z]))
        out = {}
        for e in shape.edges:                   # a shared edge is listed once per side
            length = float(e.mass)
            if length < rel * diag:
                a, b = e.start, e.end
                mid = ((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2)
                out.setdefault(tuple(round(v / (rel * diag), 3) for v in mid), (length, mid))
    except Exception:
        return []
    return sorted(out.values())


def _sliver_note(shape) -> str:
    """The sentence of a curving warning that names the sliver edges of *shape*."""
    found = tiny_edges(shape) if shape is not None else []
    if not found:
        return ""
    where = ", ".join(f"{length * 1e6:.1f} um at ({p[0] * 1e3:.2f}, {p[1] * 1e3:.2f}, "
                      f"{p[2] * 1e3:.2f}) mm" for length, p in found[:6])
    more = f" and {len(found) - 6} more" if len(found) > 6 else ""
    return (f" The geometry has {len(found)} sliver edge(s), where OCC's projection "
            f"fails: {where}{more}. Merge them into their neighbours in the CAD model "
            "to curve further.")


def _curve_with_fallback(mesh, order: int, known: Optional[int] = None, shape=None) -> int:
    """Curve *mesh* to *order*, else to the highest lower order that works.

    OCC's point projection can fail on imported CAD edges at order 3
    (``GeomAPI_ProjectPointOnCurve::NearestPoint``) where order 2 works,
    typically on sliver edges a few micrometres long. Returns the order used
    and warns when it is lower than asked, naming the sliver edges of
    *shape* (the geometry meshed) if it has any.

    *known*: the order an earlier mesh of the same geometry reached (a
    reopened project replaying its mesh). Below *order*, the mesh is curved
    to it directly, without the attempts that failed before.
    """
    if known is not None and int(known) < int(order):
        try:
            mesh.Curve(int(known))
            return int(known)
        except Exception:
            order = int(known)
    try:
        mesh.Curve(order)
        return order
    except Exception as exc:
        error = exc
    for k in range(int(order) - 1, 0, -1):
        try:
            mesh.Curve(k)
        except Exception:
            continue
        pr.warning(f"Curving the mesh to order {order} failed: it is curved to order {k}",
                   exc=error, note=_sliver_note(shape).strip(),
                   hint=f"Pass `curve_order={k}` to `generate_mesh()` to ask for that directly.")
        return k
    raise error


class BaseGeometry(ABC, pr.Viewable):
    """Abstract base class for all geometries."""

    _AXIS_MAP = {'X': X, 'Y': Y, 'Z': Z}
    _AXIS_ORDER = ['X', 'Y', 'Z']

    def __init__(self):
        self.geo = None
        self.mesh = None
        self.bc = None
        self._bc_explicitly_set = False
        self._ports = None
        self._boundaries = None

        # History system (unified across all geometry types)
        self._history: List[dict] = []
        self._source_link: Optional[str] = None  # original file path
        self._source_hash: Optional[str] = None  # SHA-256 of source at save time

    def get_extreme_faces(self, axis: str = 'Z') -> Dict[str, Tuple[float, float, Any]]:
        """
        Identify the most extreme planar faces perpendicular to the axis.
        
        Returns
        -------
        dict
            'min': (position, area, face_obj)
            'max': (position, area, face_obj)
        """
        if self.geo is None:
            return {}
            
        try:
            axis_idx = self._AXIS_MAP[axis.upper()].index
        except (AttributeError, KeyError):
            axis_idx = {'X': 0, 'Y': 1, 'Z': 2}.get(axis.upper(), 2)
            
        extreme_min = {'pos': float('inf'), 'area': 0.0, 'face': None}
        extreme_max = {'pos': float('-inf'), 'area': 0.0, 'face': None}
        
        tolerance = 1e-4
        
        # First pass: find max area at each end
        try:
            for face in self.geo.faces:
                bb = face.bounding_box
                extent = bb[1][axis_idx] - bb[0][axis_idx]
                
                if extent < tolerance:
                    pos = (bb[0][axis_idx] + bb[1][axis_idx]) / 2
                    
                    # Calculate proxy area from bounding box
                    axes = [0, 1, 2]
                    axes.remove(axis_idx)
                    area = (bb[1][axes[0]] - bb[0][axes[0]]) * (bb[1][axes[1]] - bb[0][axes[1]])
                    
                    if pos < extreme_min['pos'] - tolerance:
                        extreme_min = {'pos': pos, 'area': area, 'face': face}
                    elif abs(pos - extreme_min['pos']) < tolerance:
                        if area > extreme_min['area']:
                            extreme_min = {'pos': pos, 'area': area, 'face': face}
                            
                    if pos > extreme_max['pos'] + tolerance:
                        extreme_max = {'pos': pos, 'area': area, 'face': face}
                    elif abs(pos - extreme_max['pos']) < tolerance:
                        if area > extreme_max['area']:
                            extreme_max = {'pos': pos, 'area': area, 'face': face}
            
            # Second pass: ensure we didn't pick a tiny ghost face that's more extreme
            # but much smaller than the actual port face.
            max_face_area = max(extreme_min['area'], extreme_max['area'])
            if max_face_area > 0:
                refined_min = {'pos': float('inf'), 'area': 0.0, 'face': None}
                refined_max = {'pos': float('-inf'), 'area': 0.0, 'face': None}
                
                for face in self.geo.faces:
                    bb = face.bounding_box
                    if (bb[1][axis_idx] - bb[0][axis_idx]) < tolerance:
                        axes = [0, 1, 2]
                        axes.remove(axis_idx)
                        area = (bb[1][axes[0]] - bb[0][axes[0]]) * (bb[1][axes[1]] - bb[0][axes[1]])
                        
                        if area > max_face_area * 0.05: # At least 5% of largest face
                            pos = (bb[0][axis_idx] + bb[1][axis_idx]) / 2
                            if pos < refined_min['pos']:
                                refined_min = {'pos': pos, 'area': area, 'face': face}
                            if pos > refined_max['pos']:
                                refined_max = {'pos': pos, 'area': area, 'face': face}
                
                if refined_min['face'] is not None: extreme_min = refined_min
                if refined_max['face'] is not None: extreme_max = refined_max

        except Exception as e:
            pr.debug(f"end faces along {axis} not found: {e}")
            
        result = {}
        if extreme_min['face']:
            result['min'] = (extreme_min['pos'], extreme_min['area'], extreme_min['face'])
        if extreme_max['face']:
            result['max'] = (extreme_max['pos'], extreme_max['area'], extreme_max['face'])
            
        return result

    def get_physical_bounds(self, axis: str = 'Z') -> Tuple[float, float]:
        """
        Calculate physical extremes using the actual faces.
        """
        extremes = self.get_extreme_faces(axis)
        if 'min' in extremes and 'max' in extremes:
            lo, hi = extremes['min'][0], extremes['max'][0]
            if hi - lo > 1e-4:
                return (lo, hi)
            # one flat end only, such as a cap: the other end is where the shape ends
            idx = 'XYZ'.index(axis.upper())
            low, high = (float(b[idx]) for b in self.geo.bounding_box)
            return (lo, high) if lo - low < high - lo else (low, lo)

        # Fallback to general bounding box
        if self.geo is None:
            return (0.0, 1.0)
            
        try:
            axis_idx = self._AXIS_MAP[axis.upper()].index
        except (AttributeError, KeyError):
            axis_idx = {'X': 0, 'Y': 1, 'Z': 2}.get(axis.upper(), 2)
            
        bb = self.geo.bounding_box
        return (bb[0][axis_idx], bb[1][axis_idx])

    @abstractmethod
    def build(self) -> None:
        """Build the geometry."""
        pass

    def generate_mesh(self, maxh=None, curve_order: int = 3, curvaturesafety=2) -> Mesh:
        """Generate mesh from cavsim3d.geometry. Automatically calls build() if needed."""
        if self.geo is None:
            self.build()

        with live.progress('Mesh', getattr(self, '_mesh_subject', '')
                           or type(self).__name__) as run:
            run.stage('volume mesh')
            if maxh:
                self._warn_if_maxh_non_binding(maxh)
                self.mesh = Mesh(OCCGeometry(self.geo).GenerateMesh(
                    maxh=maxh, curvaturesafety=curvaturesafety))
            else:
                self.mesh = Mesh(OCCGeometry(self.geo).GenerateMesh(
                    curvaturesafety=curvaturesafety))

            # a replayed mesh starts at the order it reached when it was made
            known, self._curve_order_known = getattr(self, '_curve_order_known', None), None
            run.stage('curving')
            self.curve_order = _curve_with_fallback(self.mesh, curve_order, known=known,
                                                    shape=self.geo)
            self.curve_order_requested = curve_order
            self._mesh_summary = (f"{self.mesh.ne:,} elements",
                                  f"maxh {maxh:g} m" if maxh else '',
                                  f"curve order {self.curve_order}")
            run.summary(*self._mesh_summary)
        # Port/boundary lists are cached from the mesh; a new mesh invalidates them.
        self._ports = None
        self._boundaries = None

        self._record('generate_mesh', maxh=maxh, curve_order=curve_order,
                     curvaturesafety=curvaturesafety, curve_order_reached=self.curve_order)
        return self.mesh

    def _warn_if_maxh_non_binding(self, maxh: float) -> None:
        """Warn when ``maxh`` (metres) exceeds the geometry itself.

        NGSolve works in metres, so a value meant as millimetres (``maxh=5``)
        is silently ignored and the mesh comes from the curvature settings
        alone -- a refinement study then changes nothing.
        """
        try:
            bb = self.geo.bounding_box
            extent = max(float(bb[1][i] - bb[0][i]) for i in range(3))
        except Exception:
            return
        if extent > 0 and maxh > 2 * extent:
            pr.warning(f"maxh={maxh:g} m is larger than the geometry: it does not limit the mesh",
                       context=f"largest extent {extent:.4g} m",
                       hint=f"maxh is in metres: `maxh={maxh * 1e-3:g}` is {maxh:g} mm.")

    # === Materials ===

    MATERIAL_DEFAULTS = MATERIAL_DEFAULTS

    def set_materials(self, material_config: Dict[str, dict]) -> 'BaseGeometry':
        """Assign material properties to mesh materials (``'*'`` wildcards allowed).

        Each value is a dict with any of ``eps_r``, ``mu_r``, ``sigma`` [S/m]
        and ``tan_delta``; missing keys default to vacuum / lossless.  The
        solver uses eps = eps0*eps_r*(1 - j tan_delta) - j sigma/omega.

        >>> geo.set_materials({'vacuum': {'eps_r': 2.2, 'tan_delta': 2e-3}})
        >>> geo.set_materials({'*': {'sigma': 0.1}})       # every material
        """
        cfg = {}
        for key, val in dict(material_config).items():
            if not isinstance(val, dict):
                raise ValueError(
                    f"Material {key!r}: expected a dict of properties, got {val!r}. "
                    f"(PEC regions are only supported for imported CAD geometry.)")
            d = dict(val)
            if 'epsilon_r' in d and 'eps_r' not in d:
                d['eps_r'] = d.pop('epsilon_r')
            unknown = set(d) - set(self.MATERIAL_DEFAULTS)
            if unknown:
                raise ValueError(f"Material {key!r}: unknown properties {sorted(unknown)}; "
                                 f"use {sorted(self.MATERIAL_DEFAULTS)}.")
            validate_material_properties(key, d)
            cfg[key] = d
        self._materials = cfg
        self._record('set_materials', material_config=material_config)
        return self

    def get_material(self, domain_name: str) -> dict:
        """Material properties of one mesh material (vacuum if unassigned)."""
        return self._lookup_material(domain_name) or dict(self.MATERIAL_DEFAULTS)

    def _lookup_material(self, domain_name: str) -> Optional[dict]:
        """Properties assigned via :meth:`set_materials`, or None if unassigned."""
        import fnmatch
        mats = getattr(self, '_materials', None) or {}
        if not mats:
            return None
        names = [domain_name]
        if '/' in domain_name:                 # assembly / split-domain prefix
            names.append(domain_name.split('/', 1)[1])
        hit = next((v for k, v in mats.items() if '*' not in k and k in names), None)
        if hit is None:                        # exact names win over wildcards
            hit = next((v for k, v in mats.items() if '*' in k
                        and any(fnmatch.fnmatchcase(n, k) for n in names)), None)
        if hit is None:
            return None
        props = dict(self.MATERIAL_DEFAULTS)
        props.update(hit)
        return props

    def _replay_common_op(self, entry: dict) -> bool:
        """Replay a history op defined on BaseGeometry; False if not one."""
        op = entry.get('op')
        if op == 'set_materials':
            self.set_materials(entry.get('material_config') or {})
            return True
        if op == 'generate_mesh':
            self._curve_order_known = entry.get('curve_order_reached')
            self.generate_mesh(maxh=entry.get('maxh'),
                               curve_order=entry.get('curve_order', 3),
                               curvaturesafety=entry.get('curvaturesafety', 2))
            return True
        if op == 'define_ports':
            self.define_ports(**(entry.get('sides') or {}))
            return True
        if op == 'set_local_mesh_refinement':
            self.set_local_mesh_refinement(entry['pattern'], entry['maxh'])
            return True
        return False

    def set_local_mesh_refinement(self, pattern: str, maxh: float) -> 'BaseGeometry':
        """Set a local maximum mesh size on faces/solids matching a name pattern.

        Acts on this geometry's *built* shape (``self.geo``), so for an
        assembly you must call it on the **assembly** (after ``build()``), not
        on a sub-component — the assembly meshes its own glued copy.

        Supports ``*`` wildcards and ``|`` to combine patterns (NGSolve
        boundary-spec style)::

            geo.set_local_mesh_refinement('port*', 0.001)          # all ports
            geo.set_local_mesh_refinement('port*|ceramic', 0.001)  # ports + ceramic

        Matching **faces** get ``face.maxh`` (boundary refinement) and matching
        **solids/materials** get ``solid.maxh`` (volume refinement).  A split
        sub-domain / assembly prefix is ignored when matching, so ``'ceramic'``
        also matches ``'subdomain1/ceramic'`` or ``'geo1/ceramic'``.

        Call before :meth:`generate_mesh`.  The global ``maxh`` still caps the
        rest of the mesh; per-entity ``maxh`` only refines.
        """
        import fnmatch

        if self.geo is None:
            self.build()

        tokens = [t.strip() for t in str(pattern).split('|') if t.strip()]

        def _variants(name):
            if not name:
                return []
            v = [name]
            if '/' in name:                 # strip sub-domain / component prefix
                v.append(name.split('/', 1)[1])
            return v

        def _match(name):
            return any(fnmatch.fnmatchcase(v, t)
                       for v in _variants(name) for t in tokens)

        n_faces = 0
        n_solids = 0
        try:
            solids = list(self.geo.solids)
        except AttributeError:
            solids = []

        if solids:
            seen = set()
            for solid in solids:
                if _match(solid.name):
                    solid.maxh = maxh
                    n_solids += 1
                for face in solid.faces:
                    if face in seen:
                        continue
                    seen.add(face)
                    if _match(face.name):
                        face.maxh = maxh
                        n_faces += 1
        else:
            try:
                for face in self.geo.faces:
                    if _match(face.name):
                        face.maxh = maxh
                        n_faces += 1
            except AttributeError:
                pass

        self.mesh = None  # invalidate
        if n_faces or n_solids:
            live.line('Local mesh size', '', f"maxh {maxh:g} m", f"'{pattern}'",
                      pr.plural(n_faces, 'face') if n_faces else '',
                      pr.plural(n_solids, 'solid') if n_solids else '')
        else:
            pr.warning(f"No face or solid is named '{pattern}': the mesh size is unchanged")
        self._record('set_local_mesh_refinement', pattern=pattern, maxh=maxh)
        return self

    def show(
        self,
        what: Literal["geometry", "mesh", "geo"] = "geometry",
        **kwargs
    ) -> None:
        """Display the geometry or mesh."""
        what = what.lower()

        if what in ("geometry", "geo"):
            if self.geo is None:
                self.build()
            scene = Draw(self.geo, **kwargs)
        elif what == "mesh":
            if self.mesh is None:
                raise ValueError("Mesh not generated. Call generate_mesh() first.")
            # Use NGSolve's Draw for NGSolve Mesh objects
            scene = Draw(self.mesh, **kwargs)
        else:
            raise ValueError(f"Invalid option '{what}'.")

        _display_webgui_fallback(scene)

    @property
    def ports(self) -> List[str]:
        """Get list of port boundary names."""
        if self._ports is None:
            self._ports = list(dict.fromkeys(
                b for b in self.mesh.GetBoundaries() if is_port_name(b)))
        return self._ports

    @property
    def boundaries(self) -> List[str]:
        """Get all boundary names."""
        if self._boundaries is None:
            self._boundaries = list(self.mesh.GetBoundaries())
        return self._boundaries

    @property
    def n_ports(self) -> int:
        """Number of ports."""
        return len(self.ports)

    # === Ports ===

    _SIDES = ('xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax')

    def _outer_faces(self) -> Tuple[list, list]:
        """The faces of the solid as ``(outer, between)``: those that bound one
        solid, and those two solids share."""
        solids = list(getattr(self.geo, 'solids', None) or []) or [self.geo]
        count = {}
        for solid in solids:
            for face in solid.faces:
                count[face] = count.get(face, 0) + 1
        return [f for f, n in count.items() if n == 1], [f for f, n in count.items() if n > 1]

    @staticmethod
    def _apertures(faces: list) -> List[list]:
        """Group faces that touch (share an edge), ordered by position."""
        groups = []
        for face in faces:
            edges = set(face.edges)
            touching = [g for g in groups if g[1] & edges]
            for g in touching:
                groups.remove(g)
            groups.append(([face] + [f for g in touching for f in g[0]],
                           edges.union(*(g[1] for g in touching))))
        return sorted((g[0] for g in groups),
                      key=lambda g: tuple(round(v, 7) for v in min(tuple(f.center) for f in g)))

    def _side_apertures(self, side: str, outer: list) -> List[list]:
        """The flat openings in the end plane of a side such as ``'zmin'``."""
        axis, last = 'xyz'.index(side[0]), side.endswith('max')
        spans = {f: (f.bounding_box[0][axis], f.bounding_box[1][axis]) for f in outer}
        lo, hi = min(s[0] for s in spans.values()), max(s[1] for s in spans.values())
        tol = max(1e-4 * (hi - lo), 5e-7)          # OCC pads its boxes by 1e-7 m
        end = hi if last else lo
        return self._apertures([f for f, (a, b) in spans.items()
                                if abs(a - end) < tol and abs(b - end) < tol])

    @pr.chainable
    def define_ports(self, **sides: Union[bool, str]) -> 'BaseGeometry':
        """Make the flat end faces of the model its ports, and the rest its walls.

        Call :meth:`generate_mesh` afterwards: the mesh is dropped when the ports
        or walls change, and the next solve uses the new one.

        Parameters
        ----------
        xmin, xmax, ymin, ymax, zmin, zmax : bool or str
            The ends of the model that are ports.  ``True`` numbers the port
            (``port1``, ``port2``, ... in the order of this list); a string is its
            name, which starts with ``'port'``.  Several separate openings in one
            end plane are numbered one by one.

        The sides given are all the external ports: any other becomes a wall.  Ports
        between two solids (cuts) stay.  Without a side, the ports stay as they are
        and only the walls are set.

        Outer faces without a name become conducting walls (``'default'``).  Where the
        geometry says which faces conduct (``geo.bc``), other named faces stay as they
        are, such as the open sides of a :class:`MicrostripLine`; where it does not,
        every outer face that is no port conducts.

        A port is one opening filled with one material.  For a microstrip or stripline,
        which hold several, see ``docs/how-to/microstrip.md``; faces named per material
        (``port1_substrate``, ``port1_air``) keep that part of their names.

        >>> geo.define_ports(zmin=True, zmax=True)
        >>> geo.define_ports(xmin='port_in', xmax='port_out')
        >>> geo.generate_mesh(maxh=0.01)
        """
        unknown = sorted(set(sides) - set(self._SIDES))
        if unknown:
            raise TypeError(f"define_ports: unknown side {pr.listed(unknown)}; "
                            f"use {pr.listed(self._SIDES, 'or')}.")
        sides = {s: sides[s] if isinstance(sides[s], str) else True
                 for s in self._SIDES if s in sides and (isinstance(sides[s], str) or sides[s])}
        given = [n for n in sides.values() if isinstance(n, str)]
        for name in given:
            if not is_port_name(name):
                raise ValueError(f"define_ports: the name of a port starts with 'port', "
                                 f"got {name!r}.")
        if self.geo is None:
            self.build()

        outer, between = self._outer_faces()
        taken = {f.name for f in between if is_port_name(f.name)}
        repeated = sorted({n for n in given if given.count(n) > 1 or n in taken})
        if repeated:
            raise ValueError(f"define_ports: the name {pr.listed(repeated)} is used twice.")

        # Decide every name before changing any, so that an error changes nothing
        ports, taken, number = {}, taken | set(given), 1
        for side, wanted in sides.items():
            openings = self._side_apertures(side, outer)
            if not openings:
                raise ValueError(
                    f"define_ports: there is no flat face at {side}. For a CAD import, "
                    "`geo.list_planar_faces()` lists the flat faces and `geo.assign_ports()` "
                    "names them.")
            if isinstance(wanted, str) and len(openings) > 1:
                raise ValueError(f"define_ports: {side} has {len(openings)} separate openings, "
                                 f"which cannot share the name {wanted!r}: use {side}=True.")
            for faces in openings:
                if any(f in ports for f in faces):
                    raise ValueError(f"define_ports: {side} is the same face as another side.")
                name = wanted
                if name is True:
                    while f'port{number}' in taken:
                        number += 1
                    name = f'port{number}'
                    taken.add(name)
                # one name per material (port1_air, port1_substrate) stays so
                parts = {f: f.name.partition('_')[2] if is_port_name(f.name) else ''
                         for f in faces}
                split = all(parts.values()) and len(set(parts.values())) > 1
                ports.update({f: f'{name}_{parts[f]}' if split else name for f in faces})
        if not sides:
            ports = {f: f.name for f in outer if is_port_name(f.name)}

        names = {f: ports.get(f) or ('default' if not f.name or is_port_name(f.name) else f.name)
                 for f in outer}
        walls = list(dict.fromkeys(n for f, n in names.items() if f not in ports))
        bc = self.bc or region_pattern(sorted(walls))
        if 'default' in walls and not re.fullmatch(bc, 'default'):
            bc = f'{bc}|default'
        if (bc == (self.bc or '')
                and all((f.name or 'default') == n and f.name != '' for f, n in names.items())):
            pr.info("the ports and walls are defined like this already")
            return self

        gone = sorted({f.name for f in outer if is_port_name(f.name)} - set(names.values()))
        for face, name in names.items():
            if face in ports:
                face.col = (1, 0, 0)
            elif is_port_name(face.name):
                face.col = (0.7, 0.7, 0.8)
            face.name = name
        self.bc = bc
        self._bc_explicitly_set = True
        self.mesh = None                 # it carries the old names
        self._ports = None
        self._boundaries = None
        still_open = [n for n in walls if not re.fullmatch(bc, n)]
        live.line('Ports', '', ', '.join(dict.fromkeys(ports.values())) or 'none',
                  f"no longer ports: {', '.join(gone)}" if gone else '',
                  f"not conducting: {', '.join(still_open)}" if still_open else '')
        self._record('define_ports', sides=sides)
        return self

    def get_boundary_normal(self, boundary_label: str) -> Optional[np.ndarray]:
        """Calculate outward normal vector for a planar boundary face."""
        nhat = specialcf.normal(3)   # outward on the domain boundary
        integral_n = Integrate(
            nhat, self.mesh, BND,
            definedon=self.mesh.Boundaries(boundary_label)
        )
        face_area = Integrate(
            1, self.mesh, BND,
            definedon=self.mesh.Boundaries(boundary_label)
        )
        if abs(face_area) < 1e-12:
            return None
        normal = np.array(integral_n) / face_area
        return np.round(normal, decimals=6)

    def get_point_on_boundary(self, boundary_label: str) -> Optional[Tuple[float, ...]]:
        """Get coordinates of a vertex on the specified boundary."""
        for bel in self.mesh.Elements(BND):
            if bel.mat == boundary_label:
                vertex_index = bel.vertices[0]
                return tuple(self.mesh[vertex_index].point)
        return None

    def save_step(self, filename: str) -> None:
        """Save geometry to STEP file."""
        self._export('step', filename)

    def save_brep(self, filename: str) -> None:
        """Save geometry to BREP file."""
        self._export('brep', filename)

    def _export(self, format: Literal['step', 'brep', 'stl'], filename: str) -> None:
        """Export geometry to file."""
        if self.geo is None:
            raise ValueError("Geometry not built.")
        
        path = Path(filename)
        config = {
            'step': ('.step', lambda f: self.geo.WriteStep(str(f))),
            'brep': ('.brep', lambda f: self.geo.WriteBrep(str(f))),
            'stl': ('.stl', lambda f: self.geo.WriteSTL(str(f)))
        }
        ext, writer = config[format]
        if path.suffix.lower() != ext:
            path = path.with_suffix(ext)
        path.parent.mkdir(parents=True, exist_ok=True)
        writer(path)
        live.line(f"{format.upper()} file", str(path))

    def _write_step(self, path: Path) -> bool:
        """Write the shape as STEP for other tools. A failure is a warning: the
        project rebuilds the geometry from its history, not from this file."""
        if self.geo is None:
            return False
        try:
            self.geo.WriteStep(str(path))
        except Exception as exc:
            pr.warning("Could not write the STEP file", context=str(path), exc=exc,
                       note="The project itself is saved: only this file is missing.")
            return False
        return True

    def _save_step_and_history(self, project_path) -> None:
        """Save the shape as STEP, with the history that rebuilds it."""
        geo_dir = Path(project_path) / 'geometry'
        geo_dir.mkdir(parents=True, exist_ok=True)
        self._write_step(geo_dir / 'cavsim3d.geometry.step')
        meta = {
            'type': type(self).__name__,
            'module': type(self).__module__,
            'source_link': None,
            'source_filename': 'cavsim3d.geometry.step',
            'source_hash': None,
            'history': self._history,
        }
        with open(geo_dir / 'history.json', 'w') as f:
            json.dump(meta, f, indent=2, default=json_default)

    def print_info(self) -> None:
        """Print detailed geometry information. Automatically builds if needed."""
        if self.geo is None:
            try:
                self.build()
            except Exception:
                pass

        pr.show(self._view_message())

    #: What can be typed on a geometry, for its view.
    _MEMBERS = {'look at': ('show()', "show('mesh')"),
                'next': ('set_materials()', 'generate_mesh()')}

    def _view_items(self) -> List[pr.Item]:
        """The rows of the view that describe the shape."""
        items = []
        if self.geo is not None:
            try:
                lo, hi = self.geo.bounding_box
                items.append(pr.Item('size', aside=' × '.join(
                    f"{(hi[i] - lo[i]) * 1e3:.4g}" for i in range(3)) + ' mm'))
                names = sorted({s.name for s in self.geo.solids if s.name})
                items.append(pr.Item('solids', aside=f"{len(list(self.geo.solids))}"
                                     + (f": {', '.join(names[:8])}" if names else '')
                                     + (', ...' if len(names) > 8 else '')))
            except Exception:
                pass
        return items

    def _view_message(self) -> pr.Message:
        items = [pr.Item('state', aside='not built yet')] if self.geo is None \
            else self._view_items()
        if self.mesh is not None:
            items += [pr.Item('ports', aside=', '.join(map(str, self.ports)) or 'none'),
                      pr.Item('mesh', aside=f"{self.mesh.ne:,} elements · curve order "
                              f"{getattr(self, 'curve_order', 1)}")]
        else:
            items.append(pr.Item('mesh', aside='none yet'))
        items.append(pr.Item(''))
        items += [pr.Item(label, note='  '.join(f'`{n}`' for n in names))
                  for label, names in self._MEMBERS.items()]
        return pr.Message(None, type(self).__name__, (), items)

    # === History system ===

    def _record(self, op: str, **params) -> None:
        """Append an operation to the history log."""
        entry = {
            'op': op,
            'timestamp': datetime.now().isoformat(),
        }
        # Filter out None values for cleaner history
        entry.update({k: v for k, v in params.items() if v is not None})
        self._history.append(entry)

    def get_history(self) -> List[dict]:
        """Return the full operation history."""
        return list(self._history)

    # === Geometry persistence ===

    @staticmethod
    def _file_hash(path: Path) -> str:
        """Compute SHA-256 hash of a file."""
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                h.update(chunk)
        return h.hexdigest()

    def save_geometry(self, project_path: Path) -> None:
        """
        Save geometry files, history, and source link to the project.

        Creates ``project_path/geometry/`` containing:
        - ``source_model.<ext>`` — copy of the original source file
        - ``history.json`` — operation log + source link metadata
        """
        geo_dir = Path(project_path) / 'geometry'
        geo_dir.mkdir(parents=True, exist_ok=True)

        source_hash = None
        source_filename = None

        # Copy original source file if we have one
        if self._source_link is not None:
            src = Path(self._source_link)
            if src.exists():
                source_filename = f'source_model{src.suffix}'
                dest = geo_dir / source_filename
                shutil.copy2(str(src), str(dest))
                source_hash = self._file_hash(dest)
                self._source_hash = source_hash

        # Build history metadata
        meta = {
            'type': self.__class__.__name__,
            'module': self.__class__.__module__,
            'source_link': str(self._source_link) if self._source_link else None,
            'source_filename': source_filename,
            'source_hash': source_hash,
            'history': self._history,
        }

        with open(geo_dir / 'history.json', 'w') as f:
            json.dump(meta, f, indent=2, default=json_default)

    @classmethod
    def load_geometry(cls, project_path: Path, check_source: bool = True) -> 'BaseGeometry':
        """
        Load geometry from a saved project by replaying the operation history.

        Reads ``project_path/geometry/history.json``, dispatches to the
        correct subclass, and reconstructs the geometry.

        ``check_source=False`` skips comparing the saved copy of a CAD file
        with its original (and so never asks, nor writes to the project):
        used when another project is read as an imported part.
        """
        geo_dir = Path(project_path) / 'geometry'
        history_file = geo_dir / 'history.json'

        if not history_file.exists():
            raise FileNotFoundError(
                f"No geometry history found at {history_file}"
            )

        with open(history_file, 'r') as f:
            meta = json.load(f)

        geo_type = meta['type']
        history = meta['history']
        source_link = meta.get('source_link')
        source_filename = meta.get('source_filename')
        source_hash = meta.get('source_hash')

        # Resolve the geometry file path for replay
        # Use the project-local copy stored in geometry/
        source_file = geo_dir / source_filename if source_filename else None

        # Try to import the module stored in history to register the subclass
        if 'module' in meta:
            try:
                import importlib
                importlib.import_module(meta['module'])
            except (ImportError, KeyError):
                pass

        # Dispatch to the correct subclass
        subclass = cls._get_subclass(geo_type)
        if subclass is None:
            raise ValueError(
                f"Unknown geometry type '{geo_type}'. "
                f"Cannot reconstruct geometry."
            )

        geo = subclass._rebuild_from_history(history, project_path, source_file)
        geo._source_link = source_link
        geo._source_hash = source_hash
        geo._history = history

        # Check if source has changed since save; if the saved copy was
        # replaced by the changed file, build the geometry from the new copy.
        if check_source and geo._check_source_link(project_path):
            geo = subclass._rebuild_from_history(history, project_path, source_file)
            geo._source_link = source_link
            geo._source_hash = (geo._file_hash(source_file)
                                if source_file is not None and source_file.exists()
                                else None)
            geo._history = history

        return geo

    @classmethod
    def _get_subclass(cls, type_name: str) -> Optional[type]:
        """Find a BaseGeometry subclass by name (searches all subclasses)."""
        # Lazy import to ensure all standard subclasses are registered if not already
        try:
            from . import primitives  # noqa: F401  (registers the subclasses)
            from . import axisymmetric  # noqa: F401
            from . import importers  # noqa: F401
            from . import assembly  # noqa: F401
        except (ImportError, ValueError):
            pass

        def _search(klass):
            # Check the class itself
            if klass.__name__ == type_name:
                return klass
            # Search subclasses
            for sub in klass.__subclasses__():
                if sub.__name__ == type_name:
                    return sub
                found = _search(sub)
                if found:
                    return found
            return None
            
        return _search(cls)

    @classmethod
    def _rebuild_from_history(
        cls,
        history: List[dict],
        project_path: Path,
        source_file: Optional[Path] = None,
    ) -> 'BaseGeometry':
        """
        Reconstruct a geometry by replaying its history.

        Subclasses override this to handle their specific operations.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not support history-based reconstruction."
        )

    def _check_source_link(self, project_path: Path) -> bool:
        """
        Compare the project's geometry copy against the linked source.

        Interactive behaviour:
        - Source missing  → prompt to break link or keep it
        - Source changed → prompt to update (copy new), keep local, or break link
        - link_broken flag → skip all checks

        When nobody can answer (a script, a notebook run by nbconvert), the
        local copy is used and nothing is written.

        Returns
        -------
        bool
            True if the local copy was replaced by the changed source file
            (the geometry must then be rebuilt from it).
        """
        from cavsim3d.utils.io_utils import ask_choice

        if self._source_link is None:
            return False  # No link — standalone project

        geo_dir = Path(project_path) / 'geometry'
        history_file = geo_dir / 'history.json'

        # Check if link was already broken
        if history_file.exists():
            with open(history_file, 'r') as f:
                meta = json.load(f)
            if meta.get('link_broken', False):
                return False  # Link was broken — skip all checks

        source_path = Path(self._source_link)

        if not source_path.exists():
            pr.warning("The CAD file this project was made from is gone", context=str(source_path),
                       note="It was moved or deleted. The project's own copy is used.")
            choice = ask_choice("[1] stop checking for it  [2] check again next time\nChoice",
                                ("1", "2"), default="2")
            if choice == '1':
                self._break_source_link(history_file)
            return False

        # Source exists — check for changes
        try:
            current_hash = self._file_hash(source_path)
        except Exception as e:
            pr.warning("Could not read the CAD file this project was made from",
                       context=str(source_path), exc=e,
                       note="Whether it changed is unknown. The project's own copy is used.")
            return False
        if self._source_hash is None or current_hash == self._source_hash:
            return False

        pr.warning("The CAD file this project was made from has changed",
                   context=str(source_path),
                   note="The project keeps its own copy, as it was, unless you choose to update.")
        choice = ask_choice("[1] update: take the new file, deleting the mesh and results\n"
                            "[2] keep the project's copy  "
                            "[3] keep it and stop checking\nChoice",
                            ("1", "2", "3"), default="2")
        if choice == '1':
            # Copy new source into project
            source_filename = f'source_model{source_path.suffix}'
            dest = geo_dir / source_filename
            shutil.copy2(str(source_path), str(dest))
            self._source_hash = self._file_hash(dest)
            self._update_link_in_history(geo_dir)
            # The mesh and results belong to the old geometry
            self._delete_project_results(project_path)
            live.line('CAD file', source_path.name, 'updated', 'mesh and results deleted')
            return True
        if choice == '3':
            self._break_source_link(history_file)
        return False

    def _break_source_link(self, history_file: Path) -> None:
        """Stop comparing with the original CAD file (recorded in history.json)."""
        self._source_link = None
        self._source_hash = None
        if history_file.exists():
            with open(history_file, 'r') as f:
                meta = json.load(f)
            meta['link_broken'] = True
            meta['source_link'] = None
            with open(history_file, 'w') as f:
                json.dump(meta, f, indent=2, default=json_default)


    def _update_link_in_history(self, geo_dir: Path) -> None:
        """Update the source_link and source_hash in history.json."""
        history_file = geo_dir / 'history.json'
        if history_file.exists():
            with open(history_file, 'r') as f:
                meta = json.load(f)
            meta['source_link'] = str(self._source_link) if self._source_link else None
            meta['source_hash'] = self._source_hash
            with open(history_file, 'w') as f:
                json.dump(meta, f, indent=2, default=json_default)

    @staticmethod
    def _delete_project_results(project_path: Path) -> None:
        """Delete the mesh and all simulation results from a project directory."""
        result_paths = [
            'matrices.h5', 'snapshots.h5', 'fds', 'mesh',
            'fom', 'foms', 'roms', 'port_modes', 'eigenmode'
        ]
        for name in result_paths:
            p = Path(project_path) / name
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
