# assembly.py
"""Assembly class with hierarchical support and multi-solid output."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import (
    Dict, List, Optional, Union, Tuple, Literal,
    Any, TYPE_CHECKING
)
from enum import Enum, auto
from itertools import combinations
import json
import shutil
from pathlib import Path

from netgen.occ import OCCGeometry, Glue, X, Y, Z, Axis
from ngsolve.webgui import Draw
from ngsolve import Mesh

from .base import BaseGeometry, _display_webgui_fallback

if TYPE_CHECKING:
    from cavsim3d.core.reuse import ImportedModel
import cavsim3d.utils.printing as pr
from cavsim3d.utils.views import table
from cavsim3d.utils.io_utils import json_default
from cavsim3d.utils.names import is_port_name


def _is_netlist_ref(geometry) -> bool:
    """True for a component that references an already-run project."""
    return isinstance(geometry, (str, Path)) or hasattr(geometry, 'project_path')


def _netlist_reference(geometry_type: str, geometry_history):
    """Rebuild a netlist reference recorded by :meth:`Assembly.add`, or None.

    Imported models are restored as :class:`ImportedModel` when their project
    still exists; otherwise the bare path is kept so the netlist still loads and
    the solve reports the missing project clearly.
    """
    if geometry_type == 'ImportedModel':
        path = next((h.get('project_path') for h in (geometry_history or [])
                     if isinstance(h, dict) and h.get('op') == 'import_model'), None)
        if path is None:
            return None
        from cavsim3d.core.reuse import ImportedModel
        mode = next((h.get('mode') for h in geometry_history
                     if isinstance(h, dict) and h.get('op') == 'import_model'), None)
        try:
            return ImportedModel(path, mode=mode or 'copy')
        except FileNotFoundError:
            return str(path)
    if geometry_type in ('str', 'PosixPath', 'WindowsPath', 'Path'):
        return str(geometry_history)
    return None


@dataclass
class Transform3D:
    """3D transformation specification."""
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_center: Optional[Tuple[float, float, float]] = None
    
    def is_identity(self) -> bool:
        return (
            all(abs(t) < 1e-12 for t in self.translation) and
            all(abs(r) < 1e-12 for r in self.rotation)
        )
    
    def compose(self, other: 'Transform3D') -> 'Transform3D':
        """Compose with another transform (self applied first)."""
        return Transform3D(
            translation=tuple(a + b for a, b in zip(self.translation, other.translation)),
            rotation=tuple(a + b for a, b in zip(self.rotation, other.rotation)),
            rotation_center=self.rotation_center or other.rotation_center
        )


def _three(what: str, values) -> Tuple[float, float, float]:
    """*values* as three floats."""
    try:
        x, y, z = (float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"{what} needs three numbers (x, y, z), got {values!r}") from None
    return x, y, z


def _rotate_shape(shape, transform: Transform3D):
    """*shape* turned by the angles of *transform* (degrees, about z, then y, then
    x), around its rotation centre or, without one, the middle of the shape."""
    center = transform.rotation_center
    if center is None:
        lo, hi = shape.bounding_box
        center = tuple((lo[i] + hi[i]) / 2 for i in range(3))
    for axis, angle in zip((Z, Y, X), reversed(transform.rotation)):
        if abs(angle) > 1e-12:
            shape = shape.Rotate(Axis(tuple(center), axis), float(angle))
    return shape


class _Turned(BaseGeometry):
    """A part's shape as it is turned in the assembly, to measure it."""

    def __init__(self, geo):
        super().__init__()
        self.geo = geo

    def build(self) -> None:
        pass


@dataclass
class ComponentEntry:
    """Entry for a component in the assembly."""
    geometry: Union[BaseGeometry, 'Assembly']
    key: str
    base_name: str  # Original name before suffixing
    transform: Transform3D = field(default_factory=Transform3D)
    original_bounds: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]] = None
    aligned_port: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    position: Optional[Tuple[float, float, float]] = None  # add(position=...): it stays there
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # moved by translate()
    # The middle of the two faces that meet the neighbours (part's own coordinates),
    # and whether they are known: those of an imported project that was not solved are not
    ends: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]] = None
    measured: bool = True

    @property
    def copies(self) -> int:
        return int(self.metadata.get('n', 1))

    @property
    def step(self) -> Tuple[float, float, float]:
        """From one copy to the next: its first end is on the last end of the other."""
        if self.ends is None:
            return (0.0, 0.0, 0.0)
        return tuple(b - a for a, b in zip(*self.ends))

    @property
    def placed_bounds(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """The bounds of all its copies in the coordinates of the assembly."""
        t = self.transform.translation
        last = [(self.copies - 1) * s for s in self.step]
        lo, hi = self.original_bounds
        return (tuple(lo[i] + t[i] + min(last[i], 0.0) for i in range(3)),
                tuple(hi[i] + t[i] + max(last[i], 0.0) for i in range(3)))

    @property
    def placed_ends(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """The first end of the first copy and the last end of the last one."""
        t = self.transform.translation
        first, last = self.ends
        return (tuple(first[i] + t[i] for i in range(3)),
                tuple(last[i] + t[i] + (self.copies - 1) * self.step[i] for i in range(3)))

    def measure(self, axis: int) -> None:
        """Take the bounds and the ends along *axis* from the geometry as it is now."""
        if _is_netlist_ref(self.geometry):
            self._measure_import(axis)
            return
        self.original_bounds = lo, hi = self._compute_bounds()
        ends = []
        for at in (lo[axis], hi[axis]):
            end = [(a + b) / 2 for a, b in zip(lo, hi)]
            port = self._port_at(axis, at)
            if port is not None and max(abs(port[i] - end[i])
                                        for i in range(3) if i != axis) > _TOUCH:
                end = list(port)
            end[axis] = at
            ends.append(tuple(end))
        self.ends = tuple(ends)

    def _port_at(self, axis: int, at: float):
        """The middle of the port in the end plane at *at*: a part with something at its
        side joins at its port, not at the middle of its box.  None if there is no port,
        or none that is larger than the others."""
        boxes: Dict[str, list] = {}
        shape = getattr(self.as_placed(), 'geo', None)
        for face in (shape.faces if shape is not None else ()):
            if is_port_name(face.name):
                lo, hi = face.bounding_box
                if hi[axis] - lo[axis] < 1e-6 and abs((lo[axis] + hi[axis]) / 2 - at) < 1e-6:
                    box = boxes.setdefault(face.name, [list(lo), list(hi), 0.0])
                    box[0] = [min(a, lo[i]) for i, a in enumerate(box[0])]
                    box[1] = [max(a, hi[i]) for i, a in enumerate(box[1])]
                    box[2] += face.mass
        found = sorted(boxes.values(), key=lambda box: -box[2])
        if not found or (len(found) > 1 and found[1][2] > 0.99 * found[0][2]):
            return None
        return [(a + b) / 2 for a, b in zip(found[0][0], found[0][1])]

    def _measure_import(self, axis: int) -> None:
        """An imported project has no shape here, but its solve saved where its ports are."""
        from cavsim3d.solvers.netlist_persistence import port_geometry_from_project
        ports = port_geometry_from_project(
            Path(getattr(self.geometry, 'project_path', self.geometry)))
        ends = []
        for side in (-1, 1):
            facing = [g['center'] for g in ports.values() if g.get('center') and g.get('normal')
                      and side * g['normal'][axis] > 0.9]
            if facing:
                ends.append(tuple(max(facing, key=lambda c: side * c[axis])))
        self.measured = len(ends) == 2 and ends[1][axis] > ends[0][axis]
        if self.measured:
            self.ends = tuple(ends)
            self.original_bounds = (tuple(map(min, *ends)), tuple(map(max, *ends)))
        else:
            self.original_bounds, self.ends = ((0, 0, 0), (1, 1, 1)), None

    def place_at(self, translation) -> None:
        self.transform = Transform3D(translation=tuple(float(v) for v in translation),
                                     rotation=self.transform.rotation,
                                     rotation_center=self.transform.rotation_center)

    @property
    def turned(self) -> bool:
        return any(abs(r) > 1e-12 for r in self.transform.rotation)

    def as_placed(self):
        """The geometry, turned as in the assembly (its position is not applied)."""
        shape = getattr(self.geometry, 'geo', None)
        if not self.turned or shape is None:
            return self.geometry
        return _Turned(_rotate_shape(shape, self.transform))

    def __post_init__(self):
        if self.original_bounds is None:
            self.original_bounds = self._compute_bounds()
    
    def _compute_bounds(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        geo = self.as_placed()
        if isinstance(geo, (str, Path)) or hasattr(geo, 'project_path'):
            # Netlist reference to an existing project: see _measure_import
            return ((0, 0, 0), (1, 1, 1))
        if isinstance(geo, Assembly):
            return geo.get_assembly_bounds()
        elif geo.geo is not None:
            # Prefer physical face bounds if available for better alignment
            # Default to Z-axis for the main bounds estimation
            try:
                z_min, z_max = geo.get_physical_bounds('Z')
                x_min, x_max = geo.get_physical_bounds('X')
                y_min, y_max = geo.get_physical_bounds('Y')
                return ((x_min, y_min, z_min), (x_max, y_max, z_max))
            except Exception:
                # Fallback to general bounding box
                try:
                    bb = geo.geo.bounding_box
                    return (tuple(bb[0]), tuple(bb[1]))
                except Exception:
                    pass
        return ((0, 0, 0), (1, 1, 1))
    
    @property
    def is_assembly(self) -> bool:
        """Check if this entry contains a sub-assembly."""
        return isinstance(self.geometry, Assembly)

    @property
    def section(self):
        """What is meshed and solved for this part of a coupled chain: its geometry, or
        a sub-assembly in one piece (an assembly with it as the only part)."""
        if not self.is_assembly:
            return self.geometry
        if not self.geometry._is_built:
            self.geometry.build()
        made = self.__dict__.get('_section')
        if made is None or made[0] is not self.geometry.geo:
            whole = Assembly(main_axis=self.geometry.main_axis)
            whole._announced = True                 # the chain it is part of prints the layout
            whole.add(self.base_name, self.geometry)
            made = self.__dict__['_section'] = (self.geometry.geo, whole)
        return made[1]

    @property
    def size(self) -> Tuple[float, float, float]:
        if self.original_bounds is None:
            return (1.0, 1.0, 1.0)
        pmin, pmax = self.original_bounds
        return tuple(pmax[i] - pmin[i] for i in range(3))
    
    @property
    def centroid(self) -> Tuple[float, float, float]:
        if self.original_bounds is None:
            return (0.5, 0.5, 0.5)
        pmin, pmax = self.original_bounds
        return tuple((pmin[i] + pmax[i]) / 2 for i in range(3))


class ConnectionType(Enum):
    """Type of connection between components."""
    PORT_TO_PORT = auto()
    ADJACENT = auto()


@dataclass  
class Connection:
    """Connection between two components."""
    from_key: str
    to_key: str
    from_port: str = "port2"
    to_port: str = "port1"
    connection_type: ConnectionType = ConnectionType.PORT_TO_PORT
    gap: float = 0.0
    # True when the ports were named by the user (align_port).  Otherwise the
    # coupled (netlist) path joins the ports that face each other along the
    # main axis, whatever their names.
    explicit: bool = False
    # True when from_key was added with before=to_key: its place follows from that
    # of to_key.  Otherwise to_key was added after from_key.
    before: bool = False


# Rotation (degrees about x, y, z) that turns a part end-for-end along an axis.
_FLIP_ROTATION = {'X': (0.0, 180.0, 0.0), 'Y': (0.0, 0.0, 180.0), 'Z': (180.0, 0.0, 0.0)}
_MESH_STRATEGIES = ('auto', 'glued', 'coupled')
# Parts this close along the chain (metres) touch. It covers a position given with
# rounded digits and the accuracy of a CAD file, and is far below any mesh size.
_TOUCH = 1e-6


class Assembly(BaseGeometry):
    """
    Assembly of geometry components with multi-solid output.
    
    Creates a compound geometry where each component remains a separate solid,
    similar to split geometries. Supports automatic positioning, unified port
    naming, and tracks identical components for solver optimization.
    
    Parameters
    ----------
    main_axis : str
        Primary axis for concatenation ('X', 'Y', or 'Z')
    
    Examples
    --------
    **TESLA 9-cell cavity with identical midcells:**
    
    >>> assembly = Assembly(main_axis='Z')
    >>> assembly.add("endcell_l", endcell_l)
    >>> for i in range(7):
    ...     assembly.add("midcell", midcell, after="endcell_l" if i == 0 else "midcell")
    >>> assembly.add("endcell_r", endcell_r, after="midcell")
    >>> assembly.build()
    >>> 
    >>> # Check what was created
    >>> assembly.print_info()
    >>> # Shows: midcell_1, midcell_2, ..., midcell_7 (all identical)
    
    **Resulting structure:**
    - Solids: endcell_l, midcell_1, midcell_2, ..., midcell_7, endcell_r
    - Ports: port1 (external), port2 (interface), ..., port10 (external)
    """
    
    _AXIS_VEC = {'X': X, 'Y': Y, 'Z': Z}
    _AXIS_IDX = {'X': 0, 'Y': 1, 'Z': 2}
    
    def __init__(self, main_axis: Optional[Literal['X', 'Y', 'Z']] = None):
        super().__init__()
        # None means "not chosen": Z is used and the mesh summary says so.
        self.main_axis = (main_axis or 'Z').upper()
        self._main_axis_is_default = main_axis is None

        self._components: Dict[str, ComponentEntry] = {}
        self._component_order: List[str] = []
        self._connections: List[Connection] = []
        
        # Track base names for duplicate detection
        self._base_name_counts: Dict[str, int] = {}
        self._base_name_groups: Dict[str, List[str]] = {}  # base_name -> [key1, key2, ...]
        
        self._layout_computed = False
        self._rows: List[List[int]] = []
        self._is_built = False
        self._built_silently = False      # on reopening: without a word on how parts fit

        # How the parts are meshed: 'auto' glues plain parts into one mesh and
        # couples imported or repeated parts through port modes; 'glued' and
        # 'coupled' force one or the other (see set_mesh_strategy).
        self.mesh_strategy = 'auto'

        # Port and solid information (populated by build())
        self._port_info: Dict[str, Dict] = {}
        self._solid_info: Dict[str, Dict] = {}

        self._record('__init__', main_axis=main_axis)
    
    # =========================================================================
    # Component Management (with duplicate name support)
    # =========================================================================
    
    def add(
        self,
        name: str,
        geometry: Union[BaseGeometry, 'Assembly', str, Path, 'ImportedModel'],
        position: Optional[Tuple[float, float, float]] = None,
        rotation: Optional[Tuple[float, float, float]] = None,
        after: Optional[str] = None,
        before: Optional[str] = None,
        align_port: Optional[str] = None,
        n: int = 1,
        flip: bool = False,
        attach_port: Optional[str] = None,
        **metadata
    ) -> 'Assembly':
        """
        Add a component (geometry, sub-assembly, or existing-project path).

        Duplicate names are allowed and automatically suffixed with _1, _2, etc.
        Components with the same base name are tracked for solver optimization
        (compute once, reuse for identical geometries).

        Parameters
        ----------
        name : str
            Component name (duplicates allowed, will be auto-suffixed)
        geometry : BaseGeometry, Assembly, or str/Path
            Component to add.  A str/Path refers to an already-run project
            folder whose saved results (FOM/ROM) are loaded at concatenation
            time instead of recomputed (netlist reference).
        position : tuple, optional
            Where the origin of the component's own coordinates goes: (x, y, z) in
            metres.  It stays there, and building warns if that leaves a gap or an
            overlap.  Without it the component sits end to end with its neighbour.
        rotation : tuple, optional
            Rotation angles in degrees (rx, ry, rz)
        after : str or (str, float), optional
            Place after this component along main axis (can use base name);
            ``(name, gap)`` leaves a gap in metres between the two
        before : str or (str, float), optional
            Place before this component along main axis (can use base name);
            ``(name, gap)`` as for ``after``
        align_port : str, optional
            Port of THIS component that joins the neighbour
        n : int
            Number of consecutive repetitions of this component (default 1).
            The component is computed ONCE and referenced n times.
        flip : bool
            Turn the component end-for-end along the main axis.
        attach_port : str, optional
            Port of the ``after`` / ``before`` component it joins (default
            ``port2`` after, ``port1`` before)
        **metadata
            Additional metadata

        Returns
        -------
        self : Assembly

        Examples
        --------
        >>> assembly.add("midcell", midcell)           # -> "midcell_1"
        >>> assembly.add("midcell", midcell)           # -> "midcell_2"
        >>> assembly.add("cavity", cavity, n=8)        # 8x, computed once
        >>> assembly.add("hom", "path/to/hom_project") # reuse existing results
        >>> assembly.get_identical_components()
        {'midcell': ['midcell_1', 'midcell_2', 'midcell_3']}
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        place = None if position is None else _three('add(): position', position)
        metadata["n"] = int(n)
        if flip:
            metadata["flip"] = True
            # A geometry part is rotated 180 deg; a coupled (imported) section
            # has no shape to rotate -- its ports swap roles instead.
            if rotation is None and not _is_netlist_ref(geometry):
                rotation = _FLIP_ROTATION[self.main_axis]

        base_name = name
        
        # Generate unique key if name already exists
        if name in self._components or name in self._base_name_counts:
            # This is a duplicate name
            if base_name not in self._base_name_counts:
                # First duplicate - rename the original
                self._rename_first_instance(base_name)
            
            # Increment count and generate new key
            self._base_name_counts[base_name] += 1
            key = f"{base_name}_{self._base_name_counts[base_name]}"
        else:
            # First instance of this name
            key = name
            self._base_name_counts[base_name] = 0  # Will become 1 if duplicated
        
        # Track in base name groups
        if base_name not in self._base_name_groups:
            self._base_name_groups[base_name] = []
        self._base_name_groups[base_name].append(key)
        
        # Build geometry / sub-assemblies on the way in; project references are
        # resolved at concatenation time.
        self._prepare_component(name, geometry)

        entry = ComponentEntry(
            geometry=geometry,
            key=key,
            base_name=base_name,
            transform=Transform3D(rotation=rotation or (0.0, 0.0, 0.0)),
            aligned_port=align_port,
            metadata=metadata,
            position=place,
        )
        
        self._components[key] = entry
        
        # Handle ordering - resolve component and optional gap.  A saved
        # (name, gap) comes back from history.json as a list.
        gap = 0.0
        if isinstance(after, (tuple, list)):
            ref_after, gap = after
        else:
            ref_after = after
            
        if isinstance(before, (tuple, list)):
            ref_before, gap = before
        else:
            ref_before = before

        resolved_after = self._resolve_component_ref(ref_after) if ref_after else None
        resolved_before = self._resolve_component_ref(ref_before) if ref_before else None
        explicit = align_port is not None or attach_port is not None
        if attach_port is not None and resolved_after is None and resolved_before is None:
            raise ValueError("attach_port needs after= or before= (the part it joins)")

        if resolved_after is not None:
            idx = self._component_order.index(resolved_after) + 1
            self._component_order.insert(idx, key)
            
            self._connections.append(Connection(
                from_key=resolved_after,
                to_key=key,
                from_port=attach_port or 'port2',
                to_port=align_port or 'port1',
                gap=float(gap),
                explicit=explicit,
            ))
            
        elif resolved_before is not None:
            idx = self._component_order.index(resolved_before)
            self._component_order.insert(idx, key)
            
            self._connections.append(Connection(
                from_key=key,
                to_key=resolved_before,
                from_port=align_port or 'port2',
                to_port=attach_port or 'port1',
                gap=float(gap),  # distance from.port2 -> to.port1, as for 'after'
                explicit=explicit,
                before=True,
            ))
        else:
            self._component_order.append(key)
        
        self._changed()
        self._record(
            'add',
            name=name,
            geometry_type=type(geometry).__name__,
            geometry_history=(str(geometry) if isinstance(geometry, (str, Path))
                              else geometry.get_history()),
            position=position,
            rotation=rotation,
            after=after,
            before=before,
            align_port=align_port,
            attach_port=attach_port,
            **metadata
        )

        return self
    
    def _rename_first_instance(self, base_name: str) -> None:
        """Rename the first instance of a component when duplicates are added."""
        if base_name not in self._components:
            return
        
        # The first instance needs to be renamed to base_name_1
        old_key = base_name
        new_key = f"{base_name}_1"
        
        # Update component entry
        entry = self._components[old_key]
        entry.key = new_key
        
        # Move in dict
        self._components[new_key] = entry
        del self._components[old_key]
        
        # Update order list
        idx = self._component_order.index(old_key)
        self._component_order[idx] = new_key
        
        # Update connections
        for conn in self._connections:
            if conn.from_key == old_key:
                conn.from_key = new_key
            if conn.to_key == old_key:
                conn.to_key = new_key
        
        # Update base name groups
        if base_name in self._base_name_groups:
            self._base_name_groups[base_name] = [
                new_key if k == old_key else k 
                for k in self._base_name_groups[base_name]
            ]
        
        # Set count to 1 (next will be _2)
        self._base_name_counts[base_name] = 1
    
    def _resolve_component_ref(self, ref: str) -> Optional[str]:
        """
        Resolve a component reference (base name or full key) to actual key.
        
        If ref is a base name with multiple instances, returns the last one.
        """
        if ref is None:
            return None
        
        # Direct match
        if ref in self._components:
            return ref
        
        # Try as base name - return last instance
        if ref in self._base_name_groups and self._base_name_groups[ref]:
            return self._base_name_groups[ref][-1]

        raise ValueError(f"Component '{ref}' not found")
    
    def get_identical_components(self) -> Dict[str, List[str]]:
        """
        Get groups of components that share the same base name (geometry).
        
        These components are candidates for solver optimization - compute
        the solution once and reuse for all identical instances.
        
        Returns
        -------
        dict
            {base_name: [key1, key2, ...]} for groups with more than one member
        """
        return {
            name: keys for name, keys in self._base_name_groups.items()
            if len(keys) > 1
        }
    
    def get_components_by_base_name(self, base_name: str) -> List[str]:
        """Get all component keys with a given base name."""
        return self._base_name_groups.get(base_name, [])
    
    # =========================================================================
    # Connection and Layout Methods (unchanged logic, updated for new structure)
    # =========================================================================
    
    def connect(
        self,
        name: str,
        geometry: Union[BaseGeometry, 'Assembly'],
        to_component: str,
        from_port: str = "port1",
        to_port: str = "port2",
        rotation: Optional[Tuple[float, float, float]] = None,
        gap: float = 0.0,
        **metadata
    ) -> 'Assembly':
        """Add ``geometry`` right after ``to_component``, joined port to port.

        The new component's ``from_port`` meets ``to_component``'s
        ``to_port``, ``gap`` metres apart.  Same as
        ``add(name, geometry, after=(to_component, gap), align_port=from_port,
        attach_port=to_port)``.
        """
        return self.add(name, geometry, rotation=rotation,
                        after=(self._resolve_component_ref(to_component), gap),
                        align_port=from_port, attach_port=to_port, **metadata)
    
    def replace(
        self,
        ref: str,
        geometry: Union[BaseGeometry, 'Assembly', str, Path, 'ImportedModel'],
        n: int = 1,
        flip: bool = False,
    ) -> 'Assembly':
        """Swap the geometry of an existing component, keeping its place in the chain.

        ``ref`` is a component key or a base name that belongs to exactly one
        component.  The new component takes over the old one's position in the
        order and its connections.
        """
        key = ref if ref in self._components else None
        if key is None:
            group = self._base_name_groups.get(ref, [])
            if len(group) > 1:
                raise ValueError(
                    f"'{ref}' names {len(group)} components ({group}); replace one "
                    "of them by its key.")
            key = group[0] if group else None
        if key is None:
            raise KeyError(f"Component '{ref}' not found")
        if n < 1:
            raise ValueError("n must be >= 1")

        old = self._components[key]
        # A rotation by rotate() stays; that of flip=True follows the new part
        turn = int(flip and not _is_netlist_ref(geometry)) - int(bool(old.metadata.get('flip')))
        rotation = tuple(r + turn * f for r, f in zip(old.transform.rotation,
                                                      _FLIP_ROTATION[self.main_axis]))
        self._prepare_component(key, geometry)

        metadata = {**old.metadata, 'n': int(n)}
        metadata.pop('flip', None)
        if flip:
            metadata['flip'] = True
        self._components[key] = ComponentEntry(
            geometry=geometry,
            key=key,
            base_name=old.base_name,
            transform=Transform3D(rotation=rotation,
                                  rotation_center=old.transform.rotation_center),
            aligned_port=old.aligned_port,
            metadata=metadata,
            position=old.position,
            offset=old.offset,
        )
        self._changed()
        self._record(
            'replace',
            ref=ref,
            geometry_type=type(geometry).__name__,
            geometry_history=(str(geometry) if isinstance(geometry, (str, Path))
                              else geometry.get_history()),
            n=int(n),
            flip=bool(flip),
        )
        return self

    def _changed(self) -> None:
        """The parts or their places changed: the shape and mesh are made again."""
        self._layout_computed = False
        self._is_built = False
        self.geo = None
        self.mesh = None

    def _prepare_component(self, name: str, geometry) -> None:
        """Build a component on the way in, as add() does."""
        if _is_netlist_ref(geometry):
            return  # existing-project reference; resolved at concatenation time
        if geometry is self:
            raise ValueError("An assembly cannot be a part of itself")
        if isinstance(geometry, Assembly):
            if not geometry._is_built:
                geometry.build()
        elif geometry.geo is None:
            try:
                geometry.build()
            except Exception as e:
                raise ValueError(f"Geometry '{name}' not built and auto-build failed: "
                                 f"{e}. Call build() first.") from e

    # =========================================================================
    # Mesh strategy and layout summary
    # =========================================================================

    def set_main_axis(self, axis: str) -> 'Assembly':
        """Axis along which the parts are chained ('X', 'Y' or 'Z')."""
        axis = str(axis).upper()
        if axis not in self._AXIS_IDX:
            raise ValueError(f"main axis must be 'X', 'Y' or 'Z', got {axis!r}")
        self.main_axis = axis
        self._main_axis_is_default = False
        self._changed()
        self._record('set_main_axis', axis=axis)
        return self

    def set_mesh_strategy(self, strategy: str) -> 'Assembly':
        """Choose how the parts are meshed.

        ``'auto'`` (default): plain parts are glued into one conformal mesh;
        if any part is an imported project or is repeated (``n > 1``), every
        unique part is meshed and solved on its own and the parts are joined
        through their port modes.  ``'glued'`` / ``'coupled'`` force one of
        the two.
        """
        strategy = str(strategy).lower()
        if strategy not in _MESH_STRATEGIES:
            raise ValueError(f"mesh strategy must be one of {_MESH_STRATEGIES}, "
                             f"got {strategy!r}")
        self.mesh_strategy = strategy
        self._layout_computed = False            # coupled parts stand end to end
        self._record('set_mesh_strategy', strategy=strategy)
        return self

    def resolved_mesh_strategy(self) -> Tuple[str, str]:
        """``('glued' | 'coupled', reason)`` for the current parts."""
        imported = [e.key for e in self._components.values() if _is_netlist_ref(e.geometry)]
        repeated = [f"{e.key} (n={e.metadata.get('n')})" for e in self._components.values()
                    if int(e.metadata.get('n', 1)) > 1]
        if self.mesh_strategy == 'glued':
            if imported or repeated:
                raise ValueError(
                    "mesh strategy 'glued' needs every part as geometry, once: "
                    + "; ".join(filter(None, [
                        f"imported: {imported}" if imported else "",
                        f"repeated: {repeated}" if repeated else ""]))
                    + ". Use 'coupled', or add the copies one by one.")
            return 'glued', "set with set_mesh_strategy('glued')"
        if self.mesh_strategy == 'coupled':
            return 'coupled', "set with set_mesh_strategy('coupled')"
        if imported or repeated:
            why = []
            if imported:
                why.append(f"imported: {', '.join(imported)}")
            if repeated:
                why.append(f"repeated: {', '.join(repeated)}")
            return 'coupled', "; ".join(why)
        return 'glued', "all parts are geometry, each used once"

    def describe_layout(self) -> str:
        """The chain as it will be meshed: axis, parts in order, mesh strategy."""
        return pr.render(self._layout_message(None))

    def _layout_rows(self) -> List[pr.Item]:
        """The parts in list order, each with its place along the main axis."""
        idx = self._AXIS_IDX[self.main_axis]
        try:
            self.compute_layout()
        except Exception:
            pass
        rows = []
        placed = True             # until an imported project that was not solved yet
        for i, key in enumerate(self._component_order, 1):
            e = self._components[key]
            n = e.copies
            extra = (f" ×{n}" if n > 1 else "") + (", flipped" if e.metadata.get('flip') else "")
            imported = "imported project" if _is_netlist_ref(e.geometry) else ""
            placed = placed and e.measured
            if placed:
                lo, hi = (bound[idx] for bound in e.placed_bounds)
                where = f"{self.main_axis.lower()} from {lo:.4g} to {hi:.4g} m"
            else:
                where = "" if imported else "after it"
            where = " · ".join(filter(None, (where, imported)))
            rows.append(pr.Item(f"{i}. {key}{extra}", aside=where))
        return rows

    def _layout_context(self) -> Tuple[str, str]:
        default = " (default)" if self._main_axis_is_default else ""
        return (f"Main axis: {self.main_axis}{default}",
                f"Mesh strategy: {self.resolved_mesh_strategy()[0]}")

    def _layout_message(self, level) -> pr.Message:
        strategy, why = self.resolved_mesh_strategy()
        explain = {'glued': "One conformal mesh of all parts",
                   'coupled': "Each unique part is meshed and solved on its own, and joined "
                              "through its port modes"}[strategy]
        return pr.Message(level, "Layout of the chain", self._layout_context(),
                          self._layout_rows(), note=f"{explain} ({why}).")

    def remove(self, ref: str) -> 'Assembly':
        """Remove a component by key or base name (removes all instances if base name)."""
        keys_to_remove = []
        
        if ref in self._components:
            keys_to_remove = [ref]
        elif ref in self._base_name_groups:
            keys_to_remove = list(self._base_name_groups[ref])
        else:
            raise KeyError(f"Component '{ref}' not found")
        
        for key in keys_to_remove:
            entry = self._components[key]
            base_name = entry.base_name
            
            del self._components[key]
            self._component_order.remove(key)
            self._connections = [
                c for c in self._connections 
                if c.from_key != key and c.to_key != key
            ]
            
            # Update base name tracking
            if base_name in self._base_name_groups:
                self._base_name_groups[base_name].remove(key)
                if not self._base_name_groups[base_name]:
                    del self._base_name_groups[base_name]
                    del self._base_name_counts[base_name]
        
        self._changed()
        
        self._record('remove', ref=ref)
        
        return self

    def _movable(self, ref: str, what: str) -> ComponentEntry:
        entry = self._components[self._resolve_component_ref(ref)]
        if self.resolved_mesh_strategy()[0] == 'coupled':
            raise ValueError(f"'{ref}' cannot be {what}: the parts of this chain are coupled "
                             "through their port modes, which decide where they sit.")
        return entry

    def rotate(
        self,
        ref: str,
        angles: Tuple[float, float, float],
        center: Optional[Tuple[float, float, float]] = None
    ) -> 'Assembly':
        """Turn a glued part by ``angles`` (degrees about x, y and z).

        It turns about z first, then y, then x, around ``center`` (metres, in the
        part's own coordinates) or, without it, around its middle.  The angles of
        several calls add up, and the last call's ``center`` holds for all of them.
        The parts joined to it are placed against the turned part.  Call
        :meth:`generate_mesh` afterwards.
        """
        entry = self._movable(ref, 'rotated')
        angles = _three('rotate(): angles', angles)
        center = None if center is None else _three('rotate(): center', center)
        entry.transform = Transform3D(
            translation=entry.transform.translation,
            rotation=tuple(c + a for c, a in zip(entry.transform.rotation, angles)),
            rotation_center=center
        )
        self._changed()
        self._record('rotate', ref=ref, angles=angles, center=center)
        return self

    def translate(self, ref: str, offset: Tuple[float, float, float]) -> 'Assembly':
        """Move a glued part by ``offset`` (metres) from its place in the chain.

        The parts that follow it move along.  Call :meth:`generate_mesh` afterwards.
        """
        entry = self._movable(ref, 'moved')
        offset = _three('translate(): offset', offset)
        entry.offset = tuple(a + b for a, b in zip(entry.offset, offset))
        self._changed()
        self._record('translate', ref=ref, offset=offset)
        return self

    # =========================================================================
    # Index-based Access
    # =========================================================================
    
    def __getitem__(self, key: Union[str, int]) -> ComponentEntry:
        """Access component by key, base name, or index."""
        if isinstance(key, int):
            if key < 0 or key >= len(self._component_order):
                raise IndexError(f"Index {key} out of range")
            key = self._component_order[key]
        else:
            key = self._resolve_component_ref(key)
        
        return self._components[key]
    
    def __len__(self) -> int:
        return len(self._components)
    
    def __iter__(self):
        return iter(self._component_order)
    
    def __contains__(self, ref: str) -> bool:
        try:
            self._resolve_component_ref(ref)
            return True
        except (KeyError, ValueError):
            return False
    
    @property
    def keys(self) -> List[str]:
        return list(self._component_order)
    
    @property
    def components(self) -> Dict[str, ComponentEntry]:
        return dict(self._components)

    # =========================================================================
    # Layout Computation
    # =========================================================================

    def compute_layout(self, glued: Optional[bool] = None) -> 'Assembly':
        """Place every part.

        A part added with ``position=`` stays there, and the first one sits at its own
        origin.  The others stand end to end in list order, with the gap asked for:
        after the part before them, or before the part after them if they hang on one
        placed further along.  :meth:`translate` moves a part from that place.
        Across the main axis, the ports that meet are placed middle on middle.
        ``glued``: as one shape, whatever the mesh strategy (:meth:`build`).
        """
        if self._layout_computed or not self._components:
            return self
        order, axis = self._component_order, self._AXIS_IDX[self.main_axis]
        entries = [self._components[key] for key in order]
        for entry in entries:
            entry.measure(axis)

        n = len(entries)
        positions = [entry.position for entry in entries]
        offsets = [entry.offset for entry in entries]
        gaps = [0.0] + [next((c.gap for c in self._connections
                              if {c.from_key, c.to_key} == {a, b}), 0.0)
                        for a, b in zip(order, order[1:])]
        if not glued and self.mesh_strategy != 'glued' \
                and self.resolved_mesh_strategy()[0] == 'coupled':
            # joined port to port, wherever they were to be placed
            positions, offsets, gaps = [None] * n, [(0.0, 0.0, 0.0)] * n, [0.0] * n

        def place(i, other=None):
            """Part i at its own position, or end to end with the part *other*."""
            to = list(positions[i] or (0.0, 0.0, 0.0))
            entry = entries[i]
            if other is not None:
                entry.place_at((0.0, 0.0, 0.0))
                (first, last), (first_other, last_other) = (
                    e.placed_ends if e.measured else e.placed_bounds
                    for e in (entry, entries[other]))
                here, there = (first, last_other) if other < i else (last, first_other)
                to = [b - a for a, b in zip(here, there)]
                if not (entry.measured and entries[other].measured):       # for a drawing
                    to = [0.0 if k != axis else v for k, v in enumerate(to)]
                to[axis] += gaps[i] if other < i else -gaps[other]
            entry.place_at(a + b for a, b in zip(to, offsets[i]))

        sides = self._neighbours(positions)
        for i in range(n):
            if sides[i] == 0:
                place(i)
        for i in reversed(range(n)):
            if sides[i] > 0:
                place(i, i + 1)
        for i in range(n):
            if sides[i] < 0:
                place(i, i - 1)

        self._rows = []                 # the parts placed one against the other
        for i in range(n):
            if i and (sides[i] < 0 or sides[i - 1] > 0):
                self._rows[-1].append(i)
            else:
                self._rows.append([i])

        # Where two rows meet, a difference that is only rounding is closed: the
        # parts would not become one mesh.
        spans = [[bound[axis] for bound in entry.placed_bounds] for entry in entries]
        shift = 0.0
        for row, following in zip(self._rows, self._rows[1:]):
            gap = spans[following[0]][0] - spans[row[-1]][1]
            shift = shift - gap if abs(gap) <= _TOUCH else 0.0
            if shift:
                for i in following:
                    to = list(entries[i].transform.translation)
                    to[axis] += shift
                    entries[i].place_at(to)

        self._layout_computed = True
        return self

    def _neighbours(self, positions) -> List[int]:
        """Which part each one is placed against, in list order: -1 the one before it,
        +1 the one after it, 0 none, as it has a place of its own."""
        index = {key: i for i, key in enumerate(self._component_order)}
        named = {}                      # part -> the one its after= or before= names
        for c in self._connections:
            part, other = (c.from_key, c.to_key) if c.before else (c.to_key, c.from_key)
            named[index[part]] = index[other]

        def anchor(i):
            """The part placed by position= that part i hangs on, if any."""
            while positions[i] is None and i in named:
                i = named[i]
            return None if positions[i] is None else i

        anchors = [anchor(i) for i in range(len(index))]
        for i, j in enumerate(anchors):
            if j is not None and j > i:                     # what stands between hangs on it too
                anchors[i:j] = [j if a is None else a for a in anchors[i:j]]
        sides = [0 if j == i else 1 if j is not None and j > i else -1
                 for i, j in enumerate(anchors)]
        if anchors[0] is None:
            sides[0] = 0
        return sides

    # =========================================================================
    # Build - Multi-solid Assembly
    # =========================================================================
    
    def build(self) -> None:
        """
        Build multi-solid geometry from all components.
        
        Creates a compound where each component is a separate solid with:
        - Solid named after component key (e.g., 'midcell_1', 'midcell_2')
        - Sequential port naming (port1, port2, ...) along main axis
        - Interface ports (where solids meet) shared between adjacent components
        - External ports at assembly ends
        - All other faces named 'wall'
        """
        if not self._components:
            raise ValueError("No components in assembly")
        
        # The layout measures the sub-assemblies, so build them first
        for entry in self._components.values():
            if _is_netlist_ref(entry.geometry):
                raise ValueError(pr.error_text(
                    f"'{entry.key}' is an imported project: it has results, but no shape that "
                    f"could be glued to other parts",
                    hint="Add it to the chain itself, not to an assembly inside the chain."))
            if getattr(entry.geometry, 'qtem_conductor_bbnd', None):
                raise ValueError(pr.error_text(
                    f"'{entry.key}' cannot be glued to other parts: its strip and ground are "
                    f"conductors, but not its outer faces, and gluing makes every face a wall",
                    hint="`asm.set_mesh_strategy('coupled')` solves each part on its own and "
                         "joins them through their port modes."))
            if entry.is_assembly and not entry.geometry._is_built:
                entry.geometry.build()

        self._layout_computed = False
        self.compute_layout(glued=True)

        # Collect transformed shapes.
        #
        # Each component's solids keep the material names they were assigned
        # (e.g. 'vacuum', 'ceramic'), prefixed with the component key.  The
        # prefix keeps solids from different components distinct — so they are
        # never merged — while preserving the per-solid materials, so a
        # component's dielectric properties survive into the assembly mesh.
        # Materials are therefore persistent across builds and only change
        # when the component itself is re-assigned.
        shapes = []
        shape_keys = []  # Track which key each shape belongs to

        for key in self._component_order:
            copies = self._placed_shapes(self._components[key])
            for shape in copies:
                self._prefix_solid_materials(shape, key)
            shapes.append(copies[0] if len(copies) == 1 else OCCGeometry(copies).shape)
            shape_keys.append(key)

        report = not getattr(self, '_replaying', False)
        if report:
            self._report_unmet_ports(shapes)

        # Create multi-solid compound
        if len(shapes) == 1:
            self.geo = shapes[0]
        else:
            # OCCGeometry(list) glues coincident faces but keeps the solid
            # domains (and their distinct material names) separate.
            self.geo = OCCGeometry(shapes).shape

        # Name solids and setup boundaries
        self._name_solids(shape_keys)
        self._setup_boundaries(shapes)
        if report:
            if len(self._rows) > 1:
                self._report_misfits(shapes)
            self._report_steps()

        self._is_built = True
        self._built_silently = not report
        self._record('build')

    def _report_unmet_ports(self, shapes) -> None:
        """Warn where a port named with align_port= or attach_port= is not at the end
        that meets the neighbour: glued parts are placed end to end, as they are drawn."""
        axis, unmet = self._AXIS_IDX[self.main_axis], []
        for c in self._connections:
            ends = (c.from_key, c.from_port, 1, c.to_key), (c.to_key, c.to_port, 0, c.from_key)
            for key, port, end, other in ends if c.explicit else ():
                at = self._components[key].placed_bounds[end][axis]
                faces = shapes[self._component_order.index(key)].faces
                if not any(f.name == port and abs(f.center[axis] - at) <= _TOUCH for f in faces):
                    unmet.append(pr.Item(key, aside=f"{port} is not at the end that meets {other}"))
        if unmet:
            pr.warning("Parts are not joined at the ports named for them", items=unmet,
                       note="Glued parts stand end to end, as they are drawn.",
                       hint="`flip=True` turns a part end for end.")

    def _report_misfits(self, shapes) -> None:
        """Warn where parts placed by position= overlap, or stand apart from the rest."""
        order, axis = self._component_order, self._AXIS_IDX[self.main_axis]
        boxes = [shape.bounding_box for shape in shapes]
        row_of = [r for r, row in enumerate(self._rows) for _ in row]
        piece = list(row_of)                        # parts of one number hold together

        def join(i, j):
            old, new = piece[j], piece[i]
            piece[:] = [new if p == old else p for p in piece]

        def apart(i, j):
            """How far two parts are apart along x, y and z (< 0: their boxes overlap)."""
            (lo, hi), (lo2, hi2) = boxes[i], boxes[j]         # each 1e-7 m too wide all round
            return [max(lo2[k] - hi[k], lo[k] - hi2[k]) + 2e-7 for k in range(3)]

        def mm(length):
            return f"{pr.format_number(float(f'{length * 1e3:.3g}'))} mm"

        items, headline, note = [], [], []
        for i, j in combinations(range(len(order)), 2):
            if row_of[i] != row_of[j] and max(apart(i, j)) < -_TOUCH:
                common = shapes[i].Move((0, 0, 0)) * shapes[j].Move((0, 0, 0))
                if len(common.solids):
                    lo, hi = common.bounding_box
                    items.append(pr.Item(order[j], aside=f"{mm(hi[axis] - lo[axis])} into {order[i]}"))
                    join(i, j)
        if items:
            headline.append("overlap")
            note.append("The volume that two parts share is meshed once, as part of one of them.")

        owner = {}
        for solid in self.geo.solids:
            part = next(i for i, key in enumerate(order) if solid.name.startswith(f'{key}/'))
            for face in solid.faces:
                join(owner.setdefault(face, part), part)
        loose = sorted(set(piece) - {piece[0]})
        for p in loose:
            gap, i, j = min((sum(max(d, 0.0) ** 2 for d in apart(i, j)) ** 0.5, i, j)
                            for i in range(len(order)) for j in range(len(order))
                            if piece[i] == p != piece[j])
            items.append(pr.Item(order[i], aside=f"{mm(gap)} from {order[j]}"))
        if loose:
            headline.append("leave a gap")
            note.append("Parts are connected only where they share a face.")
        if items:
            pr.warning(f"Parts placed by `position=` {' and '.join(headline)}", items=items,
                       context=f"main axis {self.main_axis}", note=' '.join(note),
                       hint="Give `after=` in place of `position=` to put a part end to end with "
                            "another, or `after=(name, gap)` for a gap in metres.")

    def generate_mesh(self, maxh=None, curve_order: int = 3, curvaturesafety: float = 2.0) -> Mesh:
        """
        Mesh the assembly and print its layout (axis, part order, mesh strategy).

        Glued: one conformal mesh of all parts, with per-component refinement.
        Coupled: every unique geometry part gets its own mesh (the parts are
        solved one by one and joined through their port modes); returns None.
        """
        if not getattr(self, '_replaying', False) and not self._announced:
            layout = self._layout_message('info')
            pr.notice(layout.headline, context=layout.context, items=layout.items,
                      note=layout.note)
        strategy, _ = self.resolved_mesh_strategy()
        if strategy == 'coupled':
            spaced = {c.from_key if c.before else c.to_key for c in self._connections if c.gap}
            moved = [key for key, e in self._components.items()
                     if e.position is not None or any(e.offset) or key in spaced
                     or (e.turned and not e.metadata.get('flip'))]
            if moved:
                pr.warning(f"The place given for {pr.listed(moved)} is not used",
                           note="These parts are coupled through their port modes: they stand "
                                "end to end, as they were solved.",
                           hint="`asm.set_mesh_strategy('glued')` meshes the parts as placed, if "
                                "each is geometry and used once.")
            seen = set()
            for entry in self._components.values():
                part = entry.section
                if _is_netlist_ref(part) or id(part) in seen:
                    continue
                seen.add(id(part))
                part._mesh_subject = entry.base_name
                if maxh is not None or getattr(part, 'mesh', None) is None:
                    part.generate_mesh(maxh=maxh, curve_order=curve_order,
                                       curvaturesafety=curvaturesafety)
            self._record('generate_mesh', maxh=maxh, curve_order=curve_order,
                         curvaturesafety=curvaturesafety)
            return None

        given_place = len(self._rows) > 1 or any(c.explicit for c in self._connections)
        if self.geo is None or (given_place and self._built_silently
                                and not getattr(self, '_replaying', False)):
            self.build()

        # Apply per-component maxh if available
        solids = list(self.geo.solids)
        if len(solids) == sum(e.copies for e in self._components.values()):
            for solid in solids:
                entry = self._components.get((solid.name or '').split('/', 1)[0])
                comp_maxh = getattr(getattr(entry, 'geometry', None), 'maxh', None)
                if comp_maxh:
                    solid.maxh = comp_maxh
        
        # Call base generate_mesh which will create OCCGeometry(self.geo)
        # and respect the per-solid maxh settings.
        return super().generate_mesh(maxh=maxh, curve_order=curve_order, curvaturesafety=curvaturesafety)
    
    def _prefix_solid_materials(self, shape, key: str) -> None:
        """Prefix every solid's material name in *shape* with the component key.

        Preserves each solid's existing material (e.g. ``vacuum``, ``ceramic``)
        as ``"{key}/{material}"`` so component materials survive into the
        assembly mesh while staying distinct per component.

        Idempotent: a solid already carrying this component's prefix is left
        untouched, so repeated :meth:`build` calls never stack prefixes.
        """
        prefix = f"{key}/"
        try:
            solids = list(shape.solids)
        except AttributeError:
            solids = []

        if solids:
            for solid in solids:
                name = solid.name or 'solid'
                if not name.startswith(prefix):
                    solid.mat(prefix + name)
        else:
            try:
                name = shape.name or 'solid'
                if not name.startswith(prefix):
                    shape.mat(prefix + name)
            except Exception:
                pass

    def _name_solids(self, shape_keys: List[str]) -> None:
        """Name each solid in the geometry based on component keys.

        Each assembly component may contain multiple mesh solids (e.g. after
        PEC subtraction).  All solids belonging to the same component are
        given the same material name so the solver treats each component as
        a single domain.
        """
        self._solid_info = {}
        axis_idx = self._AXIS_IDX[self.main_axis]

        try:
            solids = list(self.geo.solids)
        except AttributeError:
            # Single solid
            key = shape_keys[0]
            entry = self._components[key]
            self.geo.mat(key)
            self._solid_info[key] = {
                'material': key,
                'base_name': entry.base_name,
                'position': 0,
                'bounds': None,
                'is_identical': False,
            }
            return

        # Compute bounding box for each component along the main axis
        component_ranges = []
        for key in shape_keys:
            entry = self._components[key]
            lo, hi = (bound[axis_idx] for bound in entry.placed_bounds)
            component_ranges.append((lo, hi, key))

        # Sort components along main axis
        component_ranges.sort(key=lambda x: (x[0] + x[1]) / 2)

        # Assign each mesh solid to the component whose range contains it.
        # Solid names are prefixed with the component key so the solver can
        # map mesh materials back to their owning component while preserving
        # per-solid material distinctions for CoefficientFunction assembly.
        def get_solid_center(solid):
            bb = solid.bounding_box
            return (bb[0][axis_idx] + bb[1][axis_idx]) / 2

        # domain_materials: component_key -> [mesh_material_name, ...]
        self._domain_materials: Dict[str, List[str]] = {key: [] for _, _, key in component_ranges}
        known_keys = {key for _, _, key in component_ranges}

        for solid in solids:
            name = solid.name or ''
            prefix = name.split('/', 1)[0] if '/' in name else ''

            if prefix in known_keys:
                # Solid already carries its component prefix and material:
                # keep it verbatim so materials are persistent across builds.
                best_key = prefix
                mat_name = name
            else:
                # Fallback: assign to the component whose axial range contains
                # the solid centre, then prefix its (preserved) material name.
                center = get_solid_center(solid)
                best_key = None
                best_dist = float('inf')
                for lo, hi, key in component_ranges:
                    if lo - 0.01 <= center <= hi + 0.01:
                        best_key = key
                        break
                    mid = (lo + hi) / 2
                    dist = abs(center - mid)
                    if dist < best_dist:
                        best_dist = dist
                        best_key = key
                orig_name = name if name else 'solid'
                mat_name = f"{best_key}/{orig_name}"
                solid.mat(mat_name)

            if mat_name not in self._domain_materials[best_key]:
                self._domain_materials[best_key].append(mat_name)

        # Print domain material mapping
        for key, mats in self._domain_materials.items():
            pr.info(f"materials of {key}: {', '.join(mats)}")

        # Store component-level info
        for lo, hi, key in component_ranges:
            entry = self._components[key]
            self._solid_info[key] = {
                'material': key,
                'base_name': entry.base_name,
                'position': (lo + hi) / 2,
                'bounds': (lo, hi),
                'is_identical': len(self._base_name_groups.get(entry.base_name, [])) > 1,
                'mesh_materials': self._domain_materials[key],
            }

    def define_ports(self, **sides) -> 'Assembly':
        """Not for an assembly: its ports are those of its parts."""
        raise TypeError("The ports of an assembly are those of its parts: call "
                        "`define_ports()` on a part before it is added.")

    def _setup_boundaries(self, shapes) -> None:
        """Name the ports of the assembly from the ports of its parts (``shapes``: the
        parts before they were glued).

        - Where a port of one part meets another part, the common face is a port
          between them.  The rest of the port, if the other part does not cover it,
          is a wall: the end face of the wider guide at a step.
        - A port that meets no other part is an external port, with all its faces.
        - A port between two solids of one part is inside a domain: it is no port here.

        They are numbered ('port1', 'port2', ...) along the main axis.
        """
        self._steps = []                # (part, port, share of its face that is a wall)
        if self.geo is None:
            return

        axis_idx = self._AXIS_IDX[self.main_axis]
        self._name_all_faces_wall()

        def plane(lo, hi):
            """(axis, position) of a face across a coordinate axis, else None."""
            return next(((k, round((lo[k] + hi[k]) / 2, 5)) for k in range(3)
                         if hi[k] - lo[k] < 1e-6), None)

        def sides(shape):
            """{face: the parts it belongs to, once per solid}"""
            out: Dict[Any, List[str]] = {}
            for solid in shape.solids:
                key = (solid.name or '').split('/', 1)[0]
                for face in solid.faces:
                    out.setdefault(face, []).append(key)
            return out

        # The ports of each part: a port is all faces of one name in one plane
        drawn: Dict[str, List[Tuple[tuple, tuple, tuple, float]]] = {}
        for key, shape in zip(self._component_order, shapes):
            for face, of in sides(shape).items():
                if is_port_name(face.name) and len(of) == 1:
                    lo, hi = face.bounding_box
                    drawn.setdefault(key, []).append(
                        ((key, face.name, plane(lo, hi)), lo, hi, face.mass))

        def port_of(key, lo, hi):
            """The port of part *key* that holds a face with these bounds."""
            holds = [(area, port) for port, lo_, hi_, area in drawn.get(key, ())
                     if all(lo_[k] - _TOUCH <= lo[k] and hi[k] <= hi_[k] + _TOUCH
                            for k in range(3))]
            return min(holds, key=lambda h: h[0])[1] if holds else None

        owners = sides(self.geo)
        faces, met = [], set()                      # (centre, the ports it is of, face)
        for face in self.geo.faces:
            of = owners.get(face, [])
            lo, hi = face.bounding_box
            centre = tuple((lo[k] + hi[k]) / 2 for k in range(3))
            if len(of) < 2:
                if is_port_name(face.name):
                    key = of[0] if of else self._component_order[0]
                    faces.append((centre, frozenset([(key, face.name, plane(lo, hi))]), face))
            elif len(set(of)) == 1:
                if is_port_name(face.name):
                    face.name = 'interface'
            else:
                ports = frozenset(filter(None, (port_of(key, lo, hi) for key in set(of))))
                if ports:
                    met |= ports
                    faces.append((centre, ports | {'met'}, face))
                elif is_port_name(face.name):
                    face.name = 'interface'

        self.bc = 'default'
        self._bc_explicitly_set = True
        if not faces:
            pr.warning("The parts have no ports, so the assembly has none")
            return

        # From here on in the order along the main axis
        faces.sort(key=lambda f: f[0][axis_idx])
        groups: Dict[frozenset, dict] = {}
        uncovered: Dict[tuple, float] = {}
        for centre, ports, face in faces:
            port = next(iter(ports)) if len(ports) == 1 else None
            if port in met:
                face.name, face.col = 'default', (0.7, 0.7, 0.7)
                uncovered[port] = uncovered.get(port, 0.0) + face.mass
                continue
            group = groups.setdefault(ports, {'position': centre[axis_idx], 'faces': []})
            group['faces'].append(face)
        for port, area in uncovered.items():
            whole = sum(a for p, _lo, _hi, a in drawn.get(port[0], ()) if p == port)
            self._steps.append((port[0], port[1], area / whole if whole else 1.0))

        self._port_info = {}
        for port_num, (ports, group) in enumerate(
                sorted(groups.items(), key=lambda g: g[1]['position']), start=1):
            port_name = f'port{port_num}'
            for face in group['faces']:
                face.name = port_name
                face.col = (1, 0, 0)
            self._port_info[port_name] = {
                'position': group['position'],
                'num_faces': len(group['faces']),
                'type': 'interface' if 'met' in ports else 'external',
                'axis': self.main_axis,
                'connected_components': self._find_components_at_position(
                    group['position'], _TOUCH),
            }

        # Summary
        n_external = sum(1 for p in self._port_info.values() if p['type'] == 'external')
        n_interface = sum(1 for p in self._port_info.values() if p['type'] == 'interface')
        
        pr.info(f"{pr.plural(len(self._port_info), 'port')}: {n_external} external, "
                f"{n_interface} between parts")

    def _report_steps(self) -> None:
        """Say where the cross-section changes from one part to the next."""
        items = [pr.Item(key, aside=f"{100 * share:.3g} % of {port}")
                 for key, port, share in self._steps if share > 1e-3]
        if items:
            pr.notice("The cross-section changes at a joint: part of an end face is a wall",
                      items=items)

    def _name_all_faces_wall(self) -> None:
        """Assign default/interface names to faces the components didn't name.

        Component faces inherit their names through the OCC combine, so real
        ports (``port*``) and genuine material interfaces (``interface``,
        e.g. vacuum↔ceramic) are already labelled.  Those are preserved here;
        only faces that arrive unnamed are classified as ``'default'`` (when
        external, i.e. on a single solid) or ``'interface'`` (when shared
        between solids).

        Preserving the component port names is essential: it lets
        :meth:`_setup_boundaries` rebuild the assembly ports from the actual
        ports of each component instead of guessing from face orientation —
        which previously turned every axis-perpendicular material interface
        into a spurious port.
        """
        if self.geo is None:
            return

        def _preserve(name: str) -> bool:
            return is_port_name(name) or name == 'interface'

        try:
            solids = list(self.geo.solids)
            face_counts = {}
            for solid in solids:
                for face in solid.faces:
                    face_counts[face] = face_counts.get(face, 0) + 1

            for solid in solids:
                for face in solid.faces:
                    if _preserve(face.name):
                        continue
                    if face_counts.get(face, 1) == 1:
                        face.name = 'default'
                    else:
                        face.name = 'interface'
        except AttributeError:
            try:
                for face in self.geo.faces:
                    if not _preserve(face.name):
                        face.name = 'default'
            except AttributeError:
                pass
    
    def get_material(self, domain_name: str) -> dict:
        """Get material properties for a mesh material, delegating to its component.

        Mesh materials for assemblies are prefixed with the component key,
        e.g. ``cell1/ceramic_1``.  This method strips the prefix and queries
        the owning component's geometry for the material properties.
        """
        defaults = {"eps_r": 1.0, "mu_r": 1.0, "sigma": 0.0, "tan_delta": 0.0}

        # Materials set on the assembly itself take precedence
        own = self._lookup_material(domain_name)
        if own is not None:
            return own

        # Try to find the owning component via the domain_materials mapping
        dm = getattr(self, '_domain_materials', {})
        for comp_key, mat_names in dm.items():
            if domain_name in mat_names:
                entry = self._components[comp_key]
                # Strip component prefix to get the original solid name
                orig_name = domain_name[len(comp_key) + 1:] if domain_name.startswith(comp_key + '/') else domain_name
                if hasattr(entry.geometry, 'get_material'):
                    return entry.geometry.get_material(orig_name)
                return dict(defaults)

        # Fallback: try component key as domain_name
        if domain_name in self._components:
            return dict(defaults)

        return dict(defaults)

    def _find_components_at_position(
        self, 
        position: float, 
        tolerance: float
    ) -> List[Tuple[str, str]]:
        """Find which components have ports at a given position."""
        axis_idx = self._AXIS_IDX[self.main_axis]
        connected = []
        
        for key in self._component_order:
            entry = self._components[key]
            if entry.original_bounds is None:
                continue
            
            world_min, world_max = (bound[axis_idx] for bound in entry.placed_bounds)

            if abs(world_min - position) < tolerance:
                connected.append((key, 'port1'))
            if abs(world_max - position) < tolerance:
                connected.append((key, 'port2'))
        
        return connected
    
    def _apply_transform(self, shape, transform: Transform3D):
        """Apply transformation to OCC shape.

        Always returns an independent copy of *shape* (even for the identity
        transform) so that assembly-time material/port renaming never mutates
        the component's own geometry.  This is essential when the same
        geometry object is added more than once (identical components): each
        instance must get its own copy, otherwise prefixes stack
        (``geo2/geo1/...``) and port names collide.
        """
        if transform.is_identity():
            # Move by zero returns a fresh shape that shares no naming state
            # with the original.
            return shape.Move((0.0, 0.0, 0.0))

        result = shape
        if any(abs(r) > 1e-12 for r in transform.rotation):
            result = _rotate_shape(shape, transform)

        tx, ty, tz = transform.translation
        if abs(tx) > 1e-12 or abs(ty) > 1e-12 or abs(tz) > 1e-12:
            result = result.Move((tx, ty, tz))
        
        return result

    # =========================================================================
    # Port and Solid Information
    # =========================================================================
    
    def get_port_info(self) -> Dict[str, Dict]:
        """Get information about all ports in the assembly."""
        return dict(self._port_info) if self._port_info else {}
    
    def get_solid_info(self) -> Dict[str, Dict]:
        """Get information about all solids in the assembly."""
        return dict(self._solid_info) if self._solid_info else {}
    
    def get_external_ports(self) -> List[str]:
        """Get list of external port names."""
        return [name for name, info in self._port_info.items() 
                if info['type'] == 'external']
    
    def get_interface_ports(self) -> List[str]:
        """Get list of interface port names."""
        return [name for name, info in self._port_info.items() 
                if info['type'] == 'interface']
    
    def print_port_info(self) -> None:
        """Print detailed port information."""
        if not self._port_info:
            pr.notice("The assembly has no ports yet: they are found when it is built",
                      hint="Run `proj.geometry.build()` or `proj.generate_mesh()`.")
            return
        rows = []
        for name in sorted(self._port_info, key=lambda x: int(x.replace('port', ''))):
            info = self._port_info[name]
            parts = info.get('connected_components', [])
            rows.append((name, f"{info['position']:.6g}", info['type'],
                         ', '.join(f"{k}.{p}" for k, p in parts) or '-'))
        same = [f"{base}: {', '.join(keys)}"
                for base, keys in self.get_identical_components().items()]
        table('Ports of the assembly', (f"main axis {self.main_axis}",),
              ('port', f'{self.main_axis.lower()} [m]', 'type', 'port of'), rows,
              ["the same part, solved once: " + ' · '.join(same)] if same else ())

    # =========================================================================
    # Visualization
    # =========================================================================
    
    def inspect(
        self,
        show_labels: bool = True,
        color_by_component: bool = True,
        **kwargs
    ) -> None:
        """Visualize assembly configuration."""
        self.compute_layout()
        
        if not self._components:
            pr.notice("The assembly has no parts yet", hint="Run `proj.import_geometry(...)`.")
            return
        
        shapes = []
        colors = self._generate_colors(len(self._components))
        
        for i, key in enumerate(self._component_order):
            for transformed in self._placed_shapes(self._components[key]):
                if color_by_component:
                    try:
                        for face in transformed.faces:
                            face.col = colors[i]
                    except Exception:
                        pass
                shapes.append(transformed)

        if not shapes:
            raise ValueError(self._NOTHING_TO_DRAW)
        if len(shapes) == 1:
            display_geo = shapes[0]
        else:
            display_geo = Glue(shapes)
        
        Draw(display_geo, **kwargs)
        
        pr.show(self._view_message())

    _announced = False              # True: its layout is not printed

    _NOTHING_TO_DRAW = ("Nothing to draw: no part of this assembly has a geometry (an imported "
                        "project carries results, not a shape).")

    def _placed_shapes(self, entry: ComponentEntry) -> list:
        """The shape of every copy of a part where it stands (none for an imported project)."""
        if _is_netlist_ref(entry.geometry):
            return []
        if entry.geometry.geo is None:
            entry.geometry.build()
        return [self._apply_transform(entry.geometry.geo, entry.transform if not i else
                                      entry.transform.compose(Transform3D(
                                          translation=tuple(i * s for s in entry.step))))
                for i in range(entry.copies)]

    def build_chain_geometry(self):
        """Geometry of the full chain, repeats expanded -- for INSPECTION.

        ``add(name, comp, n=N)`` records one component with a repeat count; the
        instances stand end to end along the main axis, so the assembly can be
        drawn and its port labels and materials checked.

        Deliberately geometry only: a netlist assembly has no mesh of its own,
        because every section is meshed and solved independently.

        Returns
        -------
        OCC shape
            Also kept as ``self.geo`` if there is none, so ``asm.geo`` and
            ``asm.show()`` work on a coupled chain.
        """
        from netgen.occ import Glue
        if not self._components:
            raise ValueError("No components in assembly")
        self.compute_layout()

        shapes = [shape for key in self._component_order
                  for shape in self._placed_shapes(self._components[key])]
        if not shapes:
            raise ValueError(self._NOTHING_TO_DRAW)
        chain = shapes[0] if len(shapes) == 1 else Glue(shapes)
        if self.geo is None:
            self.geo = chain
        return chain

    def show(
        self,
        what: Literal["geometry", "mesh", "geo", "inspect"] = "geometry",
        **kwargs
    ) -> None:
        """Display the assembly."""
        what = what.lower()

        if what == "inspect":
            self.inspect(**kwargs)
            return
        elif what in ("geometry", "geo"):
            if self.geo is None and self.resolved_mesh_strategy()[0] == 'glued':
                self.build()                 # generate_mesh() goes on from it
            elif self.geo is None:
                # A coupled chain has no shape or mesh of its own, but its parts
                # one after the other are worth seeing.
                self.build_chain_geometry()
            scene = Draw(self.geo, **kwargs)
        elif what == "mesh":
            if self.mesh is None:
                raise ValueError("Mesh not generated. Call generate_mesh() first.")
            scene = Draw(self.mesh, **kwargs)
        else:
            raise ValueError(f"Invalid option '{what}'")

        _display_webgui_fallback(scene)

    @staticmethod
    def _generate_colors(n: int) -> List[Tuple[float, float, float]]:
        """Generate distinct colors."""
        colors = []
        for i in range(n):
            hue = i / max(n, 1)
            h = hue * 6
            c = 0.9 * 0.7
            x = c * (1 - abs(h % 2 - 1))
            m = 0.9 - c
            
            if h < 1: r, g, b = c, x, 0
            elif h < 2: r, g, b = x, c, 0
            elif h < 3: r, g, b = 0, c, x
            elif h < 4: r, g, b = 0, x, c
            elif h < 5: r, g, b = x, 0, c
            else: r, g, b = c, 0, x
            
            colors.append((r + m, g + m, b + m))
        return colors

    # =========================================================================
    # Assembly Bounds and Info
    # =========================================================================
    
    def get_assembly_bounds(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """Get bounding box of entire assembly."""
        if not self._components:
            return ((0, 0, 0), (0, 0, 0))
        self.compute_layout()
        lows, highs = zip(*(entry.placed_bounds for entry in self._components.values()))
        return tuple(map(min, zip(*lows))), tuple(map(max, zip(*highs)))

    def summary(self) -> Dict[str, Any]:
        """Get assembly summary information."""
        identical = self.get_identical_components()
        
        return {
            'n_components': len(self._components),
            'n_unique_geometries': len(self._base_name_groups),
            'n_identical_groups': len(identical),
            'n_connections': len(self._connections),
            'n_ports': len(self._port_info),
            'n_external_ports': len(self.get_external_ports()),
            'n_interface_ports': len(self.get_interface_ports()),
            'main_axis': self.main_axis,
            'is_built': self._is_built,
            'has_mesh': self.mesh is not None,
            'component_keys': list(self._component_order),
            'identical_groups': identical,
            'bounds': self.get_assembly_bounds() if self._components else None,
        }
    
    def _view_message(self) -> pr.Message:
        rows = self._layout_rows()
        for item, key in zip(rows, self._component_order):
            entry = self._components[key]
            size = entry.size
            item.aside = ' · '.join(t for t in (
                type(entry.geometry).__name__, item.aside,
                ' × '.join(f"{s * 1e3:.4g}" for s in size) + ' mm' if size is not None
                and not _is_netlist_ref(entry.geometry) else '') if t)
        if self._port_info:
            inner = self.get_interface_ports()
            rows.append(pr.Item('ports', aside=', '.join(self.get_external_ports())
                                + (f" · between parts: {', '.join(inner)}" if inner else '')))
        if self.mesh is not None:
            rows.append(pr.Item('mesh', aside=f"{self.mesh.ne:,} elements"))
        rows.append(pr.Item(''))
        rows += [pr.Item(label, note='  '.join(f'`{n}`' for n in names))
                 for label, names in self._MEMBERS.items()]
        return pr.Message(None, 'Assembly', self._layout_context(), rows)

    def print_info(self) -> None:
        """Print detailed assembly information."""
        pr.show(self._view_message())

        # Print port map if built
        if self._is_built and self._port_info:
            self.print_port_info()

    # =========================================================================
    # Repeated parts
    # =========================================================================

    def get_solver_optimization_info(self) -> Dict[str, Any]:
        """
        Get information for solver optimization.
        
        Returns details about which components are identical and can
        share computed solutions.
        
        Returns
        -------
        dict
            {
                'total_components': int,
                'unique_computations': int,
                'reusable_results': int,
                'groups': {
                    base_name: {
                        'keys': [key1, key2, ...],
                        'compute_key': key1,  # Which one to compute
                        'reuse_keys': [key2, ...]  # Which ones reuse the result
                    }
                }
            }
        """
        identical = self.get_identical_components()
        
        # Single-instance components
        unique_keys = [
            keys[0] for name, keys in self._base_name_groups.items()
            if len(keys) == 1
        ]
        
        groups = {}
        total_reuse = 0
        
        for base_name, keys in identical.items():
            groups[base_name] = {
                'keys': keys,
                'compute_key': keys[0],
                'reuse_keys': keys[1:]
            }
            total_reuse += len(keys) - 1
        
        return {
            'total_components': len(self._components),
            'unique_computations': len(self._base_name_groups),
            'reusable_results': total_reuse,
            'efficiency': 1 - (len(self._base_name_groups) / len(self._components)) 
                         if self._components else 0,
            'unique_keys': unique_keys,
            'groups': groups
        }

    def save_geometry(self, project_path) -> None:
        """
        Save assembly geometry and all sub-component source files.

        Creates:
        - ``geometry/components/{key}_source.{ext}`` for imported CAD files
        - ``geometry/components/{key}.step`` for primitives
        - ``geometry/history.json`` with rewritten paths
        """
        project_path = Path(project_path)
        geo_dir = project_path / 'geometry'
        comp_dir = geo_dir / 'components'
        geo_dir.mkdir(parents=True, exist_ok=True)
        comp_dir.mkdir(parents=True, exist_ok=True)

        # Also export the whole assembly as a STEP file for external tools
        self._write_step(geo_dir / 'assembly.step')

        # Build history with rewritten sub-component paths
        history_for_save = []
        component_sources = {}  # key -> {source_link, source_hash, source_filename}

        for entry in self._history:
            e = dict(entry)

            if e.get('op') == 'add' or e.get('op') == 'connect':
                name = e.get('name', '')
                sub_history = e.get('geometry_history', [])

                # Find the component key for this name
                # (might be suffixed like name_1, name_2)
                comp_key = None
                for k, comp in self._components.items():
                    if comp.base_name == name:
                        if k not in component_sources:
                            comp_key = k
                            break
                if comp_key is None:
                    comp_key = name

                comp_entry = self._components.get(comp_key)
                if comp_entry is not None:
                    geo_obj = comp_entry.geometry
                    from .importers import OCCImporter

                    if isinstance(geo_obj, OCCImporter) and geo_obj._source_link:
                        # Copy source CAD file
                        src = Path(geo_obj._source_link)
                        if src.exists():
                            ext = src.suffix
                            local_name = f'{comp_key}_source{ext}'
                            dest = comp_dir / local_name
                            if src.absolute() != dest.absolute():
                                shutil.copy2(str(src), str(dest))
                            source_hash = self._file_hash(dest)
                            component_sources[comp_key] = {
                                'source_link': str(geo_obj._source_link),
                                'source_hash': source_hash,
                                'source_filename': f'components/{local_name}',
                            }
                            # Rewrite filepath in sub-history
                            rewritten_sub = []
                            for sh in sub_history:
                                sh_copy = dict(sh)
                                if sh_copy.get('op') in ('import_occ', 'import_step'):
                                    sh_copy['filepath'] = f'geometry/components/{local_name}'
                                rewritten_sub.append(sh_copy)
                            e['geometry_history'] = rewritten_sub

                    elif not isinstance(geo_obj, Assembly) and not _is_netlist_ref(geo_obj):
                        # Primitive — export as STEP
                        step_name = f'{comp_key}.step'
                        if geo_obj._write_step(comp_dir / step_name):
                            component_sources[comp_key] = {
                                'source_link': None,
                                'source_hash': None,
                                'source_filename': f'components/{step_name}',
                            }

            history_for_save.append(e)

        meta = {
            'type': 'Assembly',
            'module': 'cavsim3d.geometry.assembly',
            'source_link': None,
            'source_filename': None,
            'source_hash': None,
            'component_sources': component_sources,
            'history': history_for_save,
        }

        with open(geo_dir / 'history.json', 'w') as f:
            json.dump(meta, f, indent=2, default=json_default)

    @classmethod
    def _rebuild_from_history(
        cls,
        history: List[dict],
        project_path,
        source_file=None,
    ) -> 'Assembly':
        """Reconstruct assembly by replaying operation history."""
        project_path = Path(project_path)
        obj = None

        def _component(sub_type, sub_history):
            # Netlist references: an imported model or a bare project path.
            ref = _netlist_reference(sub_type, sub_history)
            if ref is not None:
                return ref
            sub_history = list(sub_history)
            sub_cls = BaseGeometry._get_subclass(sub_type)
            if sub_cls is None:
                raise ValueError(f"Unknown geometry type '{sub_type}'")
            # Resolve source file from rewritten paths
            sub_source = None
            for sh in sub_history:
                if sh.get('op') in ('import_occ', 'import_step'):
                    candidate = project_path / sh.get('filepath', '')
                    if candidate.exists():
                        sub_source = candidate
                    break
            return sub_cls._rebuild_from_history(
                sub_history, project_path, source_file=sub_source)

        prev = None
        for entry in history:
            op = entry['op']
            params = {k: v for k, v in entry.items() if k not in ['op', 'timestamp']}
            # connect() used to record an 'add' of the part AND a 'connect':
            # the 'add' right before already placed it, so the pair is one part.
            legacy_connect = (op == 'connect' and prev is not None
                              and prev.get('op') == 'add'
                              and prev.get('name') == params.get('name'))
            prev = entry
            if legacy_connect:
                continue

            if op == '__init__':
                obj = cls(main_axis=params.get('main_axis'))
                obj._replaying = True

            elif op == 'add':
                sub = _component(params.pop('geometry_type'), params.pop('geometry_history'))
                name = params.pop('name')
                obj.add(name, sub, **params)

            elif op == 'replace':
                sub = _component(params.pop('geometry_type'), params.pop('geometry_history'))
                obj.replace(params.pop('ref'), sub, **params)

            elif op == 'set_mesh_strategy':
                obj.set_mesh_strategy(params['strategy'])

            elif op == 'set_main_axis':
                obj.set_main_axis(params['axis'])

            elif op == 'connect':
                sub = _component(params.pop('geometry_type'), params.pop('geometry_history'))
                name = params.pop('name')
                obj.connect(name, sub, **params)

            elif op == 'remove':
                obj.remove(**params)
            
            elif op == 'rotate':
                obj.rotate(**params)
            
            elif op == 'translate':
                obj.translate(**params)
            
            elif op == 'set_materials':
                obj.set_materials(params.get('material_config') or {})

            elif op == 'build':
                obj.build()
            
            elif op == 'generate_mesh':
                params = dict(params)
                obj._curve_order_known = params.pop('curve_order_reached', None)
                obj.generate_mesh(**params)

        if obj is not None:
            obj._replaying = False
        return obj