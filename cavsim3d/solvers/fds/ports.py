"""Ports and domains of the mesh: which there are, how they join, and their impedances."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, List, Optional, Tuple
import re
import numpy as np
from ngsolve import CoefficientFunction
from cavsim3d.core.constants import c0, Z0
from cavsim3d.solvers.base import ParameterConverter
from cavsim3d.solvers.ports import group_port_faces, sorted_logical_ports, logical_port_name
from cavsim3d.utils.io_utils import as_saved
from cavsim3d.utils.names import is_port_name, region_pattern
import cavsim3d.utils.printing as pr


class PortsMixin:
    """Ports and domains of the mesh: which there are, how they join, and their impedances."""

    @property
    def n_ports(self) -> int:
        """Number of ports (external ports only for compound structures after solve)."""
        if self._current_global_method is not None and self.is_compound:
            return len(self._external_ports)
        return self._n_ports

    @property
    def ports(self) -> List[str]:
        """List of port names (external only for compound structures after solve)."""
        if self._current_global_method is not None and self.is_compound:
            return self._external_ports.copy()
        return self._ports.copy()

    @property
    def all_ports(self) -> List[str]:
        """List of all port names including internal ports."""
        return self._ports.copy()

    @property
    def external_ports(self) -> List[str]:
        """List of external port names."""
        return self._external_ports.copy()

    @property
    def internal_ports(self) -> List[str]:
        """List of internal port names (empty for single-domain)."""
        return self._internal_ports.copy()

    def _geometry_internal_ports(self) -> List[str]:
        """Internal/interface ports declared by the geometry, if any.

        ``OCCImporter`` exposes ``internal_ports`` (split-plane ports) and
        ``Assembly`` exposes ``get_interface_ports()``.  Only names that are
        actually present as mesh ports are returned.
        """
        geo = self.geometry
        names: List[str] = []
        if hasattr(geo, 'internal_ports'):
            try:
                names = list(geo.internal_ports)
            except Exception:
                names = []
        if not names and hasattr(geo, 'get_interface_ports'):
            try:
                names = list(geo.get_interface_ports())
            except Exception:
                names = []
        return [p for p in names if p in self._ports]

    def _identify_internal_ports(self) -> List[str]:
        """Internal ports: a domain on each side, or declared internal by geometry.

        Uses the faces of the mesh, so it works for arbitrary multiport
        topologies (not just linear cascades).  A port at the end of the model
        that touches several domains lying side by side stays external.
        """
        declared = set(self._geometry_internal_ports())
        internal = [
            p for p in self._ports
            if p in self._ports_between_domains or p in declared
        ]
        return internal

    def _identify_external_ports(self) -> List[str]:
        """External ports: every port that is not internal."""
        internal = set(self._identify_internal_ports())
        return [p for p in self._ports if p not in internal]

    def _material_to_domain(self) -> Dict[str, str]:
        """Map each mesh material to its owning domain.

        Uses the geometry's ``_domain_materials`` mapping (assemblies and
        split single geometries declare it); otherwise falls back to a
        ``"domain/material"`` prefix convention, and finally to treating the
        material itself as the domain.
        """
        dm = getattr(self.geometry, '_domain_materials', None)
        if dm:
            return {m: d for d, mats in dm.items() for m in mats}
        return {}

    def _port_face_media(self, key: str = 'eps_r') -> Dict[int, float]:
        """``eps_r`` (or another property) of the medium at each port face, by the
        number of the face in ``mesh.GetBoundaries()``: faces of the same name may
        touch different materials."""
        media: Dict[int, float] = {}
        if self._mesh is None:
            return media
        get_material = getattr(self.geometry, 'get_material', None)
        if get_material is None:
            return media
        try:
            ng = self._mesh.ngmesh
            boundaries = list(self._mesh.GetBoundaries())
            materials = list(self._mesh.GetMaterials())
            nfd = ng.GetNFaceDescriptors()
        except Exception:
            return media

        def value_of(vol_idx: int) -> Optional[float]:
            if vol_idx < 1 or vol_idx > len(materials):
                return None
            try:
                return float(get_material(materials[vol_idx - 1]).get(key, 1.0))
            except Exception:
                return None

        for fdi in range(1, nfd + 1):
            fd = ng.FaceDescriptor(fdi)
            face = fd.bc - 1
            if face < 0 or face >= len(boundaries) or not is_port_name(boundaries[face]):
                continue
            # An external port has one adjacent volume (the other side is 0);
            # an internal one has two -- take the larger value.
            for vol_idx in (fd.domin, fd.domout):
                value = value_of(vol_idx)
                if value is not None:
                    media[face] = max(media.get(face, value), value)
        return media

    def _mixed_ports(self) -> set:
        """The ports that hold materials of different permittivity."""
        names = list(self._mesh.GetBoundaries()) if self._mesh is not None else []
        eps: Dict[str, set] = {}
        for face, value in self._port_face_media().items():
            eps.setdefault(logical_port_name(names[face]), set()).add(round(value, 9))
        return {port for port, values in eps.items() if len(values) > 1}

    def _compute_port_media_eps(self, key: str = 'eps_r') -> Dict[str, float]:
        """Relative permittivity of the medium filling each port, by face name.

        The volume material next to the port gives it, so a dielectric-filled
        coupler gets the correct medium wave impedance.  Where faces of one name
        touch several materials it is the largest value (see
        :meth:`_build_qtem_solve_kwargs` for such ports).
        """
        eps: Dict[str, float] = {}
        names = list(self._mesh.GetBoundaries()) if self._mesh is not None else []
        for face, value in self._port_face_media(key).items():
            eps[names[face]] = max(eps.get(names[face], value), value)
        return eps

    #: The port settings of solve(), each with the attribute that holds the value the
    #: results were solved with (None: the default).
    PORT_SETTINGS = {'mode_source': 'port_mode_source',
                     'mode_source_internal': 'port_mode_source_internal',
                     'impedance_reference': 'impedance_reference',
                     'qtem_ports': '_qtem_ports',
                     'qtem_conductor_bbnd': '_qtem_conductor_bbnd',
                     'qtem_voltage_path': '_qtem_voltage_path'}

    def _port_setting_diffs(self, settings: Dict) -> List[str]:
        """How the port settings of a request (None: not named) differ from those the
        stored results were solved with.  A project of an older version does not record
        them all: there the request is taken at its word, as far as the port modes agree."""
        recorded = self._loaded_config or settings
        diffs = []
        for option, asked in settings.items():
            held = getattr(self, self.PORT_SETTINGS[option])
            if asked is None or as_saved(asked) == as_saved(held):
                continue
            if option in recorded or (option.startswith('qtem') and not self._has_qtem_ports()):
                diffs.append(f"{option}: {held} -> {asked}")
            elif option == 'impedance_reference':
                self.impedance_reference = asked
        return diffs

    def _take_port_settings(self, settings: Dict) -> None:
        """Take the port settings of a request for the solve that follows.  What it does
        not name stays as it was; only the reference impedance is the default then."""
        settings = dict(settings, impedance_reference=settings['impedance_reference'] or 'line')
        changed = {option for option, value in settings.items() if value is not None
                   and as_saved(value) != as_saved(getattr(self, self.PORT_SETTINGS[option]))}
        for option in changed:
            setattr(self, self.PORT_SETTINGS[option], settings[option])
        if changed - {'impedance_reference'}:
            self.port_solver = self._new_port_solver()       # other port modes
            self.port_modes = self.port_basis = None

    def _has_qtem_ports(self) -> bool:
        """True if any solved port mode is quasi-TEM (frequency-dependent)."""
        ps = self.port_solver
        if ps is None:
            return False
        return any(t == 'qTEM'
                   for d in getattr(ps, 'port_mode_types', {}).values()
                   for t in d.values())

    def _build_qtem_solve_kwargs(self) -> Dict:
        """Assemble the quasi-TEM keyword arguments for the port solver.

        A logical port is treated as quasi-TEM when the user lists it in the
        ``qtem_ports`` solve option OR when its faces span more than one
        permittivity (an inhomogeneous cross-section such as microstrip
        substrate + air).  If its faces share one name, that needs the conductor
        edges to be known; without them the port is solved as filled with the
        largest permittivity, with a warning.  For each such port this builds:

        - ``port_eps_bnd``: a boundary ``CoefficientFunction`` giving each
          subface's ``eps_r`` (from the adjacent volume material),
        - ``port_conductor_bbnd``: the PEC conductor edge-region string used as
          the port solver's ``dirichlet_bbnd`` (from the solve config or the
          geometry's ``qtem_conductor_bbnd``),
        - ``port_voltage_path``: the ground->strip integration path for the
          power-voltage line impedance (from config or ``geometry.qtem_voltage_path``),
        - ``k0_ref``: the reference wavenumber at the top of the sweep band.
        """
        if self.mesh is None:
            return {}
        face_eps = self._port_face_media()          # {face number: eps_r}
        names = list(self.mesh.GetBoundaries())
        mixed = self._mixed_ports()
        region_map = getattr(self, '_port_face_region', {}) or {}

        requested = set(getattr(self, '_qtem_ports', None) or [])
        cond_cfg = dict(getattr(self, '_qtem_conductor_bbnd', None) or {}) \
            if isinstance(getattr(self, '_qtem_conductor_bbnd', None), dict) else {}
        cond_default = (getattr(self, '_qtem_conductor_bbnd', None)
                        if isinstance(getattr(self, '_qtem_conductor_bbnd', None), str) else None)
        if cond_default is None:
            cond_default = getattr(self.geometry, 'qtem_conductor_bbnd', None)
        vpath_cfg = dict(getattr(self, '_qtem_voltage_path', None) or {})

        qtem_ports: List[str] = []
        port_eps_bnd: Dict[str, object] = {}
        port_conductor_bbnd: Dict[str, str] = {}
        port_voltage_path: Dict[str, Tuple] = {}
        port_eps_max: Dict[str, float] = {}

        for lp, region in region_map.items():
            faces = region.split('|')
            eps_here = {i: eps for i, eps in face_eps.items() if names[i] in faces}
            inhomogeneous = lp in mixed
            if lp not in requested and not inhomogeneous:
                continue
            bbnd = cond_cfg.get(lp, cond_default)
            if lp not in requested and len(faces) == 1 and not bbnd:
                # A port between two domains needs enough modes instead: joining checks it
                if lp not in (getattr(self, '_internal_ports', None) or []):
                    pr.warning(
                        f"{lp} is filled with several materials: its modes are computed as "
                        f"if the largest permittivity filled it",
                        context=self._subject(),
                        items=[('eps_r', sorted(set(eps_here.values())))],
                        note="The port then reflects waves that should leave the model, so S "
                             "is not reliable.",
                        hint="End the model where the cross-section holds one material. For a "
                             "microstrip or stripline, name the edges of its conductors in "
                             "`solve(qtem_conductor_bbnd=...)`.")
                continue
            qtem_ports.append(lp)
            port_eps_bnd[lp] = CoefficientFunction(
                [eps_here.get(i, 1.0) for i in range(len(names))])
            port_eps_max[lp] = max(list(eps_here.values()) + [1.0])
            if bbnd:
                port_conductor_bbnd[lp] = bbnd
            vpath = vpath_cfg.get(lp)
            if vpath is None and hasattr(self.geometry, 'qtem_voltage_path'):
                try:
                    vpath = self.geometry.qtem_voltage_path(lp)
                except Exception:
                    vpath = None
            if vpath is not None:
                port_voltage_path[lp] = vpath

        if not qtem_ports:
            return {}

        freqs = self.frequencies if self.frequencies is not None else None
        fmax = float(np.max(freqs)) if freqs is not None and len(freqs) else None
        k0_ref = (2 * np.pi * fmax / c0) if fmax else None

        return {
            'qtem_ports': qtem_ports,
            'port_eps_bnd': port_eps_bnd,
            'port_conductor_bbnd': port_conductor_bbnd,
            'k0_ref': k0_ref,
            'port_voltage_path': port_voltage_path,
            'port_eps_max': port_eps_max,
        }

    def _compute_port_domain_adjacency(self) -> Dict[str, set]:
        """Compute, for each port boundary, the set of domains it touches.

        Reads the netgen face descriptors (``domin``/``domout`` give the
        volume domains on either side of every surface) and maps the adjacent
        volume materials to their domains.  The ports with a face between two
        domains are kept in ``_ports_between_domains``.
        """
        from collections import defaultdict

        adj: Dict[str, set] = defaultdict(set)
        self._ports_between_domains = set()
        if self._mesh is None:
            return {}
        try:
            ng = self._mesh.ngmesh
            boundaries = list(self._mesh.GetBoundaries())
            materials = list(self._mesh.GetMaterials())
            nfd = ng.GetNFaceDescriptors()
        except Exception:
            return {}

        m2d = self._material_to_domain()

        def domain_of(vol_idx: int) -> Optional[str]:
            if vol_idx < 1 or vol_idx > len(materials):
                return None
            mat = materials[vol_idx - 1]
            if mat in m2d:
                return m2d[mat]
            return mat.split('/', 1)[0] if '/' in mat else mat

        for fdi in range(1, nfd + 1):
            fd = ng.FaceDescriptor(fdi)
            bc_idx = fd.bc - 1
            if bc_idx < 0 or bc_idx >= len(boundaries):
                continue
            name = boundaries[bc_idx]
            if not is_port_name(name):
                continue
            lp = logical_port_name(name)  # collapse composite subfaces
            sides = {domain_of(v) for v in (fd.domin, fd.domout)} - {None}
            adj[lp] |= sides
            if len(sides) == 2:
                self._ports_between_domains.add(lp)

        return dict(adj)

    def _port_wave_impedance(self, port, mode: int, freq: float):
        """The wave impedance the FOM normalises its port modes to.

        Used only to rescale Z when the *reported* reference differs (TEM ports
        report the line impedance, matching CST).
        """
        if not (self.use_wave_impedance and self.port_modes is not None):
            return None
        ps = self.port_solver
        saved = getattr(ps, 'impedance_reference', 'line')
        try:
            ps.impedance_reference = 'wave'
            return ps.get_port_wave_impedance(port, mode, freq)
        except Exception:
            return None
        finally:
            ps.impedance_reference = saved

    #: Reference-impedance convention of saved Z/S. 2: only the TEM mode of a
    #: coaxial port is referred to the line impedance, its TE/TM modes to
    #: their own wave impedance (1 referred every mode of a coax port to the
    #: line impedance).
    Z_REFERENCE_VERSION = 2

    def _legacy_line_referred_modes(self) -> Dict[Tuple[str, int], complex]:
        """TE/TM port modes that version-1 results referred to a coax line
        impedance: ``{(port, mode): line impedance}``."""
        ps = self.port_solver
        if (ps is None or not self.use_wave_impedance
                or getattr(self, 'impedance_reference', 'line') != 'line'):
            return {}
        out = {}
        for port, types in (getattr(ps, 'port_mode_types', {}) or {}).items():
            tem = [m for m, t in types.items() if t == 'TEM']
            zl = ps.get_port_line_impedance(port, tem[0]) if tem else None
            if zl is None:
                continue
            out.update({(str(port), int(m)): zl for m, t in types.items() if t != 'TEM'})
        return out

    def _upgrade_saved_reference(self) -> None:
        """Re-refer version-1 results to the current convention.

        Version 1 scaled the Z of a coax port's TE/TM modes by
        |Z_line| / |Z_wave(f0)| and computed S against Z_line.  Undoing that
        factor recovers the wave-normalised Z exactly, so the single-part
        result is corrected here without a re-solve.
        """
        legacy = self._legacy_line_referred_modes()
        fom = self._fom_cache
        Z = getattr(fom, '_Z_matrix', None)
        order = self._port_mode_order
        if legacy and Z is not None and order and len(order) == Z.shape[1]:
            f = np.asarray(fom.frequencies)
            r = np.array([abs(legacy[(p, m)]) / abs(self._port_wave_impedance(p, m, f[0]))
                          if (p, m) in legacy else 1.0 for p, m in order])
            Z = Z / np.sqrt(np.outer(r, r))[None, :, :]
            S = np.array([ParameterConverter.z_to_s(
                Z[k], np.diag([self._get_port_impedance(p, m, fk) for p, m in order]))
                for k, fk in enumerate(f)])
            fom._Z_matrix, fom._S_matrix = Z, S
            fom._Z_dict = fom._S_dict = None
            self._Z_global_coupled = self._Z_matrix = Z
            self._S_global_coupled = self._S_matrix = S
            self._invalidate_cache()
            pr.info(f"Saved S/Z re-referred: the TE/TM modes {sorted(legacy)} of coaxial "
                    f"ports now use their own wave impedance, not the TEM line impedance.")
        if legacy and (self._Z_per_domain or self._foms_cache is not None):
            pr.warning("The saved S and Z of the domains use an older reference impedance",
                       context=self._subject(),
                       note=f"The TE/TM modes {sorted(legacy)} of the coaxial ports refer to "
                            "the TEM line impedance, not to their own wave impedance.",
                       hint="`proj.fds.solve(..., rerun=True)` refers them to their own.")
            return
        self._z_reference = self.Z_REFERENCE_VERSION

    def _get_port_impedance(self, port: str, mode: int, freq: float) -> complex:
        """Get port wave impedance."""
        if self.use_wave_impedance and self.port_modes is not None:
            # propagate the reference choice to the port solver
            self.port_solver.impedance_reference = getattr(
                self, 'impedance_reference', 'line')
            return self.port_solver.get_port_reference_impedance(port, mode, freq)
        return Z0

    # === Structure detection ===

    def _detect_domains(self) -> List[str]:
        """Detect domains from geometry structure.

        For assemblies, returns the component names (each component is one
        domain, even if it contains multiple mesh materials).  For single
        geometries, returns the deduplicated mesh material list.
        """
        # Assemblies define their own domain structure
        from cavsim3d.geometry.assembly import Assembly
        if isinstance(self.geometry, Assembly):
            return list(self.geometry.keys)

        # Other geometries (e.g. a split OCCImporter) may declare their
        # sub-domain structure explicitly via _domain_materials.
        dm = getattr(self.geometry, '_domain_materials', None)
        if dm:
            return list(dm.keys())

        if self.mesh is None:
            return []
        materials = list(self.mesh.GetMaterials())
        if not materials:
            return ['default']

        # Deduplicate while preserving first-occurrence order
        seen = set()
        unique = []
        for m in materials:
            if m not in seen:
                seen.add(m)
                unique.append(m)

        # All named (non-default) materials are domains: STEP-label names like
        # 'ceramic' or 'beampipe' as well as a split model's 'cell_1', 'cell_2'.
        # Only when every one follows that cell_<N> convention are they put
        # in numeric order (cell_2 before cell_10); a material is never dropped.
        named = [m for m in unique if m.lower() != 'default']
        cells = [re.fullmatch(r'cell_?(\d+)', m, re.IGNORECASE) for m in named]
        if named and all(cells):
            return [c.string for c in sorted(cells, key=lambda c: int(c.group(1)))]
        if named:
            return named

        # Fallback to the first available material (likely 'default' or a single custom name)
        return [unique[0]]

    def _get_domain_mesh_materials(self, domain: str) -> List[str]:
        """Return mesh material names belonging to a domain.

        For assemblies a single domain (component) may contain several mesh
        materials (e.g. ``cell1/ceramic_1``, ``cell1/solid1``).  For single
        geometries, the domain name *is* the mesh material.
        """
        dm = getattr(self.geometry, '_domain_materials', None)
        if dm and domain in dm:
            return dm[domain]
        return [domain]

    def _detect_ports(self) -> List[str]:
        """Detect logical ports from mesh boundaries.

        Faces sharing a leading ``port<N>`` token (e.g. an inhomogeneous
        quasi-TEM microstrip port split into ``port1_substrate`` /
        ``port1_air``) collapse into a single logical port.  The face-region
        map used to resolve a logical port back to its mesh faces is stored on
        ``self._port_face_region``.
        """
        if self.mesh is None:
            self._port_face_region = {}
            return []
        self._port_face_region = group_port_faces(self.mesh.GetBoundaries())
        return sorted_logical_ports(self._port_face_region)

    def _region(self, port: str) -> str:
        """NGSolve region pattern of a logical port: its faces, escaped."""
        raw = getattr(self, '_port_face_region', {}).get(port, port)
        return region_pattern(raw.split('|'))

    def _build_domain_port_map(self) -> Dict[str, List[str]]:
        """Map each domain to the ports that touch it.

        Built from mesh-derived port↔domain adjacency, so a domain is mapped
        to *all* of its ports — external ports plus every shared interface
        port — regardless of how many it has.  This replaces the old linear
        ``n_ports == n_domains + 1`` cascade assumption and supports
        multiport domains (e.g. cavities with coaxial couplers).
        """
        if len(self.domains) == 1:
            return {self.domains[0]: list(self._ports)}

        adj = getattr(self, '_port_domain_adjacency', {}) or {}
        mapping: Dict[str, List[str]] = {d: [] for d in self.domains}
        for port in self._ports:
            for domain in adj.get(port, set()):
                if domain in mapping:
                    mapping[domain].append(port)

        # Fallback for any domain the adjacency missed (e.g. degenerate
        # meshes): assign by sequential position so the map is never empty.
        unmapped = [d for d in self.domains if not mapping[d]]
        if unmapped and not adj:
            for i, domain in enumerate(self.domains):
                ports = []
                if i < len(self._ports):
                    ports.append(self._ports[i])
                if i + 1 < len(self._ports):
                    ports.append(self._ports[i + 1])
                mapping[domain] = ports

        return mapping

    def _n_port_modes(self) -> int:
        """The port modes of all ports together."""
        return sum(len(modes) for modes in (self.port_modes or {}).values())

    def _domain_port_mode_order(self, domain: str):
        """Ordered ``(local_port_idx, port_name, mode_idx)`` for a domain.

        Matches the column order of the per-domain Z dict (which labels by the
        1-based local port index within ``domain_port_map[domain]`` and the
        1-based mode index), and supports a different number of modes per port.
        """
        domain_ports = self.domain_port_map[domain]
        order = []
        for pidx, port in enumerate(domain_ports):
            if self.port_modes and port in self.port_modes:
                modes = sorted(self.port_modes[port].keys())
            else:
                modes = list(range(self._n_modes_per_port or 1))
            for m in modes:
                order.append((pidx, port, m))
        return order
