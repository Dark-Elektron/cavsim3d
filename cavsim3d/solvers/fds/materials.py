"""Material properties of the mesh regions, as numbers and as coefficient functions."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Tuple
from ngsolve import BoundaryFromVolumeCF, CoefficientFunction
from ngsolve.webgui import Draw
import cavsim3d.utils.printing as pr
from cavsim3d.geometry.base import _display_webgui_fallback


class MaterialsMixin:
    """Material properties of the mesh regions, as numbers and as coefficient functions."""

    def _get_domain_material(self, domain: str) -> dict:
        """Get material properties for a domain from the geometry.

        Falls back to vacuum (eps_r=1, mu_r=1) if no materials are set.
        Always guarantees 'eps_r' and 'mu_r' keys in the returned dict.
        """
        defaults = {"eps_r": 1.0, "mu_r": 1.0, "sigma": 0.0, "tan_delta": 0.0}
        if hasattr(self.geometry, 'get_material'):
            mat = self.geometry.get_material(domain)
            # Ensure eps_r and mu_r always present (guard against PEC or sparse dicts)
            if "eps_r" not in mat:
                mat["eps_r"] = defaults["eps_r"]
            if "mu_r" not in mat:
                mat["mu_r"] = defaults["mu_r"]
            return mat
        return defaults

    def _material_props(self, name: str) -> Tuple[float, float, float, float]:
        """``(eps_r, mu_r, sigma [S/m], tan_delta)`` of one mesh material.

        The complex permittivity is eps0*eps_r*(1 - j tan_delta) - j sigma/w
        (e^{+jwt}); both loss terms must be >= 0 (passive material).
        """
        from cavsim3d.geometry.base import MATERIAL_DEFAULTS, validate_material_properties
        mat = self._get_domain_material(name)
        if not hasattr(mat, 'get'):
            raise ValueError(f"Material '{name}': expected a dict of properties, got {mat!r}.")
        props = {k: mat.get(k, default) for k, default in MATERIAL_DEFAULTS.items()}
        validate_material_properties(name, props)
        return (float(props['eps_r']), float(props['mu_r']),
                float(props['sigma']), float(props['tan_delta']))

    def _material_signature(self):
        """Hashable fingerprint of everything material-related in the system."""
        if self._mesh is None:
            return None
        try:
            names = sorted(set(self._mesh.GetMaterials()))
            return tuple((n, self._material_props(n)) for n in names)
        except Exception:
            return None

    def _note_assembled(self) -> None:
        """The matrices are those of the present materials; modes of others go."""
        self._assembled_signature = signature = self._material_signature()
        if signature != self._matrix_materials:
            self._matrix_materials = signature
            self._resonant_mode_cache = {}
            self._eigenvalues_cache = self._eigenvectors_cache = None

    def _materials_changed(self) -> bool:
        """True if the matrices were assembled with other materials."""
        now = self._material_signature()
        return None not in (now, self._matrix_materials) and now != self._matrix_materials

    def _check_materials(self) -> None:
        """Refuse modes of matrices that were assembled with other materials."""
        if self._materials_changed():
            raise self._need(
                "The materials changed since the matrices were assembled",
                f"{self._typed()}.solve(...)",
                note=f"If only the resonances are needed, `{self._typed()}"
                     f".assemble_matrices()` is enough.")

    def _is_lossy(self) -> bool:
        """True if any material is lossy (sigma > 0 or tan_delta > 0).

        A lossy system is complex, so its FE spaces and solutions are complex.
        """
        if self._mesh is None:
            return False
        try:
            names = set(self._mesh.GetMaterials())
        except Exception:
            return False
        for name in names:
            _e, _m, sigma, tand = self._material_props(name)
            if sigma > 0 or tand > 0:
                return True
        return False

    def _build_loss_cfs(self):
        """``(sigma_cf, eps_tand_cf)`` over the mesh materials.

        ``eps_tand_cf`` is eps_r * tan_delta (the imaginary part of eps_r).
        Each is None when that loss is zero everywhere: a zero coefficient
        would drop the trial/test functions from the form (and assemble an
        empty matrix).
        """
        sig, epst = [], []
        for name in self.mesh.GetMaterials():
            eps_r, _mu, sigma, tand = self._material_props(name)
            sig.append(sigma)
            epst.append(eps_r * tand)
        return (CoefficientFunction(sig) if any(sig) else None,
                CoefficientFunction(epst) if any(epst) else None)

    def _build_material_cfs(self):
        """Build CoefficientFunctions for eps_r and mu_r from mesh materials.

        Returns a (eps_r_cf, mu_r_cf) pair that can be used directly in
        bilinear forms over the full mesh.  Each mesh material name is looked
        up via ``_get_domain_material`` so PEC-subtracted geometries (where
        only non-PEC domains remain) work transparently.
        """
        mat_names = list(self.mesh.GetMaterials())
        eps_vals = []
        mu_vals = []
        for name in mat_names:
            eps_r, mu_r, _sigma, _tand = self._material_props(name)
            eps_vals.append(eps_r)
            mu_vals.append(mu_r)
        eps_r_cf = CoefficientFunction(eps_vals)
        mu_r_cf = CoefficientFunction(mu_vals)

        if any(v != 1.0 for v in eps_vals) or any(v != 1.0 for v in mu_vals):
            pr.debug(f"materials: eps_r {eps_vals}, mu_r {mu_vals}")

        return eps_r_cf, mu_r_cf

    def draw_material_cf(self, which='eps'):

        eps_r_cf, mu_r_cf = self._build_material_cfs()
        if which == 'eps':
            _display_webgui_fallback(Draw(BoundaryFromVolumeCF(eps_r_cf), self.mesh))
        elif which == 'mu':
            _display_webgui_fallback(Draw(BoundaryFromVolumeCF(mu_r_cf), self.mesh))
