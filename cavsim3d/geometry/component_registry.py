# component_registry.py
"""Component tags and the compute method of a geometry."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, Optional, Any, Union
import hashlib
import json


class ComputeMethod(Enum):
    """
    Method for computing electromagnetic solution.
    
    Attributes
    ----------
    NUMERIC : 
        Full numerical solution using FEM
    ANALYTICAL :
        Closed-form analytical solution (when available)
    SEMI_ANALYTICAL :
        Analytical modes with numerical corrections
    """
    NUMERIC = auto()
    ANALYTICAL = auto()
    SEMI_ANALYTICAL = auto()
    
    def __str__(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class ComponentTag:
    """
    Immutable identifier for a component configuration.
    
    Two components with the same tag are considered identical for solving
    purposes, enabling solution reuse.
    """
    geometry_type: str
    geometry_hash: str
    mesh_hash: str
    transform_hash: str = ""
    version: str = "1.0"
    
    def __str__(self) -> str:
        return f"{self.geometry_type}:{self.geometry_hash[:8]}"
    
    def __repr__(self) -> str:
        return (
            f"ComponentTag({self.geometry_type}, "
            f"geo={self.geometry_hash[:8]}..., "
            f"mesh={self.mesh_hash[:8]}...)"
        )
    
    @property
    def full_hash(self) -> str:
        """Complete hash combining all components."""
        combined = f"{self.geometry_type}:{self.geometry_hash}:{self.mesh_hash}:{self.transform_hash}:{self.version}"
        return hashlib.sha256(combined.encode()).hexdigest()
    
    def matches(self, other: 'ComponentTag', ignore_mesh: bool = False) -> bool:
        """
        Check if this tag matches another.
        
        Parameters
        ----------
        other : ComponentTag
            Tag to compare with
        ignore_mesh : bool
            If True, only compare geometry (not mesh parameters)
        """
        if self.geometry_type != other.geometry_type:
            return False
        if self.geometry_hash != other.geometry_hash:
            return False
        if not ignore_mesh and self.mesh_hash != other.mesh_hash:
            return False
        return True
    
    @classmethod
    def from_params(
        cls,
        geometry_type: str,
        params: Dict[str, Any],
        mesh_params: Optional[Dict[str, Any]] = None,
        transform: Optional[Dict[str, Any]] = None
    ) -> 'ComponentTag':
        """Create tag from parameter dictionaries."""
        geo_str = json.dumps(params, sort_keys=True, default=str)
        mesh_str = json.dumps(mesh_params or {}, sort_keys=True, default=str)
        transform_str = json.dumps(transform or {}, sort_keys=True, default=str)
        
        return cls(
            geometry_type=geometry_type,
            geometry_hash=hashlib.sha256(geo_str.encode()).hexdigest(),
            mesh_hash=hashlib.sha256(mesh_str.encode()).hexdigest(),
            transform_hash=hashlib.sha256(transform_str.encode()).hexdigest()
        )


class TaggableMixin:
    """
    Mixin that adds tagging capability to geometries.
    
    Subclasses should implement `_get_geometry_params()` and optionally
    `_get_mesh_params()` for proper tag computation.
    """
    
    _tag: Optional[ComponentTag] = None
    _custom_tag: Optional[str] = None
    _compute_method: ComputeMethod = ComputeMethod.NUMERIC
    
    @property
    def tag(self) -> ComponentTag:
        """Unique identifier for this component's configuration."""
        if self._tag is None:
            self._tag = self._compute_tag()
        return self._tag
    
    @property
    def custom_tag(self) -> Optional[str]:
        """User-defined tag for easier identification."""
        return self._custom_tag
    
    @custom_tag.setter
    def custom_tag(self, value: str) -> None:
        self._custom_tag = value
    
    @property
    def compute_method(self) -> ComputeMethod:
        """Method for computing the solution."""
        return self._compute_method
    
    @compute_method.setter
    def compute_method(self, method: Union[ComputeMethod, str]) -> None:
        if isinstance(method, str):
            method = ComputeMethod[method.upper()]
        self._compute_method = method
    
    @property
    def supports_analytical(self) -> bool:
        """Whether this geometry supports analytical solution."""
        return False
    
    def _compute_tag(self) -> ComponentTag:
        """Compute tag from current state."""
        return ComponentTag.from_params(
            geometry_type=self.__class__.__name__,
            params=self._get_geometry_params(),
            mesh_params=self._get_mesh_params()
        )
    
    def _get_geometry_params(self) -> Dict[str, Any]:
        """Override to return geometry parameters for hashing."""
        return {}
    
    def _get_mesh_params(self) -> Dict[str, Any]:
        """Override to return mesh parameters for hashing."""
        return {'maxh': getattr(self, 'maxh', None)}
    
    def invalidate_tag(self) -> None:
        """Invalidate cached tag (call after modifying geometry)."""
        self._tag = None
