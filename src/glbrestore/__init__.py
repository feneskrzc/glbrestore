"""Restore UVs, normals, tangents, materials, textures and LODs that BoneDry drops from GLB assets."""
from .glb import Glb, GlbError
from .match import CorrespondenceError
from .restore import Options, prepare, restore

__version__ = "0.1.0"
__all__ = ["CorrespondenceError", "Glb", "GlbError", "Options", "prepare", "restore"]
