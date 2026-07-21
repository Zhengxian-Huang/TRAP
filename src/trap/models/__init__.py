from trap.models.base import BaseVLAAdapter
from trap.models.graspvla import GraspVLAAdapter
from trap.models.instructvla import InstructVLAAdapter
from trap.models.molmoact import MolmoActAdapter


def build_adapter(config, device):
    name = config.model_name
    if name == "molmoact":
        return MolmoActAdapter(config, device)
    if name == "instructvla":
        return InstructVLAAdapter(config, device)
    if name == "graspvla":
        return GraspVLAAdapter(config, device)
    raise ValueError(f"Unknown model adapter: {name}")


__all__ = ["BaseVLAAdapter", "MolmoActAdapter", "InstructVLAAdapter", "GraspVLAAdapter", "build_adapter"]

