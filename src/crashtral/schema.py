"""Tensor records for a single geometry and a time query (§3.1, Appendix B)."""

from dataclasses import dataclass, fields, replace

from torch import Tensor

# Only these two normalized channels are consumed by the default model.
PARAM_SCALES = {"velocity": 10.0, "barrier_distance": 10.0}
PARAM_DIM = len(PARAM_SCALES)


@dataclass(frozen=True)
class Mesh:
    """Rest geometry with zero-based incidence and connector endpoints."""

    coords: Tensor       # [nodes, 3] mm
    shells: Tensor       # [elements, 4] or padded [elements, 8] for MixedMesh
    part_id: Tensor      # [elements]
    thickness: Tensor    # [elements] mm
    node_part: Tensor    # [nodes]
    material_id: Tensor  # [elements]
    pairs: Tensor        # [connectors, 2] node indices
    parts: Tensor        # [connectors, 2] part labels
    key: str
    tets: Tensor | None = None  # reject unreduced high-order elements at model input

    def to(self, device):
        updates = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                updates[field.name] = value.to(device)
        return replace(self, **updates)


@dataclass(frozen=True)
class Sample:
    """A geometry, normalized conditioning vector, time in ms and optional labels."""

    mesh: Mesh
    params: Tensor
    time: Tensor
    targets: dict[str, Tensor]

    def to(self, device):
        return replace(
            self,
            mesh=self.mesh.to(device),
            params=self.params.to(device),
            time=self.time.to(device),
            targets={name: value.to(device) for name, value in self.targets.items()},
        )
