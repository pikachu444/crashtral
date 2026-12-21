"""§3.1, Appendix A.2 and Table 5. Optional mixed-corner adapter for the dynamic network.
The FE exporter in this project supplies quads. This interface uses -1 in storage and zero
in padded network features so that a real zero-based node 0 remains addressable.
"""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch.nn import functional as F
from crashbench.data.schema import Mesh


@dataclass(frozen=True)
class MixedMesh(Mesh):
    """§3.1. shells[E,8] carries all connectivity. solid[E] distinguishes tet4 from quad4."""

    solid: torch.Tensor | None = None

    def to(self, device):
        """§3.1. Transfer the element-kind column with the nodes."""
        return replace(
            self,
            **{key: value.to(device) for key, value in vars(self).items() if torch.is_tensor(value)},
        )


def facets(corners, solid):
    """Appendix A.2. Shell edge or solid face, with standard tet4/hex8 ordering."""
    if not solid:
        return [tuple((node, corners[(index + 1) % len(corners)])) for index, node in enumerate(corners)]
    if len(corners) == 4:
        return list(combinations(corners, 3))
    faces = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    return [tuple(corners[index] for index in face) for face in faces]


def geometry(positions, connectivity, parts, solid, moving):
    """Appendix A.2. Shared facets connect elements within a part. The tool stays external."""
    if connectivity.shape != (len(parts), 8) or solid.shape != parts.shape or solid.dtype != np.bool_:
        raise ValueError("expected [E,8] connectivity and [E] bool solid flags")
    centers = np.empty((len(parts), 3))
    groups = defaultdict(list)
    tool = []
    for index, row in enumerate(connectivity):
        corners = row[row >= 0].tolist()
        count = len(corners)
        if (
            not np.all(row[count:] == -1)
            or count != len(set(corners))
            or count not in ((4, 8) if solid[index] else (3, 4))
            or max(corners) >= len(positions)
        ):
            raise ValueError("invalid padded connectivity")
        centers[index] = positions[corners].mean(0)
        if parts[index] == moving:
            if solid[index]:
                raise ValueError("provide the impactor surface")
            tool.append(corners if count == 4 else corners + [corners[-1]])
        for facet in facets(corners, solid[index]):
            groups[(parts[index], tuple(sorted(facet)))].append(index)
    rows, columns, costs = [], [], []
    for (_, facet), neighbors in groups.items():
        for first, second in combinations(neighbors, 2):
            middle = positions[list(facet)].mean(0)
            cost = np.linalg.norm(centers[first] - middle) + np.linalg.norm(centers[second] - middle)
            if cost <= 0:
                raise ValueError("coincident element centers")
            rows.append(first)
            columns.append(second)
            costs.append(cost)
    graph = csr_matrix((costs, (rows, columns)), shape=(len(parts), len(parts)))
    return centers, graph + graph.T, np.asarray(tool, dtype=np.int64)


def mirrored(mesh):
    """Table 6. Reverse local orientation without moving any padding into the corner list."""
    output = mesh.shells.clone()
    counts = (output >= 0).sum(1)
    for solid, permutation in [
        (False, [0, 2, 1]),
        (False, [0, 3, 2, 1]),
        (True, [0, 2, 1, 3]),
        (True, [0, 3, 2, 1, 4, 7, 6, 5]),
    ]:
        mask = (mesh.solid == solid) & (counts == len(permutation))
        output[mask, : len(permutation)] = mesh.shells[mask][:, permutation]
    return output


def mixed_features(mesh, route, config):
    """§3.1–3.2. Padded eight-corner geometry. Element norms and thickness belong to shells."""
    from .objective import mean_index

    coords = mesh.coords
    valid = mesh.shells >= 0
    indices = mesh.shells.clamp_min(0)
    corners = coords[indices]
    centers = (corners * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
    distances = route["barrier"][indices, None] / config["position_scale_mm"]
    offsets = (corners - centers[:, None]) / config["element_scale_mm"]
    ordered = (torch.cat([offsets, distances], dim=-1) * valid[:, :, None]).flatten(1)
    fourth = torch.where(valid[:, 3:4], corners[:, 3], corners[:, 2])
    normals = F.normalize(
        torch.linalg.cross(corners[:, 2] - corners[:, 0], fourth - corners[:, 1]), dim=-1
    )
    normals = normals.masked_fill(mesh.solid[:, None], 0.0)
    thickness = mesh.thickness.masked_fill(mesh.solid, 0.0)
    material = F.one_hot(mesh.material_id, config["material_classes"]).float()
    surface = torch.cat((normals, thickness[:, None], material), dim=1)
    element = torch.cat((ordered, surface, mesh.solid.float()[:, None]), dim=1)
    nodes = indices[valid]
    aggregate = mean_index(surface.repeat_interleave(valid.sum(1), 0), nodes, len(coords))
    normal = F.normalize(aggregate[:, :3], dim=1)
    node = torch.cat(
        (
            (coords - coords[torch.unique(nodes)].mean(0)) / config["position_scale_mm"],
            route["barrier"][:, None] / config["position_scale_mm"],
            normal,
            aggregate[:, 3:],
        ),
        dim=1,
    )
    return element, node, centers, normal, aggregate
