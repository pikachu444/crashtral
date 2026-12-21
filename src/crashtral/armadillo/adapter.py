"""§3.1–3.2, Appendix B Tables 1–2. Project-specific mapping of quadrilateral FE inputs."""

import math
import torch
from torch.nn import functional as F
from crashtral.schema import PARAM_SCALES
from .objective import mean_index, unique_pairs
from .fields import valid_elements
from .geometry import routing


def prepare(mesh, config):
    """Appendix A.2 and Eq. (9). Cache only topology, geometry and static masks."""
    route = routing(mesh, config)
    route["edge_pairs"] = unique_pairs(mesh.shells[valid_elements(mesh, None, config)]).cpu()
    return route


def transform_route(route, rotation):
    """Table 6. Rotate rest centers with the mesh. Incidence and scalar distances are invariant."""
    if rotation is None:
        return route
    return dict(
        route,
        patch_centers=route["patch_centers"] @ rotation.T,
        part_centers=route["part_centers"] @ rotation.T,
    )


def conditioning(sample, config):
    """§3.2. Fourier time features, impact speed and initial clearance only by default."""
    time = sample.time.reshape(1)
    frequencies = math.pi * 2.0 ** torch.arange(1 - config["condition_bands"], 1, device=time.device)
    names = list(PARAM_SCALES)
    if config.get("design_vector", False):
        if sample.params.shape != (len(config["conditioning"]),):
            raise ValueError("design parameter count")
        indices = list(range(len(config["conditioning"])))
    else:
        if sample.params.shape != (len(names),):
            raise ValueError("expected normalized velocity and barrier distance")
        indices = [names.index(name) for name in config["conditioning"]]
    return torch.cat(
        [
            sample.params[indices],
            time / config["time_scale_ms"],
            (time * frequencies).sin(),
            (time * frequencies).cos(),
        ]
    )


def element_input_width(config):
    """§3.2, Table 5. Padded eight-corner interface for common shell/solid projection."""
    return 8 * 4 + 3 + 1 + config["material_classes"] + 1


def node_input_width(config):
    """§3.2. Centered rest coordinate, tool distance, surface normal, thickness and material ID."""
    return 3 + 1 + 3 + 1 + config["material_classes"]


def features(mesh, route, config):
    """§3.2, Table 2. Return [E,F], [N,G], [E,3] and nodal host properties."""
    if getattr(mesh, "solid", None) is not None:
        from .mixed import mixed_features

        element, node, centers, normals, nodal = mixed_features(mesh, route, config)
        return element, node, centers, host_features(mesh.coords, nodal, normals, config)
    coords = mesh.coords
    shells = mesh.shells
    corners = coords[shells]
    centers = corners.mean(1)
    normal = F.normalize(
        torch.linalg.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]), dim=1
    )
    material = F.one_hot(mesh.material_id, num_classes=config["material_classes"]).float()
    corners_input = torch.cat(
        [
            (corners - centers[:, None]) / config["element_scale_mm"],
            route["barrier"][shells, None] / config["position_scale_mm"],
        ],
        dim=-1,
    )
    padded = F.pad(corners_input, (0, 0, 0, 8 - shells.size(1))).flatten(1)
    element = torch.cat(
        [padded, normal, mesh.thickness[:, None], material, torch.zeros_like(mesh.thickness[:, None])], 1
    )
    nodes = shells.flatten()
    sheet = torch.cat([normal, mesh.thickness[:, None], material], 1)
    nodal = mean_index(sheet.repeat_interleave(shells.shape[1], 0), nodes, len(coords))
    normals = F.normalize(nodal[:, :3], dim=1)
    node = torch.cat(
        [
            (coords - coords[torch.unique(shells)].mean(0)) / config["position_scale_mm"],
            route["barrier"][:, None] / config["position_scale_mm"],
            normals,
            nodal[:, 3:],
        ],
        1,
    )
    return element, node, centers, host_features(coords, nodal, normals, config)


def host_features(coords, nodal, normals, config):
    """Table 2. Unknown materials retain missingness without invented strength."""
    lookup = coords.new_full((config["material_classes"], 3), float("nan"))
    for material_id, values in config["host_material_GPa_GPa_kgmm3"].items():
        lookup[int(material_id)] = coords.new_tensor(values)
    values = lookup[nodal[:, 4:].argmax(1)]
    return dict(material=torch.cat([nodal[:, 3:4], values], 1), normal=normals)


def deformable_route(mesh, route, config):
    """Appendix B.1. Keep the tool for distance queries but exclude fixture and tool tokens."""
    if "shell_indices" in route:
        return route
    indices = torch.where(valid_elements(mesh, None, config))[0].cpu()
    if not len(indices):
        raise ValueError("empty body")
    keep = route["element_patch"][indices].unique(sorted=True)
    member = torch.isin(route["node_patch"], keep)
    part, part_ids = route["patch_part"][keep].unique(sorted=True, return_inverse=True)
    remap = torch.full_like(route["patch_part"], -1)
    remap[keep] = torch.arange(len(keep))
    adjacent = remap[route["neighbors"][indices]]
    if ((adjacent < 0) & (route["weights"][indices] > 0)).any():
        raise ValueError("cross-part LIIF")
    local = route["local"][:, keep]
    if len(local) and not local.any(1).all():
        raise ValueError("orphan connector after removing fixtures")
    owner = remap[route["element_patch"][indices]]
    return dict(
        route,
        shell_indices=indices,
        element_patch=owner,
        slots=owner * config["patch_size"] + route["slots"][indices] % config["patch_size"],
        patch_part=part_ids,
        patch_centers=route["patch_centers"][keep],
        part_centers=route["part_centers"][part],
        patch_radius=route["patch_radius"][keep],
        part_radius=route["part_radius"][part],
        nodes=route["nodes"][member],
        node_patch=remap[route["node_patch"][member]],
        neighbors=adjacent.clamp_min(0),
        weights=route["weights"][indices],
        smooth=route["smooth"][keep][:, keep],
        local=local,
        nearest=route["nearest"][indices],
        present=route["present"][indices],
    )
