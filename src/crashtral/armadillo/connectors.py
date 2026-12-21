"""Appendix B Tables 1–2 and Fig. 19. Structured connectors with missing-value flags."""

import torch
from torch import nn
from torch.nn import functional as F
from .attention import Attention, mlp


def connector_inputs(mesh, route, host, config, metadata=None, rotation=None):
    """Appendix B.1.1. Returns [J,M,20] members and [J,44] property values plus flags."""
    metadata = metadata or {}
    indices = mesh.pairs
    attached = metadata.get("attached", indices >= 0) & (indices >= 0)
    if not attached.any(1).all():
        raise ValueError("orphan connector")
    endpoints = indices.clamp_min(0)
    positions = mesh.coords[endpoints]
    member_count = attached.sum(1)
    centers = (positions * attached[:, :, None]).sum(1) / member_count[:, None]
    offsets = positions - centers[:, None]
    normals = host["normal"][endpoints]
    known_normal = (normals.norm(dim=-1) > 1e-5).float()
    material = host["material"][endpoints]
    known = torch.isfinite(material)
    scales = positions.new_tensor(config["material_scales"])
    gap = metadata.get("gap_mm", torch.zeros_like(known_normal)) / material[:, :, 0].clamp_min(1e-6)
    middle = metadata.get("middle", torch.zeros_like(gap))
    tied = metadata.get("tie", torch.zeros_like(gap))
    # Table 2, offsets 0..2, distance 3, normal 4..7, material 8..15, attachment 16..19.
    member = torch.cat(
        [
            offsets / config["position_scale_mm"],
            route["barrier"][endpoints, None] / config["position_scale_mm"],
            normals,
            known_normal[..., None],
            torch.stack([torch.nan_to_num(material / scales), known.float()], -1).flatten(2),
            torch.stack([gap, attached.float(), middle, tied], -1),
        ],
        dim=-1,
    )
    properties = positions.new_full((len(indices), len(config["connector_properties"])), float("nan"))
    if "properties" in metadata:
        supplied = metadata["properties"]
        if supplied.shape != properties.shape:
            raise ValueError("Table 1 requires 22 columns")
        properties.copy_(supplied)
    pair_distance = torch.cdist(positions, positions)
    properties[:, 0] = pair_distance.masked_fill(~(attached[:, None] & attached[:, :, None]), 0).amax(
        (1, 2)
    )
    properties[:, 1] = member_count
    properties[:, 2] = positions.new_tensor(
        [mesh.node_part[row[mask]].unique().numel() for row, mask in zip(endpoints, attached)]
    )
    if rotation is not None:
        properties[:, 18:21] = properties[:, 18:21] @ rotation.T
    flags = torch.isfinite(properties)
    properties = torch.nan_to_num(properties) / positions.new_tensor(config["connector_scales"])
    kinds = metadata.get("kinds", indices.new_zeros(len(indices)))
    roles = metadata.get("roles", torch.zeros_like(indices))
    return member, attached, torch.cat([properties, flags.float()], 1), kinds, roles, centers


class ConnectorEncoder(nn.Module):
    """Appendix B.1.1, Fig. 19a. Member roles, masked mean/max, kind and conditioning."""

    def __init__(self, config):
        """Tables 1–2. Eight roles (generic, six joint roles, weld/bond)."""
        super().__init__()
        width = config["connector_width"]
        member_width = config["member_width"]
        self.member = mlp(20, config["member_hidden"], member_width)
        self.role = nn.Embedding(8, member_width)
        self.kind = nn.Embedding(len(config["connector_kinds"]), width)
        self.project = mlp(
            2 * member_width + 2 * len(config["connector_properties"]), config["connector_hidden"], width
        )
        self.condition = nn.Linear(config["width"], width)

    def forward(self, features, condition):
        """Fig. 19a. Neither padding nor unhosted members enter the reductions."""
        member, attached, properties, kinds, roles, centers = features
        embedded = self.member(member) + self.role(roles.clamp_min(0))
        masked = embedded.masked_fill(~attached[..., None], 0)
        mean = masked.sum(1) / attached.sum(1, keepdim=True)
        maximum = embedded.masked_fill(~attached[..., None], -torch.inf).amax(1)
        pooled = self.project(torch.cat((mean, maximum, properties), -1))
        return pooled + self.kind(kinds) + self.condition(condition), centers


class Exchange(nn.Module):
    """Appendix B.1.2, Fig. 19b. Four ordered reads, two independently gated patch updates."""

    def __init__(self, config):
        """Fig. 19b. Separate global and local weights; global outputs begin at zero."""
        super().__init__()
        width, heads = config["connector_width"], config["connector_heads"]
        self.reduce = nn.Linear(config["width"], width)
        self.expand = nn.Linear(width, config["width"], bias=False)
        self.gates = nn.Parameter(torch.full((2,), config["connector_gate"]))
        self.local_read = Attention(width, heads)
        self.local_write = Attention(width, heads)
        self.global_read = Attention(width, heads, config["connector_rope_mm"], True)
        self.global_write = Attention(width, heads, config["connector_rope_mm"], True)
        self.norm = nn.LayerNorm(width)

    def forward(self, patches, joints, adjacency, patch_centers, member_centers):
        """Fig. 19b. Each reverse read uses the just-updated connector tokens."""
        reduced = self.norm(self.reduce(patches))
        joints = joints + self.local_read(self.norm(joints), reduced, allowed=adjacency)
        linked = adjacency.any(0)
        updates = torch.zeros_like(reduced)
        updates[linked] = self.local_write(
            reduced[linked], self.norm(joints), allowed=adjacency[:, linked].T.contiguous()
        ).to(reduced.dtype)
        patches = patches + self.gates[0] * self.expand(updates)
        reduced = self.norm(self.reduce(patches))
        context = torch.cat([reduced, self.norm(joints)])
        positions = torch.cat([patch_centers, member_centers])
        joints = joints + self.global_read(self.norm(joints), context, member_centers, positions)
        feedback = self.global_write(reduced, self.norm(joints), patch_centers, member_centers)
        return patches + self.gates[1] * self.expand(feedback), joints


class ElementRead(nn.Module):
    """Appendix B.1.2, Fig. 19c. Sparse per-element cross-attention to nearest connectors."""

    def __init__(self, config):
        """Fig. 19c. Do not allocate a dense [elements,connectors] matrix."""
        super().__init__()
        width = config["connector_width"]
        self.heads = config["connector_heads"]
        self.query = nn.Linear(config["element_width"], width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, config["element_width"], bias=False)
        self.gate = nn.Parameter(torch.tensor(config["connector_gate"]))

    def forward(self, elements, joints, route):
        """Fig. 19c. A row with no close joint has exactly zero correction."""
        linked = route["present"].any(1)
        if not linked.any():
            return elements
        nearest = route["nearest"][linked]
        rows, degree = nearest.shape
        query = self.query(elements[linked]).reshape(rows, self.heads, 1, -1)
        key, value = (
            self.key_value(joints)[nearest]
            .view(rows, degree, 2, self.heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attention = F.scaled_dot_product_attention(
            query, key, value, attn_mask=route["present"][linked, None, None, :]
        )
        update = torch.zeros_like(elements)
        update[linked] = self.output(attention.flatten(1)).to(elements.dtype)
        return elements + self.gate * update
