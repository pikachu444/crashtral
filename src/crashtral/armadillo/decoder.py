"""§3.2, Eq. (3) and Appendix B Fig. 19c. Hierarchical field readout."""

import math
import torch
from torch import nn
from .attention import mlp
from .connectors import ElementRead
from .adapter import node_input_width
from .objective import mean_index, blend


def rotate(offsets, logits, scale, radius, span):
    """§3.2, Eq. (3). Local unit convention: one logit gives atan2(s_tau,R_rms) radians."""
    angle = span * logits.float() * torch.atan2(scale.expand_as(radius), radius).unsqueeze(-1)
    length = angle.norm(dim=-1, keepdim=True)
    cross = torch.linalg.cross(angle, offsets.float())
    return (
        offsets
        + torch.sinc(length / math.pi) * cross
        + 0.5 * torch.sinc(length / (2 * math.pi)).square() * torch.linalg.cross(angle, cross)
    )


def motion(coords, route, part_params, patch_params, coefficients, scale, span):
    """§3.2, Eq. (3). Part motion, smoothed patch correction, then local quadratic field."""
    nodes = route["nodes"]
    patch = route["node_patch"]
    part = route["patch_part"][patch]
    correction = route["smooth"] @ patch_params.float()
    local = coords[nodes] - route["patch_centers"][patch]
    lever = coords[nodes] - route["part_centers"][part]
    rotated = rotate(lever, part_params[part, 3:], scale, route["part_radius"][part], span)
    arm = rotate(local, part_params[part, 3:], scale, route["part_radius"][part], span)
    adjusted = rotate(arm, correction[patch, 3:], scale, route["patch_radius"][patch], span)
    rigid = (
        ((rotated - lever) + (adjusted - arm)) / scale + part_params[part, :3] + correction[patch, :3]
    )
    x, y, z = (local / route["patch_radius"][patch, None]).unbind(-1)
    basis = torch.stack([torch.ones_like(x), x, y, z, x * x, y * y, z * z, x * y, x * z, y * z], 1)
    quadratic = (basis[:, None, :] @ coefficients[patch].float().reshape(-1, 10, 3)).squeeze(1)
    return blend(rigid, route, len(coords)), blend(quadratic, route, len(coords))


class Decoder(nn.Module):
    """§3.2, Eq. (3), Eq. (8). Part and patch rigid heads default to independent weights."""

    def __init__(self, config):
        """Table 5 specifies element widths; hidden readout sizes are project choices."""
        super().__init__()
        self.config = config
        width = config["width"]
        channels = config["element_width"]
        self.part_motion = nn.Linear(width, 6)
        self.patch_motion = self.part_motion if config["share_motion_heads"] else nn.Linear(width, 6)
        self.quadratic = nn.Linear(width, 3 * config["quad_terms"])
        self.unpack = nn.Linear(width, config["patch_size"] * channels)
        self.solid_unpack = (
            nn.Linear(width, config["patch_size"] * channels) if config["separate_solid"] else None
        )
        self.liif = mlp(width + 3, config["liif_hidden"], channels)
        self.nearby = ElementRead(config)
        self.node_input = nn.Linear(node_input_width(config), channels)
        self.node_head = mlp(channels, config["node_hidden"], 3)
        self.element_head = mlp(channels, config["decoder_hidden"], 2)

    def decode_elements(self, patches, joints, centers, route, solid=False):
        """§3.2. Project [P,D] to [P,K,C], gather [E,C] and add same-part LIIF reads."""
        project = self.solid_unpack if solid and self.solid_unpack is not None else self.unpack
        unpacked = project(patches)
        if "solid_patch" in route and self.solid_unpack is not None:
            unpacked = torch.where(route["solid_patch"][:, None], self.solid_unpack(patches), unpacked)
        tokens = unpacked.view(-1, self.config["element_width"])[route["slots"]]
        adjacent = route["neighbors"]
        positions = (centers[:, None] - route["patch_centers"][adjacent]) / route["patch_radius"][
            adjacent, None
        ]
        neighbors = self.liif(torch.cat([patches[adjacent], positions], dim=-1))
        tokens = tokens + (route["weights"].unsqueeze(-1) * neighbors).sum(1)
        return self.nearby(tokens, joints, route) if joints is not None else tokens

    def node_features(self, elements, connectivity, node):
        """§3.2. Average embeddings incident to each node, then add its own input."""
        copies = elements.repeat_interleave(connectivity.size(1), 0)
        if connectivity.size(1) == 8:
            keep = connectivity.flatten() >= 0
            return mean_index(copies[keep], connectivity.flatten()[keep], len(node)) + self.node_input(
                node
            )
        return mean_index(copies, connectivity.flatten(), len(node)) + self.node_input(node)

    def forward(self, mesh, encoded, route, centers, node, scale):
        """§3.2 Eq. (3). Rigid, quadratic, and h paths remain observable for Eq. (8)."""
        patches, parts, joints = encoded
        elements = self.decode_elements(patches, joints, centers, route)
        hidden = self.node_features(elements, mesh.shells, node)
        node_correction = self.node_head(hidden).float()
        stress, plastic = self.element_head(elements).float().unbind(1)
        with torch.autocast(device_type=mesh.coords.device.type, enabled=False):
            rigid, quadratic = motion(
                mesh.coords,
                route,
                self.part_motion(parts.float()),
                self.patch_motion(patches.float()),
                self.quadratic(patches.float()),
                scale,
                self.config["angular_span"],
            )
            residual = quadratic + self.config["node_factor"] * node_correction
        return dict(
            displacement=rigid + residual,
            residual=residual,
            rigid=rigid,
            u_quad=quadratic,
            h=node_correction,
            von_mises=stress,
            plastic_strain=plastic,
        )
