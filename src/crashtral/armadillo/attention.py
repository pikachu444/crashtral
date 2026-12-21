"""§3.2 and Appendix B.1.2. Rotary attention over rest-coordinate streams."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, hidden, outputs):
    """§3.2. Widths for projections not specified by Table 5 are explicit in configuration."""
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def rotary(heads, coordinates, wavelength):
    """§3.2. Rotate Q/K [heads, tokens, channels] with the same Cartesian phases."""
    pairs = heads.size(-1) // 6
    frequency = (
        2
        * math.pi
        / torch.logspace(
            math.log10(wavelength[0]), math.log10(wavelength[1]), pairs, device=heads.device
        )
    )
    angles = (coordinates.float().unsqueeze(-1) * frequency).flatten(1)
    real, imaginary = heads[..., : 6 * pairs].float().reshape(*heads.shape[:-1], 3 * pairs, 2).unbind(-1)
    cosine, sine = angles.cos(), angles.sin()
    rotated = torch.stack(
        [real * cosine - imaginary * sine, real * sine + imaginary * cosine], -1
    ).flatten(-2)
    return torch.cat((rotated.to(heads.dtype), heads[..., 6 * pairs :]), -1)


class Attention(nn.Module):
    """§3.2, Appendix B.1.2. Self or directed cross attention, with optional adjacency."""

    def __init__(self, width, heads, wavelength=None, zero_initial=False):
        """Appendix B.1.2. Vehicle-wide output starts as zero."""
        super().__init__()
        self.heads = heads
        self.wavelength = wavelength
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        if zero_initial:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def reshape(self, tokens):
        """§3.2. Partition token channels across parallel attention heads."""
        return tokens.reshape(len(tokens), self.heads, -1).transpose(0, 1)

    def forward(self, source, context, source_position=None, context_position=None, allowed=None):
        """§3.2, Fig. 19b. True entries permit an attention edge."""
        queries = self.reshape(self.query(source))
        keys = self.reshape(self.key(context))
        values = self.reshape(self.value(context))
        if self.wavelength is not None:
            queries = rotary(queries, source_position, self.wavelength)
            keys = rotary(keys, context_position, self.wavelength)
        output = F.scaled_dot_product_attention(queries, keys, values, attn_mask=allowed)
        return self.output(output.transpose(0, 1).reshape_as(source))


class Block(nn.Module):
    """§3.2. AdaLN-conditioned self-attention block for one stream."""

    def __init__(self, config, feedforward):
        """Appendix D Table 5. Both part and patch streams use trunk width."""
        super().__init__()
        width = config["width"]
        self.attention = Attention(width, config["heads"], config["rope_wavelength_mm"])
        self.feedforward = mlp(width, feedforward, width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.zeros(4, width))

    def forward(self, tokens, centers, condition):
        """§3.2. Adaptive shifts and scales enter each block."""
        scale, shift, next_scale, next_shift = (self.modulation + condition).unbind(0)
        normalized = self.norm(tokens) * (1 + scale) + shift
        tokens = tokens + self.attention(normalized, normalized, centers, centers)
        return tokens + self.feedforward(self.norm(tokens) * (1 + next_scale) + next_shift)
