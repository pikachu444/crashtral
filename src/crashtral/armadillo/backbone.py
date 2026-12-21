"""§3.2 and Table 5. Pretrainable backbone independent of downstream field heads."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .attention import Block, mlp
from .connectors import ConnectorEncoder, Exchange, connector_inputs
from .adapter import element_input_width, conditioning
from .objective import mean_index


class Tokenizer(nn.Module):
    """§3.2 and Appendix A.2. Concatenate ordered embeddings in fixed-width patch slots."""

    def __init__(self, config):
        """Table 5. Shell and solid encoders can be independent."""
        super().__init__()
        self.capacity = config["patch_size"]
        self.embed = mlp(element_input_width(config), config["encoder_hidden"], config["element_width"])
        self.project = nn.Linear(self.capacity * config["element_width"], config["width"])

    def forward(self, features, route):
        """Appendix A.2. Zero-fill unoccupied slots, retaining the element order."""
        embedded = self.embed(features)
        count = len(route["patch_part"])
        slots = embedded.new_zeros(count * self.capacity, embedded.size(-1))
        return self.project(slots.index_copy(0, route["slots"], embedded).view(count, -1))


class Backbone(nn.Module):
    """§3.2. Disjoint patch/part streams. Connector tokens never enter patch self-attention."""

    def __init__(self, config):
        """Appendix D Table 5. Part blocks are distributed evenly, an unspecified layout choice."""
        super().__init__()
        self.config = config
        width = config["width"]
        self.tokenizer = Tokenizer(config)
        self.solid_tokenizer = Tokenizer(config) if config["separate_solid"] else None
        count = len(config["conditioning"]) + 1 + 2 * config["condition_bands"]
        self.embed_condition = mlp(count, config["condition_hidden"], width)
        self.modulation = nn.Linear(width, width * 4)
        self.trunk = nn.ModuleList(Block(config, config["ff"]) for _ in range(config["depth"]))
        self.part_stream = nn.ModuleList(
            Block(config, config["part_ff"]) for _ in range(config["part_depth"])
        )
        self.feedback = nn.ModuleList(nn.Linear(width, width) for _ in self.part_stream)
        self.part_layers = {
            ((i + 1) * config["depth"] - 1) // config["part_depth"]: i
            for i in range(config["part_depth"])
        }
        self.connector = ConnectorEncoder(config)
        self.exchanges = nn.ModuleList(Exchange(config) for _ in range(2))
        self.normalize_part = nn.LayerNorm(width)
        self.normalize_patch = nn.LayerNorm(width)

    def apply_block(self, block, tokens, centers, condition):
        """Table 5. Optional recomputation for large models."""
        if self.config["checkpointing"] and self.training:
            return checkpoint(block, tokens, centers, condition, use_reentrant=False)
        return block(tokens, centers, condition)

    def forward(self, sample, element, host, route, metadata=None, rotation=None, solid=False):
        """Fig. 2 and Fig. 19. Produce [P,D], [parts,D] and optional [J,C] vectors."""
        encode = self.solid_tokenizer if solid and self.solid_tokenizer is not None else self.tokenizer
        patches = encode(element, route)
        if "solid_patch" in route and self.solid_tokenizer is not None:
            patches = torch.where(
                route["solid_patch"][:, None], self.solid_tokenizer(element, route), patches
            )
        state = self.embed_condition(conditioning(sample, self.config))
        condition = self.modulation(state).view(4, -1)
        joints = None
        if len(sample.mesh.pairs):
            inputs = connector_inputs(sample.mesh, route, host, self.config, metadata, rotation)
            joints, joint_centers = self.connector(inputs, state)
        parts = None
        for index, layer in enumerate(self.trunk):
            if joints is not None and index in (0, self.config["exchange_after"]):
                exchange = self.exchanges[int(index != 0)]
                patches, joints = exchange(
                    patches, joints, route["local"], route["patch_centers"], joint_centers
                )
            patches = self.apply_block(layer, patches, route["patch_centers"], condition)
            if index in self.part_layers:
                slot = self.part_layers[index]
                pooled = mean_index(patches, route["patch_part"], len(route["part_centers"]))
                current = pooled if parts is None else (pooled + parts) * (0.5**0.5)
                parts = self.apply_block(
                    self.part_stream[slot], current, route["part_centers"], condition
                )
                patches = patches + self.feedback[slot](parts)[route["patch_part"]]
        return self.normalize_patch(patches), self.normalize_part(parts), joints
