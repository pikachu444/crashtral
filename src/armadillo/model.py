"""Crashtral §3.2, Appendix D Table 5 and transfer §5. Model assembly and backbone transfer."""

from dataclasses import replace
import torch
from torch import nn
from .adapter import prepare, transform_route, features, deformable_route
from .backbone import Backbone
from .decoder import Decoder


class Armadillo(nn.Module):
    """§3.2, Fig. 2. One shell query; no target fields enter the network."""

    def __init__(self, config):
        """Table 5. One resolved JSON preset drives both halves."""
        super().__init__()
        self.config = config
        self.backbone = Backbone(config)
        self.decoder = Decoder(config)

    def forward(self, sample, stats, route=None, rotation=None, metadata=None):
        """§3.1–3.2. Inputs are geometry, speed, gap, time and optional Table 1 metadata."""
        mesh = sample.mesh
        if mesh.tets is not None:
            raise ValueError("C3D10 is a separate study")
        if route is None:
            if rotation is not None:
                raise ValueError("augmented queries require canonical routes")
            route = prepare(mesh, self.config)
        route = deformable_route(mesh, route, self.config)
        route = transform_route(
            {key: value.to(mesh.coords.device) for key, value in route.items()}, rotation
        )
        selected = route["shell_indices"]
        kind = {}
        if getattr(mesh, "solid", None) is not None:
            kind["solid"] = mesh.solid[selected]
            route["solid_patch"] = torch.zeros(
                len(route["patch_part"]), dtype=torch.bool, device=selected.device
            ).scatter_(0, route["element_patch"], kind["solid"])
        surface = replace(
            mesh,
            shells=mesh.shells[selected],
            part_id=mesh.part_id[selected],
            material_id=mesh.material_id[selected],
            thickness=mesh.thickness[selected],
            **kind,
        )
        element, node, centers, host = features(surface, route, self.config)
        encoded = self.backbone(sample, element, host, route, metadata, rotation)
        _, scale = stats.at(sample.time, rotation)
        prediction = self.decoder(surface, encoded, route, centers, node, scale)
        for field in ("von_mises", "plastic_strain"):
            values = prediction[field]
            if kind:
                values = values.masked_fill(kind["solid"], 0.0)
            prediction[field] = values.new_zeros(len(mesh.shells)).index_copy(0, selected, values)
        return prediction

    def save_transfer(self, path):
        """§5 transfer experiments. Local checkpoint format keeps only encoder/trunk state."""
        with open(path, "xb") as stream:
            torch.save(
                dict(backbone=self.backbone.state_dict(), config=self.config, format="armadillo6"),
                stream,
            )

    def load_backbone(self, path, freeze=False):
        """§5 transfer. Strict backbone loading; retain new decoder and target statistics."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != "armadillo6":
            raise ValueError("unexpected checkpoint")
        for key in [
            "width",
            "depth",
            "patch_size",
            "heads",
            "part_depth",
            "conditioning",
            "element_width",
            "exchange_after",
        ]:
            if saved["config"][key] != self.config[key]:
                raise ValueError(f"incompatible {key}")
        self.backbone.load_state_dict(saved["backbone"], strict=True)
        self.backbone.requires_grad_(not freeze)
