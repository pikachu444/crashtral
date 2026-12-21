"""Armadillo §3.2 and Appendix D Tables 5–6. Project choices are explicitly configurable."""

import copy
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "conf/armadillo.json"


def load(preset=None, path=DEFAULT):
    """Resolve one Table 5 preset and the single common Table 6 plan."""
    data = json.loads(Path(path).read_text())
    name = preset or data["default"]
    config = copy.deepcopy(data)
    config.pop("presets")
    config["name"] = name
    config.update(data["architecture"])
    config.update(data["presets"][name])
    config.pop("architecture")
    if config["heads"] * config["head_width"] != config["width"] or config["head_width"] < 6:
        raise ValueError("invalid head size")
    if (
        not 0 < config["exchange_after"] < config["depth"]
        or not 0 < config["part_depth"] <= config["depth"]
    ):
        raise ValueError("invalid exchange or part depth")
    if (
        config["connector_width"] % config["connector_heads"]
        or config["connector_width"] // config["connector_heads"] < 6
    ):
        raise ValueError("invalid connector attention")
    if config["patch_size"] < 1 or config["pole_trials"] < 1 or config["quad_terms"] != 10:
        raise ValueError("invalid geodesic or quadratic schema")
    if len(config["connector_properties"]) != 22 or len(config["connector_scales"]) != 22:
        raise ValueError("Appendix B Table 1 schema")
    return config
