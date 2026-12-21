"""Appendix D, Table 6. Configurable matrix optimizer, AdamW and WSD in optimizer steps."""

import math
import torch


def multiplier(step, total, config):
    """Table 6. The first and final warmup updates include the endpoints."""
    schedule = config["schedule"]
    warmup = schedule["warmup"]
    boundary = total * schedule["decay_start"]
    if not 1 <= step <= total or not 1 <= warmup <= boundary < total:
        raise ValueError("invalid WSD budget")
    if step <= warmup:
        fraction = (step - 1) / (warmup - 1) if warmup > 1 else 1.0
        return schedule["start"] + (1.0 - schedule["start"]) * fraction
    if step <= boundary:
        return 1.0
    fraction = (step - boundary) / (total - boundary)
    return schedule["finish"] + (1.0 - schedule["finish"]) * 0.5 * (1.0 + math.cos(math.pi * fraction))


def groups(model):
    """Table 6. Internal matrices, embedding/head matrices, then biases and normalizations."""
    internal, outer, no_decay = [], [], []
    prefixes = (
        "backbone.trunk.",
        "backbone.part_stream.",
        "backbone.exchanges.",
        "backbone.feedback.",
        "backbone.modulation.",
        "decoder.nearby.",
    )
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith(".modulation"):
            no_decay.append(parameter)
        elif parameter.ndim == 2 and name.startswith(prefixes):
            internal.append(parameter)
        else:
            outer.append(parameter)
    return internal, outer, no_decay


class MuonFP32(torch.optim.Muon):
    """Table 6. Newton–Schulz in FP32 for the ARM validation host without native BF16."""

    @torch.no_grad()
    def step(self, closure=None):
        """Table 6. Decoupled decay, Nesterov momentum and AdamW RMS adjustment."""
        if closure is not None:
            raise ValueError("no closures")
        for group in self.param_groups:
            rate = group["lr"]
            momentum = group["momentum"]
            for weight in group["params"]:
                if weight.grad is None:
                    continue
                gradient = weight.grad.float()
                if gradient.ndim != 2:
                    raise ValueError("Muon requires matrices")
                state = self.state[weight]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(gradient)
                buffer = state["momentum_buffer"]
                buffer.lerp_(gradient, 1 - momentum)
                direction = gradient.lerp(buffer, momentum) if group["nesterov"] else buffer
                transpose = direction.size(0) > direction.size(1)
                if transpose:
                    direction = direction.T
                direction = direction / direction.norm().clamp_min(group["eps"])
                linear, cubic, quintic = group["ns_coefficients"]
                for _ in range(group["ns_steps"]):
                    gram = direction @ direction.T
                    direction = linear * direction + (cubic * gram + quintic * (gram @ gram)) @ direction
                weight.mul_(1 - rate * group["weight_decay"])
                scale = (
                    0.2 * math.sqrt(max(weight.shape))
                    if group["adjust_lr_fn"] == "match_rms_adamw"
                    else 1.0
                )
                weight.add_(direction.T if transpose else direction, alpha=-rate * scale)


def make_optim(model, config):
    """Table 6. The optimizer partition has no duplicated parameters, even with shared heads."""
    options = config["optimizer"]
    internal, outer, no_decay = groups(model)
    if options["other"] != "adamw" or options["matrix"] not in ("muon", "adamw"):
        raise ValueError("unsupported optimizer")
    optimizers = []
    if options["matrix"] == "muon" and internal:
        optimizers.append(
            MuonFP32(
                internal,
                lr=config["muon_lr"],
                momentum=options["momentum"],
                nesterov=options["nesterov"],
                ns_steps=options["ns_steps"],
                weight_decay=options["decay"],
                adjust_lr_fn="match_rms_adamw" if options["match_rms"] else None,
            )
        )
    else:
        outer.extend(internal)
    optimizers.append(
        torch.optim.AdamW(
            [
                dict(params=outer, weight_decay=options["decay"]),
                dict(params=no_decay, weight_decay=options["bias_decay"]),
            ],
            lr=options["adamw_lr"],
            betas=tuple(options["betas"]),
        )
    )
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["peak_lr"] = group["lr"]
    return optimizers


def update(model, optimizers, step, total, scaler=None):
    """Table 6. A single norm across both optimizers; a non-finite gradient aborts the entire step."""
    if scaler is not None:
        for optimizer in optimizers:
            scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), model.config["optimizer"]["clip"], error_if_nonfinite=True
    )
    fraction = multiplier(step, total, model.config)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["peak_lr"] * fraction
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
        optimizer.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.update()
    return float(norm)
