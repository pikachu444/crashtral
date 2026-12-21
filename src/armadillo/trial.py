"""§3.3 & Appendix D, Table 6. Paired CPU diagnostic, independent of full-training launchers."""

import math
import torch
from .fields import body, regular_frames
from .objective import losses
from .optim import update


def check_release(config):
    """Table 6. A diagnostic cannot release the project training queue."""
    if (
        config.get("hold", True)
        or config.get("pending_full_audit", True)
        or not config.get("release_id")
    ):
        raise RuntimeError("training on hold pending fidelity audit")


def queries(cases, config):
    """Appendix D. Draw from the Cartesian run/available-query pool without replacement per pass."""
    if cases.split != "train":
        raise ValueError("training inputs required")
    return [
        (index, frame)
        for index in range(len(cases))
        for frame in torch.where(regular_frames(cases.times(index), config))[0].tolist()
    ]


def step_batch(model, optimizers, batch, stats, weights, step, total):
    """Table 6. Accumulate the average gradient of independent variable-size samples."""
    model.train()
    log = {name: 0.0 for name in weights}
    for sample, route, rotation in batch:
        prediction = model(sample, stats, route, rotation)
        loss, terms = losses(sample, prediction, stats, route, rotation, weights)
        (loss / len(batch)).backward()
        for name, value in terms.items():
            log[name] += float(value.detach()) / len(batch)
    norm = update(model, optimizers, step, total)
    return dict(
        components=log,
        loss=sum(weights[key] * log[key] for key in weights),
        preclip_norm=norm,
        lr=[optimizer.param_groups[0]["lr"] for optimizer in optimizers],
    )


@torch.inference_mode()
def validate(models, validation, stats, route_for):
    """Appendix A.1 inversion. Deformable case-level trajectory relative L2 and component RMSE in mm."""
    if validation.split != "val":
        raise ValueError("validation only")
    for model in models.values():
        model.eval()
    results = []
    for index, design in enumerate(validation.runs):
        frames = torch.where(regular_frames(validation.times(index), stats.config))[0].tolist()
        sums = {name: 0.0 for name in models}
        target_energy = 0.0
        components = 0
        for frame in frames:
            sample = validation.sample(index, frame)
            route = route_for(sample.mesh)
            mask = body(sample.mesh, stats.config)
            truth = sample.targets["displacement"][mask].double()
            target_energy += float(truth.square().sum())
            components += truth.numel()
            for name, model in models.items():
                normalized = model(sample, stats, route)
                inferred = stats.physical(normalized, sample.time)["displacement"][mask]
                sums[name] += float((inferred - truth).square().sum())
        if not target_energy > 0:
            raise ValueError("zero reference energy")
        for name, squared in sums.items():
            if not math.isfinite(squared):
                raise FloatingPointError("invalid validation prediction")
            results.append(
                dict(
                    case=design.run_id,
                    arm=name,
                    frames=len(frames),
                    relative_pct=100 * math.sqrt(squared / target_energy),
                    rmse_mm=math.sqrt(squared / components),
                )
            )
    return results
