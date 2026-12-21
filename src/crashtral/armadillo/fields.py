"""§3.1, Appendix A.1 Eqs. (7)–(9) and Appendix D Table 6. Physical-unit dataset adapter."""

import math
from dataclasses import dataclass, replace
import torch


def body(mesh, config):
    """Appendix A.1, Eq. (7). Node mask from deformable shell incidence, including E03 support exclusion."""
    ids = mesh.shells[mesh.material_id != config["rigid_material"]].flatten()
    ids = ids[ids >= 0]
    return torch.zeros(len(mesh.coords), dtype=torch.bool, device=ids.device).scatter_(0, ids, True)


def valid_shells(mesh, active, config):
    """Appendix A.1. Keep VM and plastic supervision only on active deformable shells."""
    valid = valid_elements(mesh, active, config)
    return valid if getattr(mesh, "solid", None) is None else valid & ~mesh.solid


def valid_elements(mesh, active, config):
    """Appendix A.1 element terms. The legacy exporter rejects trajectories with eroded shells."""
    good = mesh.material_id != config["rigid_material"]
    if active is None:
        return good
    if active.shape[-1] != len(good):
        raise ValueError("activity must be per element")
    return good & active.eq(1)


def regular_frames(times, config):
    """Appendix A.1. Match the registered clock, excluding FE stop-window duplicates."""
    spacing = config["grid_ms"]
    ticks = (times / spacing).round().long()
    mask = (ticks > 0) & ((times - spacing * ticks).abs() <= config["time_tolerance_ms"])
    if len(ticks[mask].unique()) != mask.sum():
        raise ValueError("duplicate physical query time")
    return mask


@dataclass
class Norm:
    """Appendix A.1. Mean [T,3], scalar displacement RMS [T], and two pooled (mean,std) pairs."""

    mu: torch.Tensor
    s: torch.Tensor
    vm: torch.Tensor
    eps: torch.Tensor
    config: dict

    def to(self, device):
        """Appendix A.1. Transfer only frozen training statistics."""
        return Norm(*(tensor.to(device) for tensor in (self.mu, self.s, self.vm, self.eps)), self.config)

    def at(self, time, transform=None):
        """Appendix A.1. Interpolate nothing across unsupported timestamps."""
        spacing = self.config["grid_ms"]
        tick = (time / spacing).round().long().reshape(())
        if (
            abs(float(time) - float(tick) * spacing) > self.config["time_tolerance_ms"]
            or tick < 0
            or tick >= len(self.s)
            or self.s[tick] <= 0
        ):
            raise ValueError("time outside training support")
        mean = self.mu[tick]
        if transform is not None:
            mean = mean @ transform.T
        return mean, self.s[tick]

    def normalize(self, targets, time, transform=None):
        """Appendix A.1 Eq. (7). EPS transformation precedes standardization."""
        mean, scale = self.at(time, transform)
        if self.config.get("displacement_only"):
            return {"displacement": (targets["displacement"] - mean) / scale}
        return dict(
            displacement=(targets["displacement"] - mean) / scale,
            von_mises=(targets["von_mises"] - self.vm[0]) / self.vm[1],
            plastic_strain=(
                torch.asinh(targets["plastic_strain"] / self.config["eps_scale"]) - self.eps[0]
            )
            / self.eps[1],
        )

    def physical(self, fields, time, transform=None):
        """Appendix A.1. Invert normalization for physical validation and output."""
        mean, scale = self.at(time, transform)
        if self.config.get("displacement_only"):
            return {"displacement": fields["displacement"] * scale + mean}
        return dict(
            displacement=fields["displacement"] * scale + mean,
            von_mises=fields["von_mises"] * self.vm[1] + self.vm[0],
            plastic_strain=self.config["eps_scale"]
            * torch.sinh(fields["plastic_strain"] * self.eps[1] + self.eps[0]),
        )

    @classmethod
    def fit(cls, data, config):
        """Appendix A.1. Pool training trajectories by time. Withheld trajectories cannot enter."""
        if data.split != "train" or not len(data):
            raise ValueError("training split required")
        sums = {}
        moments = torch.zeros(2, 3, dtype=torch.double)
        for index in range(len(data)):
            sample = data.sample(index, slice(None))
            keep = regular_frames(sample.time, config)
            ticks = (sample.time[keep] / config["grid_ms"]).round().long()
            nodes = body(sample.mesh, config)
            values = sample.targets["displacement"][keep][:, nodes].double()
            if not keep.any() or not torch.isfinite(values).all():
                raise ValueError("bad displacement observations")
            for tick, frame in zip(ticks.tolist(), values):
                state = sums.setdefault(tick, torch.zeros(5, dtype=torch.double))
                state[0] += len(frame)
                state[1:4] += frame.sum(0)
                state[4] += frame.square().sum()
            active = valid_shells(sample.mesh, sample.targets.get("active"), config)
            for row, field in enumerate(["von_mises", "plastic_strain"]):
                observations = sample.targets[field][keep]
                observed = observations[active[keep]] if active.ndim == 2 else observations[:, active]
                observed = observed.double()
                if row:
                    observed = torch.asinh(observed / config["eps_scale"])
                if not torch.isfinite(observed).all():
                    raise ValueError("bad active elements")
                moments[row] += torch.stack(
                    (observed.new_tensor(observed.numel()), observed.sum(), observed.square().sum())
                )
        mean = torch.zeros(max(sums) + 1, 3)
        scale = torch.zeros(len(mean))
        for tick, state in sums.items():
            center = state[1:4] / state[0]
            mean[tick] = center
            scale[tick] = ((state[4] / state[0] - center.square().sum()) / 3).clamp_min(1e-16).sqrt()
        if (moments[:, 0] <= 0).any():
            raise ValueError("no active elements")
        field_mean = moments[:, 1] / moments[:, 0]
        std = (moments[:, 2] / moments[:, 0] - field_mean.square()).clamp_min(1e-16).sqrt()
        return cls(mean, scale, *torch.stack([field_mean, std], 1).float(), config)


def transform_sample(sample, rotation):
    """Table 6. Transform mesh and polar displacement vectors; retain shell normal orientation."""
    shells = sample.mesh.shells
    if torch.linalg.det(rotation) < 0:
        from .mixed import mirrored

        shells = (
            shells[:, [0, 3, 2, 1]]
            if getattr(sample.mesh, "solid", None) is None
            else mirrored(sample.mesh)
        )
    mesh = replace(
        sample.mesh,
        coords=sample.mesh.coords @ rotation.T,
        shells=shells,
        key=sample.mesh.key + str(rotation.tolist()),
    )
    targets = dict(sample.targets, displacement=sample.targets["displacement"] @ rotation.T)
    return replace(sample, mesh=mesh, targets=targets)


def augment(sample, rng, example, config):
    """Table 6. Reflection across the approved longitudinal plane, then yaw in the local FE frame."""
    settings = config["augment"]
    angle = math.radians(rng.uniform(-settings["yaw_degrees"], settings["yaw_degrees"]))
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = sample.time.new_tensor([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    axis = settings["mirror_axes"].get(example)
    if axis is not None and rng.random() < settings["mirror_probability"]:
        if axis not in (0, 1):
            raise ValueError("unregistered mirror")
        rotation[:, axis] *= -1
    return transform_sample(sample, rotation), rotation
