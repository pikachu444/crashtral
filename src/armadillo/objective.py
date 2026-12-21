"""§3.3 and Appendix A.1 Eqs. (7)–(9). Physical Kabsch fit, normalized errors."""

from itertools import combinations
import torch
from .fields import body, valid_shells, valid_elements


def mean_index(values, index, count):
    """§3.2, Eq. (3). Average contributions from unique incidences."""
    total = values.new_zeros((count,) + values.shape[1:]).index_add_(0, index, values)
    counts = torch.bincount(index, minlength=count).to(total.dtype).clamp_min(1)
    return total / counts.reshape((-1,) + (1,) * (values.ndim - 1))


def blend(values, route, num_nodes):
    """Appendix A.1 Eq. (8). Identical node blending for fitted and predicted motion."""
    return mean_index(values, route["nodes"], num_nodes)


@torch.no_grad()
def fitted(coords, displacement, route):
    """Appendix A.1 Eq. (8). Proper rigid transforms from per-patch 3×3 covariances."""
    nodes = route["nodes"]
    patches = route["node_patch"]
    count = len(route["patch_part"])
    rest = coords[nodes].double()
    target = rest + displacement[nodes].double()
    rest_center = mean_index(rest, patches, count)
    target_center = mean_index(target, patches, count)
    left = rest - rest_center[patches]
    right = target - target_center[patches]
    covariance = mean_index(left[:, :, None] * right[:, None, :], patches, count)
    u, _, vh = torch.linalg.svd(covariance)
    parity = torch.ones_like(u[:, 0])
    parity[:, -1] = torch.linalg.det(u @ vh).sign()
    rotation = (u * parity[:, None, :]) @ vh
    aligned = (left[:, None, :] @ rotation[patches]).squeeze(1) + target_center[patches]
    return blend(aligned - rest, route, len(coords)).to(coords.dtype)


def unique_pairs(shells):
    """Appendix A.1 Eq. (9). Deduplicate unordered co-element pairs across faces, including diagonals."""
    combinations_per_shell = list(combinations(range(shells.shape[1]), 2))
    pairs = shells[:, combinations_per_shell].reshape(-1, 2).sort(1).values
    return torch.unique(pairs[(pairs[:, 0] >= 0) & (pairs[:, 0] != pairs[:, 1])], dim=0)


def losses(sample, prediction, stats, route, transform=None, weights=None):
    """Appendix A.1 Eqs. (7)–(9), Table 6. Returned components are unweighted scalars."""
    config = stats.config
    weights = config["loss"] if weights is None else weights
    mesh = sample.mesh
    truth = sample.targets["displacement"]
    active = sample.targets.get("active")
    good = valid_shells(mesh, active, config)
    nodes = body(mesh, config)
    if not nodes.any():
        raise ValueError("no deformable nodes")
    targets = stats.normalize(sample.targets, sample.time, transform)
    _, scale = stats.at(sample.time, transform)
    error = prediction["displacement"].float() - targets["displacement"]
    residual = (truth - fitted(mesh.coords, truth, route)) / scale
    terms = dict(
        displacement=error[nodes].square().mean(),
        residual=(prediction["residual"][nodes] - residual[nodes]).square().mean(),
    )
    pairs = route.get("edge_pairs") if active is None else None
    if pairs is None:
        pairs = unique_pairs(mesh.shells[valid_elements(mesh, active, config)])
    zero = error[nodes].sum() * 0.0
    terms["edge"] = (
        (error[pairs[:, 0]] - error[pairs[:, 1]]).square().sum(1).mean() if len(pairs) else zero
    )
    for field in ("von_mises", "plastic_strain"):
        if config.get("displacement_only"):
            if weights[field] != 0 or field in sample.targets:
                raise ValueError("unavailable shell fields cannot be supervised")
            terms[field] = zero
            continue
        terms[field] = (
            (prediction[field][good].float() - targets[field][good]).square().mean()
            if good.any()
            else zero
        )
    if set(weights) != set(terms) or min(weights.values()) < 0:
        raise ValueError("five named nonnegative weights required")
    total = sum(weights[key] * value for key, value in terms.items())
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite loss")
    return total, terms
