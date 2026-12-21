"""Appendix A.2. Precompute connectivity and routing on CPU; no response values."""

from collections import defaultdict, Counter
from itertools import combinations
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def hilbert(positions, bits):
    """Appendix A.2, Algorithm 1. Skilling axes-to-transpose order, ties use original element index."""
    positions = positions.copy()
    for bit in range(bits - 1, 0, -1):
        bit_mask = 1 << bit
        low = bit_mask - 1
        for axis in range(3):
            high_mask = positions[:, axis] & bit_mask != 0
            correction = (positions[:, 0] ^ positions[:, axis]) & low
            positions[high_mask, 0] ^= low
            positions[~high_mask, 0] ^= correction[~high_mask]
            positions[~high_mask, axis] ^= correction[~high_mask]
    positions[:, 1] ^= positions[:, 0]
    positions[:, 2] ^= positions[:, 1]
    correction = np.zeros(len(positions), dtype=np.int64)
    for bit in range(bits - 1, 0, -1):
        correction[positions[:, 2] & 1 << bit != 0] ^= (1 << bit) - 1
    positions ^= correction[:, None]
    distance = np.zeros(len(positions), dtype=np.int64)
    for bit in range(bits - 1, -1, -1):
        for axis in range(3):
            distance = distance << 1 | positions[:, axis] >> bit & 1
    return distance


def dual(positions, shells, part):
    """Appendix A.2, Algorithm 1. Same-part shared-edge graph with centroid to edge midpoint costs."""
    lookup = defaultdict(list)
    centroids = positions[shells].mean(1)
    for left_index, row in enumerate(shells.tolist()):
        for first, second in zip(row, row[1:] + row[:1]):
            if first != second:
                lookup[int(part[left_index]), min(first, second), max(first, second)].append(left_index)
    edges = [
        (left_index, right_index, first, second)
        for (_, first, second), ids in lookup.items()
        for left_index, right_index in combinations(ids, 2)
        if left_index != right_index
    ]
    if not edges:
        return csr_matrix((len(shells), len(shells)))
    left_index, right_index, first, second = np.asarray(edges).T
    mid = (positions[first] + positions[second]) * 0.5
    edge_lengths = np.linalg.norm(centroids[left_index] - mid, axis=1) + np.linalg.norm(
        centroids[right_index] - mid, axis=1
    )
    graph = csr_matrix((edge_lengths, (left_index, right_index)), shape=(len(shells), len(shells)))
    return graph + graph.T


def components(graph, ids):
    """Appendix A.2, Algorithm 1. Restrict the graph before finding connected regions."""
    left_count, second = connected_components(graph[ids][:, ids], directed=False)
    return [ids[second == left_index] for left_index in range(left_count)]


def split(graph, ids, max_elements, trials):
    """Appendix A.2, Algorithm 1. Try far poles, rank by distance difference and minimize fragment count then cut."""
    local_graph = graph[ids][:, ids]
    patch_count = (len(ids) + max_elements - 1) // max_elements
    left_count = round(len(ids) * (patch_count // 2) / patch_count)
    dist = lambda left_index: dijkstra(local_graph, indices=int(left_index), directed=False)
    far = dist(np.argmin(np.diff(local_graph.indptr)))
    best = None
    for _ in range(trials):
        pole = int(far.argmax())
        from_pole = dist(pole)
        from_opposite = dist(from_pole.argmax())
        order = np.argsort(from_pole - from_opposite, kind="stable")
        left, right = (np.sort(ids[order[:left_count]]), np.sort(ids[order[left_count:]]))
        regions = components(graph, left) + components(graph, right)
        if len(regions) == 2:
            return regions
        score = (len(regions), graph[left][:, right].nnz)
        if best is None or score < best[0]:
            best = (score, regions)
        far = (
            np.minimum(far, np.minimum(from_pole, from_opposite))
            if _
            else np.minimum(from_pole, from_opposite)
        )
    return best[1]


def patches(graph, centroids, max_elements, trials, bits):
    """Appendix A.2, Algorithm 1. Merge by shared boundary, then order from Hilbert start by a shortest-path walk."""
    if max_elements < 1:
        raise ValueError("K must be positive")
    todo = components(graph, np.arange(len(centroids)))
    parts = []
    while todo:
        ids = todo.pop()
        if len(ids) <= max_elements:
            parts.append(ids)
        else:
            todo.extend(split(graph, ids, max_elements, trials))
    sources, destinations = graph.nonzero()
    edges = sources < destinations
    while True:
        owner = np.empty(len(centroids), int)
        for start, bit_mask in enumerate(parts):
            owner[bit_mask] = start
        links = Counter(
            (
                (min(patch_left, patch_right), max(patch_left, patch_right))
                for patch_left, patch_right in zip(owner[sources[edges]], owner[destinations[edges]])
                if patch_left != patch_right
                and len(parts[patch_left]) + len(parts[patch_right]) <= max_elements
            )
        )
        if not links:
            break
        patch_left, patch_right = min(
            links,
            key=lambda positions: (-links[positions], parts[positions[0]][0], parts[positions[1]][0]),
        )
        parts[patch_left] = np.sort(np.r_[parts[patch_left], parts[patch_right]])
        parts.pop(patch_right)
    hilbert_keys = hilbert(
        np.rint(
            (centroids - centroids.min(0))
            * ((1 << bits) - 1)
            / max(np.ptp(centroids, axis=0).max(), 1e-09)
        ).astype(np.int64),
        bits,
    )
    result = []
    for ids in sorted(parts, key=lambda patch_left: patch_left[0]):
        path_distances = dijkstra(graph[ids][:, ids], directed=False)
        assert np.isfinite(path_distances).all()
        curr = np.argmin(hilbert_keys[ids])
        walk = []
        for walk_index in range(len(ids)):
            walk.append(ids[curr])
            path_distances[:, curr] = np.inf
            curr = path_distances[curr].argmin()
        result.append(np.array(walk))
    return result


def triangle2(queries, first, second, third):
    """§3.2. Exact closest-point distance to the triangulated rest tool."""
    ab = second - first
    ac = third - first
    ap = queries - first
    normal = np.cross(ab, ac)
    dot = lambda start, end: np.einsum("ij,ij->i", start, end)
    n2 = dot(normal, normal)
    inside = n2 > 1e-20
    plane_distance2 = dot(ap, normal) ** 2 / np.maximum(n2, 1e-20)
    best = np.full(len(queries), np.inf)
    for start, end in ((first, second), (second, third), (third, first)):
        e = end - start
        relative = queries - start
        inside &= dot(np.cross(e, relative), normal) >= -1e-12
        relative = relative - e * np.clip(dot(e, relative) / np.maximum(dot(e, e), 1e-20), 0, 1)[:, None]
        best = np.minimum(best, dot(relative, relative))
    return np.where(inside, plane_distance2, best)


def barrier_distance(positions, shells):
    """§3.2. Exact closest-point distance to the triangulated rest tool."""
    if len(shells) == 0:
        raise ValueError("no moving impactor")
    tri = np.concatenate((shells[:, [0, 1, 2]], shells[:, [0, 2, 3]]))
    pts = positions[tri]
    mid = pts.mean(1)
    rad = np.linalg.norm(pts - mid[:, None], axis=-1).max(1)
    best = cKDTree(positions[np.unique(shells)]).query(positions)[0]
    tree = cKDTree(mid)
    for start in range(0, len(positions), 192):
        queries = positions[start : start + 192]
        buf = best[start : start + 192]
        candidates = tree.query_ball_point(queries, buf + max(rad) + 1e-07)
        point_rows = np.repeat(np.arange(len(queries)), [len(bit_mask) for bit_mask in candidates])
        triangle_rows = np.concatenate(candidates).astype(int)
        keep = (
            np.linalg.norm(queries[point_rows] - mid[triangle_rows], axis=-1)
            <= buf[point_rows] + rad[triangle_rows] + 1e-07
        )
        point_rows, triangle_rows = (point_rows[keep], triangle_rows[keep])
        np.minimum.at(
            buf,
            point_rows,
            np.sqrt(triangle2(queries[point_rows], *pts[triangle_rows].transpose(1, 0, 2))),
        )
    return best


def radius(index, offsets, count):
    """§3.2, Eq. (3). Project choice: RMS lever arm for dimensionless rotation logits."""
    squared = np.sum(offsets**2, axis=1)
    return np.sqrt(
        np.bincount(index, weights=squared, minlength=count) / np.bincount(index, minlength=count)
    ).clip(min=1e-5)


def connector_map(centers, positions, members, nodes, patches, patch_count, config):
    """Appendix B.1.2, Fig.19c. Rank by closest member, not connector center."""
    local = np.zeros((len(members), patch_count), bool)
    count = config["connector_neighbors"]
    nearest = np.zeros((len(centers), count), int)
    present = np.zeros_like(nearest, dtype=bool)
    if not len(members):
        return local, nearest, present
    for row, ends in enumerate(members):
        local[row, patches[np.isin(nodes, ends[ends >= 0])]] = True
    if not local.any(1).all():
        raise ValueError("connector with no attached member")
    valid = members >= 0
    points = positions[members[valid]]
    owners = np.nonzero(valid)[0]
    nearby = cKDTree(points).query_ball_point(centers, config["connector_radius_mm"])
    for row, candidates in enumerate(nearby):
        if not candidates:
            continue
        distances = np.linalg.norm(points[candidates] - centers[row], axis=1)
        ordered = sorted(
            set(owners[candidates]), key=lambda key: (min(distances[owners[candidates] == key]), key)
        )
        selected = ordered[:count]
        nearest[row, : len(selected)] = selected
        present[row, : len(selected)] = True
    return local, nearest, present


def routing(mesh, config):
    """§3.2, Appendix A.2. Rest-only arrays for E elements, P patches, N nodes and J connectors."""
    coords = mesh.coords.detach().cpu().double().numpy()
    shells = mesh.shells.cpu().numpy()
    part = mesh.part_id.cpu().numpy()
    members = mesh.pairs.cpu().numpy()
    if getattr(mesh, "solid", None) is None:
        centers = coords[shells].mean(1)
        graph = dual(coords, shells, part)
        tool = shells[part == config["moving_part"]]
    else:
        from .mixed import geometry

        centers, graph, tool = geometry(
            coords, shells, part, mesh.solid.cpu().numpy(), config["moving_part"]
        )
    capacity = config["patch_size"]
    groups = patches(graph, centers, capacity, config["pole_trials"], config["hilbert_bits"])
    patch_count = len(groups)
    owner = np.empty(len(shells), int)
    slots = owner.copy()
    for patch, elements in enumerate(groups):
        owner[elements] = patch
        slots[elements] = patch * capacity + np.arange(len(elements))
    assert len(np.unique(slots)) == len(shells)
    labels, part_owner = np.unique([part[chunk[0]] for chunk in groups], return_inverse=True)
    for name, actual in (("patch", patch_count), ("part", len(labels)), ("connector", len(members))):
        limit = config[name + "_token_limit"]
        if limit is not None and actual > limit:
            raise ValueError(f"{name} token capacity exceeded; refusing to truncate")
    patch_centers = np.stack([centers[chunk].mean(0) for chunk in groups])
    part_centers = np.stack(
        [coords[np.unique(shells[(part == label)[:, None] & (shells >= 0)])].mean(0) for label in labels]
    )
    nodes, patch_index = np.unique(
        np.stack([shells.ravel(), np.repeat(owner, shells.shape[1])], 1), axis=0
    ).T
    incidence = nodes >= 0
    nodes, patch_index = nodes[incidence], patch_index[incidence]
    neighbors = np.full((len(shells), 1 + config["liif_neighbors"]), -1)
    neighbors[:, 0] = owner
    smooth = np.zeros((patch_count, patch_count))
    for label in range(len(labels)):
        same_part = np.where(part_owner == label)[0]
        elements = np.where(part_owner[owner] == label)[0]
        distances = cdist(centers[elements], patch_centers[same_part])
        distances[same_part[None, :] == owner[elements, None]] = np.inf
        count = min(config["liif_neighbors"], len(same_part) - 1)
        neighbors[elements, 1 : count + 1] = same_part[
            np.argsort(distances, axis=1, kind="stable")[:, :count]
        ]
        separation = cdist(patch_centers[same_part], patch_centers[same_part])
        spacing = np.median(np.sort(separation, axis=1)[:, 1]) if len(same_part) > 1 else 1.0
        bandwidth = max(spacing * config["smooth_bandwidth"], 1e-6)
        kernel = np.exp(-0.5 * (separation / bandwidth) ** 2)
        kernel[separation > config["smooth_radius"] * bandwidth] = 0
        smooth[np.ix_(same_part, same_part)] = kernel / kernel.sum(1, keepdims=True)
    distance = np.linalg.norm(patch_centers[neighbors] - centers[:, None], axis=-1)
    weights = np.where(neighbors >= 0, 1 / (1e-6 + distance), 0.0)
    local, nearest, present = connector_map(
        centers, coords, members, nodes, patch_index, patch_count, config
    )
    fields = dict(
        element_patch=owner,
        patch_part=part_owner,
        patch_centers=patch_centers,
        part_centers=part_centers,
        slots=slots,
        nodes=nodes,
        node_patch=patch_index,
        neighbors=neighbors.clip(min=0),
        weights=weights / weights.sum(1, keepdims=True),
        smooth=smooth,
        local=local,
        nearest=nearest,
        present=present,
        barrier=np.zeros(len(coords)) if config.get("static_solid") else barrier_distance(coords, tool),
        patch_radius=radius(patch_index, coords[nodes] - patch_centers[patch_index], patch_count),
        part_radius=radius(
            part_owner[patch_index], coords[nodes] - part_centers[part_owner[patch_index]], len(labels)
        ),
    )
    return {
        key: torch.as_tensor(array, dtype=torch.float32 if array.dtype.kind == "f" else None)
        for key, array in fields.items()
    }
