from functools import lru_cache

import numpy as np
import torch

DOMAIN = 256.0
APERTURE = 0.002
THICKNESS = 1.0
K_MATRIX = 5e-15
K_FRACTURE = 1e-8
MIN_CHUNK_LENGTH = 1.0
EDGE_TYPES = ("matrix_matrix", "matrix_chunk", "along_fracture", "intersection")


def segment_subpieces(x1, y1, x2, y2, field_size, domain):
    h = domain / field_size
    dx, dy = x2 - x1, y2 - y1
    cuts = {0.0, 1.0}
    for start, delta in ((x1, dx), (y1, dy)):
        if abs(delta) < 1e-12:
            continue
        lo = int(np.ceil(min(start, start + delta) / h))
        hi = int(np.floor(max(start, start + delta) / h))
        for k in range(lo, hi + 1):
            t = (k * h - start) / delta
            if 0 < t < 1:
                cuts.add(t)

    pieces = []
    cuts = sorted(cuts)
    length = np.hypot(dx, dy)
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 1e-12:
            continue
        middle = (a + b) / 2
        col = int((x1 + middle * dx) // h)
        row = int((y1 + middle * dy) // h)
        if 0 <= col < field_size and 0 <= row < field_size:
            pieces.append((col, row, x1 + a * dx, y1 + a * dy,
                           x1 + b * dx, y1 + b * dy, (b - a) * length))
    return pieces


def prepare_endpoints(endpoints):
    endpoints = np.asarray(endpoints, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(endpoints).all():
        raise ValueError("Fracture endpoints contain NaN or infinity")
    result = []
    for x1, y1, x2, y2 in endpoints:
        dx, dy = x2 - x1, y2 - y1
        start, stop = 0.0, 1.0
        for p, q in ((-dx, x1 - 0.5), (dx, DOMAIN - 0.5 - x1),
                     (-dy, y1 - 0.5), (dy, DOMAIN - 0.5 - y1)):
            if abs(p) < 1e-12:
                if q < 0:
                    stop = -1.0
                    break
            elif p < 0:
                start = max(start, q / p)
            else:
                stop = min(stop, q / p)
        if start > stop:
            continue
        line = [x1 + start * dx, y1 + start * dy,
                x1 + stop * dx, y1 + stop * dy]
        if np.hypot(line[2] - line[0], line[3] - line[1]) >= 2.0:
            result.append(line)
    if not result:
        raise ValueError("No fracture of length >= 2 m remains inside the domain")
    return np.asarray(result)


def segment_distance(points, endpoints):
    start = endpoints[:, :2]
    direction = endpoints[:, 2:] - start
    relative = points[:, None] - start
    fraction = (relative * direction).sum(-1) / (direction * direction).sum(-1)
    nearest = start + np.clip(fraction, 0, 1)[..., None] * direction
    return np.linalg.norm(points[:, None] - nearest, axis=-1)


def ordered_endpoints(endpoints):
    result = endpoints.copy()
    reverse = ((result[:, 0] > result[:, 2])
               | ((result[:, 0] == result[:, 2]) & (result[:, 1] > result[:, 3])))
    result[reverse] = result[reverse][:, [2, 3, 0, 1]]
    return result


@lru_cache(maxsize=4)
def matrix_geometry(field_size):
    h = DOMAIN / field_size
    row, col = np.indices((field_size, field_size))
    xy = np.column_stack([col.ravel() + 0.5, row.ravel() + 0.5]) * h
    wells = np.array([[h / 2, h / 2], [DOMAIN - h / 2, DOMAIN - h / 2]])
    distances = np.linalg.norm(xy[:, None] - wells, axis=-1)
    features = np.column_stack([xy, distances]) / DOMAIN
    cells = np.arange(field_size ** 2).reshape(field_size, field_size)
    source = np.r_[cells[:, :-1].ravel(), cells[:-1].ravel()]
    target = np.r_[cells[:, 1:].ravel(), cells[1:].ravel()]
    return xy, features.astype(np.float32), wells, source, target


def split_chunks(endpoints, field_size):
    pieces, piece_parent, parent_pieces = [], [], []
    groups = []
    for parent, line in enumerate(endpoints):
        start = len(pieces)
        rows = segment_subpieces(*line, field_size, DOMAIN)
        pieces.extend(rows)
        piece_parent.extend([parent] * len(rows))
        indices = np.arange(start, len(pieces), dtype=np.int64)
        parent_pieces.append(indices)
        current, length, parent_groups = [], 0.0, []
        for index, piece in zip(indices, rows):
            current.append(index)
            length += piece[-1]
            if length >= MIN_CHUNK_LENGTH:
                parent_groups.append(current)
                current, length = [], 0.0
        if current:
            if parent_groups:
                parent_groups[-1].extend(current)
            else:
                parent_groups.append(current)
        groups.extend(parent_groups)

    pieces = np.asarray(pieces, dtype=np.float64)
    piece_parent = np.asarray(piece_parent, dtype=np.int64)
    piece_chunk = np.empty(len(pieces), dtype=np.int64)
    chunk_endpoints, chunk_xy, chunk_length, parent_id = [], [], [], []
    for chunk, group in enumerate(groups):
        values = pieces[group]
        lengths = values[:, 6]
        length = lengths.sum()
        centers = (values[:, 2:4] + values[:, 4:6]) / 2
        chunk_endpoints.append(np.r_[values[0, 2:4], values[-1, 4:6]])
        chunk_xy.append((centers * lengths[:, None]).sum(0) / length)
        chunk_length.append(length)
        parent_id.append(piece_parent[group[0]])
        piece_chunk[group] = chunk
    return (pieces, piece_parent, parent_pieces, piece_chunk,
            np.asarray(chunk_endpoints), np.asarray(chunk_xy),
            np.asarray(chunk_length), np.asarray(parent_id, dtype=np.int64))


def matrix_chunk_connections(pieces, piece_parent, piece_chunk, endpoints, field_size):
    h = DOMAIN / field_size
    sub = (np.arange(16) + 0.5) / 16
    qx, qy = np.meshgrid(sub, sub, indexing="xy")
    x = (pieces[:, 0, None] + qx.ravel()) * h
    y = (pieces[:, 1, None] + qy.ravel()) * h
    line = endpoints[piece_parent]
    dx, dy = (line[:, 2:] - line[:, :2]).T
    distance = np.abs(dy[:, None] * (x - line[:, 0, None])
                      - dx[:, None] * (y - line[:, 1, None]))
    distance = distance.mean(1) / np.hypot(dx, dy)

    cell = (pieces[:, 1] * field_size + pieces[:, 0]).astype(np.int64)
    keys, inverse = np.unique(piece_chunk * field_size ** 2 + cell, return_inverse=True)
    area = np.bincount(inverse, weights=pieces[:, 6] * THICKNESS)
    weighted_distance = np.bincount(inverse, weights=distance * pieces[:, 6] * THICKNESS)
    return keys % field_size ** 2, keys // field_size ** 2, area, weighted_distance / area


def intersection_connections(endpoints, pieces, parent_pieces, piece_chunk):
    source, target, distance = [], [], []
    seen = set()
    for i, first in enumerate(endpoints):
        x1, y1, x2, y2 = first
        for j in range(i + 1, len(endpoints)):
            x3, y3, x4, y4 = endpoints[j]
            denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            point = None
            if abs(denominator) >= 1e-12:
                t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
                u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denominator
                if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
                    point = np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
            if point is None:
                for a in first.reshape(2, 2):
                    matches = np.all(np.abs(endpoints[j].reshape(2, 2) - a) < 1e-6, axis=1)
                    if matches.any():
                        point = a
                        break
            if point is None:
                continue
            selected = []
            for parent in (i, j):
                ids = parent_pieces[parent]
                distances = segment_distance(point[None], pieces[ids, 2:6])[0]
                selected.append(ids[distances.argmin()])
            a, b = piece_chunk[selected]
            pair = (min(a, b), max(a, b))
            if pair in seen:
                continue
            seen.add(pair)
            centers = (pieces[selected, 2:4] + pieces[selected, 4:6]) / 2
            effective_distance = np.linalg.norm(centers - point, axis=1).sum()
            source.append(a)
            target.append(b)
            distance.append(effective_distance)
    return (np.asarray(source, dtype=np.int64), np.asarray(target, dtype=np.int64),
            np.asarray(distance))


def build_geometry(endpoints, field_size=64):
    endpoints = prepare_endpoints(endpoints)
    h, n_matrix = DOMAIN / field_size, field_size ** 2
    matrix_xy, matrix_features, wells, mm_source, mm_target = matrix_geometry(field_size)
    (pieces, piece_parent, parent_pieces, piece_chunk, chunk_endpoints,
     chunk_xy, chunk_length, parent_id) = split_chunks(endpoints, field_size)
    mf_cell, mf_chunk, mf_area, mf_distance = matrix_chunk_connections(
        pieces, piece_parent, piece_chunk, endpoints, field_size)
    along_source = np.flatnonzero(parent_id[:-1] == parent_id[1:])
    along_target = along_source + 1
    ii_source, ii_target, ii_distance = intersection_connections(
        endpoints, pieces, parent_pieces, piece_chunk)

    source = np.r_[mm_source, mf_cell, n_matrix + along_source, n_matrix + ii_source]
    target = np.r_[mm_target, n_matrix + mf_chunk, n_matrix + along_target, n_matrix + ii_target]
    sizes = [len(mm_source), len(mf_cell), len(along_source), len(ii_source)]
    kind = np.repeat(np.arange(4), sizes)
    d_source = np.r_[np.full(sizes[0], h / 2), mf_distance,
                     chunk_length[along_source] / 2, ii_distance / 2]
    d_target = np.r_[np.full(sizes[0], h / 2), np.full(sizes[1], APERTURE / 2),
                     chunk_length[along_target] / 2, ii_distance / 2]
    area = np.r_[np.full(sizes[0], h * THICKNESS), mf_area,
                 np.full(sizes[2] + sizes[3], APERTURE * THICKNESS)]
    centers = np.concatenate([matrix_xy, chunk_xy])
    delta = (centers[target] - centers[source]) / DOMAIN
    log_k = np.r_[np.zeros(n_matrix),
                  np.full(len(chunk_xy), np.log10(K_FRACTURE / K_MATRIX))]
    types = np.eye(4)[kind]
    forward = np.column_stack([delta, d_source / h, d_target / h,
                               area / (h * THICKNESS), log_k[source], log_k[target], types])
    backward = np.column_stack([-delta, d_target / h, d_source / h,
                                area / (h * THICKNESS), log_k[target], log_k[source], types])
    chunk_endpoints = ordered_endpoints(chunk_endpoints)
    endpoints = ordered_endpoints(endpoints)
    chunk_features = np.column_stack([chunk_endpoints, segment_distance(wells, chunk_endpoints).T])
    return dict(
        matrix_features=matrix_features,
        matrix_xy=(matrix_xy / DOMAIN).astype(np.float32),
        chunk_features=(chunk_features / DOMAIN).astype(np.float32),
        chunk_xy=(chunk_xy / DOMAIN).astype(np.float32),
        chunk_endpoints=(chunk_endpoints / DOMAIN).astype(np.float32),
        parent_endpoints=(endpoints / DOMAIN).astype(np.float32),
        parent_xy=((endpoints[:, :2] + endpoints[:, 2:]) / (2 * DOMAIN)).astype(np.float32),
        parent_id=parent_id,
        chunk_length=chunk_length.astype(np.float32),
        edge_index=np.stack([np.r_[source, target], np.r_[target, source]]),
        edge_attr=np.concatenate([forward, backward]).astype(np.float32),
        mf_index=np.stack([mf_cell, mf_chunk]),
        mf_attr=np.column_stack([mf_area / (h * THICKNESS), mf_distance / h]).astype(np.float32),
    )


def build_inputs(endpoints, field_size=64, matrix_permeability=None,
                 chunk_permeability=None, chunk_aperture=None, local_edge_area=None):
    graph = build_geometry(endpoints, field_size)
    from .data import add_parent_features
    graph = add_parent_features(graph, field_size)
    cells = field_size ** 2
    chunks = len(graph['parent_id'])
    parents = int(graph['parent_id'].max()) + 1
    properties = (matrix_permeability, chunk_permeability, chunk_aperture, local_edge_area)
    device = next((value.device for value in properties if torch.is_tensor(value)), None)

    def tensor(value, dtype=None):
        return torch.as_tensor(value, dtype=dtype, device=device)

    def property_tensor(value, count, default):
        if value is None:
            return torch.full((1, count), default, dtype=torch.float32, device=device)
        value = tensor(value, torch.float32)
        if value.numel() == 1:
            return value.reshape(1, 1).expand(1, count)
        return value.reshape(1, count)

    geometry = {
        'valid': torch.ones(1, parents, dtype=torch.bool, device=device),
        'pair_features': tensor(graph['pair_features'], torch.float32)[None],
        'local_chunk_features': tensor(graph['chunk_features'], torch.float32)[None],
        'local_parent_id': tensor(graph['parent_id'], torch.long)[None],
        'local_chunk_length': tensor(graph['chunk_length'], torch.float32)[None],
        'local_edge_index': tensor(graph['edge_index'], torch.long),
        'local_edge_attr': tensor(graph['edge_attr'], torch.float32),
        'matrix_permeability': property_tensor(matrix_permeability, cells, K_MATRIX),
        'chunk_permeability': property_tensor(chunk_permeability, chunks, K_FRACTURE),
        'chunk_aperture': property_tensor(chunk_aperture, chunks, APERTURE),
    }
    if local_edge_area is not None:
        geometry['local_edge_area'] = tensor(local_edge_area, torch.float32)
    return geometry


def prepare_raw_features(geometry, field_size=64):
    result = dict(geometry)
    matrix_k = geometry['matrix_permeability']
    chunk_k = geometry['chunk_permeability']
    aperture = geometry['chunk_aperture']
    lengths = geometry['local_chunk_length']
    valid_chunk = lengths > 0
    batch, cells = matrix_k.shape
    chunks = chunk_k.shape[1]
    h = DOMAIN / field_size
    reference_volume = h * h * THICKNESS

    xy = (torch.arange(field_size, device=matrix_k.device, dtype=matrix_k.dtype) + 0.5) / field_size
    yy, xx = torch.meshgrid(xy, xy, indexing='ij')
    query_xy = torch.stack([xx, yy], dim=-1).reshape(1, cells, 2).expand(batch, -1, -1)
    matrix_volume = matrix_k.new_full((batch, cells), h * h * THICKNESS)
    matrix_raw = torch.cat([query_xy,
                            torch.log10(matrix_k / K_MATRIX)[..., None],
                            torch.log10(matrix_volume / reference_volume)[..., None]], dim=-1)

    safe_length = torch.where(valid_chunk, lengths, torch.ones_like(lengths))
    safe_aperture = torch.where(valid_chunk, aperture, torch.ones_like(aperture))
    safe_k = torch.where(valid_chunk, chunk_k, torch.full_like(chunk_k, K_MATRIX))
    chunk_volume = safe_length * safe_aperture * THICKNESS
    chunk_raw = torch.cat([geometry['local_chunk_features'][..., :4],
                           torch.log10(safe_k / K_MATRIX)[..., None],
                           torch.log10(safe_aperture / APERTURE)[..., None],
                           torch.log10(chunk_volume / reference_volume)[..., None]], dim=-1)
    chunk_raw = chunk_raw.masked_fill(~valid_chunk[..., None], 0.)

    parent_id = geometry['local_parent_id']
    parent_count = geometry['valid'].shape[1]
    chunk_xy = (chunk_raw[..., :2] + chunk_raw[..., 2:4]) / 2
    parent_xy = chunk_xy.new_zeros(batch, parent_count, 2)
    parent_xy.scatter_add_(1, parent_id[..., None].expand(-1, -1, 2),
                           chunk_xy * valid_chunk[..., None])
    counts = chunk_xy.new_zeros(batch, parent_count, 1)
    counts.scatter_add_(1, parent_id[..., None], valid_chunk[..., None].to(chunk_xy.dtype))
    parent_xy = parent_xy / counts.clamp_min(1)

    source, target = geometry['local_edge_index']
    per_case = cells + chunks
    source_chunk = source.remainder(per_case) >= cells
    target_chunk = target.remainder(per_case) >= cells
    node_k = torch.cat([matrix_k, safe_k], dim=1).reshape(-1)
    node_a = torch.cat([torch.zeros_like(matrix_k), safe_aperture], dim=1).reshape(-1)
    edge = geometry['local_edge_attr'].clone()
    edge[:, 5] = torch.log10(node_k[source] / K_MATRIX)
    edge[:, 6] = torch.log10(node_k[target] / K_MATRIX)

    matrix_to_chunk = ~source_chunk & target_chunk
    chunk_to_matrix = source_chunk & ~target_chunk
    edge[matrix_to_chunk, 3] = node_a[target[matrix_to_chunk]] / (2 * h)
    edge[chunk_to_matrix, 2] = node_a[source[chunk_to_matrix]] / (2 * h)
    fracture_edges = source_chunk & target_chunk
    if 'local_edge_area' in geometry:
        edge[fracture_edges, 4] = geometry['local_edge_area'][fracture_edges] / (h * THICKNESS)
    else:
        a_source = node_a[source[fracture_edges]]
        a_target = node_a[target[fracture_edges]]
        if not torch.allclose(a_source, a_target, rtol=1e-5, atol=0):
            raise ValueError('Connected chunks with unequal aperture require local_edge_area [E] in physical units')
        edge[fracture_edges, 4] = a_source / h

    result.update(matrix_raw=matrix_raw, chunk_raw=chunk_raw,
                  local_chunk_valid=valid_chunk, local_edge_attr=edge,
                  query_xy=query_xy, parent_xy=parent_xy)
    return result
