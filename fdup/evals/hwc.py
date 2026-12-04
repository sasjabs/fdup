"""Hierarchical watershed comparison using basin-compressed Euler intervals."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd
from numba import njit, prange

from fdup._core.d8 import DECODE_DC, DECODE_DR, DECODE_VALID
from fdup._core.geodesy import get_cell_areas
from fdup._core.types import Grid, GridType, _FLOWACC_DTYPES
from fdup._core.validation import (
    check_aligned,
    check_crs_match,
    check_dtype,
    check_shape_match,
    check_transform_match,
    check_type,
)
from fdup.evals._hwc_fine import _fine_euler
from fdup.utils.watershed import _BFS_BACK, _BFS_DC, _BFS_DR

_TABLE_DTYPES = {
    "cell_row": np.int64,
    "cell_col": np.int64,
    "frp_row": np.int64,
    "frp_col": np.int64,
    "frp_rank": np.int64,
    "coarse_watershed_area": np.float64,
    "max_similarity": np.float64,
    "frp_watershed_area": np.float64,
    "max_pixel_watershed_area": np.float64,
    "err_frp": np.float64,
    "err_max": np.float64,
}
_WEIGHT_SCALE = 1 << 58
_AGNOSTIC_WARMED = False


@njit(cache=True)
def _coarse_basin(flowdir, pour_row, pour_col, row_area, fine_w, kx, ky, off_r, off_c):
    """Lay out the coarse basin in BFS order and calculate its subtree areas."""
    height, width = flowdir.shape
    basin_ids = np.full((height, width), -1, dtype=np.int32)
    # Each row holds the raster coordinates and the parent basin ID.
    cells = np.empty((min(64, flowdir.size), 3), dtype=np.int32)
    cells[0, 0] = pour_row
    cells[0, 1] = pour_col
    cells[0, 2] = -1
    basin_ids[pour_row, pour_col] = 0
    head, tail = 0, 1
    while head < tail:
        row, col = cells[head, 0], cells[head, 1]
        for direction in range(8):
            nr = row + _BFS_DR[direction]
            nc = col + _BFS_DC[direction]
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            if basin_ids[nr, nc] != -1 or flowdir[nr, nc] != _BFS_BACK[direction]:
                continue
            if tail == len(cells):
                grown = np.empty((min(tail * 2, flowdir.size), 3), dtype=np.int32)
                grown[:tail] = cells
                cells = grown
            basin_ids[nr, nc] = tail
            cells[tail, 0] = nr
            cells[tail, 1] = nc
            cells[tail, 2] = head
            tail += 1
        head += 1

    # BFS enqueues all children of a cell consecutively.
    child_start = np.empty(tail + 1, dtype=np.int32)
    child = 1
    for cid in range(tail):
        child_start[cid] = child
        while child < tail and cells[child, 2] == cid:
            child += 1
    child_start[tail] = tail

    coarse_row_area = np.zeros(height, dtype=np.float64)
    fine_h = len(row_area)
    for r in range(off_r, min(fine_h, off_r + height * ky)):
        coarse_row_area[(r - off_r) // ky] += row_area[r]

    position_offsets = np.empty(tail + 1, dtype=np.int64)
    position_offsets[0] = 0
    area = np.empty(tail, dtype=np.float64)
    for cid in range(tail):
        row, col = cells[cid, 0], cells[cid, 1]
        nrows = max(0, min(ky, fine_h - (off_r + row * ky)))
        ncols = max(0, min(kx, fine_w - (off_c + col * kx)))
        position_offsets[cid + 1] = position_offsets[cid] + nrows * ncols
        area[cid] = ncols * coarse_row_area[row]
    for cid in range(tail - 1, 0, -1):
        area[cells[cid, 2]] += area[cid]

    # The pour cell can drain back into its own basin only if it is on a
    # cycle. Its downstream neighbour is the last cycle member in the BFS
    # tree. Walking its parents back to the root marks the whole cycle.
    on_cycle = np.zeros(tail, dtype=np.bool_)
    code = flowdir[pour_row, pour_col]
    if code <= 128 and DECODE_VALID[code]:
        nr = pour_row + DECODE_DR[code]
        nc = pour_col + DECODE_DC[code]
        if 0 <= nr < height and 0 <= nc < width:
            cid = basin_ids[nr, nc]
            while cid >= 0:
                on_cycle[cid] = True
                area[cid] = area[0]
                cid = cells[cid, 2]

    return basin_ids, cells[:tail], child_start, position_offsets, area, on_cycle


def _accumulation_nodata(grid):
    """Return a typed sentinel, preserving all bits of integer metadata."""
    nodata = grid.meta.nodata
    dtype = grid.array.dtype
    if nodata is None or (not isinstance(nodata, Integral) and not np.isfinite(nodata)):
        return False, dtype.type(0)
    if dtype.kind in "iu":
        sentinel = int(nodata)
        info = np.iinfo(dtype)
        if sentinel != nodata or not info.min <= sentinel <= info.max:
            return False, dtype.type(0)
        nodata = sentinel
    elif abs(nodata) > float(np.finfo(dtype).max):
        return False, dtype.type(0)
    return True, dtype.type(nodata)


@njit(inline="always")
def _weaker_prp(acc, r1, c1, r2, c2):
    """Order by ascending accumulation, with later raster cells losing ties."""
    a1, a2 = acc[r1, c1], acc[r2, c2]
    return a1 < a2 or (a1 == a2 and (r1 > r2 or (r1 == r2 and c1 > c2)))


@njit(inline="always")
def _swap_prps(rows, cols, a, b):
    rows[a], rows[b] = rows[b], rows[a]
    cols[a], cols[b] = cols[b], cols[a]


@njit(cache=True)
def _sift_prp_down(acc, rows, cols, stop):
    # Rank 0 is reserved for the maximum pixel. The heap starts at index 1.
    parent = 1
    child = parent * 2
    while child < stop:
        sibling = child + 1
        if sibling < stop and _weaker_prp(acc, rows[sibling], cols[sibling],
                                          rows[child], cols[child]):
            child = sibling
        if not _weaker_prp(acc, rows[child], cols[child], rows[parent], cols[parent]):
            break
        _swap_prps(rows, cols, parent, child)
        parent = child
        child = parent * 2


@njit(parallel=True, cache=True)
def _select_prps_batch(flowdir, acc, has_nodata, nodata, cells, eval_cids,
                       kx, ky, off_r, off_c, n_prps):
    """Find the native-dtype maximum and the highest ranked outflow pixels."""
    count = np.zeros(len(eval_cids), dtype=np.int32)
    rows = np.empty((len(eval_cids), n_prps), dtype=np.int64)
    cols = np.empty_like(rows)
    height, width = flowdir.shape
    for m in prange(len(eval_cids)):
        cid = eval_cids[m]
        r0 = off_r + cells[cid, 0] * ky
        c0 = off_c + cells[cid, 1] * kx
        r1, c1 = r0 + ky, c0 + kx
        r_stop, c_stop = min(r1, height), min(c1, width)
        best_r, best_c = -1, -1
        for row in range(r0, r_stop):
            for col in range(c0, c_stop):
                value = acc[row, col]
                if flowdir[row, col] == 255 or not np.isfinite(value):
                    continue
                if has_nodata and value == nodata:
                    continue
                if best_r == -1 or value > acc[best_r, best_c]:
                    best_r, best_c = row, col
        if best_r == -1:
            continue
        selected_r, selected_c = rows[m], cols[m]
        selected_r[0], selected_c[0] = best_r, best_c
        used = 1
        if n_prps > 1:
            # Keep only the best border pixels in a bounded min-heap. It lives
            # in the output rows, so workers need no per-cell scratch arrays.
            for row in range(r0, r_stop):
                col = c0
                while col < c_stop:
                    code = flowdir[row, col]
                    if code <= 128 and DECODE_VALID[code] and (row != best_r or col != best_c):
                        nr = row + DECODE_DR[code]
                        nc = col + DECODE_DC[code]
                        value = acc[row, col]
                        if ((nr < r0 or nr >= r1 or nc < c0 or nc >= c1)
                                and np.isfinite(value) and (not has_nodata or value != nodata)):
                            if used < n_prps:
                                selected_r[used], selected_c[used] = row, col
                                child = used
                                used += 1
                                while child > 1:
                                    parent = child // 2
                                    if not _weaker_prp(acc, selected_r[child], selected_c[child],
                                                       selected_r[parent], selected_c[parent]):
                                        break
                                    _swap_prps(selected_r, selected_c, child, parent)
                                    child = parent
                            elif _weaker_prp(acc, selected_r[1], selected_c[1], row, col):
                                selected_r[1], selected_c[1] = row, col
                                _sift_prp_down(acc, selected_r, selected_c, used)
                    # For interior rows, jump from the left to the original
                    # right edge. A clipped edge introduces no new outflows.
                    if col == c0 and r0 < row < r1 - 1 and c1 - c0 > 1:
                        col = c1 - 1
                    else:
                        col += 1
            for end in range(used - 1, 1, -1):
                _swap_prps(selected_r, selected_c, 1, end)
                _sift_prp_down(acc, selected_r, selected_c, end)
        count[m] = used
    return count, rows, cols


@njit(cache=True)
def _row_weights(row_area, basin_area, geographic):
    weights = np.ones(len(row_area), dtype=np.int64)
    if geographic:
        for row in range(len(row_area)):
            # A row outside the basin can be larger than its whole area.
            # Cap such unused weights before conversion to int64.
            ratio = row_area[row] / basin_area if basin_area > 0 else 0.0
            # Keep even the smallest pixels distinguishable from absence
            # when checking whether two watersheds contain the same pixels.
            weights[row] = max(1, round(_WEIGHT_SCALE * min(1.0, max(0.0, ratio))))
    return weights


@njit(inline="always")
def _bit_add(bit, pos, weight):
    while pos < len(bit):
        bit[pos] += weight
        pos += pos & -pos


@njit(inline="always")
def _bit_prefix(bit, pos):
    total = np.int64(0)
    while pos > 0:
        total += bit[pos]
        pos -= pos & -pos
    return total


@njit(inline="always")
def _bit_range(bit, start, end):
    return _bit_prefix(bit, end) - _bit_prefix(bit, start - 1)


@njit(inline="always")
def _similarity(weight, weight_unit, coarse_area, fine_area):
    denom = coarse_area * fine_area
    if denom <= 0.0 or not np.isfinite(denom):
        return 0.0
    intersection = max(0.0, min(weight * weight_unit, coarse_area, fine_area))
    return min((intersection * intersection) / denom, 1.0)


@njit(inline="always")
def _query_stop(first_pass, count, similarity, threshold):
    if first_pass:
        return min(1, count)
    if similarity <= threshold:
        return count
    return 0


@njit(cache=True)
def _score_queries(bit, before, m, start, stop, coarse_area, coarse_weight, fine_area,
                   fine_weights, left, right, weight_unit, threshold, best_rank, best_similarity):
    for j in range(start, stop):
        weight = _bit_range(bit, left[m, j], right[m, j])
        if before.size:
            weight -= before[j - start]
        if (coarse_weight > 0 and coarse_area > 0.0 and weight == coarse_weight
                and weight == fine_weights[m, j]):
            # Both masks have the same weight as their intersection, and
            # each pixel has positive weight. Report their common area once
            # so rounding during traversal cannot produce a spurious error.
            fine_area[m, j] = coarse_area
            score = 1.0
        else:
            score = _similarity(weight, weight_unit, coarse_area, fine_area[m, j])
        if j == 0 or score > best_similarity[m]:
            best_rank[m], best_similarity[m] = j, score
        if score > threshold:
            break


@njit(cache=True)
def _sweep(bit, cells, child_start, offsets, on_cycle, eval_ids, coarse_area,
           positions, weights, kx, ky, off_r, off_c, fine_w, count, fine_area,
           fine_weights, left, right, weight_unit, threshold, best_rank, best_similarity,
           first_pass):
    """Query on entrance and exit so subtraction isolates each coarse subtree."""
    before = np.empty(64, dtype=np.int64)
    top = 0
    cid = 0
    entering = True
    start = 0 if first_pass else 1
    track_coarse_weight = fine_weights.size != 0
    running_weight = np.int64(0)
    while True:
        m = eval_ids[cid]
        stop = start
        if m >= 0 and not on_cycle[cid]:
            stop = _query_stop(first_pass, count[m], best_similarity[m], threshold)
        n_queries = max(0, stop - start)
        if entering:
            save_coarse_weight = track_coarse_weight and n_queries > 0
            required = top + n_queries + int(save_coarse_weight)
            if required > len(before):
                grown = np.empty(max(len(before) * 2, required), dtype=np.int64)
                grown[:top] = before[:top]
                before = grown
            if save_coarse_weight:
                before[top] = running_weight
                top += 1
            for j in range(start, stop):
                before[top] = _bit_range(bit, left[m, j], right[m, j])
                top += 1

            pos_start, pos_end = offsets[cid], offsets[cid + 1]
            if pos_start < pos_end:
                row = off_r + cells[cid, 0] * ky
                width = min(kx, fine_w - (off_c + cells[cid, 1] * kx))
                for block_row in range(pos_start, pos_end, width):
                    weight = weights[row]
                    if track_coarse_weight:
                        running_weight += width * weight
                    for i in range(block_row, block_row + width):
                        pos = np.int64(positions[i])
                        if pos:
                            _bit_add(bit, pos, weight)
                    row += 1

            if child_start[cid] < child_start[cid + 1]:
                cid = child_start[cid]
                continue

        if n_queries:
            top -= n_queries
            coarse_weight = running_weight - before[top - 1] if track_coarse_weight else -1
            _score_queries(bit, before[top:top + n_queries], m, start, stop,
                           coarse_area[cid], coarse_weight, fine_area, fine_weights, left, right, weight_unit,
                           threshold, best_rank, best_similarity)
            if track_coarse_weight:
                top -= 1
        if cid == 0:
            break
        parent = cells[cid, 2]
        if cid + 1 < child_start[parent + 1]:
            cid += 1
            entering = True
        else:
            cid = parent
            entering = False

    # All cycle members share the whole basin. Its entry prefix was zero
    # and its exit prefix is the completed Fenwick tree.
    if on_cycle[0]:
        coarse_weight = running_weight if track_coarse_weight else -1
        for cid in range(len(cells)):
            m = eval_ids[cid]
            if on_cycle[cid] and m >= 0:
                stop = _query_stop(first_pass, count[m], best_similarity[m], threshold)
                _score_queries(bit, before[:0], m, start, stop, coarse_area[0], coarse_weight,
                               fine_area, fine_weights, left, right, weight_unit, threshold,
                               best_rank, best_similarity)


def _result(coarse, table):
    rows, cols = table["cell_row"], table["cell_col"]
    grids = []
    for column in ("max_similarity", "err_frp", "err_max"):
        array = np.full(coarse.shape, np.nan, dtype=np.float32)
        array[rows, cols] = table[column]
        grids.append(Grid.create(array, GridType.FlowAcc, coarse.meta.transform,
                                 crs=coarse.meta.crs, nodata=np.nan))
    return grids[0], grids[1], grids[2], pd.DataFrame(table)


def _empty_result(coarse):
    return _result(coarse, {name: np.empty(0, dtype) for name, dtype in _TABLE_DTYPES.items()})


def _relative_error(coarse_area, fine_area):
    return np.divide(coarse_area - fine_area, fine_area,
                     out=np.full_like(fine_area, np.nan), where=fine_area > 0)


def hwc(
    flowdir_fine: Grid,
    flowacc_fine: Grid,
    flowdir_coarse: Grid,
    pour_row: int,
    pour_col: int,
    *,
    upstream_area_threshold: float = 0.0,
    n_prps: int = 1,
    similarity_threshold: float = 0.5,
) -> tuple[Grid, Grid, Grid, pd.DataFrame]:
    """Compare nested coarse watersheds to their fine-grid representatives.

    The three grids contain squared Ochiai similarity, relative area error
    for the selected representative, and relative area error for the highest
    accumulation pixel. Outputs use the coarse grid's extent and have NaN
    where no cell was evaluated. The table follows coarse upstream BFS order.

    ``pour_row`` and ``pour_col`` are zero-based coarse-grid indices. The
    nonnegative ``upstream_area_threshold`` is inclusive, in km² for a
    geographic grid and squared CRS units for a projected grid. Coarse
    areas count only the portion of each footprint within the fine raster.

    ``n_prps`` bounds the number of potential representative pixels per
    coarse cell. Evaluate its maximum-accumulation pixel first, then its
    outflowing perimeter pixels by descending accumulation. Select the
    first pixel whose similarity exceeds ``similarity_threshold``, or the
    highest similarity with earlier candidates breaking ties. Area errors
    are ``(coarse_area - fine_area) / fine_area``.
    """
    check_type(flowdir_fine, GridType.FlowDir)
    check_type(flowacc_fine, GridType.FlowAcc)
    check_type(flowdir_coarse, GridType.FlowDir)
    check_dtype(flowacc_fine, _FLOWACC_DTYPES)
    check_shape_match(flowdir_fine, flowacc_fine)
    check_transform_match(flowdir_fine, flowacc_fine)
    check_crs_match(flowdir_fine, flowacc_fine, flowdir_coarse)
    kx, ky, off_r, off_c = check_aligned(coarse=flowdir_coarse, fine=flowdir_fine)
    if kx == ky == 1:
        raise ValueError("HWC requires an upscaled coarse grid (kx or ky must exceed 1).")
    coarse_h, coarse_w = flowdir_coarse.shape
    if (not isinstance(pour_row, Integral) or not isinstance(pour_col, Integral)
            or isinstance(pour_row, bool) or isinstance(pour_col, bool)
            or not (0 <= pour_row < coarse_h and 0 <= pour_col < coarse_w)):
        raise ValueError(f"Pour point ({pour_row}, {pour_col}) is outside coarse grid "
                         f"shape ({coarse_h}, {coarse_w}) or is not an integer cell.")
    if not upstream_area_threshold >= 0.0:
        raise ValueError("upstream_area_threshold must be nonnegative.")
    if not isinstance(n_prps, Integral) or isinstance(n_prps, bool) or n_prps < 1:
        raise ValueError("n_prps must be a positive integer.")
    if not 0.0 < similarity_threshold < 1.0:
        raise ValueError("similarity_threshold must be strictly between 0 and 1.")

    coarse = flowdir_coarse.array
    fine = flowdir_fine.array
    fine_h, fine_w = fine.shape
    if coarse[pour_row, pour_col] == 255 or off_r >= fine_h or off_c >= fine_w:
        return _empty_result(flowdir_coarse)

    geographic = flowdir_fine.meta.is_geographic
    row_area = get_cell_areas(flowdir_fine.meta.transform, fine_h, geographic=geographic)
    area_unit = 1.0
    if not geographic:
        # Use exact counts throughout the projected calculation, then convert
        # to CRS units for the cutoff and the reported areas.
        area_unit = row_area[0]
        row_area.fill(1.0)

    basin_ids, cells, child_start, offsets, coarse_area, on_cycle = _coarse_basin(
        coarse, int(pour_row), int(pour_col), row_area, fine_w, kx, ky, off_r, off_c,
    )
    eval_cids = np.flatnonzero(coarse_area * area_unit >= upstream_area_threshold)
    if not len(eval_cids) or not offsets[-1]:
        return _empty_result(flowdir_coarse)

    max_pixels = min(kx, fine_w - off_c) * min(ky, fine_h - off_r)
    capacity = min(int(n_prps), 1 + 2 * (kx + ky), max_pixels)
    has_nodata, nodata = _accumulation_nodata(flowacc_fine)
    count, rows, cols = _select_prps_batch(
        fine, flowacc_fine.array, has_nodata, nodata, cells, eval_cids,
        kx, ky, off_r, off_c, capacity,
    )
    valid = np.flatnonzero(count)
    if not len(valid):
        return _empty_result(flowdir_coarse)

    eval_ids = np.full(len(cells), -1, dtype=np.int32)
    eval_ids[eval_cids] = np.arange(len(eval_cids), dtype=np.int32)
    position_dtype = np.uint32 if offsets[-1] < np.iinfo(np.uint32).max else np.int64
    positions = np.zeros(offsets[-1], dtype=position_dtype)
    weights = _row_weights(row_area, coarse_area[0], geographic)
    fine_area, left, right, timer, fine_weights = _fine_euler(
        fine, row_area, basin_ids, eval_ids, count, rows, cols, kx, ky, off_r, off_c,
        offsets, positions, weights if geographic else weights[:0],
    )
    del basin_ids

    bit = np.zeros(timer + 1, dtype=np.int64)
    weight_unit = coarse_area[0] / _WEIGHT_SCALE if geographic else 1.0
    best_rank = np.zeros(len(eval_cids), dtype=np.int64)
    best_similarity = np.zeros(len(eval_cids), dtype=np.float64)
    sweep_args = (bit, cells, child_start, offsets, on_cycle, eval_ids, coarse_area,
                  positions, weights, kx, ky, off_r, off_c, fine_w, count, fine_area,
                  fine_weights, left, right, weight_unit, float(similarity_threshold),
                  best_rank, best_similarity)
    _sweep(*sweep_args, True)
    if capacity > 1 and np.any((count > 1) & (best_similarity <= similarity_threshold)):
        bit.fill(0)
        _sweep(*sweep_args, False)
    del sweep_args, bit, positions, weights, fine_weights, left, right

    cids = eval_cids[valid]
    chosen = best_rank[valid]
    coarse_areas = coarse_area[cids] * area_unit
    frp_areas = fine_area[valid, chosen] * area_unit
    max_areas = fine_area[valid, 0] * area_unit
    table = {
        "cell_row": cells[cids, 0].astype(np.int64),
        "cell_col": cells[cids, 1].astype(np.int64),
        "frp_row": rows[valid, chosen],
        "frp_col": cols[valid, chosen],
        "frp_rank": chosen + 1,
        "coarse_watershed_area": coarse_areas,
        "max_similarity": best_similarity[valid],
        "frp_watershed_area": frp_areas,
        "max_pixel_watershed_area": max_areas,
        "err_frp": _relative_error(coarse_areas, frp_areas),
        "err_max": _relative_error(coarse_areas, max_areas),
    }
    return _result(flowdir_coarse, table)


def _warmup(dtype: object) -> None:
    """Compile PRP selection for this FlowAcc dtype and shared kernels once."""
    global _AGNOSTIC_WARMED
    fine = np.array([[1, 0]], dtype=np.uint8)
    acc = np.array([[1, 2]], dtype=dtype)
    cids = np.zeros(1, dtype=np.int64)
    cells = np.array([[0, 0, -1]], dtype=np.int32)
    count, rows, cols = _select_prps_batch(
        fine, acc, False, acc.dtype.type(0), cells, cids, 2, 1, 0, 0, 1,
    )
    if not _AGNOSTIC_WARMED:
        row_area = np.ones(1, dtype=np.float64)
        basin_ids, cells, child_start, offsets, coarse_area, on_cycle = _coarse_basin(
            np.zeros((1, 1), dtype=np.uint8), 0, 0, row_area, 2, 2, 1, 0, 0,
        )
        eval_ids = np.zeros(1, dtype=np.int32)
        positions = np.zeros(2, dtype=np.uint32)
        weights = _row_weights(row_area, 2.0, False)
        fine_area, left, right, timer, fine_weights = _fine_euler(
            fine, row_area, basin_ids, eval_ids, count, rows, cols, 2, 1, 0, 0,
            offsets, positions, weights[:0],
        )
        _sweep(np.zeros(timer + 1, dtype=np.int64), cells, child_start, offsets,
               on_cycle, eval_ids, coarse_area, positions, weights,
               2, 1, 0, 0, 2, count, fine_area, fine_weights, left, right, 1.0, 0.5,
               np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float64), True)
        _AGNOSTIC_WARMED = True
