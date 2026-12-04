"""Fine watershed intervals for Hierarchical Watershed Comparison."""

from __future__ import annotations

import numpy as np
from numba import njit

from fdup._core.d8 import (
    DECODE_DC,
    DECODE_DR,
    DECODE_VALID,
    DIR_CODES,
    DIR_DCOL,
    DIR_DROW,
)

# The next upstream neighbor to inspect after returning from a child.
_RESUME_AT = np.zeros(129, dtype=np.uint8)
for _k, _code in enumerate(DIR_CODES):
    _RESUME_AT[_code] = (_k + 4) % 8 + 1
del _k, _code


@njit(inline="always")
def _downstream(flowdir, pixel):
    height, width = flowdir.shape
    r, c = divmod(pixel, width)
    code = flowdir[r, c]
    if code > 128 or not DECODE_VALID[code]:
        return -1
    r += DECODE_DR[code]
    c += DECODE_DC[code]
    if 0 <= r < height and 0 <= c < width:
        return r * width + c
    return -1


@njit(inline="always")
def _trace_get(states, pixel):
    return (states[pixel >> 2] >> ((pixel & 3) * 2)) & 3


@njit(inline="always")
def _trace_set(states, pixel, state):
    shift = (pixel & 3) * 2
    i = pixel >> 2
    states[i] = (states[i] & ~(3 << shift)) | (state << shift)


@njit(cache=True)
def _mark_terminal_prps(flowdir, prp_count, prp_rows, prp_cols, roots):
    """Mark PRPs with no downstream PRP, releasing trace storage on return."""
    width = flowdir.shape[1]
    states = np.zeros((flowdir.size + 3) // 4, dtype=np.uint8)

    # 0 is unseen, 1 is on the current path, 2 reaches a PRP, and 3 cannot.
    for m in range(len(prp_count)):
        for j in range(prp_count[m]):
            pixel = prp_rows[m, j] * width + prp_cols[m, j]
            _trace_set(states, pixel, 2)

    for m in range(len(prp_count)):
        for j in range(prp_count[m]):
            pixel = prp_rows[m, j] * width + prp_cols[m, j]
            start = _downstream(flowdir, pixel)
            current = start
            while current >= 0 and _trace_get(states, current) == 0:
                _trace_set(states, current, 1)
                current = _downstream(flowdir, current)

            reaches_prp = current >= 0 and _trace_get(states, current) == 2
            roots[m, j] = not reaches_prp
            finished_state = 2 if reaches_prp else 3
            current = start
            while current >= 0 and _trace_get(states, current) == 1:
                _trace_set(states, current, finished_state)
                current = _downstream(flowdir, current)


@njit(inline="always")
def _visited(seen, pixel):
    return (seen[pixel >> 3] & (1 << (pixel & 7))) != 0


@njit(inline="always")
def _visit(seen, pixel):
    seen[pixel >> 3] |= 1 << (pixel & 7)


@njit(inline="always")
def _basin_slot(r, c, fine_width, basin_id, position_offsets, kx, ky, off_r, off_c):
    cr, local_r = divmod(r - off_r, ky)
    cc, local_c = divmod(c - off_c, kx)
    if 0 <= cr < basin_id.shape[0] and 0 <= cc < basin_id.shape[1]:
        cid = basin_id[cr, cc]
        if cid >= 0:
            footprint_width = min(kx, fine_width - (off_c + cc * kx))
            return position_offsets[cid] + local_r * footprint_width + local_c, cid
    return -1, -1


@njit(cache=True)
def _cycle_entry(flowdir, seed):
    """Find a cycle vertex from a seed in a component with a cyclic PRP."""
    slow = _downstream(flowdir, seed)
    fast = _downstream(flowdir, slow) if slow >= 0 else -1
    while slow != fast and fast >= 0:
        slow = _downstream(flowdir, slow)
        fast = _downstream(flowdir, fast)
        if fast >= 0:
            fast = _downstream(flowdir, fast)
    if fast < 0:
        raise RuntimeError("An unvisited PRP did not reach a fine flow cycle.")
    slow = seed
    while slow != fast:
        slow = _downstream(flowdir, slow)
        fast = _downstream(flowdir, fast)
    return slow


@njit(cache=True)
def _fine_euler(
    flowdir, fine_row_area, basin_id, eval_ids, prp_count, prp_rows, prp_cols,
    kx, ky, off_r, off_c, position_offsets, positions, row_weights,
):
    """Fill basin positions and return PRP areas, intervals, and in-basin weights."""
    prp_area = np.zeros(prp_rows.shape, dtype=np.float64)
    prp_left = np.zeros(prp_rows.shape, dtype=positions.dtype)
    prp_right = np.zeros(prp_rows.shape, dtype=positions.dtype)
    track_weight = row_weights.size != 0
    weight_shape = prp_rows.shape if track_weight else (0, 0)
    prp_basin_weight = np.zeros(weight_shape, dtype=np.int64)
    if not np.any(prp_count):
        return prp_area, prp_left, prp_right, 0, prp_basin_weight

    # Temporarily store the root flags in the output interval array and the
    # PRP ranks in their position slots. A visit replaces both with Euler data.
    _mark_terminal_prps(flowdir, prp_count, prp_rows, prp_cols, prp_right)
    height, width = flowdir.shape
    for m in range(len(prp_count)):
        for j in range(prp_count[m]):
            slot, _ = _basin_slot(
                prp_rows[m, j], prp_cols[m, j], width, basin_id, position_offsets,
                kx, ky, off_r, off_c,
            )
            positions[slot] = j + 1

    prp_width = prp_rows.shape[1]
    seen = np.zeros((flowdir.size + 7) // 8, dtype=np.uint8)
    stack_area = np.empty(32, dtype=np.float64)
    stack_prp_position = np.empty(32, dtype=positions.dtype)
    stack_weight = np.empty(32 if track_weight else 0, dtype=np.int64)
    cycle_prps = np.empty(0, dtype=np.int64)
    timer = 0

    # Ordinary downstream-most PRPs root disjoint trees. Any still-unvisited
    # PRP must reach a cycle containing a PRP. Start that walk on the cycle
    # itself, since the current PRP could be in an upstream branch.
    for roots_only in (True, False):
        for m in range(len(prp_count)):
            for j in range(prp_count[m]):
                root = prp_rows[m, j] * width + prp_cols[m, j]
                if (roots_only and prp_right[m, j] == 0) or _visited(seen, root):
                    continue
                cycle_prp_count = 0
                if not roots_only:
                    root = _cycle_entry(flowdir, root)
                    pixel = root
                    while True:
                        r, c = divmod(pixel, width)
                        slot, cid = _basin_slot(
                            r, c, width, basin_id, position_offsets, kx, ky, off_r, off_c,
                        )
                        if slot >= 0 and positions[slot] > 0:
                            if cycle_prp_count == len(cycle_prps):
                                capacity = max(4, 2 * len(cycle_prps))
                                new_cycle_prps = np.empty(capacity, dtype=np.int64)
                                new_cycle_prps[:cycle_prp_count] = cycle_prps
                                cycle_prps = new_cycle_prps
                            rank = np.int64(positions[slot]) - 1
                            cycle_prps[cycle_prp_count] = eval_ids[cid] * prp_width + rank
                            cycle_prp_count += 1
                        pixel = _downstream(flowdir, pixel)
                        if pixel == root:
                            break

                component_left = timer + 1
                pixel = root
                depth = 0
                entering = True
                next_neighbor = 0
                while True:
                    r, c = divmod(pixel, width)
                    if entering:
                        _visit(seen, pixel)
                        slot, _ = _basin_slot(
                            r, c, width, basin_id, position_offsets, kx, ky, off_r, off_c,
                        )
                        prp_position = 0
                        if slot >= 0:
                            timer += 1
                            if positions[slot] == 0:
                                positions[slot] = timer
                            else:
                                prp_position = timer
                        if depth == len(stack_area):
                            new_area = np.empty(2 * depth, dtype=np.float64)
                            new_positions = np.empty(2 * depth, dtype=positions.dtype)
                            new_area[:depth] = stack_area
                            new_positions[:depth] = stack_prp_position
                            stack_area = new_area
                            stack_prp_position = new_positions
                            if track_weight:
                                new_weights = np.empty(2 * depth, dtype=np.int64)
                                new_weights[:depth] = stack_weight
                                stack_weight = new_weights
                        stack_area[depth] = fine_row_area[r]
                        stack_prp_position[depth] = prp_position
                        if track_weight:
                            stack_weight[depth] = row_weights[r] if slot >= 0 else -1

                    for k in range(next_neighbor, 8):
                        nr = r + DIR_DROW[k]
                        nc = c + DIR_DCOL[k]
                        if 0 <= nr < height and 0 <= nc < width:
                            neighbor = nr * width + nc
                            drains_here = flowdir[nr, nc] == DIR_CODES[(k + 4) % 8]
                            if drains_here and not _visited(seen, neighbor):
                                pixel = neighbor
                                break
                    else:
                        # The entry position is only stacked for PRPs. It is
                        # their left endpoint because each PRP is in the basin.
                        area = stack_area[depth]
                        weight = stack_weight[depth] if track_weight else 0
                        prp_position = stack_prp_position[depth]
                        if prp_position > 0:
                            slot, cid = _basin_slot(
                                r, c, width, basin_id, position_offsets, kx, ky, off_r, off_c,
                            )
                            rank = np.int64(positions[slot]) - 1
                            eval_id = eval_ids[cid]
                            prp_area[eval_id, rank] = area
                            prp_left[eval_id, rank] = prp_position
                            prp_right[eval_id, rank] = timer
                            positions[slot] = prp_position
                            if track_weight:
                                prp_basin_weight[eval_id, rank] = weight
                        if depth == 0:
                            break
                        depth -= 1
                        stack_area[depth] += area
                        if track_weight:
                            parent_weight = stack_weight[depth]
                            stack_weight[depth] = (
                                parent_weight + weight if parent_weight >= 0 and weight >= 0 else -1
                            )

                        # A child's D8 direction identifies its parent and
                        # the parent's next neighbor without storing either.
                        code = flowdir[r, c]
                        pixel = (r + DECODE_DR[code]) * width + c + DECODE_DC[code]
                        next_neighbor = _RESUME_AT[code]
                        entering = False
                        continue

                    depth += 1
                    next_neighbor = 0
                    entering = True

                for u in range(cycle_prp_count):
                    eval_id, rank = divmod(cycle_prps[u], prp_width)
                    prp_area[eval_id, rank] = area
                    prp_left[eval_id, rank] = component_left
                    prp_right[eval_id, rank] = timer
                    if track_weight:
                        prp_basin_weight[eval_id, rank] = weight

    return prp_area, prp_left, prp_right, timer, prp_basin_weight
