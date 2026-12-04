"""Verify basin-compressed watershed comparison against full mask delineation."""
from __future__ import annotations

from collections import deque
import gc
import math
import tracemalloc

import numpy as np
import pandas as pd
import pytest
from affine import Affine
from rasterio.crs import CRS

from fdup._core.types import Grid, GridType
from fdup.evals import compare_watersheds, hwc
from fdup.evals.hwc import _similarity
from fdup.utils import (
    delineate_watershed,
    disaggregate_mask,
    flow_accumulation,
    mask_area,
    match_grids,
)


_DIRECTIONS = {
    1: (0, 1),
    2: (1, 1),
    4: (1, 0),
    8: (1, -1),
    16: (0, -1),
    32: (-1, -1),
    64: (-1, 0),
    128: (-1, 1),
}
_CODES_BY_STEP = {step: code for code, step in _DIRECTIONS.items()}
_INT_COLUMNS = ("cell_row", "cell_col", "frp_row", "frp_col", "frp_rank")
_FLOAT_COLUMNS = (
    "coarse_watershed_area",
    "max_similarity",
    "frp_watershed_area",
    "max_pixel_watershed_area",
    "err_frp",
    "err_max",
)
_COLUMNS = _INT_COLUMNS + _FLOAT_COLUMNS
_DTYPES = dict.fromkeys(_INT_COLUMNS, "int64") | dict.fromkeys(_FLOAT_COLUMNS, "float64")


def _grids(fine, accumulation, coarse, k, *, offset=(0, 0), epsg=3857, nodata=...):
    transform = (
        Affine(0.5, 0.0, 20.0, 0.0, -0.75, 66.0)
        if epsg == 4326 else Affine(2.0, 0.0, 100.0, 0.0, -3.0, 1000.0)
    )
    crs = CRS.from_epsg(epsg)
    off_r, off_c = offset
    coarse_transform = transform * Affine.translation(off_c, off_r) * Affine.scale(*k)
    return (
        Grid.create(fine, GridType.FlowDir, transform, crs),
        Grid.create(accumulation, GridType.FlowAcc, transform, crs, nodata),
        Grid.create(coarse, GridType.FlowDir, coarse_transform, crs),
    )


def _basin_order(flowdir, pour):
    """Return coarse basin cells in upstream D8 breadth-first order."""
    queue = deque([pour])
    seen = {pour}
    height, width = flowdir.shape
    while queue:
        row, col = queue.popleft()
        yield row, col
        for dr, dc in _DIRECTIONS.values():
            upstream_r, upstream_c = row + dr, col + dc
            upstream = upstream_r, upstream_c
            if (
                0 <= upstream_r < height
                and 0 <= upstream_c < width
                and upstream not in seen
                and flowdir[upstream] == _CODES_BY_STEP[-dr, -dc]
            ):
                seen.add(upstream)
                queue.append(upstream)


def _candidates(fine, accumulation, cell, k, offset, n_prps):
    """Select PRPs with a stable full sort over the clipped coarse footprint."""
    kx, ky = k
    row, col = cell
    r0, c0 = offset[0] + row * ky, offset[1] + col * kx
    r1, c1 = r0 + ky, c0 + kx
    candidates = []
    for r in range(r0, min(r1, fine.shape[0])):
        for c in range(c0, min(c1, fine.shape[1])):
            code = fine[r, c]
            weight = accumulation.array[r, c].item()
            if code == 255 or not math.isfinite(weight) or weight == accumulation.meta.nodata:
                continue
            candidates.append((r, c, weight))
    if not candidates:
        return []

    candidates.sort(key=lambda candidate: candidate[2], reverse=True)
    best_r, best_c, _ = candidates[0]
    points = [(best_r, best_c)]
    for r, c, _ in candidates[1:]:
        step = _DIRECTIONS.get(fine[r, c])
        if step is not None:
            target_r, target_c = r + step[0], c + step[1]
            if not (r0 <= target_r < r1 and c0 <= target_c < c1):
                points.append((r, c))
    return points[:n_prps]


def _mask_reference(
    fine, accumulation, coarse, pour, k, offset, *,
    n_prps=1, upstream_area_threshold=0.0, similarity_threshold=0.5,
):
    """Delineate every nested watershed independently using public utilities."""
    grids = tuple(np.full(coarse.shape, np.nan, dtype=np.float32) for _ in range(3))
    rows = []
    if coarse.array[pour] == 255:
        return (*grids, pd.DataFrame(columns=_COLUMNS).astype(_DTYPES))

    for cell in _basin_order(coarse.array, pour):
        coarse_mask = delineate_watershed(coarse, *cell)
        coarse_mask = match_grids(fine, disaggregate_mask(coarse_mask, k))
        coarse_area = mask_area(coarse_mask)
        if coarse_area < upstream_area_threshold:
            continue
        candidates = _candidates(fine.array, accumulation, cell, k, offset, n_prps)
        if not candidates:
            continue

        areas = []
        scores = []
        for point in candidates:
            fine_mask = delineate_watershed(fine, *point)
            areas.append(mask_area(fine_mask))
            score, _ = compare_watersheds(fine_mask, coarse_mask)
            scores.append(score)

        rank = next(
            (idx for idx, score in enumerate(scores) if score > similarity_threshold),
            int(np.argmax(scores)),
        )
        frp_error = (coarse_area - areas[rank]) / areas[rank]
        max_error = (coarse_area - areas[0]) / areas[0]
        for grid, value in zip(grids, (scores[rank], frp_error, max_error)):
            grid[cell] = value
        rows.append((
            *cell, *candidates[rank], rank + 1, coarse_area, scores[rank],
            areas[rank], areas[0], frp_error, max_error,
        ))

    return (*grids, pd.DataFrame(rows, columns=_COLUMNS).astype(_DTYPES))


def _check_against_masks(grids, pour, k, offset=(0, 0), **kwargs):
    actual = hwc(*grids, *pour, **kwargs)
    expected = _mask_reference(*grids, pour, k, offset, **kwargs)
    for grid, array in zip(actual[:3], expected[:3]):
        assert grid.meta.type == GridType.FlowAcc
        assert np.isnan(grid.meta.nodata)
        assert grid.meta.transform == grids[2].meta.transform
        assert grid.meta.crs == grids[2].meta.crs
        assert grid.array.dtype == np.float32
        np.testing.assert_allclose(grid.array, array, rtol=1e-6, atol=1e-7)
    pd.testing.assert_frame_equal(
        actual[3].loc[:, list(_INT_COLUMNS)],
        expected[3].loc[:, list(_INT_COLUMNS)],
        check_exact=True,
    )
    assert tuple(actual[3].columns) == _COLUMNS
    assert actual[3].dtypes.astype(str).to_dict() == _DTYPES
    np.testing.assert_allclose(
        actual[3].loc[:, list(_FLOAT_COLUMNS)],
        expected[3].loc[:, list(_FLOAT_COLUMNS)],
        rtol=1e-6, atol=1e-7,
    )
    scores = actual[0].array[np.isfinite(actual[0].array)]
    assert np.all((0 <= scores) & (scores <= 1))
    return actual


@pytest.mark.parametrize(
    "k, offset, epsg, n_prps, similarity_threshold, cutoff_fraction",
    [
        ((4, 4), (0, 0), 3857, 1, 0.5, 0.0),
        ((4, 4), (0, 0), 4326, 4, 0.85, 0.0),
        ((4, 2), (1, 2), 3857, 4, 0.2, 0.17),
        ((4, 2), (1, 2), 4326, 4, 0.7, 0.17),
        ((1, 3), (2, 1), 4326, 4, 0.35, 0.10),
    ],
)
def test_hwc_against_independent_masks(k, offset, epsg, n_prps, similarity_threshold, cutoff_fraction):
    kx, ky = k
    shape = 3 * ky + offset[0] - 1, 4 * kx + offset[1] - (1 if kx > 1 else 0)
    rng = np.random.default_rng(108)
    fine = rng.choice(np.array([1, 2, 4, 8], dtype=np.uint8), size=shape)
    fine[:, 0] = 4
    fine[:, -1] = 4
    fine[-1, :] = 1
    fine[-1, -1] = 0
    fine[1, 1] = 255
    fine[1, 2] = 0
    coarse = np.array([[0, 4, 4, 255], [1, 2, 4, 4], [1, 1, 1, 0]], dtype=np.uint8)
    grids = _grids(fine, np.ones(shape), coarse, k, offset=offset, epsg=epsg)
    fd, _, cd = grids
    fa = flow_accumulation(fd, area=True)
    fa.array[0, 0] = np.nan
    pour = 2, 3
    root_area = mask_area(match_grids(fd, disaggregate_mask(delineate_watershed(cd, *pour), k)))
    _check_against_masks(
        (fd, fa, cd), pour, k, offset,
        n_prps=n_prps, similarity_threshold=similarity_threshold,
        upstream_area_threshold=root_area * cutoff_fraction,
    )


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint64, np.float32, np.float64])
def test_hwc_native_accumulation_dtypes(dtype):
    directions = np.zeros((3, 4), dtype=np.uint8)
    directions[1, 1] = 255
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        if dtype == np.int32:
            sentinel = limits.min
            lower, higher, invalid_direction = -10, -9, 0
        else:
            sentinel = limits.max
            lower, higher, invalid_direction = sentinel - 3, sentinel - 2, sentinel - 1
        accumulation = np.full(directions.shape, sentinel, dtype=dtype)
    else:
        sentinel = 0.25
        lower, higher, invalid_direction = 1, 2, 3
        accumulation = np.full(directions.shape, np.nan, dtype=dtype)
        accumulation[1, 0] = np.inf
        accumulation[2, 0] = -np.inf
    accumulation[0, :3] = sentinel, lower, higher
    accumulation[1, 1:3] = invalid_direction, higher
    grids = _grids(directions, accumulation, [[0]], (4, 3), nodata=sentinel)
    _, _, _, table = _check_against_masks(grids, (0, 0), (4, 3), n_prps=4)
    assert tuple(table.loc[0, ["frp_row", "frp_col", "frp_rank"]]) == (0, 2, 1)


def test_hwc_ignores_out_of_range_integer_nodata():
    fine = np.array([[1, 0]], dtype=np.uint8)
    acc = np.array([[1, np.iinfo(np.uint64).max]], dtype=np.uint64)
    grids = _grids(fine, acc, [[0]], (2, 1), nodata=2**64)
    similarity, _, _, table = _check_against_masks(grids, (0, 0), (2, 1))
    assert tuple(table.loc[0, ["frp_row", "frp_col"]]) == (0, 1)
    assert similarity.array[0, 0] == 1.0


@pytest.mark.parametrize(
    "threshold, rank, expected_score",
    [(0.01, 1, 1 / 16), (0.25, 2, 7 / 16), (7 / 16, 3, 0.5), (0.75, 3, 0.5)],
)
def test_hwc_accepts_first_strictly_passing_prp(threshold, rank, expected_score):
    fine = np.array([[0, 4, 1, 4], [1, 4, 1, 4], [1, 4, 1, 4], [1, 4, 1, 4]], dtype=np.uint8)
    accumulation = np.zeros(fine.shape, dtype=np.int32)
    accumulation[0, 0] = 30
    accumulation[3, 1] = accumulation[3, 3] = 20
    grids = _grids(fine, accumulation, [[0]], (4, 4))
    sim, _, err_max, table = _check_against_masks(
        grids, (0, 0), (4, 4), n_prps=4, similarity_threshold=threshold,
    )
    assert sim.array[0, 0] == expected_score
    assert err_max.array[0, 0] == 15
    assert table.loc[0, "frp_rank"] == rank


def test_hwc_fallback_tie_keeps_first_candidate():
    fine = np.array([[0, 4], [64, 4]], dtype=np.uint8)
    acc = np.array([[3, 1], [1, 2]], dtype=np.int32)
    grids = _grids(fine, acc, [[0]], (2, 2))
    sim, _, _, table = _check_against_masks(grids, (0, 0), (2, 2), n_prps=2)
    assert sim.array[0, 0] == 0.5
    assert table.loc[0, "frp_rank"] == 1


@pytest.mark.parametrize("n_cycle_prps", [0, 1, 3])
@pytest.mark.parametrize("pour", [(1, 2), (0, 1), (0, 0)])
def test_hwc_fine_and_coarse_cycles(n_cycle_prps, pour):
    fine = np.full((4, 6), 255, dtype=np.uint8)
    cycle = [(1, 3), (1, 4), (2, 5), (2, 4)]
    for point, direction in zip(cycle, [1, 2, 16, 32]):
        fine[point] = direction
    fine[0, 1] = fine[1, 2] = 1
    fine[0, 2] = 4
    fine[3, 5] = 64
    coarse = np.array([[1, 2, 4], [1, 64, 16]], dtype=np.uint8)
    acc = np.full(fine.shape, np.nan)
    acc[0, 1] = acc[1, 2] = acc[3, 5] = 1.0
    for point in cycle[:n_cycle_prps]:
        acc[point] = 2.0
    grids = _grids(fine, acc, coarse, (2, 2))
    _, _, _, table = _check_against_masks(grids, pour, (2, 2), n_prps=4)
    if n_cycle_prps == 3 and pour != (0, 0):
        cycle_rows = table.set_index(["cell_row", "cell_col"]).loc[[(0, 1), (1, 2)]]
        np.testing.assert_array_equal(cycle_rows["frp_watershed_area"], [48, 48])
        np.testing.assert_array_equal(cycle_rows["coarse_watershed_area"], [144, 144])


@pytest.mark.parametrize("pour", [(0, 0), (0, 1), (0, 2)])
def test_hwc_nodata_coarse_and_fine_cells(pour):
    fine = np.array([[0, 255, 255, 255], [64, 255, 255, 255]], dtype=np.uint8)
    coarse = np.array([[1, 0, 255]], dtype=np.uint8)
    grids = _grids(fine, np.array([[2, 10, 4, 3], [1, 10, 4, 3]], dtype=np.int32), coarse, (2, 2))
    _, _, _, table = _check_against_masks(grids, pour, (2, 2), n_prps=4)
    assert table["cell_col"].tolist() == ([] if pour == (0, 2) else [0])


@pytest.mark.parametrize("epsg", [3857, 4326])
def test_hwc_identical_watersheds_in_partial_footprint(epsg):
    fine = np.array([[2, 2, 4], [2, 2, 4], [1, 1, 0]], dtype=np.uint8)
    fd, _, coarse = _grids(fine, np.zeros(fine.shape), [[0]], (4, 4), epsg=epsg)
    fa = flow_accumulation(fd)
    similarity, err_frp, err_max, table = _check_against_masks((fd, fa, coarse), (0, 0), (4, 4))
    assert similarity.array[0, 0] == table.loc[0, "max_similarity"] == 1.0
    assert err_frp.array[0, 0] == err_max.array[0, 0] == 0.0
    assert table.loc[0, "err_frp"] == table.loc[0, "err_max"] == 0.0


def test_hwc_identical_geographic_watersheds_along_long_channel():
    width = 10_000
    flowdir = np.ones((1, width), dtype=np.uint8)
    flowdir[0, -1] = 0
    accumulation = np.arange(1, width + 1, dtype=np.int32)[None, :]
    crs = CRS.from_epsg(4326)
    transform = Affine(0.0005, 0.0, 20.0, 0.0, -0.0005, 66.0)
    k = (width, 1)
    grids = (
        Grid.create(flowdir, GridType.FlowDir, transform, crs),
        Grid.create(accumulation, GridType.FlowAcc, transform, crs),
        Grid.create([[0]], GridType.FlowDir, transform * Affine.scale(*k), crs),
    )
    similarity, err_frp, err_max, table = _check_against_masks(grids, (0, 0), k)
    assert similarity.array[0, 0] == table.loc[0, "max_similarity"] == 1.0
    assert err_frp.array[0, 0] == err_max.array[0, 0] == 0.0
    assert table.loc[0, "err_frp"] == table.loc[0, "err_max"] == 0.0


def test_hwc_scoring_returns_exact_zero_for_disjoint_watersheds():
    # A selected PRP is itself inside its coarse watershed, so check an
    # empty intersection directly at the scoring step.
    assert _similarity(np.int64(0), 0.25, 4.0, 2.0) == 0.0


def test_hwc_prps_use_original_perimeter_on_clipped_edges():
    fine = np.array([[0, 255, 4], [255, 255, 1], [255, 255, 64]], dtype=np.uint8)
    fa = np.array([[10, 0, 0], [0, 0, 9], [0, 0, 0]], dtype=np.int32)
    grids = _grids(fine, fa, [[0]], (4, 4))
    similarity, _, _, table = _check_against_masks(grids, (0, 0), (4, 4), n_prps=4)
    assert tuple(table.loc[0, ["frp_row", "frp_col", "frp_rank"]]) == (0, 0, 1)
    assert similarity.array[0, 0] == pytest.approx(1 / 9)


@pytest.mark.parametrize(
    "pour, kwargs",
    [
        ((-1, 0), {}),
        ((0, 1), {}),
        ((0, 0), {"upstream_area_threshold": -1}),
        ((0, 0), {"upstream_area_threshold": np.nan}),
        ((0, 0), {"n_prps": 0}),
        ((0, 0), {"n_prps": 1.0}),
        ((0, 0), {"n_prps": True}),
        ((0, 0), {"similarity_threshold": 0.0}),
        ((0, 0), {"similarity_threshold": 1.0}),
        ((0, 0), {"similarity_threshold": np.nan}),
    ],
)
def test_hwc_validate_options(pour, kwargs):
    grids = _grids(np.zeros((2, 2), dtype=np.uint8), np.ones((2, 2)), [[0]], (2, 2))
    with pytest.raises(ValueError):
        hwc(*grids, *pour, **kwargs)


@pytest.mark.parametrize(
    "k, offset",
    [((1, 1), (0, 0)), ((2, 2), (-1, 0)), ((2, 2), (0, 0.5)), ((2.5, 2), (0, 0))],
)
def test_hwc_requires_aligned_upscaled_grids(k, offset):
    grids = _grids(np.zeros((2, 2), dtype=np.uint8), np.ones((2, 2)), [[0]], k, offset=offset)
    with pytest.raises(ValueError):
        hwc(*grids, 0, 0)


@pytest.mark.parametrize("mismatch", ["type", "dtype", "shape", "transform", "crs"])
def test_hwc_validates_fine_input_grids(mismatch):
    fine, accumulation, coarse = _grids(
        np.zeros((2, 2), dtype=np.uint8), np.ones((2, 2)), [[0]], (2, 2),
    )
    transform = fine.meta.transform
    crs = fine.meta.crs
    if mismatch == "type":
        accumulation = fine
    elif mismatch == "dtype":
        accumulation = Grid(accumulation.array.astype(np.int16), accumulation.meta)
    elif mismatch == "shape":
        accumulation = Grid.create(np.ones((1, 2)), GridType.FlowAcc, transform, crs)
    elif mismatch == "transform":
        accumulation = Grid.create(accumulation.array, GridType.FlowAcc, Affine.identity(), crs)
    else:
        accumulation = Grid.create(accumulation.array, GridType.FlowAcc, transform, CRS.from_epsg(4326))
    with pytest.raises(ValueError):
        hwc(fine, accumulation, coarse, 0, 0)


@pytest.mark.parametrize("fine_side, basin_side", [(512, 512), (2048, 256)])
def test_hwc_peak_scratch_scales_with_basin(fine_side, basin_side):
    # All basin pixels drain to the same PRP. The sparse case leaves the
    # rest of the fine raster unused, which makes full-grid copies visible.
    fine = np.full((fine_side, fine_side), 255, dtype=np.uint8)
    fine[:basin_side, :basin_side] = 1
    fine[:basin_side, basin_side - 1] = 4
    fine[basin_side - 1, basin_side - 1] = 0
    accumulation = np.ones(fine.shape, dtype=np.int32)
    accumulation[basin_side - 1, basin_side - 1] = 2
    grids = _grids(fine, accumulation, [[0]], (basin_side, basin_side))
    hwc(*grids, 0, 0)
    gc.collect()

    tracemalloc.start()
    try:
        similarity, *_ = hwc(*grids, 0, 0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert similarity.array[0, 0] == 1.0
    # Either the positions and Fenwick tree or the positions and packed
    # root trace dominate. Allow for Python objects and traversal stacks.
    basin_size = basin_side ** 2
    packed_state = (fine.size + 3) // 4
    budget = max(12 * basin_size, 4 * basin_size + packed_state) + 384 * 1024
    assert peak <= budget, f"HWC peak {peak:,} bytes exceeds budget {budget:,}"
