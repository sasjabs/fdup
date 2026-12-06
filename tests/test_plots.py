"""Tests for fdup.plots helpers."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from shapely.geometry import LineString, box

from fdup.plots import accurs_plot, hwc_scatterplot, upscaled_map, windrose_plot


def _accurs_inputs():
    bins = np.array([0.01, 0.1, 1.0])
    acc = np.array([0.2, 0.5, 0.9])
    return acc, bins


def _hwc_table():
    return pd.DataFrame({
        "coarse_upstream_area": [1.0, 9.0],
        "similarity": [1.0, 0.0],
        "err_max": [-0.5, 0.5],
    })


def _windrose():
    return np.array([0.147, 0.103, 0.147, 0.103, 0.147, 0.103, 0.147, 0.103])


def _watershed():
    return gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")


def _network():
    return gpd.GeoDataFrame(
        geometry=[LineString([(0.0, 0.0), (1.0, 1.0)])],
        crs="EPSG:4326",
    )


def _assert_figure(fig, ax):
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)


def _assert_png(path):
    assert path.is_file()
    assert path.stat().st_size > 0


class TestAccursPlot:
    def test_saves_png(self, tmp_path):
        path = tmp_path / "accurs_plot.png"
        acc, bins = _accurs_inputs()
        fig, ax = accurs_plot(acc, bins, output=path)
        try:
            _assert_figure(fig, ax)
            _assert_png(path)
            assert ax.get_xscale() == "log"
            assert ax.get_ylim() == (0.0, 1.0)
        finally:
            plt.close(fig)

    def test_output_none_skips_default_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        acc, bins = _accurs_inputs()
        fig, ax = accurs_plot(acc, bins, output=None)
        try:
            _assert_figure(fig, ax)
            assert not (tmp_path / "accurs_plot.png").exists()
        finally:
            plt.close(fig)

    def test_mismatched_curve_lengths(self):
        with pytest.raises(ValueError):
            accurs_plot(
                np.array([0.2, 0.5]),
                np.array([0.01, 0.1, 1.0]),
                output=None,
            )

    def test_default_axis_labels(self):
        acc, bins = _accurs_inputs()
        fig, ax = accurs_plot(acc, bins, output=None)
        try:
            assert ax.get_xlabel() == "Fraction of rivers"
            assert ax.get_ylabel() == "Weighted accuracy score"
        finally:
            plt.close(fig)

    def test_custom_axis_labels(self):
        acc, bins = _accurs_inputs()
        fig, ax = accurs_plot(
            acc,
            bins,
            xlabel="Number of rivers",
            ylabel="Score",
            output=None,
        )
        try:
            assert ax.get_xlabel() == "Number of rivers"
            assert ax.get_ylabel() == "Score"
        finally:
            plt.close(fig)

    def test_xlim_matches_bin_range(self):
        acc, bins = _accurs_inputs()
        fig, ax = accurs_plot(acc, bins, output=None)
        try:
            assert ax.get_xlim() == (float(np.min(bins)), float(np.max(bins)))
        finally:
            plt.close(fig)

    def test_x_ticks_use_compact_scientific_notation(self):
        acc, bins = _accurs_inputs()
        fig, ax = accurs_plot(acc, bins, output=None)
        try:
            fig.canvas.draw()
            labels = dict(zip(ax.get_xticks(), ax.get_xticklabels()))
            assert labels[0.01].get_text() == "1e-2"
            assert labels[0.1].get_text() == "1e-1"
            assert labels[1.0].get_text() == "1e+0"
        finally:
            plt.close(fig)

    def test_visible_minor_x_ticks_use_scientific_notation(self):
        fig, ax = accurs_plot([0.2, 0.9], [0.018, 0.045], output=None)
        try:
            fig.canvas.draw()
            ticks = ax.xaxis.get_minor_ticks()
            labels = [
                tick.label1.get_text()
                for tick in ticks
                if 0.018 <= tick.get_loc() <= 0.045
            ]
            assert [label for label in labels if label] == ["2e-2", "3e-2", "4e-2"]
        finally:
            plt.close(fig)

    def test_yrange_applied(self):
        acc, bins = _accurs_inputs()
        fig, ax = accurs_plot(acc, bins, yrange=(0.4, 0.9), output=None)
        try:
            assert ax.get_ylim() == (0.4, 0.9)
        finally:
            plt.close(fig)

    @pytest.mark.parametrize(
        "yrange",
        [(0.5,), (0.4, 0.9, 1.0), "0.4,0.9", (0.5, 0.5), ("a", "b")],
    )
    def test_invalid_yrange_raises(self, yrange):
        acc, bins = _accurs_inputs()
        with pytest.raises(ValueError):
            accurs_plot(acc, bins, yrange=yrange, output=None)


class TestHwcScatterplot:
    def test_saves_and_axes_and_weighted_stats(self, tmp_path):
        path = tmp_path / "hwc_scatterplot.png"
        fig, ax = hwc_scatterplot(_hwc_table(), output=path)
        try:
            _assert_figure(fig, ax)
            _assert_png(path)
            assert ax.get_xscale() == "log"
            assert ax.get_yscale() == "linear"
            assert ax.get_ylim() == (0.0, 1.0)
            assert ax.get_xlabel() == "Coarse upstream area"
            assert ax.get_ylabel() == "Cell similarity"
            np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[1, 1], [9, 0]])
            assert [text.get_text() for text in ax.texts] == ["HSS = 0.100"]
            assert not ax.lines
        finally:
            plt.close(fig)

    def test_default_output_and_none(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        fig, _ = hwc_scatterplot(_hwc_table(), output=None)
        plt.close(fig)
        assert not (tmp_path / "hwc_scatterplot.png").exists()
        fig, _ = hwc_scatterplot(_hwc_table())
        plt.close(fig)
        _assert_png(tmp_path / "hwc_scatterplot.png")

    def test_colormap_invalid_errors_remain_visible_and_count_in_hss(self):
        table = _hwc_table()
        table["err_max"] = [np.nan, np.inf]
        fig, ax = hwc_scatterplot(table, legend_title="Error", output=None)
        try:
            fig.canvas.draw()
            points = ax.collections[0]
            assert points.get_offsets().shape == (2, 2)
            assert not np.ma.getmaskarray(points.get_offsets()).any()
            np.testing.assert_allclose(points.get_facecolors(), [[0.5, 0.5, 0.5, 1]] * 2)
            assert points.norm.vcenter == 0
            assert fig.axes[1].get_ylabel() == "Error"
            assert ax.texts[0].get_text() == "HSS = 0.100"
        finally:
            plt.close(fig)

    def test_colormap_norm_and_legend_disabled(self):
        fig, ax = hwc_scatterplot(_hwc_table(), legend=False, output=None)
        try:
            assert len(fig.axes) == 1
            assert ax.collections[0].norm(0) == 0.5
        finally:
            plt.close(fig)

    def test_colorbar_matches_rectangular_figure_axes_height(self):
        fig, ax = hwc_scatterplot(_hwc_table(), size=(8, 4), output=None)
        try:
            fig.canvas.draw()
            plot_pos = ax.get_position()
            bar_pos = fig.axes[1].get_position()
            assert bar_pos.y0 == pytest.approx(plot_pos.y0)
            assert bar_pos.height == pytest.approx(plot_pos.height)
            assert bar_pos.x0 > plot_pos.x1
        finally:
            plt.close(fig)

    def test_fixed_color_single_point_and_no_stats(self):
        table = pd.DataFrame({"coarse_upstream_area": [1], "similarity": [0]})
        fig, ax = hwc_scatterplot(table, color="red", stats=False,
                                  xlabel="Area", ylabel="Score", output=None)
        try:
            assert ax.get_xlabel() == "Area" and ax.get_ylabel() == "Score"
            assert len(fig.axes) == 1
            assert not ax.texts and not ax.lines
            np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[1, 0]])
        finally:
            plt.close(fig)
        fig, ax = hwc_scatterplot(table, color="red", output=None)
        try:
            assert ax.texts[0].get_text() == "HSS = 0.000"
        finally:
            plt.close(fig)

    def test_required_columns(self):
        with pytest.raises(ValueError, match="err_max"):
            hwc_scatterplot(_hwc_table().drop(columns="err_max"), output=None)
        with pytest.raises(ValueError, match="similarity"):
            hwc_scatterplot(_hwc_table().drop(columns="similarity"), output=None)

    def test_invalid_rows_filtered_and_empty_rejected(self):
        table = pd.DataFrame({"coarse_upstream_area": [1, 0, np.inf, 2, 3, 4],
                              "similarity": [0, 1, 1, np.nan, -0.1, 1.1]})
        fig, ax = hwc_scatterplot(table, color="red", output=None)
        try:
            np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[1, 0]])
        finally:
            plt.close(fig)
        with pytest.raises(ValueError, match="No plottable rows"):
            hwc_scatterplot(table.iloc[1:], color="red", output=None)


class TestWindrosePlot:
    def test_saves_png(self, tmp_path):
        path = tmp_path / "windrose_plot.png"
        fig, ax = windrose_plot(_windrose(), output=path)
        try:
            _assert_figure(fig, ax)
            _assert_png(path)
            assert ax.name == "polar"
            assert ax.get_ylim() == (0.0, 0.4)
        finally:
            plt.close(fig)

    def test_output_none_skips_default_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        fig, ax = windrose_plot(_windrose(), output=None)
        try:
            _assert_figure(fig, ax)
            assert not (tmp_path / "windrose_plot.png").exists()
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("radius", [None, 0.25])
    def test_overflow_disabled_clips_at_40_percent(self, radius):
        data = [0.8, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
        fig, ax = windrose_plot(data, max_plot_radius=radius, output=None)
        try:
            assert ax.get_ylim() == (0.0, 0.4)
            bar = ax.patches[0]
            assert bar.get_height() == 0.8
            assert bar.get_clip_on()
        finally:
            plt.close(fig)

    def test_overflow_can_cross_explicit_border_in_saved_png(self, tmp_path):
        path = tmp_path / "overflow.png"
        data = [0.8, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
        radius = 0.35
        fig, ax = windrose_plot(
            data,
            allow_overflow=True,
            max_plot_radius=radius,
            colors=["red"],
            legend=False,
            output=path,
            dpi=plt.rcParams["figure.dpi"],
        )
        try:
            assert ax.get_ylim() == (0.0, radius)
            bar = ax.patches[0]
            assert bar.get_height() == 0.8
            assert not bar.get_clip_on()
            fig.canvas.draw()
            x, y = ax.transData.transform((np.pi / 2, 0.4))
            canvas = np.asarray(fig.canvas.buffer_rgba())
            np.testing.assert_array_equal(
                canvas[canvas.shape[0] - 1 - round(y), round(x), :3], [255, 0, 0]
            )
            image = plt.imread(path)
            red = (image[:, :, 0] > 0.9) & (image[:, :, 1:3] < 0.1).all(axis=2)
            _, columns = np.nonzero(red)
            expected_width = ax.bbox.width * (data[0] + data[4]) / (2 * radius)
            assert columns.max() - columns.min() == pytest.approx(expected_width, abs=3)
        finally:
            plt.close(fig)

    def test_overflow_without_explicit_radius_autofits_reference(self):
        reference = [0.8, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
        fig, ax = windrose_plot(
            _windrose(), add_custom_ref=reference, allow_overflow=True, output=None
        )
        try:
            assert ax.get_ylim() == pytest.approx((0.0, 0.8 * 1.05))
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("radius", [0.0, -0.1, np.nan, np.inf, 1.01])
    def test_overflow_rejects_invalid_explicit_radius(self, radius):
        with pytest.raises(ValueError, match="max_plot_radius"):
            windrose_plot(
                _windrose(), allow_overflow=True, max_plot_radius=radius, output=None
            )

    @pytest.mark.parametrize(
        "windrose",
        [np.zeros(7), np.full(8, 0.2)],
    )
    def test_rejects_bad_distribution(self, windrose):
        with pytest.raises(ValueError):
            windrose_plot(windrose, output=None)


class TestUpscaledMap:
    def test_saves_png(self, tmp_path):
        path = tmp_path / "upscaled_map.png"
        fig, ax = upscaled_map(
            _watershed(),
            basemap_provider=None,
            output=path,
        )
        try:
            _assert_figure(fig, ax)
            _assert_png(path)
        finally:
            plt.close(fig)

    def test_output_none_skips_default_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        fig, ax = upscaled_map(
            _watershed(),
            basemap_provider=None,
            output=None,
        )
        try:
            _assert_figure(fig, ax)
            assert not (tmp_path / "upscaled_map.png").exists()
        finally:
            plt.close(fig)

    def test_shapely_geometry_without_crs(self):
        with pytest.raises(ValueError):
            upscaled_map(box(0, 0, 1, 1), basemap_provider=None, output=None)

    def test_un_scaling_requires_flowacc(self):
        with pytest.raises(ValueError, match="flowacc"):
            upscaled_map(
                _watershed(),
                upscaled_network=_network(),
                un_scaling=True,
                basemap_provider=None,
                output=None,
            )

    def test_map_has_a_full_border(self):
        fig, ax = upscaled_map(
            _watershed(),
            basemap_provider=None,
            output=None,
        )
        try:
            assert ax.get_xticks().size == 0
            assert ax.get_yticks().size == 0
            assert not any(line.get_visible() for line in ax.get_xgridlines())
            assert not any(line.get_visible() for line in ax.get_ygridlines())
            for name in ("top", "right", "bottom", "left"):
                spine = ax.spines[name]
                assert spine.get_visible()
                assert spine.get_linewidth() == 0.8
                assert tuple(float(c) for c in spine.get_edgecolor()[:3]) == (0.0, 0.0, 0.0)
        finally:
            plt.close(fig)

    def test_osm_basemap_is_called_offline(self, monkeypatch):
        import contextily

        seen = {}

        def _fake_add_basemap(ax, source=None, crs=None, reset_extent=False, **kwargs):
            seen["source"] = source
            seen["crs"] = crs

        monkeypatch.setattr(contextily, "add_basemap", _fake_add_basemap)
        fig, ax = upscaled_map(
            _watershed(),
            basemap_provider="OSM",
            output=None,
        )
        try:
            _assert_figure(fig, ax)
            assert seen["source"] is contextily.providers.OpenStreetMap.Mapnik
            assert seen["crs"] == "EPSG:3857"
        finally:
            plt.close(fig)
