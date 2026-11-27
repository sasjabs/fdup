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

from fdup.plots import accurs_plot, huac_scatterplot, upscaled_map, windrose_plot


def _accurs_inputs():
    bins = np.array([0.01, 0.1, 1.0])
    acc = np.array([0.2, 0.5, 0.9])
    return acc, bins


def _huac_table():
    fine = np.array([1.0, 10.0, 100.0, 1000.0])
    coarse = fine * np.array([1.0, 1.1, 0.9, 1.2])
    return pd.DataFrame({
        "coarse_upstream_area": coarse,
        "fine_max_upstream_area": fine,
        "relative_upstream_area_error": (coarse - fine) / fine,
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


class TestHuacScatterplot:
    def test_saves_png(self, tmp_path):
        path = tmp_path / "huac_scatterplot.png"
        fig, ax = huac_scatterplot(_huac_table(), output=path)
        try:
            _assert_figure(fig, ax)
            _assert_png(path)
            assert ax.get_xscale() == "log"
            assert ax.get_yscale() == "log"
        finally:
            plt.close(fig)

    def test_output_none_skips_default_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        fig, ax = huac_scatterplot(_huac_table(), output=None)
        try:
            _assert_figure(fig, ax)
            assert not (tmp_path / "huac_scatterplot.png").exists()
        finally:
            plt.close(fig)

    def test_missing_fine_max_upstream_area(self):
        table = _huac_table().drop(columns=["fine_max_upstream_area"])
        with pytest.raises(ValueError, match="fine_max_upstream_area"):
            huac_scatterplot(table, output=None)

    def test_default_axis_labels(self):
        fig, ax = huac_scatterplot(_huac_table(), output=None)
        try:
            assert ax.get_xlabel() == r"Reference upstream area, km$^2$"
            assert ax.get_ylabel() == r"Upscaled upstream area, km$^2$"
        finally:
            plt.close(fig)

    def test_custom_axis_labels(self):
        fig, ax = huac_scatterplot(
            _huac_table(),
            xlabel="Custom x",
            ylabel="Custom y",
            output=None,
        )
        try:
            assert ax.get_xlabel() == "Custom x"
            assert ax.get_ylabel() == "Custom y"
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("color", ["jet", "red"])
    def test_equality_and_fit_lines_draw_above_scatter(self, color):
        fig, ax = huac_scatterplot(_huac_table(), color=color, output=None)
        try:
            equality, fit = ax.get_lines()
            np.testing.assert_array_equal(equality.get_xdata(), ax.get_xlim())
            np.testing.assert_array_equal(equality.get_ydata(), ax.get_ylim())
            grid_line = ax.get_xgridlines()[0]
            assert equality.get_color() == grid_line.get_color()
            assert equality.get_linestyle() == grid_line.get_linestyle()
            assert equality.get_linewidth() == grid_line.get_linewidth()
            assert fit.get_color() == "black"
            assert fit.get_linestyle() == ":"
            assert fit.get_linewidth() == 0.6
            assert ax.collections[0].get_zorder() < equality.get_zorder()
            assert equality.get_zorder() < fit.get_zorder()
        finally:
            plt.close(fig)

    def test_stats_box_distinguishes_fit_and_equality_rmse(self):
        table = _huac_table()
        table["coarse_upstream_area"] = 10 * table["fine_max_upstream_area"]
        table["relative_upstream_area_error"] = 9.0
        fig, ax = huac_scatterplot(table, output=None)
        try:
            stats_box, = ax.texts
            assert stats_box.get_text().splitlines() == [
                "R² = 1.000",
                r"$\mathrm{RMSE}_{\mathrm{fit}}$ = 0.000",
                r"$\mathrm{RMSE}_{\mathrm{eq}}$ = 1.000",
            ]
        finally:
            plt.close(fig)

    def test_equality_line_is_drawn_with_stats_disabled(self):
        fig, ax = huac_scatterplot(_huac_table(), stats=False, output=None)
        try:
            equality, = ax.get_lines()
            np.testing.assert_array_equal(equality.get_xdata(), equality.get_ydata())
        finally:
            plt.close(fig)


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
