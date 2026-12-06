"""Scatter cell similarity against coarse upstream area."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, TwoSlopeNorm, to_rgba
from matplotlib.figure import Figure

from fdup.plots._style import RC, _get_cmap, add_titles, save

__all__ = ["hwc_scatterplot"]
_DEFAULT_FIGSIZE = (5.0, 5.0)
_NORM_EPS = 1e-12
_COLORBAR_ASPECT = 20.0
_COLORBAR_PAD_FRAC = 0.05


def _numeric_column(table: pd.DataFrame, name: str) -> np.ndarray:
    values = table[name]
    if isinstance(values, pd.DataFrame):
        raise ValueError(f"Column {name!r} is duplicated in hwc_table.")
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _figsize(size: float | Sequence[float] | None) -> tuple[float, float]:
    if size is None:
        return _DEFAULT_FIGSIZE
    if isinstance(size, bool):
        raise ValueError(
            "size must be None, a number, or a (width, height) pair, "
            f"got {size!r}."
        )
    if isinstance(size, Real):
        side = float(size)
        if side <= 0.0:
            raise ValueError(f"size must be positive, got {size!r}.")
        return (side, side)
    if isinstance(size, (str, bytes)):
        raise ValueError(
            "size must be None, a number, or a (width, height) pair, "
            f"got {size!r}."
        )
    try:
        seq = tuple(size)
    except TypeError as exc:
        raise ValueError(
            "size must be None, a number, or a (width, height) pair, "
            f"got {size!r}."
        ) from exc
    if len(seq) != 2:
        raise ValueError(
            "size must be None, a number, or a (width, height) pair, "
            f"got {size!r}."
        )
    try:
        width, height = float(seq[0]), float(seq[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "size must be None, a number, or a (width, height) pair, "
            f"got {size!r}."
        ) from exc
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"size dimensions must be positive, got {size!r}.")
    return (width, height)


def _error_norm_limits(err: np.ndarray) -> tuple[float, float]:
    """Limits with ``vmin < 0 < vmax`` for a diverging norm centered at 0."""
    finite = err[np.isfinite(err)]
    if finite.size == 0:
        return -_NORM_EPS, _NORM_EPS
    err_min = float(np.min(finite))
    err_max = float(np.max(finite))
    span = max(float(np.max(np.abs(finite))), _NORM_EPS)
    if err_min >= 0.0:
        vmin = -span
        vmax = max(err_max, _NORM_EPS)
    elif err_max <= 0.0:
        vmin = min(err_min, -_NORM_EPS)
        vmax = span
    else:
        vmin = err_min
        vmax = err_max
    if not vmin < 0.0 < vmax:
        vmin = min(vmin, -_NORM_EPS)
        vmax = max(vmax, _NORM_EPS)
    return vmin, vmax


def _resolve_point_color(color: str) -> tuple[Colormap | None, tuple | None]:
    """Return ``(cmap, None)`` or ``(None, rgba)``.

    A matplotlib colormap name wins over a colour of the same spelling.
    """
    if not isinstance(color, str):
        raise TypeError(f"color must be a string, got {type(color).__name__}.")
    try:
        return _get_cmap(color), None
    except ValueError as exc:
        if "ambiguous" in str(exc):
            raise
        try:
            rgba = to_rgba(color)
        except ValueError:
            raise ValueError(
                f"{color!r} is neither a matplotlib colormap name nor a valid color."
            ) from exc
        return None, rgba


def _add_error_colorbar(
    fig: Figure,
    ax: Axes,
    mappable,
    label: str | None,
) -> None:
    """Place a vertical colorbar to the right of the square axes box.

    ``fig.colorbar(..., ax=ax)`` reads the axes position from before
    ``set_box_aspect``, so the bar is attached to the adjusted position
    and matches the square box.
    """
    ax.apply_aspect()
    pos = ax.get_position()
    fig_w, fig_h = (float(v) for v in fig.get_size_inches())
    width = float(pos.height) * fig_h / (_COLORBAR_ASPECT * fig_w)
    pad = _COLORBAR_PAD_FRAC * float(pos.width)
    x0 = float(pos.x1) + pad
    if x0 + width > 0.99:
        x0 = max(float(pos.x1) + 0.01, 0.99 - width)
    cax = fig.add_axes([x0, float(pos.y0), width, float(pos.height)])
    cbar = fig.colorbar(mappable, cax=cax)
    if label is not None:
        cbar.set_label(label)


def hwc_scatterplot(
    hwc_table: pd.DataFrame,
    *,
    color: str = "jet",
    point_size: float = 0.25,
    stats: bool = True,
    size: float | Sequence[float] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    legend: bool = True,
    legend_title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    output: str | Path | None = "hwc_scatterplot.png",
    dpi: float = 300,
) -> tuple[Figure, Axes]:
    """Plot HWC cell similarity against coarse upstream area.

    Valid rows have positive finite area and finite similarity in [0, 1].
    A colormap colors points by ``err_max``, centered at zero; missing or
    nonfinite errors are shown in gray. A fixed color needs no error column.
    When enabled, the HSS annotation is the area-weighted mean similarity
    over the plotted rows. ``output=None`` skips saving. The figure and axes
    are returned without displaying or closing the figure.
    """
    if not isinstance(hwc_table, pd.DataFrame):
        raise TypeError("hwc_table must be a pandas DataFrame.")
    cmap, rgba = _resolve_point_color(color)
    required = ["coarse_upstream_area", "similarity"]
    if cmap is not None:
        required.append("err_max")
    missing = [name for name in required if name not in hwc_table.columns]
    if missing:
        raise ValueError("hwc_table is missing required columns: " + ", ".join(missing) + ".")
    x = _numeric_column(hwc_table, "coarse_upstream_area")
    y = _numeric_column(hwc_table, "similarity")
    keep = np.isfinite(x) & (x > 0) & np.isfinite(y) & (y >= 0) & (y <= 1)
    if not np.any(keep):
        raise ValueError("No plottable rows: area must be positive and finite and similarity must be finite and in [0, 1].")
    x, y = x[keep], y[keep]
    err = _numeric_column(hwc_table, "err_max")[keep] if cmap is not None else None
    if stats:
        # Scaling the weights avoids overflow when areas are large.
        weights = x / np.max(x)
        hss = np.sum(weights * y) / np.sum(weights)

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=_figsize(size))
        ax.set_xscale("log")
        ax.set_box_aspect(1)
        if cmap is not None:
            vmin, vmax = _error_norm_limits(err)
            cmap = cmap.copy()
            cmap.set_bad("0.5")
            collection = ax.scatter(
                x, y, c=np.ma.masked_invalid(err), s=point_size, cmap=cmap,
                norm=TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax),
                edgecolors="none", zorder=2, plotnonfinite=True,
            )
            if legend:
                _add_error_colorbar(fig, ax, collection, legend_title)
        else:
            ax.scatter(x, y, color=rgba, s=point_size, edgecolors="none", zorder=2)
        if stats:
            ax.text(
                0.04, 0.96, f"HSS = {hss:.3f}", transform=ax.transAxes,
                ha="left", va="top", zorder=4,
                bbox={"boxstyle": "square,pad=0.3", "facecolor": "white",
                      "edgecolor": "0.75", "linewidth": 0.6},
            )
        ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel if xlabel is not None else "Coarse upstream area")
        ax.set_ylabel(ylabel if ylabel is not None else "Cell similarity")
        add_titles(ax, title, subtitle)
        save(fig, output, dpi)
        return fig, ax
