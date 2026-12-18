"""
This script generates the plots shown in Sections 7.2 and 7.3 of the paper "Variational Free Energy Pivot Selection for Pivoted Cholesky", i.e. Figures 3 to 6.

Figures (Plots/comparison_<metric>.pdf):
    vfe_gap         VFE gap per training point (F(K) - L(K~)) / n in nats against the rank
    trace_error     relative trace-norm error |tr(K) - tr(K~)| / tr(K) against the rank
    prediction      prediction error against the rank: RMSE (Abalone), MAE in kcal/mol (QM7), SMSE (KIN40K)
    kernel_columns  VFE gap per training point against the number of kernel columns computed
"""
import os
import re
import sys

from matplotlib import gridspec
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np

from plot_utils import (METHOD_LABELS, PLOTS_DIR, baseline_value, collect_unique_legend_handles, error_metric,
                        plot_metric, plot_metric_vs_cost, save_show)
import plot_results

DATASETS_SHOWN = ["Abalone", "QM7", "KIN40K"]     # top left, top right, bottom left (legend: bottom right)
METRICS = {"vfe_gap": "VFEGapPerPoint", "trace_error": "TraceErrRel", "prediction": None,   # None: dataset's error
           "kernel_columns": "VFEGapPerPoint"}
SHOW_EXHAUSTIVE = True       # exhaustive Delta-VFE (s = n) where its results exist
SHOW_FULL_GP = False         # full-GP prediction error as a dotted line (prediction figure only)
DETERMINISTIC = {"Greedy", "Exhaustive"}   # methods shown without an error bar in the legend
FIGSIZE = (10.8, 7.8)
GRID = dict(hspace=0.32, wspace=0.28)


def load_all(datasets=DATASETS_SHOWN):
    """Results of every dataset as in plot_results.py (kernel-column counts added if missing)."""
    plot_results.SHOW_EXHAUSTIVE = SHOW_EXHAUSTIVE
    return {ds: plot_results.load_with_kernel_columns(ds) for ds in datasets}


def legend_handles(legend_ax, handles, labels, plain_labels):
    """
    Legend handles in the style of the plotted lines: a plain line with marker for the labels in plain_labels (the
    deterministic methods), with an error bar for all others, in every figure (whether its panels were drawn with
    error bars or with seaborn).
    """
    out = []
    for h, label in zip(handles, labels):
        line = h.lines[0] if isinstance(h, ErrorbarContainer) else h
        style = dict(color=line.get_color(), linestyle=line.get_linestyle(), linewidth=line.get_linewidth(),
                     marker=line.get_marker(), markersize=line.get_markersize(), markeredgewidth=0.0)
        if label in plain_labels:
            out.append(Line2D([], [], **style))
        else:                              # proxy with nothing to draw: only its legend entry is used
            out.append(legend_ax.errorbar([np.nan], [np.nan], yerr=[np.nan], capsize=3, elinewidth=1.0,
                                          capthick=1.0, **style))
    return out


def delta_vfe_label(data):
    """Legend label of Delta-VFE with its s (one value if all datasets use the same s, else one per dataset)."""
    s_by_ds = {ds: sorted(set(df.loc[df["Method"] == "DeltaVFE", "s"].dropna().astype(int))) for ds, (df, _) in
               data.items()}
    values = sorted({s for v in s_by_ds.values() for s in v})
    if len(values) == 1:
        return METHOD_LABELS["DeltaVFE"] + f" ($s={values[0]}$)"
    return METHOD_LABELS["DeltaVFE"] + " (" + ", ".join(f"{ds}: $s={','.join(map(str, v))}$"
                                                         for ds, v in s_by_ds.items()) + ")"


def plot_metric_comparison(data, key, outfile=None):
    """
    :param data: {dataset: (df, base)} from load_all.
    :param key: one of METRICS.
    :param outfile: file name of the figure.
    """
    datasets = list(data)
    if len(datasets) != 3:
        raise ValueError("the 2 x 2 layout takes exactly three datasets (the fourth cell holds the legend)")
    fig = plt.figure(figsize=FIGSIZE)
    gs = gridspec.GridSpec(2, 2, **GRID)
    cells = [gs[0, 0], gs[0, 1], gs[1, 0]]
    shared = key != "kernel_columns"                       # kernel columns go up to n, which differs per dataset
    axes = []
    for i, (ds, cell) in enumerate(zip(datasets, cells)):
        ax = fig.add_subplot(cell, sharex=axes[0] if (axes and shared) else None)
        axes.append(ax)
        df, base = data[ds]
        methods = [m for m in plot_results.plot_methods() if (df["Method"] == m).any()]
        if key == "kernel_columns":
            plot_metric_vs_cost(ax, df, METRICS[key], ds, methods=methods)
        else:
            metric = METRICS[key] or error_metric(df, ds)
            base_value = baseline_value(base, metric) if (key == "prediction" and SHOW_FULL_GP) else None
            plot_metric(ax, df, metric, ds, methods=methods, baseline=base_value)
        ax.set_title(ds, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(re.sub(r"\s*\[[^\]]*\]", "", ax.get_ylabel()))   # no units on the y axis
        lo, hi = ax.get_ylim()
        if ax.get_yscale() == "log" and hi / lo < 10:   # less than a decade (Abalone RMSE): plain tick labels
            plain = FuncFormatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(plain)

    # Delta-VFE with its s in the legend; the legend box to the right of the bottom panel
    dvfe, label = METHOD_LABELS["DeltaVFE"], delta_vfe_label(data)
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab == dvfe:
                h.set_label(label)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    handles, labels = collect_unique_legend_handles(*axes)
    legend_ax = fig.add_subplot(gs[1, 1])
    legend_ax.axis("off")
    handles = legend_handles(legend_ax, handles, labels, {METHOD_LABELS.get(m, m) for m in DETERMINISTIC})
    # left edge of the legend box on the left edge of the panel above it (QM7), vertically centred in the cell
    legend_ax.legend(handles, labels, loc="center left", bbox_to_anchor=(0.0, 0.5), ncol=1, frameon=True,
                     borderaxespad=0.0, handlelength=2.6, handletextpad=0.6)
    save_show(fig, outfile)
    return fig, axes


if __name__ == "__main__":
    keys = sys.argv[1:] or list(METRICS)
    unknown = [k for k in keys if k not in METRICS]
    if unknown:
        raise SystemExit(f"Unknown metric(s) {unknown}; choose from {list(METRICS)}")
    data = load_all()
    for key in keys:
        plot_metric_comparison(data, key, outfile=os.path.join(PLOTS_DIR, f"comparison_{key}.pdf"))