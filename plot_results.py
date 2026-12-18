"""
Results of one dataset in a four-panel figure per DATASET:
    - VFE gap per training point (F(K) - L(K~)) / n in nats against the rank          (top left)
    - relative trace-norm error |tr(K) - tr(K~)| / tr(K) against the rank             (top right)
    - prediction error against the rank, full GP dotted (bottom left): RMSE (Abalone), MAE in kcal/mol (QM7),
      SMSE (KIN40K), MAE in eV (QM9), set in plot_utils.DATASETS
    - VFE gap against the number of kernel columns evaluated during the selection     (bottom right):
      one column per pivot for Greedy and RPCholesky, s columns per pivot for Delta-VFE

Usage: python plot_results.py [DATASET ...]
       Without arguments a figure is made for every dataset with results (Abalone, QM7, KIN40K, QM9).
Output: Plots/<dataset>_results.pdf
"""
import os
import sys

from matplotlib import gridspec
import matplotlib.pyplot as plt

from plot_utils import (DATASETS, METHODS, FIGSIZE_TWO_ROWS, GRID_TWO_ROWS, METHOD_LABELS, PLOTS_DIR, baseline_value,
                        datasets_from_argv, error_metric, load_results, plot_metric, plot_metric_vs_cost, save_show,
                        shared_legend)

VFE_METRIC = "VFEGapPerPoint"     # alternatives: "VFEGap", "VFEGapRel" (relative to |F(K)|)
TRACE_METRIC = "TraceErrRel"
COST_METRIC = VFE_METRIC          # metric shown against the number of kernel columns (bottom right)
ADD_KERNEL_COLUMNS = True         # add missing kernel-column counts to Delta-VFE result files before plotting
                                  # (add_kernel_columns.py; repeats only the pivot selection, can take minutes)
SHOW_FULL_GP = False              # True: draw the full-GP prediction error as a dotted line in the error panel
SHOW_EXHAUSTIVE = True            # add the exhaustive Delta-VFE reference where its results exist (run_exhaustive.py)


def plot_methods():
    """Methods to load and plot (read at call time, so SHOW_EXHAUSTIVE can also be set from another script)."""
    return METHODS + (["Exhaustive"] if SHOW_EXHAUSTIVE else [])


def load_with_kernel_columns(dataset):
    """
    load_results, and if the plotted Delta-VFE results have no KernelColumns yet (files written before the column
    was recorded), add it with add_kernel_columns for those s and load again.
    """
    df, base = load_results(dataset, methods=plot_methods())
    dvfe = df[df["Method"] == "DeltaVFE"]
    if ADD_KERNEL_COLUMNS and not dvfe.empty and dvfe["KernelColumns"].isna().any():
        from add_kernel_columns import add_kernel_columns
        s_missing = sorted(set(dvfe.loc[dvfe["KernelColumns"].isna(), "s"].dropna().astype(int)))
        print(f"{dataset}: adding kernel-column counts for s={s_missing} ...")
        add_kernel_columns(dataset, s=s_missing)
        df, base = load_results(dataset, methods=plot_methods())
    return df, base


def plot_results(df, base, dataset, outfile=None):
    """
    :param df: results of one dataset from plot_utils.load_results.
    :param base: full-GP baseline row from plot_utils.load_results.
    :param dataset: dataset name.
    :param outfile: file name of the figure.
    """
    err = error_metric(df, dataset)
    fig = plt.figure(figsize=FIGSIZE_TWO_ROWS)
    gs = gridspec.GridSpec(3, 2, **GRID_TWO_ROWS)
    ax_vfe, ax_trace = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_err, ax_cost = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    methods = [mth for mth in plot_methods() if (df["Method"] == mth).any()]
    plot_metric(ax_vfe, df, VFE_METRIC, dataset, methods=methods)
    plot_metric(ax_trace, df, TRACE_METRIC, dataset, methods=methods)
    plot_metric(ax_err, df, err, dataset, methods=methods,
                baseline=baseline_value(base, err) if SHOW_FULL_GP else None)
    plot_metric_vs_cost(ax_cost, df, COST_METRIC, dataset, methods=methods)
    axes = [ax_vfe, ax_trace, ax_err, ax_cost]
    # batch factor of Delta-VFE in its legend entry (no figure title)
    s_used = sorted(set(df.loc[df["Method"] == "DeltaVFE", "s"].dropna().astype(int)))
    if s_used:
        dvfe = METHOD_LABELS["DeltaVFE"]
        new = dvfe + " (" + ", ".join(f"$s={v}$" for v in s_used) + ")"
        for ax in axes:
            for h, label in zip(*ax.get_legend_handles_labels()):
                if label == dvfe:
                    h.set_label(new)
    shared_legend(fig.add_subplot(gs[2, :]), axes, ncol=5)
    save_show(fig, outfile)
    return fig, axes


if __name__ == "__main__":
    for dataset in datasets_from_argv(sys.argv[1:], default=list(DATASETS)):
        try:
            df, base = load_with_kernel_columns(dataset)
        except FileNotFoundError as e:
            print(f"Skipping {dataset}: {e}")
            continue
        plot_results(df, base, dataset, outfile=os.path.join(PLOTS_DIR, f"{dataset.lower()}_results.pdf"))