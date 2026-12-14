"""Plots of correlation and pricing errors for the synthetic pilot."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

METHOD_LABELS = {
    "pearson": ("Pearson", "#006da3", "o"),
    "shrink_05": ("5% toward zero", "#b35332", "s"),
    "pooled": ("One common correlation", "#5a4789", "^"),
}
REGIME_LABELS = {
    "equicorrelation": "Equal true pairwise correlations",
    "two_blocks": "Two groups with different correlations",
}


def draw(summary, output, *, windows, regimes, methods):
    metrics = (
        ("corr_rmse", "Correlation RMSE", "Estimating correlations from past returns", "correlation_error.png"),
        ("pricing_mae_bps", "Price MAE (bp of basket value)", "Pricing error due to correlation estimation", "pricing_error.png"),
    )
    for key, ylabel, title, filename in metrics:
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), layout="constrained", sharey=True)
        for ax, regime in zip(axes, regimes):
            for method in methods:
                rows = [row for row in summary if row["regime"] == regime and row["method"] == method]
                label, color, marker = METHOD_LABELS[method]
                ax.plot(windows, [row[key] for row in rows], color=color, marker=marker, label=label)
            ax.set(title=REGIME_LABELS[regime], xlabel="Daily returns in the historical window", xscale="log")
            ax.set_xticks(windows, [str(window) for window in windows])
            ax.tick_params(axis="x", which="minor", bottom=False)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylim(0, max(row[key] for row in summary) * 1.15)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(frameon=False, fontsize=9)
        fig.suptitle(title)
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
