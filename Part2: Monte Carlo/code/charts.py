"""Static plots for Monte Carlo convergence and error."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .numerics import PATH_COUNTS


def setup():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "font.size": 11, "axes.axisbelow": True,
    })


def convergence(output, test, prices, errors, reference):
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, level, name in zip(axes, (0.85, 1.00, 1.18), ("ITM", "ATM", "OTM")):
        # Select using inputs only, near a typical expiry and moneyness.
        distance = abs(test.moneyness - level) + 0.04 * abs(test.horizon - 1)
        idx = int(np.argmin(distance))
        ax.errorbar(
            PATH_COUNTS, prices[idx], yerr=1.96 * errors[idx], color="#0a7198",
            marker="o", markersize=4, capsize=3, label="MC estimate ± 1.96 SE",
        )
        ax.axhline(reference[idx], color="#b85c35", linewidth=1.5, linestyle="--", label="Independent MC reference")
        ax.set(title=f"{name}  ·  K/B = {test.moneyness[idx]:.2f}", xscale="log",
               xlabel="MC paths", xticks=PATH_COUNTS,
               xticklabels=[f"{n:,}" for n in PATH_COUNTS])
    axes[0].set_ylabel("Option price")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Monte Carlo convergence for three test contracts")
    fig.savefig(output / "mc_convergence.png", dpi=160)
    plt.close(fig)


def error_by_paths(output, metrics, test_paths):
    setup()
    fig, ax = plt.subplots(figsize=(7, 4.25), layout="constrained")
    path_counts = (*PATH_COUNTS, test_paths)
    errors = [metrics[f"mc_{count}"]["rmse_bps"] for count in PATH_COUNTS]
    ax.loglog(path_counts, [*errors, metrics["mc_test_labels"]["rmse_bps"]],
              color="#0a7198", marker="o", label="Monte Carlo")
    for method, label, color in (
        ("mlp", "MLP", "#7547a8"), ("moment_matching", "Moment matching", "#b85c35"),
    ):
        ax.axhline(metrics[method]["rmse_bps"], color=color, linestyle="--", label=label)
    ax.set(xlabel="MC paths per contract", ylabel="Test RMSE (bp of basket value)",
           title="Pricing error against the independent Monte Carlo reference")
    ax.set_xticks(path_counts, [f"{n:,}" for n in path_counts])
    ax.legend(frameon=False)
    fig.savefig(output / "test_error_by_paths.png", dpi=160)
    plt.close(fig)
