"""Learning curves for the fixed-size MLP."""

from thesis.monte_carlo.code.charts import setup
from matplotlib import pyplot as plt


def training_curve(output, curve, best_epoch):
    setup()
    fig, ax = plt.subplots(figsize=(7, 4.25), layout="constrained")
    for split, color in (("train", "#0a7198"), ("validation", "#b85c35")):
        ax.plot([row["epoch"] for row in curve], [row[f"{split}_rmse_bps"] for row in curve],
                color=color, label=split.capitalize())
    ax.axvline(best_epoch, linestyle="--", color="#444444", linewidth=1, label="Selected epoch")
    ax.set(xlabel="Epoch", ylabel="RMSE (bp of basket value)", yscale="log",
           title="Six-layer MLP training against Monte Carlo labels")
    ax.legend(frameon=False)
    fig.savefig(output / "mlp_training.png", dpi=160)
    plt.close(fig)
