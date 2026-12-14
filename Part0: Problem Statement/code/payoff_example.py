"""Produce the worked example and payoff chart for the contract introduction."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from thesis.monte_carlo.code.pricing import basket_call_payoff


def build_payoff_example(output):
    strike = 95.0
    weights = np.array([0.6, 0.4])
    initial_prices = np.array([100.0, 80.0])
    terminal_prices = np.array([[90.0, 100.0], [105.0, 80.0], [110.0, 90.0]])
    terminal_baskets = terminal_prices @ weights
    cash_payoffs = basket_call_payoff(terminal_prices, weights, strike)

    with (output / "payoff_examples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["spot_1_at_expiry", "spot_2_at_expiry", "basket_at_expiry", "payoff"])
        for spots, basket, payoff in zip(terminal_prices, terminal_baskets, cash_payoffs):
            writer.writerow([f"{value:.2f}" for value in (*spots, basket, payoff)])

    baskets = np.linspace(80, 115, 351)
    # Once the basket is formed, its payoff is the call on that single level.
    payoff_curve = basket_call_payoff(baskets[:, None], np.ones(1), strike)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.2, "axes.axisbelow": True,
    }):
        fig, ax = plt.subplots(figsize=(7.1, 3.05), layout="constrained")
        ax.plot(baskets, payoff_curve, color="#176276", linewidth=2.4)
        ax.axvline(strike, color="#51666d", linestyle="--", linewidth=1)
        ax.scatter(terminal_baskets, cash_payoffs, color="#b65436", zorder=3)
        ax.annotate("Страйк K = 95", xy=(strike, 11), xytext=(97, 13),
                    arrowprops={"arrowstyle": "-", "color": "#51666d"}, fontsize=10)
        ax.annotate("(102; 7)", xy=(102, 7), xytext=(104, 5),
                    arrowprops={"arrowstyle": "-", "color": "#b65436"}, fontsize=10)
        ax.set(
            xlim=(80, 115), ylim=(-0.7, 21),
            xlabel=r"Стоимость корзины на экспирации $B_{T+h}$",
            ylabel=r"Выплата $H_{T+h}$",
            title=f"Выплата по basket call при K = {strike:.0f}",
        )
        ax.set_xticks(np.arange(80, 116, 5))
        fig.savefig(output / "basket_call_payoff.png", dpi=180)
        plt.close(fig)
    return float(initial_prices @ weights)


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    print(f"Basket value at valuation: {build_payoff_example(results):.2f}")
