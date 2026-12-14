"""Refresh the compact results and figures used by the LaTeX reports."""

import csv
import json
from pathlib import Path
from shutil import copy2

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from thesis.problem_statement.code.payoff_example import build_payoff_example

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
MLP_RUN = RUNS / "basket_mlp/results"
CORRELATION_RUN = RUNS / "correlation_history"
HYBRID_RUN = RUNS / "moment_feature_ablation/sobol_seed_6194"


def snapshot(source, section, names):
    output = ROOT / "thesis" / section / "results"
    for name in names.split():
        copy2(source / name, output / name)
    return output


def csv_rows(path):
    with path.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_rows(path, scores, methods, fields=("mae_bps", "rmse_bps")):
    with path.open("w", encoding="utf-8") as file:
        file.write(chr(92) + "def" + chr(92) + "reportrows{%\n")
        for method, label in methods:
            values = [f"{float(scores[method][field]):.2f}".replace(".", ",") for field in fields]
            file.write(" & ".join((label, *values)) + " " + chr(92) * 2 + "\n")
        file.write("}\n")


def lines(path):
    with path.open(encoding="utf-8") as source:
        yield from map(json.loads, source)


def plots():
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.grid": True, "grid.alpha": 0.18, "axes.axisbelow": True,
    })


def dataset_assets():
    output = ROOT / "thesis/dataset_generation/results"
    data = RUNS / "basket_mlp/data"
    report_rows = []
    for split, directory in (
        ("train", data / "train"), ("validation", data / "validation"),
        ("test", data / "test"), ("fresh_test", RUNS / "moment_feature_ablation/test"),
    ):
        config = json.loads((directory / "manifest.json").read_text())["config"]
        labels = list(lines(directory / "labels.jsonl"))
        report_rows.append({
            "split": split, "cases": config["cases"], "seed": config["seed"],
            "history_steps": config["history_steps"], "mc_paths": config["mc_paths"],
            "zero_positive_payoff_cases": sum(row["positive_payoff_count"] == 0 for row in labels),
        })
    write_csv(output / "generation_summary.csv", report_rows)
    train = data / "train"
    history = next(lines(train / "history.jsonl"))
    stocks = np.array(history["spots"])
    features = list(lines(train / "features.jsonl"))
    label = list(lines(train / "labels.jsonl"))
    basket = np.array([row["basket_spot_t"] for row in features])
    strike = np.array([row["strike"] for row in features])
    price = np.array([row["price"] for row in label])

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), layout="constrained")
    axes[0].plot(history["offsets_in_steps"], 100 * stocks / stocks[-1])
    axes[0].set(title="One six-asset history", xlabel="Days to valuation", ylabel="Index (day 0 = 100)")
    axes[1].hist(strike / basket, bins=24, color="#16799b")
    axes[1].set(title="Train moneyness", xlabel="Strike / basket spot", ylabel="Contracts")
    axes[2].hist(100 * price / basket, bins=28, color="#b76442")
    axes[2].set(title="Train MC labels", xlabel="Price / basket spot (%)", ylabel="Contracts")
    fig.savefig(output / "dataset_pilot.png", dpi=180)
    plt.close(fig)


def moment_assets():
    output = ROOT / "thesis/moment_matching/results"
    rows = csv_rows(HYBRID_RUN / "test_predictions.csv")
    strike = np.array([float(row["strike_over_basket"]) for row in rows])
    basket = np.array([float(row["basket_spot_t"]) for row in rows])
    reference = np.array([float(row["reference_price"]) for row in rows])
    methods = {"moment_matching_2": "Two moments", "moment_matching_3": "Three moments"}
    groups = [
        ("OTM", (strike > 1.05)), ("ATM", (strike >= 0.95) & (strike <= 1.05)), ("ITM", (strike < 0.95)),
    ]
    segment_scores = []
    fig, ax = plt.subplots(figsize=(7.3, 3.0), layout="constrained")
    x = np.arange(len(groups))
    for i, (method, label) in enumerate(methods.items()):
        values = np.array([float(row[method]) for row in rows])
        error = 10_000 * abs(values - reference) / basket
        heights = []
        for group, mask in groups:
            value = error[mask].mean()
            heights.append(value)
            segment_scores.append({
                "method": method, "group": group, "contracts": int(mask.sum()), "mae_bps": value,
            })
        bars = ax.bar(x + (i - 0.5) * 0.34, heights, 0.32, label=label, color=("#195d7c", "#bb6445")[i])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    ax.set_xticks(x, [name for name, _ in groups])
    ax.set(ylabel="Mean absolute error (bp)", title="Analytical approximations on the 1,800-contract holdout")
    ax.set_ylim(0, 1.22 * max(row["mae_bps"] for row in segment_scores))
    ax.legend(frameon=False)
    fig.savefig(output / "formula_comparison.png", dpi=180)
    plt.close(fig)
    write_csv(output / "errors_by_moneyness.csv", segment_scores)
    scores = [row for row in csv_rows(HYBRID_RUN / "scores.csv") if row["method"] in methods]
    write_csv(output / "scores.csv", scores)
    score_rows(output / "scores_rows.tex", {row["method"]: row for row in scores}, (
        ("moment_matching_2", "Два момента"), ("moment_matching_3", "Три момента"),
    ), fields=("mae_bps", "rmse_bps", "p95_abs_bps"))


def mlp_assets(output):
    rows = csv_rows(HYBRID_RUN / "test_predictions.csv")
    basket = np.array([float(row["basket_spot_t"]) for row in rows])
    reference = 100 * np.array([float(row["reference_price"]) for row in rows]) / basket
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.3, 3.1), layout="constrained")
    scale = np.linspace(0, reference.max(), 100)
    for ax, name, label in zip(axes, ("original_mlp", "direct_mlp"), ("Original MLP", "MLP with moment features")):
        prediction = 100 * np.array([float(row[name]) for row in rows]) / basket
        ax.scatter(reference, prediction, color="#25789a", s=6, alpha=0.45, linewidths=0)
        ax.plot(scale, scale, "--", color="#8f482e", linewidth=1)
        ax.set(title=label, xlabel="RQMC reference price (% of basket)")
    axes[0].set_ylabel("MLP price (% of basket)")
    fig.savefig(output / "mlp_holdout.png", dpi=180)
    plt.close(fig)
    write_csv(output / "holdout_scores.csv", [
        row for row in csv_rows(HYBRID_RUN / "scores.csv") if row["method"] in {"original_mlp", "direct_mlp"}
    ])


    scores = {row["method"]: row for row in csv_rows(HYBRID_RUN / "scores.csv")}
    score_rows(output / "holdout_rows.tex", scores, (
        ("original_mlp", "Исходная MLP"), ("moment_matching_2", "Moment matching, два момента"),
        ("direct_mlp", "Прямая MLP, признаки до 4-го момента"),
        ("moment_matching_3", "Moment matching, три момента"),
    ))

    methods = (
        ("moment_matching_3", "Формула MM3"),
        ("direct_mlp", "Прямая MLP, 7 исходных признаков"),
        ("direct_mlp_mm2", "Прямая MLP с ценой MM2"),
        ("direct_mlp_mm3", "Прямая MLP с ценой MM3"),
        ("direct_mlp_mm2_mm3", "Прямая MLP с обеими ценами"),
        ("mm3_plus_mlp", "MM3 с MLP-поправкой"),
    )
    seed_scores = [
        json.loads((RUNS / f"moment_feature_ablation/sobol_seed_{seed}/summary.json").read_text())["metrics"]
        for seed in (6194, 14417, 8423)
    ]
    rows = []
    for method, _ in methods:
        mae = [score[method]["mae_bps"] for score in seed_scores]
        rmse = [score[method]["rmse_bps"] for score in seed_scores]
        rows.append({
            "method": method, "mae_bps": np.median(mae), "rmse_bps": np.median(rmse),
            "min_mae_bps": min(mae), "max_mae_bps": max(mae),
        })
    write_csv(output / "price_feature_scores.csv", rows)
    score_rows(output / "price_feature_rows.tex", {row["method"]: row for row in rows}, methods)


def reference_noise(output):
    run = RUNS / "moment_feature_ablation"
    labels = run / "refs_rqmc"
    rows = []
    for split in ("train", "validation", "test"):
        data = run / "test" if split == "test" else RUNS / "basket_mlp/data" / split
        features = list(lines(data / "features.jsonl"))
        basket = np.array([row["basket_spot_t"] for row in features])
        ids = np.array([row["case_id"] for row in features])
        with np.load(labels / f"{split}.npz", allow_pickle=False) as primary:
            np.testing.assert_array_equal(primary["case_ids"], ids)
            se = 10000 * primary["standard_error"] / basket
            row = {
                "split": split, "contracts": len(ids),
                "scrambles": primary["repeats"].item(), "points_per_scramble": 2**primary["power"].item(),
                "median_se_bps": np.median(se), "rms_se_bps": np.sqrt(np.mean(se**2)),
                "p95_se_bps": np.quantile(se, 0.95), "repeat_rmse_bps": None,
                "expected_repeat_rmse_bps": None,
            }
            if split == "test":
                with np.load(labels / "test_repeat.npz", allow_pickle=False) as repeat:
                    np.testing.assert_array_equal(repeat["case_ids"], ids)
                    assert repeat["feature_digest"].item() == primary["feature_digest"].item()
                    assert repeat["seed"].item() != primary["seed"].item()
                    delta = 10000 * (primary["price"] - repeat["price"]) / basket
                    repeat_se = 10000 * repeat["standard_error"] / basket
                    row["repeat_rmse_bps"] = np.sqrt(np.mean(delta**2))
                    row["expected_repeat_rmse_bps"] = np.sqrt(np.mean(se**2 + repeat_se**2))
        rows.append(row)
    write_csv(output / "reference_noise.csv", rows)


def hybrid_assets(output):
    reference_noise(output)
    seed_rows = []
    for seed in (6194, 14417, 8423):
        summary = json.loads((RUNS / f"moment_feature_ablation/sobol_seed_{seed}/summary.json").read_text())
        for method, raw in summary["raw_mlp_metrics"].items():
            bounded = summary["metrics"][method]
            seed_rows.append({
                "seed": seed, "method": method, "mae_bps": bounded["mae_bps"],
                "rmse_bps": bounded["rmse_bps"], "raw_mae_bps": raw["mae_bps"],
                "raw_rmse_bps": raw["rmse_bps"], "raw_bound_violations": summary["raw_bound_violations"][method],
            })
    write_csv(output / "seed_sensitivity.csv", seed_rows)

    methods = {
        "moment_matching_2": "MM2", "direct_mlp": "Direct MLP", "moment_matching_3": "MM3",
        "mm2_plus_mlp": "MM2 + MLP", "mm3_plus_mlp": "MM3 + MLP",
    }
    rows = {row["method"]: row for row in csv_rows(HYBRID_RUN / "scores.csv")}
    score_rows(output / "scores_rows.tex", rows, (
        ("moment_matching_2", "Moment matching, два момента"),
        ("direct_mlp", "Прямая MLP, признаки до 4-го момента"),
        ("moment_matching_3", "Moment matching, три момента"),
        ("mm2_plus_mlp", "MM2 + MLP"), ("mm3_plus_mlp", "MM3 + MLP"),
    ))
    curve = csv_rows(HYBRID_RUN / "validation_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.65, 3.35), layout="constrained")
    x = np.arange(len(methods))
    for i, (label, metric) in enumerate((("MAE", "mae_bps"), ("RMSE", "rmse_bps"))):
        values = [float(rows[method][metric]) for method in methods]
        axes[0].scatter(values, x + (i - 0.5) * 0.22, marker=("o", "D")[i],
                        color=("#137499", "#b45e3e")[i], label=label)
    axes[0].set_yticks(x, list(methods.values()))
    axes[0].invert_yaxis()
    axes[0].set(xscale="log", title="Fresh test", xlabel="Pricing error (bp)")
    axes[0].legend(frameon=False, loc="lower right")
    for anchor, color, label in (
        ("direct_mlp", "#46618b", "Direct MLP"), ("mm2_plus_mlp", "#137499", "MM2 + MLP"),
        ("mm3_plus_mlp", "#b45e3e", "MM3 + MLP"),
    ):
        selected = [row for row in curve if row["method"] == anchor]
        axes[1].plot([int(row["epoch"]) for row in selected],
                     [float(row["validation_rmse_bps"]) for row in selected], label=label, color=color)
    axes[1].set(yscale="log", title="Validation", xlabel="Epoch", ylabel="RMSE (bp)")
    axes[1].legend(frameon=False)
    fig.savefig(output / "hybrid_comparison.png", dpi=180)
    plt.close(fig)


def main():
    build_payoff_example(ROOT / "thesis/problem_statement/results")
    plots()
    dataset_assets()
    mc = snapshot(MLP_RUN, "monte_carlo", "mc_convergence.csv mc_convergence.png test_error_by_paths.png")
    mc_scores = [row for row in csv_rows(MLP_RUN / "scores.csv") if row["method"].startswith("mc_")]
    write_csv(mc / "scores.csv", mc_scores)
    score_rows(mc / "scores_rows.tex", {row["method"]: row for row in mc_scores}, (
        ("mc_128", "128"), ("mc_512", "512"), ("mc_2048", "2" + chr(92) + ",048"),
        ("mc_8192", "8" + chr(92) + ",192"), ("mc_32768", "32" + chr(92) + ",768"),
        ("mc_test_labels", "131" + chr(92) + ",072"),
    ))
    snapshot(CORRELATION_RUN, "correlation_estimation", "manifest.json summary.csv case_metrics.csv correlation_error.png pricing_error.png")
    moment_assets()
    mlp_assets(snapshot(MLP_RUN, "mlp", "learning_curve.csv mlp_training.png scores.csv summary.json model.joblib"))
    hybrid_assets(snapshot(HYBRID_RUN, "hybrids", "models.joblib summary.json scores.csv test_predictions.csv validation_curve.csv paired_mae_gains.csv"))


if __name__ == "__main__":
    main()
