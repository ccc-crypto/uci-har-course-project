"""Audit held-out predictions, paired participant differences, and the training PCA spectrum."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiment import ACTIVITIES, FEATURES_TO_PLOT, check_data, download_data, feature_groups, load_data, plt


CONFIGS = ("E1", "E2", "E3", "E4", "E5")
CONTRASTS = [("E3", "E1"), ("E3", "E2"), ("E3", "E4"), ("E5", "E3")]
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 315


def measures(matrix):
    correct = np.diagonal(matrix, axis1=-2, axis2=-1)
    denominator = matrix.sum(axis=-2) + matrix.sum(axis=-1)
    per_class = np.divide(2 * correct, denominator, out=np.zeros_like(correct, dtype=float), where=denominator != 0)
    accuracy = correct.sum(axis=-1) / matrix.sum(axis=(-1, -2))
    return accuracy, per_class.mean(axis=-1), per_class


def confusion_by_subject(prediction_file, summary, official_test):
    with prediction_file.open(encoding="utf-8", newline="") as stream:
        records = np.array([[int(row[name]) for name in ("subject", "activity", *CONFIGS)]
                            for row in csv.DictReader(stream)])
    labels, subjects = records[:, 1], records[:, 0]
    if not np.array_equal(labels, official_test[1]) or not np.array_equal(subjects, official_test[2]):
        raise ValueError("Prediction order does not match the official test labels and subject IDs")
    people, person_index = np.unique(subjects, return_inverse=True)
    matrices = np.zeros((len(CONFIGS), len(people), 6, 6), dtype=np.int64)
    for i, key in enumerate(CONFIGS):
        np.add.at(matrices[i], (person_index, labels - 1, records[:, i + 2] - 1), 1)
        if not np.array_equal(matrices[i].sum(axis=0), summary["experiments"][key]["confusion_counts"]):
            raise ValueError(f"{key} predictions do not reproduce the reported confusion matrix")
    if not (matrices.sum(axis=-1) > 0).all():
        raise ValueError("An individual held-out participant has no observations for an activity")
    return people, matrices


def paired_bootstrap(matrices):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_people = matrices.shape[1]
    sampled = rng.integers(n_people, size=(BOOTSTRAP_DRAWS, n_people))
    bootstrap_matrices = np.take(matrices, sampled, axis=1).sum(axis=2)
    _, sample_f1, _ = measures(bootstrap_matrices)
    _, observed_f1, _ = measures(matrices.sum(axis=1))
    comparisons = {}
    samples = {}
    for left, right in CONTRASTS:
        i, j = CONFIGS.index(left), CONFIGS.index(right)
        draws = sample_f1[i] - sample_f1[j]
        key = f"{left}-{right}"
        samples[key] = draws
        comparisons[key] = {
            "observed": float(observed_f1[i] - observed_f1[j]),
            "interval95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return comparisons, samples


def training_diagnostics(names, train, fusion):
    x, labels, _ = train
    stats = {}
    for name in FEATURES_TO_PLOT:
        column = x[:, names.index(name)]
        stats[name] = [[float(q) for q in np.quantile(column[labels == label], [0.25, 0.5, 0.75])]
                       for label in range(1, 7)]
    with threadpool_limits(limits=2):
        spectrum = PCA(svd_solver="full").fit(StandardScaler().fit_transform(x[:, fusion])).explained_variance_ratio_
    cumulative = np.cumsum(spectrum)
    thresholds = {str(threshold): int(np.searchsorted(cumulative, threshold) + 1)
                  for threshold in (0.80, 0.90, 0.95, 0.99)}
    return stats, cumulative, thresholds


def chart_participants(path, people, per_person_f1):
    x = np.arange(len(people))
    fig, ax = plt.subplots(figsize=(8.6, 3.3), layout="constrained")
    base, fused = per_person_f1[0] * 100, per_person_f1[2] * 100
    ax.vlines(x, np.minimum(base, fused), np.maximum(base, fused), color="#a8b4bf", linewidth=1.3)
    ax.scatter(x, base, color="#6d7a86", marker="s", s=42, label="E1 · accelerometer")
    ax.scatter(x, fused, color="#125b81", s=58, label="E3 · fusion")
    ax.set_xticks(x, people)
    ax.set_xlabel("Held-out subject ID")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(min(76, float(base.min()) - 2, float(fused.min()) - 2), 103)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def chart_pca(path, cumulative, thresholds):
    fig, ax = plt.subplots(figsize=(8.6, 3.4), layout="constrained")
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative * 100, color="#125b81", linewidth=2)
    ax.axhline(95, color="#6d7a86", linewidth=0.8, linestyle="--")
    count = thresholds["0.95"]
    ax.scatter(count, cumulative[count - 1] * 100, color="#125b81", s=45)
    ax.annotate(f"{count} components · {cumulative[count - 1] * 100:.2f}%", xy=(count, cumulative[count - 1] * 100),
                xytext=(count + 42, 81), arrowprops={"arrowstyle": "-", "color": "#6d7a86"})
    ax.set_xlabel("Retained components")
    ax.set_ylabel("Cumulative variance (%)")
    ax.set_xlim(0, len(cumulative))
    ax.set_ylim(0, 103)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def chart_bootstrap(path, samples, observed):
    key = "E3-E1"
    point = observed[key]["observed"] * 100
    low, high = np.array(observed[key]["interval95"]) * 100
    fig, ax = plt.subplots(figsize=(8.6, 3.2), layout="constrained")
    ax.hist(samples[key] * 100, bins=35, color="#c9ddea", edgecolor="white")
    ax.axvline(point, color="#125b81", linewidth=2, label=f"Observed: {point:+.2f} pp")
    ax.axvline(low, color="#6d7a86", linestyle="--", label=f"95% interval: {low:+.2f} to {high:+.2f} pp")
    ax.axvline(high, color="#6d7a86", linestyle="--")
    ax.set_xlabel("Fused minus accelerometer-only macro F1 (percentage points)")
    ax.set_ylabel("Bootstrap draws")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--archive", type=Path, default=Path("data/uci-har.zip"))
    args = parser.parse_args()
    download_data(args.archive)
    names, (train, test) = load_data(args.archive)
    check_data(names, train, test)
    _, _, fusion = feature_groups(names)
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    people, matrices = confusion_by_subject(args.results / "predictions.csv", summary, test)
    accuracy, per_person_f1, _ = measures(matrices)
    comparisons, samples = paired_bootstrap(matrices)
    stats, cumulative, thresholds = training_diagnostics(names, train, fusion)
    if thresholds["0.95"] != summary["experiments"]["E5"]["model_dimensions"]:
        raise ValueError("The training spectrum disagrees with the original PCA fit")
    pooled = matrices.sum(axis=1)
    errors = {}
    for key, matrix in zip(CONFIGS, pooled):
        errors[key] = {
            "movement_within": int(matrix[:3, :3].sum() - np.trace(matrix[:3, :3])),
            "posture_within": int(matrix[3:, 3:].sum() - np.trace(matrix[3:, 3:])),
            "between": int(matrix[:3, 3:].sum() + matrix[3:, :3].sum()),
        }
    output = {
        "activities": ACTIVITIES,
        "participants": [
            {"id": int(person), "n": int(matrices[0, j].sum()),
             "scores": {key: {"accuracy": float(accuracy[i, j]), "macro_f1": float(per_person_f1[i, j])}
                        for i, key in enumerate(CONFIGS)}}
            for j, person in enumerate(people)
        ],
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "paired_contrasts": comparisons,
        "error_groups": errors,
        "feature_quartiles": stats,
        "pca_threshold_components": thresholds,
        "pca_cumulative_at": {str(k): float(cumulative[k - 1]) for k in (20, 50, 100, 150, 200, 554)},
    }
    (args.results / "expanded_analysis.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    chart_participants(args.results / "subject_paired.png", people, per_person_f1)
    chart_pca(args.results / "pca_variance.png", cumulative, thresholds)
    chart_bootstrap(args.results / "fusion_bootstrap.png", samples, comparisons)
    print(f"Reconciled {len(people)} participants and all five confusion matrices; {BOOTSTRAP_DRAWS:,} paired draws.")


if __name__ == "__main__":
    main()
