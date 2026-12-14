"""Reproduce the five subject-disjoint UCI HAR experiments and figures."""

import argparse
import csv
import hashlib
import io
import json
import platform
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ACTIVITIES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
LABELS = np.arange(1, 7)
FEATURES_TO_PLOT = {
    "tBodyAccMag-mean()": "Accelerometer · time-domain mean",
    "fBodyAccMag-energy()": "Accelerometer · frequency-domain energy",
    "tBodyGyroMag-mean()": "Gyroscope · time-domain mean",
    "fBodyBodyGyroMag-energy()": "Gyroscope · frequency-domain energy",
}


def download_data(archive_path):
    if archive_path.is_file():
        return
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(DATA_URL, timeout=120) as response:
        archive_bytes = response.read()
    with ZipFile(io.BytesIO(archive_bytes)):
        archive_path.write_bytes(archive_bytes)


def load_data(archive):
    with ZipFile(archive) as outer:
        nested = next((name for name in outer.namelist() if name.lower().endswith(".zip")), None)
        if nested:
            return load_data(io.BytesIO(outer.read(nested)))
        feature_file = next(name for name in outer.namelist() if name.rsplit("/", 1)[-1] == "features.txt")
        prefix = feature_file.removesuffix("features.txt")
        table_names = {name.removeprefix(prefix): name for name in outer.namelist() if name.startswith(prefix)}
        names = [line.split(maxsplit=1)[1] for line in
                 outer.read(table_names["features.txt"]).decode().splitlines()]
        partitions = []
        for split in ("train", "test"):
            arrays = []
            for field, dtype in (("X", float), ("y", int), ("subject", int)):
                with outer.open(table_names[f"{split}/{field}_{split}.txt"]) as source:
                    arrays.append(np.loadtxt(source, dtype=dtype))
            partitions.append(arrays)
    return names, partitions


def check_data(names, train, test):
    for partition, expected_rows, expected_people in ((train, 7352, 21), (test, 2947, 9)):
        features, labels, subjects = partition
        if features.shape != (expected_rows, 561) or len(names) != 561:
            raise ValueError("Unexpected feature matrix shape")
        if labels.shape != (expected_rows,) or subjects.shape != (expected_rows,):
            raise ValueError("Features, labels, and subject IDs are not aligned")
        if len(np.unique(subjects)) != expected_people or not np.array_equal(np.unique(labels), LABELS):
            raise ValueError("Unexpected subject count or labels")
        if not np.isfinite(features).all():
            raise ValueError("Non-finite features found")
    if np.intersect1d(train[2], test[2]).size:
        raise ValueError("Training and test subjects overlap")


def feature_groups(names):
    sensor_columns = [(i, name) for i, name in enumerate(names) if not name.startswith("angle(")]
    accelerometer = [i for i, name in sensor_columns if "Acc" in name]
    gyroscope = [i for i, name in sensor_columns if "Gyro" in name]
    fusion = sorted(accelerometer + gyroscope)
    if len(fusion) != 554 or len(set(fusion)) != 554:
        raise ValueError("Feature groups must be disjoint and cover the 554 non-angle columns")
    return accelerometer, gyroscope, fusion


def logistic_regression():
    return LogisticRegression(alpha=1, max_iter=3000, solver="lbfgs")


def run_experiments(train, test, groups):
    accelerometer, gyroscope, fusion = groups
    configs = [
        ("E1", "Accelerometer", accelerometer,
         make_pipeline(StandardScaler(), logistic_regression())),
        ("E2", "Gyroscope", gyroscope,
         make_pipeline(StandardScaler(), logistic_regression())),
        ("E3", "Fusion", fusion,
         make_pipeline(StandardScaler(), logistic_regression())),
        ("E4", "Fusion + random forest", fusion,
         RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)),
        ("E5", "Fusion + PCA", fusion,
         make_pipeline(StandardScaler(),
                       PCA(n_components=0.95, svd_solver="full"),
                       logistic_regression())),
    ]
    x_train, y_train, _ = train
    x_test, y_test, _ = test
    results, all_predictions = {}, {}
    with threadpool_limits(limits=2):
        for key, description, columns, model in configs:
            started = perf_counter()
            model.fit(x_train[:, columns], y_train)
            prediction = model.predict(x_test[:, columns])
            elapsed = perf_counter() - started
            precision, recall, f1, support = precision_recall_fscore_support(
                y_test, prediction, labels=LABELS, average=None, zero_division=0)
            pca = model.named_steps["pca"] if key == "E5" else None
            results[key] = {
                "input": description,
                "input_dimensions": len(columns),
                "model_dimensions": int(pca.n_components_) if pca else len(columns),
                "explained_variance": float(pca.explained_variance_ratio_.sum()) if pca else None,
                "accuracy": float(accuracy_score(y_test, prediction)),
                "macro_precision": float(precision.mean()),
                "macro_recall": float(recall.mean()),
                "macro_f1": float(f1.mean()),
                "seconds": elapsed,
                "per_class": [dict(activity=activity, precision=float(prec), recall=float(rec),
                                   f1=float(score), support=int(n))
                              for activity, prec, rec, score, n in
                              zip(ACTIVITIES, precision, recall, f1, support)],
                "confusion_counts": confusion_matrix(y_test, prediction, labels=LABELS).tolist(),
            }
            all_predictions[key] = prediction
            print(f"{key}: accuracy={results[key]['accuracy']:.4f}, macro-F1={f1.mean():.4f}, {elapsed:.2f}s",
                  flush=True)
    return results, all_predictions


def make_figures(names, train, results, output):
    x_train, y_train, _ = train
    selected = x_train[:, [names.index(name) for name in FEATURES_TO_PLOT]]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, column, title in zip(axes.flat, selected.T, FEATURES_TO_PLOT.values()):
        items = ax.boxplot([column[y_train == label] for label in LABELS],
                           tick_labels=ACTIVITIES, showfliers=False, patch_artist=True)
        for box in items["boxes"]:
            box.set_facecolor("#d6e8f2")
        ax.set_title(title)
        ax.set_ylabel("Normalized value")
        ax.tick_params(axis="x", labelrotation=22, labelsize=8)
    fig.savefig(output / "feature_boxplots.png", dpi=240)
    plt.close(fig)

    correlations = np.corrcoef(selected, rowvar=False)
    fig, ax = plt.subplots(figsize=(5.8, 4.0), layout="constrained")
    image = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
    short_names = ["Acc time", "Acc frequency", "Gyro time", "Gyro frequency"]
    ax.set_xticks(range(4), short_names, rotation=22, ha="right")
    ax.set_yticks(range(4), short_names)
    for row, col in np.ndindex(correlations.shape):
        value = correlations[row, col]
        ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.65 else "black")
    fig.colorbar(image, ax=ax, label="Pearson r")
    fig.savefig(output / "feature_correlation.png", dpi=240)
    plt.close(fig)

    best_single = max(("E1", "E2"), key=lambda key: results[key]["macro_f1"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, key in zip(axes, (best_single, "E3")):
        counts = np.asarray(results[key]["confusion_counts"])
        percentages = counts / counts.sum(axis=1, keepdims=True) * 100
        image = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(f"{key} · {results[key]['input']}")
        ax.set_xticks(range(6), ACTIVITIES, rotation=32, ha="right", fontsize=8)
        ax.set_yticks(range(6), ACTIVITIES, fontsize=8)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        for row, col in np.ndindex(counts.shape):
            value = percentages[row, col]
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if value >= 55 else "#172436")
    fig.colorbar(image, ax=axes, fraction=0.04, label="Row percentage (%)")
    fig.savefig(output / "confusion_compare.png", dpi=240)
    plt.close(fig)
    return best_single, correlations.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-har.zip"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    download_data(args.archive)
    names, (train, test) = load_data(args.archive)
    check_data(names, train, test)
    groups = feature_groups(names)
    args.output.mkdir(parents=True, exist_ok=True)
    results, predictions = run_experiments(train, test, groups)
    best_single, correlation = make_figures(names, train, results, args.output)
    summary = {
        "dataset_url": DATA_URL,
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "activity_order": ACTIVITIES,
        "feature_counts": dict(zip(("accelerometer", "gyroscope", "fusion"), map(len, groups))),
        "splits": {split: {"subjects": np.unique(partition[2]).tolist(),
                           "sample_counts": [int(np.count_nonzero(partition[1] == label)) for label in LABELS]}
                   for split, partition in (("train", train), ("test", test))},
        "best_single": best_single,
        "plotted_features": list(FEATURES_TO_PLOT),
        "feature_class_medians": {
            name: [float(np.median(train[0][train[1] == label, names.index(name)])) for label in LABELS]
            for name in FEATURES_TO_PLOT
        },
        "correlation": correlation,
        "experiments": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "activity", *results])
        writer.writerows(zip(test[2], test[1], *predictions.values()))


if __name__ == "__main__":
    main()
