"""Run NACRE on the fixed splits and anomaly queries used in the paper."""

from functools import cache
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.frozen import FrozenEstimator
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

from .model import NACRE
from .optimizer import tangent_residual

DATA = Path(__file__).resolve().parent.parent / "data"
DETECTORS = ("LOF", "IForest", "OCSVM")
SEEDS = (42, 43, 44, 45, 46)
METRICS = ("density", "distance", "rms", "validity", "normality")
QUALITY = tuple(metric for metric in METRICS if metric != "validity")
QUERY_KEYS = ["dataset", "detector", "query_cleaned_row"]
RUN_KEYS = [*QUERY_KEYS, "seed"]
COUNTS = ["n_requested", "n_returned", "n_valid"]
OUTPUT_COLUMNS = ["dataset", "detector", "seed", "query_cleaned_row", *COUNTS, *METRICS]
N_REQUESTED = 5


class FixedDetector(FrozenEstimator):
    """Keep the explained detector fixed while fitting the NACRE generator."""

    def fit(self, X, y=None, **kwargs):
        return self


@cache
def dataset_manifest():
    entries = json.loads((DATA / "manifest.json").read_text())["datasets"]
    return {entry["dataset"]: entry for entry in entries}


def check_data(names):
    for name in names:
        entry = dataset_manifest()[name]
        path = DATA / entry["file"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"Dataset checksum mismatch for {path.name}")


@cache
def saved_protocol():
    splits = pd.read_csv(DATA / "splits.csv").groupby("dataset")
    queries = pd.read_csv(DATA / "queries.csv", float_precision="round_trip").groupby(
        ["dataset", "detector"]
    )
    return splits, queries


def explained_detector(name):
    if name == "LOF":
        return LocalOutlierFactor(n_neighbors=20, contamination=.05, novelty=True, n_jobs=1)
    if name == "IForest":
        return IsolationForest(n_estimators=100, contamination=.05, random_state=42, n_jobs=1)
    if name == "OCSVM":
        return OneClassSVM(kernel="rbf", gamma="scale", nu=.05)
    raise ValueError(f"Unknown detector {name}")


def held_out_detector(explained):
    if explained == "IForest":
        return OneClassSVM(nu=.05, kernel="rbf", gamma="scale")
    return IsolationForest(n_estimators=200, contamination=.05, random_state=1701, n_jobs=1)


def run_task(task):
    dataset, detector_name, seed = task
    with threadpool_limits(limits=1):
        return _run_task(dataset, detector_name, seed)


def _run_task(dataset, detector_name, seed):
    entry = dataset_manifest()[dataset]
    with np.load(DATA / entry["file"], allow_pickle=False) as arrays:
        X, y = arrays["X"], arrays["y"]
    splits, queries = saved_protocol()
    split = splits.get_group(dataset)
    fit = split.loc[split.split.eq("fit"), "query_cleaned_row"].to_numpy()
    held = split.loc[split.split.eq("eval"), "query_cleaned_row"].to_numpy()
    selection = queries.get_group((dataset, detector_name)).sort_values("rank")

    scaler = StandardScaler().fit(X[fit])
    normal_fit = scaler.transform(X[fit])
    normal_eval = scaler.transform(X[held])
    detector = explained_detector(detector_name).fit(normal_fit)

    query_ids = selection.query_cleaned_row.to_numpy()
    query_points = scaler.transform(X[query_ids])
    if not np.all(detector.predict(query_points) == -1):
        raise ValueError(f"Stored queries are no longer flagged in {dataset}/{detector_name}")
    np.testing.assert_allclose(
        detector.decision_function(query_points), selection.score, rtol=1e-9, atol=1e-12,
        err_msg=f"Stored query scores differ in {dataset}/{detector_name}",
    )

    model = NACRE(
        detector=FixedDetector(detector), random_state=seed, n_neighbors_manifold=40,
        local_tangent_dim=3, lambda_proximity=.1, lambda_density=2., lambda_manifold=.5,
    ).fit(X[fit], y_train=y[fit])
    np.testing.assert_array_equal(model.scaler_.mean_, scaler.mean_)
    np.testing.assert_array_equal(model.scaler_.scale_, scaler.scale_)

    density = LocalOutlierFactor(n_neighbors=10, novelty=True, n_jobs=1).fit(normal_fit)
    local_pca = NearestNeighbors(n_neighbors=min(20, len(normal_eval)), n_jobs=1).fit(normal_eval)
    evaluator = held_out_detector(detector_name).fit(normal_eval)
    centroids = np.array([normal_fit[y[fit] == label].mean(0) for label in np.unique(y[fit])])

    records = []
    for query_id in query_ids:
        np.random.seed(seed)
        random.seed(seed)
        query = X[query_id:query_id + 1]
        generated = model.generate(query, n_counterfactuals=N_REQUESTED).counterfactuals
        candidates = np.asarray(generated, dtype=float).reshape(-1, X.shape[1])
        if not np.isfinite(candidates).all():
            raise ValueError(f"Nonfinite counterfactual in {dataset}/{detector_name}")
        metrics = dict.fromkeys(QUALITY, np.nan)
        n_valid = 0
        if len(candidates):
            _, first = np.unique(np.round(scaler.transform(candidates), 10), axis=0, return_index=True)
            candidates = candidates[np.sort(first)][:N_REQUESTED]
            scaled = scaler.transform(candidates)
            valid = detector.predict(scaled) == 1
            n_valid = int(valid.sum())
            if n_valid:
                standardized_query = scaler.transform(query)
                centroid = centroids[np.argmin(np.linalg.norm(centroids - standardized_query, axis=1))]
                values = {
                    "density": -density.score_samples(scaled),
                    "distance": np.linalg.norm(scaled - centroid, axis=1),
                    "rms": np.sqrt(tangent_residual(scaled, normal_eval, local_pca, 3)),
                    "normality": (evaluator.predict(scaled) == 1).astype(float),
                }
                metrics = {metric: float(score[valid].mean()) for metric, score in values.items()}
        records.append({
            "dataset": dataset,
            "detector": detector_name,
            "seed": seed,
            "query_cleaned_row": int(query_id),
            "n_requested": N_REQUESTED,
            "n_returned": len(candidates),
            "n_valid": n_valid,
            "validity": n_valid / N_REQUESTED,
            **metrics,
        })
    return records


def summarize(runs):
    queries = runs.groupby(QUERY_KEYS, sort=False)[list(METRICS)].mean()
    rows = []
    for dataset, scores in queries.groupby(level="dataset", sort=False):
        for metric in METRICS:
            values = scores[metric]
            rows.append({
                "dataset": dataset, "metric": metric,
                "mean": values.mean(), "sd": values.std(),
                "n_defined": values.count(), "n_total": len(values),
            })
    summary = pd.DataFrame(rows)
    overall = []
    for metric in METRICS:
        values = summary.loc[summary.metric.eq(metric), "mean"]
        overall.append({
            "dataset": "Overall", "metric": metric,
            "mean": values.mean(), "sd": values.std(),
            "n_defined": values.count(), "n_total": len(values),
        })
    return pd.concat([summary, pd.DataFrame(overall)], ignore_index=True)
