"""Reproduce the NACRE results on the paper's 20-dataset benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from nacre.experiment import (
    COUNTS, DETECTORS, METRICS, OUTPUT_COLUMNS, RUN_KEYS, SEEDS,
    check_data, dataset_manifest, run_task, saved_protocol, summarize,
)

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(dataset_manifest()))
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--check-reference", action="store_true",
        help="compare completed query scores with the reference results",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for name in ("datasets", "detectors", "seeds"):
        selected = getattr(args, name)
        if selected and len(selected) != len(set(selected)):
            parser.error(f"--{name} contains repeated values")
    return args


def check_coverage(frame, tasks):
    _, queries = saved_protocol()
    expected = {
        (dataset, detector, query_id, seed)
        for dataset, detector, seed in tasks
        for query_id in queries.get_group((dataset, detector)).query_cleaned_row
    }
    actual = set(frame[RUN_KEYS].itertuples(index=False, name=None))
    if actual != expected or len(actual) != len(frame):
        raise RuntimeError("The result does not contain exactly the requested query runs")


def compare_reference(frame):
    reference = pd.read_csv(ROOT / "reference/query_metrics.csv", float_precision="round_trip")
    actual = frame.set_index(RUN_KEYS)
    expected = reference.set_index(RUN_KEYS).loc[actual.index]
    np.testing.assert_array_equal(actual[COUNTS].to_numpy(), expected[COUNTS].to_numpy())
    for metric in METRICS:
        np.testing.assert_allclose(
            actual[metric], expected[metric], rtol=1e-7, atol=1e-8, equal_nan=True,
            err_msg=f"Reference mismatch for {metric}",
        )
    print(f"Reference check passed for {len(actual)} query runs.")


def main():
    args = parse_args()
    datasets = args.datasets or tuple(dataset_manifest())
    tasks = list(product(datasets, args.detectors or DETECTORS, args.seeds or SEEDS))
    args.output.mkdir(parents=True, exist_ok=True)
    products = ("query_metrics.csv", "summary.csv")
    if any((args.output / name).exists() for name in products):
        raise FileExistsError(f"Choose an output directory without existing results: {args.output}")
    check_data(datasets)

    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, rows in enumerate(pool.map(run_task, tasks), start=1):
            records.extend(rows)
            if index % 10 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} tasks complete", flush=True)

    frame = pd.DataFrame.from_records(records, columns=OUTPUT_COLUMNS)
    check_coverage(frame, tasks)
    frame.to_csv(args.output / products[0], index=False)
    summary = summarize(frame)
    summary.to_csv(args.output / products[1], index=False)
    print(summary[summary.dataset.eq("Overall")].to_string(index=False))
    if args.check_reference:
        compare_reference(frame)


if __name__ == "__main__":
    main()
