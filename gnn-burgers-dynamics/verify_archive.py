"""Check recorded result tables, checkpoint hashes and regenerated data."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archived_results"
MANIFEST = json.loads((ARCHIVE / "manifest.json").read_text())


def verify_data(path, key):
    with np.load(path, allow_pickle=False) as data:
        for name, expected in MANIFEST[key].items():
            array = data[name]
            assert list(array.shape) == expected["shape"], name
            assert str(array.dtype) == expected["dtype"], name
            assert np.isfinite(array).all(), name
            digest = hashlib.sha256(array.tobytes()).hexdigest()
            assert digest == expected["sha256"], f"{key}/{name}: array differs"
    print(f"PASS: {key} arrays match the original data byte for byte.")


def verify_archive():
    summary = json.loads((ARCHIVE / "summary.json").read_text())
    rows = list(csv.DictReader((ARCHIVE / "summary_table.csv").open()))
    runs = json.loads((ARCHIVE / "training_runs.json").read_text())
    assert len(rows) == len(summary["results"]) == len(runs) == 10
    assert not summary["failures"]
    records = {r["name"]: r for r in summary["results"]}
    keys = [(r["seed"], r["count"], r["method"]) for r in runs]
    assert len(set(keys)) == 10
    for row in rows:
        record = records[row["name"]]
        for split in ("iid", "ood"):
            expected = record[split]["final_relative_l2_pct"]
            values = record[split]["per_trajectory_pct"]
            assert len(values) == 8
            np.testing.assert_allclose(float(row[f"{split}_final_rel_pct"]), expected)
            np.testing.assert_allclose(np.mean(values), expected, atol=2e-5)
            assert len(record[split]["rel_time_pct"]) == 21
        run = next(r for r in runs if (r["seed"], r["count"], r["method"])
                   == (record["seed"], record["count"], record["method"]))
        np.testing.assert_allclose(run["best_val_rollout_mse"], record["best_val_rollout_mse"])
        assert run["checkpoint"] in MANIFEST["checkpoints"]
    for row in csv.DictReader((ARCHIVE / "aggregate.csv").open()):
        values = [r["iid"]["final_relative_l2_pct"] for r in summary["results"]
                  if r["count"] == int(row["train_count"]) and r["method"] == row["method"]]
        assert len(values) == int(row["seeds"]) == 2
        np.testing.assert_allclose(np.mean(values), float(row["iid_final_mean_pct"]))
        np.testing.assert_allclose(np.std(values, ddof=1), float(row["iid_final_sample_std_pct"]))
    diagnostic = json.loads((ARCHIVE / "diagnostic_v4.json").read_text())
    assert summary["diagnostic"] == diagnostic
    for name, digest in MANIFEST["checkpoints"].items():
        assert hashlib.sha256((ROOT / "checkpoints" / name).read_bytes()).hexdigest() == digest, name
    print("PASS: ten training runs, archived final metrics, means, sample SDs, diagnostic and eleven checkpoint hashes.")


if __name__ == "__main__":
    verify_archive()
    for path, key in [
        (ROOT / "results/research_v2/data.npz", "observations"),
        (ROOT / "results/research_overnight/untouched_final_data.npz", "final_test"),
    ]:
        if path.exists():
            verify_data(path, key)
        else:
            print(f"Not generated yet: {key}")
