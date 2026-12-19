"""Evaluate saved models without retraining, using the original experiment code."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from verify_archive import verify_archive, verify_data

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="Evaluate all ten models on all final trajectories (slow on CPU).")
    parser.add_argument("--diagnostic", action="store_true",
                        help="Also replay the fixed-model RK4 substep study (slow on CPU).")
    parser.add_argument("--tolerance", type=float, default=0.5,
                        help="Absolute replay tolerance in percentage points (default: 0.5).")
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("--tolerance must be nonnegative")

    verify_archive()
    verify_data(ROOT / "results/research_v2/data.npz", "observations")

    import burgers_overnight as experiment

    archive = json.loads((ROOT / "archived_results/summary.json").read_text())
    checkpoints = ROOT / "checkpoints"
    model = experiment.DynamicsGNN().to(experiment.DEVICE)

    def load(name):
        model.load_state_dict(torch.load(checkpoints / name,
                                        map_location=experiment.DEVICE, weights_only=True))
        model.eval()

    # Check compatibility of every saved state dict and a finite forward pass.
    with torch.no_grad():
        for path in sorted(checkpoints.glob("*.pt")):
            load(path.name)
            prediction = model(experiment.old_test[0:1, 0])
            assert prediction.shape == (1, 2, 64, 64)
            assert torch.isfinite(prediction).all(), path.name
    print("PASS: all eleven checkpoint state dicts load and produce finite 64x64 outputs.")

    iid, ood = experiment.generate_final_reference()
    verify_data(ROOT / "results/research_overnight/untouched_final_data.npz", "final_test")
    splits = {"iid": experiment.as_tensor(iid), "ood": experiment.as_tensor(ood)}

    # By default replay one complete IID/OOD trajectory from the first Euler model.
    records = archive["results"] if args.all else [
        next(r for r in archive["results"]
             if r["seed"] == 20261124 and r["count"] == 24 and r["method"] == "euler")
    ]
    for record in records:
        name = f"s{record['seed']}_n{record['count']}_{record['method']}.pt"
        load(name)
        for split, data in splits.items():
            subset = data if args.all else data[:1]
            metrics, _ = experiment.evaluate(model, subset, record["method"],
                                             experiment.FINAL_EVALUATION_SUBSTEPS)
            observed = metrics["final_relative_l2_pct"]
            expected = (record[split]["final_relative_l2_pct"] if args.all else
                        record[split]["per_trajectory_pct"][0])
            print(f"{name} {split}: replay {observed:.4f}%, archived {expected:.4f}%", flush=True)
            # Allow small platform-dependent floating-point differences.
            np.testing.assert_allclose(observed, expected, rtol=0, atol=args.tolerance)

    if args.diagnostic:
        load("v4_diagnostic.pt")
        for substeps in experiment.RK4_DIAGNOSTIC_SUBSTEPS:
            result, _ = experiment.evaluate(model, experiment.old_test, "rk4", substeps)
            observed = result["final_relative_l2_pct"]
            expected = archive["diagnostic"][str(substeps)]["final_relative_l2_pct"]
            print(f"RK4/{substeps}: replay {observed:.4f}%, archived {expected:.4f}%", flush=True)
            np.testing.assert_allclose(observed, expected, rtol=0, atol=args.tolerance)


if __name__ == "__main__":
    main()
