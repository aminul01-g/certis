"""Fit the confidence model on the fit pool and certify thresholds on calib.

Two disjoint pools, used for exactly one purpose each:

* ``fit``   -> parameters of the confidence stack (never used for thresholds)
* ``calib`` -> threshold selection with the finite-sample bound

The test pool is not touched here.  If it were, every number downstream would be
optimistic and the guarantee would be vacuous.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from certis.confidence import FEATURES, ConfidenceModel
from certis.config import settings
from certis.eval.analysis import (
    calibrate,
    controller_table,
    losses_from_records,
    scores_from_records,
)
from certis.eval.runner import load_pool
from certis.logging import get_logger
from certis.pipeline import save_controllers

log = get_logger("certis.scripts.calibrate")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit-pool", type=Path, default=settings.artifacts_dir / "pools" / "fit.jsonl"
    )
    parser.add_argument(
        "--calib-pool", type=Path, default=settings.artifacts_dir / "pools" / "calib.jsonl"
    )
    parser.add_argument("--delta", type=float, default=settings.delta)
    parser.add_argument("--alphas", nargs="+", type=float, default=list(settings.alpha_grid))
    args = parser.parse_args()

    fit_records = load_pool(args.fit_pool)
    calib_records = load_pool(args.calib_pool)

    model = ConfidenceModel().fit(
        [r["features"] for r in fit_records], [int(r["loss"]) for r in fit_records]
    )
    model.save(settings.artifacts_dir / "confidence.pkl")

    controllers = calibrate(calib_records, args.alphas, delta=args.delta, model=model)
    # Same pool, same bound, different multiplicity correction: the gap in
    # coverage is the measured cost of being conservative.
    alternative = calibrate(
        calib_records,
        args.alphas,
        delta=args.delta,
        model=model,
        correction="fixed-sequence",
    )
    calib_hash = hashlib.sha1(
        "\n".join(sorted(r["qid"] for r in calib_records)).encode()
    ).hexdigest()
    save_controllers(
        settings.artifacts_dir / "risk_controllers.json",
        controllers,
        metadata={
            "delta": args.delta,
            "n_fit": len(fit_records),
            "n_calib": len(calib_records),
            "calib_pool_sha1": calib_hash,
            "features": list(FEATURES),
            "correct_f1_threshold": settings.correct_f1_threshold,
            "alpha_grid": list(args.alphas),
        },
    )

    calib_scores = scores_from_records(calib_records, model)
    calib_losses = losses_from_records(calib_records)
    report = {
        "delta": args.delta,
        "n_fit": len(fit_records),
        "n_calib": len(calib_records),
        "calib_pool_sha1": calib_hash,
        "feature_means": {
            name: float(np.mean([r["features"].get(name, 0.0) for r in fit_records]))
            for name in FEATURES
        },
        "controllers": controller_table(controllers),
        "correction_ablation_in_sample": [
            {
                "alpha": a,
                "bonferroni_coverage": controllers[a].calib_coverage,
                "fixed_sequence_coverage": alternative[a].calib_coverage,
                "bonferroni_threshold": controllers[a].threshold,
                "fixed_sequence_threshold": alternative[a].threshold,
            }
            for a in sorted(controllers)
        ],
        "calib_score_summary": {
            "mean": float(np.mean(calib_scores)),
            "p05": float(np.quantile(calib_scores, 0.05)),
            "p50": float(np.quantile(calib_scores, 0.50)),
            "p95": float(np.quantile(calib_scores, 0.95)),
            "loss_rate": float(np.mean(calib_losses)),
        },
    }
    out = settings.results_dir / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("calibrate.done", path=str(out))
    print(json.dumps(report["controllers"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
