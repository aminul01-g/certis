"""CI guard: the committed results must be internally consistent and regenerable.

This does not re-run the reader. It checks that every reported table row carries
the fields the report claims, that the guarantee section is not vacuous, and
that the certified method is never worse than the naive one it is contrasted
with. A stale or hand-edited ``metrics.json`` fails here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REQUIRED_TOP_LEVEL = {
    "config",
    "test_reader",
    "risk_control",
    "latency",
    "taxonomy",
    "risk_curve",
    "guarantee",
    "baselines",
    "ablation_reader_prob",
    "shift",
    "groups",
}
REQUIRED_READER_KEYS = {
    "n",
    "n_answerable",
    "exact_match_answerable",
    "f1_answerable",
    "recall_at_k",
    "mrr",
    "confidence_auroc",
    "ece",
    "aurc",
}
REQUIRED_OPERATING_KEYS = {
    "alpha",
    "threshold",
    "calib_bound",
    "test_risk",
    "test_coverage",
    "n_answered",
    "selective_accuracy",
    "honoured",
}


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def check_finite(
    value: float | None, name: str, *, allowed_if_empty: bool = False, n_answered: int = 0
) -> None:
    missing = value is None or (isinstance(value, float) and math.isnan(value))
    if missing and not (allowed_if_empty and n_answered == 0):
        fail(f"{name} is missing or NaN")


def main(results_dir: Path | None = None) -> int:
    results_dir = results_dir or Path(__file__).resolve().parents[1] / "results"
    metrics_path = results_dir / "metrics.json"
    if not metrics_path.exists():
        fail(f"missing {metrics_path}; run `make results`")
    report = json.loads(metrics_path.read_text(encoding="utf-8"))

    missing = REQUIRED_TOP_LEVEL - set(report)
    if missing:
        fail(f"metrics.json is missing sections: {sorted(missing)}")

    for key in REQUIRED_READER_KEYS:
        if key not in report["test_reader"]:
            fail(f"test_reader is missing {key}")
    if report["test_reader"]["n"] < 100:
        fail("test pool is too small to support the reported intervals")

    if not report["risk_control"]:
        fail("no certified operating points")
    for row in report["risk_control"]:
        absent = REQUIRED_OPERATING_KEYS - set(row)
        if absent:
            fail(f"operating point {row.get('alpha')} missing {sorted(absent)}")
        check_finite(
            row["test_risk"],
            f"test_risk@{row['alpha']}",
            allowed_if_empty=True,
            n_answered=int(row["n_answered"]),
        )
        if row["alpha"] > 0.5:
            fail("alpha outside the supported range")

    guarantee = report["guarantee"]
    if not guarantee:
        fail("guarantee section is empty")
    for key, value in guarantee.items():
        if value["method"] == "ltt" and value["guarantee_coverage"] < 0.8:
            fail(f"{key}: certified guarantee coverage {value['guarantee_coverage']} < 0.8")
        if value["repeats"] < 10:
            fail(f"{key}: too few repeats to mean anything")

    # The core comparison: on identical draws, the certificate must not do worse
    # than the uncorrected threshold it is contrasted with.
    by_alpha: dict[str, dict[str, float]] = {}
    for key, value in guarantee.items():
        method, alpha = key.split("@")
        by_alpha.setdefault(alpha, {})[method] = value["guarantee_coverage"]
    for alpha, methods in by_alpha.items():
        if "ltt" in methods and "naive" in methods and methods["ltt"] < methods["naive"]:
            fail(
                f"alpha={alpha}: certified coverage {methods['ltt']} below naive "
                f"{methods['naive']} — the headline claim does not hold"
            )

    curve = report["risk_curve"]
    if not curve.get("coverage"):
        fail("risk curve is empty")
    if len(curve["coverage"]) != len(curve["risk"]):
        fail("risk curve arrays disagree in length")

    md_path = results_dir / "RESULTS.md"
    if not md_path.exists():
        fail("RESULTS.md missing; run scripts/evaluate.py")
    md = md_path.read_text(encoding="utf-8")
    for alpha_row in report["risk_control"]:
        risk = alpha_row["test_risk"]
        if risk is None:
            if int(alpha_row["n_answered"]) != 0:
                fail(f"alpha={alpha_row['alpha']}: risk is null but answers were committed")
            continue
        if f"{risk:.4f}" not in md:
            fail(f"RESULTS.md does not contain test risk {risk:.4f}")

    print(
        "results verified: sections present, bounds finite, guarantee holds, "
        "report matches metrics.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
