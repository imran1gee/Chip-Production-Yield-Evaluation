"""Phase 1 pipeline: data-quality screen, SPC screen, fail association, and a control chart.

Usage:
    python -m semiyield.spc.run --config configs/secom.yaml --out reports/phase1
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from semiyield.config import load_config
from semiyield.data.secom import load_secom
from semiyield.eda.quality import quality_report
from semiyield.spc.monitor import (
    ScreenResult,
    fail_association,
    fwer_pvalues,
    screen_features,
)

log = logging.getLogger(__name__)


def _plot_imr(result: ScreenResult, feature: str, title: str, path: Path) -> None:
    """Individuals chart for one sensor: limits, lots colored by label, and WE alarms."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    j = result.columns.index(feature)
    limit = result.limits[feature]
    observed = ~np.isnan(result.z[:, j])
    lots = result.evaluation.loc[observed]
    values = lots[feature].to_numpy(dtype=float)
    colors = ["tab:red" if label == 1 else "tab:blue" for label in lots["label"]]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(lots["timestamp"], values, color="0.75", linewidth=0.8)
    ax.scatter(lots["timestamp"], values, c=colors, s=12)
    for y, style in [(limit.center, "-"), (limit.ucl, "--"), (limit.lcl, "--")]:
        ax.axhline(y, linestyle=style, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel(feature)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(
    raw_dir: Path,
    out: Path,
    cfg_seed: int,
    expected: tuple[int | None, int | None, int | None],
    baseline_fraction: float,
    max_missing: float,
    n_perm: int,
) -> dict[str, Any]:
    """Run the Phase 1 pipeline and write all outputs. Returns the run summary."""
    out.mkdir(parents=True, exist_ok=True)
    data = load_secom(raw_dir, *expected)
    log.info("Loaded %d lots, %d fails", len(data), int(data["label"].sum()))

    quality = quality_report(data, max_missing=max_missing)
    quality.to_csv(out / "quality_report.csv", index=False)
    features = quality.loc[quality["keep"], "feature"].tolist()
    log.info("Quality screen kept %d of %d features", len(features), len(quality))

    result = screen_features(data, features, baseline_fraction=baseline_fraction)
    result.summary.to_csv(out / "spc_screen.csv", index=False)
    n_drifting = len(result.drifting)
    log.info("Screened %d features; %d flagged as drifting", len(result.columns), n_drifting)

    association = fail_association(result)
    pvals = fwer_pvalues(result, association, n_perm=n_perm, seed=cfg_seed)
    association["p_fwer"] = association["feature"].map(pvals).astype(float)
    association.to_csv(out / "fail_association.csv", index=False)

    candidates = association[
        (association["q_value"] < 0.05) & association["direction_stable"].astype(bool)
    ]
    candidates.to_csv(out / "candidates.csv", index=False)

    skip_reasons = Counter(result.skipped.values())
    summary: dict[str, Any] = {
        "n_lots": int(len(data)),
        "n_fails": int(data["label"].sum()),
        "baseline_cutoff": result.cutoff.isoformat(),
        "n_evaluation_lots": int(len(result.evaluation)),
        "features_total": int(len(quality)),
        "features_kept_by_quality": int(len(features)),
        "features_screened": int(len(result.columns)),
        "features_skipped": dict(skip_reasons),
        "features_drifting": n_drifting,
        "features_tested_for_association": int(len(association)),
        "fails_used_in_association": int(association["n_fail"].max()) if not association.empty else 0,
        "permutations": n_perm,
        "features_q_below_0_05": int((association["q_value"] < 0.05).sum()),
        "features_p_fwer_below_0_05": int((association["p_fwer"] < 0.05).sum()),
        "features_q_below_0_05_and_direction_stable": int(len(candidates)),
        "candidate_features": candidates["feature"].tolist(),
    }

    if association.empty:
        log.warning("No non-drifting features had enough fails and passes to test")
    else:
        top = association.iloc[0]
        top_feature = str(top["feature"])
        title = (
            f"{top_feature}: AUC {top['auc']:.2f}, q = {top['q_value']:.3g}, "
            f"p_fwer = {top['p_fwer']:.3f}, blocks {top['block_aucs']}"
        )
        _plot_imr(result, top_feature, title, out / "imr_top_feature.png")
        summary.update(
            {
                "top_feature": top_feature,
                "top_auc": float(top["auc"]),
                "top_q_value": float(top["q_value"]),
                "top_p_fwer": float(top["p_fwer"]),
                "top_direction_stable": bool(top["direction_stable"]),
            }
        )

    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Outputs written to %s", out)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1: quality screen and SPC screen.")
    parser.add_argument("--config", type=Path, default=Path("configs/secom.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override the config raw_dir")
    parser.add_argument("--out", type=Path, default=Path("reports/phase1"))
    parser.add_argument("--baseline-fraction", type=float, default=0.5)
    parser.add_argument("--max-missing", type=float, default=0.2)
    parser.add_argument("--n-perm", type=int, default=500)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    run(
        raw_dir=args.raw_dir or cfg.raw_dir,
        out=args.out,
        cfg_seed=cfg.seed,
        expected=(cfg.expected_rows, cfg.expected_features, cfg.expected_fails),
        baseline_fraction=args.baseline_fraction,
        max_missing=args.max_missing,
        n_perm=args.n_perm,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
