"""Phase 3 runner: CV and time-holdout results for SECOM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from semiyield.config import load_config
from semiyield.data.secom import load_secom
from semiyield.eda.quality import quality_report
from semiyield.models.predict import cost_threshold, cv_scores, time_holdout, build_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3: fail prediction models.")
    parser.add_argument("--config", type=Path, default=Path("configs/secom.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/phase3"))
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    data = load_secom(args.raw_dir or cfg.raw_dir, cfg.expected_rows, cfg.expected_features, cfg.expected_fails)
    feats = quality_report(data, max_missing=0.2).loc[lambda d: d["keep"], "feature"].tolist()
    X = data[feats].to_numpy(dtype=float)
    y = data["label"].to_numpy()

    args.out.mkdir(parents=True, exist_ok=True)
    cv = pd.concat([cv_scores(X, y, m) for m in ["logreg", "hgb"]], ignore_index=True)
    cv.to_csv(args.out / "cv_scores.csv", index=False)
    holdout = pd.DataFrame([time_holdout(X, y, m) for m in ["logreg", "hgb"]])
    holdout.to_csv(args.out / "time_holdout.csv", index=False)

    cut = int(len(y) * 0.7)
    pipe = build_pipeline("logreg").fit(X[:cut], y[:cut])
    thr = cost_threshold(y[cut:], pipe.predict_proba(X[cut:])[:, 1])

    summary = {
        "cv_mean": cv.groupby("model")[["roc_auc", "pr_auc", "brier"]].mean().round(4).to_dict(),
        "cv_std": cv.groupby("model")[["roc_auc", "pr_auc", "brier"]].std().round(4).to_dict(),
        "time_holdout": holdout.to_dict(orient="records"),
        "cost_threshold_logreg": thr,
        "base_fail_rate": float(y.mean()),
    }
    (args.out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
