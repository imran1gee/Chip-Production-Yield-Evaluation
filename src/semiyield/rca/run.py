"""Phase 4 runner: stability, placebo, and sensor grouping for the SECOM top candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from semiyield.config import load_config
from semiyield.data.secom import load_secom
from semiyield.eda.quality import quality_report
from semiyield.rca.stability import correlation_groups, fold_stability


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4: root-cause stability checks.")
    parser.add_argument("--config", type=Path, default=Path("configs/secom.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/phase4"))
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    data = load_secom(args.raw_dir or cfg.raw_dir, cfg.expected_rows, cfg.expected_features, cfg.expected_fails)
    q = quality_report(data, max_missing=0.2)
    feats = q.loc[q["keep"], "feature"].tolist()
    X = data[feats].to_numpy(dtype=float)
    y = data["label"].to_numpy()

    args.out.mkdir(parents=True, exist_ok=True)
    stab = {f"k{k}": fold_stability(X, y, k=k) for k in (10, 20)}
    groups = correlation_groups(X, threshold=0.9)
    group_rows = [
        {"group": i, "size": len(g), "members": ";".join(feats[j] for j in g)}
        for i, g in enumerate(groups)
    ]
    pd.DataFrame(group_rows).to_csv(args.out / "correlation_groups.csv", index=False)
    summary = {
        "fold_stability": stab,
        "n_features": len(feats),
        "n_correlation_groups": len(groups),
        "n_groups_size_gt_1": sum(1 for g in groups if len(g) > 1),
        "largest_group_size": len(groups[0]) if groups else 0,
    }
    (args.out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
