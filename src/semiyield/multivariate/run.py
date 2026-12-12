"""Phase 2 runner: PCA monitor on the baseline-standardized SECOM screen."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from semiyield.config import load_config
from semiyield.data.secom import load_secom
from semiyield.eda.quality import quality_report
from semiyield.multivariate.pca_monitor import evaluate, fit_monitor
from semiyield.spc.monitor import screen_features

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2: PCA T² and Q monitoring.")
    parser.add_argument("--config", type=Path, default=Path("configs/secom.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/phase2"))
    parser.add_argument("--phase1", type=Path, default=Path("reports/phase1"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    data = load_secom(args.raw_dir or cfg.raw_dir, cfg.expected_rows, cfg.expected_features, cfg.expected_fails)
    quality = quality_report(data, max_missing=0.2)
    features = quality.loc[quality["keep"], "feature"].tolist()
    screen = screen_features(data, features, baseline_fraction=0.5)

    base_mask = ((data["label"] == 0) & (data["timestamp"] <= screen.cutoff)).to_numpy()
    z_base_pass = screen.z_all_lots[base_mask]
    z_base_pass = z_base_pass[:, ~np.all(np.isnan(z_base_pass), axis=0)]

    # Evaluation window rows of z_all_lots, in the same order as screen.evaluation.
    eval_mask = (data["timestamp"] > screen.cutoff).to_numpy()
    z_eval = screen.z_all_lots[eval_mask]
    labels_eval = screen.evaluation["label"].to_numpy()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    # Parallel analysis chooses k; the monitor is refit for each k in a sweep for transparency.
    sweep = []
    for k in [1, 2, 3, 5, 10, 20]:
        mon = fit_monitor(z_base_pass, n_components=k)
        row = evaluate(mon, z_eval, labels_eval)
        row["k"] = k
        sweep.append(row)
    sweep_df = pd.DataFrame(sweep)

    chosen = fit_monitor(z_base_pass)
    chosen_row = evaluate(chosen, z_eval, labels_eval)
    sweep_df.to_csv(out / "pca_component_sweep.csv", index=False)

    p1 = args.phase1 / "fail_association.csv"
    best_single = float("nan")
    if p1.exists():
        assoc = pd.read_csv(p1)
        if not assoc.empty:
            best_single = float((assoc["auc"] - 0.5).abs().max() + 0.5)

    summary = {
        "baseline_passing_lots": int(base_mask.sum()),
        "features_in_model": int(z_base_pass.shape[1]),
        "parallel_analysis_components": int(chosen.n_components),
        "explained_variance_ratio_total": float(chosen.pca.explained_variance_ratio_.sum()),
        "t2_limit_alpha_0_01": chosen.t2_limit,
        "q_limit_alpha_0_01": chosen.q_limit,
        "evaluation": chosen_row,
        "best_single_sensor_auc_phase1": best_single,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Chosen k=%d; AUC T2=%.3f Q=%.3f; best single sensor AUC=%.3f",
             chosen.n_components, chosen_row.get("auc_t2", float("nan")),
             chosen_row.get("auc_q", float("nan")), best_single)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
