"""Phase 5: WM-811K defect-pattern classifier with lot-grouped splits.

The real file (LSWMD.pkl from Kaggle) must be placed in data/raw/wm811k/. This module runs on
it once present; `synthetic_wafers` lets the pipeline be tested without it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

from semiyield.wafer.features import wafer_features

PATTERNS = ["None", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full"]


def synthetic_wafers(n_per_class: int = 40, size: int = 26, seed: int = 0) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Generate labeled wafer maps with simple, distinct patterns for testing."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    r = np.hypot(yy - c, xx - c) / (size / 2)
    maps, labels, groups = [], [], []
    for cls, name in enumerate(["None", "Center", "Edge-Ring", "Random"]):
        for i in range(n_per_class):
            w = np.where(r <= 1.0, 1, 0).astype(int)
            if name == "Center":
                p = np.where(r < 0.35, 0.7, 0.03)
            elif name == "Edge-Ring":
                p = np.where(r > 0.8, 0.7, 0.03)
            elif name == "Random":
                p = np.full(r.shape, 0.12)
            else:
                p = np.full(r.shape, 0.03)
            fail = (rng.random(r.shape) < p) & (w > 0)
            w = np.where(fail, 2, w)
            maps.append(w)
            labels.append(name)
            groups.append(i // 4)  # lot = 4 wafers
    return maps, np.array(labels), np.array(groups)


def run_classifier(
    maps: list[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int = 42,
    features: np.ndarray | None = None,
) -> dict:
    X = features if features is not None else np.vstack([wafer_features(m) for m in maps])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr, te = next(splitter.split(X, labels, groups))
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, class_weight="balanced", random_state=seed)
    clf.fit(X[tr], labels[tr])
    pred = clf.predict(X[te])
    report = classification_report(labels[te], pred, output_dict=True, zero_division=0)
    classes = sorted(set(labels))
    matrix = confusion_matrix(labels[te], pred, labels=classes)
    return {
        "classes": classes,
        "confusion_matrix": matrix.tolist(),
        "macro_f1": float(f1_score(labels[te], pred, average="macro", zero_division=0)),
        "per_class_recall": {k: float(v["recall"]) for k, v in report.items() if k in set(labels)},
        "n_test": int(len(te)),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    from semiyield.wafer.loader import load_labeled_wafers

    parser = argparse.ArgumentParser(description="Phase 5: WM-811K defect-pattern classifier.")
    parser.add_argument("--path", type=Path, default=Path("data/raw/wm811k/LSWMD.pkl"))
    parser.add_argument("--out", type=Path, default=Path("reports/phase5"))
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N labeled wafers")
    args = parser.parse_args(argv)

    df = load_labeled_wafers(args.path)
    if args.limit:
        df = df.iloc[: args.limit]
    maps = df["waferMap"].tolist()
    labels = df["label"].to_numpy()
    lots = pd.factorize(df["lotName"])[0]
    X = np.vstack([wafer_features(m) for m in maps])

    result = run_classifier(maps, labels, lots, features=X)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.Series(df["label"].value_counts()).to_csv(args.out / "class_counts.csv")
    print(json.dumps({k: result[k] for k in ("macro_f1", "n_test")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
