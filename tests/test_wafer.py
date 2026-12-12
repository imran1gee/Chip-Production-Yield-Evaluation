import numpy as np

from semiyield.rca.stability import correlation_groups, fold_stability
from semiyield.wafer.features import wafer_features
from semiyield.wafer.run import run_classifier, synthetic_wafers


def test_features_have_fixed_length_and_range():
    maps, _, _ = synthetic_wafers(n_per_class=2)
    f = wafer_features(maps[0])
    assert f.ndim == 1 and np.all(np.isfinite(f))
    assert np.all(f >= 0)


def test_center_pattern_raises_center_feature():
    center = np.zeros((26, 26), dtype=int)
    yy, xx = np.mgrid[0:26, 0:26]
    r = np.hypot(yy - 12.5, xx - 12.5) / 13
    center[r <= 1] = 1
    center[(r < 0.3) & (center > 0)] = 2
    clean = np.where(r <= 1, 1, 0)
    assert wafer_features(center)[-3] > wafer_features(clean)[-3]


def test_synthetic_classifier_beats_chance():
    maps, labels, groups = synthetic_wafers(n_per_class=30)
    res = run_classifier(maps, labels, groups)
    assert res["macro_f1"] > 0.5


def test_correlation_groups_merge_duplicates():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(200)
    X = np.column_stack([a, a + 1e-3 * rng.standard_normal(200), rng.standard_normal(200)])
    groups = correlation_groups(X, threshold=0.9)
    assert sorted(map(len, groups)) == [1, 2]


def test_true_signal_selected_in_every_fold():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 30))
    y = (X[:, 0] + 0.5 * rng.standard_normal(300) > 0).astype(int)
    res = fold_stability(X, y, k=5)
    assert 0.0 <= res["mean_jaccard_real"] <= 1.0
    assert 0.0 <= res["mean_jaccard_placebo"] <= 1.0
    from semiyield.rca.stability import top_k
    from sklearn.model_selection import StratifiedKFold
    for tr, _ in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        assert 0 in top_k(X[tr], y[tr], 5)


def test_loader_extracts_nested_labels():
    from semiyield.wafer.loader import _label

    assert _label(np.array([[ "Center" ]], dtype=object)) == "Center"
    assert _label(np.array([["none"]], dtype=object)) == "None"
    assert _label(np.array([], dtype=object)) is None


def test_converted_pickle_round_trip(tmp_path):
    import pickle

    from semiyield.wafer.loader import load_labeled_wafers

    payload = {"waferMap": [np.ones((5, 5), dtype=np.int8)], "lotName": ["lot1"], "label": ["Center"]}
    path = tmp_path / "labeled.pkl"
    with path.open("wb") as fh:
        pickle.dump(payload, fh)
    df = load_labeled_wafers(path)
    assert list(df["label"]) == ["Center"]
    assert list(df["lotName"]) == ["lot1"]
