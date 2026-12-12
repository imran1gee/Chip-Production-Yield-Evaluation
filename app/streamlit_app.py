"""Streamlit dashboard reading the outputs written by the phase runners in reports/."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS = Path("reports")

st.set_page_config(page_title="Semiconductor yield monitor", layout="wide")
st.title("Semiconductor yield: SPC screen, root-cause candidates, models")
st.caption("Dataset: UCI SECOM (1,567 lots, 104 fails). All results are from reports/ files.")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


tab_overview, tab_spc, tab_assoc, tab_models, tab_stab = st.tabs(
    ["Overview", "SPC screen", "Fail association", "Models", "Stability"]
)

with tab_overview:
    s1 = load_json(REPORTS / "phase1" / "run_summary.json")
    if s1:
        cols = st.columns(4)
        cols[0].metric("Lots", s1["n_lots"])
        cols[1].metric("Fails", s1["n_fails"])
        cols[2].metric("Sensors drifting", s1["features_drifting"])
        cols[3].metric("Candidates (q<0.05, stable)", s1["features_q_below_0_05_and_direction_stable"])
        st.info(
            "Candidates are single-sensor associations, not confirmed root causes. "
            "Multivariate PCA did not separate fails from passes (see Models)."
        )
    else:
        st.warning("Run `make phase1` first.")

with tab_spc:
    st.dataframe(load_csv(REPORTS / "phase1" / "spc_screen.csv"), use_container_width=True)

with tab_assoc:
    assoc = load_csv(REPORTS / "phase1" / "fail_association.csv")
    if not assoc.empty:
        st.dataframe(assoc.head(50), use_container_width=True)
        st.caption("Two-sided Mann-Whitney on baseline z-scores; BH q-values; time-block AUCs.")

with tab_models:
    cv = load_csv(REPORTS / "phase3" / "cv_scores.csv")
    holdout = load_csv(REPORTS / "phase3" / "time_holdout.csv")
    if not cv.empty:
        st.subheader("Random 5x3 cross-validation")
        st.dataframe(cv.groupby("model")[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"]))
    if not holdout.empty:
        st.subheader("Time holdout (last 30% of lots)")
        st.dataframe(holdout)
    st.subheader("PCA monitor (Phase 2)")
    st.dataframe(load_csv(REPORTS / "phase2" / "pca_component_sweep.csv"))

with tab_stab:
    st.json(load_json(REPORTS / "phase4" / "run_summary.json"))
    st.dataframe(load_csv(REPORTS / "phase4" / "correlation_groups.csv").head(30))
