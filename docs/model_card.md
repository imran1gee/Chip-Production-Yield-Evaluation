# Model card: SECOM fail prediction and screening

**Intended use:** portfolio demonstration of SPC screening, multivariate monitoring and leakage-free
evaluation on a public semiconductor dataset. Not for production decisions.

**Data:** UCI SECOM, 1,567 lots, 590 anonymized sensors, 104 fails (6.6%), July to October 2008.
Labels and features cannot be tied to physical process steps.

**Results (what was run):**
- Phase 1 SPC screen: 442 sensors kept, 25 flagged as drifting. Eight sensors reach BH q < 0.05
  on the full period; six also pass a time-block direction check. These are candidates only.
- Phase 2 PCA (parallel analysis chose 65 components): T² and Q do not separate fails from passes
  on the evaluation window (AUC 0.41 and 0.48). Q alarms on passing lots reach 41%, indicating a
  regime shift between baseline and evaluation.
- Phase 3 models: random CV ROC-AUC 0.72 (logistic) and 0.73 (gradient boosting). Time holdout
  ROC-AUC 0.56 and 0.57 with 26 test fails, so the intervals are wide.
- Phase 4 stability: top-10 sensor sets overlap across folds more than a label-shuffle placebo
  (Jaccard 0.51 vs 0.30). 240 correlation groups; many sensors are near-duplicates.

- Phase 1 candidates f205, f341 and f477 fall in the same 18-sensor correlation group (|r| > 0.9),
  so they probably reflect one underlying signal, not three independent findings.

**Phase 5 (WM-811K, real data, 172,950 labeled wafers, lot-grouped 30% test split, 51,386 test wafers):**
- Macro-F1 0.634 with hand-built geometric features and gradient boosting.
- Per-class recall: Near-full 0.98, Center 0.94, Edge-Ring 0.95, Donut 0.89, Random 0.89,
  Edge-Loc 0.72, None 0.75, Loc 0.53, Scratch 0.41.
- Recall only. Precision and false-alarm rates are not yet reported.
- Scratch and Loc are thin or localized patterns that density features in rings, sectors and
  edges summarize poorly. A convolutional model on the raw map is the obvious next step.

**Known limitations:**
- Random CV overstates out-of-time performance because lots from the same period sit on both sides.
- Phase 1 association uses baseline passes both to set limits and to test, which favors the null.
- Sensors are anonymized, so "root cause" can only mean a statistical association.
- Multiple testing is controlled (BH and circular-shift family-wise p-values) but the time-block
  checks are descriptive, not corrected.

**Not run:** SHAP (optional import, not installed in the build sandbox), Ruff (not installable in the
build sandbox). The dashboard and the WM-811K run were executed on the author's Mac, not in the build sandbox.
