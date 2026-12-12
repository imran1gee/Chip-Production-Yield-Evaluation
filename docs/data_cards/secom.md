# Data card: UCI SECOM

**Source:** UCI Machine Learning Repository, dataset 179 (SECOM). Check the license on the dataset page before redistribution.

**Content:** lot-level records from a semiconductor manufacturing line. Each row is one lot with a timestamp, a pass/fail label, and 590 anonymized sensor and test measurements. Values of `NaN` mark missing measurements.

**Label convention:** raw `-1` (pass) becomes `0`, and raw `1` (fail) becomes `1`. The positive class is fail.

**Expected contract (to confirm on first download):** 1,567 rows, 590 features, 104 fails, timestamps spanning mid-2008.

**Known limitations**
- Features are anonymized, so physical process meaning is unavailable.
- The fail class is small (about 6–7%), so metrics need confidence intervals and PR-AUC rather than accuracy.
- Missingness is substantial in some columns and must be handled inside cross-validation folds.
- Time-ordering matters. Use time-aware validation.

**Preprocessing so far:** sorted by timestamp; labels aligned to features by row position; no imputation or filtering yet.
