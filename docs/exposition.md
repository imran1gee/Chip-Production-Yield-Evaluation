# semiyield: what we built, what we found, and how to read it

This is a guided walk through the project. It explains each stage in plain terms, gives the numbers, and says what each number does and does not support. Read it once in order, then use the last two sections as a reference.

---

## 1. The problem in one paragraph

A semiconductor factory builds wafers in lots. Each lot passes through hundreds of process steps, and at many of them a sensor records a measurement: a pressure, a temperature, a gas flow, an electrical reading. At the end, each lot is tested, and it either passes or fails. A failed lot is expensive. The yield engineer's question is: **which measurements, if any, go wrong before a lot fails, and can we see trouble coming?**

The UCI SECOM dataset is a real, anonymized version of this problem. It has 1,567 lots, 590 sensor columns, and 104 failures (about 6.6 percent). The sensors are unnamed, so we can find statistical associations but cannot say which physical step caused them. That limit runs through the whole project.

---

## 2. Phase 0: getting the data right

Before any analysis, the data has to be trustworthy. The download script fetches the file, checks its SHA-256 fingerprint against a stored value, and refuses to continue if it doesn't match. The loader then checks the row count, the feature count, the failure count, and that the timestamps are in order.

This is unglamorous, and it matters. A surprising result that comes from a corrupted or misaligned file is worth nothing.

---

## 3. Phase 1: statistical process control (SPC)

**The idea.** Before a factory can say a sensor is "out of control," it has to say what "in control" looks like. SPC does this with a baseline.

We took the first half of the passing lots (the earlier time period) and used them to set each sensor's normal range. The center is the baseline mean. The spread is estimated from how much consecutive readings jump around, which is the moving range. Limits sit three standard deviations from the center. This is the Individuals chart, the classic control chart.

We then applied three alarm rules to the later data:
- **Western Electric rules:** patterns like a single point beyond the limits, or several points in a row on one side of the center. They catch sudden changes and slow drifts.
- **EWMA:** an exponentially weighted average that smooths noise and is sensitive to small, sustained shifts.

**Drift.** Some sensors had already moved away from their baseline. If the median of the passing lots in the later period sits more than one standard deviation from the baseline center, we call the sensor *drifting* and set it aside. Of 436 sensors screened, **25 drifted**.

**Association with failures.** For the other sensors, the question becomes: do the failed lots look different from the passed lots? We used a Mann-Whitney test. Its output, the **AUC**, has a plain meaning: *if you pick one random failed lot and one random passed lot, what is the chance the failed lot has the higher reading?* An AUC of 0.5 is no information. An AUC of 0.69 means the failed lot is higher about 69 percent of the time.

Because we tested hundreds of sensors, we controlled false discoveries with the Benjamini-Hochberg procedure, which gives a **q-value**. We also ran a stronger check: we shifted the failure labels in time (keeping their clustering but breaking their link to the sensors) hundreds of times, and asked how often a shuffled dataset produces an AUC as extreme as the real one. That gives a family-wise p-value.

**What we found.**
- Eight sensors have q < 0.05.
- Two of those, f059 and f510, also survive the family-wise check.
- Six pass a second test: the direction of the association must hold in each time block of the data, not only on average.

The strongest signal, **f059** (AUC 0.69, q about 2 × 10⁻⁸), does not pass the direction test. Its association is strong overall, but it weakens in later time blocks. So f059 is not a stable candidate, and we say so.

**What this does and does not show.** Six sensors are candidates for an engineer to look at. They are not causes. A sensor can correlate with failure because of a shared upstream event, a change in a different tool, or a calendar effect. Only a physical investigation can tell those apart.

---

## 4. Phase 2: multivariate monitoring with PCA

**The idea.** One sensor at a time can miss a problem that only shows up in combinations. Principal component analysis (PCA) finds the main directions of variation across all sensors together. Two charts come from it:
- **T²** measures how far a lot sits from the center *within* the main directions.
- **Q** measures how much of a lot lies *outside* those directions, which is a sign of something new.

**Choosing the number of components.** We used parallel analysis, which keeps a component only if it explains more variance than random noise of the same size would. It chose **65 components**, which together explain about 92 percent of the variance. Sixty-five is a lot, and it tells us the sensors are highly correlated among themselves.

**What we found.** Neither chart separates failed lots from passed lots on the later data. The AUCs are 0.41 for T² and 0.48 for Q. Both are at or below chance.

There is a second, more important signal. About **41 percent of passing lots** exceed the Q limit in the later period. The limit was set to flag only one percent of the baseline passes. A jump that large means the process itself changed between the two halves of the data. The baseline no longer describes the factory.

**What this does and does not show.** The multivariate check finds no combined pattern that separates failures. The regime shift is a warning that any model built on the early data is working with an outdated picture.

---

## 5. Phase 3: predictive models, and why the two scores disagree

**The idea.** A model should predict failures from the sensors, using only information available before the outcome. The most common mistake is leakage: letting information from the test data influence the training. We prevented this by putting every preprocessing step inside the pipeline, so imputation, feature selection and scaling are refit on each training fold.

We compared logistic regression (simple and interpretable) and gradient boosting (flexible). We scored them two ways.

**Random cross-validation.** Split the lots randomly into five folds, repeated three times.
- Logistic regression: ROC-AUC 0.72 (± 0.05)
- Gradient boosting: ROC-AUC 0.73 (± 0.05)
- Average precision (PR-AUC) about 0.17 to 0.18, against a base rate of 0.066 for random guessing.

**Time holdout.** Train on the first 70 percent of lots by time, test on the last 30 percent. This is how the model would be used in practice: learn from the past, predict the future.
- Logistic regression: ROC-AUC 0.56, 95% interval 0.44 to 0.67
- Gradient boosting: ROC-AUC 0.57, 95% interval 0.47 to 0.66
- The test set has only 26 failures, so the intervals are wide.

**Why the scores disagree.** Random cross-validation mixes lots from the same weeks into both training and testing. Lots that were made together share conditions, so the model partly learns the calendar, not the process. Failures also cluster in time. A random split lets the model cheat by recognizing a period it has already seen. The time holdout does not allow that, so it is the honest number. Out of time, the predictive signal is close to chance.

A cost-based threshold made this concrete: at the threshold that minimizes a stated cost (ten units per missed failure, one per false alarm), the model catches only about 8 percent of failures.

**What this does and does not show.** Predictive power in this dataset is weak when tested honestly. The 0.72 figure should not be quoted as the model's accuracy.

---

## 6. Phase 4: are the candidates stable, and are they independent?

**Stability across folds.** We picked the top 10 (or 20) sensors by their univariate association in each training fold, then measured how much the lists overlap across folds, using the Jaccard index (shared items divided by total distinct items). We compared this to a placebo, where the labels were shuffled and the same procedure was run.
- Top 10: real overlap 0.51, placebo overlap 0.30
- Top 20: real overlap 0.48, placebo overlap 0.34

The real selections are more reproducible than noise, but not by a huge margin.

**Correlated sensors.** Many sensors measure the same thing. We grouped sensors whose readings correlate above 0.9. The result: 240 groups, 101 of them with more than one member, and the largest has 18 sensors.

**The important consequence.** Three of the six candidates (f205, f341, f477) sit in that same 18-sensor group. They are not three independent pieces of evidence. They are probably three readings of one underlying signal. Counting them as six separate findings overstates what we know.

---

## 7. Phase 5: recognizing wafer defect patterns (WM-811K)

Phase 5 is a different kind of problem and a different dataset. Each record is a **wafer map**: a grid showing which dies on a wafer are good and which are defective. Engineers name the spatial pattern of defects (a ring at the edge, a blob at the center, a scratch, and so on), because each pattern points to a different cause.

**The data.** 172,950 labeled wafers across nine classes: None, Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, and Scratch. The file was saved in an old format, so we converted it once with an older pandas version into a plain format.

**The method.** For each wafer we computed geometric features: the fraction of defective dies in concentric rings, in angular sectors, in the center, at the edge, and the spread of defects across rows and columns. These 26 numbers go into a gradient-boosting classifier. We split the data by lot, not by wafer, so that wafers from one production lot never appear in both training and test. This matters for the same reason as before: wafers from one lot share conditions.

**The result.** Macro-F1 is 0.63 on 51,386 test wafers. Macro-F1 averages performance across classes equally, so a rare class counts as much as a common one.

Per-class recall (the share of wafers of each type that the model identifies):

| Pattern | Recall | Reading |
|---|---|---|
| Near-full | 0.98 | Very large, obvious pattern |
| Edge-Ring | 0.95 | Clear ring at the edge |
| Center | 0.94 | Clear central blob |
| Donut | 0.89 | Ring away from the center |
| Random | 0.89 | Scattered defects |
| Edge-Loc | 0.72 | Localized, near the edge |
| None | 0.75 | No pattern, sometimes called a pattern anyway |
| Loc | 0.53 | Small localized cluster |
| Scratch | 0.41 | Thin line |

**Why the weak classes are weak.** Our features summarize density in rings, sectors and edges. A thin scratch covers few dies and runs across all of those regions, so its signature is diluted. A small localized cluster is also easy to lose in averages. This is a limit of the hand-built features, not evidence that scratches cannot be detected. A model that reads the raw map, such as a small convolutional network, is the natural next step.

**What this does not show.** These are recall numbers only. We did not report precision, which tells you how often a predicted pattern is correct. A model can have high recall by guessing one class often, so precision is needed before trusting any single class.

---

## 8. Putting it together: what is solid and what is not

| Claim | Confidence | Why |
|---|---|---|
| The data pipeline is reproducible and checked | High | Checksum, row checks, 30 passing tests |
| f059 has a strong overall association with failure | Medium | Survives multiplicity control, but fails the time-block direction check |
| Six sensors are candidates worth engineering review | Medium | Pass both tests, but three are correlated |
| Multivariate PCA detects failures | No | AUCs near chance |
| The factory process changed between the two periods | High | 41 percent of passing lots exceed the Q limit |
| The model predicts failures from sensors | Weak | Out-of-time ROC-AUC about 0.56, near chance |
| The WM-811K classifier recognizes most common wafer patterns | Medium-high | Recall 0.89 to 0.98 on the large classes |
| The WM-811K classifier recognizes thin scratches | No | Recall 0.41 |

**The honest headline.** The project shows a careful, leakage-free way to screen sensors for failure associations, and it finds a few candidates. It also shows that these candidates are not stable enough to act on alone, that the process drifted, and that out-of-time prediction is weak on this dataset. For a yield engineer, that is a useful result: it says where to look and where not to trust the numbers.

---

## 9. Glossary

- **Lot:** a batch of wafers processed together. The unit of analysis here.
- **Sensor (feature):** one measurement recorded during processing.
- **Baseline:** the reference period, here the first half of passing lots, used to set normal limits.
- **Control limits:** the boundaries three standard deviations around a baseline center.
- **Western Electric rules and EWMA:** patterns in a sequence of readings that signal a change.
- **AUC (ROC-AUC):** the chance a random failure scores higher than a random pass. 0.5 is chance, 1.0 is perfect.
- **PR-AUC (average precision):** a score focused on the rare class, compared with its base rate.
- **q-value:** a false-discovery-adjusted p-value across many tests.
- **Family-wise p-value:** a p-value that accounts for having tested every sensor.
- **PCA, T², Q:** principal components; distance within the main patterns; distance outside them.
- **Parallel analysis:** a rule for how many components are real, by comparison with noise.
- **Leakage:** letting information from the test data into training. It inflates scores.
- **Jaccard index:** overlap between two sets, from 0 (none) to 1 (identical).
- **Macro-F1:** the average F1 score across classes, giving each class equal weight.
- **Recall:** of the true cases, the share the model finds.
- **Precision:** of the predicted cases, the share that are correct.
