# Chip Production Yield Evaluation

A data project that studies why some chip production batches fail, and whether the warning signs
can be seen early. It uses public data from real semiconductor factories.

---

## 1. What is this project about?

A chip factory makes chips in **lots**. A lot is a batch of silicon wafers processed together. Each
lot goes through hundreds of production steps, and at many of those steps a sensor records a
measurement, such as a temperature, a pressure, or a gas flow.

At the end, each lot is tested. It either **passes** (its chips work) or **fails** (they don't). A
failed lot is costly, because the materials and machine time are wasted.

Yield is the share of production that passes. If 100 lots go in and 93 pass, the yield is 93 percent.

The project asks three questions:

1. **Which sensor readings look different in the lots that failed?**
2. **Can we spot trouble early, before a lot finishes and fails?**
3. **Can we recognize the visual patterns of defects on finished wafers, which often point to a
   specific cause?**

---

## 2. How does it work?

The project has five stages. Each one builds on the one before.

| Stage | What it does, in plain words |
|---|---|
| **1. Check normal behavior** | Uses the early, good lots to define what "normal" looks like for each sensor. Then flags sensors that jump out of that range in later lots. |
| **2. Look for combined patterns** | Checks whether the sensors, looked at together, separate failed lots from passed lots. |
| **3. Build prediction models** | Tries to predict failure from the sensor readings, using only information available before the outcome. |
| **4. Test whether the clues are reliable** | Checks whether the same sensors keep showing up when the data is split differently, and compares against random noise. |
| **5. Recognize wafer defect patterns** | Looks at the map of defective chips on each wafer and learns to name its pattern, such as a ring at the edge or a scratch. |

A few terms used in the results:

- **Drift:** a sensor's readings slowly moving away from their normal range over time.
- **Candidate:** a sensor that is statistically linked to failure. It is a lead for an engineer to
  investigate, not proof that it caused the failure.
- **Time-based test:** training a model on older lots and testing it on newer ones. This is how a
  model would be used in a real factory.

---

## 3. Results

**Sensors.** Of 436 sensors screened, 25 had drifted away from their normal range. Eight sensors
showed a statistically reliable link to failure. Six of those also held their direction across
different periods of the data. Three of the six (f205, f341 and f477) move together, so they probably
reflect the same underlying problem, not three separate ones.

The strongest single sensor, f059, shows a clear link to failure over the full data. But its link
weakens in later periods, so it is not counted as a reliable lead.

**Combined patterns.** Looking at all sensors together did not separate failed lots from passed
lots. A more important finding: about 41 percent of passing lots in the later period fall outside
the normal range. The factory's behavior changed partway through the data, so early readings no
longer describe current production.

**Prediction.** When a model is tested on randomly mixed lots, it looks fairly good (about 72 percent
on a standard accuracy score). But when it is tested on lots from a later period, as it would be used
in practice, its score drops to about 56 percent, close to a coin flip. Random splits look better
because lots made in the same period share conditions, so the model partly learns the calendar.

**Wafer defect patterns.** On about 173,000 labeled wafers, the model identifies the common patterns
well:

| Pattern | How often it was identified correctly |
|---|---|
| Near-full | 98% |
| Edge-Ring | 95% |
| Center | 94% |
| Donut | 89% |
| Random | 89% |
| Edge-Loc | 72% |
| No pattern | 75% |
| Loc (small cluster) | 53% |
| Scratch (thin line) | 41% |

Thin and small patterns are the hardest to recognize with the simple features used here.

---

## 4. Conclusion

This project shows how a yield engineer can screen many sensors for warning signs without fooling
themselves with misleading statistics.

What it supports:
- A short list of sensors worth investigating, with the caveat that three of them are one signal.
- Clear evidence that the factory's behavior changed during the period studied.
- A wafer-pattern recognizer that works well on the common defect types.

What it does not support:
- Claiming any sensor *causes* failures. The sensors are anonymized, so only a physical
  investigation can confirm a cause.
- Using the prediction model as a reliable early-warning system. On later data, it is close to random.
- Saying the thin scratch patterns are being detected. They are mostly missed.

---

## 5. Setup

You need Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
make install          # installs the project with its extra tools
make test             # should report 30 tests passed
```

## 6. Getting the data

### SECOM sensor data (automatic)

```bash
make data-secom
```

This downloads the SECOM data from the UCI Machine Learning Repository into `data/raw/secom/`. The
download is checked against a stored fingerprint and stops if it doesn't match.

### WM-811K wafer data (manual, needs a free Kaggle account)

This dataset is hosted on Kaggle, so it has to be downloaded by hand.

1. Open https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map and click **Download**.
2. Unzip `archive.zip`. Inside is a file named `LSWMD.pkl`, about 2.1 GB.
3. Place it in the project:
   ```bash
   mkdir -p data/raw/wm811k
   mv /path/to/LSWMD.pkl data/raw/wm811k/
   ```
4. Convert it once. The file was saved with an older version of pandas, so the conversion needs
   pandas 1.x in a separate environment:
   ```bash
   conda create -n wmold python=3.9 pandas=1.3 numpy=1.21 -y
   conda activate wmold
   make wm811k-convert
   conda deactivate
   ```
   This creates `data/raw/wm811k/labeled_wafers.pkl` with 172,950 labeled wafers. You only need
   to do this once.

Data files are never stored in the repository. The `.gitignore` excludes the `data/` folder.

## 7. Running the analysis

```bash
make phase1          # sensor screening
make phase2          # combined sensor patterns
make phase3          # prediction models
make phase4          # stability of the sensor leads
make phase5          # wafer defect patterns (needs step 4 above)
make app             # opens the interactive dashboard at http://localhost:8501
```

Each step saves its results to `reports/`. The dashboard reads those files, so after re-running a
step, refresh the browser to see the new results.

## 8. Project layout

```
src/semiyield/   the analysis code, split into stages
app/             the interactive dashboard
configs/         dataset settings (file sources and expected sizes)
docs/            a model card with full details, and a guided explanation
reports/         results saved by each step
tests/           automated checks (30 tests)
```

## 9. Further reading

- `docs/exposition.md`: a guided, step-by-step explanation of the whole project, with each result
  and what it means.
- `docs/model_card.md`: the technical summary, including all limitations.

## 10. Limitations

- The sensors are anonymized, so a link to failure points to a lead, not a cause.
- The data covers a single period of about four months from 2008, and the factory changed during it.
- The time-based test had only 26 failed lots, so its results are uncertain.
- The wafer-pattern recognizer does not yet report how often a pattern it names is actually correct.
