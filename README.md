# ReviewLab

If a team can inspect 108 of 540 predictions, which ones should it read first?

Open **ReviewLab.html** in a browser. No keys, server or installation required. Pick a shift, adjust the review budget and switch ranking policies. Label a scan and export your decisions before closing the tab. The page replays frozen predictions. The API below scores new inputs.

## When does neighbour support help?

The classifier reads 8×8 digits. Moving an image half a pixel right can leave it confidently wrong. Check whether nearby training examples agree with the predicted digit.

| Seed 42, 108 review slots | Classifier errors | Flagged by confidence | By neighbour support | By hybrid |
|---|---:|---:|---:|---:|
| Clean | 17 | 17 | 15 | 16 |
| Right 0.5 px | 98 | 56 | 87 | 87 |
| Right 1 px | 311 | 79 | 107 | 95 |

On mildly shifted inputs, neighbour support leaves **11 errors in 432 automatic decisions** (2.55%) versus 42 (9.72%) with confidence. Review only flags cases. A human might also get them wrong. No reviewer accuracy or time savings are assumed.

Across ten overlapping stratified splits (seeds 40–49), mean errors flagged under mild shift were 72.0 with support, 71.5 with hybrid and 50.4 with confidence. Clean data favoured confidence (17.7 versus 16.7 for support). For severe shift even the best policy leaves 204 errors on seed 42. Stop automatic acceptance and troubleshoot alignment.

## Can training prevent the failure?

In an exploratory follow-up, tripling only the training set with original, +0.5 and +1 pixel copies cut errors at +0.5 px from 98 to 23. Clean errors rose from 17 to 28 and opposite-direction errors at −0.5 px rose from 98 to 140. The intervention was designed after inspection. Validate on fresh writers and real scanner samples before adopting it. The dashboard retains the original model.

## Reproduce locally

Python 3.12, from the extracted project directory. On Windows activate with .venv\\Scripts\\activate.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
python robustness.py
python prevention.py
python -m unittest -v
node smoke.cjs
python -m uvicorn api:app
```

Node 20+ is only needed for the dashboard logic test. Open http://127.0.0.1:8000/docs to try POST /triage. Alternatively build with `docker build -t reviewlab .` and run `docker run --rm -p 127.0.0.1:8000:8000 reviewlab`. The API trains in memory on start. Keep it local. There is no authentication or persistent review store.

Example client in a second terminal with the same environment active

```python
import httpx
from engine import Recognizer, scan
m = Recognizer()
x = scan(m.x[m.test[:10]], .5)
payload = dict(images=(x*255).round().astype(int).reshape(-1,64).tolist(),
               review_fraction=.2, policy="support")
r = httpx.post("http://127.0.0.1:8000/triage", json=payload)
r.raise_for_status()
print([row for row in r.json()["ranked"] if row["review"]])
```

A request contains 1–512 grayscale scans in row-major order (0 black, 255 white, bright ink). Review count rounds down per batch. API inputs are quantised, while benchmark scores use unrounded source intensities. Small batches can yield zero slots.

## Experiment notes

- Public [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak, via sklearn.load_digits, CC BY 4.0. Replay includes rescaled and translated samples. No employer data. The three conditions reuse the same examples. Splits are stratified by digit, not grouped by writer.
- 1,005 fit samples, 252 calibration, 540 test. Fit logistic regression on intensity values scaled to 0–1. Minimise log loss on calibration logits with one positive temperature. This preserves the predicted class. Calibration loss is an in-sample fit diagnostic and gives no guarantee under shift.
- Rank by lowest calibrated confidence, lowest distance-weighted share of seven neighbours voting for the classifier's label, or lowest mean of the two. Stable input order breaks ties. Zero support can produce many ties. None of the ranking rules use test labels.
- The simulated scan uses linear interpolation with black borders. The severe warning follows the selected scenario. There is no automatic drift detector. Dashboard labels are available locally for retrospective scoring and UI decisions never train the models.
- metrics.json reports a paired 95% percentile interval for extra errors flagged by **hybrid minus confidence**, resampling 540 test rows 1,000 times and reranking each sample. This holds training fixed. sensitivity.csv explores split variation separately. Overlapping splits do not establish independent replication.
- engine.py contains model code, evaluate.py regenerates the HTML and metrics, robustness.py regenerates the split table, prevention.py prints the augmentation experiment. Edit dashboard.html and rebuild. smoke.cjs uses a mock DOM and does not test rendering.
