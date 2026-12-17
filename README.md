# ML Interview 50 — Visualized

Animated 2-minute explainers for the machine-learning concepts CS graduates
are actually asked about in interviews, online assessments, and face-to-face
loops — built with [Manim](https://www.manim.community/) and Python.

**Watch:** [ML Interview 50 playlist](https://www.youtube.com/playlist?list=PLF7eZXQjIDdc)
on [Algorithms Animated by Megan Ho](https://www.youtube.com/@meganhoalgorithms)

This is a personal study project by Megan Ho. Videos 1–5 are published;
the full 50-topic curriculum is in [CURRICULUM_50.md](CURRICULUM_50.md).
The narration is Kokoro `af_heart`, a generic synthetic English voice —
not Megan's voice and not a clone or imitation of anyone. Examples and
code are original. This project is not affiliated with or endorsed by
any employer or course.

## Published videos

| # | Topic | Watch | Scene code | Narration script |
|---:|---|---|---|---|
| 1 | Bias–Variance Tradeoff | [Video](https://www.youtube.com/watch?v=2Eih6WvK4WM) | [01](scenes/01-bias-variance-tradeoff.py) | [Script](scripts/01-bias-variance-tradeoff.md) |
| 2 | Precision vs Recall | [Video](https://www.youtube.com/watch?v=tzVVUS-ac04) | [02](scenes/02-precision-vs-recall.py) | [Script](scripts/02-precision-vs-recall.md) |
| 3 | Gradient Descent & Learning Rate | [Video](https://www.youtube.com/watch?v=tsXh3uFE1pI) | [03](scenes/03-gradient-descent.py) | [Script](scripts/03-gradient-descent.md) |
| 4 | Train/Validation/Test Split & Data Leakage | [Video](https://www.youtube.com/watch?v=HM5d-S3mEVA) | [04](scenes/04-train-val-test-leakage.py) | [Script](scripts/04-train-val-test-leakage.md) |
| 5 | ROC Curve & AUC | [Video](https://www.youtube.com/watch?v=DriagqAZ-Pk) | [05](scenes/05-roc-auc.py) | [Script](scripts/05-roc-auc.md) |

## What each video includes

- The interview question, stated up front.
- Plain-English intuition, then the mechanism animated — not just the answer.
- One trap interviewers probe.
- The formula or short Python behind it.
- A one-line recap and a likely follow-up question.

## Render a scene yourself

```powershell
pip install -r requirements.txt
cd scenes
manim -pqh --frame_rate 30 01-bias-variance-tradeoff.py BiasVarianceVideo
```

Scene files are self-contained and need no LaTeX. Rendering produces the
silent captioned animation; the published videos add the disclosed
synthetic narration described above.

## Licence

MIT — see [LICENSE](LICENSE).
