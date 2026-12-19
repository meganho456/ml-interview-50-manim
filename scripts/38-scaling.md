# ML Interview 50 #38 — Scaling: Standardization vs Normalization

Voice: Kokoro af_heart, speed 1.0 — generic synthetic voice, not Megan's voice and not a clone of it. Synthetic-voice disclosure to keep in the video description.

## Narration segments

01. (start 0.20s, 13.25s, 28 words) Income in dollars, age in years: raw numbers let income shout while age whispers. Scaling puts features on comparable footing, but standardization and normalization are not interchangeable choices.

02. (start 13.85s, 11.88s, 31 words) Take a query aged thirty, earning fifty thousand. Candidate A is one year older but twenty thousand richer; B is twenty years older, only one thousand richer. Raw distance picks B.

03. (start 26.12s, 12.10s, 29 words) Divide each difference by that feature's standard deviation, and the verdict flips: A becomes the nearest neighbour. Distance-based models see scale, not meaning, so units must not decide neighbours.

04. (start 38.58s, 12.99s, 30 words) Standardization subtracts the mean and divides by the standard deviation. The result has mean zero and standard deviation one, but it is unbounded: three means three standard deviations above average.

05. (start 51.97s, 12.63s, 30 words) Min-max normalization subtracts the minimum and divides by the range, squeezing training values into zero to one. New values beyond the training range can land outside, unless you clip them.

06. (start 64.99s, 11.56s, 29 words) Its weakness is outliers. With values ten through eighteen plus one hundred, eighteen maps to only zero point zero nine, so ordinary differences get squashed into a tiny corner.

07. (start 76.95s, 12.54s, 28 words) Robust scaling uses the median and interquartile range instead. The outlier still lands far away, but ordinary values keep useful spacing because the median and quartiles barely move.

08. (start 89.88s, 13.46s, 28 words) Scale for k nearest neighbours, support vector machines, neural networks, regularized linear models, and P C A. Their distances, margins, gradients, and penalties all compare feature magnitudes directly.

09. (start 103.74s, 11.99s, 29 words) Decision trees usually do not need scaling: their splits only use ordering, which monotonic scaling preserves. Whatever scaler you choose, fit it on training data only, or information leaks.

10. (start 116.13s, 12.37s, 29 words) Recap: standardize by default, normalize for a bounded range without outliers, and go robust with heavy tails. Follow-up: your test set has an income far beyond training. What breaks?


## Manifest

- Scene: `ml38_scaling.py` (Manim 0.19.1, no LaTeX), navy #0B1020 palette, kicker "ML INTERVIEW 50 • #38", caption on every beat, 10 segments.
- Timing: SEG = segment duration − 0.2s; 0.6s clear between scenes; mux starts = MARK + 0.2s. MARKS (final render): 0.00, 13.65, 25.92, 38.38, 51.77, 64.79, 76.75, 89.68, 103.54, 115.93No tempo change (speed 1.0 throughout).
- Accuracy: all printed numbers computed with numpy in the scene file from original toy data (8 invented people: ages 22–60, incomes $32k–$120k; age mean 39.0/sd 12.8, income mean $65,875/sd $27,336). Raw distances d(Q,A)=20,000 vs d(Q,B)=1,000 (B nearest); standardized 0.74 vs 1.56 (A nearest). Outlier set [10,12,14,16,18,100]: min-max sends 18→0.09; z-scores of ordinary values −0.52…−0.29; robust (median 15, Q1 12.5, Q3 17.5, IQR 5.0) sends ordinary values to −1.0…+0.6 and 100→17. Test income $150k min-max → 1.34 (outside [0,1]). Tree split income>50,000 ⇔ z>−0.58.
- Schematic (flagged on screen): title raw-magnitude bar heights; loss-contour ellipses/circles in scene 08. Everything else is computed.
- Audio: two-pass loudnorm I=-16 LUFS, TP=-1.5, AAC 160k/48kHz.
- Imperfections: pronunciation unverified (no listening pass); "P C A" and "k nearest neighbours" spelled for TTS. Draft contact sheet showed title/table/robust-label overflows, fixed before final render; final contact sheet regenerated from the final render for verification. Segment 01 first synth attempt was OOM-killed under parallel load; segment 01 was completed and reused on retry (all 10 segments present, durations probed).
