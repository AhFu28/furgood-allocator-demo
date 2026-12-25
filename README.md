# FurGood Allocator — public model demo

Static synthetic demo for the PetFinder.my AI Fur Good hackathon.
Serve over HTTP: `python3 -m http.server 8000`.

Model mode loads `scorer.json` in-browser: 375 logistic-regression
coefficients plus Platt calibration for a long-stay proxy
(`AdoptionSpeed >= 3`), no photo/video/fee inputs, not true
length-of-stay and not a prediction for an individual animal.
Board blend judgement weights: model 40, waiting 25, urgency 15,
funding gap 12, profile incompleteness 8. Exposure floor, human
override, audit log, and donation-pool allocation sandbox included.
No money moves.

Host clarification: competition Discussion threads 772167 and 772183
state embedded model coefficients / trained weights in a public demo
are fine provided the underlying competition data is not offered for
public download, with deployment explained in the writeup. This repo
contains no competition rows, photos, identifiers, or raw dataset.
Demo animals are 12 invented synthetic records.

Evidence: demo logistic outer-OOF PR-AUC 0.6574, recall@top20 0.2877,
calibration max decile gap 0.025086, rescuer-grouped base 0.6504.
GBM grouped PR-AUC 0.6822 is notebook evidence only. If scorer.json
is absent or invalid, the page falls back to a labelled B1 heuristic
with zero predictive claim.

AI assistance disclosure: code and documentation were prepared with
AI assistance (Muse Spark via Muse) and reviewed before publication.
No code was copied from another competition entry.

License: MIT for this demo code. Competition data remains subject to
the competition rules; no competition data is included here.
