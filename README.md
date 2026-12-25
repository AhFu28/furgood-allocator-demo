# FurGood Allocator — public B1 demo

Static synthetic demo for the PetFinder.my AI Fur Good hackathon.
Serve over HTTP: `python3 -m http.server 8000`.

This public build intentionally runs the **B1 heuristic only**:
days waiting (max 40) + urgency (25) + funding-gap share (20) +
profile incompleteness (15), with an exposure floor, human override,
audit log, and donation-pool allocation sandbox. Zero predictive
claim. No money moves.

Data: 12 invented synthetic animals. Not PetFinder.my data, not real
animals, no competition rows/photos/identifiers, no data collection.

Trained scorer weights are **not included** in this public package.
Model evidence (transparent logistic Platt-calibrated long-stay proxy,
PR-AUC 0.6574; GBM grouped PR-AUC 0.6822 notebook evidence) belongs in
the attached Kaggle notebook and writeup, pending host clarification
on publicly hosting derived weights.

AI assistance disclosure: code and documentation were prepared with AI
assistance (Muse Spark via Muse) and reviewed before publication.
No code was copied from another competition entry.

License: MIT for this demo code. Competition data remains subject to
the competition rules; no competition data is included here.
