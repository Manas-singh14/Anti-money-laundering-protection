# AML Alert Triage Copilot

An end-to-end system that flags high-risk transactions, classifies the specific money-laundering pattern an account resembles, and drafts a grounded, factual alert narrative — built to address a real, expensive bottleneck in financial compliance: analysts spend more time writing documentation than investigating.

## The problem

Anti-money-laundering (AML) transaction monitoring generates large volumes of alerts, the overwhelming majority of which are false positives. Every alert still requires a human analyst to investigate and, when warranted, write a formal narrative explaining the flag for regulators. This project builds the components that would let an analyst spend their time reviewing instead of drafting from scratch.

## What this system does

1. **Scores transaction risk** using a classifier trained on graph/behavioral features (account degree, fan-out/fan-in ratios, pass-through behavior, burst velocity) — not naive per-transaction rules.
2. **Classifies which laundering typology** (Fan-Out, Fan-In, Cycle, Gather-Scatter, Scatter-Gather, Stack, Bipartite, Random) a flagged account structurally resembles.
3. **Drafts a grounded narrative** explaining the flag, citing only real model outputs (SHAP-derived contributing factors, the actual typology definition) — never inventing details.

## Dataset

[IBM Transactions for Anti-Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) — HI-Small variant, built by IBM Research and ETH Zurich's AMLworld simulator. ~5.08M transactions across ~515K accounts, 5,177 labeled laundering transactions (0.1% positive rate), with a companion file labeling 370 known laundering pattern groups across 8 typologies.

## Results

| Component | Result |
|---|---|
| Stage 1 — binary risk classifier (XGBoost) | PR-AUC 0.085 (~76x random baseline). Precision@50 = 92%, Precision@100 = 81% |
| Stage 2 — typology classifier (logistic regression, 5-fold CV) | Macro F1 0.65 across 8 classes, 363 labeled pattern-group examples |
| Narrative layer | Grounded generation (Groq Llama-3.3-70B), verified to avoid fabricating facts |

**What Precision@50 = 92% actually means:** if an analyst team reviewed only the top 50 highest-risk-flagged accounts from this model, 46 of them would be genuine laundering cases. That's the core business case — a high-trust top layer that dramatically cuts wasted investigation time on false positives.

## Data-quality issues found and fixed along the way

This project involved real, non-trivial data engineering, not just fitting a model to clean data:

- **A single bank ID (Bank 70)** was identified as a simulator settlement/infrastructure artifact — 15 accounts responsible for hundreds of thousands of transactions and tens of billions in volume, which would have dominated every distribution if left in. Excluded from all account-level features.
- **All amounts were normalized to USD** across 15 currencies (previously being summed together as if interchangeable — a bug caught before it reached the model).
- **A synthetic-data artifact was identified and controlled for**: `Payment Format` (ACH specifically) is used in 86.6% of labeled laundering transactions vs. 11.75% of legitimate ones in this dataset — almost certainly a scripting artifact of the pattern generator, not a real-world truth. Excluded from the feature set so the model couldn't rely on this shortcut, forcing it to learn genuine structural signal instead.
- **A background-traffic artifact in the last 8 days of the dataset** was found and the affected window excluded from train/test, after confirming (via a legit-vs-laundering volume breakdown) that it reflected the simulator's traffic generator stopping, not a real laundering spike.
- **A feature-design flaw in Stage 2** was found and fixed: the same account can be the "hub" of multiple, structurally different laundering pattern groups. Initial global (whole-history) features produced contradictory training labels for the same input; fixed by computing features locally, within each specific pattern-group's subgraph.

## Known limitations (documented, not hidden)

- FX conversion uses static Sept-2022 approximate rates, not a historical daily-rate table.
- ~38% of laundering transactions in this dataset don't match any of the 8 named typologies — Stage 2 only covers the labeled subset; a real deployment would need a complementary anomaly-detection layer for the rest.
- Stage 1's raw probability outputs are well-ranked but poorly calibrated (a known consequence of `scale_pos_weight` reweighting under severe class imbalance) — PR-AUC and Precision@k are unaffected, but a literal "risk score: X%" display would need Platt/isotonic calibration first.
- Stage 2 struggles specifically with the Bipartite typology (which has no true dominant hub by mathematical definition) and with two-phase patterns (Scatter-Gather/Gather-Scatter can resemble their dominant single-phase half) — both are understood, explainable failure modes, not unexplained noise.
- The narrative layer uses direct dictionary lookup instead of embedding-based retrieval for its 8-document typology knowledge base — a deliberate, tested simplification (embedding similarity was tested and found unreliable at this small, jargon-dense corpus size), not a placeholder for "real" RAG.

## Tech stack

pandas, NumPy, NetworkX, XGBoost, scikit-learn, SHAP, Groq API (Llama-3.3-70B), sentence-transformers (evaluated, ultimately not used in the final retrieval design — see limitations).

## Next steps

- Probability calibration for Stage 1
- FastAPI wrapper around the full pipeline
- Streamlit/HF Space demo (raw alert vs. AI-drafted narrative, side by side)
