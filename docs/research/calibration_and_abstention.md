# Calibration and Abstention

Prerequisites: logits, sigmoid/softmax, held‑out validation.

TL;DR: Calibrate probabilities (temperature or Platt) on validation data. Choose an abstain threshold from reliability curves to control risk. Monitor coverage and error tradeoffs.

## Methods
- Temperature scaling: optimize temperature T to minimize NLL.
- Platt scaling: fit sigmoid parameters on logits for binary/one‑vs‑rest.

## Choosing thresholds
- Sweep thresholds; pick operating point for desired coverage with low FPR.
- Re‑evaluate after ontology updates or distribution shifts.

## References
- Guo et al., “On Calibration of Modern Neural Networks”
- Platt (1999), Probabilistic Outputs for SVMs


