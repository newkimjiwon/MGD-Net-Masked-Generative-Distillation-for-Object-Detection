# Main Results Comparison

## Default Settings (Conf=0.25)

| Metric | Baseline (Default) | MGD (Default) | Δ (%) |
|--------|-------------------|---------------|-------|
| Precision | 0.701 | 0.649 | -5.2 |
| Recall | 0.453 | 0.465 | +1.2 |
| mAP@0.5 | 0.528 | 0.522 | -0.6 |
| mAP@0.5:0.95 | 0.369 | 0.363 | -0.7 |
| Conf Threshold | 0.25 | 0.25 | - |


## Optimized Settings (Threshold Tuning)

| Metric | Baseline (Tuned) | MGD (Tuned) | Δ (%) |
|--------|------------------|-------------|-------|
| Precision | 0.778 | 0.767 | -1.1 |
| Recall | 0.406 | 0.414 | +0.8 |
| mAP@0.5 | 0.603 | 0.599 | -0.3 |
| mAP@0.5:0.95 | 0.467 | 0.466 | -0.1 |
| Conf Threshold | 0.45 | 0.40 | - |
