# Key Findings Summary

| Finding | Baseline | MGD | Advantage |
|---------|----------|-----|-----------|
| Baseline Sweet Spot | Conf=0.30, mAP50=0.604 | - | Baseline |
| MGD Sweet Spot | - | Conf=0.40, mAP50-95=0.466 | MGD |
| Precision at Conf=0.4 | 0.758 | 0.767 | MGD |
| Recall at Conf=0.4 | 0.421 | 0.414 | Baseline |
| mAP@0.5 at Conf=0.4 | 0.602 | 0.599 | Baseline |
| mAP@0.5:0.95 at Conf=0.4 | 0.465 | 0.466 | MGD |


## Interpretation

- **Baseline**: Optimal at Conf=0.3, balanced detection
- **MGD**: Optimal at Conf=0.4, high-confidence precision
- **MGD Strength**: Higher precision at Conf=0.4 (0.767 vs 0.757)
- **Baseline Strength**: Higher recall at lower thresholds
