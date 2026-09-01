# E1 independent defect audit

Status: **ITERATE**. Selected safe fallback: **D0**.

The fixed gates remain event recall >= 0.90, false alarms <= 0.25 per campaign-day, and median delay <= 96 intervals. D0 measured recall 0.8600, false alarms 0.1771, and median delay 42.0.

The audit found one reporting/selection defect: the prior fallback minimized false alarms a second time after satisfying the hard safety constraint, which selected a nearly inert detector. The corrected fallback keeps the threshold fixed and maximizes recall inside the safe set, matching the calibration fallback. No detector, feature, threshold, or hyperparameter changed, and the CUDA tournament was not rerun.

No further independently justified implementation defect or omitted D0-D5 detector was found. Further tuning from the observed dev result would be dev-set overfitting, so the negative generalization result is preserved.
