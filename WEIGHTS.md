# AD-DIAG E6 reliability critic

The E6 critic estimates the probability that a diagnosis is correct before an incident is sent for review. The download contains the eight-feature logistic model and its fitted probability calibrator.

## Files and integrity

The source digest matches the [reliability dataset manifest](artifacts/manifests/reliability_dataset.json). `critic.json` contains coefficient vectors, intercepts, ordered input names and the digest. The second logistic model takes the first model's probability. The release includes no incident records or pickled objects.

Download [ad-diag-weights-v1.zip](https://github.com/ReviveCoding/ad-diag/releases/download/critic-weights-v1/ad-diag-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/ad-diag/releases/download/critic-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/ad-diag-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Python 3.10 or newer is sufficient. The default example uses zeros to check the calculation and should return a calibrated probability of 0.02907359. For a real replay pass one JSON object whose keys match the feature list in `critic.json`.

~~~sh
python infer_critic.py weights/critic.json
python infer_critic.py weights/critic.json --row incident.json
~~~

To reproduce the Brier score, use the original `meta_calibration_agent_reliability.parquet` in `artifacts/experiments/E6/`. Pandas and a Parquet engine are required only for conversion.

~~~sh
python - <<'PY'
import json
import pandas as pd
keys = json.load(open('weights/critic.json'))['features']
rows = pd.read_parquet('artifacts/experiments/E6/meta_calibration_agent_reliability.parquet')
rows[keys + ['correct']].to_json('eval.jsonl', orient='records', lines=True, double_precision=15)
PY
python infer_critic.py weights/critic.json --evaluate eval.jsonl
~~~

Compare with [the E6 output](artifacts/experiments/E6/result.json). The offline score uses the mean squared difference between calibrated probability and the binary correctness label.

## Verification scope

On all 600 archived meta-calibration incidents the exported scorer reproduced the Brier score of 0.000649987. The two-stage calculation matched the fitted estimators on 512 numerical checks within 2e-16. This is a calibration result. E6 did not access the final split. With equal review capacity, C5 had a lower recovery ratio than B2.
