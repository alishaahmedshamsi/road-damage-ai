# Data versions

The image files live in the private Kaggle dataset `alishashamsi/road-damage-data`
(next to the GPU). This folder holds their DVC fingerprints, so every model can be
traced to the exact data it was trained and tested on.

| Data version | Kaggle dataset version | Set | Images | DVC md5 |
|---|---|---|---|---|
| data-v1 | 1 | v1 (Japan, 3,400 train + 600 val) | 3,962 unique | d9eadfb3642833395c44906eee2ea85c |
| data-v1 | 1 | v2 (India, drift data) | 1,500 | a6cfb8fe0b0f9ee49e84a2cacbb3e1fe |
| data-v1 | 1 | holdout (Japan + India, fixed) | 1,212 | afcd3b460548e4843782ce3f371b4626 |

Created by `pipelines/prepare_data_kaggle.ipynb` (seed 42). All three sets passed
`src/validate.py` with 0 bad files.
