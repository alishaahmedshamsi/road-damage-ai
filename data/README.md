# Data versions

The image files live in the private Kaggle dataset `alishashamsi/road-damage-data`
(one zip per set, next to the GPU). This folder holds their DVC fingerprints, so every
model can be traced to the exact data it was trained and tested on. The training
workflow logs these hashes with every MLflow run.

| Data version | Kaggle dataset version | Set | Images | DVC md5 |
|---|---|---|---|---|
| data-v1 | 1 | v1 (Japan roads, 3,400 train + 600 val) | 4,000 | 3dfae0bdc22416a09b9fbdae6c1d1d5d |
| data-v1 | 1 | v2 (India roads, drift data) | 1,500 | 83be26bfc57148bd07042e72c249fb5e |
| data-v1 | 1 | holdout (Japan + India, fixed) | 1,186 | 7de06975d80e172c415d49c20b688186 |

Created by `pipelines/prepare_data_kaggle.ipynb` (seed 42, duplicate file names removed).
All three sets passed `src/validate.py` with 0 bad files.
