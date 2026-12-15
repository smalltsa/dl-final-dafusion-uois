# r20 unit 8

- status: DONE
- updated: 2026-12-15 16:38
- GPU: Tesla V100-PCIE-32GB, 32768 MiB, 535.309.01
- code commit: 056dec5ce7decfd9808d315d00f2b36c1297da8a
- return_unit8.tar: 1036011520 bytes, md5 259725f7e2d67a8e0c78a28a9621ce34 (archive created; it is handed in through the team drive, not GitHub)

| run | iterations | last-1000-iter mean loss | first 200 steps vs reference | NaN |
|---|---|---|---|---|
| RGB_s22 | 20000 / 20000 | 4.415 | （沒有參考值，不用比） | 0 |
| NODS_s22 | 20000 / 20000 | 4.234 | （沒有參考值，不用比） | 0 |

Dev scores, computed on this card with the shared evaluator (checkpoint chosen on TOD-val, scored on OCID-dev 748 images):

| run | checkpoint | TOD-val OF | OF | BF | P75 | merge | missed | overseg |
|---|---|---|---|---|---|---|---|---|
| RGB_s22 | model_final | 96.40 | 80.96 | 71.89 | 71.69 | 26.05 | 1.48 | 3.01 |
| NODS_s22 | model_final | 96.69 | 79.79 | 69.91 | 68.46 | 26.74 | 1.91 | 3.11 |

Exploratory, dev data only (DAF_LOG.md, r20 / r21).
