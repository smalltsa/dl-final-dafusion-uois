# r20 unit 7

- status: DONE
- updated: 2026-12-15 12:22
- GPU: Tesla V100-PCIE-32GB, 32768 MiB, 535.309.01
- code commit: 056dec5ce7decfd9808d315d00f2b36c1297da8a
- return_unit7.tar: 764723200 bytes, md5 f431bd623e25bc42bbf72945f53544b6 (archive created; it is handed in through the team drive, not GitHub)

| run | iterations | last-1000-iter mean loss | first 200 steps vs reference | NaN |
|---|---|---|---|---|
| RGB_s33 | 20000 / 20000 | 4.263 | （沒有參考值，不用比） | 0 |
| DEPTH_s33 | 20000 / 20000 | 8.894 | （沒有參考值，不用比） | 0 |

Dev scores, computed on this card with the shared evaluator (checkpoint chosen on TOD-val, scored on OCID-dev 748 images):

| run | checkpoint | TOD-val OF | OF | BF | P75 | merge | missed | overseg |
|---|---|---|---|---|---|---|---|---|
| RGB_s33 | model_final | 96.52 | 81.45 | 71.86 | 71.30 | 26.47 | 1.33 | 2.75 |
| DEPTH_s33 | model_final | 95.22 | 86.96 | 82.00 | 75.76 | 22.19 | 0.29 | 2.30 |

Exploratory, dev data only (DAF_LOG.md, r20 / r21).
