# r20 unit 9

- status: DONE
- updated: 2026-12-15 21:53
- GPU: Tesla V100-PCIE-32GB, 32768 MiB, 535.309.01
- code commit: 056dec5ce7decfd9808d315d00f2b36c1297da8a
- return_unit9.tar: 1370931200 bytes, md5 34cae6e4548268d6cba0ce3bf7a2f213 (archive created; it is handed in through the team drive, not GitHub)

| run | iterations | last-1000-iter mean loss | first 200 steps vs reference | NaN |
|---|---|---|---|---|
| A_s55 | 20000 / 20000 | 4.044 | （沒有參考值，不用比） | 0 |
| LDResCP_s55 | 20000 / 20000 | 5.234 | （沒有參考值，不用比） | 0 |

Dev scores, computed on this card with the shared evaluator (checkpoint chosen on TOD-val, scored on OCID-dev 748 images):

| run | checkpoint | TOD-val OF | OF | BF | P75 | merge | missed | overseg |
|---|---|---|---|---|---|---|---|---|
| A_s55 | model_0014999 | 96.83 | 80.77 | 71.56 | 70.10 | 26.03 | 1.66 | 2.63 |
| LDResCP_s55 | model_final | 97.10 | 88.07 | 84.06 | 81.59 | 16.47 | 0.20 | 1.80 |

Exploratory, dev data only (DAF_LOG.md, r20 / r21).
