# r20 unit 2

- status: DONE
- updated: 2026-12-13 14:06
- GPU: Tesla V100-PCIE-32GB, 32768 MiB, 535.309.01
- code commit: 056dec5ce7decfd9808d315d00f2b36c1297da8a
- return_unit2.tar: 1379655680 bytes, md5 8a476daa5e7dc36347bae72fc9e9dc54 (archive created; it is handed in through the team drive, not GitHub)

| run | iterations | last-1000-iter mean loss | first 200 steps vs reference | NaN |
|---|---|---|---|---|
| A60k_s44 | 60000 / 60000 | 3.354 | LOSS_OK | 0 |
| LDResCP60k_s44 | 60000 / 60000 | 4.391 | LOSS_OK | 0 |

Dev scores, computed on this card with the shared evaluator (checkpoint chosen on TOD-val, scored on OCID-dev 748 images):

| run | checkpoint | TOD-val OF | OF | BF | P75 | merge | missed | overseg |
|---|---|---|---|---|---|---|---|---|
| A60k_s44 | model_final | 98.05 | 80.06 | 71.48 | 65.19 | 31.86 | 1.62 | 2.34 |
| LDResCP60k_s44 | model_0044999 | 98.08 | 85.69 | 80.83 | 75.47 | 21.81 | 0.38 | 1.98 |

Exploratory, dev data only (DAF_LOG.md, r20 / r21).
