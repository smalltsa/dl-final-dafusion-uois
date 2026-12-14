# r20 unit 6

- status: DONE
- updated: 2026-12-14 10:40
- GPU: Tesla V100-PCIE-32GB, 32768 MiB, 535.309.01
- code commit: 056dec5ce7decfd9808d315d00f2b36c1297da8a
- return_unit6.tar: 1379655680 bytes, md5 84fe6c959279cfa4fea9d1c458ef4a7a (archive created; it is handed in through the team drive, not GitHub)

| run | iterations | last-1000-iter mean loss | first 200 steps vs reference | NaN |
|---|---|---|---|---|
| ACP60k_s44 | 60000 / 60000 | 3.505 | LOSS_OK | 0 |
| LDRes60k_s44 | 60000 / 60000 | 3.854 | LOSS_OK | 0 |

Dev scores, computed on this card with the shared evaluator (checkpoint chosen on TOD-val, scored on OCID-dev 748 images):

| run | checkpoint | TOD-val OF | OF | BF | P75 | merge | missed | overseg |
|---|---|---|---|---|---|---|---|---|
| ACP60k_s44 | model_final | 97.71 | 82.15 | 74.63 | 70.99 | 24.36 | 1.64 | 2.29 |
| LDRes60k_s44 | model_final | 98.07 | 87.04 | 82.77 | 77.52 | 20.87 | 0.20 | 1.49 |

Exploratory, dev data only (DAF_LOG.md, r20 / r21).
