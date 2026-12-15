# r20 unit 4

- status: DONE
- updated: 2026-12-15 09:32
- GPU: Tesla V100-PCIE-32GB, 32768 MiB, 535.309.01
- code commit: 056dec5ce7decfd9808d315d00f2b36c1297da8a
- return_unit4.tar: 1379665920 bytes, md5 ed9be90cad049e971290ae59fb991b1d (archive created; it is handed in through the team drive, not GitHub)

| run | iterations | last-1000-iter mean loss | first 200 steps vs reference | NaN |
|---|---|---|---|---|
| ACP60k_s11 | 60000 / 60000 | 3.779 | LOSS_OK | 0 |
| LDRes60k_s11 | 60000 / 60000 | 3.809 | LOSS_OK | 0 |

Dev scores, computed on this card with the shared evaluator (checkpoint chosen on TOD-val, scored on OCID-dev 748 images):

| run | checkpoint | TOD-val OF | OF | BF | P75 | merge | missed | overseg |
|---|---|---|---|---|---|---|---|---|
| ACP60k_s11 | model_final | 97.56 | 79.81 | 72.60 | 71.15 | 24.09 | 1.17 | 2.79 |
| LDRes60k_s11 | model_final | 98.10 | 87.14 | 83.54 | 77.31 | 20.85 | 0.31 | 1.93 |

Exploratory, dev data only (DAF_LOG.md, r20 / r21).
