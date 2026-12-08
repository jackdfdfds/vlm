| Trigger Budget    | Refresh Policy                           | Dir-Routed Recall@K (95% CI %)   | Oracle-Refresh Recall@K (95% CI %)   | vs Fixed-Interval                         |
|-------------------|------------------------------------------|----------------------------------|--------------------------------------|-------------------------------------------|
| 5% (~29.4 steps)  | Turn-Prefill Only (0 refreshes)          | 31.59 ± 0.97                     | 31.59 ± 0.97                         | -                                         |
| 5% (~29.4 steps)  | Random Step Trigger (5%)                 | 36.86 ± 0.85                     | 40.29 ± 0.79                         | -                                         |
| 5% (~29.4 steps)  | Fixed-Interval Trigger (5%)              | 37.51 ± 0.84                     | 40.89 ± 0.74                         | Baseline                                  |
| 5% (~29.4 steps)  | Raw Entropy H_t Trigger (5%, t->t+1)     | 38.09 ± 0.85                     | 41.99 ± 0.78                         | Dir +0.58 pp (p=0.0009995)                |
| 5% (~29.4 steps)  | EMA Excess Entropy Trigger (5%, t->t+1)  | 38.07 ± 0.86                     | 41.86 ± 0.79                         | Dir +0.55 pp (p=0.0004998) | Ora +0.98 pp |
| 5% (~29.4 steps)  | Every-Step Refresh (100% Upper Bound)    | 69.30 ± 0.80                     | 100.00 ± 0.00                        | -                                         |
| 10% (~58.8 steps) | Turn-Prefill Only (0 refreshes)          | 31.59 ± 0.97                     | 31.59 ± 0.97                         | -                                         |
| 10% (~58.8 steps) | Random Step Trigger (10%)                | 40.86 ± 0.84                     | 46.15 ± 0.75                         | -                                         |
| 10% (~58.8 steps) | Fixed-Interval Trigger (10%)             | 42.19 ± 0.84                     | 47.64 ± 0.73                         | Baseline                                  |
| 10% (~58.8 steps) | Raw Entropy H_t Trigger (10%, t->t+1)    | 42.36 ± 0.84                     | 48.12 ± 0.74                         | Dir +0.17 pp (p=0.1899)                   |
| 10% (~58.8 steps) | EMA Excess Entropy Trigger (10%, t->t+1) | 42.32 ± 0.84                     | 48.10 ± 0.76                         | Dir +0.13 pp (p=0.3508) | Ora +0.46 pp    |
| 10% (~58.8 steps) | Every-Step Refresh (100% Upper Bound)    | 69.30 ± 0.80                     | 100.00 ± 0.00                        | -                                         |
