| Axis                    | Point            | Method            | OOM (Actual)   | OOM on 24GiB?   |   Peak GPU (GiB) |   Live Vis KV (GiB) |   CPU Shelf (GiB) |   Host RSS (GiB) |   Avg Acc (%) |
|-------------------------|------------------|-------------------|----------------|-----------------|------------------|---------------------|-------------------|------------------|---------------|
| Axis1_Images            | M=1, T=3, BS=1   | Full Cache        | False          | False           |           15.753 |               0.053 |             0     |             5.05 |         95.83 |
| Axis1_Images            | M=1, T=3, BS=1   | Ours Frozen (Std) | False          | False           |           15.758 |               0.013 |             0.045 |             5.05 |         95.83 |
| Axis1_Images            | M=4, T=3, BS=1   | Full Cache        | False          | False           |           15.973 |               0.209 |             0     |             5.05 |         95.83 |
| Axis1_Images            | M=4, T=3, BS=1   | Ours Frozen (Std) | False          | False           |           16.111 |               0.052 |             0.179 |             5.05 |         95.83 |
| Axis1_Images            | M=8, T=3, BS=1   | Full Cache        | False          | False           |           16.408 |               0.424 |             0     |             5.05 |         95.83 |
| Axis1_Images            | M=8, T=3, BS=1   | Ours Frozen (Std) | False          | False           |           16.651 |               0.105 |             0.362 |             5.05 |         62.5  |
| Axis1_Images            | M=12, T=3, BS=1  | Full Cache        | False          | False           |           16.853 |               0.636 |             0     |             5.05 |         33.33 |
| Axis1_Images            | M=12, T=3, BS=1  | Ours Frozen (Std) | False          | False           |           17.193 |               0.158 |             0.544 |             5.66 |         33.33 |
| Axis1_Images            | M=16, T=3, BS=1  | Full Cache        | False          | False           |           17.286 |               0.847 |             0     |             5.66 |         33.33 |
| Axis1_Images            | M=16, T=3, BS=1  | Ours Frozen (Std) | False          | False           |           17.767 |               0.21  |             0.724 |             5.66 |         33.33 |
| Axis1_Images            | M=20, T=3, BS=1  | Full Cache        | False          | False           |           17.734 |               1.056 |             0     |             5.66 |         33.33 |
| Axis1_Images            | M=20, T=3, BS=1  | Ours Frozen (Std) | False          | False           |           18.291 |               0.262 |             0.903 |             7.35 |         33.33 |
| Axis2_Turns             | M=4, T=3, BS=1   | Full Cache        | False          | False           |           15.973 |               0.209 |             0     |             7.35 |         95.83 |
| Axis2_Turns             | M=4, T=3, BS=1   | Ours Frozen (Std) | False          | False           |           16.111 |               0.052 |             0.179 |             7.35 |         95.83 |
| Axis2_Turns             | M=4, T=10, BS=1  | Full Cache        | False          | False           |           16.209 |               0.209 |             0     |             7.35 |         88.75 |
| Axis2_Turns             | M=4, T=10, BS=1  | Ours Frozen (Std) | False          | False           |           16.389 |               0.052 |             0.179 |             7.35 |         87.15 |
| Axis2_Turns             | M=4, T=20, BS=1  | Full Cache        | False          | False           |           16.23  |               0.209 |             0     |             7.35 |         83.75 |
| Axis2_Turns             | M=4, T=20, BS=1  | Ours Frozen (Std) | False          | False           |           16.391 |               0.052 |             0.179 |             7.35 |         87.95 |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=1  | Full Cache        | False          | False           |           16.851 |               0.636 |             0     |             7.35 |          0    |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=1  | Ours Frozen (Std) | False          | False           |           17.193 |               0.157 |             0.544 |             7.35 |          0    |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=4  | Full Cache        | False          | False           |           20.742 |               2.541 |             0     |             7.35 |         75    |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=4  | Ours Frozen (Std) | False          | False           |           18.268 |               0.629 |             2.172 |             9.8  |         62.5  |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=8  | Full Cache        | False          | True            |           25.943 |               5.085 |             0     |             9.8  |         81.25 |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=8  | Ours Frozen (Std) | False          | False           |           20.032 |               1.26  |             4.348 |            13.06 |         75    |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=16 | Full Cache        | False          | True            |           36.375 |              10.194 |             0     |            13.06 |         87.5  |
| Axis3_ConcurrentBS_M12  | M=12, T=2, BS=16 | Ours Frozen (Std) | False          | False           |           23.096 |               2.525 |             8.716 |            19.59 |         81.25 |
| Axis3b_ConcurrentBS_M20 | M=20, T=2, BS=4  | Full Cache        | False          | True            |           24.223 |               4.232 |             0     |            19.59 |         75    |
| Axis3b_ConcurrentBS_M20 | M=20, T=2, BS=4  | Ours Frozen (Std) | False          | False           |           19.972 |               1.048 |             3.619 |            24.49 |         62.5  |
| Axis3b_ConcurrentBS_M20 | M=20, T=2, BS=8  | Full Cache        | False          | True            |           32.94  |               8.486 |             0     |            24.49 |         81.25 |
| Axis3b_ConcurrentBS_M20 | M=20, T=2, BS=8  | Ours Frozen (Std) | False          | False           |           22.801 |               2.102 |             7.255 |            31.02 |         68.75 |
| Axis3b_ConcurrentBS_M20 | M=20, T=2, BS=12 | Full Cache        | False          | True            |           41.627 |              12.743 |             0     |            31.02 |         87.5  |
| Axis3b_ConcurrentBS_M20 | M=20, T=2, BS=12 | Ours Frozen (Std) | False          | True            |           25.014 |               3.157 |            10.895 |            37.55 |         70.83 |
