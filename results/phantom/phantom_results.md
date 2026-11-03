# Phantom test: known 50% narrowing, 0.4 mm voxels, scanner-like blur

12 random orientations. Error = |measured - 50| percentage points.

| Method | Mean abs error (pp) | Max abs error (pp) | Diameter RMSE (mm) | Jitter (mm) | False lesions / case |
|---|---|---|---|---|---|
| naive | 3.03 | 6.50 | 0.068 | 0.077 | 0.00 |
| upgraded | 0.82 | 1.80 | 0.029 | 0.047 | 0.00 |

Per case:

| Seed | Naive % | Upgraded % |
|---|---|---|
| 0 | 52.1 | 49.1 |
| 1 | 53.4 | 48.4 |
| 2 | 56.5 | 49.8 |
| 3 | 50.4 | 48.2 |
| 4 | 51.5 | 50.3 |
| 5 | 50.9 | 48.6 |
| 6 | 53.5 | 49.6 |
| 7 | 55.5 | 49.6 |
| 8 | 52.2 | 50.1 |
| 9 | 55.9 | 48.5 |
| 10 | 52.0 | 49.7 |
| 11 | 52.5 | 49.0 |