# Prospective chute study

## Signed transverse-force pilot

The tuning packing was 1103. The selected amplitude was 0.040. Half-amplitude response resolved: False. Agreement between amplitudes: True.

The odd velocity signal is half the difference between the signed arms. The even signal is the mean of the signed arms minus the zero arm. Loop uncertainty is the descriptive standard error of the eight paired time blocks within each parent.

14 of 14 branches passed both stationarity screens. On the held parents, 2 loop responses exceeded two block standard errors. The tensor scalar model predicted the sign of 2 of those responses.

| Seed | Geometry | Amplitude | All arms stationary | Odd (mm/s) | Even (mm/s) | Left gain (mm²/s) | Right gain (mm²/s) | Parent–zero RMSE (mm/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1103 | 32×23 | 0.04 | True | 0.419 | 0.788 | -7.71 ± 34.38 | 25.33 ± 52.44 | 0.839 |
| 1103 | 32×23 | 0.02 | True | 0.341 | 0.615 | 23.82 ± 87.69 | 34.88 ± 75.71 | 0.839 |
| 1123 | 32×23 | 0.04 | True | 0.345 | 0.916 | 12.49 ± 39.86 | 3.94 ± 19.78 | 0.838 |
| 1151 | 48×23 | 0.04 | True | 0.887 | 0.861 | -187.30 ± 57.52 | 103.53 ± 112.60 | 1.060 |
| 1171 | 48×23 | 0.04 | True | 0.995 | 0.779 | -202.82 ± 86.76 | 42.00 ± 92.60 | 0.938 |

| Seed | Amplitude | Response model | RMSE (mm/s per amplitude) | Symmetric minimum eigenvalue |
| --- | --- | --- | --- | --- |
| 1103 | 0.04 | refit scalar | 6.731 | 3.13e-05 |
| 1103 | 0.04 | tensor scalar | 6.728 | 3.05e-05 |
| 1103 | 0.04 | refit tangent | 6.731 | 3.13e-05 |
| 1103 | 0.04 | tensor tangent | 6.728 | 3.05e-05 |
| 1103 | 0.02 | refit scalar | 20.872 | 3.13e-05 |
| 1103 | 0.02 | tensor scalar | 20.729 | 3.05e-05 |
| 1103 | 0.02 | refit tangent | 20.872 | 3.13e-05 |
| 1103 | 0.02 | tensor tangent | 20.739 | 3.05e-05 |
| 1123 | 0.04 | refit scalar | 6.622 | 3.13e-05 |
| 1123 | 0.04 | tensor scalar | 6.595 | 3.06e-05 |
| 1123 | 0.04 | refit tangent | 6.622 | 3.13e-05 |
| 1123 | 0.04 | tensor tangent | 6.600 | 3.06e-05 |
| 1151 | 0.04 | refit scalar | 16.537 | 1.73e-05 |
| 1151 | 0.04 | tensor scalar | 16.506 | 1.71e-05 |
| 1151 | 0.04 | refit tangent | 16.537 | 1.73e-05 |
| 1151 | 0.04 | tensor tangent | 16.505 | 1.71e-05 |
| 1171 | 0.04 | refit scalar | 17.808 | 1.74e-05 |
| 1171 | 0.04 | tensor scalar | 17.872 | 1.72e-05 |
| 1171 | 0.04 | refit tangent | 17.808 | 1.74e-05 |
| 1171 | 0.04 | tensor tangent | 17.868 | 1.72e-05 |

## Blind geometry transfer

The ten-model roster was frozen before the six DEM jobs at 2026-12-05T15:16:33.177025+00:00.
All runs used the same contact material, periodic drive and slope. The new width–depth pairs test geometry transfer. The dimensionless transverse RMSE is weighted equally across geometries and packings within each geometry.

| Run | Attempt | Scalar stationary | Transverse stationary |
| --- | --- | --- | --- |
| blind_chute_w28_h33_s1201 | 1 | True | True |
| blind_chute_w28_h33_s1213 | 1 | True | True |
| blind_chute_w52_h33_s1223 | 1 | True | True |
| blind_chute_w52_h33_s1237 | 1 | True | True |
| blind_chute_w64_h21_s1249 | 1 | True | True |
| blind_chute_w64_h21_s1277 | 1 | True | True |

### Stationary

| Model | Dimensionless transverse | Transverse (mm/s) | Downstream (mm/s) | Converged / scored | Geometries |
| --- | --- | --- | --- | --- | --- |
| Tensor correction | 0.02002 | 1.641 | 79.635 | 4/6 | 3 |
| Matched tensor | 0.02009 | 1.647 | 79.255 | 4/6 | 3 |
| Tensor + solver fit | 0.02010 | 1.648 | 79.635 | 4/6 | 3 |
| Kim–Kamrin | 0.02188 | 1.794 | 102.559 | 6/6 | 3 |
| Refit axial + tensor stress and viscosity | 0.02218 | 1.819 | 66.624 | 4/6 | 3 |
| Refit + solver fit | 0.02428 | 1.991 | 66.624 | 4/6 | 3 |
| Refitted + tensor | 0.02573 | 2.110 | 73.087 | 4/6 | 3 |
| Refitted Kim–Kamrin | 0.02715 | 2.226 | 66.624 | 4/6 | 3 |
| Local μ(I) | 0.04562 | 3.741 | 169.733 | 4/6 | 3 |
| Zero transverse | 0.04562 | 3.741 | 66.624 | 4/6 | 3 |

The four main competitors have a shared stationary and converged subset of 4 packings across 2 geometries.

| Model | Transverse (mm/s) | Downstream (mm/s) |
| --- | --- | --- |
| Kim–Kamrin | 1.118 | 36.993 |
| Refit axial + tensor stress and viscosity | 1.340 | 13.812 |
| Refitted Kim–Kamrin | 1.684 | 13.812 |
| Tensor correction | 1.106 | 20.922 |

### Refined wide/shallow comparison

These 64- and 80-depth-cell predictions were frozen before scoring. All versions use the original physical scoring mask. The 48-cell scorecard above records the initial numerical failures.

| Run | Depth cells | Model | Converged | Transverse (mm/s) | Downstream (mm/s) |
| --- | --- | --- | --- | --- | --- |
| blind_chute_w64_h21_s1249 | 64 | Kim–Kamrin | True | 3.062 | 236.407 |
| blind_chute_w64_h21_s1249 | 64 | Refitted Kim–Kamrin | True | 3.294 | 174.437 |
| blind_chute_w64_h21_s1249 | 64 | Tensor correction | True | 2.646 | 199.688 |
| blind_chute_w64_h21_s1249 | 64 | Refit axial + tensor stress and viscosity | True | 2.733 | 174.437 |
| blind_chute_w64_h21_s1249 | 80 | Kim–Kamrin | True | 3.059 | 236.160 |
| blind_chute_w64_h21_s1249 | 80 | Refitted Kim–Kamrin | True | 3.342 | 174.023 |
| blind_chute_w64_h21_s1249 | 80 | Tensor correction | True | 2.657 | 199.403 |
| blind_chute_w64_h21_s1249 | 80 | Refit axial + tensor stress and viscosity | True | 2.757 | 174.023 |
| blind_chute_w64_h21_s1277 | 64 | Kim–Kamrin | True | 3.217 | 230.567 |
| blind_chute_w64_h21_s1277 | 64 | Refitted Kim–Kamrin | True | 3.394 | 168.585 |
| blind_chute_w64_h21_s1277 | 64 | Tensor correction | True | 2.775 | 193.852 |
| blind_chute_w64_h21_s1277 | 64 | Refit axial + tensor stress and viscosity | True | 2.839 | 168.585 |
| blind_chute_w64_h21_s1277 | 80 | Kim–Kamrin | True | 3.214 | 230.320 |
| blind_chute_w64_h21_s1277 | 80 | Refitted Kim–Kamrin | True | 3.439 | 168.169 |
| blind_chute_w64_h21_s1277 | 80 | Tensor correction | True | 2.785 | 193.566 |
| blind_chute_w64_h21_s1277 | 80 | Refit axial + tensor stress and viscosity | True | 2.859 | 168.169 |

### Transverse RMSE by geometry

| Model | 28×33 | 52×33 | 64×21 |
| --- | --- | --- | --- |
| Kim–Kamrin | 0.386 | 1.850 | 3.145 |
| Local μ(I) | 1.096 | 4.910 | 5.216 |
| Matched tensor | 0.512 | 1.724 | 2.706 |
| Refit + solver fit | 0.467 | 2.018 | 3.488 |
| Refit axial + tensor stress and viscosity | 0.616 | 2.065 | 2.776 |
| Refitted + tensor | 0.691 | 2.448 | 3.191 |
| Refitted Kim–Kamrin | 0.745 | 2.624 | 3.311 |
| Tensor + solver fit | 0.372 | 1.652 | 2.919 |
| Tensor correction | 0.505 | 1.708 | 2.712 |
| Zero transverse | 1.096 | 4.910 | 5.216 |

### Aggregate sensitivity using the finer wide-chute grid

The two other geometries use the frozen 48-cell predictions.

| Wide depth cells | Model | Transverse (mm/s) | Downstream (mm/s) |
| --- | --- | --- | --- |
| 64 | Kim–Kamrin | 1.792 | 102.491 |
| 64 | Refit axial + tensor stress and viscosity | 1.822 | 66.378 |
| 64 | Refitted Kim–Kamrin | 2.237 | 66.378 |
| 64 | Tensor correction | 1.641 | 79.538 |
| 80 | Kim–Kamrin | 1.791 | 102.409 |
| 80 | Refit axial + tensor stress and viscosity | 1.830 | 66.240 |
| 80 | Refitted Kim–Kamrin | 2.253 | 66.240 |
| 80 | Tensor correction | 1.645 | 79.443 |

This is a three-geometry prospective screen. The proposed 72-run multi-slope panel remains pending.

