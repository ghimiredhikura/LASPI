# LASPI on KITTI Stereo 2012

The C++ implementation processed all 194 labelled training pairs at their native size, using four OpenCV threads. The [2017 paper](https://doi.org/10.5626/JOK.2017.44.9.932) reports a separate FPGA implementation. These results are for the software reconstruction.

## Enhanced desktop run

The enhanced estimator uses the LASPI support distribution to guide semi-global matching and an edge-aware filter. The first 75 training pairs informed tuning. Scores below are for all 194 training pairs, including those used for tuning.

| Mean ms | Median ms | P95 ms | Pairs/s |
|---:|---:|---:|---:|
| 66.99 | 65.38 | 78.70 | 14.93 |

| Mask | Coverage | Raw MAE | Filled MAE | >3 px |
|---|---:|---:|---:|---:|
| Noc | 99.93% | 1.27 px | 1.28 px | 7.36% |
| All | 99.41% | 1.43 px | 1.50 px | 8.67% |

[Per-pair scores](refined-final/metrics.csv) · [Summary](refined-final/summary.txt)

## Base LASPI timings

| Platform | Mean ms | Median ms | 95th percentile ms | Pairs/s |
|:--|--:|--:|--:|--:|
| Desktop, Core i9-11900K, Visual Studio 2022, OpenCV 4.0.1 | 27.39 | 27.18 | 31.20 | 36.51 |
| Raspberry Pi 3 Model B+, Debian 13 arm64, GCC 14.2, OpenCV 4.10 | 359.92 | 350.86 | 478.61 | 2.78 |

The timer covers the estimator only, from the decoded greyscale pair to the final disparity image. It excludes file access, scoring and previews. The Pi used the on-demand governor. Temperature ranged from 58.5 to 66.6 °C. Its soft thermal limit was active in 26 of 27 five-second samples. These are single-pass measurements.

| Mean time per stage (ms) | Desktop | Pi |
|:--|--:|--:|
| Sobel descriptors and bidirectional matching | 13.04 | 103.65 |
| Support refinement and sparse map | 1.06 | 3.53 |
| Interpolation and median filtering | 13.23 | 252.72 |

## Ground-truth comparison

| Platform and mask | Coverage (%) | Raw MAE (px) | Filled MAE (px) | >2 px (%) | >3 px (%) | >4 px (%) | >5 px (%) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Desktop, Noc | 99.47 | 1.61 | 1.67 | 15.70 | 11.35 | 8.88 | 7.26 |
| Desktop, All | 98.64 | 1.73 | 1.87 | 17.08 | 12.58 | 9.96 | 8.21 |
| Pi, Noc | 99.47 | 1.61 | 1.67 | 15.70 | 11.35 | 8.88 | 7.26 |
| Pi, All | 98.64 | 1.73 | 1.87 | 17.08 | 12.58 | 9.96 | 8.21 |
| 2017 paper, Noc | — | — | 1.85 | 12.73 | 9.44 | 7.52 | 6.21 |
| 2017 paper, All | — | — | 2.18 | 13.84 | 10.54 | 8.60 | 7.27 |

The paper values come from Table 2. The earlier software trial exposed an out-of-bounds grid read for images with a partial final row. The final benchmark uses a rounded-up grid and fixed-point interpolation weights on both platforms. This implementation has lower mean error but a larger fraction of pixels above each threshold. The 3-pixel error rate on all labelled pixels is 2.04 percentage points higher. Differences in the reconstruction and evaluation details limit direct comparisons. The independent verifier recomputed every per-image score from the saved PNGs on both platforms. The two runs differ at 0 output pixels across the entire dataset.

[Desktop per-pair results](desktop-final/metrics.csv) · [Pi per-pair results](pi-final/metrics.csv)
