# LASPI stereo matching

C++17 and OpenCV implementation of Sanghyun Park, Deepak Ghimire, Jung-guk Kim and Youngki Han, [LASPI: Hardware friendly large-scale stereo matching using support point interpolation](https://doi.org/10.5626/JOK.2017.44.9.932), Journal of KIISE 44(9), 932â€“945 (2017). The implementation follows Section 3.2 and Figures 4â€“10 and 14. The original FPGA measurements describe a different platform.

[Interactive depth maps](https://ghimiredeepak.com.np/case-studies/laspi.html) · [Published paper](https://doi.org/10.5626/JOK.2017.44.9.932) · [Benchmark data](results/benchmark.md)

The 2017 FPGA design processed 1280 × 720 stereo pairs at 30 fps using a four-stage pipeline. This repository contains the CPU implementation and an optional refinement with dense matching and edge-aware smoothing.

| KITTI Stereo 2012 · 194 training pairs | Pairs/s | Coverage | Mean error | Error > 3 px |
|---|---:|---:|---:|---:|
| LASPI · Core i9-11900K | 36.51 | 98.64% | 1.87 px | 12.58% |
| Enhanced · Core i9-11900K | 14.93 | 99.41% | 1.50 px | 8.67% |
| LASPI · Raspberry Pi 3B+ | 2.78 | 98.64% | 1.87 px | 12.58% |

## Quick start

Download the [KITTI Stereo 2012 training data](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo) and extract the four folders listed below into `data/training`. The dataset is distributed by KITTI under CC BY-NC-SA 3.0.

On Windows, use Visual Studio 2022 with the Desktop development with C++ workload. Set `OpenCVRoot` to an OpenCV build with contrib modules, an `include` directory and `x64/vc15/{lib,bin}`. The default is `deps/opencv`. The example uses OpenCV 4.0.1. For a different build, set `OpenCVVersion` to the suffix of your opencv_world library and `OpenCVToolset` to its compiler directory.

```powershell
msbuild LASPI.sln /p:Configuration=Release /p:Platform=x64 /p:OpenCVRoot=C:\opencv\build
.\bin\LASPI.exe data\training results\run 194 4 enhanced
python -m pip install numpy pillow
python verify.py data\training results\run
```

Omit `enhanced` for original LASPI. Use a fresh output directory for each run. The command accepts a pair count from 1 to 194 and a thread limit. The verifier expects all 194 pairs.

On Linux, install a C++17 compiler, pkg-config and OpenCV development packages including contrib. Run from the repository root.

```sh
g++ -std=c++17 -O3 -DNDEBUG main.cpp laspi.cpp $(pkg-config --cflags --libs opencv4) -o laspi
./laspi data/training results/run 194 4 enhanced
```

For Raspberry Pi 3B+ with 64-bit Raspberry Pi OS, place the training folder at `./training` and run `sh run-pi.sh` for the original algorithm with temperature logging. The Pi script requires `vcgencmd`. Compare two runs with `python verify.py data/training results/run --compare other-output`.

## Enhanced depth estimation

The optional `enhanced` mode requires OpenCV calib3d and ximgproc. It uses the LASPI support histogram to bound the StereoSGBM search, with a margin above the 98th percentile and a minimum range of 64 disparities. The dense match replaces an existing LASPI value only when the two estimates differ by less than 20 pixels. Missing dense matches retain the LASPI estimate. A fast global smoother guided by the left image filters both valid disparities and the validity mask. Dividing by the filtered mask prevents missing values from pulling the estimate toward zero.

On the desktop, the enhanced mode averages 66.99 ms per pair (14.93 pairs/s). On all labelled pixels, coverage reaches 99.41%, filled MAE is 1.50 px and 8.67% exceed 3 px. The first 75 training pairs informed parameter selection. See [results](results/refined-final/summary.txt) for the full training-set run. The Raspberry Pi timing is for the base mode.

## Dataset and outputs

[KITTI Stereo 2012](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo) provides the rectified greyscale images and disparity labels. The full stereo/flow archive and devkit are in `data/`. The evaluation uses only the 194 training pairs at time 10. The four files for each scene are `training/{image_0,image_1,disp_noc,disp_occ}/NNNNNN_10.png`. All 776 selected images passed ZIP CRC checks. The test set has no public ground truth.

Each output folder contains:

- `disparity/` and `supports/` with 16-bit PNGs, in units of 1/256 pixel. Zero indicates unavailable disparity. A valid zero is encoded as 1.
- `preview/` with six-panel views of four scenes. Disparity colours span 0â€“64 px and error colours 0â€“10 px, with larger values clipped. Black indicates missing data. The error panel uses the filled evaluation copy.
- `metrics.csv` with per-pair counts, stage timings and error measures, and `summary.txt` with aggregate results.

## Implementation choices

The matcher evaluates candidate points on a 4-pixel grid. It packs four overlapping 5Ã—5 Sobel masks into a 64-byte descriptor and compares them using summed absolute differences. The x64 build uses SSE2 and the ARM64 build uses NEON. A match needs a 5% margin over the second-lowest cost in both directions and a forward/reverse difference below two pixels. Search is bounded to 0â€“254 pixels and the valid image region.

Refinement scans a 40Ã—40 window in raster order and retains points with at least five consistent samples, including the centre, within five disparity pixels. The interpolation uses the closest support in each of four 40Ã—40 quadrants (80Ã—80 total, as in Section 3.3.3). It weights by inverse Euclidean distance, using integer weights scaled by 65536 for consistent rounding across CPUs. The grid rounds up to cover partial final rows and columns. An unsupported pixel stays invalid. A 5Ã—5 median filter completes the map. The Sobel scaling, tie handling, centre counting, grid phase and median size are implementation choices. These details can affect agreement with the published numbers.

## Evaluation

Coverage is measured before background filling, over pixels with ground truth. Raw MAE uses only pixels with a valid prediction. The KITTI devkit rule fills holes in a separate copy, using the smaller of the two enclosing disparities and extending the edge values. The reported MAE and outlier percentages use this copy. Outliers exceed the stated absolute pixel threshold. Each scene contributes equally to the mean. Noc excludes occlusions and All includes them. These are local training-set results.

Timing covers the full estimator, including Sobel, matching, support refinement, interpolation and median filtering. It excludes image I/O, scoring and visualisation. Throughput is the pair count divided by the sum of estimator times. The final benchmark uses one pass with a four-thread limit on each platform. See [results](results/benchmark.md) for the measured comparison.
