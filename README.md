# LASPI stereo matching

I designed LASPI and implemented it on a Xilinx Virtex-7 FPGA for real-time vehicle distance estimation. My four-stage pipeline processed 30 stereo pairs per second at 1280 × 720 using parallel matching and a fixed-size interpolation window.

The C++17 implementation uses OpenCV. Its enhanced mode adds dense matching and edge-aware smoothing.

[Interactive depth maps](https://ghimiredeepak.com.np/case-studies/laspi.html) · [Published paper](https://doi.org/10.5626/JOK.2017.44.9.932) · [Benchmark data](results/benchmark.md)

| KITTI Stereo 2012 · 194 training pairs | Pairs/s | Coverage | Mean error | Error > 3 px |
|---|---:|---:|---:|---:|
| LASPI · Core i9-11900K | 36.51 | 98.64% | 1.87 px | 12.58% |
| Enhanced · Core i9-11900K | 14.93 | 99.41% | 1.50 px | 8.67% |
| LASPI · Raspberry Pi 3B+ | 2.78 | 98.64% | 1.87 px | 12.58% |

## Run

Install Visual Studio 2022 and OpenCV 4.0.1 with contrib. Extract the [KITTI Stereo 2012 training data](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo) to `data/training`. From Developer PowerShell:

```powershell
msbuild LASPI.sln /p:Configuration=Release /p:Platform=x64 /p:OpenCVRoot=C:\opencv\build
.\bin\LASPI.exe data\training results\run 194 4 enhanced
```

[Setup, Linux and Raspberry Pi builds, and verification](docs/implementation.md) · [Cite this work](CITATION.cff)

## Paper

Sanghyun Park, Deepak Ghimire, Jung-guk Kim and Youngki Han. [LASPI: Hardware friendly LArge-scale stereo matching using Support Point Interpolation](https://doi.org/10.5626/JOK.2017.44.9.932). Journal of KIISE 44(9), 932–945, 2017.
