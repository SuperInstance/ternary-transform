# Changelog

## [0.1.1] - 2026-12-25

### Fixed
- `TernaryWavelet::inverse` was wrong for two or more levels, and so was `denoise`.
- With odd lengths, `energy_per_level` and `denoise` treated a carried value as detail.
- A NaN `denoise` threshold passed the data through. It now gives NaN.
- `TernaryFourier::reconstruct` was missing a factor of 2. Empty input gave NaN features.
- `RandomFeatures::kernel_approx` was half the kernel. Weights were uniform in
  [0, 1), not Gaussian. A seed now gives different features than before.
- Vectors of different length could score as identical.
- `knn` panicked on a NaN or infinite `gamma`. `rbf` with `sigma = 0` gave NaN
  for identical vectors.
