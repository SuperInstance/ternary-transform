# Ternary Transform

Transform theory for ternary data on `{-1, 0, +1}`: Haar-like wavelet decomposition, Fourier feature extraction, random feature kernel approximation, and dedicated ternary kernel functions (RBF, matching, agreement, polynomial) with k-nearest-neighbor search.

## Why It Matters

Ternary data — whether from quantized neural network weights, tristate agent populations, or ternary cellular automata — carries structure that standard real-valued transforms fail to capture. A value of 0 is not "halfway between -1 and +1" in many contexts; it's a qualitatively different state ("abstain" vs. "bearish" vs. "bullish").

This crate provides transforms that respect ternary structure:

- **Wavelets** for multi-scale decomposition of ternary signals
- **Fourier features** for periodicity detection in ternary sequences
- **Kernels** for similarity and machine learning on ternary vectors
- **Random features** for scalable kernel approximation (Rahimi & Recht, 2007)

Applications include signal classification, anomaly detection in fleet telemetry, and similarity search over ternary-encoded embeddings.

## How It Works

### Ternary Wavelet Transform

Adapts the Haar wavelet to ternary data. For signal $\mathbf{x} = [x_0, x_1, \ldots, x_{n-1}]$:

**Approximation coefficients** (low-frequency):
$$a_i = \frac{x_{2i} + x_{2i+1}}{2}$$

**Detail coefficients** (high-frequency):
$$d_i = \frac{x_{2i} - x_{2i+1}}{2}$$

For a ternary signal like $[+1, -1, +1, -1, \ldots]$:
- Approximation: $a_i = 0$ for all $i$ (the average of $+1$ and $-1$ is $0$)
- Detail: $d_i = 1$ (maximum — this is a pure high-frequency signal)

**Inverse**: $x_{2i} = a_i + d_i$, $\quad x_{2i+1} = a_i - d_i$.

With an odd length, the last value of that level is carried over unchanged.

**Energy per level**: $E_\ell = \sum_i d_i^2$ at level $\ell$.

**Denoising**: Zero out detail coefficients below a threshold $\tau$, then invert. A NaN threshold gives NaN output.

**Complexity**: $O(n)$ per level, $O(n \log n)$ for $L = \log_2 n$ levels.

### Ternary Fourier Features

Extracts spectral content from a ternary sequence $\mathbf{s} = [s_0, s_1, \ldots, s_{n-1}]$ where $s_t \in \{-1, 0, +1\}$:

For each frequency $k \in \{1, 2, \ldots, K\}$:

$$c_k = \frac{1}{n}\sum_{t=0}^{n-1} s_t \cos\left(\frac{2\pi k t}{n}\right), \quad q_k = \frac{1}{n}\sum_{t=0}^{n-1} s_t \sin\left(\frac{2\pi k t}{n}\right)$$

**Power spectrum**: $P_k = c_k^2 + q_k^2$

**Reconstruction** (`reconstruct`):

$$s_t = c_0 + 2\sum_{0<k<n/2}\left(c_k \cos\tfrac{2\pi k t}{n} + q_k \sin\tfrac{2\pi k t}{n}\right) + c_{n/2}\cos(\pi t)$$

The last term is there only when $n$ is even. The mean $c_0$ is computed only as harmonic $k = n$, so ask for at least $n$ features to get it back.

**Complexity**: $O(n \cdot K)$ for $K$ frequencies. This is essentially a truncated DFT — equivalent to the Goertzel algorithm for specific bins.

### Random Feature Approximation

Approximates shift-invariant kernels using the **Rahimi-Recht** method:

1. Sample $\mathbf{w}_i \in \mathbb{R}^d$ from a standard normal distribution (the Fourier transform of the RBF kernel with $\sigma = 1$)
2. Sample bias $b_i \sim U[0, 2\pi]$
3. Feature map: $z_i(\mathbf{x}) = \cos(\mathbf{w}_i \cdot \mathbf{x} + b_i)$

**Kernel approximation**: $\hat{K}(\mathbf{a}, \mathbf{b}) = \frac{2}{D}\sum_{i=1}^{D} z_i(\mathbf{a}) \cdot z_i(\mathbf{b})$

By Bochner's theorem, $\hat{K} \to K$ as $D \to \infty$, with convergence rate $O(1/\sqrt{D})$.

The crate uses a deterministic SplitMix64 generator with Box-Muller, so a seed always gives the same features. Only $\sigma = 1$ is available.

### Ternary Kernels

| Kernel | Formula | Properties |
|---|---|---|
| **RBF** | $K(\mathbf{a}, \mathbf{b}) = \exp\left(-\frac{\|\mathbf{a}-\mathbf{b}\|^2}{2\sigma^2}\right)$ | Positive definite, shift-invariant |
| **Matching** | $K(\mathbf{a}, \mathbf{b}) = \frac{1}{n}\sum_i \mathbf{1}[a_i = b_i]$ | Discrete, bounded $[0, 1]$ |
| **Agreement** | $K(\mathbf{a}, \mathbf{b}) = \frac{1}{n}\sum_i a_i \cdot b_i$ | Inner product, range $[-1, 1]$ |
| **Polynomial** | $K(\mathbf{a}, \mathbf{b}) = (\mathbf{a} \cdot \mathbf{b} + c)^d$ | Generalizes agreement |

**Kernel matrix**: $K_{ij} = K(\mathbf{x}_i, \mathbf{x}_j)$ — symmetric. PSD for RBF, matching and agreement on equal-length vectors, and for polynomial with degree and offset not negative. Complexity: $O(n^2 \cdot d)$.

If two vectors differ in length, each extra value counts as a mismatch.

### RBF Similarity and k-NN

**Hamming distance**: $d_H(\mathbf{a}, \mathbf{b}) = |\{i : a_i \neq b_i\}|$

**Weighted distance**: $d_w(\mathbf{a}, \mathbf{b}) = \sum_i |a_i - b_i|$ — penalizes $+1 \to -1$ transitions (distance 2) more than $\pm 1 \to 0$ (distance 1).

**Similarity**: $S(\mathbf{a}, \mathbf{b}) = \exp(-\gamma \cdot d_H(\mathbf{a}, \mathbf{b}))$

**k-NN**: $O(n \cdot d)$ to score all candidates, then a full $O(n \log n)$ sort.

## Quick Start

```rust
use ternary_transform::{TernaryWavelet, TernaryFourier, Ternary, TernaryKernel, TernaryRBFSimilarity, KernelType};

// Wavelet decomposition
let wavelet = TernaryWavelet::new(2);
let signal = vec![1.0, -1.0, 1.0, -1.0];
let coeffs = wavelet.forward(&signal);
let energies = wavelet.energy_per_level(&coeffs);

// Fourier features
let fourier = TernaryFourier::new(4);
let data = vec![Ternary::Pos, Ternary::Neg, Ternary::Pos, Ternary::Neg];
let spectrum = fourier.power_spectrum(&data);

// Kernels
let kernel = TernaryKernel::new(1.0);
let a = vec![Ternary::Pos, Ternary::Zero, Ternary::Neg];
let b = vec![Ternary::Pos, Ternary::Pos, Ternary::Neg];
println!("RBF: {:.4}", kernel.rbf(&a, &b));
println!("Matching: {:.4}", kernel.matching(&a, &b));

// k-NN search
let sim = TernaryRBFSimilarity::new(1.0);
let dataset = vec![
    vec![Ternary::Pos, Ternary::Pos],
    vec![Ternary::Neg, Ternary::Neg],
    vec![Ternary::Zero, Ternary::Zero],
];
let knn = sim.knn(&vec![Ternary::Pos, Ternary::Pos], &dataset, 2);
```

## API

### `TernaryWavelet`
Methods: `new(levels)`, `forward(&data)`, `inverse(&coeffs)`, `energy_per_level(&coeffs)`, `denoise(&data, threshold)`.

### `TernaryFourier`
Methods: `new(n_features)`, `transform(&[Ternary])`, `power_spectrum(&[Ternary])`, `reconstruct(&features, length)`.

### `RandomFeatures`
Methods: `new(n_features, dim, seed)`, `transform(&input)`, `kernel_approx(&a, &b)`.

### `TernaryKernel`
Methods: `new(sigma)`, `rbf(&a, &b)`, `matching(&a, &b)`, `agreement(&a, &b)`, `polynomial(&a, &b, degree, offset)`, `kernel_matrix(&data, kernel_type)`.

### `TernaryRBFSimilarity`
Methods: `new(gamma)`, `similarity(&a, &b)`, `hamming_distance(&a, &b)`, `weighted_distance(&a, &b)`, `similarity_matrix(&data)`, `knn(&query, &data, k)`.

### `Ternary`
Enum: `Neg`, `Zero`, `Pos`. Methods: `to_f64()`, `from_i8(i8)`, `values()`.

## Architecture Notes

Within the **γ + η = C** framework:

- **γ (gamma)** — the ternary input signal: raw agent states in $\{-1, 0, +1\}$ carrying strategic information
- **η (eta)** — the transform: the *mathematical environment* that converts raw ternary signals into spectral, wavelet, or kernel-space representations
- **C** — **compression without loss**: well-chosen transforms preserve the essential ternary structure while reducing dimensionality — the foundation for efficient similarity search and classification

The crate is `#![forbid(unsafe_code)]` with zero external dependencies.

## References

1. Haar, A. (1910). "Zur Theorie der orthogonalen Funktionensysteme." *Mathematische Annalen*, 69, 331-371. — Original wavelet basis.
2. Rahimi, A., & Recht, B. (2007). "Random Features for Large-Scale Kernel Machines." *NeurIPS*. — Random feature approximation.
3. Berlinet, A., & Thomas-Agnan, C. (2004). *Reproducing Kernel Hilbert Spaces in Probability and Statistics*. Springer. — RKHS theory.
4. Shawe-Taylor, J., & Cristianini, N. (2004). *Kernel Methods for Pattern Analysis*. Cambridge University Press. — Kernel methods comprehensive reference.

## License

MIT
