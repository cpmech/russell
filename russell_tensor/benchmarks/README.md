# Russell Tensor — Benchmarks

This directory contains [Criterion](https://github.com/bheisler/criterion.rs) benchmarks for the
`russell_tensor` crate.

## Polar decomposition benchmark

`polar_decomp_benchmark` compares the speed of the polar-decomposition algorithms:

| algorithm    | description                                                                         |
| ------------ | ----------------------------------------------------------------------------------- |
| `iterative`  | `PolarAlgo::Iterative` — Brannon's iterative fixed-point (3×3)                      |
| `quaternion` | `PolarAlgo::Quaternion` — Higham & Noferini quaternion-based, direct (3×3)          |
| `eigen`      | `PolarAlgo::Eigen` — eigen-decomposition of `C = Fᵀ F` via `eigen_projectors` (3×3) |
| `svd`        | `PolarAlgo::SVD` — classic: singular value decomposition (3×3)                      |

> **Note:** all algorithms are benchmarked through the unified `polar_decomp_mx`
> dispatcher, which computes the rotation `R` and the right stretch `U` together
> for every algorithm.

Mildly-, well-, moderately-, and ill-conditioned `F` are benchmarked, plus an in-plane `F`.
The `eigen` algorithm squares the condition number (via `C = Fᵀ F`), so it is not
benchmarked for the ill-conditioned case.

### How to run

```bash
cargo bench -p russell_tensor --features bench,intel_mkl --bench polar_decomp_benchmark
```

---

## Eigen benchmark

`eigen_values_benchmark` benchmarks the three eigen-evaluation stages of the crate:

1. `eigenvalues_{case}` — `EigenValuesT2::calculate_mx` (values only, `N = 6`)
2. `eigen_projectors_{case}` — `eigen_projectors` and `eigen_projectors_sorted` (`N = 6` and `N = 4`)
3. `spectral_hessian` — `spectral_hessian_t2` fourth-order assembly (`N = 6` and `N = 4`)

The four eigenvalue methods for `EigenValuesT2` are:

| method            | description                                                                           |
| ----------------- | ------------------------------------------------------------------------------------- |
| `analytical_hz`   | `EigenValMethod::AnalyticalHZ` — stable closed-form (Habera & Zilian 2025)            |
| `analytical_ha22` | `EigenValMethod::AnalyticalHA22` — Box-1 discriminant (Harari & Albocher 2022)        |
| `analytical_ha23` | `EigenValMethod::AnalyticalHA23` — seven-square discriminant (Harari & Albocher 2023) |
| `iterative`       | `EigenValMethod::Iterative` — iterative Jacobi rotations                              |

In `eigen_projectors_{case}`, four rank-one eigenprojector configurations are benchmarked:

| method        | description                                                       |
| ------------- | ----------------------------------------------------------------- |
| `unsorted_n6` | `eigen_projectors::<6>` — unsorted rank-one eigenprojectors (3D)  |
| `sorted_n6`   | `eigen_projectors_sorted::<6>` — descending rank-one projectors   |
| `unsorted_n4` | `eigen_projectors::<4>` — closed-form generalized plane (2D)      |
| `sorted_n4`   | `eigen_projectors_sorted::<4>` — closed-form 2D, descending order |

Two symmetric input cases are used: `distinct` (well-separated eigenvalues) and
`coalescent` (two nearly equal eigenvalues).

In `spectral_hessian`, `spectral_hessian_t2` fourth-order tangent assembly is benchmarked for:

| dim  | description                                                      |
| ---- | ---------------------------------------------------------------- |
| `n6` | `spectral_hessian_t2::<6>` — 3D (`6×6` Kelvin-Mandel matrix)     |
| `n4` | `spectral_hessian_t2::<4>` — generalized plane (`4×4` KM4)       |

### How to run

```bash
cargo bench -p russell_tensor --features bench,intel_mkl --bench eigen_values_benchmark
```

---

## Results

The full results (system information and the median times for every benchmark above)
are auto-generated into [`RESULTS.md`](RESULTS.md). To regenerate it, run:

```bash
python3 run_all.py
```
