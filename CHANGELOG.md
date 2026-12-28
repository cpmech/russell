# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `russell_ode`: added scalar event detection (`Events`, `Event`, `solve_with_events`)
  for dense-output methods (DoPri5, DoPri8, Gbs, Radau5), supporting rising/falling/any
  crossings, optional names and time tolerances, terminal early stopping, non-terminal
  event recording, and opt-in final-endpoint zero reporting.

### Changed

- `russell_ode`: removed the `russell_pde` and `structopt` dependencies from `russell_ode/Cargo.toml`
  by moving the Brusselator PDE discretization into `tests/test_radau5_brusselator_pde.rs` with a
  compact, allocation-free 2D finite-difference helper and duplicate-free sparse Jacobian assembly.

### Removed

- `russell_ode`: (**breaking**) removed `Samples::brusselator_pde`, the `examples/brusselator_pde_*`
  examples, the `src/bin/brusselator_pde.rs` binary, and their helper scripts, legacy logs, and
  example figures.

## [6.2.1] - 2026-12-27

Patch release of `russell_lab` and `russell_tensor` (2026-12-24) plus `russell_sparse` and
`russell_ode` (2026-12-27).

### Added

- `russell_lab`: added cardinal and regularized scalar functions in `math` (`sinhc`, `tanhc`,
  `tanhc_deriv_over_z`, `tanhc_and_deriv_over_z`, `sinc`, `cosc2`, `expm1c`).
- `russell_lab`: added the `inline` module (`pub mod inline;`, not glob-re-exported at the crate
  root) with zero-allocation `#[inline]` primitives for const-generic `[f64; D]` and 3D vectors
  (`dot_d`, `norm_sq_d`, `norm_d`, `add_d`, `sub_d`, `scale_d`, `dot3`, `cross3`, `add3`, `sub3`,
  `scale3`, `norm3_sq`, `norm3`, `normalize3`, `skew3`, `axial3`, `sym_quad_form3`), 2×2 and 3×3
  matrices (`mat2_*`, `mat3_*`, `mat2_sym_eigen`, `mat3_sym_eigen`, Rodrigues `mat3_exp_skew`),
  and re-exports of the cardinal scalar functions.
- `russell_lab`: added `small_mat_mat_t_mul` (`C := α A Bᵀ + β C`) in `small` and
  `mat_symmetrize` / `mat_validate_and_symmetrize` in `matrix`.
- `russell_tensor`: promoted `Tensor2::to_std_matrix_array` to `pub` and added zero-allocation
  stack-array bridges (`Tensor2::as_std_matrix_array`, `Tensor2::<6>::from_std_sym_array`,
  `Tensor2::<9>::from_std_gen_array`, `Tensor2::<9>::sym_skew`), Kelvin-Mandel helpers
  (`mandel_scale`, `km4_idx_weight`, `km6_idx_weight`, `t2_reconstruct_sym`, `t2_rotate_sym`),
  scaled tensor exponential `t2_exp_scaled`, and Higham-Noferini stack polar rotation
  `polar_rotation_3d`.
- `russell_ode`: GBS dense output now implements the ODEX/HNW Eq. 9.45 interpolation-error
  estimator, rejecting variable steps with `errint > 10` and limiting the next step size by
  the dense-output estimate; fixed-step solves are unaffected (`#297`).

### Fixed

- `russell_lab`: guarded `!det.is_finite()` in `small_mat_inv` so `NaN`/`Inf` matrices return
  `Err("matrix is singular")` instead of propagating non-finite inverses.
- `russell_ode`: GBS dense output now returns an error when dense coefficients are
  non-finite instead of continuing with stale output values (`#295`).

### Changed

- `russell_sparse`: separated triangular and general CSR/CSC `mat_vec_mul` loops with slice
  iteration, local register accumulation, and 4-wide unrolling for general CSR rows, preserving
  bit-exact results (`#298`).
- `russell_ode`: GBS dense output now collects derivative and midpoint grids only for
  even columns (`#295`).
- `russell_ode`: dense-enabled GBS variable-step solves may take different steps because
  interpolation error now influences step-size control; solves without dense output are unchanged
  (`#297`).

## [6.2.0] - 2026-12-23

All seven workspace crates (`russell_lab`, `russell_sparse`, `russell_tensor`, `russell_stat`,
`russell_pde`, `russell_ode`, and `russell_nonlin`) unified at `6.2.0`.

### Added

- `russell_lab`: added overflow-safe shifted `log_sum_exp`, `softmax`, and `log_sum_exp_and_softmax`
  functions in `math` (`#290`), following Blanchard, Higham, and Higham (2021).
- `russell_lab`: added `beta`-scaled `modified_log_sum_exp`, `modified_softmax`, and
  `modified_log_sum_exp_and_softmax` functions in `math` (`#291`), citing Blanchard, Higham, and
  Higham (2021), Boyd and Vandenberghe (2004), Nesterov (2005), and Suryasentana and Houlsby (2022).
- `russell_ode`: added the Gragg-Bulirsch-Stoer (GBS) extrapolation method (`Method::Gbs`,
  `Params::gbs` with `ParamsGbs::k_max`) for non-stiff ODE systems, with adaptive order, adaptive
  step size, and high-order dense output using the ODEX/HNW continuous extension, plus the
  `arenstorf_gbs` example (`#287`, `#289`).

### Fixed

- `russell_lab`: switched `math::logistic`, `math::logistic_deriv1`, `math::smooth_ramp`,
  `math::smooth_ramp_deriv1`, and `math::smooth_ramp_deriv2` to overflow-safe shifted formulas
  (`ln_1p` / reciprocal exponentials) so large positive or negative `beta * x` arguments no longer
  overflow to `inf` or `NaN` (`#290`).

### Changed

- CI & build scripts: eliminated post-test Docker layer export stalls (`--output type=cacheonly`),
  cleaned and reordered Dockerfiles with `.dockerignore`, and switched Arch, Debian, and macOS
  MUMPS scripts to parallel shared-only builds (`#292`, `#293`).

## [6.1.1] - 2026-12-14

### Fixed

- `russell_lab`: fixed two bugs in `math::ln_beta` (`#286`):
  - Restricted the `|ans| < 10 * EPSILON` pole-rounding `-inf` guard strictly to `a + b <= 0.0`
    (with an `ln_gamma` fallback on linear underflow), fixing a spurious `-inf` hole across
    positive pairs with `a + b <= GAMMA_MAX` (e.g., concentrated Beta distributions with
    `a, b in [26, 85]`).
  - Removed the erroneous sign multiplier in the asymptotic branch so `ln_beta` consistently
    returns `Re[ln(B(a, b))] = ln(|B(a, b)|)` when `Gamma(b) < 0`.

## [6.1.0] - 2026-12-14

All seven workspace crates (`russell_lab`, `russell_sparse`, `russell_tensor`, `russell_stat`,
`russell_pde`, `russell_ode`, and `russell_nonlin`) unified at `6.1.0`.

### Removed

- `russell_lab`: removed `mat_write_vismatrix` and all `vismatrix` references/screenshots.
- `russell_sparse`: removed the `vismatrix: bool` parameter from `CscMatrix::write_matrix_market`
  and `ComplexCscMatrix::write_matrix_market`, removed `--vismatrix` from `solve_matrix_market`,
  and removed legacy `vismatrix` PNGs and unreferenced `Flan_1565` benchmark SVGs.
- `russell_nonlin` and `russell_ode`: removed `.smat` matrix dumps alongside `.mtx` Matrix Market
  debug dumps (`write_matrix_after_nstep_and_stop`).
- Root `README.md`: removed the `Roadmap` section.
- `russell_stat`: removed the `References` section, reliability mentions, and
  `collage-structural-safety.png` from `russell_stat/README.md`.

### Added

- `russell_lab`: added `mat_render_png` to render dense matrix non-zero patterns directly to
  pure-Rust RGB PNG images on a white background (zero extra dependencies), used by
  `examples/matrix_visualization.rs` (`data/figures/matrix_visualization.png`).
- `russell_sparse`: added `render_png` on `CscMatrix`, `ComplexCscMatrix`, `CsrMatrix`,
  `ComplexCsrMatrix`, `CooMatrix`, and `ComplexCooMatrix` (with `O(nnz)` binned rendering for
  large matrices and symmetric mirroring), plus `examples/sparse_matrix_visualization.rs`
  (`readme_sparsity_bfwb62.png` and `doc_example_sparsity_5x5.png`).

### Changed

- `russell_ode`: upgraded `examples/brusselator_pde_plot.rs` to use `figsvg 2.3.0`'s height-mapped
  `Surface3D::colormap(Colormap::Terrain)` and 3D bounding boxes with ticks, replacing the old
  matplotlib `brusselator_pde_radau5_2nd_{u,v}.jpg` figures with vector SVGs and refreshing
  `brusselator_pde_radau5_{u,v}.svg`.
- Workspace figures & dev-dependencies: upgraded `figsvg` to `2.3.0` (dev-dependency only) and
  regenerated all committed SVG figures across all seven crates with opaque white backgrounds.
- `russell_stat`: rewrote `russell_stat/README.md` and `src/lib.rs` intro to concisely summarize
  the crate's statistical functions, probability distributions, and sampling utilities.

## [6.0.0] - 2026-12-14

All seven workspace crates (`russell_lab`, `russell_sparse`, `russell_tensor`, `russell_stat`,
`russell_pde`, `russell_ode`, and `russell_nonlin`) unified at `6.0.0`.

### Breaking Changes

- `russell_tensor`: replaced the raw `u8` `op` parameter in tensor operators and `spectral_hessian_t2`
  with the type-safe `TensorOp` enum (`TensorOp::Set` / `TensorOp::Add`, keeping `SET` and `ADD` as
  typed constants).
- `russell_pde`: unified `Spc1d::get_matrices_sps`, `Spc2d::get_matrices_sps`, and
  `SpcMap2d::get_matrices_sps` to return `(CooMatrix, Option<CooMatrix>)` (matching `Fdm1d` and
  `Fdm2d`) so problems without essential boundary conditions (`np == 0`) do not panic.
- `russell_nonlin`: removed dead/unreachable APIs (`Status::Rejection`, `Status::ContinuedRejection`,
  `Config::{get,set}_n_cont_rejection_max`, `N_EQUAL_STEPS`) and dead internal workspace fields.
- `russell_lab`: `NumVector::linspace` and `NumVector::mapped_linspace` now preserve the exact `stop`
  endpoint for all `count >= 2` instead of overwriting the final element with `start + (count - 1) * step`.

### Added

- `russell_lab`:
  - Added `using_open_blas()` alongside `using_intel_mkl()`.
  - Added Householder QR factorization (`mat_qr`, supporting both full and reduced/thin QR) and
    general linear least squares (`mat_lstsq`), plus visual example
    `examples/mat_lstsq_polynomial_fit.rs`.
- `russell_stat`:
  - Added inverse CDF / quantile method `ProbabilityDistribution::inv_cdf` across all five
    distributions (`DistributionNormal`, `DistributionLognormal`, `DistributionUniform`,
    `DistributionGumbel`, `DistributionFrechet`) and made `ProbabilityDistribution` dyn-compatible
    by scoping `sample` with `where Self: Sized`.
  - Added Latin Hypercube Sampling (`latin_hypercube_unit`, `latin_hypercube`), plus visual example
    `examples/latin_hypercube_comparison.rs`.
- `russell_tensor`:
  - Added finite-strain isotropic tensor functions (`isotropic_fn_t2`, `t2_exp`, `t2_ln`, `t2_sqrt`,
    `t2_pow`) and exact fourth-order Fréchet derivatives (`deriv_isotropic_fn_t2`, `deriv_t2_exp`,
    `deriv_t2_ln`, `deriv_t2_sqrt`, `deriv_t2_pow`) with cancellation-free divided differences, plus
    visual example `examples/finite_strain_measures.rs`.
- `russell_sparse`:
  - Added warm-start solving (`solve_warm`, backed by `algebra_linear::iterative::Solver::{solve_warm, solve_complex_warm}`
    for iterative solvers) and multi-RHS solving (`solve_many`) to `LinSolTrait` and
    `ComplexLinSolTrait`, plus visual example `examples/iterative_warm_start.rs`.
- `russell_nonlin`, `russell_ode`, `russell_pde`:
  - Added visual `figsvg` examples `arclength_fold_bratu.rs` (1D Bratu fold continuation),
    `lotka_volterra_phase.rs` (Lotka-Volterra dense-output phase portrait), and
    `heat_ring_spc_map.rs` (2D quarter-ring steady heat conduction).

### Changed

- Workspace manifests: forwarded `open_blas` to `russell_sparse/open_blas` from `russell_pde`,
  `russell_ode`, and `russell_nonlin`; removed unused dependencies (`serde`, `serde_json`, `structopt`,
  `rayon` where unused) and redundant `russell_ode` feature forwarding from `russell_nonlin`;
  standardized `exclude = ["rustfmt.toml"]` across all crates.
- `russell_sparse`: removed unused `csc` buffer from `SolverIterative` and `ComplexSolverIterative`,
  and removed all remaining `Faer` benchmark result files and plots (`data/results/x*.txt`,
  `data/figures/plot_speedup_umfpack.{svg,png}`).
- Figures & documentation: regenerated committed test and example SVG figures with `figsvg`
  (dev-dependency only), pruned orphaned unreferenced matplotlib SVGs, and organized figure galleries
  across crate READMEs and the root `README.md`.
- CI, Docker, and scripts: fixed unquoted matrix variables in `.github/workflows/arch.yml`, honored
  `RUSSELL_LOCAL_PREFIX` in compile/removal scripts, fixed `zscripts/remove-local-suitesparse.bash`,
  `zscripts/debian-remove-mkl.bash`, `zscripts/bench.bash`, `zscripts/coverage.bash`,
  `zscripts/compare-figures.py`, and `run-examples.bash` scripts.

### Fixed

- `russell_lab`: checked `c_zgetri` `info` on accelerated backends; guarded unsigned underflows in
  `Quadrature`, `sort_vec_mat`, and `dgeev_data`; fixed `i32::MIN` overflow in `i_pow_n` /
  `x_times_i_pow_n`; handled bare filenames in `mat_write_vismatrix`, `0×0` matrices in complex
  eigensolvers/Cholesky, and `0×n`/`m×0` in `mat_pseudo_inverse`; fixed off-by-one LAPACK `INFO > 0`
  diagnostics and `zgesv`/`zgetrf` error strings; clamped `nn == 1` Chebyshev roots; validated missing
  columns in `read_table`; resolved `open_blas` Clippy warnings in `build.rs`.
- `russell_sparse`: fixed dangling/stale `mat.values` pointer in MUMPS by owning a value buffer updated
  on every `preprocess`; fixed inverted `positive_definite` / `general_symmetric` logic in MUMPS; fixed
  inverted `< tol` check in `ComplexCscMatrix::write_matrix_market`; added lower-triangle conjugate
  mirroring and panic-free error handling in `read_matrix_market` for Hermitian files; fixed UMFPACK and
  MUMPS C wrapper error-code clobbering, `verbose`, `factorization_completed`, and `ICNTL(8)` restore;
  reset solver factorized state on failed refactorization and preserved `initialized_params` when
  `params = None`; added `ncol` refactorization checks, `Ordering::from("btfcolamd")`, structural
  validations in `CooMatrix::from` / `CscMatrix::new` / `CsrMatrix::new`, and `using_open_blas()` in
  `StatsLinSol`.
- `russell_tensor`: fixed Step 2 pivot selection and `subspa` diagonal comparison plus zero-matrix
  handling in `polar_higham`; cleared skew rows/columns `6..9` on `SET` for `N = 9` in `qsd`/`ssd`;
  allowed nonzero `T₂₂` in `t1_dyad_t1` for `N = 4`; fixed `NaN` range checks, `examples/push_forward.rs`,
  tautological doctests/tests, and Kelvin-Mandel/Cartesian index documentation conventions.
- `russell_stat`: validated finite/positive parameters in `DistributionNormal` and
  `DistributionLognormal`; fixed tail overflows in `DistributionGumbel`/`DistributionFrechet` PDFs;
  removed scale-dependent `1e-15` cutoffs; switched Normal/Lognormal CDFs to `0.5 * erfc(-z)` to avoid
  left-tail cancellation; fixed `NaN` handling across `DistributionUniform`, `Histogram`, `quantile`,
  and `Statistics`; fixed `Histogram::fmt` fractional station precision and `fmt::Error` propagation;
  removed redundant re-sorting in `outliers`.
- `russell_pde`: fixed unreachable corner checks in `NaturalBcs2d::enabled_ij`; fixed `np == 0` panics;
  fixed double-halved corner NBC flux under mixed periodic + Neumann BCs in `Fdm2d`; added cross-derivative
  Neumann BC terms on non-orthogonal grids in `SpcMap2d`; aligned matrix and RHS predicates on default
  zero-flux boundaries in `Spc1d`/`Spc2d`/`SpcMap2d`; scaled `Grid1d::get_dx` / `Grid2d::get_dx_dy`
  uniformity tolerances; validated `xmax > xmin` / `ymax > ymin` in `Spc1d`/`Spc2d`.
- `russell_ode`: fixed `DoPri8` dense output to evaluate stage 13 `f(x + h, w)` instead of `k[11]`;
  stopped `sw_step` on every variable-stepping iteration and reset `sw_total` in `Stats::reset()`;
  prevented dense-output panic on failed variable stepping; reset `Radau5` state across repeated
  `solve()` calls; fixed equal-stepping `ceil` overshoot; removed `.unwrap()` panics in `Radau5` and
  `EulerBackward`; fixed `Method::Fehlberg7` `order_of_estimator` (`8 -> 7`), `update_params`,
  step-0 modified Newton in `EulerBackward`, `Output::initialize` file counters, and `NaN` validation.
- `russell_nonlin`: fixed `NaN` masking in `IterationError::analyze_residual`; fixed `Stop::Steps`
  overshoot on rejected attempts; fixed broken matrix dump blocks; fixed `SolverNatural` Euler predictor
  Jacobian evaluation at `(u₀, λ₀)` and retry reset; removed exact `assert_eq!(self.x[ndim], 0.0)`
  under `Genie::Iterative`; prevented fold tangent overflow with `hypot`; fixed `SolverArclength::step`
  target-mode/ahead step capping, failed `polish` step accounting, `Logger::iteration` stale delta
  printing, `Output::execute` recording on graceful stop, `Config`/`Stop`/`DeltaLambda` validations,
  and duplicated reference lines in `Config` doc comments.

## [5.8.3] - 2026-12-13

`russell_nonlin` 5.8.3; `russell_lab`, `russell_sparse`, `russell_stat`, `russell_tensor`,
`russell_pde`, and `russell_ode` 5.8.1.

### Changed

- `russell_lab` and `russell_sparse`: upgraded `algebra_linear` to `5.0`.
- `russell_sparse`, `russell_pde`, `russell_ode`, and `russell_nonlin`: replaced `Genie::Faer`
  (`SolverFaer`, `ComplexSolverFaer`) with `Genie::Iterative` (`SolverIterative`,
  `ComplexSolverIterative`) backed by `algebra_linear::iterative` (dense LAPACK LU for `n <= 256`
  under `Auto`, `AutoSpd` block-aware `PCG + SA-AMG`, `AutoGeneral` profile-driven
  `GMRES`/`FGMRES` with `ILUTP` or parallel `RAS`, and native interleaved `K2` complex solves).
- `russell_sparse`: added `IterativeMethod`, `LinSolParams::{iterative_method, iterative_rel_tol,
  iterative_max_iterations, iterative_block_size, iterative_equilibrate}` (default tolerance
  `1e-8`), and matching `solve_matrix_market` CLI flags (`--iterative-method`, `--iterative-rel-tol`,
  `--iterative-block-size`, `--iterative-equilibrate`).
- Workspace dev-dependencies: replaced `plotpy` with `figsvg 2.2.0` across all crates.

## [5.8.2] - 2026-12-10

`russell_nonlin` 5.8.2 (the other six crates remain 5.8.0).

### Changed

- `russell_nonlin`: synchronized unit-sphere `chord` (`2 sin(Δω / 2)`, noting `Δω` is never evaluated
  in code), `(tau, zeta)` dynamically scaled Euclidean norm accumulators, and `theta` mode-switch
  documentation across `solver_arclength`, `solver_natural`, `iteration_error`, `config`, and `stats`.

## [5.8.1] - 2026-12-10

`russell_nonlin` 5.8.1 (the other six crates remain 5.8.0).

### Fixed

- `russell_nonlin`: guarded `1.0 / rerr_prev` and `1.0 / rerr_anc` in `Solver::adapt_stepsize` against
  zero error history (clamped below `tg_control_rdiff_min` or reset after step rejection) for both
  Söderlind digital filters and VCC-PID, and cleared `h_prev`/`h_anc` alongside `rerr_prev`/`rerr_anc`
  on rejection.
- `russell_nonlin`: `IterationError::analyze_chord` now uses dynamically scaled `(scale, ssq)` Euclidean
  norm accumulation matching `analyze_delta`, preventing intermediate squaring overflow on huge finite
  corrections before `check_large_delta` runs.

### Changed

- `russell_nonlin`: post-rejection/failure stepsize recovery now clamps `h_estimate <= h` uniformly
  without holding `h` across curved recovery steps.

### Removed (breaking)

- `russell_nonlin`: removed `Config::{get,set}_nr_control_enabled`,
  `Config::{get,set}_nr_control_n_opt`, `Config::{get,set}_nr_control_beta`, and the Newton-Raphson
  iteration-count factor `ksi` from `Solver::adapt_stepsize` (shipped in minor patch `5.8.1`).

## [5.8.0] - 2026-12-08

### Added

- `russell_nonlin`: `Stats::{lambda_min, lambda_max}` tracking continuation parameter bounds across the
  initial state and all accepted steps (`solver`, `solver_arclength`, `solver_natural`).
- `russell_nonlin`: standalone `russell_nonlin::testing` module (`check_ggu`, `check_ggl`,
  `check_ggl_step`) for non-intrusive finite-difference verification of `Gu` and path-consistent `Gλ`.
- `russell_nonlin`: strength-reduction fold traversal integration tests
  (`tests/test_arc_strength_reduction.rs`).

### Changed

- `russell_nonlin`: `SolverArclength` accepts a pure-parameter initial tangent (`du/ds₀ = 0`,
  `|dλ/ds₀| = 1`) when `Gλ₀ = 0`, and guards `Stop::*CompU` step truncation with `h_trunc > CONFIG_H_MIN`.
- `russell_lab` and `russell_tensor`: moved `criterion = "0.8"` to
  `[target.'cfg(not(target_arch = "wasm32"))'.dev-dependencies]`, keeping `bench = []` and
  `required-features = ["bench"]` so `wasm32` builds stay free of `rayon` while clearing
  `cargo::unused_dependencies`.
- `russell_lab` and `russell_sparse`: kept `cc` and `pkg_config` referenced in `build.rs` under negated
  feature/platform `#[cfg(...)]` gates so `cargo::unused_dependencies` stays clean across all feature sets.
- Removed redundant `package.homepage` across all seven crate manifests and resolved Rust/Clippy 1.100
  lints (`needless_late_init`, `useless_format`, `single_element_loop`).
- Bumped all seven workspace crates (`russell_lab`, `russell_sparse`, `russell_stat`, `russell_tensor`,
  `russell_pde`, `russell_ode`, `russell_nonlin`) to `5.8.0` and raised internal dependency floors to `5.8`.

### Fixed

- `russell_nonlin::testing::check_ggu` evaluates numerical `Gu` at `l_at` instead of hardcoded `0.0`.

### Removed (breaking)

- `russell_nonlin`: removed `System::check_ggu` in favor of `russell_nonlin::testing::check_ggu`.

## [5.7.0] - 2026-12-06

`russell_lab` 5.7.0 and `russell_tensor` 5.7.0 (`russell_nonlin` remains 5.7.2; the other four crates remain 5.6.0).

### Added

- `russell_tensor`: `eigen_projectors<const N: usize>` and `eigen_projectors_sorted<const N: usize>`
  computing threshold-free, zero-heap rank-one orthonormal eigenprojectors (`N = 4` via closed-form `2×2`
  Givens rotation plus `e₂ ⊗ e₂`; `N = 6` via Jacobi; `Err("the tensor must be symmetric")` for `N = 9`).
- `russell_tensor`: `spectral_hessian_t2<const N: usize>` supporting `SET` and `ADD`, symmetric or
  non-symmetric `dd`, and `ee = [E₀₁, E₁₂, E₂₀]` cross-term coefficients with the exact `1/2` scaling on `qsd_fn`.

### Fixed

- `russell_lab`: `small_mat_eigen_sym_jacobi` and `mat_eigen_sym_jacobi` now reject non-finite
  upper-triangular/diagonal entries (`NaN`/`±∞`), handle zero matrices directly, and apply exact power-of-two
  scaling (with `max_abs` subnormal fallback) so normal mantissas are preserved bit-for-bit across all scales
  (`1e-310..1e300`).
- `russell_tensor`: `PolarAlgo::Eigen` (`polar_decomp_eigen`) now uses `eigen_projectors::<6>` instead of
  merged Sylvester projectors, eliminating `~1e-8` accuracy loss at axisymmetric stretches.

### Changed

- `russell_tensor`: unified `eigenprojector_rules<const N: usize>` to support both `N = 4` and `N = 6` and to
  enforce the rank-one trace rule (`tr(P_k) = 1`) with `OK_EIGENPROJ_RULES = 71111`; updated
  `accuracy_check_eigenprojectors` and `eigen_values_benchmark` (plus `benchmarks/run_all.py` and
  `benchmarks/README.md`).

### Removed

- `russell_tensor`: retired `EigenProjsT2`, `EigenProjDerivsT2` (`eigen_proj_derivs.rs`), and the Sylvester
  coalescent-merging projector path (preserved at git tag `v5.6.0` and `russell_tensor = "5.6.0"` on crates.io).

## [5.7.2] - 2026-11-29

### Fixed

- `Config::validate` rejects `NaN` for `delta_max_allowed`: `NaN <= 0.0` is false, so the old check
  passed it. The positive-predicate form `!(delta_max_allowed > 0.0)` rejects `NaN`, zero, and negative
  values while keeping `+∞` valid.
- Unit tests pin the `NaN` rejection and the trust-region branch selection on a fold with two
  equilibria (near arm with the trust region on, far arm with both bounds infinite).

### Changed

- Documented the exact `+∞` semantics of `delta_max_allowed` (disables the ℓ∞ ceiling of
  `check_large_delta` and `capture_failures`) and `delta_max_allowed_h` (disables the arclength L2
  bound) on both fields and setters.

## [5.7.1] - 2026-11-26

### Fixed

- Arclength target mode (`MaxLambda`): the predictor now solves the λ-imposed constraint instead of
  taking the tangent step with `u₁ = u₀`, which overshot the target and could exhaust the trust region
  although the target was only `h / (2 dλ/ds)` away. A target close above `h_min` now lands exactly
  (test `max_lambda_target_near_h_min_lands_exactly`).

## [5.7.0] - 2026-11-26

`russell_nonlin` 5.7.0 (the other six crates remain 5.6.0).

### Added

- `Config`: `h_min` (minimum accepted step length) with `get_h_min`/`set_h_min`, and `record_step_summary`
  with `get_record_step_summary`/`set_record_step_summary`.
- `Stats`: per-status rejection counters (`n_reject_large_delta`, `n_reject_res_div`,
  `n_reject_delta_div`, `n_reject_max_iter`, `n_reject_small_denom`, `n_reject_secondary`,
  `n_reject_unmet_stop`, `n_reject_other`), `last_rejection_status`, `rejection_summary()`, and the
  `step_*` fields of the last step attempt.
- `StepSummary` and `Stats::step_summaries` (populated when step recording is enabled).
- `Status::ReachedMaxSteps`.
- `russell_lab`: the two `os_info` tests that build temporary sysfs fixtures are gated off WASI, where
  `std::env::temp_dir` aborts; the topology and override tests still run there.

### Changed

- The arclength step-size control uses the relative difference between consecutive chord unit tangents,
  with `tg_control_rho_for_tiny_rdiff` capping the update when the difference is near zero; the default
  `tg_control_tol` drops from 0.5 to 0.05.
- Divergence resets and status handling are unified across the natural and arclength solvers, and the
  per-status rejection counts are merged into the statistics.

### Removed (breaking)

- `RdiffType`, `Config::get_tg_control_rdiff_type`, and `Config::set_tg_control_rdiff_type`; the type of
  relative difference is no longer selectable.

## [5.6.0] - 2026-11-23

### Added

- `russell_lab::os_info`: `get_os_info()`, solver-neutral `CpuPlan` (`physical_threads`,
  `p_threads`, `affinity(&self) -> &[usize]`), `get_cpu_plan()`,
  `get_cpu_plan_with_overrides()` (`P_CORES`/`E_CORES` topology overrides), `set_cpu_affinity()`,
  `parse_cpu_list()`, `format_cpu_list()`, the `os_info` binary (`--cpu-plan`), and
  `examples/get_os_info.rs`.
- `russell_sparse`: `get_library_versions()`, `SparseCpuPlan` (embedding `pub cpu: CpuPlan`),
  `get_sparse_cpu_plan()`, the `machine_info` binary (`--cpu-plan`), and automatic hybrid-CPU
  thread-count and Linux CPU-affinity tuning in `solve_matrix_market` (`--cpu-affinity`,
  `--no-auto-config`, CLI > environment > detected plan precedence).

### Changed (breaking)

- Moved OS/hardware reporting out of `russell_sparse` into `russell_lab`, removing
  `russell_sparse::get_system_info`, `russell_sparse/src/util.rs`, `russell_sparse/src/bin/sys_info.rs`,
  and `russell_sparse/examples/get_system_info.rs` (shipped in minor release `5.6.0`).
- Bumped all 7 workspace crates (`russell_lab`, `russell_sparse`, `russell_stat`,
  `russell_tensor`, `russell_pde`, `russell_ode`, `russell_nonlin`) to `5.6.0` and raised
  internal workspace dependency floors to `5.6`.

## [5.5.2] - 2026-11-22

### Removed (breaking)

- Removed the iterative solvers (`CG`, `BiCGStab`, `GMRES`), `Genie::BasicLu`, and `Genie::Qdldl`
  from `russell_sparse`, together with their parameter types, public solver wrappers, statistics,
  CLI options, examples, tests, and documentation. The remaining backends are `Faer`, `MUMPS`, and
  `UMFPACK`.
- Removed the corresponding AMG/Krylov, QDLDL, and BasicLU modules from `algebra_linear` 4.0.0.
- Removed `StatsLinSolIterative`, `StatsLinSol::iterative_stats`,
  `StatsLinSolOutput::basiclu_rank`, and `StatsLinSolOutput::qdldl_positive_inertia`.
- Removed `IterativeMethod`, `BasicLuParams`, `IterativeParams`, `Preconditioner`,
  `AmgCoarsening`, and `AmgSmoother`.
- Removed the tracked historical benchmark logs under `russell_sparse/data/logs/`.
- `solve_matrix_market` now accepts only `faer`, `mumps`, and `umfpack`; the `--iter-*` and
  `--amg-*` options are gone.

## [5.5.1] - 2026-11-19

### Added

- `russell_sparse` gains two pure-Rust sparse direct solvers from `algebra_linear` 3.1, selectable
  like any other backend: `Genie::BasicLu` (`-g basiclu`) for square general systems — an LP-basis
  LU with rank-1 updates — and `Genie::Qdldl` (`-g qdldl`) for symmetric quasi-definite systems,
  an unpivoted `L D L^T` factorization of the upper triangle. Both are always available and need
  no external library; only `russell_sparse` is versioned 5.5.1 (the other six crates stay 5.5.0).
- `StatsLinSolOutput::basiclu_rank` and `StatsLinSolOutput::qdldl_positive_inertia`, both optional
  (`#[serde(default, skip_serializing_if = "Option::is_none")]`), with explicit
  `effective_ordering` / `effective_scaling` reporting for the two solvers.
- `LinSolParams::basiclu: BasicLuParams` (defaults to `BasicLuParams::default()`), re-exported from
  the crate root and `prelude`. `solve_matrix_market` uses the defaults in 5.5.1.
- **Source break:** `Genie` is still a plain enum and gained two variants, so downstream exhaustive
  `match`es stop compiling — keep a wildcard arm. The new `LinSolParams` field and the two new
  `StatsLinSolOutput` fields also break struct-literal construction without
  `..LinSolParams::new()` / `..Default::default()`. Under strict SemVer this is 5.6.0; the break is
  documented here rather than hidden behind `#[non_exhaustive]` or aliases.

## [5.5.0] - 2026-11-19

### Changed (breaking)

- Upgraded `algebra_linear` to `3.0.0` (single dependency across `russell_lab` and `russell_sparse`).
- Renamed the pure-Rust sparse direct solver backend from `Direct` to `Faer` throughout the
  workspace, examples, CLI tools, tests, documentation, and CI workflows (with no compatibility
  aliases): `Genie::Direct` -> `Genie::Faer`, `SolverDirect` -> `SolverFaer`,
  `ComplexSolverDirect` -> `ComplexSolverFaer`, `DirectMethod` -> `FaerMethod`, and
  `LinSolParams::direct_method` -> `LinSolParams::faer_method`. `Genie::from` and CLI `-g`/`--genie`
  now default to `"Faer"` and reject `"direct"` / `"Direct"`.
- Replaced `solve_matrix_market`'s `--direct-supernodal` flag with
  `--faer-method <auto|simplicial|supernodal>` and `--faer-flop-ratio <f>` (finite and nonnegative;
  rejected unless `--faer-method auto` is selected), and fixed `stats.main.solver` casing on early
  out-of-memory exits.
- Updated `SolverFaer::preprocess` and `ComplexSolverFaer::preprocess` parameter handling:
  `None` now delegates to `FaerMethod::default()`; finite nonnegative validation is enforced on
  `flop_ratio_threshold`; and subsequent refactorizations store and compare `initialized_params`,
  returning `"subsequent factorizations must not change LinSolParams"` on any mismatch.
- Reverted `FaerMethod::default()` to `FaerMethod::Simplicial`. In the release sweep (the nine
  `benchmark-russell` matrices with at most 1.2M pattern entries plus synthetic 3D vector-FEM
  tangents), `algebra_linear`'s supernodal factorization — which omits supernodal contribution
  blocks — was never faster: on the SuiteSparse matrices that completed it ran **1.06x**
  (`bwm2000`) to **54x** (`Goodwin_040`) slower than simplicial, at parity only on the 157x157
  `pmsim-hex8-27`, and it passed the 180s probe on `xenon1`, where simplicial takes 55s. No
  monotonic `flop_ratio` lower bound separated wins from regressions, so `Simplicial` is the
  default and `Auto { flop_ratio_threshold }` stays available for callers whose fronts are small
  and dense.
- Added optional `StatsLinSolOutput::effective_faer_method` and `StatsLinSolOutput::faer_flop_ratio`
  fields (`#[serde(default, skip_serializing_if = "Option::is_none")]`) populated by both
  `SolverFaer` and `ComplexSolverFaer`.
- Hardened `SolverIterative` and `solve_matrix_market` against out-of-memory failures: removed
  persistent scratch buffers from `NumCsrMatrix`, added consuming `NumCsrMatrix::into_parts` for
  `amg_setup_owned`, added `IterativeParams::amg_max_memory_mb` (and `--amg-max-memory-mb` CLI flag,
  default `0` = unlimited) forwarded to both AMG setup and Krylov solve, mapped
  `amgcl::Error::OutOfMemory` to a recognized memory error, and cleared partial multi-run
  statistics before emitting `"out_of_memory": true` JSON and exiting `0` on `preprocess` or
  `solve` OOM.
- Bumped all 7 workspace crates (`russell_lab`, `russell_stat`, `russell_tensor`, `russell_sparse`,
  `russell_pde`, `russell_ode`, `russell_nonlin`) to `5.5.0` and raised internal workspace
  dependency floors to `5.5`.

## [5.4.1] - 2026-11-18

### Changed

- The build script no longer prints "MUMPS is thread-safe; calls run on the caller's thread" when the
  probe succeeds. The requirement is unchanged: a MUMPS without `mumps_is_thread_safe` still stops the
  build.

## [5.4.0] - 2026-11-17

### Changed (breaking)

- The OpenBLAS guard is gone: `mumps_num_threads` goes straight to `ICNTL(16)` for every BLAS, with
  0 meaning "MUMPS takes `OMP_NUM_THREADS`". The public field
  `LinSolParams::mumps_override_prevent_nt_issue_with_openblas` and the corresponding
  `solve_matrix_market` flag were removed, since there is nothing left to override.
  Evidence, against the gfortran + OpenBLAS build of the thread-safe MUMPS: the internal team is
  correct at `ICNTL(16)` = 2, 4 and 8 on a 62 500-unknown Laplacian (3/3 runs each); 32 plain OS
  caller threads run 20 lifecycles each cleanly at `OMP=8` and `16` with the internal team on; the
  unlocked Fortran reproducer passes 10/10 at both thread counts; and `pmsim`'s driver
  specifications agree with the guarded build to `1.2e-11` relative on the physical columns
  (bit-identical at one thread), with no homogeneity warning. Nor is there a speed penalty any more: on that Laplacian, pinned to
  eight cores with OpenBLAS 0.3.34, `ICNTL(16)=1` takes 0.206 s and the automatic `ICNTL(16)=0`
  takes 0.193 s (8 x 8 threads included). The 5.2.x-era "very, very slow" case no longer
  reproduces; the README keeps the history and the workaround (`mumps_num_threads = 1` or
  `OPENBLAS_NUM_THREADS=1`) for builds where it does.

## [5.3.1] - 2026-11-17

### Fixed

- The build probe for `mumps_is_thread_safe` failed under the OpenBLAS MUMPS build (the CI
  configuration): it links `libmumps_common_cpmech` directly, and GNU ld then also demanded that
  the library's own `dgemm_`/`sgemm_` references be resolvable on the probe's command line. The
  probe now passes `-Wl,--allow-shlib-undefined`, so it checks its own reference only — a MUMPS
  without the symbol still fails, by name. The failure message also distinguishes a missing
  symbol (installation problem, names the fork) from a probe that could not be built or run.
- `dorival_thread_safe` is no longer built by `make d` in the MUMPS examples: it needs an
  OpenMP-enabled compiler, and the macOS makefile builds MUMPS without `-fopenmp`, which stopped
  the whole MUMPS install on macOS. The pinned fork commit moved to `a761e34`.

## [5.3.0] - 2026-11-17

### Changed (breaking)

- MUMPS must now be the thread-safe fork: the linked library exports `mumps_is_thread_safe` and
  dispatches every call to a persistent worker inside the library. The client-side worker thread
  (`mumps_lock.rs`) was deleted, so `preprocess`, `solve` and `Drop` run on the caller's thread.
  The compile scripts (`zscripts/*-compile-mumps.bash`) now fetch
  `https://github.com/cpmech/MUMPS_592` at the pinned commit, and a `mumps` build fails when the
  linked library does not export the symbol. This is a breaking requirement: a stock MUMPS 5.9.2
  no longer links, by design.

## [5.2.1] - 2026-11-16

This release ships `russell_nonlin` 5.2.1 and `russell_sparse` 5.2.1 (2026-11-17).

### `russell_sparse`

#### Fixed

- `SolverMUMPS` and `ComplexSolverMUMPS` now dispatch every MUMPS FFI call (`preprocess`, `solve`,
  and `Drop`) synchronously onto a single dedicated process-wide worker thread (`mumps-worker`).
  This serializes all `dmumps_c` and `zmumps_c` calls across threads and keeps MUMPS's OpenMP
  teams bound to one OS master thread, eliminating `SIGSEGV` faults in `libdmumps` and `libiomp5`
  under multi-threaded callers and parallel test runners while preserving multi-threaded MUMPS
  execution (`mumps_num_threads = 0`).

#### Changed

- Updated the MUMPS build scripts (`zscripts/*-compile-mumps.bash`) and `MUMPS_SCRIPT_VERSION`
  to MUMPS `5.9.2` (fetched from `https://mumps-solver.org`).
- Removed obsolete `#[serial]` test attributes and unused `serial_test` dev-dependencies across
  `russell_sparse`, `russell_ode`, `russell_nonlin`, and `russell_pde`.

### `russell_nonlin`

#### Changed

- `System::set_update_secondary_state` now passes `TrialPhase` (`TrialPhase::Predictor` or
  `TrialPhase::Corrector`) as the first callback argument instead of `do_backup: bool`. Callers
  written against 5.2.0 must update that parameter (`true` maps to `TrialPhase::Predictor`, `false`
  to `TrialPhase::Corrector`).
- `backup_secondary_state` and `restore_secondary_state` are no longer gated by `work.auto`:
  `backup_secondary_state` runs once per fresh step before `prepare_to_iterate` (including fixed and
  list-step runs) and is skipped on a retry where `reject` already restored the snapshot.
- `Solver::solve` tracks `step_in_flight` and calls `restore_secondary_state` when a run exits with an
  error or failing `Status` while a step is still in flight, leaving accepted steps untouched on
  post-accept exits (`requirement: ddl > 1e-10`, `dλ/ds` too small, `Status::SmallStepsize`).

#### Fixed

- `SolverArclength::polish` clears `force_target` and `target_mode` before propagating an error, so
  a reused `Solver` does not stay stuck in target mode after a failed polish step.

## [5.2.0] - 2026-11-14

This release ships `russell_nonlin` 5.2.0, `russell_sparse` 5.1.1, and `russell_lab` 5.0.1.

### `russell_lab`

#### Changed

- `dgemm`, `dgemm_tn` and `dgemm_nt` take the native kernel when `m * n * k <= 256` and cross into
  the external library (`open_blas` or `intel_mkl`) only above that cutoff. The library's
  thread-team dispatch costs more than the multiply-adds on the products a finite element is made
  of: an 8x2 by 2x2 product is 32 flops, and a coupled element makes 64 800 of them per Newton
  iteration. A 1200-element Jacobian went from 14.55 ms to 8.91 ms, and a 60-step run from 8.524 s
  to 6.012 s. The default build is unchanged, since it calls the native kernel already.

### `russell_nonlin`

#### Changed

- The secondary-update (SUP) callback returns `SupStatus` instead of `Result<bool, StrError>`:
  `SupStatus::Continue` replaces `Ok(false)`, `SupStatus::Stop` replaces `Ok(true)`, and
  `SupStatus::Retry` is new — the solver restores the secondary state and retries the step with a
  smaller stepsize. A callback written against 5.1.0 must be rewritten; the two former behaviors map
  one to one.
- `IterationError::from_sup` takes `SupStatus`; it remains crate-private.

#### Added

- `Config::h_max` and `Config::delta_max_allowed_h` (`get`/`set`): the arclength step is bounded by a
  Euclidean trust region, so a large multiplier cannot demand a displacement jump no Newton iteration
  can follow. A new test, `test_arc_trust_region`, covers the bound.
- The step-size controller ignores a clamped error history instead of deriving a step from it.

### `russell_sparse`

#### Added

- `LinSolParams` derives `PartialEq`, so a caller can tell whether two configurations are the same.

#### Fixed

- MUMPS and UMFPACK accept an unchanged `Some(params)` on a later numeric factorization instead of
  rejecting every `Some` after the first. Each of `SolverMUMPS`, `ComplexSolverMUMPS`,
  `SolverUMFPACK` and `ComplexSolverUMFPACK` keeps the parameters its first symbolic phase used, so
  `None` and the same `Some(params)` are both accepted, while a `Some` that differs in any field
  still returns "subsequent factorizations must not change LinSolParams" — ordering, scaling and
  the MUMPS initialization options act only in the symbolic phase. A nonlinear solver that
  re-factorizes the same matrix on every Newton iteration can now pass its configuration down each
  time instead of special-casing `Genie::Direct`.

## [5.1.0] - 2026-10-29

### `russell_nonlin`

#### Fixed

- `Stop::MinLambda` and `Stop::MaxLambda` now land exactly on the target under
  `Method::Arclength`. The lambda-imposed mode is entered when the remaining
  distance lies inside the step rather than only on a predictor overshoot, the
  step is capped so it cannot overshoot the target, and a polish step closes the
  drift left by a listed Δλ; previously a segment ended up to 1e-6 short (and
  3.4e-3 short on a curved path with a listed Δλ).
- The θ parameter is reset at the start of every arclength step, so the
  lambda-imposed mode is a per-step decision instead of a leftover from the
  previous step.
- The step length of a lambda-imposed step is computed once per target, so a
  rejected step retries with the halved length instead of repeating the same
  failing step until `Status::ContinuedFailure`.

### `russell_sparse`

#### Added

- `DirectMethod { Auto { flop_ratio_threshold }, Simplicial, Supernodal }` and
  `LinSolParams::direct_method`, so the caller picks the LU factorization and the threshold is
  visible as `DirectMethod::DEFAULT_FLOP_RATIO_THRESHOLD`. The proxy it compares is the sum of the
  squared supernode column counts over `nnz(A)`, taken from the symbolic analysis the solver runs
  anyway. Re-exported from the prelude.

#### Changed

- The default is `DirectMethod::Auto { 1.0 }`: supernodal above the proxy, simplicial at or below
  it. It used to be simplicial. Measured on a 192-dof lattice with three dofs per node (fill 2.96),
  the supernodal factorization takes 0.604 ms against 1.248 ms, because the front elimination is
  contiguous down the columns of a column-major panel while the simplicial path gathers per entry.
  A small, sparse pattern can still prefer `DirectMethod::Simplicial`.

#### Changed (breaking)

- `LinSolParams::direct_supernodal` is removed; `direct_method` replaces it, with no alias. A caller
  that set the field must now choose `DirectMethod::Supernodal` (same result),
  `DirectMethod::Simplicial`, or `DirectMethod::Auto`. A `russell_sparse = "5"` requirement picks
  this up on `cargo update`; pin `=5.0` to stay on the old field.

#### Documentation

- The README says what the native iterative solvers can do and where they do not: with the default
  algebraic multigrid they reach a relative error of 1e-6 on BiCGStab 12 of 33 real SuiteSparse
  matrices, GMRES 7 and CG 1, so production work belongs on Direct, UMFPACK or MUMPS and the
  iterative path is used where it has been measured to converge. The introduction no longer calls
  the library a solver of "large sparse systems" for all four backends.
- MUMPS is described as supporting multithreaded execution, which is what it does; "parallel"
  also reads as distributed or multi-process.
- The CUDA references left over in the umfpack architecture note and in the statistics docs are
  gone.

## [5.0.0] - 2026-10-28

### Changed

- `Genie::Native` is now `Genie::Direct`, and `SolverNative` is now `SolverDirect`.
- The `LinSolTrait` methods `factorize` and `get_ns_fact` are now `preprocess` and
  `get_ns_preprocess`.
- The statistics phases `factorize_array` and `factorize` are now `preprocess_array`
  and `preprocess`.
- `LinSolParams.native_supernodal` is now `direct_supernodal`.
- `Genie::from` returns a `Result` and rejects unknown names.
- `russell_sparse` depends on `algebra_linear` 2.

### Added

- `Genie::Iterative(IterativeMethod)` with CG, BiCGStab, and restarted GMRES,
  using algebraic multigrid or identity preconditioning.
- `LinSolParams::iterative` with the tolerance, iteration limit, restart, thread,
  and AMG settings.
- The `solve_matrix_market` options `--iter-*` and `--amg-*`, and the `cg`,
  `bicgstab`, and `gmres` values for `--genie` (`-g`).
- The `StatsLinSolIterative` block in the JSON statistics.

### Removed

- The old names and their compatibility shims: there are no aliases, by design.

### Fixed

- `StatsLinSol.blas_lib` reports `Native` for a pure-Rust build instead of claiming
  OpenBLAS.
- The Direct adapter's pattern check now sees a reordered matrix.

## [4.0.1] - 2026-10-27

### Changed

- The READMEs of every crate use one wording for the feature and library
  dependency instructions: the default build needs no external library, and each
  crate describes the features it exposes with the same sentences. The root
  README no longer calls OpenBLAS the default backend. `russell_sparse` is
  published as 4.1.1 because 4.1.0 is already on crates.io.

## [4.1.0] - 2026-10-21

### Added

- `LinSolParams.native_supernodal` selects the experimental supernodal LU in the
  Native solver. The CLI exposes it as `--native-supernodal`.

### Changed

- The Native solver (`SolverNative`, `ComplexSolverNative`) uses the simplicial LU
  by default. It is faster than the supernodal path on every matrix in the
  downstream benchmark; the supernodal path remains available for experiments.
- `russell_sparse` depends on `algebra_linear` 1.2, which compresses the supernodal
  fronts, applies the relaxation pass, skips the unused supernodal symbolic
  analysis, and aligns the automatic method threshold with the upstream one.

## [4.0.0] - 2026-10-21

### Changed (breaking)

- **The default build needs no external library.** `russell_lab` now performs dense
  linear algebra with the pure-Rust kernels of
  [`algebra_linear`](https://crates.io/crates/algebra_linear); OpenBLAS and Intel MKL
  are opt-in accelerators (`open_blas`, `intel_mkl`), no longer defaults.
- **`russell_sparse` has a pure-Rust default solver.** `Genie::Native`
  (`SolverNative`, `ComplexSolverNative`) solves sparse systems with an
  `algebra_linear` sparse LU. It needs no external library and runs on every target,
  WebAssembly included.
- **UMFPACK is opt-in** through the `umfpack` feature; the C interface was compiled
  by default before. The build looks for a local install under
  `RUSSELL_LOCAL_PREFIX` first and falls back to the package-manager library. The
  old `local_umfpack` feature is gone: `umfpack` covers both sources.
- **MUMPS is separate** (`mumps`), always compiled locally and found through
  `RUSSELL_LOCAL_PREFIX`. It is available on Linux, macOS, and Windows with the GNU
  toolchain (MSYS2).
- **Determinant evaluation is not available for `Genie::Native`**: requesting it
  returns `"determinant evaluation is not available for this Genie"`.
- **Edition 2024 and Rust 1.85** are required.

### Added

- `Genie::Native`, `SolverNative`, `ComplexSolverNative`, and `SolverNative::stats()`,
  which exposes fill ratio, flop estimate, and timings.
- UMFPACK for the MSVC toolchain on Windows, taken from vcpkg; the MSYS2 route keeps
  UMFPACK and MUMPS.
- MUMPS compilation on macOS (`zscripts/macos-compile-mumps.bash`, built with
  Homebrew's gfortran and Accelerate).
- WebAssembly support for `wasm32-unknown-unknown` and `wasm32-wasip1`, with a
  browser smoke test in CI.
- `CHANGELOG.md` (this file).

### Notes

- `StatsLinSol` is unchanged; the Native counters are exposed by
  `SolverNative::stats()`.
- A binary distribution that links `russell_lab` also links `algebra_linear`
  (BSD-3-Clause) and must reproduce its notice; see the crate README.
