use super::{CooMatrix, CscMatrix, IterativeMethod, LinSolParams, LinSolTrait, Scaling, StatsLinSol, Sym, solve_many_checked};
use crate::StrError;
use algebra_linear::iterative::{Config, Error, Solver, Stats};
use algebra_linear::lapack::{LapackError, dgetrf};
use russell_lab::{Matrix, Stopwatch, Vector};

/// Under [`IterativeMethod::Auto`], systems up to this dimension use dense LAPACK LU (`dgetrf`)
/// directly for machine-precision accuracy and minimal overhead on small ODE/spectral systems.
const SMALL_DENSE_THRESHOLD: usize = 256;

/// Scatters a CSC matrix into a column-major dense `n x n` buffer and factorizes it with `dgetrf`.
fn factorize_dense_csc(n: usize, col_ptr: &[usize], row_idx: &[usize], values: &[f64], lu: &mut Vec<f64>) -> Result<Vec<usize>, StrError> {
    if !values.iter().all(|v| v.is_finite()) {
        return Err("the matrix or vector has a NaN or infinite entry");
    }
    lu.clear();
    lu.resize(n * n, 0.0);
    for col in 0..n {
        let base = col * n;
        for k in col_ptr[col]..col_ptr[col + 1] {
            lu[base + row_idx[k]] += values[k];
        }
    }
    match dgetrf(lu, n) {
        Ok((ipiv, _det)) => Ok(ipiv),
        Err(LapackError::Singular) => Err("the matrix is singular"),
        Err(_) => Err("the matrix or vector shape is inconsistent"),
    }
}

/// Solves `P L U x = b` in place using factors produced by `algebra_linear::lapack::dgetrf`.
fn solve_dense_lu(lu: &[f64], ipiv: &[usize], rhs: &[f64], x: &mut [f64]) -> Result<(), StrError> {
    if !rhs.iter().all(|v| v.is_finite()) {
        return Err("the matrix or vector has a NaN or infinite entry");
    }
    let n = rhs.len();
    x.copy_from_slice(rhs);
    for k in 0..n {
        x.swap(k, ipiv[k]);
    }
    for i in 0..n {
        let mut sum = x[i];
        for j in 0..i {
            sum -= lu[i + j * n] * x[j];
        }
        x[i] = sum;
    }
    for i in (0..n).rev() {
        let mut sum = x[i];
        for j in (i + 1)..n {
            sum -= lu[i + j * n] * x[j];
        }
        x[i] = sum / lu[i + i * n];
    }
    Ok(())
}

enum RealBackend {
    Iterative(Box<Solver>),
    DenseLu { lu: Vec<f64>, ipiv: Vec<usize>, stats: Stats },
}

/// Maps an `algebra_linear::iterative` error to the crate's string error.
pub(crate) fn iterative_error(error: Error) -> StrError {
    match error {
        Error::BadShape(_) => "the matrix or vector shape is inconsistent",
        Error::NotFinite => "the matrix or vector has a NaN or infinite entry",
        Error::InvalidConfig(_) => "the iterative solver configuration is invalid",
        Error::SingularPreconditioner(_) => "the matrix is singular",
        Error::Breakdown { .. } => "the iterative solver encountered numerical breakdown",
        Error::NonConverged { .. } => "the iterative solver failed to converge",
        Error::NotSetup => "the function preprocess must be called before solve",
    }
}

/// Validates and translates `LinSolParams` into an `algebra_linear::iterative::Config`
/// together with a short human-readable method label.
pub(crate) fn resolve_iterative_config(params: &LinSolParams, symmetric_full: bool, force_general: bool) -> Result<(Config, &'static str), StrError> {
    if !params.iterative_rel_tol.is_finite() || params.iterative_rel_tol < 0.0 {
        return Err("the iterative relative tolerance must be finite and nonnegative");
    }
    if params.iterative_block_size == 0 {
        return Err("the iterative block size must be >= 1");
    }

    let bs = params.iterative_block_size;
    let use_spd = !force_general && symmetric_full && params.positive_definite;
    let (base, label) = match params.iterative_method {
        IterativeMethod::Auto => {
            if use_spd {
                (Config::auto_spd(), "AutoSpd")
            } else {
                (Config::auto_general(), "AutoGeneral")
            }
        }
        IterativeMethod::PcgAmg => (Config::pcg_amg(bs), "Pcg+Amg"),
        IterativeMethod::PcgBlockJacobi => (Config::pcg_block_jacobi(bs), "Pcg+BlockJacobi"),
        IterativeMethod::PcgSsor => (Config::pcg_ssor(1.1), "Pcg+Ssor"),
        IterativeMethod::GmresIlut => (Config::gmres_ilut(), "Gmres+Ilut"),
        IterativeMethod::BiCgStabIlu0 => (Config::bicgstab_ilu0(), "BiCgStab+Ilu0"),
    };

    let equilibrate = params.iterative_equilibrate || !matches!(params.scaling, Scaling::Auto | Scaling::No);
    let cfg = base
        .with_rel_tol(params.iterative_rel_tol)
        .with_max_iterations(params.iterative_max_iterations)
        .with_equilibration(equilibrate);
    Ok((cfg, label))
}

/// Solves sparse linear systems with the pure-Rust iterative solver from `algebra_linear`
///
/// This is the `Genie::Iterative` backend. It wraps [`algebra_linear::iterative::Solver`]
/// (Krylov drivers `PCG`, `BiCGSTAB`, and right-preconditioned restarted `GMRES` paired with
/// `BlockJacobi`, `SSOR`, `ILU(0)`, pivoted `ILUTP`, and block-aware Smoothed-Aggregation AMG).
/// It needs no external library and compiles for WebAssembly.
///
/// # Supported parameters
///
/// * `positive_definite`: when `true` on a `Sym::YesFull` matrix and `iterative_method` is
///   `Auto`, selects `AutoSpd` (`PCG` + block-aware `SA-AMG` with automatic block-size
///   detection); otherwise `Auto` selects `AutoGeneral` (profile-driven equilibration,
///   `MC64`-lite/`RCM` ordering, `GMRES`/`FGMRES` with `ILUTP` or parallel `RAS`).
///   Systems with `n <= 256` under `Auto` use dense LAPACK LU (`dgetrf`).
/// * `iterative_method`: overrides the Krylov + preconditioner preset (`Auto`, `PcgAmg`,
///   `PcgBlockJacobi`, `PcgSsor`, `GmresIlut`, or `BiCgStabIlu0`).
/// * `iterative_rel_tol`: relative residual tolerance (default `1e-8`).
/// * `iterative_max_iterations`: iteration cap (`0` lets `algebra_linear` choose automatically).
/// * `iterative_block_size`: nodal DOF block size for explicit `BlockJacobi` and `SA-AMG`
///   presets (default `1`; `AutoSpd` detects the block size automatically).
/// * `iterative_equilibrate` / `scaling`: forces symmetric diagonal scaling (`PCG`) or
///   Ruiz equilibration (`GMRES`/`BiCGSTAB`) even when automatic profiling would skip it.
/// * `compute_determinant`: not available; `preprocess` returns an error.
/// * `compute_error_estimates` and `compute_condition_numbers`: not available;
///   the corresponding statistics stay zero.
///
/// # Examples
///
/// ```
/// use russell_lab::{vec_approx_eq, Vector};
/// use russell_sparse::prelude::*;
/// use russell_sparse::StrError;
///
/// fn main() -> Result<(), StrError> {
///     let ndim = 3;
///     let nnz = 5;
///
///     let mut solver = SolverIterative::new()?;
///
///     // ┌                   ┐
///     // │   0.2   0.2     0 │
///     // │   0.5 -0.25     0 │
///     // │     0     0  0.25 │
///     // └                   ┘
///     let mut coo = CooMatrix::new(ndim, ndim, nnz, Sym::No)?;
///     coo.put(0, 0, 0.2)?;
///     coo.put(0, 1, 0.2)?;
///     coo.put(1, 0, 0.5)?;
///     coo.put(1, 1, -0.25)?;
///     coo.put(2, 2, 0.25)?;
///
///     solver.preprocess(&coo, None)?;
///
///     let rhs = Vector::from(&[1.0, 1.0, 1.0]);
///     let mut x = Vector::new(ndim);
///     solver.solve(&mut x, &rhs, false)?;
///
///     let correct = vec![3.0, 2.0, 4.0];
///     vec_approx_eq(&x, &correct, 1e-12);
///     Ok(())
/// }
/// ```
pub struct SolverIterative {
    /// The underlying solver backend (iterative Krylov or dense LU for small `Auto` systems)
    backend: Option<RealBackend>,

    /// Label for the selected Krylov + preconditioner combination
    effective_method: &'static str,

    /// Whether equilibration was enabled on the last preprocess
    effective_equilibrate: bool,

    /// Indicates whether the solver has been initialized or not
    initialized: bool,

    /// Parameters used by the first `preprocess`, which a refactorization may repeat
    initialized_params: LinSolParams,

    /// Indicates whether the sparse matrix has been preprocessed or not
    preprocessed: bool,

    /// Holds the symmetric flag saved at the first preprocess
    initialized_sym: Sym,

    /// Holds the matrix dimension saved at the first preprocess
    initialized_ndim: usize,

    /// Holds the number of non-zeros saved at the first preprocess
    initialized_nnz: usize,

    /// Saved CSC sparsity pattern to detect structural changes on subsequent preprocess calls
    initialized_col_ptr: Vec<usize>,
    initialized_row_idx: Vec<usize>,

    /// Stopwatch to measure computation times
    stopwatch: Stopwatch,

    /// Time spent converting COO -> CSC in nanoseconds
    time_initialize_ns: u128,

    /// Time spent building the preconditioner in nanoseconds
    time_preprocess_ns: u128,

    /// Time spent on the Krylov solve in nanoseconds
    time_solve_ns: u128,
}

impl SolverIterative {
    /// Allocates a new instance
    pub fn new() -> Result<Self, StrError> {
        Ok(SolverIterative {
            backend: None,
            effective_method: "",
            effective_equilibrate: false,
            initialized: false,
            initialized_params: LinSolParams::new(),
            preprocessed: false,
            initialized_sym: Sym::No,
            initialized_ndim: 0,
            initialized_nnz: 0,
            initialized_col_ptr: Vec::new(),
            initialized_row_idx: Vec::new(),
            stopwatch: Stopwatch::new(),
            time_initialize_ns: 0,
            time_preprocess_ns: 0,
            time_solve_ns: 0,
        })
    }

    /// Returns the statistics of the last setup/solve, if any
    pub fn stats(&self) -> Option<&Stats> {
        match self.backend.as_ref()? {
            RealBackend::Iterative(s) => s.stats(),
            RealBackend::DenseLu { stats, .. } => Some(stats),
        }
    }

    /// Runs either a cold (`warm = false`) or warm-started (`warm = true`) solve.
    fn solve_inner(&mut self, x: &mut Vector, rhs: &Vector, warm: bool) -> Result<(), StrError> {
        if !self.preprocessed {
            return Err("the function preprocess must be called before solve");
        }
        if x.dim() != self.initialized_ndim {
            return Err("the dimension of the vector of unknown values x is incorrect");
        }
        if rhs.dim() != self.initialized_ndim {
            return Err("the dimension of the right-hand side vector is incorrect");
        }
        self.stopwatch.reset();
        match self.backend.as_mut().unwrap() {
            RealBackend::Iterative(solver) => {
                let res = if warm {
                    solver.solve_warm(rhs.as_data(), x.as_mut_data())
                } else {
                    solver.solve(rhs.as_data(), x.as_mut_data())
                };
                res.map_err(iterative_error)?;
                self.time_solve_ns = self.stopwatch.stop();
            }
            RealBackend::DenseLu { lu, ipiv, stats } => {
                if warm && !x.as_data().iter().all(|v| v.is_finite()) {
                    return Err("the matrix or vector has a NaN or infinite entry");
                }
                solve_dense_lu(lu, ipiv, rhs.as_data(), x.as_mut_data())?;
                self.time_solve_ns = self.stopwatch.stop();
                stats.solve_ns = self.time_solve_ns as u64;
                stats.iterations = 0;
                stats.rel_residual = 0.0;
                stats.converged = true;
            }
        }
        Ok(())
    }
}

impl LinSolTrait for SolverIterative {
    fn preprocess(&mut self, mat: &CooMatrix, params: Option<LinSolParams>) -> Result<(), StrError> {
        if self.initialized {
            if mat.symmetric != self.initialized_sym {
                return Err("subsequent factorizations must use the same matrix (symmetric differs)");
            }
            if mat.nrow != self.initialized_ndim || mat.ncol != self.initialized_ndim {
                return Err("subsequent factorizations must use the same matrix (ndim differs)");
            }
            if mat.nnz != self.initialized_nnz {
                return Err("subsequent factorizations must use the same matrix (nnz differs)");
            }
            if let Some(p) = params {
                if p != self.initialized_params {
                    return Err("subsequent factorizations must not change LinSolParams");
                }
            }
            self.stopwatch.reset();
            let csc = CscMatrix::from_coo(mat)?;
            let nnz = csc.get_info().2;
            let col_pointers: Vec<usize> = csc.get_col_pointers()[..=mat.ncol].iter().map(|&p| p as usize).collect();
            let row_indices: Vec<usize> = csc.get_row_indices()[..nnz].iter().map(|&i| i as usize).collect();
            if col_pointers != self.initialized_col_ptr || row_indices != self.initialized_row_idx {
                return Err("the structure of the matrix changed; allocate a new solver");
            }
            self.preprocessed = false;
            match self.backend.as_mut().unwrap() {
                RealBackend::Iterative(solver) => {
                    let res = if mat.symmetric == Sym::YesFull {
                        solver.setup_symmetric_csc(&col_pointers, &row_indices, &csc.get_values()[..nnz])
                    } else {
                        solver.setup_csc(&col_pointers, &row_indices, &csc.get_values()[..nnz])
                    };
                    res.map_err(iterative_error)?;
                    self.time_preprocess_ns = self.stopwatch.stop();
                }
                RealBackend::DenseLu { lu, ipiv, stats } => {
                    *ipiv = factorize_dense_csc(mat.nrow, &col_pointers, &row_indices, &csc.get_values()[..nnz], lu)?;
                    self.time_preprocess_ns = self.stopwatch.stop();
                    stats.setup_ns = self.time_preprocess_ns as u64;
                    stats.nnz_matrix = nnz;
                    stats.nnz_precond = mat.nrow * mat.nrow;
                }
            }
        } else {
            if mat.nrow != mat.ncol {
                return Err("the matrix must be square");
            }
            if mat.nnz < 1 {
                return Err("the COO matrix must have at least one non-zero value");
            }
            if mat.symmetric == Sym::YesLower || mat.symmetric == Sym::YesUpper {
                return Err("Iterative requires Sym::YesFull for symmetric matrices");
            }
            let effective_params = params.unwrap_or_else(LinSolParams::new);
            if effective_params.compute_determinant {
                return Err("determinant evaluation is not available for this Genie");
            }
            let (cfg, label) = resolve_iterative_config(&effective_params, mat.symmetric == Sym::YesFull, false)?;

            self.stopwatch.reset();
            let csc = CscMatrix::from_coo(mat)?;
            let nnz = csc.get_info().2;
            let col_pointers: Vec<usize> = csc.get_col_pointers()[..=mat.ncol].iter().map(|&p| p as usize).collect();
            let row_indices: Vec<usize> = csc.get_row_indices()[..nnz].iter().map(|&i| i as usize).collect();
            self.time_initialize_ns = self.stopwatch.stop();

            let use_dense = effective_params.iterative_method == IterativeMethod::Auto && mat.nrow <= SMALL_DENSE_THRESHOLD;

            self.stopwatch.reset();
            let (backend, effective_label) = if use_dense {
                let mut lu = Vec::new();
                let ipiv = factorize_dense_csc(mat.nrow, &col_pointers, &row_indices, &csc.get_values()[..nnz], &mut lu)?;
                let elapsed = self.stopwatch.stop();
                let stats = Stats {
                    setup_ns: elapsed as u64,
                    nnz_matrix: nnz,
                    nnz_precond: mat.nrow * mat.nrow,
                    ..Stats::default()
                };
                self.time_preprocess_ns = elapsed;
                (RealBackend::DenseLu { lu, ipiv, stats }, "DenseLu")
            } else {
                let mut solver = Solver::new(cfg);
                let res = if mat.symmetric == Sym::YesFull {
                    solver.setup_symmetric_csc(&col_pointers, &row_indices, &csc.get_values()[..nnz])
                } else {
                    solver.setup_csc(&col_pointers, &row_indices, &csc.get_values()[..nnz])
                };
                res.map_err(iterative_error)?;
                self.time_preprocess_ns = self.stopwatch.stop();
                (RealBackend::Iterative(Box::new(solver)), label)
            };

            self.initialized_params = effective_params;
            self.initialized_sym = mat.symmetric;
            self.initialized_ndim = mat.nrow;
            self.initialized_nnz = mat.nnz;
            self.initialized_col_ptr = col_pointers;
            self.initialized_row_idx = row_indices;
            self.effective_method = effective_label;
            self.effective_equilibrate = !use_dense && cfg.equilibrate;
            self.backend = Some(backend);
            self.initialized = true;
        }

        self.preprocessed = true;
        Ok(())
    }

    fn solve(&mut self, x: &mut Vector, rhs: &Vector, _verbose: bool) -> Result<(), StrError> {
        self.solve_inner(x, rhs, false)
    }

    fn solve_warm(&mut self, x: &mut Vector, rhs: &Vector, _verbose: bool) -> Result<(), StrError> {
        self.solve_inner(x, rhs, true)
    }

    fn solve_many(&mut self, x: &mut Matrix, rhs: &Matrix, verbose: bool) -> Result<(), StrError> {
        self.time_solve_ns = solve_many_checked(self, self.preprocessed, self.initialized_ndim, x, rhs, verbose)?;
        Ok(())
    }

    fn update_stats(&self, stats: &mut StatsLinSol) {
        stats.main.solver = "Iterative".to_string();
        stats.output.effective_ordering = "Natural".to_string();
        stats.output.effective_scaling = if self.effective_equilibrate {
            "Equilibrated".to_string()
        } else {
            "No".to_string()
        };
        stats.output.iterative_method = self.effective_method.to_string();
        if let Some(st) = self.stats() {
            stats.output.iterative_iterations = st.iterations;
            stats.output.iterative_rel_residual = st.rel_residual;
        }
        stats.time_nanoseconds.initialize_array.push(self.time_initialize_ns);
        stats.time_nanoseconds.preprocess_array.push(self.time_preprocess_ns);
        stats.time_nanoseconds.solve_array.push(self.time_solve_ns);
    }

    fn get_ns_init(&self) -> u128 {
        self.time_initialize_ns
    }

    fn get_ns_preprocess(&self) -> u128 {
        self.time_preprocess_ns
    }

    fn get_ns_solve(&self) -> u128 {
        self.time_solve_ns
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CooMatrix, Samples};
    use russell_lab::vec_approx_eq;

    #[test]
    fn new_and_preprocess_errors_work() {
        let mut solver = SolverIterative::new().unwrap();
        assert!(!solver.preprocessed);
        assert!(solver.stats().is_none());

        // empty COO
        let coo = CooMatrix::new(1, 1, 1, Sym::No).unwrap();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("the COO matrix must have at least one non-zero value")
        );

        // rectangular
        let (coo, _, _, _) = Samples::rectangular_1x7();
        assert_eq!(solver.preprocess(&coo, None).err(), Some("the matrix must be square"));

        // symmetric storage must be full
        let (coo, _, _, _) = Samples::mkl_symmetric_5x5_lower(false, false);
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("Iterative requires Sym::YesFull for symmetric matrices")
        );

        // determinant is not available
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        coo.put(1, 1, 2.0).unwrap();
        let mut params = LinSolParams::new();
        params.compute_determinant = true;
        assert_eq!(
            solver.preprocess(&coo, Some(params)).err(),
            Some("determinant evaluation is not available for this Genie")
        );

        // invalid tolerance / block_size rejected before initialization
        for bad in [-0.1, f64::NAN, f64::INFINITY] {
            let mut bad_params = LinSolParams::new();
            bad_params.iterative_rel_tol = bad;
            assert_eq!(
                solver.preprocess(&coo, Some(bad_params)).err(),
                Some("the iterative relative tolerance must be finite and nonnegative")
            );
        }
        let mut zero_bs = LinSolParams::new();
        zero_bs.iterative_block_size = 0;
        assert_eq!(
            solver.preprocess(&coo, Some(zero_bs)).err(),
            Some("the iterative block size must be >= 1")
        );

        // structure changes are refused
        solver.preprocess(&coo, None).unwrap();
        let mut other = CooMatrix::new(2, 2, 2, Sym::YesFull).unwrap();
        other.put(0, 0, 1.0).unwrap();
        other.put(1, 1, 2.0).unwrap();
        assert_eq!(
            solver.preprocess(&other, None).err(),
            Some("subsequent factorizations must use the same matrix (symmetric differs)")
        );
        let mut other = CooMatrix::new(1, 1, 1, Sym::No).unwrap();
        other.put(0, 0, 1.0).unwrap();
        assert_eq!(
            solver.preprocess(&other, None).err(),
            Some("subsequent factorizations must use the same matrix (ndim differs)")
        );
        let mut other = CooMatrix::new(2, 2, 1, Sym::No).unwrap();
        other.put(0, 0, 1.0).unwrap();
        assert_eq!(
            solver.preprocess(&other, None).err(),
            Some("subsequent factorizations must use the same matrix (nnz differs)")
        );
    }

    #[test]
    fn preprocess_works_and_validates_refactorization() {
        let mut solver = SolverIterative::new().unwrap();
        let (coo, _, _, _) = Samples::umfpack_unsymmetric_5x5();
        solver.preprocess(&coo, None).unwrap();
        assert!(solver.preprocessed);
        let stats = solver.stats().unwrap();
        assert!(stats.nnz_matrix >= 5);

        let init = solver.get_ns_init();
        solver.preprocess(&coo, None).unwrap();
        assert_eq!(solver.get_ns_init(), init);
        solver.preprocess(&coo, Some(LinSolParams::new())).unwrap();
        assert_eq!(solver.get_ns_init(), init);

        let mut changed = LinSolParams::new();
        changed.iterative_method = IterativeMethod::BiCgStabIlu0;
        assert_eq!(
            solver.preprocess(&coo, Some(changed)),
            Err("subsequent factorizations must not change LinSolParams")
        );

        // Changing only values is allowed.
        let mut other = CooMatrix::new(5, 5, coo.nnz, Sym::No).unwrap();
        for k in 0..coo.nnz {
            let i = coo.indices_i[k] as usize;
            let j = coo.indices_j[k] as usize;
            let value = if i == j { 2.0 } else { coo.values[k] };
            other.put(i, j, value).unwrap();
        }
        solver.preprocess(&other, None).unwrap();
    }

    #[test]
    fn preprocess_detects_a_reordered_pattern() {
        let mut a = CooMatrix::new(2, 2, 3, Sym::No).unwrap();
        a.put(0, 0, 1.0).unwrap();
        a.put(0, 1, 2.0).unwrap();
        a.put(1, 1, 3.0).unwrap();
        let mut b = CooMatrix::new(2, 2, 3, Sym::No).unwrap();
        b.put(0, 1, 2.0).unwrap();
        b.put(1, 0, 1.0).unwrap();
        b.put(1, 1, 3.0).unwrap();

        let mut solver = SolverIterative::new().unwrap();
        solver.preprocess(&a, None).unwrap();
        assert_eq!(
            solver.preprocess(&b, None),
            Err("the structure of the matrix changed; allocate a new solver")
        );
    }

    #[test]
    fn preprocess_fails_on_singular_matrix() {
        let mut solver = SolverIterative::new().unwrap();
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        coo.put(1, 1, 0.0).unwrap();
        assert_eq!(solver.preprocess(&coo, None), Err("the matrix is singular"));
    }

    #[test]
    fn failed_refactorization_clears_preprocessed_flag() {
        let mut solver = SolverIterative::new().unwrap();
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 2.0).unwrap();
        coo.put(1, 1, 5.0).unwrap();
        solver.preprocess(&coo, None).unwrap();
        assert!(solver.preprocessed);

        let mut singular = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        singular.put(0, 0, 2.0).unwrap();
        singular.put(1, 1, 0.0).unwrap();
        assert_eq!(solver.preprocess(&singular, None), Err("the matrix is singular"));
        assert!(!solver.preprocessed);

        let rhs = Vector::from(&[1.0, 2.0]);
        let mut x = Vector::new(2);
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the function preprocess must be called before solve")
        );
    }

    #[test]
    fn solve_handles_errors() {
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 123.0).unwrap();
        coo.put(1, 1, 456.0).unwrap();
        let mut solver = SolverIterative::new().unwrap();
        let mut x = Vector::new(2);
        let rhs = Vector::new(2);
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the function preprocess must be called before solve")
        );
        let mut x = Vector::new(1);
        solver.preprocess(&coo, None).unwrap();
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the dimension of the vector of unknown values x is incorrect")
        );
        let mut x = Vector::new(2);
        let rhs = Vector::new(1);
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the dimension of the right-hand side vector is incorrect")
        );
    }

    #[test]
    fn solve_works_unsymmetric_symmetric_and_spd_methods() {
        let mut solver = SolverIterative::new().unwrap();
        let (coo, _, _, _) = Samples::umfpack_unsymmetric_5x5();
        let rhs = Vector::from(&[8.0, 45.0, -3.0, 3.0, 19.0]);
        let x_correct = &[1.0, 2.0, 3.0, 4.0, 5.0];
        let mut x = Vector::new(5);
        solver.preprocess(&coo, None).unwrap();
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, x_correct, 1e-11);

        let mut stats = StatsLinSol::new();
        solver.update_stats(&mut stats);
        assert_eq!(stats.main.solver, "Iterative");
        assert_eq!(stats.output.effective_ordering, "Natural");
        assert_eq!(stats.output.effective_scaling, "No");
        assert_eq!(stats.output.iterative_method, "DenseLu");
        assert!(stats.output.iterative_rel_residual <= 1e-11);
        assert!(solver.get_ns_init() > 0);
        assert!(solver.get_ns_preprocess() > 0);
        assert!(solver.get_ns_solve() > 0);

        // Explicit GmresIlut bypasses the small-system dense fast path.
        let mut gmres_params = LinSolParams::new();
        gmres_params.iterative_method = IterativeMethod::GmresIlut;
        let mut gmres_solver = SolverIterative::new().unwrap();
        gmres_solver.preprocess(&coo, Some(gmres_params)).unwrap();
        let mut x_gmres = Vector::new(5);
        gmres_solver.solve(&mut x_gmres, &rhs, false).unwrap();
        vec_approx_eq(&x_gmres, x_correct, 1e-11);
        let mut gmres_stats = StatsLinSol::new();
        gmres_solver.update_stats(&mut gmres_stats);
        assert_eq!(gmres_stats.output.iterative_method, "Gmres+Ilut");

        // Symmetric indefinite full matrix.
        let mut solver = SolverIterative::new().unwrap();
        let (coo, _, _, _) = Samples::mkl_symmetric_5x5_full();
        let rhs = Vector::from(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let x_correct = &[-979.0 / 3.0, 983.0, 1961.0 / 12.0, 398.0, 123.0 / 2.0];
        let mut x = Vector::new(5);
        solver.preprocess(&coo, None).unwrap();
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, x_correct, 1e-9);

        // SPD matrix across explicit presets.
        let (spd, _, _, _) = Samples::positive_definite_3x3_full();
        let rhs_spd = Vector::from(&[1.0, 2.0, 3.0]);
        let mut x_ref = Vector::new(3);
        for method in [
            IterativeMethod::Auto,
            IterativeMethod::PcgAmg,
            IterativeMethod::PcgBlockJacobi,
            IterativeMethod::PcgSsor,
            IterativeMethod::GmresIlut,
            IterativeMethod::BiCgStabIlu0,
        ] {
            let mut params = LinSolParams::new();
            params.positive_definite = true;
            params.iterative_method = method;
            params.iterative_equilibrate = matches!(method, IterativeMethod::PcgSsor);
            let mut s = SolverIterative::new().unwrap();
            s.preprocess(&spd, Some(params)).unwrap();
            let mut xs = Vector::new(3);
            s.solve(&mut xs, &rhs_spd, false).unwrap();
            if method == IterativeMethod::Auto {
                x_ref = xs;
            } else {
                vec_approx_eq(&xs, &x_ref, 1e-10);
            }
        }
    }

    #[test]
    fn iterative_error_maps_every_variant() {
        assert_eq!(iterative_error(Error::BadShape("x")), "the matrix or vector shape is inconsistent");
        assert_eq!(iterative_error(Error::NotFinite), "the matrix or vector has a NaN or infinite entry");
        assert_eq!(
            iterative_error(Error::InvalidConfig("x")),
            "the iterative solver configuration is invalid"
        );
        assert_eq!(iterative_error(Error::SingularPreconditioner("x")), "the matrix is singular");
        assert_eq!(
            iterative_error(Error::Breakdown { method: "PCG", iteration: 0 }),
            "the iterative solver encountered numerical breakdown"
        );
        assert_eq!(
            iterative_error(Error::NonConverged {
                iterations: 10,
                rel_residual: 1.0
            }),
            "the iterative solver failed to converge"
        );
        assert_eq!(iterative_error(Error::NotSetup), "the function preprocess must be called before solve");
    }

    #[test]
    fn auto_uses_iterative_above_small_dense_threshold() {
        let n = SMALL_DENSE_THRESHOLD + 16;
        let mut coo = CooMatrix::new(n, n, 3 * n, Sym::YesFull).unwrap();
        let mut rhs = Vector::new(n);
        for i in 0..n {
            coo.put(i, i, 4.0).unwrap();
            let mut b = 4.0;
            if i > 0 {
                coo.put(i, i - 1, -1.0).unwrap();
                b -= 1.0;
            }
            if i + 1 < n {
                coo.put(i, i + 1, -1.0).unwrap();
                b -= 1.0;
            }
            rhs[i] = b;
        }
        let mut params = LinSolParams::new();
        params.positive_definite = true;
        let mut solver = SolverIterative::new().unwrap();
        solver.preprocess(&coo, Some(params)).unwrap();
        let mut x = Vector::new(n);
        solver.solve(&mut x, &rhs, false).unwrap();
        let expected = Vector::filled(n, 1.0);
        vec_approx_eq(&x, &expected, 1e-7);

        let mut stats = StatsLinSol::new();
        solver.update_stats(&mut stats);
        assert_eq!(stats.output.iterative_method, "AutoSpd");
        assert!(stats.output.iterative_iterations > 0);
    }

    fn build_2d_laplacian(nx: usize, ny: usize) -> CooMatrix {
        let n = nx * ny;
        let mut coo = CooMatrix::new(n, n, 5 * n, Sym::YesFull).unwrap();
        for j in 0..ny {
            for i in 0..nx {
                let row = j * nx + i;
                coo.put(row, row, 4.0).unwrap();
                if i > 0 {
                    coo.put(row, row - 1, -1.0).unwrap();
                }
                if i + 1 < nx {
                    coo.put(row, row + 1, -1.0).unwrap();
                }
                if j > 0 {
                    coo.put(row, row - nx, -1.0).unwrap();
                }
                if j + 1 < ny {
                    coo.put(row, row + nx, -1.0).unwrap();
                }
            }
        }
        coo
    }

    fn build_2d_convection_diffusion(nx: usize, ny: usize, peclet: f64) -> CooMatrix {
        let n = nx * ny;
        let mut coo = CooMatrix::new(n, n, 5 * n, Sym::No).unwrap();
        for j in 0..ny {
            for i in 0..nx {
                let row = j * nx + i;
                // 5-point diffusion + upwind advection in x and y
                coo.put(row, row, 4.0 + 2.0 * peclet).unwrap();
                if i > 0 {
                    coo.put(row, row - 1, -1.0 - peclet).unwrap();
                }
                if i + 1 < nx {
                    coo.put(row, row + 1, -1.0).unwrap();
                }
                if j > 0 {
                    coo.put(row, row - nx, -1.0 - peclet).unwrap();
                }
                if j + 1 < ny {
                    coo.put(row, row + nx, -1.0).unwrap();
                }
            }
        }
        coo
    }

    #[test]
    fn solve_warm_handles_errors_and_dense_lu() {
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 2.0).unwrap();
        coo.put(1, 1, 4.0).unwrap();
        let mut solver = SolverIterative::new().unwrap();
        let mut x = Vector::new(2);
        let rhs = Vector::from(&[6.0, 12.0]);
        assert_eq!(
            solver.solve_warm(&mut x, &rhs, false),
            Err("the function preprocess must be called before solve")
        );

        solver.preprocess(&coo, None).unwrap();
        let mut x_bad = Vector::new(1);
        assert_eq!(
            solver.solve_warm(&mut x_bad, &rhs, false),
            Err("the dimension of the vector of unknown values x is incorrect")
        );
        let rhs_bad = Vector::new(1);
        assert_eq!(
            solver.solve_warm(&mut x, &rhs_bad, false),
            Err("the dimension of the right-hand side vector is incorrect")
        );

        // Small DenseLu path ignores a finite initial guess and solves directly, while
        // rejecting a non-finite initial guess consistently with the iterative path.
        x[0] = f64::NAN;
        assert_eq!(
            solver.solve_warm(&mut x, &rhs, false),
            Err("the matrix or vector has a NaN or infinite entry")
        );
        x[0] = 99.0;
        x[1] = -99.0;
        solver.solve_warm(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, &[3.0, 3.0], 1e-14);
        assert_eq!(solver.stats().unwrap().iterations, 0);
    }

    #[test]
    fn solve_warm_reduces_iterations_spd_2d_laplacian() {
        let (nx, ny) = (20, 20);
        let n = nx * ny;
        let coo = build_2d_laplacian(nx, ny);

        let mut x_exact = Vector::new(n);
        for j in 0..ny {
            for i in 0..nx {
                let xi = (i as f64 + 1.0) / (nx as f64 + 1.0);
                let yj = (j as f64 + 1.0) / (ny as f64 + 1.0);
                x_exact[j * nx + i] = (std::f64::consts::PI * xi).sin() * (std::f64::consts::PI * yj).sin() + 0.3 * xi;
            }
        }
        let mut rhs = Vector::new(n);
        coo.mat_vec_mul(&mut rhs, 1.0, &x_exact).unwrap();

        let mut params = LinSolParams::new();
        params.positive_definite = true;
        params.iterative_rel_tol = 1e-10;
        let mut solver = SolverIterative::new().unwrap();
        solver.preprocess(&coo, Some(params)).unwrap();

        // Cold solve
        let mut x_cold = Vector::new(n);
        solver.solve(&mut x_cold, &rhs, false).unwrap();
        let iters_cold = solver.stats().unwrap().iterations;
        vec_approx_eq(&x_cold, &x_exact, 1e-8);
        assert!(iters_cold >= 2, "expected multiple cold iterations, got {iters_cold}");

        // Warm solve from a slightly perturbed exact solution
        let mut x_warm = x_exact.clone();
        for k in 0..n {
            x_warm[k] += 1e-5 * ((k as f64 * 0.7).sin());
        }
        solver.solve_warm(&mut x_warm, &rhs, false).unwrap();
        let iters_warm = solver.stats().unwrap().iterations;
        vec_approx_eq(&x_warm, &x_exact, 1e-8);
        assert!(
            iters_warm < iters_cold,
            "expected warm iterations ({iters_warm}) < cold iterations ({iters_cold})"
        );

        // Warm solve from the exact solution converges in 0 or 1 iterations
        let mut x_from_exact = x_exact.clone();
        solver.solve_warm(&mut x_from_exact, &rhs, false).unwrap();
        let iters_exact = solver.stats().unwrap().iterations;
        vec_approx_eq(&x_from_exact, &x_exact, 1e-8);
        assert!(iters_exact <= 1, "expected <= 1 iteration from exact guess, got {iters_exact}");
    }

    #[test]
    fn solve_warm_reduces_iterations_unsymmetric_convection_diffusion() {
        let (nx, ny) = (20, 20);
        let n = nx * ny;
        let coo = build_2d_convection_diffusion(nx, ny, 0.4);

        let mut x_exact = Vector::new(n);
        for j in 0..ny {
            for i in 0..nx {
                let xi = (i as f64 + 1.0) / (nx as f64 + 1.0);
                let yj = (j as f64 + 1.0) / (ny as f64 + 1.0);
                x_exact[j * nx + i] = (std::f64::consts::PI * xi).sin() * (2.0 * std::f64::consts::PI * yj).cos() + 0.5;
            }
        }
        let mut rhs = Vector::new(n);
        coo.mat_vec_mul(&mut rhs, 1.0, &x_exact).unwrap();

        let mut params = LinSolParams::new();
        params.iterative_method = IterativeMethod::BiCgStabIlu0;
        params.iterative_rel_tol = 1e-10;
        let mut solver = SolverIterative::new().unwrap();
        solver.preprocess(&coo, Some(params)).unwrap();

        // Cold solve
        let mut x_cold = Vector::new(n);
        solver.solve(&mut x_cold, &rhs, false).unwrap();
        let iters_cold = solver.stats().unwrap().iterations;
        vec_approx_eq(&x_cold, &x_exact, 1e-8);
        assert!(iters_cold >= 2, "expected multiple cold iterations, got {iters_cold}");

        // Warm solve from perturbed exact solution
        let mut x_warm = x_exact.clone();
        for k in 0..n {
            x_warm[k] += 1e-5 * ((k as f64 * 1.1).cos());
        }
        solver.solve_warm(&mut x_warm, &rhs, false).unwrap();
        let iters_warm = solver.stats().unwrap().iterations;
        vec_approx_eq(&x_warm, &x_exact, 1e-8);
        assert!(
            iters_warm < iters_cold,
            "expected warm iterations ({iters_warm}) < cold iterations ({iters_cold})"
        );

        // Warm solve from exact solution
        let mut x_from_exact = x_exact.clone();
        solver.solve_warm(&mut x_from_exact, &rhs, false).unwrap();
        let iters_exact = solver.stats().unwrap().iterations;
        vec_approx_eq(&x_from_exact, &x_exact, 1e-8);
        assert!(iters_exact <= 1, "expected <= 1 iteration from exact guess, got {iters_exact}");
    }

    #[test]
    fn solve_many_works_for_iterative_solver() {
        use russell_lab::{Matrix, mat_approx_eq};

        let (nx, ny) = (20, 20);
        let n = nx * ny;
        let nrhs = 4;
        let coo = build_2d_laplacian(nx, ny);

        let mut x_exact = Matrix::new(n, nrhs);
        let mut rhs = Matrix::new(n, nrhs);
        let mut col_x = Vector::new(n);
        let mut col_b = Vector::new(n);
        for c in 0..nrhs {
            for i in 0..n {
                col_x[i] = ((c + 1) as f64) * ((i as f64 * 0.05).sin() + 1.0);
                x_exact.set(i, c, col_x[i]);
            }
            coo.mat_vec_mul(&mut col_b, 1.0, &col_x).unwrap();
            for i in 0..n {
                rhs.set(i, c, col_b[i]);
            }
        }

        let mut params = LinSolParams::new();
        params.positive_definite = true;
        params.iterative_rel_tol = 1e-10;
        let mut solver = SolverIterative::new().unwrap();
        solver.preprocess(&coo, Some(params)).unwrap();

        let mut x = Matrix::new(n, nrhs);
        solver.solve_many(&mut x, &rhs, false).unwrap();
        mat_approx_eq(&x, &x_exact, 1e-7);

        // Zero RHS columns is a no-op when shapes match
        let mut x_empty = Matrix::new(n, 0);
        let rhs_empty = Matrix::new(n, 0);
        solver.solve_many(&mut x_empty, &rhs_empty, false).unwrap();

        // Incompatible matrices fail
        let mut x_bad = Matrix::new(n, nrhs + 1);
        assert_eq!(solver.solve_many(&mut x_bad, &rhs, false), Err("matrices are incompatible"));

        // Mid-loop failure (NaN in column 1) propagates error after updating column 0
        let mut rhs_nan = rhs.clone();
        rhs_nan.set(0, 1, f64::NAN);
        let mut x_partial = Matrix::new(n, nrhs);
        assert_eq!(
            solver.solve_many(&mut x_partial, &rhs_nan, false),
            Err("the matrix or vector has a NaN or infinite entry")
        );
    }
}
