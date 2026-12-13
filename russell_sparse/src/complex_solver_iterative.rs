use super::{ComplexCooMatrix, ComplexCscMatrix, ComplexLinSolTrait, IterativeMethod, LinSolParams, StatsLinSol, Sym};
use crate::StrError;
use crate::solver_iterative::{iterative_error, resolve_iterative_config};
use algebra_linear::iterative::{Solver, Stats};
use algebra_linear::lapack::LapackError;
use algebra_linear::lapack::complex::zgetrf;
use russell_lab::{Complex64, ComplexVector, Stopwatch};

/// Under [`IterativeMethod::Auto`], complex systems up to this dimension use dense complex
/// LAPACK LU (`zgetrf`) directly for machine-precision accuracy and minimal overhead.
const SMALL_DENSE_THRESHOLD: usize = 256;

/// Scatters a complex CSC matrix into a column-major dense `n x n` buffer and factorizes it with `zgetrf`.
fn factorize_dense_complex_csc(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[Complex64],
    lu: &mut Vec<Complex64>,
) -> Result<Vec<usize>, StrError> {
    if !values.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
        return Err("the matrix or vector has a NaN or infinite entry");
    }
    lu.clear();
    lu.resize(n * n, Complex64::new(0.0, 0.0));
    for col in 0..n {
        let base = col * n;
        for k in col_ptr[col]..col_ptr[col + 1] {
            lu[base + row_idx[k]] += values[k];
        }
    }
    match zgetrf(lu, n) {
        Ok(ipiv) => Ok(ipiv),
        Err(LapackError::Singular) => Err("the matrix is singular"),
        Err(_) => Err("the matrix or vector shape is inconsistent"),
    }
}

/// Solves `P L U x = b` using factors produced by `algebra_linear::lapack::complex::zgetrf`.
fn solve_dense_complex_lu(lu: &[Complex64], ipiv: &[usize], rhs: &[Complex64], x: &mut [Complex64]) -> Result<(), StrError> {
    if !rhs.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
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

enum ComplexBackend {
    Iterative {
        solver: Box<Solver>,
        rhs_real: Vec<f64>,
        x_real: Vec<f64>,
    },
    DenseLu {
        lu: Vec<Complex64>,
        ipiv: Vec<usize>,
        stats: Stats,
    },
}

/// Converts an `n x n` complex CSC matrix `A = R + i I` into the exact `2n x 2n` real block
/// CSC matrix `[R, -I; I, R]`.
fn complex_csc_to_real_block_csc(n: usize, col_ptr: &[usize], row_idx: &[usize], values: &[Complex64]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n2 = 2 * n;
    let mut r_col_ptr = Vec::with_capacity(n2 + 1);
    let mut r_row_idx = Vec::with_capacity(values.len() * 4);
    let mut r_values = Vec::with_capacity(values.len() * 4);
    r_col_ptr.push(0);

    // First n columns: [R; I].
    for col in 0..n {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        for k in start..end {
            let re = values[k].re;
            if re != 0.0 {
                r_row_idx.push(row_idx[k]);
                r_values.push(re);
            }
        }
        for k in start..end {
            let im = values[k].im;
            if im != 0.0 {
                r_row_idx.push(row_idx[k] + n);
                r_values.push(im);
            }
        }
        r_col_ptr.push(r_row_idx.len());
    }

    // Second n columns: [-I; R].
    for col in 0..n {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        for k in start..end {
            let im = values[k].im;
            if im != 0.0 {
                r_row_idx.push(row_idx[k]);
                r_values.push(-im);
            }
        }
        for k in start..end {
            let re = values[k].re;
            if re != 0.0 {
                r_row_idx.push(row_idx[k] + n);
                r_values.push(re);
            }
        }
        r_col_ptr.push(r_row_idx.len());
    }

    (r_col_ptr, r_row_idx, r_values)
}

/// Solves complex sparse linear systems with the pure-Rust iterative solver from `algebra_linear`
///
/// Complex twin of [`SolverIterative`](crate::SolverIterative). Solves `A z = b` (`A = R + i I`)
/// by forming the exact `2n x 2n` real block equivalent `[R, -I; I, R] [x_r; x_i] = [b_r; b_i]`
/// and solving via [`algebra_linear::iterative::Solver`] (`GMRES + ILUTP` by default).
///
/// # Examples
///
/// ```
/// use russell_lab::cpx;
/// use russell_lab::ComplexVector;
/// use russell_sparse::prelude::*;
/// use russell_sparse::StrError;
///
/// fn main() -> Result<(), StrError> {
///     let mut coo = ComplexCooMatrix::new(2, 2, 4, Sym::No)?;
///     coo.put(0, 0, cpx!(1.0, 2.0))?;
///     coo.put(0, 1, cpx!(1.0, 0.0))?;
///     coo.put(1, 0, cpx!(1.0, 0.0))?;
///     coo.put(1, 1, cpx!(1.0, -1.0))?;
///
///     let mut solver = ComplexSolverIterative::new()?;
///     solver.preprocess(&coo, None)?;
///
///     let rhs = ComplexVector::from(&[cpx!(1.0, 0.0), cpx!(1.0, 0.0)]);
///     let mut x = ComplexVector::new(2);
///     solver.solve(&mut x, &rhs, false)?;
///     Ok(())
/// }
/// ```
pub struct ComplexSolverIterative {
    /// Holds the complex CSC matrix used in the last preprocess
    csc: Option<ComplexCscMatrix>,

    /// Underlying backend (`2n x 2n` real iterative solver or dense complex LU for small `Auto` systems)
    backend: Option<ComplexBackend>,

    /// Label for the selected Krylov + preconditioner combination
    effective_method: &'static str,

    /// Whether equilibration was enabled on the last preprocess
    effective_equilibrate: bool,

    /// Indicates whether the solver has been initialized or not
    initialized: bool,

    /// Parameters used by the first `preprocess`
    initialized_params: LinSolParams,

    /// Indicates whether the sparse matrix has been preprocessed or not
    preprocessed: bool,

    /// Holds the symmetric flag saved at the first preprocess
    initialized_sym: Sym,

    /// Holds the complex matrix dimension saved at the first preprocess
    initialized_ndim: usize,

    /// Holds the number of non-zeros saved at the first preprocess
    initialized_nnz: usize,

    /// Saved complex CSC sparsity pattern
    initialized_col_ptr: Vec<usize>,
    initialized_row_idx: Vec<usize>,

    /// Stopwatch to measure computation times
    stopwatch: Stopwatch,

    /// Time spent converting COO -> real block CSC in nanoseconds
    time_initialize_ns: u128,

    /// Time spent building the preconditioner in nanoseconds
    time_preprocess_ns: u128,

    /// Time spent on the Krylov solve in nanoseconds
    time_solve_ns: u128,
}

impl ComplexSolverIterative {
    /// Allocates a new instance
    pub fn new() -> Result<Self, StrError> {
        Ok(ComplexSolverIterative {
            csc: None,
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
            ComplexBackend::Iterative { solver, .. } => solver.stats(),
            ComplexBackend::DenseLu { stats, .. } => Some(stats),
        }
    }
}

impl ComplexLinSolTrait for ComplexSolverIterative {
    fn preprocess(&mut self, mat: &ComplexCooMatrix, params: Option<LinSolParams>) -> Result<(), StrError> {
        if self.initialized {
            if mat.symmetric != self.initialized_sym {
                return Err("subsequent factorizations must use the same matrix (symmetric differs)");
            }
            if mat.nrow != self.initialized_ndim {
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
            let csc = ComplexCscMatrix::from_coo(mat)?;
            let nnz = csc.get_info().2;
            let col_pointers: Vec<usize> = csc.get_col_pointers()[..=mat.ncol].iter().map(|&p| p as usize).collect();
            let row_indices: Vec<usize> = csc.get_row_indices()[..nnz].iter().map(|&i| i as usize).collect();
            if col_pointers != self.initialized_col_ptr || row_indices != self.initialized_row_idx {
                return Err("the structure of the matrix changed; allocate a new solver");
            }
            match self.backend.as_mut().unwrap() {
                ComplexBackend::Iterative { solver, .. } => {
                    let (r_col_ptr, r_row_idx, r_values) =
                        complex_csc_to_real_block_csc(mat.nrow, &col_pointers, &row_indices, &csc.get_values()[..nnz]);
                    solver.setup_csc(&r_col_ptr, &r_row_idx, &r_values).map_err(iterative_error)?;
                    self.time_preprocess_ns = self.stopwatch.stop();
                }
                ComplexBackend::DenseLu { lu, ipiv, stats } => {
                    *ipiv = factorize_dense_complex_csc(mat.nrow, &col_pointers, &row_indices, &csc.get_values()[..nnz], lu)?;
                    self.time_preprocess_ns = self.stopwatch.stop();
                    stats.setup_ns = self.time_preprocess_ns as u64;
                    stats.nnz_matrix = nnz;
                    stats.nnz_precond = mat.nrow * mat.nrow;
                }
            }
            self.csc = Some(csc);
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
            // The real block form [R, -I; I, R] is generally unsymmetric, so Auto selects GMRES+ILUTP.
            let (cfg, label) = resolve_iterative_config(&effective_params, false, true)?;

            let use_dense = effective_params.iterative_method == IterativeMethod::Auto && mat.nrow <= SMALL_DENSE_THRESHOLD;

            self.stopwatch.reset();
            let csc = ComplexCscMatrix::from_coo(mat)?;
            let nnz = csc.get_info().2;
            let col_pointers: Vec<usize> = csc.get_col_pointers()[..=mat.ncol].iter().map(|&p| p as usize).collect();
            let row_indices: Vec<usize> = csc.get_row_indices()[..nnz].iter().map(|&i| i as usize).collect();
            let real_block = if use_dense {
                None
            } else {
                Some(complex_csc_to_real_block_csc(
                    mat.nrow,
                    &col_pointers,
                    &row_indices,
                    &csc.get_values()[..nnz],
                ))
            };
            self.time_initialize_ns = self.stopwatch.stop();

            self.stopwatch.reset();
            let (backend, effective_label) = if use_dense {
                let mut lu = Vec::new();
                let ipiv = factorize_dense_complex_csc(mat.nrow, &col_pointers, &row_indices, &csc.get_values()[..nnz], &mut lu)?;
                let elapsed = self.stopwatch.stop();
                let stats = Stats {
                    setup_ns: elapsed as u64,
                    nnz_matrix: nnz,
                    nnz_precond: mat.nrow * mat.nrow,
                    ..Stats::default()
                };
                self.time_preprocess_ns = elapsed;
                (ComplexBackend::DenseLu { lu, ipiv, stats }, "DenseLu")
            } else {
                let (r_col_ptr, r_row_idx, r_values) = real_block.unwrap();
                let mut solver = Solver::new(cfg);
                solver.setup_csc(&r_col_ptr, &r_row_idx, &r_values).map_err(iterative_error)?;
                self.time_preprocess_ns = self.stopwatch.stop();
                (
                    ComplexBackend::Iterative {
                        solver: Box::new(solver),
                        rhs_real: vec![0.0; 2 * mat.nrow],
                        x_real: vec![0.0; 2 * mat.nrow],
                    },
                    label,
                )
            };

            self.initialized_params = effective_params;
            self.initialized_sym = mat.symmetric;
            self.initialized_ndim = mat.nrow;
            self.initialized_nnz = mat.nnz;
            self.initialized_col_ptr = col_pointers;
            self.initialized_row_idx = row_indices;
            self.effective_method = effective_label;
            self.effective_equilibrate = !use_dense && cfg.equilibrate;
            self.csc = Some(csc);
            self.backend = Some(backend);
            self.initialized = true;
        }

        self.preprocessed = true;
        Ok(())
    }

    fn solve(&mut self, x: &mut ComplexVector, rhs: &ComplexVector, _verbose: bool) -> Result<(), StrError> {
        if !self.preprocessed {
            return Err("the function preprocess must be called before solve");
        }
        let n = self.initialized_ndim;
        if x.dim() != n {
            return Err("the dimension of the vector of unknown values x is incorrect");
        }
        if rhs.dim() != n {
            return Err("the dimension of the right-hand side vector is incorrect");
        }
        match self.backend.as_mut().unwrap() {
            ComplexBackend::Iterative { solver, rhs_real, x_real } => {
                let rhs_data = rhs.as_data();
                for i in 0..n {
                    rhs_real[i] = rhs_data[i].re;
                    rhs_real[i + n] = rhs_data[i].im;
                }
                self.stopwatch.reset();
                solver.solve(rhs_real, x_real).map_err(iterative_error)?;
                self.time_solve_ns = self.stopwatch.stop();
                let x_data = x.as_mut_data();
                for i in 0..n {
                    x_data[i] = Complex64::new(x_real[i], x_real[i + n]);
                }
            }
            ComplexBackend::DenseLu { lu, ipiv, stats } => {
                self.stopwatch.reset();
                solve_dense_complex_lu(lu, ipiv, rhs.as_data(), x.as_mut_data())?;
                self.time_solve_ns = self.stopwatch.stop();
                stats.solve_ns = self.time_solve_ns as u64;
                stats.iterations = 0;
                stats.rel_residual = 0.0;
                stats.converged = true;
            }
        }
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
    use crate::{IterativeMethod, Samples};
    use russell_lab::{complex_vec_approx_eq, cpx};

    #[test]
    fn preprocess_handles_errors() {
        let mut solver = ComplexSolverIterative::new().unwrap();
        assert!(!solver.preprocessed);

        let (coo, _, _, _) = Samples::complex_rectangular_4x3();
        assert_eq!(solver.preprocess(&coo, None).err(), Some("the matrix must be square"));

        let coo = ComplexCooMatrix::new(1, 1, 1, Sym::No).unwrap();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("the COO matrix must have at least one non-zero value")
        );

        let (coo, _, _, _) = Samples::complex_symmetric_3x3_lower();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("Iterative requires Sym::YesFull for symmetric matrices")
        );

        let mut coo = ComplexCooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, cpx!(1.0, 0.0)).unwrap();
        coo.put(1, 1, cpx!(2.0, 0.0)).unwrap();
        let mut params = LinSolParams::new();
        params.compute_determinant = true;
        assert_eq!(
            solver.preprocess(&coo, Some(params)).err(),
            Some("determinant evaluation is not available for this Genie")
        );

        solver.preprocess(&coo, None).unwrap();

        let mut other = ComplexCooMatrix::new(2, 2, 2, Sym::YesFull).unwrap();
        other.put(0, 0, cpx!(1.0, 0.0)).unwrap();
        other.put(1, 1, cpx!(2.0, 0.0)).unwrap();
        assert_eq!(
            solver.preprocess(&other, None).err(),
            Some("subsequent factorizations must use the same matrix (symmetric differs)")
        );
        let mut other = ComplexCooMatrix::new(1, 1, 1, Sym::No).unwrap();
        other.put(0, 0, cpx!(1.0, 0.0)).unwrap();
        assert_eq!(
            solver.preprocess(&other, None).err(),
            Some("subsequent factorizations must use the same matrix (ndim differs)")
        );
        let mut other = ComplexCooMatrix::new(2, 2, 1, Sym::No).unwrap();
        other.put(0, 0, cpx!(1.0, 0.0)).unwrap();
        assert_eq!(
            solver.preprocess(&other, None).err(),
            Some("subsequent factorizations must use the same matrix (nnz differs)")
        );
    }

    #[test]
    fn preprocess_and_solve_work() {
        let mut solver = ComplexSolverIterative::new().unwrap();
        let (coo, _, _, _) = Samples::complex_symmetric_3x3_full();
        let rhs = ComplexVector::from(&[cpx!(-3.0, 3.0), cpx!(2.0, -2.0), cpx!(9.0, 7.0)]);
        let x_correct = &[cpx!(1.0, 1.0), cpx!(2.0, -2.0), cpx!(3.0, 3.0)];
        let mut x = ComplexVector::new(3);
        solver.preprocess(&coo, None).unwrap();
        solver.solve(&mut x, &rhs, false).unwrap();
        complex_vec_approx_eq(&x, x_correct, 1e-11);

        let mut stats = StatsLinSol::new();
        solver.update_stats(&mut stats);
        assert_eq!(stats.main.solver, "Iterative");
        assert_eq!(stats.output.effective_ordering, "Natural");
        assert_eq!(stats.output.effective_scaling, "No");
        assert_eq!(stats.output.iterative_method, "DenseLu");
        assert!(solver.get_ns_init() > 0);
        assert!(solver.get_ns_preprocess() > 0);
        assert!(solver.get_ns_solve() > 0);
        assert!(solver.stats().is_some());

        // Explicit GmresIlut exercises the 2n x 2n real-block iterative path.
        let mut gmres_params = LinSolParams::new();
        gmres_params.iterative_method = IterativeMethod::GmresIlut;
        let mut gmres_solver = ComplexSolverIterative::new().unwrap();
        gmres_solver.preprocess(&coo, Some(gmres_params)).unwrap();
        let mut x_gmres = ComplexVector::new(3);
        gmres_solver.solve(&mut x_gmres, &rhs, false).unwrap();
        complex_vec_approx_eq(&x_gmres, x_correct, 1e-11);
        let mut gmres_stats = StatsLinSol::new();
        gmres_solver.update_stats(&mut gmres_stats);
        assert_eq!(gmres_stats.output.iterative_method, "Gmres+Ilut");

        // Subsequent preprocess with identical params or None works.
        solver.preprocess(&coo, None).unwrap();
        solver.preprocess(&coo, Some(LinSolParams::new())).unwrap();
        solver.solve(&mut x, &rhs, false).unwrap();
        complex_vec_approx_eq(&x, x_correct, 1e-11);

        // Changing params is rejected.
        let mut changed = LinSolParams::new();
        changed.iterative_method = IterativeMethod::BiCgStabIlu0;
        assert_eq!(
            solver.preprocess(&coo, Some(changed)),
            Err("subsequent factorizations must not change LinSolParams")
        );
    }

    #[test]
    fn solve_handles_errors() {
        let mut coo = ComplexCooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, cpx!(123.0, 1.0)).unwrap();
        coo.put(1, 1, cpx!(456.0, 2.0)).unwrap();
        let mut solver = ComplexSolverIterative::new().unwrap();
        let mut x = ComplexVector::new(2);
        let rhs = ComplexVector::new(2);
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the function preprocess must be called before solve")
        );
        let mut x = ComplexVector::new(1);
        solver.preprocess(&coo, None).unwrap();
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the dimension of the vector of unknown values x is incorrect")
        );
        let mut x = ComplexVector::new(2);
        let rhs = ComplexVector::new(1);
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the dimension of the right-hand side vector is incorrect")
        );
    }

    #[test]
    fn preprocess_detects_a_reordered_pattern() {
        let mut a = ComplexCooMatrix::new(2, 2, 3, Sym::No).unwrap();
        a.put(0, 0, cpx!(1.0, 0.0)).unwrap();
        a.put(0, 1, cpx!(2.0, 0.0)).unwrap();
        a.put(1, 1, cpx!(3.0, 0.0)).unwrap();
        let mut b = ComplexCooMatrix::new(2, 2, 3, Sym::No).unwrap();
        b.put(0, 1, cpx!(2.0, 0.0)).unwrap();
        b.put(1, 0, cpx!(1.0, 0.0)).unwrap();
        b.put(1, 1, cpx!(3.0, 0.0)).unwrap();

        let mut solver = ComplexSolverIterative::new().unwrap();
        solver.preprocess(&a, None).unwrap();
        assert_eq!(
            solver.preprocess(&b, None),
            Err("the structure of the matrix changed; allocate a new solver")
        );
    }

    #[test]
    fn singular_matrix_is_reported() {
        let mut solver = ComplexSolverIterative::new().unwrap();
        let mut coo = ComplexCooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, cpx!(1.0, 0.0)).unwrap();
        coo.put(1, 1, cpx!(0.0, 0.0)).unwrap();
        assert_eq!(solver.preprocess(&coo, None), Err("the matrix is singular"));
    }
}
