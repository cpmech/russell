#[cfg(feature = "mumps")]
use super::ComplexSolverMUMPS;

#[cfg(feature = "umfpack")]
use super::ComplexSolverUMFPACK;
use super::{ComplexCooMatrix, ComplexSolverIterative, Genie, LinSolParams, StatsLinSol};
use crate::StrError;
use russell_lab::{ComplexMatrix, ComplexVector};

/// Defines a unified interface for complex linear system solvers
pub trait ComplexLinSolTrait: Send {
    /// Performs the preprocessing (ordering, scaling, symbolic analysis, and numeric factorization)
    ///
    /// # Input
    ///
    /// * `mat` -- the coefficient matrix A (COO format).
    /// * `params` -- configuration parameters; None => use default (or keep initial params on refactorization)
    ///
    /// # Notes
    ///
    /// 1. The structure of the matrix (nrow, ncol, nnz, sym) must be
    ///    exactly the same among multiple calls to `preprocess`. The values may differ
    ///    from call to call, nonetheless.
    /// 2. The first call to `preprocess` will define the structure which must be
    ///    kept the same for the next calls.
    /// 3. If the structure of the matrix needs to be changed, the solver must
    ///    be "dropped" and a new solver allocated.
    fn preprocess(&mut self, mat: &ComplexCooMatrix, params: Option<LinSolParams>) -> Result<(), StrError>;

    /// Computes the solution of the linear system
    ///
    /// Solves the linear system:
    ///
    /// ```text
    ///   A   · x = rhs
    /// (m,m)  (m)  (m)
    /// ```
    ///
    /// # Output
    ///
    /// * `x` -- the vector of unknown values with dimension equal to `mat.nrow`
    ///
    /// # Input
    ///
    /// * `rhs` -- the right-hand side vector with known values and dimension equal to `mat.nrow`
    /// * `verbose` -- shows messages
    fn solve(&mut self, x: &mut ComplexVector, rhs: &ComplexVector, verbose: bool) -> Result<(), StrError>;

    /// Computes the solution of the linear system using `x` as an initial guess
    ///
    /// Solves the linear system:
    ///
    /// ```text
    ///   A   · x = rhs
    /// (m,m)  (m)  (m)
    /// ```
    ///
    /// Iterative solvers (e.g., [ComplexSolverIterative]) use the initial entries of `x` as the
    /// starting guess for the Krylov iteration, which can substantially reduce iterations when
    /// solving a sequence of nearby systems (such as frequency sweeps or nonlinear iterations).
    /// Direct solvers (MUMPS, UMFPACK) ignore the initial guess and delegate to
    /// [ComplexLinSolTrait::solve].
    ///
    /// # Input / Output
    ///
    /// * `x` -- on entry, the initial guess (for iterative solvers); on exit, the solution vector
    ///   with dimension equal to `mat.nrow`
    ///
    /// # Input
    ///
    /// * `rhs` -- the right-hand side vector with known values and dimension equal to `mat.nrow`
    /// * `verbose` -- shows messages
    fn solve_warm(&mut self, x: &mut ComplexVector, rhs: &ComplexVector, verbose: bool) -> Result<(), StrError> {
        self.solve(x, rhs, verbose)
    }

    /// Computes the solution of multiple complex linear systems sharing the same coefficient matrix
    ///
    /// Solves the linear systems:
    ///
    /// ```text
    ///   A   ·    X    =   rhs
    /// (m,m)  (m,nrhs)   (m,nrhs)
    /// ```
    ///
    /// Each column `j` of `rhs` is a right-hand side vector, and the corresponding column `j`
    /// of `x` receives its solution, reusing the existing factorization or preconditioner.
    ///
    /// # Output
    ///
    /// * `x` -- matrix of solutions with dimensions `(mat.nrow, nrhs)`
    ///
    /// # Input
    ///
    /// * `rhs` -- matrix whose columns are the right-hand side vectors, with dimensions `(mat.nrow, nrhs)`
    /// * `verbose` -- shows messages
    fn solve_many(&mut self, x: &mut ComplexMatrix, rhs: &ComplexMatrix, verbose: bool) -> Result<(), StrError> {
        let (m, nrhs) = rhs.dims();
        if x.nrow() != m || x.ncol() != nrhs {
            return Err("matrices are incompatible");
        }
        if nrhs == 0 {
            return Ok(());
        }
        let mut x_col = ComplexVector::new(m);
        let mut b_col = ComplexVector::new(m);
        for j in 0..nrhs {
            let start = j * m;
            let end = start + m;
            b_col.as_mut_data().copy_from_slice(&rhs.as_data()[start..end]);
            self.solve(&mut x_col, &b_col, verbose)?;
            x.as_mut_data()[start..end].copy_from_slice(x_col.as_data());
        }
        Ok(())
    }

    /// Updates the stats structure (should be called after solve)
    fn update_stats(&self, stats: &mut StatsLinSol);

    /// Returns the nanoseconds spent on initialize
    fn get_ns_init(&self) -> u128;

    /// Returns the nanoseconds spent on preprocess
    fn get_ns_preprocess(&self) -> u128;

    /// Returns the nanoseconds spent on solve
    fn get_ns_solve(&self) -> u128;
}

/// Unifies the access to linear system solvers
pub struct ComplexLinSolver<'a> {
    /// Holds the actual implementation
    pub actual: Box<dyn Send + ComplexLinSolTrait + 'a>,
}

impl<'a> ComplexLinSolver<'a> {
    /// Allocates a new instance
    ///
    /// # Input
    ///
    /// * `genie` -- the actual implementation that does all the magic
    pub fn new(genie: Genie) -> Result<Self, StrError> {
        // One match with `#[cfg]` on the arms: a solver that is compiled out says
        // which feature to enable, instead of needing one whole copy of this match
        // per combination of features.
        let actual: Box<dyn Send + ComplexLinSolTrait> = match genie {
            Genie::Iterative => Box::new(ComplexSolverIterative::new()?),
            #[cfg(feature = "mumps")]
            Genie::Mumps => Box::new(ComplexSolverMUMPS::new()?),
            #[cfg(not(feature = "mumps"))]
            Genie::Mumps => return Err("MUMPS is not available; enable the `mumps` feature"),
            #[cfg(feature = "umfpack")]
            Genie::Umfpack => Box::new(ComplexSolverUMFPACK::new()?),
            #[cfg(not(feature = "umfpack"))]
            Genie::Umfpack => return Err("UMFPACK is not available; enable the `umfpack` feature"),
        };
        Ok(ComplexLinSolver { actual })
    }

    /// Computes the solution of a complex linear system
    ///
    /// Solves the linear system:
    ///
    /// ```text
    ///   A   · x = rhs
    /// (m,m)  (m)  (m)
    /// ```
    ///
    /// # Output
    ///
    /// * `x` -- the vector of unknown values with dimension equal to `mat.nrow`
    ///
    /// # Input
    ///
    /// * `genie` -- the actual implementation that does all the magic
    /// * `mat` -- the matrix representing the sparse coefficient matrix A (see Notes below)
    /// * `rhs` -- the right-hand side vector with known values and dimension equal to `mat.nrow`
    /// * `params` -- configuration parameters; `None` uses the defaults
    ///
    /// # Notes
    ///
    /// 1. For symmetric matrices, `MUMPS` requires [crate::Sym::YesLower]
    /// 2. For symmetric matrices, `UMFPACK` and `Iterative` require [crate::Sym::YesFull]
    /// 3. This function calls the actual implementation (genie) via the functions `preprocess` and `solve`.
    /// 4. This function is best for a **single-use**, whereas the actual
    ///    solver should be considered for a recurrent use (e.g., inside a loop).
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_lab::{complex_vec_approx_eq, cpx, ComplexVector};
    /// use russell_sparse::prelude::*;
    /// use russell_sparse::StrError;
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let ndim = 3;
    ///     let nnz = 7;
    ///
    ///     // allocate the coefficient matrix
    ///     //   ┌                      ┐
    ///     //   │  2+1i  -1-1i     0   │
    ///     //   │ -1-1i   2+2i  -1+1i  │
    ///     //   │   0    -1+1i   2-1i  │
    ///     //   └                      ┘
    ///     let mut mat = ComplexCooMatrix::new(ndim, ndim, nnz, Sym::No)?;
    ///     mat.put(0, 0, cpx!(2.0, 1.0))?;
    ///     mat.put(0, 1, cpx!(-1.0, -1.0))?;
    ///     mat.put(1, 0, cpx!(-1.0, -1.0))?;
    ///     mat.put(1, 1, cpx!(2.0, 2.0))?;
    ///     mat.put(1, 2, cpx!(-1.0, 1.0))?;
    ///     mat.put(2, 1, cpx!(-1.0, 1.0))?;
    ///     mat.put(2, 2, cpx!(2.0, -1.0))?;
    ///
    ///     let rhs = ComplexVector::from(&[cpx!(-3.0, 3.0), cpx!(2.0, -2.0), cpx!(9.0, 7.0)]);
    ///
    ///     let mut x = ComplexVector::new(ndim);
    ///     ComplexLinSolver::compute(Genie::Iterative, &mut x, &mat, &rhs, None)?;
    ///
    ///     let correct = &[cpx!(1.0, 1.0), cpx!(2.0, -2.0), cpx!(3.0, 3.0)];
    ///     complex_vec_approx_eq(&x, correct, 1e-14);
    ///     Ok(())
    /// }
    /// ```
    pub fn compute(
        genie: Genie,
        x: &mut ComplexVector,
        mat: &ComplexCooMatrix,
        rhs: &ComplexVector,
        params: Option<LinSolParams>,
    ) -> Result<Self, StrError> {
        let mut solver = ComplexLinSolver::new(genie)?;
        solver.actual.preprocess(mat, params)?;
        let verbose = if let Some(p) = params { p.verbose } else { false };
        solver.actual.solve(x, rhs, verbose)?;
        Ok(solver)
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::ComplexLinSolver;
    use crate::{ComplexCooMatrix, Genie, Samples};
    use russell_lab::{ComplexMatrix, ComplexVector, complex_mat_approx_eq, complex_vec_approx_eq, cpx};

    fn check_complex_solve_many_and_warm(genie: Genie, coo: &ComplexCooMatrix, tol: f64) {
        let n = coo.nrow;
        let nrhs = 3;
        let mut x_exact = ComplexMatrix::new(n, nrhs);
        let mut rhs = ComplexMatrix::new(n, nrhs);
        let mut col_x = ComplexVector::new(n);
        let mut col_b = ComplexVector::new(n);
        for c in 0..nrhs {
            for i in 0..n {
                let s = (c + 1) as f64;
                col_x[i] = cpx!(s * (i as f64 + 1.0), -0.5 * s * (i as f64 + 1.0));
                x_exact.set(i, c, col_x[i]);
            }
            coo.mat_vec_mul(&mut col_b, cpx!(1.0, 0.0), &col_x).unwrap();
            for i in 0..n {
                rhs.set(i, c, col_b[i]);
            }
        }

        let mut solver = ComplexLinSolver::new(genie).unwrap();
        solver.actual.preprocess(coo, None).unwrap();

        let mut x = ComplexMatrix::new(n, nrhs);
        solver.actual.solve_many(&mut x, &rhs, false).unwrap();
        complex_mat_approx_eq(&x, &x_exact, tol);

        // Incompatible matrices
        let mut x_bad_rows = ComplexMatrix::new(n + 1, nrhs);
        assert_eq!(solver.actual.solve_many(&mut x_bad_rows, &rhs, false), Err("matrices are incompatible"));
        let mut x_bad_cols = ComplexMatrix::new(n, nrhs + 1);
        assert_eq!(solver.actual.solve_many(&mut x_bad_cols, &rhs, false), Err("matrices are incompatible"));

        // Zero columns
        let mut x_zero = ComplexMatrix::new(n, 0);
        let rhs_zero = ComplexMatrix::new(n, 0);
        solver.actual.solve_many(&mut x_zero, &rhs_zero, false).unwrap();

        // Warm-start delegates cleanly on all backends
        let mut x_warm = ComplexVector::filled(n, cpx!(0.5, -0.5));
        solver.actual.solve_warm(&mut x_warm, &col_b, false).unwrap();
        complex_vec_approx_eq(&x_warm, &col_x, tol);
    }

    #[test]
    #[cfg(feature = "mumps")]
    fn complex_lin_solver_compute_works_mumps() {
        let (coo, _, _, _) = Samples::complex_symmetric_3x3_lower();
        let mut x = ComplexVector::new(3);
        let rhs = ComplexVector::from(&[cpx!(-3.0, 3.0), cpx!(2.0, -2.0), cpx!(9.0, 7.0)]);
        ComplexLinSolver::compute(Genie::Mumps, &mut x, &coo, &rhs, None).unwrap();
        let x_correct = &[cpx!(1.0, 1.0), cpx!(2.0, -2.0), cpx!(3.0, 3.0)];
        complex_vec_approx_eq(&x, x_correct, 1e-15);
    }

    #[test]
    #[cfg(feature = "mumps")]
    fn complex_lin_solver_solve_many_and_warm_mumps() {
        let (coo, _, _, _) = Samples::complex_symmetric_3x3_lower();
        check_complex_solve_many_and_warm(Genie::Mumps, &coo, 1e-13);
    }

    #[test]
    #[cfg(feature = "umfpack")]
    fn complex_lin_solver_solve_many_and_warm_umfpack() {
        let (coo, _, _, _) = Samples::complex_symmetric_3x3_full();
        check_complex_solve_many_and_warm(Genie::Umfpack, &coo, 1e-13);
    }

    #[test]
    fn complex_lin_solver_solve_many_and_warm_iterative() {
        let (coo, _, _, _) = Samples::complex_symmetric_3x3_full();
        check_complex_solve_many_and_warm(Genie::Iterative, &coo, 1e-13);
    }

    #[test]
    fn complex_lin_solver_compute_works_iterative() {
        let (coo, _, _, _) = Samples::complex_symmetric_3x3_full();
        let mut x = ComplexVector::new(3);
        let rhs = ComplexVector::from(&[cpx!(-3.0, 3.0), cpx!(2.0, -2.0), cpx!(9.0, 7.0)]);
        ComplexLinSolver::compute(Genie::Iterative, &mut x, &coo, &rhs, None).unwrap();
        let x_correct = &[cpx!(1.0, 1.0), cpx!(2.0, -2.0), cpx!(3.0, 3.0)];
        complex_vec_approx_eq(&x, x_correct, 1e-15);
    }

    #[test]
    #[cfg(not(feature = "umfpack"))]
    fn umfpack_requires_the_feature() {
        assert_eq!(
            ComplexLinSolver::new(Genie::Umfpack).err(),
            Some("UMFPACK is not available; enable the `umfpack` feature")
        );
    }
}
