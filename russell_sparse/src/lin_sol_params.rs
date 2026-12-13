use super::{Ordering, Scaling};

/// Chooses the Krylov method and preconditioner used by [`crate::SolverIterative`]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IterativeMethod {
    /// Automatic selection: dense LAPACK LU for small systems (`n <= 256`), `AutoSpd`
    /// (`PCG` + block-aware `SA-AMG` with automatic block-size detection and selective
    /// equilibration) when `positive_definite` is set on a symmetric matrix, otherwise
    /// `AutoGeneral` (profile-driven equilibration, `MC64`-lite/`RCM` ordering, `GMRES`/`FGMRES`
    /// with `ILUTP` or parallel `RAS`)
    #[default]
    Auto,

    /// Preconditioned Conjugate Gradient with Smoothed-Aggregation AMG (SPD matrices)
    PcgAmg,

    /// Preconditioned Conjugate Gradient with Block-Jacobi (SPD matrices)
    PcgBlockJacobi,

    /// Preconditioned Conjugate Gradient with SSOR (SPD matrices)
    PcgSsor,

    /// Right-preconditioned restarted `GMRES(50)` with pivoted `ILUTP` (general & indefinite matrices)
    GmresIlut,

    /// Right-preconditioned `BiCGSTAB` with `ILU(0)` (general non-symmetric matrices)
    BiCgStabIlu0,
}

/// Defines the configuration parameters for the linear system solver
///
/// The solvers compare these parameters with `==` to decide whether a refactorization may be
/// given parameters again: the first `preprocess` stores them, and a later call must pass
/// `None` or the same `Some(params)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinSolParams {
    /// Defines the symmetric permutation (ordering)
    pub ordering: Ordering,

    /// Defines the scaling strategy
    pub scaling: Scaling,

    /// Indicates that the coefficient matrix is positive-definite (only considered if the matrix is symmetric)
    pub positive_definite: bool,

    /// Requests that the determinant be computed
    ///
    /// **Note:** The determinant will be available after `preprocess`
    pub compute_determinant: bool,

    /// Requests that the error estimates be computed
    ///
    /// **Note:** Will need to use the `actual` solver to access the results.
    pub compute_error_estimates: bool,

    /// Requests that condition numbers be computed
    ///
    /// **Note:** Will need to use the `actual` solver to access the results.
    pub compute_condition_numbers: bool,

    /// Sets the % increase in the estimated working space (MUMPS only)
    ///
    /// **Note:** The default (recommended) value is 100 (%)
    pub mumps_pct_inc_workspace: usize,

    /// Sets the max size of the working memory in mega bytes (MUMPS only)
    ///
    /// **Note:** Set this value to 0 for an automatic configuration
    pub mumps_max_work_memory: usize,

    /// Defines the number of threads for MUMPS (ICNTL(16))
    ///
    /// **Note:** 0 lets MUMPS take the OpenMP default (`OMP_NUM_THREADS`). That holds for every
    /// BLAS: the MUMPS build is thread-safe by itself (see `architecture-mumps.md`).
    pub mumps_num_threads: usize,

    /// Enforces the unsymmetric strategy, even for symmetric matrices (not recommended; UMFPACK only)
    pub umfpack_enforce_unsymmetric_strategy: bool,

    /// Chooses the Krylov driver and preconditioner for the Iterative solver (`Genie::Iterative` only)
    pub iterative_method: IterativeMethod,

    /// Relative residual tolerance `||b - A x||_2 / ||b||_2` (`Genie::Iterative` only; default `1e-8`)
    pub iterative_rel_tol: f64,

    /// Maximum Krylov iterations (`Genie::Iterative` only; `0` chooses an automatic cap)
    pub iterative_max_iterations: usize,

    /// Nodal DOF block size for `BlockJacobi` and `SA-AMG` (`Genie::Iterative` only; default `1`)
    pub iterative_block_size: usize,

    /// Enables diagonal/Ruiz matrix equilibration (`Genie::Iterative` only; default `false`)
    pub iterative_equilibrate: bool,

    /// Show additional messages
    pub verbose: bool,
}

impl LinSolParams {
    /// Allocates a new instance with default values
    pub fn new() -> Self {
        LinSolParams {
            ordering: Ordering::Auto,
            scaling: Scaling::Auto,
            positive_definite: false,
            compute_determinant: false,
            compute_error_estimates: false,
            compute_condition_numbers: false,
            mumps_pct_inc_workspace: 100,
            mumps_max_work_memory: 0,
            mumps_num_threads: 0,
            umfpack_enforce_unsymmetric_strategy: false,
            iterative_method: IterativeMethod::default(),
            iterative_rel_tol: 1.0e-8,
            iterative_max_iterations: 0,
            iterative_block_size: 1,
            iterative_equilibrate: false,
            verbose: false,
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{IterativeMethod, LinSolParams};
    use crate::{Ordering, Scaling};

    #[test]
    #[allow(clippy::clone_on_copy)] // test the derived Clone implementation
    fn clone_copy_and_debug_work() {
        let params = LinSolParams::new();
        let copy = params;
        let clone = params.clone();
        assert!(format!("{:?}", params) == format!("{:?}", copy));
        assert!(format!("{:?}", params) == format!("{:?}", clone));
    }

    #[test]
    fn lin_sol_params_new_works() {
        let params = LinSolParams::new();
        assert_eq!(params.ordering, Ordering::Auto);
        assert_eq!(params.scaling, Scaling::Auto);
        assert_eq!(params.compute_determinant, false);
        assert_eq!(params.mumps_pct_inc_workspace, 100);
        assert_eq!(params.mumps_max_work_memory, 0);
        assert_eq!(params.mumps_num_threads, 0);
        assert!(!params.umfpack_enforce_unsymmetric_strategy);
        assert_eq!(params.iterative_method, IterativeMethod::Auto);
        assert_eq!(params.iterative_rel_tol, 1.0e-8);
        assert_eq!(params.iterative_max_iterations, 0);
        assert_eq!(params.iterative_block_size, 1);
        assert!(!params.iterative_equilibrate);
    }
}
