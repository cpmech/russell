use super::{CooMatrix, LinSolParams, LinSolTrait, Ordering, Scaling, StatsLinSol, Sym, solve_many_checked};
use crate::StrError;
use crate::constants::*;
use russell_lab::{Matrix, Stopwatch, Vector, vec_copy};

/// Opaque struct holding a C-pointer to InterfaceMUMPS
///
/// Reference: <https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs>
#[repr(C)]
struct InterfaceMUMPS {
    _data: [u8; 0],
    _marker: core::marker::PhantomData<(*mut u8, core::marker::PhantomPinned)>,
}

/// Enforce Send on the C structure
///
/// <https://stackoverflow.com/questions/50258359/can-a-struct-containing-a-raw-pointer-implement-send-and-be-ffi-safe>
unsafe impl Send for InterfaceMUMPS {}

/// Enforce Send on the Rust structure
///
/// <https://stackoverflow.com/questions/50258359/can-a-struct-containing-a-raw-pointer-implement-send-and-be-ffi-safe>
unsafe impl Send for SolverMUMPS {}

unsafe extern "C" {
    fn solver_mumps_new() -> *mut InterfaceMUMPS;
    fn solver_mumps_drop(solver: *mut InterfaceMUMPS);
    fn solver_mumps_initialize(
        solver: *mut InterfaceMUMPS,
        ordering: i32,
        scaling: i32,
        pct_inc_workspace: i32,
        max_work_memory: i32,
        openmp_num_threads: i32,
        verbose: CcBool,
        general_symmetric: CcBool,
        positive_definite: CcBool,
        ndim: i32,
        nnz: i32,
        indices_i: *const i32,
        indices_j: *const i32,
        values_aij: *const f64,
    ) -> i32;
    fn solver_mumps_factorize(
        solver: *mut InterfaceMUMPS,
        effective_ordering: *mut i32,
        effective_scaling: *mut i32,
        determinant_coefficient: *mut f64,
        determinant_exponent: *mut f64,
        compute_determinant: CcBool,
        verbose: CcBool,
        values_aij: *const f64,
    ) -> i32;
    fn solver_mumps_solve(
        solver: *mut InterfaceMUMPS,
        rhs: *mut f64,
        error_analysis_array_len_8: *mut f64,
        error_analysis_option: i32,
        verbose: CcBool,
    ) -> i32;
}

/// Wraps the MUMPS solver for (large) sparse linear systems
///
/// MUMPS is a direct solver for **general** sparse linear systems, designed for distributed memory
/// computers (using MPI) and shared memory computers (using OpenMP). It is recommended for
/// very large systems.
///
/// **Reference:** <https://mumps-solver.org>
///
/// MUMPS is thread-safe here: the library is built from the thread-safe fork, which dispatches
/// every call to a persistent worker inside the library (`mumps_is_thread_safe` = 1), so clients
/// need no lock or worker of their own. Every FFI call — `preprocess`, `solve` and `Drop` — runs
/// directly on the caller's thread, and solvers may be used from many threads.
///
/// **Note:** We use `calloc` in `interface_mumps.c` which correctly zero-initializes our struct but
/// Valgrind yields some warnings persist — they come from deep inside MUMPS's functions in an OpenMP
/// parallel region. These are bugs in the precompiled MUMPS library itself (likely uninitialized atomic
/// variables in the scaling routine), not in our wrapper.
pub struct SolverMUMPS {
    /// Holds a pointer to the C interface to MUMPS
    solver: *mut InterfaceMUMPS,

    /// Indicates whether the solver has been initialized or not (just once)
    initialized: bool,

    /// Parameters used by the first `preprocess`, which a refactorization may repeat
    initialized_params: LinSolParams,

    /// Indicates whether the sparse matrix has been factorized or not
    factorized: bool,

    /// Holds the symmetric flag saved in initialize
    initialized_sym: Sym,

    /// Holds the matrix dimension saved in initialize
    initialized_ndim: usize,

    /// Holds the number of non-zeros saved in initialize
    initialized_nnz: usize,

    /// Holds the used ordering (after preprocess)
    effective_ordering: i32,

    /// Holds the used scaling (after preprocess)
    effective_scaling: i32,

    /// Holds the OpenMP number of threads passed down to MUMPS (ICNTL(16))
    effective_num_threads: i32,

    /// Holds the determinant coefficient (if requested)
    ///
    /// det = coefficient * pow(2, exponent)
    determinant_coefficient: f64,

    /// Holds the determinant exponent (if requested)
    ///
    /// det = coefficient * pow(2, exponent)
    determinant_exponent: f64,

    /// MUMPS code for error analysis (after solve)
    ///
    /// ICNTL(11): 0 (nothing), 1 (all; slow), 2 (just errors)
    error_analysis_option: i32,

    /// Holds the error analysis "stat" results
    error_analysis_array_len_8: Vec<f64>,

    /// Stopwatch to measure computation times
    stopwatch: Stopwatch,

    /// Time spent on initialize in nanoseconds
    time_initialize_ns: u128,

    /// Time spent on preprocess in nanoseconds
    time_preprocess_ns: u128,

    /// Time spent on solve in nanoseconds
    time_solve_ns: u128,

    /// Holds the (one-based/Fortran) row indices i
    fortran_indices_i: Vec<i32>,

    /// Holds the (one-based/Fortran) column indices j
    fortran_indices_j: Vec<i32>,

    /// Holds an owned copy of the COO matrix values passed to MUMPS
    values: Vec<f64>,
}

impl Drop for SolverMUMPS {
    /// Tells the c-code to release memory
    fn drop(&mut self) {
        unsafe {
            solver_mumps_drop(self.solver);
        }
    }
}

impl SolverMUMPS {
    /// Allocates a new instance
    pub fn new() -> Result<Self, StrError> {
        unsafe {
            let solver = solver_mumps_new();
            if solver.is_null() {
                return Err("c-code failed to allocate the MUMPS solver");
            }
            Ok(SolverMUMPS {
                solver,
                initialized: false,
                initialized_params: LinSolParams::new(),
                factorized: false,
                initialized_sym: Sym::No,
                initialized_ndim: 0,
                initialized_nnz: 0,
                effective_ordering: -1,
                effective_scaling: -1,
                effective_num_threads: 0,
                determinant_coefficient: 0.0,
                determinant_exponent: 0.0,
                error_analysis_option: 0,
                error_analysis_array_len_8: vec![0.0; 8],
                stopwatch: Stopwatch::new(),
                time_initialize_ns: 0,
                time_preprocess_ns: 0,
                time_solve_ns: 0,
                fortran_indices_i: Vec::new(),
                fortran_indices_j: Vec::new(),
                values: Vec::new(),
            })
        }
    }
}

impl LinSolTrait for SolverMUMPS {
    /// Performs the preprocessing (ordering, scaling, symbolic analysis, and numeric factorization)
    ///
    /// # Input
    ///
    /// * `mat` -- the coefficient matrix A (**COO** only). The matrix must be square
    ///   (`nrow = ncol`) and, if symmetric, the symmetric flag must be [Sym::YesLower]
    /// * `params` -- configuration parameters; None => use default (or keep initial params on refactorization)
    ///
    /// **Important:** the first call takes the parameters that drive the symbolic factorization.
    /// A later call — e.g., when the values of the coefficient matrix change but the structure
    /// remains the same — may pass `None` or the **same** `Some(params)`. A `Some(params)` that
    /// differs in any field is an error (`"subsequent factorizations must not change LinSolParams"`),
    /// because ordering, scaling and the MUMPS initialization options act only in the symbolic phase.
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
    /// 4. For symmetric matrices, `MUMPS` requires [Sym::YesLower].
    /// 5. Zero-based COO indices are converted to one-based Fortran indices internally.
    fn preprocess(&mut self, mat: &CooMatrix, params: Option<LinSolParams>) -> Result<(), StrError> {
        // check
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
            self.values.copy_from_slice(&mat.values[..mat.nnz]);
        } else {
            if mat.nrow != mat.ncol {
                return Err("the COO matrix must be square");
            }
            if mat.nnz < 1 {
                return Err("the COO matrix must have at least one non-zero value");
            }
            if mat.symmetric == Sym::YesFull || mat.symmetric == Sym::YesUpper {
                return Err("MUMPS requires Sym::YesLower for symmetric matrices");
            }
            self.initialized_sym = mat.symmetric;
            self.initialized_ndim = mat.nrow;
            self.initialized_nnz = mat.nnz;
            self.fortran_indices_i = vec![0; mat.nnz];
            self.fortran_indices_j = vec![0; mat.nnz];
            for k in 0..mat.nnz {
                self.fortran_indices_i[k] = mat.indices_i[k] + 1;
                self.fortran_indices_j[k] = mat.indices_j[k] + 1;
            }
            self.values = mat.values[..mat.nnz].to_vec();
        }

        // configuration parameters
        let par = if let Some(p) = params {
            p
        } else if self.initialized {
            self.initialized_params
        } else {
            LinSolParams::new()
        };

        // error analysis option
        self.error_analysis_option = if par.compute_condition_numbers {
            1 // all the statistics (very expensive) (page 40)
        } else if par.compute_error_estimates {
            2 // main statistics are computed (page 40)
        } else {
            0 // nothing
        };

        // input parameters
        let ordering = mumps_ordering(par.ordering);
        let scaling = mumps_scaling(par.scaling);
        let pct_inc_workspace = to_i32(par.mumps_pct_inc_workspace);
        let max_work_memory = to_i32(par.mumps_max_work_memory);
        // ICNTL(16): 0 lets MUMPS take the OpenMP default. No BLAS needs a guard any more:
        // the MUMPS build dispatches internally and is thread-safe (mumps_is_thread_safe = 1).
        self.effective_num_threads = to_i32(par.mumps_num_threads);

        // requests
        let compute_determinant = if par.compute_determinant { 1 } else { 0 };
        let verbose = if par.verbose { 1 } else { 0 };

        // matrix config
        let positive_definite = if mat.symmetric == Sym::YesLower && par.positive_definite { 1 } else { 0 };
        let general_symmetric = if mat.symmetric == Sym::YesLower && !par.positive_definite {
            1
        } else {
            0
        };
        let ndim = to_i32(mat.nrow);
        let nnz = to_i32(mat.nnz);

        // call initialize just once
        if !self.initialized {
            self.stopwatch.reset();
            let status = unsafe {
                solver_mumps_initialize(
                    self.solver,
                    ordering,
                    scaling,
                    pct_inc_workspace,
                    max_work_memory,
                    self.effective_num_threads,
                    verbose,
                    general_symmetric,
                    positive_definite,
                    ndim,
                    nnz,
                    self.fortran_indices_i.as_ptr(),
                    self.fortran_indices_j.as_ptr(),
                    self.values.as_ptr(),
                )
            };
            if status != SUCCESSFUL_EXIT {
                return Err(handle_mumps_error_code(status));
            }
            self.time_initialize_ns = self.stopwatch.stop();
            self.initialized = true;
            self.initialized_params = par;
        }

        // call factorize
        self.factorized = false;
        self.stopwatch.reset();
        let status = unsafe {
            solver_mumps_factorize(
                self.solver,
                &mut self.effective_ordering,
                &mut self.effective_scaling,
                &mut self.determinant_coefficient,
                &mut self.determinant_exponent,
                compute_determinant,
                verbose,
                self.values.as_ptr(),
            )
        };
        if status != SUCCESSFUL_EXIT {
            return Err(handle_mumps_error_code(status));
        }
        self.time_preprocess_ns = self.stopwatch.stop();

        // done
        self.factorized = true;
        Ok(())
    }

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
    /// * `x` -- the vector of unknown values with dimension equal to the matrix dimension
    ///
    /// # Input
    ///
    /// * `rhs` -- the right-hand side vector with known values and dimension equal to the matrix dimension
    /// * `verbose` -- shows messages
    fn solve(&mut self, x: &mut Vector, rhs: &Vector, verbose: bool) -> Result<(), StrError> {
        // check
        if !self.factorized {
            return Err("the function preprocess must be called before solve");
        }

        // check vectors
        if x.dim() != self.initialized_ndim {
            return Err("the dimension of the vector of unknown values x is incorrect");
        }
        if rhs.dim() != self.initialized_ndim {
            return Err("the dimension of the right-hand side vector is incorrect");
        }

        // call MUMPS solve
        vec_copy(x, rhs).unwrap();
        let verb = if verbose { 1 } else { 0 };
        self.stopwatch.reset();
        let status = unsafe {
            solver_mumps_solve(
                self.solver,
                x.as_mut_data().as_mut_ptr(),
                self.error_analysis_array_len_8.as_mut_ptr(),
                self.error_analysis_option,
                verb,
            )
        };
        if status != SUCCESSFUL_EXIT {
            return Err(handle_mumps_error_code(status));
        }
        self.time_solve_ns = self.stopwatch.stop();

        // done
        Ok(())
    }

    fn solve_many(&mut self, x: &mut Matrix, rhs: &Matrix, verbose: bool) -> Result<(), StrError> {
        self.time_solve_ns = solve_many_checked(self, self.factorized, self.initialized_ndim, x, rhs, verbose)?;
        Ok(())
    }

    /// Updates the stats structure (should be called after solve)
    fn update_stats(&self, stats: &mut StatsLinSol) {
        stats.main.solver = "MUMPS".to_string();
        stats.determinant.mantissa_real = self.determinant_coefficient;
        stats.determinant.mantissa_imag = 0.0;
        stats.determinant.base = 2.0;
        stats.determinant.exponent = self.determinant_exponent;
        stats.output.effective_ordering = match self.effective_ordering {
            MUMPS_ORDERING_AMD => "Amd".to_string(),
            MUMPS_ORDERING_AMF => "Amf".to_string(),
            MUMPS_ORDERING_AUTO => "Auto".to_string(),
            MUMPS_ORDERING_METIS => "Metis".to_string(),
            MUMPS_ORDERING_PORD => "Pord".to_string(),
            MUMPS_ORDERING_QAMD => "Qamd".to_string(),
            MUMPS_ORDERING_SCOTCH => "Scotch".to_string(),
            _ => "Unknown".to_string(),
        };
        stats.output.effective_scaling = match self.effective_scaling {
            MUMPS_SCALING_AUTO => "Auto".to_string(),
            MUMPS_SCALING_COLUMN => "Column".to_string(),
            MUMPS_SCALING_DIAGONAL => "Diagonal".to_string(),
            MUMPS_SCALING_NO => "No".to_string(),
            MUMPS_SCALING_ROW_COL => "RowCol".to_string(),
            MUMPS_SCALING_ROW_COL_ITER => "RowColIter".to_string(),
            MUMPS_SCALING_ROW_COL_RIG => "RowColRig".to_string(),
            -2 => "Scaling done during analysis".to_string(),
            _ => "Unknown".to_string(),
        };
        stats.output.effective_mumps_num_threads = self.effective_num_threads as usize;
        stats.mumps_stats.inf_norm_a = self.error_analysis_array_len_8[0];
        stats.mumps_stats.inf_norm_x = self.error_analysis_array_len_8[1];
        stats.mumps_stats.scaled_residual = self.error_analysis_array_len_8[2];
        stats.mumps_stats.backward_error_omega1 = self.error_analysis_array_len_8[3];
        stats.mumps_stats.backward_error_omega2 = self.error_analysis_array_len_8[4];
        stats.mumps_stats.normalized_delta_x = self.error_analysis_array_len_8[5];
        stats.mumps_stats.condition_number1 = self.error_analysis_array_len_8[6];
        stats.mumps_stats.condition_number2 = self.error_analysis_array_len_8[7];
        stats.time_nanoseconds.initialize_array.push(self.time_initialize_ns);
        stats.time_nanoseconds.preprocess_array.push(self.time_preprocess_ns);
        stats.time_nanoseconds.solve_array.push(self.time_solve_ns);
    }

    /// Returns the nanoseconds spent on initialize
    fn get_ns_init(&self) -> u128 {
        self.time_initialize_ns
    }

    /// Returns the nanoseconds spent on preprocess
    fn get_ns_preprocess(&self) -> u128 {
        self.time_preprocess_ns
    }

    /// Returns the nanoseconds spent on solve
    fn get_ns_solve(&self) -> u128 {
        self.time_solve_ns
    }
}

pub(crate) const MUMPS_ORDERING_AMD: i32 = 0; // Amd (page 35)
pub(crate) const MUMPS_ORDERING_AMF: i32 = 2; // Amf (page 35)
pub(crate) const MUMPS_ORDERING_AUTO: i32 = 7; // Auto (page 36)
pub(crate) const MUMPS_ORDERING_METIS: i32 = 5; // Metis (page 35)
pub(crate) const MUMPS_ORDERING_PORD: i32 = 4; // Pord (page 35)
pub(crate) const MUMPS_ORDERING_QAMD: i32 = 6; // Qamd (page 35)
pub(crate) const MUMPS_ORDERING_SCOTCH: i32 = 3; // Scotch (page 35)

pub(crate) const MUMPS_SCALING_AUTO: i32 = 77; // Auto (page 33)
pub(crate) const MUMPS_SCALING_COLUMN: i32 = 3; // Column (page 33)
pub(crate) const MUMPS_SCALING_DIAGONAL: i32 = 1; // Diagonal (page 33)
pub(crate) const MUMPS_SCALING_NO: i32 = 0; // No (page 33)
pub(crate) const MUMPS_SCALING_ROW_COL: i32 = 4; // RowCol (page 33)
pub(crate) const MUMPS_SCALING_ROW_COL_ITER: i32 = 7; // RowColIter (page 33)
pub(crate) const MUMPS_SCALING_ROW_COL_RIG: i32 = 8; // RowColRig (page 33)

pub(crate) fn mumps_ordering(ordering: Ordering) -> i32 {
    match ordering {
        Ordering::Amd => MUMPS_ORDERING_AMD,        // Amd (page 35)
        Ordering::Amf => MUMPS_ORDERING_AMF,        // Amf (page 35)
        Ordering::Auto => MUMPS_ORDERING_AUTO,      // Auto (page 36)
        Ordering::Best => MUMPS_ORDERING_AUTO,      // Best => Auto (page 36)
        Ordering::BtfColamd => MUMPS_ORDERING_AUTO, // Auto (page 36)
        Ordering::Cholmod => MUMPS_ORDERING_AUTO,   // Cholmod => Auto (page 36)
        Ordering::Colamd => MUMPS_ORDERING_AUTO,    // Colamd => Auto (page 36)
        Ordering::Metis => MUMPS_ORDERING_METIS,    // Metis (page 35)
        Ordering::No => MUMPS_ORDERING_AUTO,        // No => Auto (page 36)
        Ordering::Pord => MUMPS_ORDERING_PORD,      // Pord (page 35)
        Ordering::Qamd => MUMPS_ORDERING_QAMD,      // Qamd (page 35)
        Ordering::Scotch => MUMPS_ORDERING_SCOTCH,  // Scotch (page 35)
    }
}

pub(crate) fn mumps_scaling(scaling: Scaling) -> i32 {
    match scaling {
        Scaling::Auto => MUMPS_SCALING_AUTO,               // Auto (page 33)
        Scaling::Column => MUMPS_SCALING_COLUMN,           // Column (page 33)
        Scaling::Diagonal => MUMPS_SCALING_DIAGONAL,       // Diagonal (page 33)
        Scaling::Max => MUMPS_SCALING_AUTO,                // Max => Auto (page 33)
        Scaling::No => MUMPS_SCALING_NO,                   // No (page 33)
        Scaling::RowCol => MUMPS_SCALING_ROW_COL,          // RowCol (page 33)
        Scaling::RowColIter => MUMPS_SCALING_ROW_COL_ITER, // RowColIter (page 33)
        Scaling::RowColRig => MUMPS_SCALING_ROW_COL_RIG,   // RowColRig (page 33)
        Scaling::Sum => MUMPS_SCALING_AUTO,                // Sum => Auto (page 33)
    }
}

/// Handles error code
pub(crate) fn handle_mumps_error_code(err: i32) -> StrError {
    match err {
        -1 => "Error(-1): error on some processor",
        -2 => "Error(-2): nnz is out of range",
        -3 => "Error(-3): solver called with an invalid job value",
        -4 => "Error(-4): error in user-provided permutation array",
        -5 => "Error(-5): problem with real workspace allocation during analysis",
        -6 => "Error(-6): matrix is singular in structure",
        -7 => "Error(-7): problem with integer workspace allocation during analysis",
        -8 => "Error(-8): internal integer work array is too small for factorization",
        -9 => "Error(-9): internal real/complex work array is too small",
        -10 => "Error(-10): numerically singular matrix",
        -11 => "Error(-11): real/complex work array or lwk user is too small for solution",
        -12 => "Error(-12): real/complex work array is too small for iterative refinement",
        -13 => "Error(-13): problem with workspace allocation during factorization or solution",
        -14 => "Error(-14): integer work array is too small for solution",
        -15 => "Error(-15): integer work array is too small for iterative refinement and/or error analysis",
        -16 => "Error(-16): n is out of range",
        -17 => "Error(-17): internal send buffer is too small.",
        -18 => "Error(-18): blocking size for multiple rhs is too large",
        -19 => "Error(-19): maximum allowed size of working memory is too small for the factorization",
        -20 => "Error(-20): reception buffer is too small",
        -21 => "Error(-21): value of par=0 is not allowed",
        -22 => "Error(-22): problem with a pointer array provided by the user",
        -23 => "Error(-23): mpi was not initialized",
        -24 => "Error(-24): nelt is out of range",
        -25 => "Error(-25): problem with the initialization of BLACS",
        -26 => "Error(-26): lrhs is out of range",
        -27 => "Error(-27): nz rhs and irhs ptr(nrhs+1) do not match",
        -28 => "Error(-28): irhs ptr(1) is not equal to 1",
        -29 => "Error(-29): lsol loc is smaller than required",
        -30 => "Error(-30): Schur lld is out of range",
        -31 => "Error(-31): block cyclic symmetric Schur complement is required",
        -32 => "Error(-32): incompatible values of nrhs",
        -33 => "Error(-33): ICNTL(26) was asked for during solve/factorization phase",
        -34 => "Error(-34): lredrhs is out of range",
        -35 => "Error(-35): problem with the expansion phase",
        -36 => "Error(-36): incompatible values of ICNTL(25) and INFOG(28)",
        -37 => "Error(-37): value of ICNTL(25) is invalid",
        -38 => "Error(-38): parallel analysis requires PT-SCOTCH or ParMetis",
        -39 => "Error(-39): incompatible values for ICNTL(28), ICNTL(5) and/or ICNTL(19) and/or ICNTL(6)",
        -40 => "Error(-40): the matrix is not positive definite as assumed",
        -41 => "Error(-41): incompatible value of lwk user from factorization to solution",
        -42 => "Error(-42): incompatible ICNTL(32) value",
        -43 => "Error(-43): Incompatible values of ICNTL(32) and ICNTL(xx)",
        -44 => "Error(-44): the solve phase (JOB=3) cannot be performed",
        -45 => "Error(-45): nrhs less than 0",
        -46 => "Error(-46): nz rhs less than 0",
        -47 => "Error(-47): problem with entries of A-1",
        -48 => "Error(-48): A-1 incompatible values of ICNTL(30) and ICNTL(xx)",
        -49 => "Error(-49): size Schur has an incorrect value",
        -50 => "Error(-50): problem with fill-reducing ordering during analysis",
        -51 => "Error(-51): problem with external ordering (Metis/ParMetis, SCOTCH/PT-SCOTCH, PORD)",
        -52 => "Error(-52): problem with default Fortran integers",
        -53 => "Error(-53): inconsistent input data between two consecutive calls",
        -54 => "Error(-54): incompatible ICNTL(35)=0",
        -55 => "Error(-55): problem with solution and distributed right-hand side",
        -56 => "Error(-56): problem with solution and distributed right-hand side",
        -70 => "Error(-70): problem with the file to save the current instance",
        -71 => "Error(-71): problem with the creation of one of the files",
        -72 => "Error(-72): error while saving data",
        -73 => "Error(-73): problem with incompatible parameter of the current instance",
        -74 => "Error(-74): problem with output file",
        -75 => "Error(-75): error while restoring data",
        -76 => "Error(-76): error while deleting the files",
        -77 => "Error(-77): neither save dir nor the environment variable are defined.",
        -78 => "Error(-78): problem of workspace allocation during the restore step",
        -79 => "Error(-79): problem with the file unit used to open the save/restore file",
        -90 => "Error(-90): error in out-of-core management",
        -800 => "Error(-800): temporary error associated to the current release",
        1 => "Error(+1): index (in irn or jcn) is out of range",
        2 => "Error(+2): during error analysis the max-norm of the computed solution is close to zero",
        4 => "Error(+4): not used in current version",
        8 => "Error(+8): problem with the iterative refinement routine",
        ERROR_NULL_POINTER => "MUMPS failed due to NULL POINTER error",
        ERROR_MALLOC => "MUMPS failed due to MALLOC error",
        ERROR_VERSION => "MUMPS failed due to VERSION error",
        ERROR_NOT_AVAILABLE => "MUMPS is not AVAILABLE",
        ERROR_NEED_INITIALIZATION => "MUMPS failed because INITIALIZATION is needed",
        ERROR_NEED_FACTORIZATION => "MUMPS failed because FACTORIZATION is needed",
        ERROR_ALREADY_INITIALIZED => "MUMPS failed because INITIALIZATION has been completed already",
        _ => "Error: unknown error returned by c-code (MUMPS)",
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CooMatrix, Samples};
    use russell_lab::{approx_eq, vec_approx_eq};

    #[test]
    fn preprocess_handles_errors() {
        // allocate a new solver
        let mut solver = SolverMUMPS::new().unwrap();
        assert!(!solver.factorized);

        // check COO matrix
        let (coo, _, _, _) = Samples::rectangular_1x2(true, false);
        assert_eq!(solver.preprocess(&coo, None).err(), Some("the COO matrix must be square"));
        let coo = CooMatrix::new(1, 1, 1, Sym::No).unwrap();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("the COO matrix must have at least one non-zero value")
        );
        let (coo, _, _, _) = Samples::mkl_symmetric_5x5_upper(true, false);
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("MUMPS requires Sym::YesLower for symmetric matrices")
        );

        // check already factorized data
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        coo.put(1, 1, 2.0).unwrap();
        // ... preprocess once => OK
        solver.preprocess(&coo, None).unwrap();
        // ... change matrix (symmetric)
        let mut coo = CooMatrix::new(2, 2, 2, Sym::YesFull).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        coo.put(1, 1, 2.0).unwrap();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("subsequent factorizations must use the same matrix (symmetric differs)")
        );
        // ... change matrix (ndim)
        let mut coo = CooMatrix::new(1, 1, 1, Sym::No).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("subsequent factorizations must use the same matrix (ndim differs)")
        );
        // ... change matrix (ncol)
        let mut coo = CooMatrix::new(2, 3, 2, Sym::No).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        coo.put(1, 1, 2.0).unwrap();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("subsequent factorizations must use the same matrix (ndim differs)")
        );
        // ... change matrix (nnz)
        let mut coo = CooMatrix::new(2, 2, 1, Sym::No).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        assert_eq!(
            solver.preprocess(&coo, None).err(),
            Some("subsequent factorizations must use the same matrix (nnz differs)")
        );
    }

    #[test]
    fn preprocess_fails_on_singular_matrix() {
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 1.0).unwrap();
        let mut solver = SolverMUMPS::new().unwrap();
        assert_eq!(solver.preprocess(&coo, None), Err("Error(-10): numerically singular matrix"));
    }

    #[test]
    fn solve_handles_errors() {
        let mut coo = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo.put(0, 0, 123.0).unwrap();
        coo.put(1, 1, 456.0).unwrap();
        let mut solver = SolverMUMPS::new().unwrap();
        assert!(!solver.factorized);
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
    fn preprocess_and_solve_work() {
        // allocate x and rhs
        let mut x = Vector::new(5);
        let rhs = Vector::from(&[8.0, 45.0, -3.0, 3.0, 19.0]);
        let x_correct = &[1.0, 2.0, 3.0, 4.0, 5.0];

        // allocate a new solver
        let mut solver = SolverMUMPS::new().unwrap();
        assert!(!solver.factorized);

        // sample matrix
        let (coo, _, _, _) = Samples::umfpack_unsymmetric_5x5();

        // set params
        let mut params = LinSolParams::new();
        params.ordering = Ordering::Pord;
        params.scaling = Scaling::RowCol;
        params.compute_determinant = true;

        // preprocess works
        solver.preprocess(&coo, Some(params)).unwrap();
        assert!(solver.factorized);

        // solve works
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, x_correct, 1e-14);

        // check ordering and scaling
        assert_eq!(solver.effective_ordering, 4); // Pord
        assert_eq!(solver.effective_scaling, 0); // No, because we requested the determinant

        // check the determinant
        let det = solver.determinant_coefficient * f64::powf(2.0, solver.determinant_exponent);
        approx_eq(det, 114.0, 1e-13);

        // update stats
        let mut stats = StatsLinSol::new();
        solver.update_stats(&mut stats);
        assert_eq!(stats.main.solver, "MUMPS");
        assert_eq!(stats.output.effective_ordering, "Pord");
        assert_eq!(stats.output.effective_scaling, "No");
        assert_eq!(stats.time_nanoseconds.initialize_array.len(), 1);
        assert_eq!(stats.time_nanoseconds.preprocess_array.len(), 1);
        assert_eq!(stats.time_nanoseconds.solve_array.len(), 1);
        assert!(solver.get_ns_init() > 0);
        assert!(solver.get_ns_preprocess() > 0);
        assert!(solver.get_ns_solve() > 0);

        // calling solve again works
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, x_correct, 1e-14);
    }

    #[test]
    fn preprocess_fails_when_params_changed_on_second_call() {
        let mut solver = SolverMUMPS::new().unwrap();
        let (coo, _, _, _) = Samples::umfpack_unsymmetric_5x5();
        let mut params = LinSolParams::new();
        params.ordering = Ordering::Pord;
        params.scaling = Scaling::RowCol;
        solver.preprocess(&coo, Some(params)).unwrap();
        params.ordering = Ordering::Amd;
        assert_eq!(
            solver.preprocess(&coo, Some(params)),
            Err("subsequent factorizations must not change LinSolParams")
        );
    }

    #[test]
    fn preprocess_accepts_unchanged_params_on_second_call() {
        let mut solver = SolverMUMPS::new().unwrap();
        let (coo, _, _, _) = Samples::umfpack_unsymmetric_5x5();
        let mut params = LinSolParams::new();
        params.ordering = Ordering::Pord;
        params.scaling = Scaling::RowCol;
        solver.preprocess(&coo, Some(params)).unwrap();
        solver.preprocess(&coo, Some(params)).unwrap(); // unchanged: allowed
        let mut x = Vector::new(coo.nrow);
        let rhs = Vector::from(&[8.0, 45.0, -3.0, 3.0, 19.0]);
        solver.solve(&mut x, &rhs, false).unwrap();
        // the same solver, solved after the refactorization, still matches the first solution
        let x_correct = &[1.0, 2.0, 3.0, 4.0, 5.0];
        vec_approx_eq(&x, x_correct, 1e-14);
    }

    #[test]
    fn preprocess_rejects_params_first_given_after_a_none_call() {
        let mut solver = SolverMUMPS::new().unwrap();
        let (coo, _, _, _) = Samples::umfpack_unsymmetric_5x5();
        solver.preprocess(&coo, None).unwrap();
        let mut params = LinSolParams::new();
        params.ordering = Ordering::Pord;
        assert_eq!(
            solver.preprocess(&coo, Some(params)),
            Err("subsequent factorizations must not change LinSolParams")
        );
    }

    #[test]
    fn preprocess_and_solve_work_spd() {
        // set params
        let mut params = LinSolParams::new();
        params.ordering = Ordering::Auto;
        params.scaling = Scaling::Auto;
        params.positive_definite = true;

        // solve with positive-definite matrix works
        let (coo_pd_lower, _, _, _) = Samples::mkl_positive_definite_5x5_lower();
        let mut solver = SolverMUMPS::new().unwrap();

        assert!(!solver.factorized);
        solver.preprocess(&coo_pd_lower, Some(params)).unwrap();

        let mut x = Vector::new(5);
        let rhs = Vector::from(&[1.0, 2.0, 3.0, 4.0, 5.0]);

        solver.solve(&mut x, &rhs, false).unwrap();
        let x_correct = &[-979.0 / 3.0, 983.0, 1961.0 / 12.0, 398.0, 123.0 / 2.0];
        vec_approx_eq(&x, x_correct, 1e-10);

        // SPD mode (SYM=1, no pivoting) must reject a nonsingular symmetric matrix with zero diagonal,
        // whereas general symmetric mode (SYM=2, 2x2 pivoting) solves it.
        let mut indef = CooMatrix::new(2, 2, 1, Sym::YesLower).unwrap();
        indef.put(1, 0, 1.0).unwrap();
        let mut spd_solver = SolverMUMPS::new().unwrap();
        assert_eq!(
            spd_solver.preprocess(&indef, Some(params)),
            Err("Error(-10): numerically singular matrix")
        );
        let mut sym_solver = SolverMUMPS::new().unwrap();
        sym_solver.preprocess(&indef, None).unwrap();
        let mut x2 = Vector::new(2);
        sym_solver.solve(&mut x2, &Vector::from(&[3.0, 7.0]), false).unwrap();
        vec_approx_eq(&x2, &[7.0, 3.0], 1e-14);
    }

    #[test]
    fn preprocess_unsymmetric_ignores_positive_definite_flag() {
        let mut params = LinSolParams::new();
        params.positive_definite = true;
        let (coo, _, _, _) = Samples::umfpack_unsymmetric_5x5();
        let mut solver = SolverMUMPS::new().unwrap();
        solver.preprocess(&coo, Some(params)).unwrap();
        let rhs = Vector::from(&[8.0, 45.0, -3.0, 3.0, 19.0]);
        let mut x = Vector::new(5);
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, &[1.0, 2.0, 3.0, 4.0, 5.0], 1e-14);
    }

    #[test]
    fn refactorize_updates_values_preserves_params_and_clears_flag_on_failure() {
        let mut solver = SolverMUMPS::new().unwrap();
        let mut params = LinSolParams::new();
        params.compute_determinant = true;

        // First factorization in an inner scope so the original CooMatrix is dropped before solve/refactorize
        {
            let mut coo1 = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
            coo1.put(0, 0, 2.0).unwrap();
            coo1.put(1, 1, 5.0).unwrap();
            solver.preprocess(&coo1, Some(params)).unwrap();
        }
        let rhs = Vector::from(&[10.0, 20.0]);
        let mut x = Vector::new(2);
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, &[5.0, 4.0], 1e-14);
        let det1 = solver.determinant_coefficient * f64::powf(2.0, solver.determinant_exponent);
        approx_eq(det1, 10.0, 1e-14);

        // Refactorize with a brand-new CooMatrix and params = None (must use new values AND keep compute_determinant)
        let mut coo2 = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        coo2.put(0, 0, 4.0).unwrap();
        coo2.put(1, 1, 10.0).unwrap();
        solver.preprocess(&coo2, None).unwrap();
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, &[2.5, 2.0], 1e-14);
        let det2 = solver.determinant_coefficient * f64::powf(2.0, solver.determinant_exponent);
        approx_eq(det2, 40.0, 1e-14);

        // Failed refactorization must clear factorized so solve cannot use stale factors
        let mut singular = CooMatrix::new(2, 2, 2, Sym::No).unwrap();
        singular.put(0, 0, 4.0).unwrap();
        singular.put(1, 1, 0.0).unwrap();
        assert_eq!(solver.preprocess(&singular, None), Err("Error(-10): numerically singular matrix"));
        assert!(!solver.factorized);
        assert_eq!(
            solver.solve(&mut x, &rhs, false),
            Err("the function preprocess must be called before solve")
        );
    }

    #[test]
    fn solve_works_symmetric() {
        // allocate x and rhs
        let mut x = Vector::new(5);
        let rhs = Vector::from(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let x_correct = &[-979.0 / 3.0, 983.0, 1961.0 / 12.0, 398.0, 123.0 / 2.0];

        // allocate a new solver
        let mut solver = SolverMUMPS::new().unwrap();
        assert!(!solver.factorized);

        // sample matrix
        let (coo, _, _, _) = Samples::mkl_symmetric_5x5_lower(false, true);

        // preprocess works
        solver.preprocess(&coo, None).unwrap();
        assert!(solver.factorized);

        // solve works
        solver.solve(&mut x, &rhs, false).unwrap();
        vec_approx_eq(&x, x_correct, 1e-11);

        // calling solve again works
        let mut x_again = Vector::new(5);
        solver.solve(&mut x_again, &rhs, false).unwrap();
        vec_approx_eq(&x_again, x_correct, 1e-11);
    }

    #[test]
    fn ordering_and_scaling_works() {
        assert_eq!(mumps_ordering(Ordering::Amd), MUMPS_ORDERING_AMD);
        assert_eq!(mumps_ordering(Ordering::Amf), MUMPS_ORDERING_AMF);
        assert_eq!(mumps_ordering(Ordering::Auto), MUMPS_ORDERING_AUTO);
        assert_eq!(mumps_ordering(Ordering::Best), MUMPS_ORDERING_AUTO);
        assert_eq!(mumps_ordering(Ordering::Cholmod), MUMPS_ORDERING_AUTO);
        assert_eq!(mumps_ordering(Ordering::Colamd), MUMPS_ORDERING_AUTO);
        assert_eq!(mumps_ordering(Ordering::Metis), MUMPS_ORDERING_METIS);
        assert_eq!(mumps_ordering(Ordering::No), MUMPS_ORDERING_AUTO);
        assert_eq!(mumps_ordering(Ordering::Pord), MUMPS_ORDERING_PORD);
        assert_eq!(mumps_ordering(Ordering::Qamd), MUMPS_ORDERING_QAMD);
        assert_eq!(mumps_ordering(Ordering::Scotch), MUMPS_ORDERING_SCOTCH);

        assert_eq!(mumps_scaling(Scaling::Auto), MUMPS_SCALING_AUTO);
        assert_eq!(mumps_scaling(Scaling::Column), MUMPS_SCALING_COLUMN);
        assert_eq!(mumps_scaling(Scaling::Diagonal), MUMPS_SCALING_DIAGONAL);
        assert_eq!(mumps_scaling(Scaling::Max), MUMPS_SCALING_AUTO);
        assert_eq!(mumps_scaling(Scaling::No), MUMPS_SCALING_NO);
        assert_eq!(mumps_scaling(Scaling::RowCol), MUMPS_SCALING_ROW_COL);
        assert_eq!(mumps_scaling(Scaling::RowColIter), MUMPS_SCALING_ROW_COL_ITER);
        assert_eq!(mumps_scaling(Scaling::RowColRig), MUMPS_SCALING_ROW_COL_RIG);
        assert_eq!(mumps_scaling(Scaling::Sum), MUMPS_SCALING_AUTO);
    }

    #[test]
    fn handle_mumps_error_code_works() {
        let default = "Error: unknown error returned by c-code (MUMPS)";
        for c in 1..57 {
            let res = handle_mumps_error_code(-c);
            assert!(!res.is_empty());
            assert_ne!(res, default);
        }
        for c in 70..80 {
            let res = handle_mumps_error_code(-c);
            assert!(!res.is_empty());
            assert_ne!(res, default);
        }
        for c in &[-90, -800, 1, 2, 4, 8] {
            let res = handle_mumps_error_code(*c);
            assert!(!res.is_empty());
            assert_ne!(res, default);
        }
        assert_eq!(handle_mumps_error_code(ERROR_NULL_POINTER), "MUMPS failed due to NULL POINTER error");
        assert_eq!(handle_mumps_error_code(ERROR_MALLOC), "MUMPS failed due to MALLOC error");
        assert_eq!(handle_mumps_error_code(ERROR_VERSION), "MUMPS failed due to VERSION error");
        assert_eq!(handle_mumps_error_code(ERROR_NOT_AVAILABLE), "MUMPS is not AVAILABLE");
        assert_eq!(
            handle_mumps_error_code(ERROR_NEED_INITIALIZATION),
            "MUMPS failed because INITIALIZATION is needed"
        );
        assert_eq!(
            handle_mumps_error_code(ERROR_NEED_FACTORIZATION),
            "MUMPS failed because FACTORIZATION is needed"
        );
        assert_eq!(
            handle_mumps_error_code(ERROR_ALREADY_INITIALIZED),
            "MUMPS failed because INITIALIZATION has been completed already"
        );
        assert_eq!(handle_mumps_error_code(123), default);
    }
}
