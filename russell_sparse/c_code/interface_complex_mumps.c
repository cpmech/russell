#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "zmumps_c.h"

#include "constants.h"

#define ICNTL(i) icntl[(i) - 1]   // macro to make indices match documentation
#define RINFOG(i) rinfog[(i) - 1] // macro to make indices match documentation
#define INFOG(i) infog[(i) - 1]   // macro to make indices match documentation
#define INFO(i) info[(i) - 1]     // macro to make indices match documentation

/// @brief Holds the data for MUMPS
struct InterfaceComplexMUMPS {
    /// @brief Holds the MUMPS data structure
    ZMUMPS_STRUC_C data;

    /// @brief job init completed successfully
    int32_t done_job_init;

    /// @brief indicates that the initialization has been completed
    C_BOOL initialization_completed;

    /// @brief indicates that the factorization (at least once) has been completed
    C_BOOL factorization_completed;

    /// @brief stores the scaling requested at initialization so it can be restored when determinant is off
    int32_t initial_scaling;
};

/// @brief Sets verbose mode
static inline void set_mumps_verbose(ZMUMPS_STRUC_C *data, int32_t verbose) {
    if (verbose == C_TRUE) {
        data->ICNTL(1) = 6; // standard output stream
        data->ICNTL(2) = 0; // output stream
        data->ICNTL(3) = 6; // standard output stream
        data->ICNTL(4) = 3; // errors, warnings, and main statistics printed
    } else {
        data->ICNTL(1) = -1; // no output messages
        data->ICNTL(2) = -1; // no warnings
        data->ICNTL(3) = -1; // no global information
        data->ICNTL(4) = -1; // message level
    }
}

/// @brief Allocates a new MUMPS interface
struct InterfaceComplexMUMPS *complex_solver_mumps_new() {
    struct InterfaceComplexMUMPS *solver = (struct InterfaceComplexMUMPS *)calloc(1, sizeof(struct InterfaceComplexMUMPS));

    if (solver == NULL) {
        return NULL;
    }

    /* Note that the solver data members have already been zero-initialized by calloc */

    return solver;
}

/// @brief Deallocates the MUMPS interface
void complex_solver_mumps_drop(struct InterfaceComplexMUMPS *solver) {
    if (solver == NULL) {
        return;
    }

    // prevent MUMPS freeing these
    solver->data.irn = NULL;
    solver->data.jcn = NULL;
    solver->data.a = NULL;

    if (solver->done_job_init == C_TRUE) {
        set_mumps_verbose(&solver->data, C_FALSE);
        solver->data.job = MUMPS_JOB_TERMINATE;
        zmumps_c(&solver->data);
    }

    free(solver);
}

/// @brief Perform analysis just once (considering that the matrix structure remains constant)
///
/// @param solver Is a pointer to the solver interface
/// @param ordering Is the ordering strategy
/// @param scaling Is the scaling strategy
/// @param pct_inc_workspace Is the allowed percentage increase of the workspace
/// @param max_work_memory Is the allowed maximum memory
/// @param openmp_num_threads Is the number of OpenMP threads
/// @param verbose Shows messages or not
/// @param general_symmetric Indicates a general symmetric matrix
/// @param positive_definite Indicates a positive-definite symmetric matrix
/// @param ndim Is the number of rows and columns
/// @param nnz Is the number of non-zeros
/// @param indices_i Are the Coo matrix row indices
/// @param indices_j Are the Coo matrix column indices
/// @param values_aij Are the Coo matrix values
/// @return A success or error code
int32_t complex_solver_mumps_initialize(struct InterfaceComplexMUMPS *solver,
                                        int32_t ordering,
                                        int32_t scaling,
                                        int32_t pct_inc_workspace,
                                        int32_t max_work_memory,
                                        int32_t openmp_num_threads,
                                        C_BOOL verbose,
                                        C_BOOL general_symmetric,
                                        C_BOOL positive_definite,
                                        int32_t ndim,
                                        int32_t nnz,
                                        int32_t const *indices_i,
                                        int32_t const *indices_j,
                                        ZMUMPS_COMPLEX const *values_aij) {
    if (solver == NULL) {
        return ERROR_NULL_POINTER;
    }

    if (solver->initialization_completed == C_TRUE) {
        return ERROR_ALREADY_INITIALIZED;
    }

    solver->data.comm_fortran = MUMPS_IGNORED;
    solver->data.par = MUMPS_PAR_HOST_ALSO_WORKS;
    solver->data.sym = 0; // unsymmetric (page 27)
    if (positive_definite == C_TRUE) {
        solver->data.sym = 1; // symmetric positive-definite (page 27)
    } else if (general_symmetric == C_TRUE) {
        solver->data.sym = 2; // general symmetric (page 27)
    }

    set_mumps_verbose(&solver->data, C_FALSE);
    solver->data.job = MUMPS_JOB_INITIALIZE;
    zmumps_c(&solver->data);
    if (solver->data.INFOG(1) != 0) {
        return solver->data.INFOG(1);
    }

    solver->done_job_init = C_TRUE;

    if (strcmp(solver->data.version_number, MUMPS_VERSION) != 0) {
        printf("\n\n\nERROR: MUMPS LIBRARY VERSION = ");
        int i;
        for (i = 0; i < MUMPS_VERSION_MAX_LEN; i++) {
            printf("%c", solver->data.version_number[i]);
        }
        printf(" != INCLUDE VERSION = %s \n\n\n", MUMPS_VERSION);
        return ERROR_VERSION;
    }

    solver->data.ICNTL(5) = MUMPS_ICNTL5_ASSEMBLED_MATRIX;
    solver->data.ICNTL(6) = MUMPS_ICNTL6_PERMUT_AUTO;
    solver->data.ICNTL(7) = ordering;
    solver->data.ICNTL(8) = scaling;
    solver->initial_scaling = scaling;
    solver->data.ICNTL(14) = pct_inc_workspace;
    solver->data.ICNTL(16) = openmp_num_threads;
    solver->data.ICNTL(18) = MUMPS_ICNTL18_CENTRALIZED;
    solver->data.ICNTL(23) = max_work_memory;
    solver->data.ICNTL(28) = MUMPS_ICNTL28_SEQUENTIAL;
    solver->data.ICNTL(29) = MUMPS_IGNORED;

    solver->data.n = ndim;
    solver->data.nz = nnz;
    solver->data.irn = (int *)indices_i;
    solver->data.jcn = (int *)indices_j;
    solver->data.a = (ZMUMPS_COMPLEX *)values_aij;

    set_mumps_verbose(&solver->data, verbose);
    solver->data.job = MUMPS_JOB_ANALYZE;
    zmumps_c(&solver->data);

    if (solver->data.INFO(1) != 0) {
        return solver->data.INFOG(1); // error
    }

    solver->initialization_completed = C_TRUE;

    return SUCCESSFUL_EXIT;
}

/// @brief Performs the factorization
///
/// @param solver Is a pointer to the solver interface
/// @param effective_ordering Returns the effective ordering used
/// @param effective_scaling Returns the effective scaling used
/// @param determinant_coefficient_real Returns the real part of the determinant coefficient
/// @param determinant_coefficient_imag Returns the imaginary part of the determinant coefficient
/// @param determinant_exponent Returns the determinant exponent
/// @param compute_determinant Requests the computation of the determinant
/// @param verbose Shows messages
/// @param values_aij Are the COO matrix values
/// @return A success or error code
int32_t complex_solver_mumps_factorize(struct InterfaceComplexMUMPS *solver,
                                       int32_t *effective_ordering,
                                       int32_t *effective_scaling,
                                       double *determinant_coefficient_real,
                                       double *determinant_coefficient_imag,
                                       double *determinant_exponent,
                                       C_BOOL compute_determinant,
                                       C_BOOL verbose,
                                       ZMUMPS_COMPLEX const *values_aij) {
    if (solver == NULL) {
        return ERROR_NULL_POINTER;
    }

    if (solver->initialization_completed == C_FALSE) {
        return ERROR_NEED_INITIALIZATION;
    }

    solver->factorization_completed = C_FALSE;
    solver->data.a = (ZMUMPS_COMPLEX *)values_aij;

    // handle requests

    if (compute_determinant == C_TRUE) {
        solver->data.ICNTL(33) = 1;
        solver->data.ICNTL(8) = 0; // it's recommended to disable scaling when computing the determinant
    } else {
        solver->data.ICNTL(33) = 0;
        solver->data.ICNTL(8) = solver->initial_scaling;
    }

    // perform factorization

    set_mumps_verbose(&solver->data, verbose);
    solver->data.job = MUMPS_JOB_FACTORIZE;
    zmumps_c(&solver->data);

    int32_t code = solver->data.INFOG(1);

    // save the output params

    *effective_ordering = solver->data.INFOG(7);
    *effective_scaling = solver->data.INFOG(33);

    // read the determinant

    if (code == 0 && compute_determinant == C_TRUE && solver->data.ICNTL(33) == 1) {
        *determinant_coefficient_real = solver->data.RINFOG(12);
        *determinant_coefficient_imag = solver->data.RINFOG(13);
        *determinant_exponent = solver->data.INFOG(34);
    } else {
        *determinant_coefficient_real = 0.0;
        *determinant_coefficient_imag = 0.0;
        *determinant_exponent = 0.0;
    }

    if (code == 0) {
        solver->factorization_completed = C_TRUE;
    }

    return code;
}

/// @brief Computes the solution of the linear system
///
/// @param solver Is a pointer to the solver interface
/// @param rhs Is the right-hand side on the input and the solution on the output
/// @param error_analysis_array_len_8 array of size 8 to hold the results from the error analysis
/// @param error_analysis_option ICNTL(11): 0 (nothing), 1 (all; slow), 2 (just errors)
/// @param verbose Shows messages
/// @return A success or error code
int32_t complex_solver_mumps_solve(struct InterfaceComplexMUMPS *solver,
                                   ZMUMPS_COMPLEX *rhs,
                                   double *error_analysis_array_len_8,
                                   int32_t error_analysis_option,
                                   C_BOOL verbose) {
    if (solver == NULL) {
        return ERROR_NULL_POINTER;
    }

    if (solver->factorization_completed == C_FALSE) {
        return ERROR_NEED_FACTORIZATION;
    }

    solver->data.ICNTL(11) = error_analysis_option;

    solver->data.rhs = rhs;

    set_mumps_verbose(&solver->data, verbose);
    solver->data.job = MUMPS_JOB_SOLVE;
    zmumps_c(&solver->data);

    if (error_analysis_option > 0) {
        error_analysis_array_len_8[0] = solver->data.RINFOG(4); // norm_a
        error_analysis_array_len_8[1] = solver->data.RINFOG(5); // norm_x
        error_analysis_array_len_8[2] = solver->data.RINFOG(6); // resid
        error_analysis_array_len_8[3] = solver->data.RINFOG(7); // omega1
        error_analysis_array_len_8[4] = solver->data.RINFOG(8); // omega2
        if (error_analysis_option == 1) {
            error_analysis_array_len_8[5] = solver->data.RINFOG(9);  // delta
            error_analysis_array_len_8[6] = solver->data.RINFOG(10); // cond1
            error_analysis_array_len_8[7] = solver->data.RINFOG(11); // cond2
        }
    }

    return solver->data.INFOG(1);
}
