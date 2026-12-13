#include <inttypes.h>
#include <stdlib.h>

#include "umfpack.h"

#include "constants.h"

/// @brief Holds the data for UMFPACK
struct InterfaceUMFPACK {
    /// @brief Holds control flags
    double control[UMFPACK_CONTROL];

    /// @brief Holds information data
    double info[UMFPACK_INFO];

    /// @brief Is a handle to symbolic factorization results
    void *symbolic;

    /// @brief Is a handle to numeric factorization results
    void *numeric;

    /// @brief indicates that the initialization has been completed
    C_BOOL initialization_completed;

    /// @brief Indicates that the factorization (at least once) has been completed
    C_BOOL factorization_completed;
};

/// @brief Sets verbose mode
static inline void set_umfpack_verbose(struct InterfaceUMFPACK *solver, int32_t verbose) {
    if (verbose == C_TRUE) {
        solver->control[UMFPACK_PRL] = UMFPACK_PRINT_LEVEL_VERBOSE;
    } else {
        solver->control[UMFPACK_PRL] = UMFPACK_PRINT_LEVEL_SILENT;
    }
}

/// @brief Allocates a new UMFPACK interface
struct InterfaceUMFPACK *solver_umfpack_new() {
    struct InterfaceUMFPACK *solver = (struct InterfaceUMFPACK *)calloc(1, sizeof(struct InterfaceUMFPACK));

    if (solver == NULL) {
        return NULL;
    }

    /* Initialize the control array; all other members are zero-initialized by calloc */
    umfpack_di_defaults(solver->control);

    return solver;
}

/// @brief Deallocates the UMFPACK interface
void solver_umfpack_drop(struct InterfaceUMFPACK *solver) {
    if (solver == NULL) {
        return;
    }

    if (solver->symbolic != NULL) {
        umfpack_di_free_symbolic(&solver->symbolic);
    }
    if (solver->numeric != NULL) {
        umfpack_di_free_numeric(&solver->numeric);
    }

    free(solver);
}

/// @brief Performs the symbolic factorization
///
/// @param solver Is a pointer to the solver interface
/// @param ordering Is the ordering strategy
/// @param scaling Is the scaling strategy
/// @param verbose Shows messages
/// @param enforce_unsymmetric_strategy Enforces the unsymmetric strategy
/// @param ndim Is the number of rows and columns
/// @param col_pointers Are the CSC matrix column pointers
/// @param row_indices Are the CSC matrix row indices
/// @param values Are the CSC matrix values
/// @return A success or error code
int32_t solver_umfpack_initialize(struct InterfaceUMFPACK *solver,
                                  int32_t ordering,
                                  int32_t scaling,
                                  C_BOOL verbose,
                                  C_BOOL enforce_unsymmetric_strategy,
                                  int32_t ndim,
                                  const int32_t *col_pointers,
                                  const int32_t *row_indices,
                                  const double *values) {
    if (solver == NULL) {
        return ERROR_NULL_POINTER;
    }

    if (solver->initialization_completed == C_TRUE) {
        return ERROR_ALREADY_INITIALIZED;
    }

    solver->control[UMFPACK_STRATEGY] = UMFPACK_STRATEGY_AUTO;
    if (enforce_unsymmetric_strategy == C_TRUE) {
        solver->control[UMFPACK_STRATEGY] = UMFPACK_STRATEGY_UNSYMMETRIC;
    }

    solver->control[UMFPACK_ORDERING] = ordering;
    solver->control[UMFPACK_SCALE] = scaling;

    set_umfpack_verbose(solver, verbose);

    int code = umfpack_di_symbolic(ndim,
                                   ndim,
                                   col_pointers,
                                   row_indices,
                                   values,
                                   &solver->symbolic,
                                   solver->control,
                                   solver->info);
    if (code != UMFPACK_OK) {
        return code;
    }

    solver->initialization_completed = C_TRUE;

    return SUCCESSFUL_EXIT;
}

/// @brief Performs the numeric factorization
///
/// @param solver Is a pointer to the solver interface
/// @param effective_strategy Returns the effective strategy used
/// @param effective_ordering Returns the effective ordering used
/// @param effective_scaling Returns the effective scaling used
/// @param rcond_estimate Returns the reciprocal condition number estimate
/// @param determinant_coefficient Returns the determinant coefficient
/// @param determinant_exponent Returns the determinant exponent
/// @param compute_determinant Requests the computation of the determinant
/// @param verbose Shows messages
/// @param col_pointers Are the CSC matrix column pointers
/// @param row_indices Are the CSC matrix row indices
/// @param values Are the CSC matrix values
/// @return A success or error code
int32_t solver_umfpack_factorize(struct InterfaceUMFPACK *solver,
                                 int32_t *effective_strategy,
                                 int32_t *effective_ordering,
                                 int32_t *effective_scaling,
                                 double *rcond_estimate,
                                 double *determinant_coefficient,
                                 double *determinant_exponent,
                                 C_BOOL compute_determinant,
                                 C_BOOL verbose,
                                 const int32_t *col_pointers,
                                 const int32_t *row_indices,
                                 const double *values) {
    if (solver == NULL) {
        return ERROR_NULL_POINTER;
    }

    if (solver->initialization_completed == C_FALSE) {
        return ERROR_NEED_INITIALIZATION;
    }

    if (solver->numeric != NULL) {
        // free the previous numeric to avoid memory leak
        umfpack_di_free_numeric(&solver->numeric);
    }

    solver->factorization_completed = C_FALSE;
    set_umfpack_verbose(solver, verbose);

    // perform numeric factorization
    int code = umfpack_di_numeric(col_pointers,
                                  row_indices,
                                  values,
                                  solver->symbolic,
                                  &solver->numeric,
                                  solver->control,
                                  solver->info);
    if (verbose == C_TRUE) {
        umfpack_di_report_info(solver->control, solver->info);
    }

    // save strategy, ordering, and scaling
    *effective_strategy = solver->info[UMFPACK_STRATEGY_USED];
    *effective_ordering = solver->info[UMFPACK_ORDERING_USED];
    *effective_scaling = solver->control[UMFPACK_SCALE];

    // reciprocal condition number estimate
    *rcond_estimate = solver->info[UMFPACK_RCOND];

    // compute determinant
    if (code == UMFPACK_OK && compute_determinant == C_TRUE) {
        code = umfpack_di_get_determinant(determinant_coefficient,
                                          determinant_exponent,
                                          solver->numeric,
                                          solver->info);
    } else {
        *determinant_coefficient = 0.0;
        *determinant_exponent = 0.0;
    }

    if (code == UMFPACK_OK) {
        solver->factorization_completed = C_TRUE;
    }

    return code;
}

/// @brief Computes the solution of the linear system
///
/// @param solver Is a pointer to the solver interface
/// @param x Is the solution vector
/// @param rhs Is the right-hand side vector
/// @param col_pointers Are the CSC matrix column pointers
/// @param row_indices Are the CSC matrix row indices
/// @param values Are the CSC matrix values
/// @param verbose Shows messages
/// @return A success or error code
int32_t solver_umfpack_solve(struct InterfaceUMFPACK *solver,
                             double *x,
                             const double *rhs,
                             const int32_t *col_pointers,
                             const int32_t *row_indices,
                             const double *values,
                             C_BOOL verbose) {
    if (solver == NULL) {
        return ERROR_NULL_POINTER;
    }

    if (solver->factorization_completed == C_FALSE) {
        return ERROR_NEED_FACTORIZATION;
    }

    set_umfpack_verbose(solver, verbose);

    int code = umfpack_di_solve(UMFPACK_A,
                                col_pointers,
                                row_indices,
                                values,
                                x,
                                rhs,
                                solver->numeric,
                                solver->control,
                                solver->info);
    if (verbose == C_TRUE) {
        umfpack_di_report_info(solver->control, solver->info);
    }

    return code;
}
