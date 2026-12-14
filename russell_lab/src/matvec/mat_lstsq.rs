use crate::base::blas_dispatch;
use crate::matrix::{Matrix, apply_qt_to_vec, householder_qr_in_place};
use crate::vector::{Vector, vec_norm};
use crate::{Norm, StrError};

/// Solves a full-column-rank linear least-squares problem via Householder QR
///
/// Finds the vector `x` that minimizes the Euclidean residual norm:
///
/// ```text
/// min_x ‖A ⋅ x - b‖₂
/// ```
///
/// where `A` is an `(m, n)` matrix with `m >= n` and full column rank, `b` is an `m`-vector,
/// and `x` is an `n`-vector.
///
/// The algorithm factorizes `A = Q ⋅ R` using Householder reflections without explicitly
/// forming `Q`, applies `Qᵀ` directly to `b`, checks numerical rank against the diagonal of `R`,
/// and solves the upper-triangular system `R_{0..n, 0..n} ⋅ x = (Qᵀ ⋅ b)_{0..n}` by
/// back-substitution.
///
/// # Output
///
/// * `x` -- `n`-vector holding the least-squares solution
/// * Returns `Ok(residual_norm)` where `residual_norm = ‖A ⋅ x - b‖₂ = ‖(Qᵀ ⋅ b)_{n..m}‖₂`
///   (`0.0` for square systems)
///
/// # Input
///
/// * `a` -- `(m, n)` coefficient matrix with `m >= n` and full column rank (not modified)
/// * `b` -- `m`-vector holding the right-hand side (not modified)
///
/// # Errors
///
/// * Returns `Err("number of rows must be greater than or equal to number of columns")` if `m < n`.
/// * Returns `Err("vectors are incompatible")` if `b.dim() != m` or `x.dim() != n`.
/// * Returns `Err("matrix or vector contains non-finite values")` if `a` or `b` contains `NaN` or `±∞`.
/// * Returns `Err("numerical overflow during QR factorization")` if the factorization overflows `f64`.
/// * Returns `Err("matrix is rank-deficient")` if `A` is numerically rank-deficient
///   (`max_j |R_{jj}| == 0.0` or `|R_{jj}| <= f64::EPSILON * max(m, n) * max_k |R_{kk}|`).
///
/// # Notes
///
/// * For underdetermined (`m < n`) or rank-deficient systems, compute the minimum-norm
///   least-squares solution using [`crate::mat_pseudo_inverse`].
/// * If `n == 0`, returns `Ok(vec_norm(b, Norm::Euc))` without modifying `x`.
/// * See also [`crate::mat_qr`] for computing explicit `Q` and `R` factors.
///
/// # Examples
///
/// ```
/// use russell_lab::{approx_eq, mat_lstsq, vec_approx_eq, Matrix, StrError, Vector};
///
/// fn main() -> Result<(), StrError> {
///     // Fit y = c0 + c1 * t to four points: (0, 1), (1, 0), (3, 2), (5, 4)
///     let t = [0.0, 1.0, 3.0, 5.0];
///     let b = Vector::from(&[1.0, 0.0, 2.0, 4.0]);
///     let a = Matrix::initialized(4, 2, |i, j| if j == 0 { 1.0 } else { t[i] });
///
///     let mut x = Vector::new(2);
///     let residual_norm = mat_lstsq(&mut x, &a, &b)?;
///
///     vec_approx_eq(&x, &[0.1864406779661015, 0.6949152542372882], 1e-14);
///     approx_eq(residual_norm, 1.2755856082865611, 1e-14);
///     Ok(())
/// }
/// ```
pub fn mat_lstsq(x: &mut Vector, a: &Matrix, b: &Vector) -> Result<f64, StrError> {
    let (m, n) = a.dims();
    if m < n {
        return Err("number of rows must be greater than or equal to number of columns");
    }
    if b.dim() != m || x.dim() != n {
        return Err("vectors are incompatible");
    }
    if !a.as_data().iter().all(|v| v.is_finite()) || !b.as_data().iter().all(|v| v.is_finite()) {
        return Err("matrix or vector contains non-finite values");
    }
    if n == 0 {
        return Ok(vec_norm(b, Norm::Euc));
    }

    // Factorize A = Q * R in place (storing R in the upper triangle and Householder vectors below)
    let mut qr = a.as_data().to_vec();
    let mut tau = vec![0.0; n];
    householder_qr_in_place(&mut qr, m, n, &mut tau);

    // Numerical rank check using the diagonal of R
    let mut max_diag = 0.0_f64;
    for j in 0..n {
        let diag = qr[j + j * m].abs();
        if !diag.is_finite() {
            return Err("numerical overflow during QR factorization");
        }
        max_diag = max_diag.max(diag);
    }
    if max_diag == 0.0 {
        return Err("matrix is rank-deficient");
    }
    let tol = f64::EPSILON * (m.max(n) as f64) * max_diag;
    for j in 0..n {
        if qr[j + j * m].abs() <= tol {
            return Err("matrix is rank-deficient");
        }
    }

    // Apply Qᵀ to b without forming Q
    let mut qtb = b.as_data().to_vec();
    apply_qt_to_vec(&qr, m, &tau, &mut qtb);

    // Back-substitute R_{0..n, 0..n} * x = (Qᵀ * b)_{0..n} (column-oriented on column-major qr)
    let x_data = x.as_mut_data();
    x_data.copy_from_slice(&qtb[..n]);
    for j in (0..n).rev() {
        let xj = x_data[j] / qr[j + j * m];
        x_data[j] = xj;
        if j > 0 {
            blas_dispatch::daxpy(-xj, &qr[j * m..j * m + j], &mut x_data[..j]);
        }
    }

    // Residual norm is ‖(Qᵀ * b)_{n..m}‖₂ (0.0 when m == n)
    Ok(blas_dispatch::dnrm2(&qtb[n..m]))
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{Matrix, Vector, mat_lstsq};
    use crate::{Norm, approx_eq, mat_t_mat_mul, mat_vec_mul, solve_lin_sys, vec_add, vec_approx_eq, vec_mat_mul, vec_norm};

    #[test]
    fn mat_lstsq_fails_on_underdetermined() {
        let a = Matrix::new(2, 3);
        let b = Vector::new(2);
        let mut x = Vector::new(3);
        assert_eq!(
            mat_lstsq(&mut x, &a, &b),
            Err("number of rows must be greater than or equal to number of columns")
        );
    }

    #[test]
    fn mat_lstsq_fails_on_wrong_dims() {
        let a = Matrix::new(4, 2);
        let b_ok = Vector::new(4);
        let b_bad = Vector::new(3);
        let mut x_ok = Vector::new(2);
        let mut x_bad = Vector::new(3);
        assert_eq!(mat_lstsq(&mut x_ok, &a, &b_bad), Err("vectors are incompatible"));
        assert_eq!(mat_lstsq(&mut x_bad, &a, &b_ok), Err("vectors are incompatible"));
    }

    #[test]
    fn mat_lstsq_fails_on_rank_deficient() {
        // All-zero matrix
        let a_zero = Matrix::new(4, 2);
        let b = Vector::from(&[1.0, 2.0, 3.0, 4.0]);
        let mut x = Vector::new(2);
        assert_eq!(mat_lstsq(&mut x, &a_zero, &b), Err("matrix is rank-deficient"));

        // Linearly dependent columns: col 2 = 2 * col 0 - col 1
        #[rustfmt::skip]
        let a_dep = Matrix::from(&[
            [1.0,  2.0,  0.0],
            [2.0, -1.0,  5.0],
            [3.0,  1.0,  5.0],
            [4.0,  0.0,  8.0],
        ]);
        let mut x3 = Vector::new(3);
        assert_eq!(mat_lstsq(&mut x3, &a_dep, &b), Err("matrix is rank-deficient"));
    }

    #[test]
    fn mat_lstsq_zero_columns_works() {
        // 0 x 0
        let a_0x0 = Matrix::new(0, 0);
        let b_0 = Vector::new(0);
        let mut x_0 = Vector::new(0);
        let res0 = mat_lstsq(&mut x_0, &a_0x0, &b_0).unwrap();
        assert_eq!(res0, 0.0);

        // 3 x 0: residual is ‖b‖₂
        let a_3x0 = Matrix::new(3, 0);
        let b_3 = Vector::from(&[3.0, -4.0, 0.0]);
        let mut x_empty = Vector::new(0);
        let res3 = mat_lstsq(&mut x_empty, &a_3x0, &b_3).unwrap();
        approx_eq(res3, 5.0, 1e-15);
    }

    #[test]
    fn mat_lstsq_square_system_works() {
        #[rustfmt::skip]
        let a = Matrix::from(&[
            [ 1.80,  2.88,  2.05, -0.89],
            [ 5.25, -2.95, -0.95, -3.80],
            [ 1.58, -2.69, -2.90, -1.04],
            [-1.11, -0.66, -0.59,  0.80],
        ]);
        let b = Vector::from(&[9.52, 24.35, 0.77, -6.22]);
        let mut x = Vector::new(4);
        let residual_norm = mat_lstsq(&mut x, &a, &b).unwrap();

        assert_eq!(residual_norm, 0.0);
        vec_approx_eq(&x, &[1.0, -1.0, 3.0, -5.0], 1e-13);
    }

    #[test]
    fn mat_lstsq_polynomial_regression_works() {
        // Exact quadratic y(t) = 2.0 - 3.5 * t + 1.25 * t^2 sampled at 9 points
        let ts = Vector::linspace(-2.0, 2.0, 9).unwrap();
        let m = ts.dim();
        let n = 3;
        let a = Matrix::initialized(m, n, |i, j| ts[i].powi(j as i32));
        let exact_c = Vector::from(&[2.0, -3.5, 1.25]);
        let mut b_exact = Vector::new(m);
        mat_vec_mul(&mut b_exact, 1.0, &a, &exact_c).unwrap();

        let mut x_exact = Vector::new(n);
        let res_exact = mat_lstsq(&mut x_exact, &a, &b_exact).unwrap();
        vec_approx_eq(&x_exact, exact_c.as_data(), 1e-14);
        approx_eq(res_exact, 0.0, 1e-14);

        // Add deterministic perturbation and compare against normal equations Aᵀ A x = Aᵀ b
        let noise = [0.12, -0.25, 0.08, 0.19, -0.31, 0.05, -0.14, 0.22, -0.09];
        let b_noisy = Vector::initialized(m, |i| b_exact[i] + noise[i]);
        let mut x_qr = Vector::new(n);
        let res_qr = mat_lstsq(&mut x_qr, &a, &b_noisy).unwrap();

        let mut ata = Matrix::new(n, n);
        mat_t_mat_mul(&mut ata, 1.0, &a, &a, 0.0).unwrap();
        let mut atb = Vector::new(n);
        vec_mat_mul(&mut atb, 1.0, &b_noisy, &a).unwrap();
        solve_lin_sys(&mut atb, &mut ata).unwrap();
        vec_approx_eq(&x_qr, atb.as_data(), 1e-13);

        // Verify direct residual norm matches ‖A x - b‖₂
        let mut ax = Vector::new(m);
        let mut r = Vector::new(m);
        mat_vec_mul(&mut ax, 1.0, &a, &x_qr).unwrap();
        vec_add(&mut r, 1.0, &ax, -1.0, &b_noisy).unwrap();
        approx_eq(res_qr, vec_norm(&r, Norm::Euc), 1e-14);
    }

    #[test]
    fn mat_lstsq_inconsistent_system_satisfies_normal_equations() {
        #[rustfmt::skip]
        let a = Matrix::from(&[
            [ 1.0,  2.0, -1.0],
            [ 3.0, -1.0,  2.0],
            [-2.0,  4.0,  1.0],
            [ 0.5,  1.5, -2.5],
            [ 2.0, -3.0,  0.5],
            [-1.0,  0.0,  3.0],
        ]);
        let b = Vector::from(&[4.0, -2.0, 7.0, 1.0, -5.0, 3.0]);
        let (m, n) = a.dims();
        let mut x = Vector::new(n);
        let residual_norm = mat_lstsq(&mut x, &a, &b).unwrap();

        // Compute residual r = A x - b
        let mut ax = Vector::new(m);
        let mut r = Vector::new(m);
        mat_vec_mul(&mut ax, 1.0, &a, &x).unwrap();
        vec_add(&mut r, 1.0, &ax, -1.0, &b).unwrap();

        // Check returned residual norm == ‖r‖₂
        let direct_norm = vec_norm(&r, Norm::Euc);
        assert!(direct_norm > 1.0, "system should be genuinely inconsistent");
        approx_eq(residual_norm, direct_norm, 1e-14);

        // Check orthogonality condition (normal equations): Aᵀ r = 0
        let mut atr = Vector::new(n);
        vec_mat_mul(&mut atr, 1.0, &r, &a).unwrap();
        vec_approx_eq(&atr, &[0.0, 0.0, 0.0], 1e-13);
    }

    #[test]
    fn mat_lstsq_rejects_non_finite_and_handles_extreme_scales() {
        // Partial NaN in A (previously bypassed f64::max + <= tol and returned Ok(0.0))
        let a_nan = Matrix::from(&[[1.0, 0.0], [0.0, f64::NAN]]);
        let b2 = Vector::from(&[1.0, 2.0]);
        let mut x2 = Vector::filled(2, 7.0);
        assert_eq!(mat_lstsq(&mut x2, &a_nan, &b2), Err("matrix or vector contains non-finite values"));
        // x is left untouched on error
        assert_eq!(x2.as_data(), &[7.0, 7.0]);

        // 1x1 NaN in A
        let a_nan1 = Matrix::from(&[[f64::NAN]]);
        let b1 = Vector::from(&[1.0]);
        let mut x1 = Vector::new(1);
        assert_eq!(mat_lstsq(&mut x1, &a_nan1, &b1), Err("matrix or vector contains non-finite values"));

        // NaN / Inf in b (both square and tall, and n == 0)
        let eye2 = Matrix::diagonal(&[1.0, 1.0]);
        let b_nan = Vector::from(&[1.0, f64::NAN]);
        let b_inf = Vector::from(&[1.0, f64::INFINITY]);
        assert_eq!(mat_lstsq(&mut x2, &eye2, &b_nan), Err("matrix or vector contains non-finite values"));
        assert_eq!(mat_lstsq(&mut x2, &eye2, &b_inf), Err("matrix or vector contains non-finite values"));
        let a_2x0 = Matrix::new(2, 0);
        let mut x0 = Vector::new(0);
        assert_eq!(mat_lstsq(&mut x0, &a_2x0, &b_nan), Err("matrix or vector contains non-finite values"));

        // Near-MAX finite scale whose Householder beta is finite (~1.414e308)
        let a_max = Matrix::from(&[[1.0e308], [1.0e308]]);
        let b_max = Vector::from(&[1.0e308, 1.0e308]);
        let mut x_max = Vector::new(1);
        let res_max = mat_lstsq(&mut x_max, &a_max, &b_max).unwrap();
        approx_eq(x_max[0], 1.0, 1e-14);
        approx_eq(res_max, 0.0, 1e-14 * 1.0e308);

        // Genuine QR norm overflow (hypot(1.5e308, 1.5e308) > f64::MAX)
        let a_ovf = Matrix::from(&[[1.5e308], [1.5e308]]);
        let mut x_ovf = Vector::new(1);
        assert_eq!(mat_lstsq(&mut x_ovf, &a_ovf, &b2), Err("numerical overflow during QR factorization"));
    }
}
