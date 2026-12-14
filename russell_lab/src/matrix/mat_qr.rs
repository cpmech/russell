use super::Matrix;
use crate::StrError;
use crate::base::blas_dispatch;

// Safe minimum scaling threshold matching LAPACK's `dlarfg`: below this
// magnitude, scaling the reflector by `1 / (alpha - beta)` risks subnormal
// rounding or overflow, so the column is temporarily rescaled.
const SAFMIN: f64 = f64::MIN_POSITIVE / f64::EPSILON;
const RSAFMN: f64 = 1.0 / SAFMIN;
// Above this magnitude, `alpha - beta` (up to `2 * |beta|`) risks overflowing
// `f64::MAX` or making `1.0 / (alpha - beta)` subnormal.
const LARGE_BETA: f64 = 0.25 / f64::MIN_POSITIVE;

/// Applies `y := (I - tau_j * v * vᵀ) * y` for `v = [1; v_tail]` without overflowing `-tau_j * dot`
#[inline]
fn apply_reflector(tau_j: f64, v_tail: &[f64], head: &mut f64, tail: &mut [f64]) {
    let dot = *head + blas_dispatch::ddot(v_tail, tail);
    let factor = -tau_j * dot;
    if factor.is_finite() {
        *head += factor;
        blas_dispatch::daxpy(factor, v_tail, tail);
    } else {
        // `tau_j ∈ [1, 2]`, so `(-0.5 * tau_j) * dot` has magnitude `<= |dot|` and cannot overflow
        // when `dot` is finite, keeping `(I - tau * v * vᵀ) * y` finite near `f64::MAX`.
        let half_factor = (-0.5 * tau_j) * dot;
        *head = (*head + half_factor) + half_factor;
        blas_dispatch::daxpy(half_factor, v_tail, tail);
        blas_dispatch::daxpy(half_factor, v_tail, tail);
    }
}

/// Computes the Householder QR factorization in place on column-major data
///
/// Overwrites `a` (shape `(m, n)`, column-major) so that:
/// * the upper triangle (rows `0..=j`, capped at `m`) holds the factor `R`, and
/// * below the diagonal of each column `j < min(m, n)`, `a[j + 1..m, j]` holds
///   the trailing entries `v_j[1..]` of the Householder vector `v_j = [1; v_tail]`
///   defining `H_j = I - tau[j] * v_j * v_jᵀ`, with `Q = H_0 * H_1 * ... * H_{k-1}`.
pub(crate) fn householder_qr_in_place(a: &mut [f64], m: usize, n: usize, tau: &mut [f64]) {
    let k = m.min(n);
    debug_assert_eq!(a.len(), m * n);
    debug_assert_eq!(tau.len(), k);

    for j in 0..k {
        if j + 1 >= m {
            tau[j] = 0.0;
            continue;
        }

        let (left, right) = a.split_at_mut((j + 1) * m);
        let col_j = &mut left[j * m..(j + 1) * m];
        let mut alpha = col_j[j];
        let tail = &mut col_j[j + 1..m];

        // Inspect max magnitude of `tail` before `dnrm2` so subnormal tails never hit
        // `1.0 / scale` overflow in native `dnrm2` below `1 / f64::MAX`.
        let mut tail_max = 0.0_f64;
        for &v in tail.iter() {
            let av = v.abs();
            if av > tail_max || av.is_nan() {
                tail_max = av;
            }
        }
        if tail_max == 0.0 {
            tau[j] = 0.0;
            continue;
        }

        let mut knt = 0usize;
        let alpha_abs = alpha.abs();
        if tail_max < SAFMIN && alpha_abs < SAFMIN {
            let mut col_max = tail_max.max(alpha_abs);
            while col_max < SAFMIN && knt < 20 {
                knt += 1;
                blas_dispatch::dscal(RSAFMN, tail);
                alpha *= RSAFMN;
                tail_max *= RSAFMN;
                col_max *= RSAFMN;
            }
        }
        let xnorm = if tail_max < SAFMIN {
            let mut sum_sq = 0.0;
            for &v in tail.iter() {
                let scaled = v * RSAFMN;
                sum_sq += scaled * scaled;
            }
            sum_sq.sqrt() * SAFMIN
        } else {
            blas_dispatch::dnrm2(tail)
        };

        let mut beta = -alpha.hypot(xnorm).copysign(alpha);
        let tau_j = 1.0 - alpha / beta;
        tau[j] = tau_j;
        if beta.abs() > LARGE_BETA && beta.is_finite() {
            // Scale by an exact power of two (`2^-52`) so `alpha - beta` cannot overflow
            // and `1.0 / (alpha - beta)` stays strictly normal.
            let scale = f64::EPSILON;
            blas_dispatch::dscal(scale, tail);
            blas_dispatch::dscal(1.0 / (alpha * scale - beta * scale), tail);
        } else {
            blas_dispatch::dscal(1.0 / (alpha - beta), tail);
        }

        for _ in 0..knt {
            beta *= SAFMIN;
        }
        col_j[j] = beta;

        let v_tail = &col_j[j + 1..m];
        for col_c in right.chunks_exact_mut(m) {
            let (head_slice, tail_slice) = col_c[j..m].split_at_mut(1);
            apply_reflector(tau_j, v_tail, &mut head_slice[0], tail_slice);
        }
    }
}

/// Applies `Qᵀ = H_{k-1} * ... * H_1 * H_0` in place to a vector `y` of length `m`
///
/// `qr` and `tau` must come from [`householder_qr_in_place`].
pub(crate) fn apply_qt_to_vec(qr: &[f64], m: usize, tau: &[f64], y: &mut [f64]) {
    debug_assert_eq!(y.len(), m);
    for (j, &tau_j) in tau.iter().enumerate() {
        if tau_j == 0.0 {
            continue;
        }
        let v_tail = &qr[j * m + j + 1..(j + 1) * m];
        let (head_slice, tail_slice) = y[j..m].split_at_mut(1);
        apply_reflector(tau_j, v_tail, &mut head_slice[0], tail_slice);
    }
}

/// Computes the QR factorization of a real matrix via Householder reflections
///
/// Finds an orthogonal (or column-orthonormal) matrix `Q` and an upper-triangular
/// (or upper-trapezoidal) matrix `R` such that:
///
/// ```text
///   A  =  Q ⋅ R
/// (m,n)
/// ```
///
/// Let `k = min(m, n)`. Both the **full** and **reduced (thin)** factorizations are
/// supported and selected automatically from the dimensions of `q` and `r`:
///
/// * **Full QR:** `q` is `(m, m)` and `r` is `(m, n)`, with `Qᵀ ⋅ Q = Q ⋅ Qᵀ = I_m`
/// * **Reduced (thin) QR:** `q` is `(m, k)` and `r` is `(k, n)`, with `Qᵀ ⋅ Q = I_k`
///
/// When `m <= n`, `k = m`, so the full and reduced dimensions coincide.
///
/// # Output
///
/// * `q` -- `(m, m)` orthogonal matrix (full QR) or `(m, k)` matrix with orthonormal columns (reduced QR)
/// * `r` -- `(m, n)` upper-triangular/trapezoidal matrix (full QR) or `(k, n)` matrix (reduced QR)
///
/// # Input
///
/// * `a` -- `(m, n)` input matrix (not modified)
///
/// # Errors
///
/// * Returns `Err("matrices are incompatible")` if `(q.dims(), r.dims())` matches neither
///   `((m, m), (m, n))` nor `((m, k), (k, n))`.
///
/// # Notes
///
/// * Uses Householder reflections with the standard LAPACK `dlarfg` sign convention
///   (`beta = -sign(x_0) * ‖x‖₂`) and overflow/underflow-safe norm scaling.
/// * For empty matrices (`m == 0` or `n == 0`), returns `Ok(())`; when `m > 0`, `n == 0`,
///   and `q` has full dimensions `(m, m)`, `q` is set to the identity matrix `I_m`.
/// * See also [`crate::mat_lstsq`] for solving linear least-squares problems without explicitly forming `Q`.
///
/// # Examples
///
/// ```
/// use russell_lab::{mat_approx_eq, mat_mat_mul, mat_qr, mat_t_mat_mul, Matrix, StrError};
///
/// fn main() -> Result<(), StrError> {
///     #[rustfmt::skip]
///     let a = Matrix::from(&[
///         [12.0, -51.0,   4.0],
///         [ 6.0, 167.0, -68.0],
///         [-4.0,  24.0, -41.0],
///         [ 0.0,   3.0,   2.0],
///     ]);
///     let (m, n) = a.dims();
///     let k = m.min(n);
///
///     // Reduced (thin) QR: Q is (4, 3), R is (3, 3)
///     let mut q = Matrix::new(m, k);
///     let mut r = Matrix::new(k, n);
///     mat_qr(&mut q, &mut r, &a)?;
///
///     // Verify Qᵀ ⋅ Q = I_k and Q ⋅ R = A
///     let mut qtq = Matrix::new(k, k);
///     mat_t_mat_mul(&mut qtq, 1.0, &q, &q, 0.0)?;
///     mat_approx_eq(&qtq, &Matrix::diagonal(&[1.0, 1.0, 1.0]), 1e-14);
///
///     let mut qr = Matrix::new(m, n);
///     mat_mat_mul(&mut qr, 1.0, &q, &r, 0.0)?;
///     mat_approx_eq(&qr, &a, 1e-13);
///     Ok(())
/// }
/// ```
pub fn mat_qr(q: &mut Matrix, r: &mut Matrix, a: &Matrix) -> Result<(), StrError> {
    let (m, n) = a.dims();
    let k = m.min(n);
    let is_full = q.dims() == (m, m) && r.dims() == (m, n);
    let is_thin = q.dims() == (m, k) && r.dims() == (k, n);
    if !is_full && !is_thin {
        return Err("matrices are incompatible");
    }

    if m == 0 || n == 0 {
        if is_full && m > 0 {
            q.fill(0.0);
            for i in 0..m {
                q.set(i, i, 1.0);
            }
        }
        return Ok(());
    }

    let mut work = a.as_data().to_vec();
    let mut tau = vec![0.0; k];
    householder_qr_in_place(&mut work, m, n, &mut tau);

    // Extract upper-triangular/trapezoidal factor R
    let r_rows = r.nrow();
    let r_data = r.as_mut_data();
    for j in 0..n {
        let i_end = (j + 1).min(r_rows);
        let dst = &mut r_data[j * r_rows..(j + 1) * r_rows];
        dst[..i_end].copy_from_slice(&work[j * m..j * m + i_end]);
        dst[i_end..].fill(0.0);
    }

    // Accumulate Q = H_0 * H_1 * ... * H_{k-1} * [I_{q_cols}; 0] backward
    let q_cols = q.ncol();
    q.fill(0.0);
    for i in 0..q_cols {
        q.set(i, i, 1.0);
    }
    let q_data = q.as_mut_data();
    for j in (0..k).rev() {
        let tau_j = tau[j];
        if tau_j == 0.0 {
            continue;
        }
        let v_tail = &work[j * m + j + 1..(j + 1) * m];
        for col_c in q_data[j * m..q_cols * m].chunks_exact_mut(m) {
            let (head_slice, tail_slice) = col_c[j..m].split_at_mut(1);
            apply_reflector(tau_j, v_tail, &mut head_slice[0], tail_slice);
        }
    }

    Ok(())
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{Matrix, mat_qr};
    use crate::{Norm, mat_add, mat_approx_eq, mat_mat_mul, mat_norm, mat_scale, mat_t_mat_mul};

    /// Verifies `‖Qᵀ Q - I‖_F < tol_orth`, `‖Q R - A‖_F < tol_rec`, and strict upper-triangularity of `R`.
    fn verify_qr(q: &Matrix, r: &Matrix, a: &Matrix, tol_orth: f64, tol_rec: f64) {
        let (m, n) = a.dims();
        let q_cols = q.ncol();
        let r_rows = r.nrow();
        assert_eq!(q.nrow(), m);
        assert_eq!(r.ncol(), n);
        assert_eq!(q_cols, r_rows);

        // Strict upper-triangularity of R
        for j in 0..n {
            for i in (j + 1)..r_rows {
                assert_eq!(r.get(i, j), 0.0, "R({i}, {j}) must be exactly zero");
            }
        }

        // Orthogonality: ‖Qᵀ Q - I‖_F < tol_orth
        let mut qtq = Matrix::new(q_cols, q_cols);
        mat_t_mat_mul(&mut qtq, 1.0, q, q, 0.0).unwrap();
        let eye = Matrix::diagonal(&vec![1.0; q_cols]);
        let mut diff_orth = Matrix::new(q_cols, q_cols);
        mat_add(&mut diff_orth, 1.0, &qtq, -1.0, &eye).unwrap();
        let err_orth = mat_norm(&diff_orth, Norm::Fro);
        assert!(err_orth < tol_orth, "orthogonality error {err_orth:.3e} >= {tol_orth:.3e}");

        // Reconstruction: ‖Q R - A‖_F < tol_rec
        let mut qr = Matrix::new(m, n);
        mat_mat_mul(&mut qr, 1.0, q, r, 0.0).unwrap();
        let mut diff_rec = Matrix::new(m, n);
        mat_add(&mut diff_rec, 1.0, &qr, -1.0, a).unwrap();
        let err_rec = mat_norm(&diff_rec, Norm::Fro);
        assert!(err_rec < tol_rec, "reconstruction error {err_rec:.3e} >= {tol_rec:.3e}");
    }

    #[test]
    fn mat_qr_fails_on_wrong_dims() {
        let a = Matrix::new(4, 2);
        // Mismatched full/thin combinations
        let mut q_full = Matrix::new(4, 4);
        let mut r_thin = Matrix::new(2, 2);
        assert_eq!(mat_qr(&mut q_full, &mut r_thin, &a), Err("matrices are incompatible"));

        let mut q_thin = Matrix::new(4, 2);
        let mut r_full = Matrix::new(4, 2);
        assert_eq!(mat_qr(&mut q_thin, &mut r_full, &a), Err("matrices are incompatible"));

        let mut q_bad = Matrix::new(4, 3);
        let mut r_bad = Matrix::new(3, 2);
        assert_eq!(mat_qr(&mut q_bad, &mut r_bad, &a), Err("matrices are incompatible"));

        let a_0x3 = Matrix::new(0, 3);
        let mut q_0x1 = Matrix::new(0, 1);
        let mut r_0x3 = Matrix::new(0, 3);
        assert_eq!(mat_qr(&mut q_0x1, &mut r_0x3, &a_0x3), Err("matrices are incompatible"));
    }

    #[test]
    fn mat_qr_empty_matrices_work() {
        // 0 x 0
        let a_0x0 = Matrix::new(0, 0);
        let mut q_0x0 = Matrix::new(0, 0);
        let mut r_0x0 = Matrix::new(0, 0);
        mat_qr(&mut q_0x0, &mut r_0x0, &a_0x0).unwrap();

        // 0 x 3
        let a_0x3 = Matrix::new(0, 3);
        let mut q_0x0 = Matrix::new(0, 0);
        let mut r_0x3 = Matrix::new(0, 3);
        mat_qr(&mut q_0x0, &mut r_0x3, &a_0x3).unwrap();

        // 3 x 0 full QR -> Q must be 3 x 3 identity
        let a_3x0 = Matrix::new(3, 0);
        let mut q_3x3 = Matrix::filled(3, 3, 7.0);
        let mut r_3x0 = Matrix::new(3, 0);
        mat_qr(&mut q_3x3, &mut r_3x0, &a_3x0).unwrap();
        mat_approx_eq(&q_3x3, &Matrix::diagonal(&[1.0, 1.0, 1.0]), 0.0);

        // 3 x 0 reduced QR
        let mut q_3x0 = Matrix::new(3, 0);
        let mut r_0x0 = Matrix::new(0, 0);
        mat_qr(&mut q_3x0, &mut r_0x0, &a_3x0).unwrap();
    }

    #[test]
    fn mat_qr_tall_full_and_thin_work() {
        #[rustfmt::skip]
        let a = Matrix::from(&[
            [ 12.0, -51.0,   4.0],
            [  6.0, 167.0, -68.0],
            [ -4.0,  24.0, -41.0],
            [  1.0,  -2.0,   3.0],
            [  5.0,  11.0,  -7.0],
        ]);
        let (m, n) = a.dims();
        let k = m.min(n);

        // Full QR (pre-filled with non-zero values to verify complete overwrite)
        let mut q_full = Matrix::filled(m, m, 99.0);
        let mut r_full = Matrix::filled(m, n, -99.0);
        mat_qr(&mut q_full, &mut r_full, &a).unwrap();
        verify_qr(&q_full, &r_full, &a, 1e-14, 1e-13);

        // Reduced (thin) QR
        let mut q_thin = Matrix::filled(m, k, 99.0);
        let mut r_thin = Matrix::filled(k, n, -99.0);
        mat_qr(&mut q_thin, &mut r_thin, &a).unwrap();
        verify_qr(&q_thin, &r_thin, &a, 1e-14, 1e-13);

        // Thin Q and R must match the leading blocks of full Q and R
        for j in 0..k {
            for i in 0..m {
                assert_eq!(q_thin.get(i, j), q_full.get(i, j));
            }
        }
        for j in 0..n {
            for i in 0..k {
                assert_eq!(r_thin.get(i, j), r_full.get(i, j));
            }
        }
    }

    #[test]
    fn mat_qr_square_works() {
        // 1 x 1
        let a1 = Matrix::from(&[[-3.5]]);
        let mut q1 = Matrix::new(1, 1);
        let mut r1 = Matrix::new(1, 1);
        mat_qr(&mut q1, &mut r1, &a1).unwrap();
        verify_qr(&q1, &r1, &a1, 1e-15, 1e-15);

        // 3 x 3 classic Golub-Van Loan / Trefethen-Bau example
        #[rustfmt::skip]
        let a = Matrix::from(&[
            [ 12.0, -51.0,   4.0],
            [  6.0, 167.0, -68.0],
            [ -4.0,  24.0, -41.0],
        ]);
        let mut q = Matrix::new(3, 3);
        let mut r = Matrix::new(3, 3);
        mat_qr(&mut q, &mut r, &a).unwrap();
        verify_qr(&q, &r, &a, 1e-14, 1e-13);

        // Diagonal magnitudes of R are known exactly: 14, 175, 35
        assert!((r.get(0, 0).abs() - 14.0).abs() < 1e-13);
        assert!((r.get(1, 1).abs() - 175.0).abs() < 1e-12);
        assert!((r.get(2, 2).abs() - 35.0).abs() < 1e-13);
    }

    #[test]
    fn mat_qr_wide_works() {
        #[rustfmt::skip]
        let a = Matrix::from(&[
            [ 1.0,  2.0,  3.0,  4.0,  5.0],
            [-2.0,  0.0,  1.0, -3.0,  2.0],
            [ 4.0, -1.0,  2.0,  1.0, -4.0],
        ]);
        let (m, n) = a.dims();
        let mut q = Matrix::new(m, m);
        let mut r = Matrix::new(m, n);
        mat_qr(&mut q, &mut r, &a).unwrap();
        verify_qr(&q, &r, &a, 1e-14, 1e-13);
    }

    #[test]
    fn mat_qr_rank_deficient_and_zero_columns_work() {
        // Matrix with a zero column, a duplicate column, and an already upper-triangular column
        #[rustfmt::skip]
        let a = Matrix::from(&[
            [0.0, 2.0, 4.0, 1.0],
            [0.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, 4.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ]);
        let (m, n) = a.dims();
        let k = m.min(n);

        let mut q_full = Matrix::new(m, m);
        let mut r_full = Matrix::new(m, n);
        mat_qr(&mut q_full, &mut r_full, &a).unwrap();
        verify_qr(&q_full, &r_full, &a, 1e-14, 1e-14);

        let mut q_thin = Matrix::new(m, k);
        let mut r_thin = Matrix::new(k, n);
        mat_qr(&mut q_thin, &mut r_thin, &a).unwrap();
        verify_qr(&q_thin, &r_thin, &a, 1e-14, 1e-14);

        // All-zeros matrix
        let z = Matrix::new(4, 3);
        let mut qz = Matrix::new(4, 4);
        let mut rz = Matrix::new(4, 3);
        mat_qr(&mut qz, &mut rz, &z).unwrap();
        verify_qr(&qz, &rz, &z, 1e-15, 1e-15);
    }

    #[test]
    fn mat_qr_large_and_small_scales_work() {
        #[rustfmt::skip]
        let base = Matrix::from(&[
            [ 3.0, -1.0,  2.0],
            [ 4.0,  2.0, -1.0],
            [ 0.0,  5.0,  3.0],
            [-2.0,  1.0,  4.0],
        ]);
        let (m, n) = base.dims();

        // Large scale (~1e150): naive sum-of-squares would overflow f64
        let scale_hi = 1e150;
        let mut a_hi = base.clone();
        mat_scale(&mut a_hi, scale_hi);
        let mut q_hi = Matrix::new(m, m);
        let mut r_hi = Matrix::new(m, n);
        mat_qr(&mut q_hi, &mut r_hi, &a_hi).unwrap();
        verify_qr(&q_hi, &r_hi, &a_hi, 1e-14, 1e-13 * scale_hi);

        // Small scale (~1e-150): naive sum-of-squares would underflow to zero
        let scale_small = 1e-150;
        let mut a_small = base.clone();
        mat_scale(&mut a_small, scale_small);
        let mut q_small = Matrix::new(m, m);
        let mut r_small = Matrix::new(m, n);
        mat_qr(&mut q_small, &mut r_small, &a_small).unwrap();
        verify_qr(&q_small, &r_small, &a_small, 1e-14, 1e-13 * scale_small);

        // Tiny scale (~1e-300): below SAFMIN, exercises the rescaling branch
        let scale_lo = 1e-300;
        let mut a_lo = base.clone();
        mat_scale(&mut a_lo, scale_lo);
        let mut q_lo = Matrix::new(m, m);
        let mut r_lo = Matrix::new(m, n);
        mat_qr(&mut q_lo, &mut r_lo, &a_lo).unwrap();
        let mut r_rescaled = r_lo.clone();
        mat_scale(&mut r_rescaled, 1.0 / scale_lo);
        verify_qr(&q_lo, &r_rescaled, &base, 1e-14, 1e-13);

        // Extreme near-MAX scale (~1e308): `beta` is finite (~1.414e308) while `beta - alpha`
        // would overflow f64::MAX without power-of-two rescaling
        let a_max = Matrix::from(&[[1.0e308, 0.0], [1.0e308, 1.0]]);
        let mut q_max = Matrix::new(2, 2);
        let mut r_max = Matrix::new(2, 2);
        mat_qr(&mut q_max, &mut r_max, &a_max).unwrap();
        assert!(q_max.as_data().iter().all(|v| v.is_finite()));
        assert!(r_max.as_data().iter().all(|v| v.is_finite()));
        verify_qr(&q_max, &r_max, &a_max, 1e-14, 1e-13 * 1.0e308);

        // Leading negative zero (`-0.0`) and deep subnormal column
        let a_neg0 = Matrix::from(&[[-0.0, 1.0], [3.0, 2.0], [4.0, -1.0]]);
        let mut q_neg0 = Matrix::new(3, 3);
        let mut r_neg0 = Matrix::new(3, 2);
        mat_qr(&mut q_neg0, &mut r_neg0, &a_neg0).unwrap();
        verify_qr(&q_neg0, &r_neg0, &a_neg0, 1e-14, 1e-14);

        let tiny = f64::from_bits(1); // ~4.94e-324 (smallest positive subnormal)
        let a_sub = Matrix::from(&[[0.0], [tiny]]);
        let mut q_sub = Matrix::new(2, 2);
        let mut r_sub = Matrix::new(2, 1);
        mat_qr(&mut q_sub, &mut r_sub, &a_sub).unwrap();
        assert!(q_sub.as_data().iter().all(|v| v.is_finite()));
        assert!(r_sub.as_data().iter().all(|v| v.is_finite()));
        assert!((r_sub.get(0, 0).abs() - tiny).abs() <= tiny);

        // Normal diagonal with a subnormal tail (must not overflow `dnrm2` scaling)
        let a_mix = Matrix::from(&[[1.0, 0.0], [tiny, 1.0]]);
        let mut q_mix = Matrix::new(2, 2);
        let mut r_mix = Matrix::new(2, 2);
        mat_qr(&mut q_mix, &mut r_mix, &a_mix).unwrap();
        assert!(q_mix.as_data().iter().all(|v| v.is_finite()));
        assert!(r_mix.as_data().iter().all(|v| v.is_finite()));
        let mut qr_mix = Matrix::new(2, 2);
        mat_mat_mul(&mut qr_mix, 1.0, &q_mix, &r_mix, 0.0).unwrap();
        let mut diff_mix = Matrix::new(2, 2);
        mat_add(&mut diff_mix, 1.0, &qr_mix, -1.0, &a_mix).unwrap();
        assert!(mat_norm(&diff_mix, Norm::Max) <= 1e-14);
    }
}
