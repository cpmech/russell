use crate::StrError;

/// Computes the determinant of a 2×2 matrix
///
/// # Examples
///
/// ```
/// use russell_lab::inline::mat2_det;
///
/// assert_eq!(mat2_det(&[[3.0, 2.0], [1.0, 4.0]]), 10.0);
/// ```
#[inline]
pub fn mat2_det(a: &[[f64; 2]; 2]) -> f64 {
    a[0][0] * a[1][1] - a[0][1] * a[1][0]
}

/// Computes the cofactor matrix `cof(a)` of a 2×2 matrix (`a ⋅ cof(a)ᵀ = det(a) ⋅ I`)
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{mat2_cofactor, mat2_det, mat2_mul_bt};
///
/// let a = [[3.0, 2.0], [1.0, 4.0]];
/// let prod = mat2_mul_bt(&a, &mat2_cofactor(&a));
/// assert_eq!(prod, [[mat2_det(&a), 0.0], [0.0, mat2_det(&a)]]);
/// ```
#[inline]
pub fn mat2_cofactor(a: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [[a[1][1], -a[1][0]], [-a[0][1], a[0][0]]]
}

/// Computes the analytical inverse of a 2×2 matrix
///
/// # Errors
///
/// Returns an error if `det(a)` is non-finite or `|det(a)| <= 1e-15`.
///
/// # Examples
///
/// ```
/// use russell_lab::StrError;
/// use russell_lab::inline::{mat2_inv, mat2_mul};
///
/// fn main() -> Result<(), StrError> {
///     let a = [[4.0, 7.0], [2.0, 6.0]];
///     let ai = mat2_inv(&a)?;
///     let eye = mat2_mul(&a, &ai);
///     assert!((eye[0][0] - 1.0).abs() < 1e-14);
///     assert!((eye[1][1] - 1.0).abs() < 1e-14);
///     Ok(())
/// }
/// ```
#[inline]
pub fn mat2_inv(a: &[[f64; 2]; 2]) -> Result<[[f64; 2]; 2], StrError> {
    let det = mat2_det(a);
    if !det.is_finite() || det.abs() <= 1.0e-15 {
        return Err("singular or non-finite 2x2 matrix");
    }
    let idet = 1.0 / det;
    Ok([[a[1][1] * idet, -a[0][1] * idet], [-a[1][0] * idet, a[0][0] * idet]])
}

/// Computes the transpose `aᵀ` of a 2×2 matrix
///
/// # Examples
///
/// ```
/// use russell_lab::inline::mat2_transpose;
///
/// assert_eq!(mat2_transpose(&[[1.0, 2.0], [3.0, 4.0]]), [[1.0, 3.0], [2.0, 4.0]]);
/// ```
#[inline]
pub fn mat2_transpose(a: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

/// Multiplies two 2×2 matrices: `C = A ⋅ B`
///
/// # Examples
///
/// ```
/// use russell_lab::inline::mat2_mul;
///
/// let c = mat2_mul(&[[1.0, 2.0], [3.0, 4.0]], &[[2.0, 0.0], [1.0, 2.0]]);
/// assert_eq!(c, [[4.0, 4.0], [10.0, 8.0]]);
/// ```
#[inline]
pub fn mat2_mul(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

/// Multiplies `C = A ⋅ Bᵀ` for two 2×2 matrices
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{mat2_mul, mat2_mul_bt, mat2_transpose};
///
/// let a = [[1.0, 2.0], [3.0, 4.0]];
/// let b = [[2.0, 5.0], [1.0, 3.0]];
/// assert_eq!(mat2_mul_bt(&a, &b), mat2_mul(&a, &mat2_transpose(&b)));
/// ```
#[inline]
pub fn mat2_mul_bt(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[0][1], a[0][0] * b[1][0] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[0][1], a[1][0] * b[1][0] + a[1][1] * b[1][1]],
    ]
}

/// Multiplies `C = Aᵀ ⋅ B` for two 2×2 matrices
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{mat2_mul, mat2_mul_at, mat2_transpose};
///
/// let a = [[1.0, 2.0], [3.0, 4.0]];
/// let b = [[2.0, 5.0], [1.0, 3.0]];
/// assert_eq!(mat2_mul_at(&a, &b), mat2_mul(&mat2_transpose(&a), &b));
/// ```
#[inline]
pub fn mat2_mul_at(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[1][0] * b[1][0], a[0][0] * b[0][1] + a[1][0] * b[1][1]],
        [a[0][1] * b[0][0] + a[1][1] * b[1][0], a[0][1] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

/// Computes the closed-form ascending eigendecomposition of a symmetric 2×2 matrix
///
/// The input is defensively symmetrized (`s01 = 0.5 * (m[0][1] + m[1][0])`).
///
/// Returns `(evals, evecs)` where:
/// * `evals = [lambda_min, lambda_max]` satisfies `evals[0] <= evals[1]`;
/// * `evecs` stores orthonormal right-handed unit eigenvectors as **columns** (`evecs[i][k]` is
///   component `i` of eigenvector `k`), satisfying `M = V ⋅ Λ ⋅ Vᵀ`, `Vᵀ V = I`, and `det(V) = +1`.
///
/// Uses `f64::hypot` for overflow/underflow safety and cancellation-free branch selection.
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::inline::{mat2_det, mat2_sym_eigen};
///
/// let m = [[3.0, 1.0], [1.0, 3.0]];
/// let (evals, v) = mat2_sym_eigen(&m);
/// approx_eq(evals[0], 2.0, 1e-15);
/// approx_eq(evals[1], 4.0, 1e-15);
/// approx_eq(mat2_det(&v), 1.0, 1e-15);
/// ```
#[inline]
pub fn mat2_sym_eigen(m: &[[f64; 2]; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
    let s00 = m[0][0];
    let s11 = m[1][1];
    let s01 = 0.5 * (m[0][1] + m[1][0]);
    let half_tr = 0.5 * (s00 + s11);
    let half_diff = 0.5 * (s00 - s11);
    let rad = half_diff.hypot(s01);
    let lmin = half_tr - rad;
    let lmax = half_tr + rad;

    let (v0x, v0y) = if rad == 0.0 || rad <= 1.0e-30 * half_tr.abs() {
        (1.0, 0.0)
    } else if half_diff <= 0.0 {
        let dx = rad - half_diff;
        let norm = dx.hypot(s01);
        (dx / norm, -s01 / norm)
    } else {
        let dy = half_diff + rad;
        let norm = s01.hypot(dy);
        (-s01 / norm, dy / norm)
    };
    // Right-handed second column: v1 = (-v0y, v0x), so det([v0, v1]) = v0x^2 + v0y^2 = +1
    ([lmin, lmax], [[v0x, -v0y], [v0y, v0x]])
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approx_eq;

    #[test]
    fn mat2_algebra_and_inverse_work() {
        let a = [[2.5, -1.5], [0.75, 3.25]];
        let b = [[-1.0, 2.0], [4.5, -0.5]];

        approx_eq(mat2_det(&mat2_mul(&a, &b)), mat2_det(&a) * mat2_det(&b), 1e-14);
        assert_eq!(mat2_mul_bt(&a, &b), mat2_mul(&a, &mat2_transpose(&b)));
        assert_eq!(mat2_mul_at(&a, &b), mat2_mul(&mat2_transpose(&a), &b));
        assert_eq!(mat2_transpose(&mat2_mul(&a, &b)), mat2_mul(&mat2_transpose(&b), &mat2_transpose(&a)));

        let cof = mat2_cofactor(&a);
        let adj_prod = mat2_mul_bt(&a, &cof);
        let d = mat2_det(&a);
        approx_eq(adj_prod[0][0], d, 1e-14);
        approx_eq(adj_prod[0][1], 0.0, 1e-14);
        approx_eq(adj_prod[1][0], 0.0, 1e-14);
        approx_eq(adj_prod[1][1], d, 1e-14);

        let ai = mat2_inv(&a).unwrap();
        let eye = mat2_mul(&a, &ai);
        approx_eq(eye[0][0], 1.0, 1e-14);
        approx_eq(eye[0][1], 0.0, 1e-14);
        approx_eq(eye[1][0], 0.0, 1e-14);
        approx_eq(eye[1][1], 1.0, 1e-14);

        assert!(mat2_inv(&[[1.0, 2.0], [2.0, 4.0]]).is_err());
        assert!(mat2_inv(&[[0.0, 0.0], [0.0, 0.0]]).is_err());
        assert!(mat2_inv(&[[f64::NAN, 0.0], [0.0, 1.0]]).is_err());
        assert!(mat2_inv(&[[f64::INFINITY, 0.0], [0.0, 1.0]]).is_err());
    }

    #[test]
    fn mat2_det_and_inv_match_finite_differences() {
        let a = [[2.3, -0.8], [1.1, 1.9]];
        let cof = mat2_cofactor(&a);
        let ai = mat2_inv(&a).unwrap();
        let h = 1e-6;
        for i in 0..2 {
            for j in 0..2 {
                let mut ap = a;
                let mut am = a;
                ap[i][j] += h;
                am[i][j] -= h;
                // Jacobi formula: d(det A) / dA_ij = cof(A)_ij
                let fd_det = (mat2_det(&ap) - mat2_det(&am)) / (2.0 * h);
                approx_eq(cof[i][j], fd_det, 1e-9);

                // Matrix inverse sensitivity: d(A^-1)_rs / dA_ij = -(A^-1)_ri (A^-1)_js
                let aip = mat2_inv(&ap).unwrap();
                let aim = mat2_inv(&am).unwrap();
                for r in 0..2 {
                    for s in 0..2 {
                        let fd_inv = (aip[r][s] - aim[r][s]) / (2.0 * h);
                        approx_eq(-ai[r][i] * ai[j][s], fd_inv, 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn mat2_sym_eigen_covers_all_regimes() {
        let cases = [
            [[3.0, 1.0], [1.0, 3.0]],
            [[5.0, -2.0], [-2.0, 1.0]],
            [[-4.0, 0.5], [0.5, 2.0]],
            [[7.0, 0.0], [0.0, 7.0]],              // isotropic repeated
            [[1.0, 1e-14], [1e-14, 1.0 + 1e-14]],  // nearly coalescent
            [[1e150, 2e149], [2e149, -1e150]],     // huge scale (hypot safety)
            [[1e-150, 2e-151], [2e-151, -1e-150]], // tiny scale (hypot safety)
        ];
        for m in &cases {
            let (evals, v) = mat2_sym_eigen(m);
            assert!(evals[0] <= evals[1]);
            approx_eq(mat2_det(&v), 1.0, 1e-14);
            let vtv = mat2_mul_at(&v, &v);
            approx_eq(vtv[0][0], 1.0, 1e-14);
            approx_eq(vtv[0][1], 0.0, 1e-14);
            approx_eq(vtv[1][1], 1.0, 1e-14);

            // Reconstruct M = V Λ V^T
            let vl = [[v[0][0] * evals[0], v[0][1] * evals[1]], [v[1][0] * evals[0], v[1][1] * evals[1]]];
            let rec = mat2_mul_bt(&vl, &v);
            let scale = (m[0][0].abs() + m[1][1].abs() + m[0][1].abs()).max(1e-300);
            for i in 0..2 {
                for j in 0..2 {
                    assert!((rec[i][j] - m[i][j]).abs() <= 1e-13 * scale);
                }
            }
        }
    }
}
