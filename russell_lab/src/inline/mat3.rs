use crate::math::{cosc2, sinc};
use crate::{StrError, small_mat_eigen_sym_jacobi};

/// Multiplies two 3×3 matrices: `C = A ⋅ B`
///
/// # Examples
///
/// ```
/// use russell_lab::inline::mat3_mul;
///
/// let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// let a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
/// assert_eq!(mat3_mul(&a, &eye), a);
/// ```
#[inline]
pub fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Multiplies `C = A ⋅ Bᵀ` for two 3×3 matrices
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{mat3_mul, mat3_mul_bt, mat3_transpose};
///
/// let a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
/// let b = [[2.0, -1.0, 0.5], [0.0, 3.0, -2.0], [1.0, 1.0, 4.0]];
/// assert_eq!(mat3_mul_bt(&a, &b), mat3_mul(&a, &mat3_transpose(&b)));
/// ```
#[inline]
pub fn mat3_mul_bt(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[j][0] + a[i][1] * b[j][1] + a[i][2] * b[j][2];
        }
    }
    c
}

/// Multiplies `C = Aᵀ ⋅ B` for two 3×3 matrices
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{mat3_mul, mat3_mul_at, mat3_transpose};
///
/// let a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
/// let b = [[2.0, -1.0, 0.5], [0.0, 3.0, -2.0], [1.0, 1.0, 4.0]];
/// assert_eq!(mat3_mul_at(&a, &b), mat3_mul(&mat3_transpose(&a), &b));
/// ```
#[inline]
pub fn mat3_mul_at(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j];
        }
    }
    c
}

/// Computes the transpose `Aᵀ` of a 3×3 matrix
///
/// # Examples
///
/// ```
/// use russell_lab::inline::mat3_transpose;
///
/// let a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
/// assert_eq!(mat3_transpose(&a), [[1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]]);
/// ```
#[inline]
pub fn mat3_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]
}

/// Computes the matrix-vector product `A ⋅ v` for a 3×3 matrix and a 3D vector
///
/// # Examples
///
/// ```
/// use russell_lab::inline::mat3_vec_mul;
///
/// let a = [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]];
/// assert_eq!(mat3_vec_mul(&a, [1.0, 2.0, 3.0]), [14.0, 23.0, 18.0]);
/// ```
#[inline]
pub fn mat3_vec_mul(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Computes the transpose-matrix-vector product `Aᵀ ⋅ v` for a 3×3 matrix and a 3D vector
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{mat3_t_vec_mul, mat3_transpose, mat3_vec_mul};
///
/// let a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
/// let v = [1.0, -2.0, 3.0];
/// assert_eq!(mat3_t_vec_mul(&a, v), mat3_vec_mul(&mat3_transpose(&a), v));
/// ```
#[inline]
pub fn mat3_t_vec_mul(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[1][0] * v[1] + a[2][0] * v[2],
        a[0][1] * v[0] + a[1][1] * v[1] + a[2][1] * v[2],
        a[0][2] * v[0] + a[1][2] * v[1] + a[2][2] * v[2],
    ]
}

/// Computes the determinant of a 3×3 matrix
///
/// # Examples
///
/// ```
/// use russell_lab::inline::mat3_det;
///
/// let a = [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [1.0, 0.0, 6.0]];
/// assert_eq!(mat3_det(&a), 22.0);
/// ```
#[inline]
pub fn mat3_det(a: &[[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Computes the cofactor matrix `cof(A)` of a 3×3 matrix (`A ⋅ cof(A)ᵀ = det(A) ⋅ I`)
///
/// # Examples
///
/// ```
/// use russell_lab::inline::{mat3_cofactor, mat3_det, mat3_mul_bt};
///
/// let a = [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [1.0, 0.0, 6.0]];
/// let prod = mat3_mul_bt(&a, &mat3_cofactor(&a));
/// assert_eq!(prod[0][0], mat3_det(&a));
/// assert_eq!(prod[0][1], 0.0);
/// ```
#[inline]
pub fn mat3_cofactor(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [
            a[1][1] * a[2][2] - a[1][2] * a[2][1],
            -(a[1][0] * a[2][2] - a[1][2] * a[2][0]),
            a[1][0] * a[2][1] - a[1][1] * a[2][0],
        ],
        [
            -(a[0][1] * a[2][2] - a[0][2] * a[2][1]),
            a[0][0] * a[2][2] - a[0][2] * a[2][0],
            -(a[0][0] * a[2][1] - a[0][1] * a[2][0]),
        ],
        [
            a[0][1] * a[1][2] - a[0][2] * a[1][1],
            -(a[0][0] * a[1][2] - a[0][2] * a[1][0]),
            a[0][0] * a[1][1] - a[0][1] * a[1][0],
        ],
    ]
}

/// Computes the analytical inverse `A⁻¹ = cof(A)ᵀ / det(A)` of a 3×3 matrix
///
/// # Errors
///
/// Returns an error if `det(A)` is non-finite or `|det(A)| <= 1e-15`.
///
/// # Examples
///
/// ```
/// use russell_lab::StrError;
/// use russell_lab::inline::{mat3_inv, mat3_mul};
///
/// fn main() -> Result<(), StrError> {
///     let a = [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [1.0, 0.0, 6.0]];
///     let ai = mat3_inv(&a)?;
///     let eye = mat3_mul(&a, &ai);
///     for i in 0..3 {
///         for j in 0..3 {
///             let target = if i == j { 1.0 } else { 0.0 };
///             assert!((eye[i][j] - target).abs() < 1e-14);
///         }
///     }
///     Ok(())
/// }
/// ```
#[inline]
pub fn mat3_inv(a: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], StrError> {
    let det = mat3_det(a);
    if !det.is_finite() || det.abs() <= 1.0e-15 {
        return Err("singular or non-finite 3x3 matrix");
    }
    let cof = mat3_cofactor(a);
    let idet = 1.0 / det;
    Ok([
        [cof[0][0] * idet, cof[1][0] * idet, cof[2][0] * idet],
        [cof[0][1] * idet, cof[1][1] * idet, cof[2][1] * idet],
        [cof[0][2] * idet, cof[1][2] * idet, cof[2][2] * idet],
    ])
}

/// Computes the ascending eigendecomposition of a symmetric 3×3 matrix on the stack
///
/// The input is defensively symmetrized (`a_sym = 0.5 * (a + aᵀ)`) and decomposed via
/// [`crate::small_mat_eigen_sym_jacobi`].
///
/// Returns `(evals, evecs)` where:
/// * `evals` is sorted ascending (`evals[0] <= evals[1] <= evals[2]`);
/// * `evecs` stores right-handed orthonormal unit eigenvectors as **columns** (`evecs[i][k]` is
///   component `i` of eigenvector `k`), satisfying `A = V ⋅ Λ ⋅ Vᵀ`, `Vᵀ V = I`, and `det(V) = +1`.
///
/// # Errors
///
/// Returns an error if `a` contains non-finite entries or Jacobi fails to converge.
///
/// # Examples
///
/// ```
/// use russell_lab::{StrError, approx_eq};
/// use russell_lab::inline::{mat3_det, mat3_sym_eigen};
///
/// fn main() -> Result<(), StrError> {
///     let a = [[2.0, 0.0, 0.0], [0.0, 3.0, 4.0], [0.0, 4.0, 9.0]];
///     let (evals, v) = mat3_sym_eigen(&a)?;
///     approx_eq(evals[0], 1.0, 1e-14);
///     approx_eq(evals[1], 2.0, 1e-14);
///     approx_eq(evals[2], 11.0, 1e-14);
///     approx_eq(mat3_det(&v), 1.0, 1e-14);
///     Ok(())
/// }
/// ```
pub fn mat3_sym_eigen(a: &[[f64; 3]; 3]) -> Result<([f64; 3], [[f64; 3]; 3]), StrError> {
    let mut work = [
        [a[0][0], 0.5 * (a[0][1] + a[1][0]), 0.5 * (a[0][2] + a[2][0])],
        [0.0, a[1][1], 0.5 * (a[1][2] + a[2][1])],
        [0.0, 0.0, a[2][2]],
    ];
    let mut raw_evals = [0.0; 3];
    let mut raw_v = [[0.0; 3]; 3];
    small_mat_eigen_sym_jacobi(&mut raw_evals, &mut raw_v, &mut work)?;

    let mut order = [0usize, 1, 2];
    if raw_evals[order[0]] > raw_evals[order[1]] {
        order.swap(0, 1);
    }
    if raw_evals[order[1]] > raw_evals[order[2]] {
        order.swap(1, 2);
    }
    if raw_evals[order[0]] > raw_evals[order[1]] {
        order.swap(0, 1);
    }

    let evals = [raw_evals[order[0]], raw_evals[order[1]], raw_evals[order[2]]];
    let mut v = [[0.0; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            v[i][k] = raw_v[i][order[k]];
        }
    }
    if mat3_det(&v) < 0.0 {
        for row in &mut v {
            row[2] = -row[2];
        }
    }
    Ok((evals, v))
}

/// Evaluates the exact orthogonal Rodrigues matrix exponential `Q = exp(Δt ⋅ W) ∈ SO(3)`
///
/// Extracts the skew-symmetric entries `a01 = dt * ww[0][1]`, `a12 = dt * ww[1][2]`,
/// `a02 = dt * ww[0][2]` (upper triangle of `Δt ⋅ W`) and evaluates:
///
/// ```text
/// Q = I + sinc(θ) ⋅ A + cosc2(θ) ⋅ A²,   θ = √(a01² + a12² + a02²)
/// ```
///
/// Uses [`crate::math::sinc`] and the cancellation-free half-angle [`crate::math::cosc2`],
/// maintaining orthogonality `Qᵀ Q = I` and `det(Q) = +1` to machine precision across all angles.
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::inline::{mat3_det, mat3_exp_skew, mat3_mul_at, skew3};
///
/// let w = skew3([0.3, -0.5, 0.8]);
/// let q = mat3_exp_skew(&w, 0.25);
/// let qtq = mat3_mul_at(&q, &q);
/// approx_eq(mat3_det(&q), 1.0, 1e-14);
/// approx_eq(qtq[0][0], 1.0, 1e-14);
/// approx_eq(qtq[0][1], 0.0, 1e-14);
/// ```
#[inline]
pub fn mat3_exp_skew(ww: &[[f64; 3]; 3], dt: f64) -> [[f64; 3]; 3] {
    let a01 = dt * ww[0][1];
    let a12 = dt * ww[1][2];
    let a02 = dt * ww[0][2];
    let theta = (a01 * a01 + a12 * a12 + a02 * a02).sqrt();
    let c1 = sinc(theta);
    let c2 = cosc2(theta);
    let a = [[0.0, a01, a02], [-a01, 0.0, a12], [-a02, -a12, 0.0]];
    let a2 = mat3_mul(&a, &a);
    let mut qq = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let eye = if i == j { 1.0 } else { 0.0 };
            qq[i][j] = eye + c1 * a[i][j] + c2 * a2[i][j];
        }
    }
    qq
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approx_eq;
    use crate::inline::skew3;

    #[test]
    fn mat3_algebra_and_inverse_work() {
        let a = [[1.5, -2.0, 0.5], [0.25, 3.0, -1.25], [-0.75, 1.0, 2.5]];
        let b = [[2.0, 0.5, -1.0], [1.0, -1.5, 0.75], [0.5, 2.0, 3.0]];
        let v = [1.0, -2.0, 3.0];

        approx_eq(mat3_det(&mat3_mul(&a, &b)), mat3_det(&a) * mat3_det(&b), 1e-13);
        approx_eq(mat3_det(&mat3_transpose(&a)), mat3_det(&a), 1e-14);
        assert_eq!(mat3_mul_bt(&a, &b), mat3_mul(&a, &mat3_transpose(&b)));
        assert_eq!(mat3_mul_at(&a, &b), mat3_mul(&mat3_transpose(&a), &b));
        assert_eq!(mat3_t_vec_mul(&a, v), mat3_vec_mul(&mat3_transpose(&a), v));

        let cof = mat3_cofactor(&a);
        let prod = mat3_mul_bt(&a, &cof);
        let d = mat3_det(&a);
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { d } else { 0.0 };
                approx_eq(prod[i][j], target, 1e-13);
            }
        }

        let ai = mat3_inv(&a).unwrap();
        let eye = mat3_mul(&a, &ai);
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                approx_eq(eye[i][j], target, 1e-14);
            }
        }

        assert!(mat3_inv(&[[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 2.0]]).is_err());
        assert!(mat3_inv(&[[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
        assert!(mat3_inv(&[[f64::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
    }

    #[test]
    fn mat3_det_and_inv_match_finite_differences() {
        let a = [[2.1, -0.4, 0.7], [0.3, 1.8, -0.5], [-0.6, 0.9, 2.4]];
        let cof = mat3_cofactor(&a);
        let ai = mat3_inv(&a).unwrap();
        let h = 1e-6;
        for i in 0..3 {
            for j in 0..3 {
                let mut ap = a;
                let mut am = a;
                ap[i][j] += h;
                am[i][j] -= h;
                let fd_det = (mat3_det(&ap) - mat3_det(&am)) / (2.0 * h);
                approx_eq(cof[i][j], fd_det, 1e-8);

                let aip = mat3_inv(&ap).unwrap();
                let aim = mat3_inv(&am).unwrap();
                for r in 0..3 {
                    for s in 0..3 {
                        let fd_inv = (aip[r][s] - aim[r][s]) / (2.0 * h);
                        approx_eq(-ai[r][i] * ai[j][s], fd_inv, 1e-8);
                    }
                }
            }
        }
    }

    #[test]
    fn mat3_sym_eigen_handles_distinct_coalescent_rotated_and_non_finite() {
        let q = mat3_exp_skew(&skew3([0.4, -0.7, 0.5]), 1.0);
        let spectra = [
            [-3.0, 1.5, 8.0], // distinct
            [2.0, 2.0, 9.0],  // 2-fold coalescent
            [4.0, 4.0, 4.0],  // 3-fold isotropic
            [0.0, 0.0, 0.0],  // zero
            [1e-6, 1.0, 1e6], // wide spread
        ];
        for &sp in &spectra {
            let diag = [[sp[0], 0.0, 0.0], [0.0, sp[1], 0.0], [0.0, 0.0, sp[2]]];
            let a = mat3_mul_bt(&mat3_mul(&q, &diag), &q);
            let (evals, v) = mat3_sym_eigen(&a).unwrap();
            assert!(evals[0] <= evals[1] && evals[1] <= evals[2]);
            let scale = sp[0].abs().max(sp[1].abs()).max(sp[2].abs()).max(1.0);
            for k in 0..3 {
                assert!((evals[k] - sp[k]).abs() <= 1e-12 * scale);
            }
            approx_eq(mat3_det(&v), 1.0, 1e-14);
            let vtv = mat3_mul_at(&v, &v);
            for i in 0..3 {
                for j in 0..3 {
                    approx_eq(vtv[i][j], if i == j { 1.0 } else { 0.0 }, 1e-13);
                }
            }
            // Reconstruct A = V Λ V^T
            let mut vl = [[0.0; 3]; 3];
            for i in 0..3 {
                for k in 0..3 {
                    vl[i][k] = v[i][k] * evals[k];
                }
            }
            let rec = mat3_mul_bt(&vl, &v);
            for i in 0..3 {
                for j in 0..3 {
                    assert!((rec[i][j] - a[i][j]).abs() <= 1e-12 * scale);
                }
            }
        }

        // Reflection permutation test: unsorted diag [3, 1, 2] triggers swaps and sign check
        let a_unsorted = [[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let (evals, v) = mat3_sym_eigen(&a_unsorted).unwrap();
        assert_eq!(evals, [1.0, 2.0, 3.0]);
        approx_eq(mat3_det(&v), 1.0, 1e-15);

        let a_rev = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let (evals_r, v_r) = mat3_sym_eigen(&a_rev).unwrap();
        assert_eq!(evals_r, [1.0, 2.0, 3.0]);
        approx_eq(mat3_det(&v_r), 1.0, 1e-15);

        assert!(mat3_sym_eigen(&[[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]).is_err());
    }

    #[test]
    fn mat3_exp_skew_is_orthogonal_across_18_orders_and_matches_fd() {
        let axis = [0.3, -0.5, 0.8];
        let w = skew3(axis);
        for &dt in &[0.0, 1e-16, 1e-10, 1e-6, 1e-4, 1e-2, 1.0, std::f64::consts::PI, 100.0] {
            let q = mat3_exp_skew(&w, dt);
            approx_eq(mat3_det(&q), 1.0, 1e-14);
            let qtq = mat3_mul_at(&q, &q);
            for i in 0..3 {
                for j in 0..3 {
                    approx_eq(qtq[i][j], if i == j { 1.0 } else { 0.0 }, 1e-14);
                }
            }
            // Rotation axis invariance: Q * axis == axis
            let qa = mat3_vec_mul(&q, axis);
            for i in 0..3 {
                approx_eq(qa[i], axis[i], 1e-13);
            }
            // Inverse: Q(-dt) == Q(dt)^T
            let q_inv = mat3_exp_skew(&w, -dt);
            let qt = mat3_transpose(&q);
            for i in 0..3 {
                for j in 0..3 {
                    approx_eq(q_inv[i][j], qt[i][j], 1e-14);
                }
            }
        }

        // Exact derivative: d(exp(t W))/dt = W exp(t W)
        let t = 0.7;
        let h = 1e-5;
        let qp = mat3_exp_skew(&w, t + h);
        let qm = mat3_exp_skew(&w, t - h);
        let dq_exact = mat3_mul(&w, &mat3_exp_skew(&w, t));
        for i in 0..3 {
            for j in 0..3 {
                let fd = (qp[i][j] - qm[i][j]) / (2.0 * h);
                approx_eq(dq_exact[i][j], fd, 1e-9);
            }
        }
    }
}
