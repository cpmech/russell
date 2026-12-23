use crate::{SQRT_2, Tensor2};
use russell_lab::inline::{mat3_mul, mat3_mul_bt};
use std::f64::consts::FRAC_1_SQRT_2;

/// Lookup table mapping Cartesian index pair `(i, j)` to 3D Kelvin-Mandel `(index, weight)`
const KM6_TABLE: [[(usize, f64); 3]; 3] = [
    [(0, 1.0), (3, FRAC_1_SQRT_2), (5, FRAC_1_SQRT_2)],
    [(3, FRAC_1_SQRT_2), (1, 1.0), (4, FRAC_1_SQRT_2)],
    [(5, FRAC_1_SQRT_2), (4, FRAC_1_SQRT_2), (2, 1.0)],
];

/// Lookup table mapping Cartesian index pair `(i, j)` to 2D generalized-plane Kelvin-Mandel `(index, weight)`
const KM4_TABLE: [[Option<(usize, f64)>; 3]; 3] = [
    [Some((0, 1.0)), Some((3, FRAC_1_SQRT_2)), None],
    [Some((3, FRAC_1_SQRT_2)), Some((1, 1.0)), None],
    [None, None, Some((2, 1.0))],
];

/// Returns the Kelvin-Mandel scale factor for component index `k`
///
/// Diagonal entries (`k < 3`) carry unit weight (`1.0`); off-diagonal shear entries (`k >= 3`)
/// carry `√2` so that the Kelvin-Mandel vector inner product matches the Frobenius inner product.
///
/// # Examples
///
/// ```
/// use russell_tensor::{SQRT_2, mandel_scale};
///
/// assert_eq!(mandel_scale(0), 1.0);
/// assert_eq!(mandel_scale(2), 1.0);
/// assert_eq!(mandel_scale(3), SQRT_2);
/// assert_eq!(mandel_scale(5), SQRT_2);
/// ```
#[inline]
pub const fn mandel_scale(k: usize) -> f64 {
    if k < 3 { 1.0 } else { SQRT_2 }
}

/// Maps symmetric Cartesian pair `(i, j)` to 3D Kelvin-Mandel index `0..6` and weight (`1` or `1/√2`)
///
/// For a symmetric second-order tensor stored in Kelvin-Mandel notation `t_m`, the standard
/// Cartesian component is `T_ij = w * t_m`, and for a minor-symmetric fourth-order tensor
/// `D_mn`, the Cartesian component is `C_ijkl = w_ij * w_kl * D_mn`.
///
/// # Panics
///
/// Panics if `i >= 3` or `j >= 3`.
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_tensor::{SQRT_2, km6_idx_weight};
///
/// assert_eq!(km6_idx_weight(0, 0), (0, 1.0));
/// let (idx, w) = km6_idx_weight(1, 2);
/// assert_eq!(idx, 4);
/// approx_eq(w, 1.0 / SQRT_2, 1e-15);
/// assert_eq!(km6_idx_weight(2, 1), km6_idx_weight(1, 2));
/// ```
#[inline]
pub const fn km6_idx_weight(i: usize, j: usize) -> (usize, f64) {
    KM6_TABLE[i][j]
}

/// Maps Cartesian pair `(i, j)` to 2D generalized-plane Kelvin-Mandel index `0..4` and weight
///
/// Returns `Some((idx, w))` for the four in-plane/out-of-plane-normal pairs
/// `{(0,0), (1,1), (2,2), (0,1), (1,0)}` and `None` for out-of-plane shear pairs or out-of-range
/// indices.
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_tensor::{SQRT_2, km4_idx_weight};
///
/// assert_eq!(km4_idx_weight(2, 2), Some((2, 1.0)));
/// let (idx, w) = km4_idx_weight(0, 1).unwrap();
/// assert_eq!(idx, 3);
/// approx_eq(w, 1.0 / SQRT_2, 1e-15);
/// assert_eq!(km4_idx_weight(1, 2), None);
/// ```
#[inline]
pub const fn km4_idx_weight(i: usize, j: usize) -> Option<(usize, f64)> {
    if i < 3 && j < 3 { KM4_TABLE[i][j] } else { None }
}

/// Reconstructs a symmetric second-order tensor from spectral values and rank-one eigenprojectors
///
/// ```text
///        2
/// T  =   Σ  vals[k] · projs[k]
///       k=0
/// ```
///
/// # Examples
///
/// ```
/// use russell_tensor::{Tensor2, eigen_projectors, t2_approx_eq, t2_reconstruct_sym, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let a = Tensor2::<6>::from_std_matrix(&[
///         [3.0, 1.0, -0.5],
///         [1.0, 2.0, 0.75],
///         [-0.5, 0.75, 4.0],
///     ])?;
///     let mut eigs = [0.0; 3];
///     let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
///     eigen_projectors(&mut eigs, &mut projs, &a)?;
///     let rec = t2_reconstruct_sym(&eigs, &projs);
///     t2_approx_eq(&rec, &a, 1e-14);
///     Ok(())
/// }
/// ```
#[inline]
pub fn t2_reconstruct_sym<const N: usize>(vals: &[f64; 3], projs: &[Tensor2<N>; 3]) -> Tensor2<N> {
    let mut out = Tensor2::<N>::new();
    for m in 0..N {
        out.set(m, vals[0] * projs[0].get(m) + vals[1] * projs[1].get(m) + vals[2] * projs[2].get(m));
    }
    out
}

/// Rotates a symmetric 3D second-order tensor by an orthogonal matrix: `T' = Q ⋅ T ⋅ Qᵀ`
///
/// Performs the congruence transformation purely on the stack using `Tensor2::as_std_matrix_array`,
/// `russell_lab::inline::{mat3_mul, mat3_mul_bt}`, and `Tensor2::<6>::from_std_sym_array`.
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::inline::mat3_exp_skew;
/// use russell_tensor::{Tensor2, t2_rotate_sym, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let t = Tensor2::<6>::from_std_matrix(&[
///         [2.0, 0.5, -0.3],
///         [0.5, -1.0, 0.8],
///         [-0.3, 0.8, 3.0],
///     ])?;
///     let q = mat3_exp_skew(&[[0.0, -0.4, 0.2], [0.4, 0.0, -0.3], [-0.2, 0.3, 0.0]], 1.0);
///     let tr = t2_rotate_sym(&t, &q);
///     approx_eq(tr.invariant_ii1(), t.invariant_ii1(), 1e-14);
///     approx_eq(tr.invariant_ii2(), t.invariant_ii2(), 1e-14);
///     approx_eq(tr.invariant_ii3(), t.invariant_ii3(), 1e-13);
///     Ok(())
/// }
/// ```
#[inline]
pub fn t2_rotate_sym(t: &Tensor2<6>, q: &[[f64; 3]; 3]) -> Tensor2<6> {
    let m = t.as_std_matrix_array();
    let qm = mat3_mul(q, &m);
    Tensor2::<6>::from_std_sym_array(&mat3_mul_bt(&qm, q))
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Tensor2, eigen_projectors, t2_approx_eq};
    use russell_lab::approx_eq;
    use russell_lab::inline::{mat3_exp_skew, mat3_transpose};

    #[test]
    fn mandel_scale_and_index_weight_tables_are_isometric() {
        for k in 0..3 {
            assert_eq!(mandel_scale(k), 1.0);
        }
        for k in 3..9 {
            assert_eq!(mandel_scale(k), SQRT_2);
        }

        let t6 = Tensor2::<6>::from_std_matrix(&[[1.5, -0.4, 0.7], [-0.4, -2.2, 1.1], [0.7, 1.1, 3.3]]).unwrap();
        let mut frob_sq_cart = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let (m, w) = km6_idx_weight(i, j);
                let tij = w * t6.get(m);
                approx_eq(tij, t6.get_std(i, j), 1e-15);
                frob_sq_cart += tij * tij;
            }
        }
        let frob_sq_km: f64 = (0..6).map(|m| t6.get(m) * t6.get(m)).sum();
        approx_eq(frob_sq_cart, frob_sq_km, 1e-14);

        let t4 = Tensor2::<4>::from_std_matrix(&[[1.5, -0.4, 0.0], [-0.4, -2.2, 0.0], [0.0, 0.0, 3.3]]).unwrap();
        let mut frob_sq_cart_4 = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                match km4_idx_weight(i, j) {
                    Some((m, w)) => {
                        let tij = w * t4.get(m);
                        approx_eq(tij, t4.get_std(i, j), 1e-15);
                        frob_sq_cart_4 += tij * tij;
                    }
                    None => {
                        assert_eq!(t4.get_std(i, j), 0.0);
                    }
                }
            }
        }
        let frob_sq_km_4: f64 = (0..4).map(|m| t4.get(m) * t4.get(m)).sum();
        approx_eq(frob_sq_cart_4, frob_sq_km_4, 1e-14);
        assert_eq!(km4_idx_weight(3, 0), None);
        assert_eq!(km4_idx_weight(0, 3), None);
    }

    #[test]
    fn t2_reconstruct_sym_and_rotate_sym_preserve_invariants() {
        // 3D reconstruction (N = 6)
        let a6 = Tensor2::<6>::from_std_matrix(&[[2.5, -1.2, 0.6], [-1.2, 0.4, 1.7], [0.6, 1.7, -3.1]]).unwrap();
        let mut eigs = [0.0; 3];
        let mut projs6 = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
        eigen_projectors(&mut eigs, &mut projs6, &a6).unwrap();
        let rec6 = t2_reconstruct_sym(&eigs, &projs6);
        t2_approx_eq(&rec6, &a6, 1e-14);

        // Generalized-plane reconstruction (N = 4)
        let a4 = Tensor2::<4>::from_std_matrix(&[[2.5, -1.2, 0.0], [-1.2, 0.4, 0.0], [0.0, 0.0, -3.1]]).unwrap();
        let mut eigs4 = [0.0; 3];
        let mut projs4 = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];
        eigen_projectors(&mut eigs4, &mut projs4, &a4).unwrap();
        let rec4 = t2_reconstruct_sym(&eigs4, &projs4);
        t2_approx_eq(&rec4, &a4, 1e-14);

        // Rotation preserves invariants and round-trips via Q^T
        let q = mat3_exp_skew(&[[0.0, -0.7, 0.4], [0.7, 0.0, -0.5], [-0.4, 0.5, 0.0]], 1.0);
        let rot = t2_rotate_sym(&a6, &q);
        approx_eq(rot.invariant_ii1(), a6.invariant_ii1(), 1e-14);
        approx_eq(rot.invariant_ii2(), a6.invariant_ii2(), 1e-13);
        approx_eq(rot.invariant_ii3(), a6.invariant_ii3(), 1e-13);
        approx_eq(rot.norm(), a6.norm(), 1e-14);

        let qt = mat3_transpose(&q);
        let back = t2_rotate_sym(&rot, &qt);
        t2_approx_eq(&back, &a6, 1e-14);
    }
}
