use crate::polar_brannon::polar_rotation_brannon;
use crate::polar_classic::{polar_decomp_eigen, polar_decomp_svd};
use crate::polar_higham::{polar_quaternion_higham, polar_quaternion_raw};
use crate::{Tensor2, t2_gen_dot_gen_tra_chop, t2_gen_tra_dot_gen_chop};
use russell_lab::StrError;
use russell_lab::inline::mat3_det;

/// Specifies the polar decomposition algorithm
///
/// # References
///
/// 1. Brannon R. M. (2018) Rotation, Reflection, and Frame Changes. IOP Publishing.
///    <https://doi.org/10.1088/978-0-7503-1454-1>
/// 2. Higham N. J. and Noferini V. (2016) An algorithm to compute the polar decomposition of a
///    3×3 matrix. Numerical Algorithms, 73:349-369. <https://doi.org/10.1007/s11075-016-0098-7>
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolarAlgo {
    /// Classic: Using eigenvalues/eigenprojectors
    ///
    /// Uses [crate::eigen_projectors] (Jacobi rank-one eigenprojectors).
    Eigen,

    /// Classic: Using singular-value-decomposition (SVD)
    ///
    /// Calls LAPACK dgesvd and may not be the fastest for these 3x3 problems.
    SVD,

    /// Brannon's iterative fixed-point algorithm (3×3)
    ///
    /// * See Brannon (2018) Reference # 1
    Iterative,

    /// Higham & Noferini (2016) quaternion-based direct algorithm (3×3)
    ///
    /// * See Higham-Noferini (2016) Reference # 2
    Quaternion,
}

/// Performs the polar decomposition F = R U = V R (using the default method)
///
/// # Output
///
/// * `rr` -- (out) R: the rotation tensor
/// * `uu` -- (out) U: the right stretch tensor
/// * `vv` -- (out) V: the left stretch tensor
///
/// # Input
///
/// * `ff` -- (in) F: the deformation gradient
///
/// # Notes on singular / zero inputs
///
/// * [PolarAlgo::Quaternion] and [PolarAlgo::SVD] support singular and rank-deficient tensors;
///   for the zero tensor `F = 0`, both return `R = I` and `U = V = 0`.
/// * [PolarAlgo::Eigen] and [PolarAlgo::Iterative] require `F` to be invertible and return an error
///   on the zero tensor.
///
/// # Returns
///
/// Returns the number of iterations taken for the rotation tensor to converge.
/// This is always zero for the non-iterative algorithms ([PolarAlgo::Eigen],
/// [PolarAlgo::SVD], and [PolarAlgo::Quaternion]).
///
/// Default method: [PolarAlgo::Quaternion]
#[inline]
pub fn polar_decomp(rr: &mut Tensor2<9>, uu: &mut Tensor2<6>, vv: Option<&mut Tensor2<6>>, ff: &Tensor2<9>) -> Result<usize, StrError> {
    polar_decomp_mx(rr, uu, vv, PolarAlgo::Quaternion, ff)
}

/// Performs the polar decomposition F = R U = V R (selectable method version)
///
/// # Output
///
/// * `rr` -- (out) R: the rotation tensor
/// * `uu` -- (out) U: the right stretch tensor
/// * `vv` -- (out) V: the left stretch tensor
///
/// # Input
///
/// * `algo` -- the algorithm to use
/// * `ff` -- (in) F: the deformation gradient
///
/// # Notes on singular / zero inputs
///
/// * [PolarAlgo::Quaternion] and [PolarAlgo::SVD] support singular and rank-deficient tensors;
///   for the zero tensor `F = 0`, both return `R = I` and `U = V = 0`.
/// * [PolarAlgo::Eigen] and [PolarAlgo::Iterative] require `F` to be invertible and return an error
///   on the zero tensor.
///
/// # Returns
///
/// Returns the number of iterations taken for the rotation tensor to converge.
/// This is always zero for the non-iterative algorithms ([PolarAlgo::Eigen],
/// [PolarAlgo::SVD], and [PolarAlgo::Quaternion]).
pub fn polar_decomp_mx(
    rr: &mut Tensor2<9>,
    uu: &mut Tensor2<6>,
    vv: Option<&mut Tensor2<6>>,
    algo: PolarAlgo,
    ff: &Tensor2<9>,
) -> Result<usize, StrError> {
    // Polar rotation R and right stretch U
    let nit = match algo {
        PolarAlgo::Eigen => {
            polar_decomp_eigen(rr, uu, ff)?; // classic: eigenvalues of C = Fᵀ F
            0
        }
        PolarAlgo::SVD => {
            polar_decomp_svd(rr, uu, ff)?; // classic: singular value decomposition
            0
        }
        PolarAlgo::Iterative => {
            let nit = polar_rotation_brannon(rr, ff)?;
            t2_gen_tra_dot_gen_chop(uu.as_mut_vec(), 1.0, rr.as_vec(), ff.as_vec()); // U = Rᵀ F
            nit
        }
        PolarAlgo::Quaternion => {
            polar_quaternion_higham(rr, uu, ff)?; // R = Q, U = H
            0
        }
    };

    // Left stretch V = F Rᵀ (common to all algorithms)
    if let Some(v) = vv {
        t2_gen_dot_gen_tra_chop(v.as_mut_vec(), 1.0, ff.as_vec(), rr.as_vec());
    }

    Ok(nit)
}

/// Computes the proper orthogonal polar rotation `R ∈ SO(3)` of a 3×3 deformation gradient `F`
///
/// Uses the direct quaternion-based Higham & Noferini (2016) algorithm directly on the 3×3 stack
/// array with zero heap allocation and without forming `Fᵀ F` (avoiding condition-number squaring).
///
/// # Input
///
/// * `fm` -- 3×3 deformation gradient `F` with finite positive determinant `det(F) > 1e-12`
///
/// # Errors
///
/// Returns an error if `det(F)` is non-finite or `det(F) <= 1e-12`.
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::inline::{mat3_det, mat3_exp_skew, mat3_mul, mat3_mul_at};
/// use russell_tensor::{polar_rotation_3d, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let r_exact = mat3_exp_skew(&[[0.0, -0.5, 0.3], [0.5, 0.0, -0.2], [-0.3, 0.2, 0.0]], 1.0);
///     let u_exact = [[1.4, 0.2, -0.1], [0.2, 0.9, 0.15], [-0.1, 0.15, 1.2]];
///     let f = mat3_mul(&r_exact, &u_exact);
///     let r = polar_rotation_3d(&f)?;
///     approx_eq(mat3_det(&r), 1.0, 1e-14);
///     let rtr = mat3_mul_at(&r, &r);
///     for i in 0..3 {
///         for j in 0..3 {
///             approx_eq(r[i][j], r_exact[i][j], 1e-13);
///             approx_eq(rtr[i][j], if i == j { 1.0 } else { 0.0 }, 1e-14);
///         }
///     }
///     Ok(())
/// }
/// ```
pub fn polar_rotation_3d(fm: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], StrError> {
    let det = mat3_det(fm);
    if !det.is_finite() || det <= 1.0e-12 {
        return Err("deformation gradient must have finite positive determinant (det > 1e-12)");
    }
    Ok(polar_quaternion_raw(fm).0)
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{PolarAlgo, polar_decomp, polar_decomp_mx};
    use crate::testing::{ReferencePolarDecomp, check_agree, check_polar};
    use crate::{Tensor2, t2_approx_eq};
    use russell_lab::{Matrix, mat_approx_eq, mat_mat_mul};

    #[test]
    fn polar_decomp_default_works() {
        let ff = ReferencePolarDecomp::example03();
        let mut rr = Tensor2::<9>::new();
        let mut uu = Tensor2::<6>::new();
        let mut vv = Tensor2::<6>::new();
        let _ = polar_decomp(&mut rr, &mut uu, Some(&mut vv), &ff).unwrap();
        check_polar(&ff, &rr, &uu, 1e-13);
    }

    #[test]
    fn polar_decomp_brannon_works() {
        // Example 03: fully 3-D deformation gradient (McGinty)
        let ff = ReferencePolarDecomp::example03();
        let mut rr = Tensor2::<9>::new();
        let mut uu = Tensor2::<6>::new();
        let mut vv = Tensor2::<6>::new();
        let nit = polar_decomp_mx(&mut rr, &mut uu, Some(&mut vv), PolarAlgo::Iterative, &ff).unwrap();
        assert!(nit > 0);

        // F = R U and Q orthogonal
        check_polar(&ff, &rr, &uu, 1e-13);

        // F = V R (left stretch, specific to Brannon's decomposition)
        let f = ff.as_std_matrix();
        let r = rr.as_std_matrix();
        let v = vv.as_std_matrix();
        let mut vr = Matrix::new(3, 3);
        mat_mat_mul(&mut vr, 1.0, &v, &r, 0.0).unwrap();
        mat_approx_eq(&vr, &f, 1e-13);

        // Reference values (3-decimal published)
        mat_approx_eq(&r, &ReferencePolarDecomp::example03_rotation(), 1e-3);
        mat_approx_eq(&uu.as_std_matrix(), &ReferencePolarDecomp::example03_stretch(), 1e-3);
    }

    #[test]
    fn polar_decomp_brannon_on_higham_cases() {
        // Higham & Noferini test (5.1), cross-checked against their algorithm
        check_agree(&ReferencePolarDecomp::case51());

        // Higham & Noferini test (5.2) over a range of condition numbers
        for y in [1.0f64, 1e-2, 1e-4, 1e-6, 1e-8] {
            let a = ReferencePolarDecomp::case52(y);
            let mut rr = Tensor2::<9>::new();
            let mut uu = Tensor2::<6>::new();
            let mut vv = Tensor2::<6>::new();
            polar_decomp_mx(&mut rr, &mut uu, Some(&mut vv), PolarAlgo::Iterative, &a).unwrap();
            // Brannon's algorithm is only accurate to ~1e-8 for very
            // ill-conditioned F (kappa ~ 1/y), so loosen the tolerance there.
            let tol = if y == 1.0 { 1e-13 } else { 1e-8 };
            check_polar(&a, &rr, &uu, tol);
            if y == 1.0 {
                check_agree(&a);
            }
        }
    }

    #[test]
    fn polar_decomp_higham_algo_works() {
        // Higham & Noferini test (5.1), via the dispatcher
        let a = ReferencePolarDecomp::case51();
        let mut rr = Tensor2::<9>::new();
        let mut uu = Tensor2::<6>::new();
        let nit = polar_decomp_mx(&mut rr, &mut uu, None, PolarAlgo::Quaternion, &a).unwrap();
        assert_eq!(nit, 0); // Higham is non-iterative
        check_polar(&a, &rr, &uu, 1e-13);
    }

    #[test]
    fn polar_decomp_eigen_works() {
        // Example 03: fully 3-D deformation gradient (McGinty)
        let ff = ReferencePolarDecomp::example03();
        let mut rr = Tensor2::<9>::new();
        let mut uu = Tensor2::<6>::new();
        let mut vv = Tensor2::<6>::new();
        let nit = polar_decomp_mx(&mut rr, &mut uu, Some(&mut vv), PolarAlgo::Eigen, &ff).unwrap();
        assert_eq!(nit, 0); // Eigen is non-iterative

        // F = R U and R orthogonal
        check_polar(&ff, &rr, &uu, 1e-13);

        // F = V R (left stretch)
        let f = ff.as_std_matrix();
        let r = rr.as_std_matrix();
        let v = vv.as_std_matrix();
        let mut vr = Matrix::new(3, 3);
        mat_mat_mul(&mut vr, 1.0, &v, &r, 0.0).unwrap();
        mat_approx_eq(&vr, &f, 1e-13);

        // Reference values (3-decimal published)
        mat_approx_eq(&r, &ReferencePolarDecomp::example03_rotation(), 1e-3);
        mat_approx_eq(&uu.as_std_matrix(), &ReferencePolarDecomp::example03_stretch(), 1e-3);
    }

    #[test]
    fn polar_decomp_svd_works() {
        // Example 03: fully 3-D deformation gradient (McGinty)
        let ff = ReferencePolarDecomp::example03();
        let mut rr = Tensor2::<9>::new();
        let mut uu = Tensor2::<6>::new();
        let mut vv = Tensor2::<6>::new();
        let nit = polar_decomp_mx(&mut rr, &mut uu, Some(&mut vv), PolarAlgo::SVD, &ff).unwrap();
        assert_eq!(nit, 0); // SVD is non-iterative

        // F = R U and R orthogonal
        check_polar(&ff, &rr, &uu, 1e-13);

        // F = V R (left stretch)
        let f = ff.as_std_matrix();
        let r = rr.as_std_matrix();
        let v = vv.as_std_matrix();
        let mut vr = Matrix::new(3, 3);
        mat_mat_mul(&mut vr, 1.0, &v, &r, 0.0).unwrap();
        mat_approx_eq(&vr, &f, 1e-13);

        // Reference values (3-decimal published)
        mat_approx_eq(&r, &ReferencePolarDecomp::example03_rotation(), 1e-3);
        mat_approx_eq(&uu.as_std_matrix(), &ReferencePolarDecomp::example03_stretch(), 1e-3);
    }

    #[test]
    fn polar_decomp_eigen_on_higham_cases() {
        // Higham & Noferini test (5.1), cross-checked against Higham's algorithm
        let a = ReferencePolarDecomp::case51();
        let mut r_e = Tensor2::<9>::new();
        let mut u_e = Tensor2::<6>::new();
        polar_decomp_mx(&mut r_e, &mut u_e, None, PolarAlgo::Eigen, &a).unwrap();
        check_polar(&a, &r_e, &u_e, 1e-13);
        let mut r_h = Tensor2::<9>::new();
        let mut u_h = Tensor2::<6>::new();
        polar_decomp_mx(&mut r_h, &mut u_h, None, PolarAlgo::Quaternion, &a).unwrap();
        t2_approx_eq(&r_e, &r_h, 1e-13);
        t2_approx_eq(&u_e, &u_h, 1e-13);

        // Higham & Noferini test (5.2), well-conditioned case. Note: the eigen
        // approach squares the condition number of F (via C = Fᵀ F), so it is
        // only reliable for well-conditioned F.
        let a = ReferencePolarDecomp::case52(1.0);
        let mut r_e = Tensor2::<9>::new();
        let mut u_e = Tensor2::<6>::new();
        polar_decomp_mx(&mut r_e, &mut u_e, None, PolarAlgo::Eigen, &a).unwrap();
        check_polar(&a, &r_e, &u_e, 1e-13);
    }

    #[test]
    fn polar_decomp_svd_on_higham_cases() {
        // Higham & Noferini test (5.1), cross-checked against Higham's algorithm
        let a = ReferencePolarDecomp::case51();
        let mut r_s = Tensor2::<9>::new();
        let mut u_s = Tensor2::<6>::new();
        polar_decomp_mx(&mut r_s, &mut u_s, None, PolarAlgo::SVD, &a).unwrap();
        check_polar(&a, &r_s, &u_s, 1e-13);
        let mut r_h = Tensor2::<9>::new();
        let mut u_h = Tensor2::<6>::new();
        polar_decomp_mx(&mut r_h, &mut u_h, None, PolarAlgo::Quaternion, &a).unwrap();
        t2_approx_eq(&r_s, &r_h, 1e-13);
        t2_approx_eq(&u_s, &u_h, 1e-13);

        // Higham & Noferini test (5.2) over a range of condition numbers
        for y in [1.0f64, 1e-2, 1e-4, 1e-6, 1e-8] {
            let a = ReferencePolarDecomp::case52(y);
            let tol = if y == 1.0 { 1e-13 } else { 1e-8 };
            let mut r_s = Tensor2::<9>::new();
            let mut u_s = Tensor2::<6>::new();
            polar_decomp_mx(&mut r_s, &mut u_s, None, PolarAlgo::SVD, &a).unwrap();
            check_polar(&a, &r_s, &u_s, tol);
        }
    }

    #[test]
    fn polar_decomp_zero_matrix_is_consistent() {
        let zero = Tensor2::<9>::new();
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let zmat = [[0.0; 3]; 3];

        // Quaternion and SVD both return (I, 0, 0) for F = 0
        for algo in [PolarAlgo::Quaternion, PolarAlgo::SVD] {
            let mut rr = Tensor2::<9>::new();
            let mut uu = Tensor2::<6>::new();
            let mut vv = Tensor2::<6>::new();
            let nit = polar_decomp_mx(&mut rr, &mut uu, Some(&mut vv), algo, &zero).unwrap();
            assert_eq!(nit, 0);
            check_polar(&zero, &rr, &uu, 1e-14);
            mat_approx_eq(&rr.as_std_matrix(), &eye, 1e-14);
            mat_approx_eq(&uu.as_std_matrix(), &zmat, 1e-14);
            mat_approx_eq(&vv.as_std_matrix(), &zmat, 1e-14);
        }

        // Eigen and Iterative require invertible F
        for algo in [PolarAlgo::Eigen, PolarAlgo::Iterative] {
            let mut rr = Tensor2::<9>::new();
            let mut uu = Tensor2::<6>::new();
            assert!(polar_decomp_mx(&mut rr, &mut uu, None, algo, &zero).is_err());
        }
    }

    #[test]
    fn polar_rotation_3d_matches_polar_decomp_and_handles_ill_conditioned_and_errors() {
        use super::polar_rotation_3d;
        use russell_lab::approx_eq;
        use russell_lab::inline::{mat3_det, mat3_exp_skew, mat3_mul, mat3_mul_at};

        // 1. Parity with polar_decomp on McGinty example03 and Higham case52(1.0)
        for ff in [ReferencePolarDecomp::example03(), ReferencePolarDecomp::case52(1.0)] {
            let fm = ff.as_std_matrix_array();
            let r_fast = polar_rotation_3d(&fm).unwrap();
            let mut rr = Tensor2::<9>::new();
            let mut uu = Tensor2::<6>::new();
            polar_decomp(&mut rr, &mut uu, None, &ff).unwrap();
            let r_ref = rr.as_std_matrix_array();
            approx_eq(mat3_det(&r_fast), 1.0, 1e-14);
            for i in 0..3 {
                for j in 0..3 {
                    approx_eq(r_fast[i][j], r_ref[i][j], 1e-14);
                }
            }
        }

        // 2. Coalescent stretches (isotropic U = 2I, 2-fold U = diag(2, 2, 0.5)) and kappa = 1e8
        let q = mat3_exp_skew(&[[0.0, -0.6, 0.4], [0.6, 0.0, -0.3], [-0.4, 0.3, 0.0]], 1.0);
        for u in [
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.5]],
            [[1.0e4, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e-4]],
        ] {
            let f = mat3_mul(&q, &u);
            let r = polar_rotation_3d(&f).unwrap();
            approx_eq(mat3_det(&r), 1.0, 1e-13);
            let rtr = mat3_mul_at(&r, &r);
            for i in 0..3 {
                for j in 0..3 {
                    approx_eq(rtr[i][j], if i == j { 1.0 } else { 0.0 }, 1e-13);
                    approx_eq(r[i][j], q[i][j], 1e-11);
                }
            }
        }

        // 3. Error cases: zero, negative det (reflection), tiny det <= 1e-12, NaN, Inf
        assert!(polar_rotation_3d(&[[0.0; 3]; 3]).is_err());
        assert!(polar_rotation_3d(&[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
        assert!(polar_rotation_3d(&[[1e-5, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, 0.0, 1e-5]]).is_err());
        assert!(polar_rotation_3d(&[[1.0, f64::NAN, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
        assert!(polar_rotation_3d(&[[1.0, f64::INFINITY, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
    }
}
