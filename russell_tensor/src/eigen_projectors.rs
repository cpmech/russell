use crate::StrError;
use crate::{ADD, SQRT_2, TensorOp};
use crate::{Tensor2, Tensor4};
use crate::{qsd_fn, t2_dyad_t2};

/// Computes the eigenvalues and a rank-one orthonormal eigenprojector triad of a symmetric second-order tensor
///
/// Given a symmetric second-order tensor `A` (`N = 4` or `N = 6`), this function computes
/// three real eigenvalues `ll = [λ₀, λ₁, λ₂]` and three rank-one orthonormal eigenprojectors
/// `projs = [P₀, P₁, P₂]` (`Pₖ = eₖ ⊗ eₖ`, `tr(Pₖ) = 1`) satisfying:
///
/// * `A = Σₖ λₖ Pₖ`
/// * `Pᵢ · Pⱼ = δᵢⱼ Pᵢ`
/// * `Σₖ Pₖ = I`
/// * `tr(Pₖ) = 1` for every `k ∈ {0, 1, 2}`
///
/// Repeated eigenspaces are never merged (every slot remains rank-one even for double or
/// triple coalescent eigenvalues), making the returned triad safe for fourth-order spectral
/// Hessians ([spectral_hessian_t2]).
///
/// The eigenvalues are **not** guaranteed to be sorted in descending order; use
/// [eigen_projectors_sorted] when descending order `λ₀ ≥ λ₁ ≥ λ₂` is required.
///
/// # Method
///
/// * `N = 4`: exact closed-form `2×2` eigendecomposition of the in-plane block `{00, 11, 01}`
///   combined with the out-of-plane unit projector `e₂ ⊗ e₂`.
/// * `N = 6`: cyclic Jacobi eigensolver (`small_mat_eigen_sym_jacobi`).
///
/// # Output
///
/// * `ll` -- eigenvalues `[λ₀, λ₁, λ₂]` (unsorted)
/// * `projs` -- rank-one orthonormal eigenprojectors `[P₀, P₁, P₂]`
///
/// # Input
///
/// * `aa` -- symmetric second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if:
/// * `N` is not `4` or `6` (e.g., `N = 9`)
/// * `aa` contains non-finite (`NaN` or `±∞`) components
/// * the Jacobi eigensolver fails to converge (`N = 6`)
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_tensor::{eigen_projectors, eigenprojector_rules, OK_EIGENPROJ_RULES, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::from_std_matrix(&[
///         [2.0, 1.0, 0.0],
///         [1.0, 2.0, 0.0],
///         [0.0, 0.0, 3.0],
///     ])?;
///     let mut ll = [0.0; 3];
///     let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
///     eigen_projectors(&mut ll, &mut projs, &aa)?;
///     assert_eq!(
///         eigenprojector_rules(&projs, 1e-14, 1e-14, 1e-14, false),
///         OK_EIGENPROJ_RULES
///     );
///     for m in 0..6 {
///         let rec = ll[0] * projs[0].get(m) + ll[1] * projs[1].get(m) + ll[2] * projs[2].get(m);
///         approx_eq(rec, aa.get(m), 1e-14);
///     }
///     Ok(())
/// }
/// ```
pub fn eigen_projectors<const N: usize>(ll: &mut [f64; 3], projs: &mut [Tensor2<N>; 3], aa: &Tensor2<N>) -> Result<(), StrError> {
    if N != 4 && N != 6 {
        return Err("the tensor must be symmetric");
    }
    if !aa.vec.iter().all(|v| v.is_finite()) {
        return Err("tensor contains non-finite values");
    }
    if N == 4 {
        let s00 = aa.vec[0];
        let s11 = aa.vec[1];
        let s22 = aa.vec[2];
        let s01 = aa.vec[3] / SQRT_2;
        let half_sum = 0.5 * s00 + 0.5 * s11;
        let half_diff = 0.5 * s00 - 0.5 * s11;
        let rad = half_diff.hypot(s01);
        let theta = 0.5 * f64::atan2(s01, half_diff);
        let (s, c) = theta.sin_cos();
        let cs_sqrt2 = SQRT_2 * c * s;
        ll[0] = half_sum + rad;
        ll[1] = half_sum - rad;
        ll[2] = s22;
        projs[0].vec[0] = c * c;
        projs[0].vec[1] = s * s;
        projs[0].vec[2] = 0.0;
        projs[0].vec[3] = cs_sqrt2;
        projs[1].vec[0] = s * s;
        projs[1].vec[1] = c * c;
        projs[1].vec[2] = 0.0;
        projs[1].vec[3] = -cs_sqrt2;
        projs[2].vec[0] = 0.0;
        projs[2].vec[1] = 0.0;
        projs[2].vec[2] = 1.0;
        projs[2].vec[3] = 0.0;
        return Ok(());
    }
    let mut a = [[0.0; 3]; 3];
    aa.to_std_matrix_array(&mut a);
    let mut vecs = [[0.0; 3]; 3];
    russell_lab::small_mat_eigen_sym_jacobi(ll, &mut vecs, &mut a)?;
    for k in 0..3 {
        let e0 = vecs[0][k];
        let e1 = vecs[1][k];
        let e2 = vecs[2][k];
        projs[k].vec[0] = e0 * e0;
        projs[k].vec[1] = e1 * e1;
        projs[k].vec[2] = e2 * e2;
        projs[k].vec[3] = SQRT_2 * e0 * e1;
        projs[k].vec[4] = SQRT_2 * e1 * e2;
        projs[k].vec[5] = SQRT_2 * e0 * e2;
    }
    Ok(())
}

/// Computes the descending-sorted eigenvalues and rank-one orthonormal eigenprojectors of a symmetric second-order tensor
///
/// Behaves identically to [eigen_projectors], except that `(ll, projs)` are sorted in
/// descending order of eigenvalue (`ll[0] >= ll[1] >= ll[2]`).
///
/// # Output
///
/// * `ll` -- eigenvalues sorted in descending order (`ll[0] >= ll[1] >= ll[2]`)
/// * `projs` -- corresponding rank-one orthonormal eigenprojectors `[P₀, P₁, P₂]`
///
/// # Input
///
/// * `aa` -- symmetric second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error under the same conditions as [eigen_projectors].
///
/// # Examples
///
/// ```
/// use russell_tensor::{eigen_projectors_sorted, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<4>::from_std_matrix(&[
///         [1.0, 2.0, 0.0],
///         [2.0, 1.0, 0.0],
///         [0.0, 0.0, 5.0],
///     ])?;
///     let mut ll = [0.0; 3];
///     let mut projs = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];
///     eigen_projectors_sorted(&mut ll, &mut projs, &aa)?;
///     assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
///     assert!((ll[0] - 5.0).abs() < 1e-14);
///     assert!((ll[1] - 3.0).abs() < 1e-14);
///     assert!((ll[2] - (-1.0)).abs() < 1e-14);
///     Ok(())
/// }
/// ```
pub fn eigen_projectors_sorted<const N: usize>(ll: &mut [f64; 3], projs: &mut [Tensor2<N>; 3], aa: &Tensor2<N>) -> Result<(), StrError> {
    eigen_projectors(ll, projs, aa)?;
    if ll[0] < ll[1] {
        ll.swap(0, 1);
        projs.swap(0, 1);
    }
    if ll[1] < ll[2] {
        ll.swap(1, 2);
        projs.swap(1, 2);
    }
    if ll[0] < ll[1] {
        ll.swap(0, 1);
        projs.swap(0, 1);
    }
    Ok(())
}

/// Assembles a minor-symmetric fourth-order tensor from a spectral representation
///
/// Given a triad of rank-one orthonormal eigenprojectors `projs = [P₀, P₁, P₂]`,
/// spectral Jacobian coefficients `dd = [[D_ij]]`, and cross-term coefficients
/// `ee = [E₀₁, E₁₂, E₂₀]`, computes:
///
/// ```text
///        2   2                     1
/// H :=   Σ   Σ  D_ij Pᵢ ⊗ Pⱼ  +   ───  Σ       E_ij qsd(Pᵢ, Pⱼ)
///       i=0 j=0                    2  (i,j)∈PAIRS
/// ```
///
/// where `PAIRS = [(0, 1), (1, 2), (2, 0)]` and [qsd_fn] computes the minor-symmetric
/// quad-sum-dyadic operator:
///
/// ```text
/// [qsd(Pᵢ, Pⱼ)]ᵣₛₜᵤ = (Pᵢ)ᵣₜ (Pⱼ)ₛᵤ + (Pᵢ)ᵣᵤ (Pⱼ)ₛₜ + (Pⱼ)ᵣₜ (Pᵢ)ₛᵤ + (Pⱼ)ᵣᵤ (Pᵢ)ₛₜ
/// ```
///
/// Notice that `dd` may be **symmetric or non-symmetric** (for instance, in non-associative
/// plasticity).
///
/// **Important:** `projs` must be a **rank-one orthonormal triad** (such as returned by
/// [eigen_projectors] or [eigen_projectors_sorted]); merged or rank-deficient projectors
/// (e.g., `[I, 0, 0]` or `[P_0, I - P_0, 0]`) zero out coalescent projector slots and
/// corrupt the fourth-order Hessian.
///
/// # Output
///
/// * `hh` -- fourth-order tensor (`N = 4` or `N = 6`) receiving the result ([TensorOp::Set] / [crate::SET] overwrites,
///   [TensorOp::Add] / [ADD] accumulates)
///
/// # Input
///
/// * `op` -- operation selector: [TensorOp::Set] (`SET`) or [TensorOp::Add] (`ADD`)
/// * `projs` -- rank-one orthonormal eigenprojectors `[P₀, P₁, P₂]`
/// * `dd` -- `3×3` spectral Jacobian matrix `D_ij = ∂f_i/∂λ_j` (symmetric or non-symmetric)
/// * `ee` -- cross-term coefficients `[E₀₁, E₁₂, E₂₀]` (`E_ij = (f_i - f_j)/(λ_i - λ_j)`, with
///   coalescent limit `D_ii - D_ij`) corresponding to pairs `(0, 1)`, `(1, 2)`, and `(2, 0)` (in both
///   Kelvin-Mandel shear-pair and cyclic order)
///
/// # Panics
///
/// Panics if `N != 4 && N != 6`.
///
/// # Examples
///
/// ```
/// use russell_tensor::{
///     eigen_projectors, spectral_hessian_t2, P_SYMDEV, SET, StrError, Tensor2, Tensor4,
/// };
///
/// fn main() -> Result<(), StrError> {
///     // Derivative of dev(A) = A - (tr(A)/3) I at a coalescent (spherical) state is P_symdev
///     let aa = Tensor2::<6>::identity();
///     let mut ll = [0.0; 3];
///     let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
///     eigen_projectors(&mut ll, &mut projs, &aa)?;
///
///     let dd = [
///         [2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0],
///         [-1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0],
///         [-1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0],
///     ];
///     let ee = [1.0, 1.0, 1.0];
///     let mut hh = Tensor4::<6>::new();
///     spectral_hessian_t2(&mut hh, SET, &projs, &dd, &ee);
///
///     for m in 0..6 {
///         for n in 0..6 {
///             assert!((hh.get(m, n) - P_SYMDEV[m][n]).abs() < 1e-14);
///         }
///     }
///     Ok(())
/// }
/// ```
pub fn spectral_hessian_t2<const N: usize>(hh: &mut Tensor4<N>, op: TensorOp, projs: &[Tensor2<N>; 3], dd: &[[f64; 3]; 3], ee: &[f64; 3]) {
    assert!(N == 4 || N == 6, "the tensor must be symmetric with N = 4 or N = 6");
    match op {
        TensorOp::Add => {}
        TensorOp::Set => hh.clear(),
    }
    for i in 0..3 {
        for j in 0..3 {
            if dd[i][j] != 0.0 {
                t2_dyad_t2(hh, ADD, dd[i][j], &projs[i], &projs[j]);
            }
        }
    }
    const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
    for (m, &(i, j)) in PAIRS.iter().enumerate() {
        if ee[m] != 0.0 {
            qsd_fn(hh, ADD, 0.5 * ee[m], &projs[i], &projs[j]);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{eigen_projectors, eigen_projectors_sorted, spectral_hessian_t2};
    use crate::testing::{HaberaZilian, generate_eigen_problem, generate_tensors2, similarity_transform};
    use crate::{
        ADD, OK_EIGENPROJ_RULES, P_SYMDEV, SET, SQRT_6, SamplesTensor2, TRACE_PROJECTION, Tensor2, Tensor4, eigenprojector_rules, t2_dyad_t2,
    };
    use russell_lab::{approx_eq, sort3};

    fn check_reconstruct<const N: usize>(aa: &Tensor2<N>, ll: &[f64; 3], projs: &[Tensor2<N>; 3], tol: f64) {
        for m in 0..N {
            let aa_m = ll[0] * projs[0].vec[m] + ll[1] * projs[1].vec[m] + ll[2] * projs[2].vec[m];
            approx_eq(aa.vec[m], aa_m, tol);
        }
    }

    fn rotated_4d_tensor(l0: f64, l1: f64, l2: f64, theta: f64) -> Tensor2<4> {
        let (s, c) = theta.sin_cos();
        let a00 = l0 * c * c + l1 * s * s;
        let a11 = l0 * s * s + l1 * c * c;
        let a01 = (l0 - l1) * c * s;
        Tensor2::<4>::from_std_matrix(&[[a00, a01, 0.0], [a01, a11, 0.0], [0.0, 0.0, l2]]).unwrap()
    }

    #[test]
    fn eigen_projectors_works_n6() {
        const TOL_RULE: f64 = 1e-13;
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];

        // 1. Symmetric samples
        for sample in SamplesTensor2::all_symmetric() {
            let aa = Tensor2::<6>::from_std_matrix(&sample.matrix).unwrap();
            let scale = f64::max(1.0, aa.norm());

            eigen_projectors(&mut ll, &mut projs, &aa).unwrap();
            assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
            check_reconstruct(&aa, &ll, &projs, 1e-13 * scale);

            eigen_projectors_sorted(&mut ll, &mut projs, &aa).unwrap();
            assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
            let sample_ll = sample.eigenvalues.unwrap();
            let (mut e0, mut e1, mut e2) = (sample_ll[0], sample_ll[1], sample_ll[2]);
            sort3(&mut e2, &mut e1, &mut e0);
            approx_eq(ll[0], e0, 1e-13 * scale);
            approx_eq(ll[1], e1, 1e-13 * scale);
            approx_eq(ll[2], e2, 1e-13 * scale);
            assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
            check_reconstruct(&aa, &ll, &projs, 1e-13 * scale);
        }

        // 2. Generated test suite
        let (tensors, expected_evals) = generate_tensors2();
        for (k, aa) in tensors.iter().enumerate() {
            let scale = f64::max(1.0, aa.norm());
            eigen_projectors_sorted(&mut ll, &mut projs, aa).unwrap();
            assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
            for i in 0..3 {
                approx_eq(ll[i], expected_evals[k][i], 1e-13 * scale);
            }
            assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
            check_reconstruct(aa, &ll, &projs, 1e-13 * scale);
        }

        // 3. Habera-Zilian coalescent suite
        let hz = HaberaZilian::new();
        for name in hz.names {
            for &delta in &hz.deltas {
                let aa = hz.tensor(name, delta);
                let scale = f64::max(1.0, aa.norm());
                eigen_projectors_sorted(&mut ll, &mut projs, &aa).unwrap();
                assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
                assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
                check_reconstruct(&aa, &ll, &projs, 1e-13 * scale);
            }
        }

        // 4. Zero tensor
        let zero = Tensor2::<6>::new();
        eigen_projectors_sorted(&mut ll, &mut projs, &zero).unwrap();
        assert_eq!(ll, [0.0, 0.0, 0.0]);
        assert_eq!(eigenprojector_rules(&projs, 1e-15, 1e-15, 1e-15, false), OK_EIGENPROJ_RULES);

        // 5. Wide scaling and eigenvalue-spread sweep
        let base = Tensor2::<6>::from_std_matrix(&SamplesTensor2::TENSOR_U.matrix).unwrap();
        for factor in [1e-100, 1e-16, 1.0, 1e8, 1e100] {
            let mut scaled = base.clone();
            scaled.scale(factor);
            eigen_projectors_sorted(&mut ll, &mut projs, &scaled).unwrap();
            assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
            assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
            check_reconstruct(&scaled, &ll, &projs, 1e-13 * scaled.norm());
        }
        for &alpha in &[1.0, 100.0, 1e6] {
            for &ks in &[0.0, 1e-10, 1e-6, 0.5] {
                for &kt in &[0.0, 1e-10, 1e-6, 0.5] {
                    let (aa, _, _) = generate_eigen_problem(alpha, alpha + ks, alpha + kt);
                    eigen_projectors_sorted(&mut ll, &mut projs, &aa).unwrap();
                    assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
                    assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
                    check_reconstruct(&aa, &ll, &projs, 1e-13 * alpha);
                }
            }
        }

        // 6. Coalescent double and triple perturbations
        #[rustfmt::skip]
        let qq = [
            [2.0 / SQRT_6, -1.0 / SQRT_6, -1.0 / SQRT_6],
            [1.0 / crate::SQRT_3, 1.0 / crate::SQRT_3, 1.0 / crate::SQRT_3],
            [0.0, -1.0 / crate::SQRT_2, 1.0 / crate::SQRT_2],
        ];
        for delta in [1.0, 1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14] {
            for diag in [[1.0, 1.0 + delta, 1.0 + 2.0 * delta], [-1.0, 1.0, 1.0 + delta]] {
                let mut mat = [[0.0; 3]; 3];
                similarity_transform(&mut mat, &[[diag[0], 0.0, 0.0], [0.0, diag[1], 0.0], [0.0, 0.0, diag[2]]], &qq);
                let aa = Tensor2::<6>::from_std_matrix(&mat).unwrap();
                eigen_projectors_sorted(&mut ll, &mut projs, &aa).unwrap();
                assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
                assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
                check_reconstruct(&aa, &ll, &projs, 1e-13 * aa.norm());
            }
        }

        // 7. All 6 diagonal permutations to exercise all sorting swap branches
        for diag in [
            [1.0, 2.0, 3.0],
            [1.0, 3.0, 2.0],
            [2.0, 1.0, 3.0],
            [2.0, 3.0, 1.0],
            [3.0, 1.0, 2.0],
            [3.0, 2.0, 1.0],
        ] {
            let aa = Tensor2::<6>::from_std_matrix(&[[diag[0], 0.0, 0.0], [0.0, diag[1], 0.0], [0.0, 0.0, diag[2]]]).unwrap();
            eigen_projectors_sorted(&mut ll, &mut projs, &aa).unwrap();
            assert_eq!(ll, [3.0, 2.0, 1.0]);
            assert_eq!(eigenprojector_rules(&projs, 1e-15, 1e-15, 1e-15, false), OK_EIGENPROJ_RULES);
            check_reconstruct(&aa, &ll, &projs, 1e-15);
        }
    }

    #[test]
    fn eigen_projectors_works_n4() {
        const TOL_RULE: f64 = 1e-14;
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];

        // 1. Zero tensor
        let zero = Tensor2::<4>::new();
        eigen_projectors_sorted(&mut ll, &mut projs, &zero).unwrap();
        assert_eq!(ll, [0.0, 0.0, 0.0]);
        assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);

        // 2. Distinct, double in-plane, double with out-of-plane, triple, and negative eigenvalues
        let spectra = [
            [8.0, 3.0, 0.0],
            [5.0, 5.0, 2.0],
            [5.0, 2.0, 5.0],
            [2.0, 5.0, 5.0],
            [4.0, 4.0, 4.0],
            [-3.0, -7.0, 2.0],
        ];
        let angles = [0.0, 0.37, std::f64::consts::FRAC_PI_4, 1.23, std::f64::consts::FRAC_PI_2];
        for &[l0, l1, l2] in &spectra {
            let (mut e0, mut e1, mut e2) = (l0, l1, l2);
            sort3(&mut e2, &mut e1, &mut e0);
            let exp = [e0, e1, e2];
            for &theta in &angles {
                let aa = rotated_4d_tensor(l0, l1, l2, theta);
                let scale = f64::max(1.0, aa.norm());

                eigen_projectors(&mut ll, &mut projs, &aa).unwrap();
                assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
                check_reconstruct(&aa, &ll, &projs, 1e-14 * scale);

                eigen_projectors_sorted(&mut ll, &mut projs, &aa).unwrap();
                assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
                for i in 0..3 {
                    approx_eq(ll[i], exp[i], 1e-14 * scale);
                }
                assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
                check_reconstruct(&aa, &ll, &projs, 1e-14 * scale);
            }
        }

        // 3. Wide scaling range
        let base = rotated_4d_tensor(11.0, 3.0, -4.0, 0.45);
        for factor in [1e-100, 1e-16, 1.0, 1e8, 1e100] {
            let mut scaled = base.clone();
            scaled.scale(factor);
            eigen_projectors_sorted(&mut ll, &mut projs, &scaled).unwrap();
            assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
            assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
            check_reconstruct(&scaled, &ll, &projs, 1e-14 * scaled.norm());
        }

        // 4. Coalescent double and triple perturbations
        for delta in [1.0, 1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14] {
            for [l0, l1, l2] in [[1.0, 1.0 + delta, 1.0 + 2.0 * delta], [-1.0, 1.0, 1.0 + delta]] {
                let aa = rotated_4d_tensor(l0, l1, l2, 0.6);
                eigen_projectors_sorted(&mut ll, &mut projs, &aa).unwrap();
                assert!(ll[0] >= ll[1] && ll[1] >= ll[2]);
                assert_eq!(eigenprojector_rules(&projs, TOL_RULE, TOL_RULE, TOL_RULE, false), OK_EIGENPROJ_RULES);
                check_reconstruct(&aa, &ll, &projs, 1e-14 * aa.norm());
            }
        }
    }

    #[test]
    fn eigen_projectors_handles_errors() {
        let mut ll = [0.0; 3];

        // N = 9 rejected without panicking
        let aa9 = Tensor2::<9>::identity();
        let mut projs9 = [Tensor2::<9>::new(), Tensor2::<9>::new(), Tensor2::<9>::new()];
        assert_eq!(eigen_projectors(&mut ll, &mut projs9, &aa9), Err("the tensor must be symmetric"));
        assert_eq!(eigen_projectors_sorted(&mut ll, &mut projs9, &aa9), Err("the tensor must be symmetric"));

        // Non-finite inputs rejected on N = 4
        let mut projs4 = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for idx in 0..4 {
                let mut aa4 = Tensor2::<4>::identity();
                aa4.set(idx, bad);
                assert_eq!(eigen_projectors(&mut ll, &mut projs4, &aa4), Err("tensor contains non-finite values"));
            }
        }

        // Non-finite inputs rejected on N = 6
        let mut projs6 = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for idx in 0..6 {
                let mut aa6 = Tensor2::<6>::identity();
                aa6.set(idx, bad);
                assert_eq!(eigen_projectors(&mut ll, &mut projs6, &aa6), Err("tensor contains non-finite values"));
            }
        }
    }

    #[test]
    fn spectral_hessian_t2_set_add_and_nonsym_work() {
        // Check N = 4 and N = 6
        fn run_case<const N: usize>(aa: &Tensor2<N>) {
            let mut ll = [0.0; 3];
            let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
            eigen_projectors_sorted(&mut ll, &mut projs, aa).unwrap();

            // 1. SET overwrites dirty hh even when dd and ee are all zero
            let mut hh = Tensor4::<N>::new();
            for m in 0..N {
                for n in 0..N {
                    hh.set(m, n, 999.0);
                }
            }
            spectral_hessian_t2(&mut hh, SET, &projs, &[[0.0; 3]; 3], &[0.0; 3]);
            for m in 0..N {
                for n in 0..N {
                    assert_eq!(hh.get(m, n), 0.0);
                }
            }

            // 2. Non-symmetric dd produces expected non-symmetric Tensor4
            let dd = [[1.5, -2.0, 0.75], [0.5, 3.0, -1.25], [-0.4, 2.2, 4.1]];
            let ee = [0.8, -1.4, 2.3];
            spectral_hessian_t2(&mut hh, SET, &projs, &dd, &ee);

            // Reference computed directly from dyads + qsd
            let mut expected = Tensor4::<N>::new();
            for i in 0..3 {
                for j in 0..3 {
                    t2_dyad_t2(&mut expected, ADD, dd[i][j], &projs[i], &projs[j]);
                }
            }
            crate::qsd_fn(&mut expected, ADD, 0.5 * ee[0], &projs[0], &projs[1]);
            crate::qsd_fn(&mut expected, ADD, 0.5 * ee[1], &projs[1], &projs[2]);
            crate::qsd_fn(&mut expected, ADD, 0.5 * ee[2], &projs[2], &projs[0]);

            let mut max_asym = 0.0;
            for m in 0..N {
                for n in 0..N {
                    approx_eq(hh.get(m, n), expected.get(m, n), 1e-14);
                    max_asym = f64::max(max_asym, f64::abs(hh.get(m, n) - hh.get(n, m)));
                }
            }
            assert!(max_asym > 1e-2, "expected non-symmetric Tensor4");

            // 3. ADD accumulates onto existing hh
            let mut hh_add = expected.clone();
            spectral_hessian_t2(&mut hh_add, ADD, &projs, &dd, &ee);
            for m in 0..N {
                for n in 0..N {
                    approx_eq(hh_add.get(m, n), 2.0 * expected.get(m, n), 1e-14);
                }
            }
        }

        let aa4 = rotated_4d_tensor(7.0, 2.0, -3.0, 0.5);
        run_case(&aa4);

        let aa6 = Tensor2::<6>::from_std_matrix(&SamplesTensor2::TENSOR_U.matrix).unwrap();
        run_case(&aa6);
    }

    #[test]
    #[should_panic(expected = "the tensor must be symmetric with N = 4 or N = 6")]
    fn spectral_hessian_t2_panics_on_n9() {
        let projs = [Tensor2::<9>::new(), Tensor2::<9>::new(), Tensor2::<9>::new()];
        let mut hh = Tensor4::<9>::new();
        spectral_hessian_t2(&mut hh, SET, &projs, &[[0.0; 3]; 3], &[0.0; 3]);
    }

    #[test]
    fn spectral_hessian_t2_isotropic_coalescent_limit_works() {
        let d11 = 2.5_f64;
        let dd_off = -0.5 * d11;
        let dd = [[d11, dd_off, dd_off], [dd_off, d11, dd_off], [dd_off, dd_off, d11]];
        let ee = [1.5 * d11; 3];
        let tol = 1e-14 * d11.abs();

        fn verify_dim<const N: usize>(c: f64, d11: f64, dd: &[[f64; 3]; 3], ee: &[f64; 3], tol: f64) {
            let mut aa = Tensor2::<N>::identity();
            aa.scale(c);

            let mut ll = [0.0; 3];
            let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
            eigen_projectors(&mut ll, &mut projs, &aa).unwrap();

            let mut hh = Tensor4::<N>::new();
            spectral_hessian_t2(&mut hh, SET, &projs, dd, ee);
            for m in 0..N {
                for n in 0..N {
                    approx_eq(hh.get(m, n), 1.5 * d11 * P_SYMDEV[m][n], tol);
                }
            }

            // Merged [I, 0, 0] drops cross-terms and collapses to d11 * (I ⊗ I)
            let merged = [Tensor2::<N>::identity(), Tensor2::<N>::new(), Tensor2::<N>::new()];
            let mut hh_merged = Tensor4::<N>::new();
            spectral_hessian_t2(&mut hh_merged, SET, &merged, dd, ee);
            let mut max_err_merged = 0.0;
            for m in 0..N {
                for n in 0..N {
                    approx_eq(hh_merged.get(m, n), d11 * TRACE_PROJECTION[m][n], tol);
                    max_err_merged = f64::max(max_err_merged, f64::abs(hh_merged.get(m, n) - 1.5 * d11 * P_SYMDEV[m][n]));
                }
            }
            assert!(max_err_merged >= d11.abs());
        }

        for c in [0.0, -15.0, 1e8] {
            verify_dim::<6>(c, d11, &dd, &ee, tol);
            verify_dim::<4>(c, d11, &dd, &ee, tol);
        }
    }
}
