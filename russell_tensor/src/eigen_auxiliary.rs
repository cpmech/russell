use crate::Tensor2;
use crate::{IDENTITY2, SQRT_2, SQRT_3, SQRT_6};
use russell_lab::small_mat_mat_mul;

/// Rotates the eigenvalues to the principal values space
///
/// Returns `(λ_star_1, λ_star_2, λ_star_3)`
pub fn eigen_octahedral(ll: &[f64; 3]) -> (f64, f64, f64) {
    let (s1, s2, s3) = (ll[0], ll[1], ll[2]);
    let ls1 = (2.0 * s1 - s2 - s3) / SQRT_6;
    let ls2 = (s1 + s2 + s3) / SQRT_3;
    let ls3 = (s3 - s2) / SQRT_2;
    (ls1, ls2, ls3)
}

/// Returns the maximum absolute difference between two (small) matrices
fn max_diff(aa: &[[f64; 3]; 3], bb: &[[f64; 3]; 3]) -> f64 {
    let mut max = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            max = f64::max(max, f64::abs(aa[i][j] - bb[i][j]));
        }
    }
    max
}

/// Prints a projector-rule result with a check mark (green on success) or a cross (red on failure)
fn print_rule(name: &str, ok: bool, error: f64, tol: f64) {
    const RESET: &str = "\u{1b}[0m";
    const GREEN: &str = "\u{1b}[32m";
    const RED: &str = "\u{1b}[31m";
    if ok {
        println!("{GREEN}✓{RESET} {name:<14} (error = {error:.1e} < tol = {tol:.1e})");
    } else {
        println!("{RED}✗{RESET} {name:<14} (error = {error:.1e} > tol = {tol:.1e})");
    }
}

/// Evaluates the base eigenprojector rules (idempotency, orthogonality, and completeness)
///
/// Returns `(idem, orth, comp)` where each flag is `1` if the rule passes and `0` otherwise.
fn eval_projector_rules<const N: usize>(
    proj: &[Tensor2<N>],
    tol_idempotent: f64,
    tol_orthogonal: f64,
    tol_complete: f64,
    verbose: bool,
) -> (usize, usize, usize) {
    assert!(N == 4 || N == 6, "the tensor must be symmetric with N = 4 or N = 6");
    assert_eq!(proj.len(), 3, "three eigenprojectors are required");

    // auxiliary arrays
    const ZERO_3X3_MAT: [[f64; 3]; 3] = [[0.0; 3]; 3];
    let mut aux = [[0.0; 3]; 3];
    let mut ppi = [[0.0; 3]; 3];
    let mut ppj = [[0.0; 3]; 3];
    let mut sum = [0.0; N];

    // check rules #1 and #2
    let mut max_idem = 0.0;
    let mut max_orth = 0.0;
    for i in 0..3 {
        proj[i].to_std_matrix_array(&mut ppi); // P[i] <- 3x3 matrix from KM vector
        for j in 0..3 {
            if i == j {
                // 1. Idempotent rule: P[i] . P[i] = P[i]
                small_mat_mat_mul(&mut aux, 1.0, &ppi, &ppi, 0.0, 3);
                max_idem = f64::max(max_idem, max_diff(&aux, &ppi));
            } else {
                // 2. Orthogonal rule: P[i] . P[j] = 0-matrix
                proj[j].to_std_matrix_array(&mut ppj); // P[j] <- 3x3 matrix from KM vector
                small_mat_mat_mul(&mut aux, 1.0, &ppi, &ppj, 0.0, 3);
                max_orth = f64::max(max_orth, max_diff(&aux, &ZERO_3X3_MAT));
            }
        }
    }
    let idem = if max_idem < tol_idempotent { 1 } else { 0 };
    let orth = if max_orth < tol_orthogonal { 1 } else { 0 };

    // 3. Complete rule: Σ_{i=0}^{2} P[i] = I-matrix
    for i in 0..3 {
        for m in 0..N {
            sum[m] += proj[i].get(m);
        }
    }
    let mut max_comp = 0.0;
    for m in 0..N {
        max_comp = f64::max(max_comp, f64::abs(sum[m] - IDENTITY2[m]));
    }
    let comp = if max_comp < tol_complete { 1 } else { 0 };

    // results
    if verbose {
        print_rule("1. Idempotent", idem == 1, max_idem, tol_idempotent);
        print_rule("2. Orthogonal", orth == 1, max_orth, tol_orthogonal);
        print_rule("3. Complete", comp == 1, max_comp, tol_complete);
    }

    (idem, orth, comp)
}

/// Checks the properties (rules) of a set of candidate eigenprojectors
///
/// The rules are (with `i,j ∈ {1,2,3}`):
///
/// 1. **Idempotent**: `P[i] · P[i] = P[i]`
/// 2. **Orthogonal**: `P[i] · P[j] = 0` for `i ≠ j`
/// 3. **Complete**: `Σ_i P[i] = I`
///
/// Note: All three projector slots are included in the summation.
/// Therefore, for repeated eigenvalues, one projector may be set to
/// zero or an eigenspace projector may be distributed among multiple
/// slots. This function is indifferent to the particular representation
/// adopted, provided the rules above are satisfied.
///
/// # Results
///
/// Returns `status` where 7111 means success [crate::OK_EIGENPROJ_RULES].
/// See description of the codes below.
///
/// This function returns a number such as `7xyz` where `xyz` holds three
/// boolean flags with `1` indicating success. Thus, the set of satisfied
/// rules combinations are:
///
/// ```text
/// Idempotent  Orthogonal  Complete
/// ----------  ----------  --------
///    1           1          1        
///    1           1          0
///    1           0          1  << impossible
///    1           0          0
///    0           1          1  << impossible
///    0           1          0
///    0           0          1
///    0           0          0
/// ```
///
/// For exact arithmetic, the combinations
///
/// ```text
/// 101 (idempotent + complete, but not orthogonal)
/// 011 (orthogonal + complete, but not idempotent)
/// ```
///
/// are mathematically impossible for a finite family of operators.
/// If either combination is reported, the tolerances may be too loose
/// or the input tensors may only approximately satisfy the projector properties.
///
/// # Panics
///
/// Panics if `N != 4 && N != 6` or `proj.len() != 3`.
pub fn eigenprojector_rules<const N: usize>(
    proj: &[Tensor2<N>],
    tol_idempotent: f64,
    tol_orthogonal: f64,
    tol_complete: f64,
    verbose: bool,
) -> usize {
    let (idem, orth, comp) = eval_projector_rules(proj, tol_idempotent, tol_orthogonal, tol_complete, verbose);
    7000 + idem * 100 + orth * 10 + comp
}

/// Checks whether a set of three candidate eigenprojectors forms a rank-one orthonormal triad
///
/// The rules are (with `i, j ∈ {0, 1, 2}`):
///
/// 1. **Idempotent**: `P[i] · P[i] = P[i]`
/// 2. **Orthogonal**: `P[i] · P[j] = 0` for `i ≠ j`
/// 3. **Complete**: `Σ_i P[i] = I`
/// 4. **Rank-one**: `tr(P[i]) = 1` for every `i`
///
/// Unlike [eigenprojector_rules], this check rejects merged Sylvester eigenprojectors
/// (such as `[I, 0, 0]` or `[P_0, I - P_0, 0]`) produced when eigenvalues coalesce.
///
/// # Input
///
/// * `proj` -- slice of three symmetric second-order tensors (`N = 4` or `N = 6`)
/// * `tol_idempotent` -- tolerance for idempotency error
/// * `tol_orthogonal` -- tolerance for orthogonality error
/// * `tol_complete` -- tolerance for completeness and unit-trace errors
/// * `verbose` -- prints per-rule pass/fail diagnostics when `true`
///
/// # Output
///
/// Returns a status integer `7wxyz` where `w`, `x`, `y`, `z` are `1` when rules 1–4 pass
/// and `0` otherwise. The value `71111` ([crate::OK_EIGENPROJ_RULES_RANK1]) indicates that
/// all four rules are satisfied.
///
/// # Panics
///
/// Panics if `N != 4 && N != 6` or `proj.len() != 3`.
///
/// # Examples
///
/// ```
/// use russell_tensor::{eigen_projectors_rank1, eigenprojector_rules_rank1, OK_EIGENPROJ_RULES_RANK1, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::identity();
///     let mut ll = [0.0; 3];
///     let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
///     eigen_projectors_rank1(&mut ll, &mut projs, &aa)?;
///     assert_eq!(
///         eigenprojector_rules_rank1(&projs, 1e-14, 1e-14, 1e-14, false),
///         OK_EIGENPROJ_RULES_RANK1
///     );
///     Ok(())
/// }
/// ```
pub fn eigenprojector_rules_rank1<const N: usize>(
    proj: &[Tensor2<N>],
    tol_idempotent: f64,
    tol_orthogonal: f64,
    tol_complete: f64,
    verbose: bool,
) -> usize {
    let (idem, orth, comp) = eval_projector_rules(proj, tol_idempotent, tol_orthogonal, tol_complete, verbose);
    let mut max_rank1 = 0.0;
    for p in proj {
        max_rank1 = f64::max(max_rank1, f64::abs(p.trace() - 1.0));
    }
    let rank1 = if max_rank1 < tol_complete { 1 } else { 0 };
    if verbose {
        print_rule("4. Rank-one", rank1 == 1, max_rank1, tol_complete);
    }
    70000 + idem * 1000 + orth * 100 + comp * 10 + rank1
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{eigen_octahedral, eigenprojector_rules, eigenprojector_rules_rank1};
    use crate::Tensor2;
    use crate::testing::{generate_eigen_problem, reference_eigendyads};
    use crate::{OK_EIGENPROJ_RULES, OK_EIGENPROJ_RULES_RANK1, SQRT_3, SQRT_3_BY_2};
    use russell_lab::approx_eq;

    #[test]
    fn eigen_octahedral_works() {
        // the following data corresponds to p = 1 and q = 3
        #[rustfmt::skip]
        let principal_stresses_and_lode = [
            ( 3.0          ,  0.0          ,  0.0          ,  1.0 ),
            ( 0.0          ,  3.0          ,  0.0          ,  1.0 ),
            ( 0.0          ,  0.0          ,  3.0          ,  1.0 ),
            ( 1.0 + SQRT_3 ,  1.0 - SQRT_3 ,  1.0          ,  0.0 ),
            ( 1.0 + SQRT_3 ,  1.0          ,  1.0 - SQRT_3 ,  0.0 ),
            ( 1.0          ,  1.0 + SQRT_3 ,  1.0 - SQRT_3 ,  0.0 ),
            ( 1.0 - SQRT_3 ,  1.0 + SQRT_3 ,  1.0          ,  0.0 ),
            ( 1.0          ,  1.0 - SQRT_3 ,  1.0 + SQRT_3 ,  0.0 ),
            ( 1.0 - SQRT_3 ,  1.0          ,  1.0 + SQRT_3 ,  0.0 ),
            ( 2.0          , -1.0          ,  2.0          , -1.0 ),
            ( 2.0          ,  2.0          , -1.0          , -1.0 ),
            (-1.0          ,  2.0          ,  2.0          , -1.0 ),
        ];
        for (sigma_1, sigma_2, sigma_3, lode_correct) in &principal_stresses_and_lode {
            let (ls1, ls2, ls3) = eigen_octahedral(&[*sigma_1, *sigma_2, *sigma_3]);
            let radius = f64::sqrt(ls3 * ls3 + ls1 * ls1);
            let distance = ls2;
            approx_eq(distance / SQRT_3, 1.0, 1e-15);
            approx_eq(radius * SQRT_3_BY_2, 3.0, 1e-15);
            if radius > 0.0 {
                let cos_theta = ls1 / radius;
                let lode = 4.0 * f64::powf(cos_theta, 3.0) - 3.0 * cos_theta;
                approx_eq(lode, *lode_correct, 1e-15);
            }
        }
    }

    #[test]
    fn eigenprojector_rules_with_reference_dyads_works() {
        const VERBOSE: bool = false;
        const TOL_IDEM: f64 = 1e-15;
        const TOL_ORTH: f64 = 1e-15;
        const TOL_COMP: f64 = 1e-15;
        let (names, data) = reference_eigendyads();
        for i in 0..names.len() {
            let dat = &data[i];
            if VERBOSE {
                println!("\n{}", "=".repeat(80));
                println!("{}", names[i]);
            }
            let (_, _, proj) = generate_eigen_problem(dat.ll[2], dat.ll[1], dat.ll[0]);
            let status = eigenprojector_rules(&proj, TOL_IDEM, TOL_ORTH, TOL_COMP, VERBOSE);
            if VERBOSE {
                println!("n_failed = {}", status)
            }
            assert_eq!(status, OK_EIGENPROJ_RULES);
        }
    }

    #[test]
    fn eigenprojector_rules_works() {
        const VERBOSE: bool = true;
        let tol_idem = 1e-15;
        let tol_orth = 1e-15;
        let tol_comp = 1e-15;

        // correct projectors
        let dyad0 = [
            [4.0 / 9.0, -4.0 / 9.0, 2.0 / 9.0],
            [-4.0 / 9.0, 4.0 / 9.0, -2.0 / 9.0],
            [2.0 / 9.0, -2.0 / 9.0, 1.0 / 9.0],
        ];
        // n1 ⊗ n1 associated with λ1 = 4
        let dyad1 = [
            [4.0 / 9.0, 2.0 / 9.0, -4.0 / 9.0],
            [2.0 / 9.0, 1.0 / 9.0, -2.0 / 9.0],
            [-4.0 / 9.0, -2.0 / 9.0, 4.0 / 9.0],
        ];
        // n2 ⊗ n2 associated with λ2 = 2
        let dyad2 = [
            [1.0 / 9.0, 2.0 / 9.0, 2.0 / 9.0],
            [2.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0],
            [2.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0],
        ];
        let p0 = Tensor2::<6>::from_std_matrix(&dyad0).unwrap();
        let p1 = Tensor2::<6>::from_std_matrix(&dyad1).unwrap();
        let p2 = Tensor2::<6>::from_std_matrix(&dyad2).unwrap();
        let zero = Tensor2::<6>::new();
        let wrong = Tensor2::<6>::from_std_matrix(&[
            [1.0, 1.0, 0.0], // 1
            [1.0, 1.0, 0.0], // 2
            [0.0, 0.0, 0.0], // 3
        ])
        .unwrap();

        let proj = [p0.clone(), p1.clone(), p2.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, tol_comp, VERBOSE);
        println!("Case 111: {}\n", status);
        assert_eq!(status, OK_EIGENPROJ_RULES);

        let proj = [p0.clone(), p0.clone(), p2.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, tol_comp, VERBOSE);
        println!("Case 100: {}\n", status);
        assert_eq!(status, 7100);

        let proj = [p0.clone(), p1.clone(), zero.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, tol_comp, VERBOSE);
        println!("Case 110: {}\n", status);
        assert_eq!(status, 7110);

        let proj = [p0.clone(), p1.clone(), wrong.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, tol_comp, VERBOSE);
        println!("Case 000: {}\n", status);
        assert_eq!(status, 7000);

        let mut q0 = p0.clone();
        q0.scale(2.0);
        let proj = [q0.clone(), p1.clone(), zero.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, tol_comp, VERBOSE);
        println!("Case 010: {}\n", status);
        assert_eq!(status, 7010);

        let mut q1 = p1.clone();
        q1.update(-1.0, &p0); // q1 -= p0
        let proj = [q0.clone(), q1.clone(), p2.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, tol_comp, VERBOSE);
        println!("Case 001: {}\n", status);
        assert_eq!(status, 7001);
    }

    #[test]
    fn eigenprojector_rules_with_loose_tol_behaves_as_expected() {
        const VERBOSE: bool = true;
        const TOO_BIG: f64 = 10.0;
        let tol_idem = 1e-15;
        let tol_orth = 1e-15;

        // correct projectors
        let dyad0 = [
            [4.0 / 9.0, -4.0 / 9.0, 2.0 / 9.0],
            [-4.0 / 9.0, 4.0 / 9.0, -2.0 / 9.0],
            [2.0 / 9.0, -2.0 / 9.0, 1.0 / 9.0],
        ];
        // n1 ⊗ n1 associated with λ1 = 4
        let dyad1 = [
            [4.0 / 9.0, 2.0 / 9.0, -4.0 / 9.0],
            [2.0 / 9.0, 1.0 / 9.0, -2.0 / 9.0],
            [-4.0 / 9.0, -2.0 / 9.0, 4.0 / 9.0],
        ];
        // n2 ⊗ n2 associated with λ2 = 2
        let dyad2 = [
            [1.0 / 9.0, 2.0 / 9.0, 2.0 / 9.0],
            [2.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0],
            [2.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0],
        ];
        let p0 = Tensor2::<6>::from_std_matrix(&dyad0).unwrap();
        let p1 = Tensor2::<6>::from_std_matrix(&dyad1).unwrap();
        let p2 = Tensor2::<6>::from_std_matrix(&dyad2).unwrap();
        let zero = Tensor2::<6>::new();

        let proj = [p0.clone(), p0.clone(), p2.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, TOO_BIG, VERBOSE);
        println!("Case 101: {}\n", status);
        assert_eq!(status, 7101);

        let mut q0 = p0.clone();
        q0.scale(2.0);
        let proj = [q0.clone(), p1.clone(), zero.clone()];
        let status = eigenprojector_rules(&proj, tol_idem, tol_orth, TOO_BIG, VERBOSE);
        println!("Case 011: {}\n", status);
        assert_eq!(status, 7011);
    }

    #[test]
    fn eigenprojector_rules_4d_works() {
        const VERBOSE: bool = true;
        const TOL: f64 = 1e-14;
        // 30-degree rotated in-plane orthonormal triad + out-of-plane e2 ⊗ e2
        let theta = std::f64::consts::FRAC_PI_6;
        let (s, c) = theta.sin_cos();
        let p0 = Tensor2::<4>::from_std_matrix(&[[c * c, c * s, 0.0], [c * s, s * s, 0.0], [0.0, 0.0, 0.0]]).unwrap();
        let p1 = Tensor2::<4>::from_std_matrix(&[[s * s, -c * s, 0.0], [-c * s, c * c, 0.0], [0.0, 0.0, 0.0]]).unwrap();
        let p2 = Tensor2::<4>::from_std_matrix(&[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();

        let proj = [p0.clone(), p1.clone(), p2.clone()];
        assert_eq!(eigenprojector_rules(&proj, TOL, TOL, TOL, VERBOSE), OK_EIGENPROJ_RULES);
        assert_eq!(eigenprojector_rules_rank1(&proj, TOL, TOL, TOL, VERBOSE), OK_EIGENPROJ_RULES_RANK1);

        // merged hydrostatic [I, 0, 0] satisfies eigenprojector_rules but fails rank-one
        let id = Tensor2::<4>::identity();
        let zero = Tensor2::<4>::new();
        let merged = [id, zero.clone(), zero];
        assert_eq!(eigenprojector_rules(&merged, TOL, TOL, TOL, VERBOSE), OK_EIGENPROJ_RULES);
        assert_eq!(eigenprojector_rules_rank1(&merged, TOL, TOL, TOL, VERBOSE), 71110);
    }

    #[test]
    fn eigenprojector_rules_rank1_works() {
        const VERBOSE: bool = true;
        const TOL: f64 = 1e-14;

        let p0 = Tensor2::<6>::from_std_matrix(&[
            [4.0 / 9.0, -4.0 / 9.0, 2.0 / 9.0],
            [-4.0 / 9.0, 4.0 / 9.0, -2.0 / 9.0],
            [2.0 / 9.0, -2.0 / 9.0, 1.0 / 9.0],
        ])
        .unwrap();
        let p1 = Tensor2::<6>::from_std_matrix(&[
            [4.0 / 9.0, 2.0 / 9.0, -4.0 / 9.0],
            [2.0 / 9.0, 1.0 / 9.0, -2.0 / 9.0],
            [-4.0 / 9.0, -2.0 / 9.0, 4.0 / 9.0],
        ])
        .unwrap();
        let p2 = Tensor2::<6>::from_std_matrix(&[
            [1.0 / 9.0, 2.0 / 9.0, 2.0 / 9.0],
            [2.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0],
            [2.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0],
        ])
        .unwrap();
        let zero = Tensor2::<6>::new();
        let id = Tensor2::<6>::identity();
        let wrong = Tensor2::<6>::from_std_matrix(&[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]).unwrap();

        // valid rank-one triad
        let proj = [p0.clone(), p1.clone(), p2.clone()];
        assert_eq!(eigenprojector_rules_rank1(&proj, TOL, TOL, TOL, VERBOSE), OK_EIGENPROJ_RULES_RANK1);

        // merged hydrostatic Sylvester [I, 0, 0]
        let merged_triple = [id.clone(), zero.clone(), zero.clone()];
        assert_eq!(eigenprojector_rules_rank1(&merged_triple, TOL, TOL, TOL, VERBOSE), 71110);

        // merged double-coalescent [P0, I - P0, 0]
        let mut p12 = id;
        p12.update(-1.0, &p0);
        let merged_double = [p0.clone(), p12, zero.clone()];
        assert_eq!(eigenprojector_rules_rank1(&merged_double, TOL, TOL, TOL, VERBOSE), 71110);

        // duplicate unit-trace slot fails orthogonality and completeness, passes idempotency and rank-one
        let dup = [p0.clone(), p0.clone(), p2];
        assert_eq!(eigenprojector_rules_rank1(&dup, TOL, TOL, TOL, VERBOSE), 71001);

        // non-unit-trace slot failing all four rules
        let fail_all = [p0, p1, wrong];
        assert_eq!(eigenprojector_rules_rank1(&fail_all, TOL, TOL, TOL, VERBOSE), 70000);
    }

    #[test]
    #[should_panic(expected = "the tensor must be symmetric with N = 4 or N = 6")]
    fn eigenprojector_rules_panics_on_n9() {
        let proj = [Tensor2::<9>::new(), Tensor2::<9>::new(), Tensor2::<9>::new()];
        let _ = eigenprojector_rules(&proj, 1e-15, 1e-15, 1e-15, false);
    }

    #[test]
    #[should_panic(expected = "the tensor must be symmetric with N = 4 or N = 6")]
    fn eigenprojector_rules_rank1_panics_on_n9() {
        let proj = [Tensor2::<9>::new(), Tensor2::<9>::new(), Tensor2::<9>::new()];
        let _ = eigenprojector_rules_rank1(&proj, 1e-15, 1e-15, 1e-15, false);
    }

    #[test]
    #[should_panic(expected = "three eigenprojectors are required")]
    fn eigenprojector_rules_panics_on_wrong_len() {
        let proj = [Tensor2::<6>::new(), Tensor2::<6>::new()];
        let _ = eigenprojector_rules(&proj, 1e-15, 1e-15, 1e-15, false);
    }
}
