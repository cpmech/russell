use crate::StrError;
use crate::{Tensor2, Tensor4, TensorOp};
use crate::{eigen_projectors_sorted, spectral_hessian_t2};

/// Cyclic / Kelvin-Mandel shear-pair ordering matching `spectral_hessian_t2`
const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

/// Reconstructs a symmetric second-order tensor from spectral values and rank-one eigenprojectors
#[inline]
fn reconstruct<const N: usize>(res: &mut Tensor2<N>, vals: &[f64; 3], projs: &[Tensor2<N>; 3]) {
    for m in 0..N {
        res.vec[m] = vals[0] * projs[0].vec[m] + vals[1] * projs[1].vec[m] + vals[2] * projs[2].vec[m];
    }
}

/// Assembles `alpha * ∂f(A)/∂A` for a scalar isotropic tensor function via `spectral_hessian_t2`
#[inline]
fn assemble_iso_deriv<const N: usize>(dd: &mut Tensor4<N>, op: TensorOp, alpha: f64, projs: &[Tensor2<N>; 3], dfs: &[f64; 3], ee: &[f64; 3]) {
    let dd_mat = [[alpha * dfs[0], 0.0, 0.0], [0.0, alpha * dfs[1], 0.0], [0.0, 0.0, alpha * dfs[2]]];
    let ee_scaled = [alpha * ee[0], alpha * ee[1], alpha * ee[2]];
    spectral_hessian_t2(dd, op, projs, &dd_mat, &ee_scaled);
}

/// Cancellation-free divided difference `(exp(li) - exp(lj)) / (li - lj)`
#[inline]
fn dd_exp(li: f64, lj: f64) -> f64 {
    let (hi, lo) = if li >= lj { (li, lj) } else { (lj, li) };
    let h = 0.5 * (hi - lo);
    if h < 1e-4 {
        let mid = 0.5 * (hi + lo);
        let h2 = h * h;
        mid.exp() * (1.0 + h2 * (1.0 / 6.0 + h2 / 120.0))
    } else {
        let d = lo - hi;
        hi.exp() * (-d.exp_m1()) / (hi - lo)
    }
}

/// Cancellation-free divided difference `(ln(li) - ln(lj)) / (li - lj)` for `li > 0, lj > 0`
#[inline]
fn dd_ln(li: f64, lj: f64) -> f64 {
    let (hi, lo) = if li >= lj { (li, lj) } else { (lj, li) };
    let mid = 0.5 * hi + 0.5 * lo;
    let half_d = 0.5 * hi - 0.5 * lo;
    let r = half_d / mid;
    if r < 1e-4 {
        let r2 = r * r;
        (1.0 / mid) * (1.0 + r2 * (1.0 / 3.0 + r2 * 0.2))
    } else if lo > hi * 1e-150 {
        let d = hi - lo;
        (d / lo).ln_1p() / d
    } else {
        (hi.ln() - lo.ln()) / (hi - lo)
    }
}

/// Evaluates an isotropic tensor function of a symmetric second-order tensor
///
/// Given a symmetric second-order tensor `A` (`N = 4` or `N = 6`) with spectral decomposition
/// `A = Σₐ λₐ Pₐ`, this function computes:
///
/// ```text
///        2
/// f(A) = Σ  f(λₐ) Pₐ
///       a=0
/// ```
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `f(A)` (overwritten)
///
/// # Input
///
/// * `aa` -- symmetric second-order tensor (`N = 4` or `N = 6`)
/// * `f` -- scalar function applied to each eigenvalue
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `aa` contains non-finite values, or if the
/// eigensolver fails to converge (see [eigen_projectors_sorted]).
///
/// # Examples
///
/// ```
/// use russell_tensor::{isotropic_fn_t2, t2_approx_eq, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::from_std_matrix(&[
///         [2.0, 1.0, 0.0],
///         [1.0, 2.0, 0.0],
///         [0.0, 0.0, 3.0],
///     ])?;
///     let mut res = Tensor2::<6>::new();
///     isotropic_fn_t2(&mut res, &aa, |x| x * x)?;
///
///     // A² computed directly
///     let expected = Tensor2::<6>::from_std_matrix(&[
///         [5.0, 4.0, 0.0],
///         [4.0, 5.0, 0.0],
///         [0.0, 0.0, 9.0],
///     ])?;
///     t2_approx_eq(&res, &expected, 1e-14);
///     Ok(())
/// }
/// ```
pub fn isotropic_fn_t2<const N: usize, F>(res: &mut Tensor2<N>, aa: &Tensor2<N>, f: F) -> Result<(), StrError>
where
    F: Fn(f64) -> f64,
{
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;
    let vals = [f(ll[0]), f(ll[1]), f(ll[2])];
    reconstruct(res, &vals, &projs);
    Ok(())
}

/// Evaluates an isotropic tensor function and its fourth-order Fréchet derivative
///
/// Given a symmetric second-order tensor `A` (`N = 4` or `N = 6`), computes `f(A)` into `res`
/// and assembles `α ∂f(A)/∂A` into `dd` via [spectral_hessian_t2]:
///
/// ```text
/// ∂f(A)     2                     1
/// ─────  =  Σ  f'(λᵢ) Pᵢ ⊗ Pᵢ  +  ─  Σ       Eᵢⱼ qsd(Pᵢ, Pⱼ)
///  ∂A      i=0                    2 (i,j)∈PAIRS
/// ```
///
/// where `Eᵢⱼ = (f(λᵢ) - f(λⱼ)) / (λᵢ - λⱼ)` for distinct eigenvalues and the midpoint
/// derivative `0.5 * (f'(λᵢ) + f'(λⱼ))` when `|λᵢ - λⱼ| <= 1e-7 * max(1, max(|λᵢ|, |λⱼ|))`.
///
/// For `exp`, `ln`, `sqrt`, and `pow`, prefer [deriv_t2_exp], [deriv_t2_ln], [deriv_t2_sqrt],
/// and [deriv_t2_pow], which use cancellation-free analytical divided differences.
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `f(A)` (overwritten)
/// * `dd` -- fourth-order tensor receiving `α ∂f(A)/∂A` ([TensorOp::Set] / [crate::SET]
///   overwrites, [TensorOp::Add] / [crate::ADD] accumulates)
///
/// # Input
///
/// * `op` -- operation selector: [TensorOp::Set] (`SET`) or [TensorOp::Add] (`ADD`)
/// * `alpha` -- scalar multiplier `α` applied to `∂f(A)/∂A`
/// * `aa` -- symmetric second-order tensor (`N = 4` or `N = 6`)
/// * `f` -- scalar function `f(λ)`
/// * `df` -- scalar derivative `f'(λ)`
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `alpha` or `aa` contains non-finite values,
/// or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{
///     deriv_isotropic_fn_t2, deriv_squared_tensor_sym, t4_approx_eq, SET, StrError, Tensor2, Tensor4,
/// };
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::from_std_matrix(&[
///         [2.0, 0.5, -0.3],
///         [0.5, 1.5, 0.4],
///         [-0.3, 0.4, 3.0],
///     ])?;
///     let mut res = Tensor2::<6>::new();
///     let mut dd = Tensor4::<6>::new();
///     deriv_isotropic_fn_t2(&mut res, &mut dd, SET, 1.0, &aa, |x| x * x, |x| 2.0 * x)?;
///
///     let mut expected = Tensor4::<6>::new();
///     deriv_squared_tensor_sym(&mut expected, &aa);
///     t4_approx_eq(&dd, &expected, 1e-13);
///     Ok(())
/// }
/// ```
pub fn deriv_isotropic_fn_t2<const N: usize, F, DF>(
    res: &mut Tensor2<N>,
    dd: &mut Tensor4<N>,
    op: TensorOp,
    alpha: f64,
    aa: &Tensor2<N>,
    f: F,
    df: DF,
) -> Result<(), StrError>
where
    F: Fn(f64) -> f64,
    DF: Fn(f64) -> f64,
{
    if !alpha.is_finite() {
        return Err("alpha must be finite");
    }
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;

    let vals = [f(ll[0]), f(ll[1]), f(ll[2])];
    let dfs = [df(ll[0]), df(ll[1]), df(ll[2])];
    reconstruct(res, &vals, &projs);

    let mut ee = [0.0; 3];
    for (k, &(i, j)) in PAIRS.iter().enumerate() {
        let diff = ll[i] - ll[j];
        let scale = f64::max(1.0, f64::max(ll[i].abs(), ll[j].abs()));
        ee[k] = if diff.abs() <= 1e-7 * scale {
            0.5 * (dfs[i] + dfs[j])
        } else {
            (vals[i] - vals[j]) / diff
        };
    }

    assemble_iso_deriv(dd, op, alpha, &projs, &dfs, &ee);
    Ok(())
}

/// Computes the tensor exponential `exp(A)` of a symmetric second-order tensor
///
/// ```text
///          2
/// exp(A) = Σ  exp(λₐ) Pₐ
///         a=0
/// ```
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `exp(A)` (overwritten)
///
/// # Input
///
/// * `aa` -- symmetric second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `alpha` or `aa` contains non-finite values,
/// or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{t2_approx_eq, t2_exp, t2_ln, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::from_std_matrix(&[
///         [0.3, 0.2, -0.1],
///         [0.2, -0.4, 0.15],
///         [-0.1, 0.15, 0.5],
///     ])?;
///     let mut ea = Tensor2::<6>::new();
///     let mut back = Tensor2::<6>::new();
///     t2_exp(&mut ea, &aa)?;
///     t2_ln(&mut back, &ea)?;
///     t2_approx_eq(&back, &aa, 1e-14);
///     Ok(())
/// }
/// ```
pub fn t2_exp<const N: usize>(res: &mut Tensor2<N>, aa: &Tensor2<N>) -> Result<(), StrError> {
    isotropic_fn_t2(res, aa, f64::exp)
}

/// Computes the scaled tensor exponential `exp(α A)` of a symmetric second-order tensor
///
/// Evaluates the spectral decomposition of `A` once and reconstructs:
///
/// ```text
///            2
/// exp(α A) = Σ  exp(α λₐ) Pₐ
///           a=0
/// ```
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `exp(α A)` (overwritten)
///
/// # Input
///
/// * `alpha` -- finite scalar multiplier `α` (e.g. `2.0` for `b = exp(2 ε)` in Hencky elasticity)
/// * `aa` -- symmetric second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `alpha` or `aa` contains non-finite values,
/// or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{t2_approx_eq, t2_exp_scaled, t2_ln, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let eps = Tensor2::<6>::from_std_matrix(&[
///         [0.2, 0.1, -0.05],
///         [0.1, -0.15, 0.08],
///         [-0.05, 0.08, 0.1],
///     ])?;
///     let mut bb = Tensor2::<6>::new();
///     let mut ln_bb = Tensor2::<6>::new();
///     t2_exp_scaled(&mut bb, 2.0, &eps)?;
///     t2_ln(&mut ln_bb, &bb)?;
///     let mut two_eps = Tensor2::<6>::new();
///     two_eps.set_tensor(2.0, &eps);
///     t2_approx_eq(&ln_bb, &two_eps, 1e-14);
///     Ok(())
/// }
/// ```
pub fn t2_exp_scaled<const N: usize>(res: &mut Tensor2<N>, alpha: f64, aa: &Tensor2<N>) -> Result<(), StrError> {
    if !alpha.is_finite() {
        return Err("alpha must be finite");
    }
    isotropic_fn_t2(res, aa, |x| (alpha * x).exp())
}

/// Computes the tensor exponential `exp(A)` and its exact fourth-order Fréchet derivative
///
/// Evaluates `exp(A)` into `res` and assembles `α ∂exp(A)/∂A` into `dd` using a
/// cancellation-free analytical divided difference for `(exp(λᵢ) - exp(λⱼ)) / (λᵢ - λⱼ)`.
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `exp(A)` (overwritten)
/// * `dd` -- fourth-order tensor receiving `α ∂exp(A)/∂A` ([TensorOp::Set] / [crate::SET]
///   overwrites, [TensorOp::Add] / [crate::ADD] accumulates)
///
/// # Input
///
/// * `op` -- operation selector: [TensorOp::Set] (`SET`) or [TensorOp::Add] (`ADD`)
/// * `alpha` -- scalar multiplier `α`
/// * `aa` -- symmetric second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `alpha` or `aa` contains non-finite values,
/// or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{
///     deriv_t2_exp, deriv_t2_ln, t4_approx_eq, t4_ddot_t4, SET, StrError, Tensor2, Tensor4,
/// };
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::from_std_matrix(&[
///         [0.4, 0.1, -0.2],
///         [0.1, -0.3, 0.25],
///         [-0.2, 0.25, 0.2],
///     ])?;
///     let mut ea = Tensor2::<6>::new();
///     let mut dexp = Tensor4::<6>::new();
///     deriv_t2_exp(&mut ea, &mut dexp, SET, 1.0, &aa)?;
///
///     let mut ln_ea = Tensor2::<6>::new();
///     let mut dln = Tensor4::<6>::new();
///     deriv_t2_ln(&mut ln_ea, &mut dln, SET, 1.0, &ea)?;
///
///     // Chain rule: ∂ln(exp(A))/∂exp(A) : ∂exp(A)/∂A = Iˢʸᵐ
///     let mut eye = Tensor4::<6>::new();
///     t4_ddot_t4(&mut eye, SET, 1.0, &dln, &dexp);
///     t4_approx_eq(&eye, &Tensor4::<6>::constant_pp_sym(), 1e-13);
///     Ok(())
/// }
/// ```
pub fn deriv_t2_exp<const N: usize>(res: &mut Tensor2<N>, dd: &mut Tensor4<N>, op: TensorOp, alpha: f64, aa: &Tensor2<N>) -> Result<(), StrError> {
    if !alpha.is_finite() {
        return Err("alpha must be finite");
    }
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;

    let vals = [ll[0].exp(), ll[1].exp(), ll[2].exp()];
    reconstruct(res, &vals, &projs);

    let ee = [dd_exp(ll[0], ll[1]), dd_exp(ll[1], ll[2]), dd_exp(ll[2], ll[0])];
    assemble_iso_deriv(dd, op, alpha, &projs, &vals, &ee);
    Ok(())
}

/// Computes the tensor natural logarithm `ln(A)` of a symmetric positive-definite second-order tensor
///
/// ```text
///         2
/// ln(A) = Σ  ln(λₐ) Pₐ    (λₐ > 0)
///        a=0
/// ```
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `ln(A)` (overwritten)
///
/// # Input
///
/// * `aa` -- symmetric positive-definite second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `aa` contains non-finite values, if any
/// eigenvalue is `<= 0`, or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{t2_approx_eq, t2_exp, t2_ln, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let cc = Tensor2::<4>::from_std_matrix(&[
///         [2.25, 0.5, 0.0],
///         [0.5, 1.0, 0.0],
///         [0.0, 0.0, 1.0],
///     ])?;
///     let mut ln_c = Tensor2::<4>::new();
///     let mut back = Tensor2::<4>::new();
///     t2_ln(&mut ln_c, &cc)?;
///     t2_exp(&mut back, &ln_c)?;
///     t2_approx_eq(&back, &cc, 1e-14);
///     Ok(())
/// }
/// ```
pub fn t2_ln<const N: usize>(res: &mut Tensor2<N>, aa: &Tensor2<N>) -> Result<(), StrError> {
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;
    if ll[2] <= 0.0 {
        return Err("all eigenvalues must be strictly positive");
    }
    let vals = [ll[0].ln(), ll[1].ln(), ll[2].ln()];
    reconstruct(res, &vals, &projs);
    Ok(())
}

/// Computes the tensor natural logarithm `ln(A)` and its exact fourth-order Fréchet derivative
///
/// Evaluates `ln(A)` into `res` and assembles `α ∂ln(A)/∂A` into `dd` using a
/// cancellation-free analytical divided difference for `(ln(λᵢ) - ln(λⱼ)) / (λᵢ - λⱼ)`.
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `ln(A)` (overwritten)
/// * `dd` -- fourth-order tensor receiving `α ∂ln(A)/∂A` ([TensorOp::Set] / [crate::SET]
///   overwrites, [TensorOp::Add] / [crate::ADD] accumulates)
///
/// # Input
///
/// * `op` -- operation selector: [TensorOp::Set] (`SET`) or [TensorOp::Add] (`ADD`)
/// * `alpha` -- scalar multiplier `α`
/// * `aa` -- symmetric positive-definite second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `aa` contains non-finite values, if any
/// eigenvalue is `<= 0`, or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{deriv_t2_ln, t4_approx_eq, SET, StrError, Tensor2, Tensor4};
///
/// fn main() -> Result<(), StrError> {
///     // At A = I, ln(I) = 0 and ∂ln(A)/∂A|_{A=I} = Iˢʸᵐ
///     let eye2 = Tensor2::<6>::identity();
///     let mut ln_eye = Tensor2::<6>::new();
///     let mut dln = Tensor4::<6>::new();
///     deriv_t2_ln(&mut ln_eye, &mut dln, SET, 1.0, &eye2)?;
///     assert!(ln_eye.norm() < 1e-15);
///     t4_approx_eq(&dln, &Tensor4::<6>::constant_pp_sym(), 1e-15);
///     Ok(())
/// }
/// ```
pub fn deriv_t2_ln<const N: usize>(res: &mut Tensor2<N>, dd: &mut Tensor4<N>, op: TensorOp, alpha: f64, aa: &Tensor2<N>) -> Result<(), StrError> {
    if !alpha.is_finite() {
        return Err("alpha must be finite");
    }
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;
    if ll[2] <= 0.0 {
        return Err("all eigenvalues must be strictly positive");
    }

    let vals = [ll[0].ln(), ll[1].ln(), ll[2].ln()];
    let dfs = [1.0 / ll[0], 1.0 / ll[1], 1.0 / ll[2]];
    reconstruct(res, &vals, &projs);

    let ee = [dd_ln(ll[0], ll[1]), dd_ln(ll[1], ll[2]), dd_ln(ll[2], ll[0])];
    assemble_iso_deriv(dd, op, alpha, &projs, &dfs, &ee);
    Ok(())
}

/// Computes the principal square root `√A` of a symmetric positive semi-definite second-order tensor
///
/// ```text
///        2
/// √A  =  Σ  √λₐ Pₐ    (λₐ ≥ 0)
///       a=0
/// ```
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `√A` (overwritten)
///
/// # Input
///
/// * `aa` -- symmetric positive semi-definite second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `aa` contains non-finite values, if any
/// eigenvalue is `< 0`, or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{t2_approx_eq, t2_matmul, t2_sqrt, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let cc = Tensor2::<6>::from_std_matrix(&[
///         [2.0, 0.6, -0.2],
///         [0.6, 1.5, 0.3],
///         [-0.2, 0.3, 1.8],
///     ])?;
///     let mut uu = Tensor2::<6>::new();
///     t2_sqrt(&mut uu, &cc)?;
///
///     let mut uu_sq = Tensor2::<6>::new();
///     t2_matmul(&mut uu_sq, 1.0, &uu, false, &uu, false)?;
///     t2_approx_eq(&uu_sq, &cc, 1e-14);
///     Ok(())
/// }
/// ```
pub fn t2_sqrt<const N: usize>(res: &mut Tensor2<N>, aa: &Tensor2<N>) -> Result<(), StrError> {
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;
    if ll[2] < 0.0 {
        return Err("all eigenvalues must be non-negative");
    }
    let vals = [ll[0].sqrt(), ll[1].sqrt(), ll[2].sqrt()];
    reconstruct(res, &vals, &projs);
    Ok(())
}

/// Computes the principal square root `√A` and its exact fourth-order Fréchet derivative
///
/// Evaluates `√A` into `res` and assembles `α ∂(√A)/∂A` into `dd` using the exact
/// cancellation-free identity `(√λᵢ - √λⱼ) / (λᵢ - λⱼ) = 1 / (√λᵢ + √λⱼ)`.
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `√A` (overwritten)
/// * `dd` -- fourth-order tensor receiving `α ∂(√A)/∂A` ([TensorOp::Set] / [crate::SET]
///   overwrites, [TensorOp::Add] / [crate::ADD] accumulates)
///
/// # Input
///
/// * `op` -- operation selector: [TensorOp::Set] (`SET`) or [TensorOp::Add] (`ADD`)
/// * `alpha` -- scalar multiplier `α`
/// * `aa` -- symmetric positive-definite second-order tensor (`N = 4` or `N = 6`)
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `aa` contains non-finite values, if any
/// eigenvalue is `<= 0`, or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{
///     deriv_squared_tensor_sym, deriv_t2_sqrt, t4_approx_eq, t4_ddot_t4, SET, StrError, Tensor2, Tensor4,
/// };
///
/// fn main() -> Result<(), StrError> {
///     let cc = Tensor2::<6>::from_std_matrix(&[
///         [2.5, 0.4, -0.3],
///         [0.4, 1.8, 0.2],
///         [-0.3, 0.2, 1.4],
///     ])?;
///     let mut uu = Tensor2::<6>::new();
///     let mut du_dc = Tensor4::<6>::new();
///     deriv_t2_sqrt(&mut uu, &mut du_dc, SET, 1.0, &cc)?;
///
///     // Chain rule: ∂(U²)/∂U : ∂U/∂C = Iˢʸᵐ
///     let mut dc_du = Tensor4::<6>::new();
///     deriv_squared_tensor_sym(&mut dc_du, &uu);
///     let mut eye = Tensor4::<6>::new();
///     t4_ddot_t4(&mut eye, SET, 1.0, &dc_du, &du_dc);
///     t4_approx_eq(&eye, &Tensor4::<6>::constant_pp_sym(), 1e-13);
///     Ok(())
/// }
/// ```
pub fn deriv_t2_sqrt<const N: usize>(res: &mut Tensor2<N>, dd: &mut Tensor4<N>, op: TensorOp, alpha: f64, aa: &Tensor2<N>) -> Result<(), StrError> {
    if !alpha.is_finite() {
        return Err("alpha must be finite");
    }
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;
    if ll[2] <= 0.0 {
        return Err("all eigenvalues must be strictly positive");
    }

    let vals = [ll[0].sqrt(), ll[1].sqrt(), ll[2].sqrt()];
    let dfs = [0.5 / vals[0], 0.5 / vals[1], 0.5 / vals[2]];
    reconstruct(res, &vals, &projs);

    let ee = [1.0 / (vals[0] + vals[1]), 1.0 / (vals[1] + vals[2]), 1.0 / (vals[2] + vals[0])];
    assemble_iso_deriv(dd, op, alpha, &projs, &dfs, &ee);
    Ok(())
}

/// Computes the real power `A^p` of a symmetric positive-definite second-order tensor
///
/// ```text
///        2
/// A^p =  Σ  λₐ^p Pₐ    (λₐ > 0, p ∈ ℝ)
///       a=0
/// ```
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `A^p` (overwritten)
///
/// # Input
///
/// * `aa` -- symmetric positive-definite second-order tensor (`N = 4` or `N = 6`)
/// * `p` -- real exponent
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `p` or `aa` contains non-finite values, if any
/// eigenvalue is `<= 0`, or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{t2_approx_eq, t2_pow, StrError, Tensor2};
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::from_std_matrix(&[
///         [3.0, 0.5, -0.2],
///         [0.5, 2.0, 0.4],
///         [-0.2, 0.4, 2.5],
///     ])?;
///     let mut aa_inv_pow = Tensor2::<6>::new();
///     t2_pow(&mut aa_inv_pow, &aa, -1.0)?;
///
///     let mut aa_inv = Tensor2::<6>::new();
///     aa.inverse(&mut aa_inv, 1e-12);
///     t2_approx_eq(&aa_inv_pow, &aa_inv, 1e-14);
///     Ok(())
/// }
/// ```
pub fn t2_pow<const N: usize>(res: &mut Tensor2<N>, aa: &Tensor2<N>, p: f64) -> Result<(), StrError> {
    if !p.is_finite() {
        return Err("exponent must be finite");
    }
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;
    if ll[2] <= 0.0 {
        return Err("all eigenvalues must be strictly positive");
    }
    let vals = [ll[0].powf(p), ll[1].powf(p), ll[2].powf(p)];
    reconstruct(res, &vals, &projs);
    Ok(())
}

/// Computes the real power `A^p` and its exact fourth-order Fréchet derivative
///
/// Evaluates `A^p` into `res` and assembles `α ∂(A^p)/∂A` into `dd` using the
/// cancellation-free analytical factorization:
///
/// ```text
/// λᵢ^p - λⱼ^p       exp(p ln λᵢ) - exp(p ln λⱼ)   ln λᵢ - ln λⱼ
/// ─────────── = p · ─────────────────────────── · ─────────────
///   λᵢ - λⱼ              p ln λᵢ - p ln λⱼ           λᵢ - λⱼ
/// ```
///
/// which remains accurate to machine precision for all real exponents `p` (including `p = 0`,
/// negative exponents, and fractional exponents) and all coalescent or near-coalescent
/// eigenvalue pairs.
///
/// # Output
///
/// * `res` -- symmetric second-order tensor receiving `A^p` (overwritten)
/// * `dd` -- fourth-order tensor receiving `α ∂(A^p)/∂A` ([TensorOp::Set] / [crate::SET]
///   overwrites, [TensorOp::Add] / [crate::ADD] accumulates)
///
/// # Input
///
/// * `op` -- operation selector: [TensorOp::Set] (`SET`) or [TensorOp::Add] (`ADD`)
/// * `alpha` -- scalar multiplier `α`
/// * `aa` -- symmetric positive-definite second-order tensor (`N = 4` or `N = 6`)
/// * `p` -- real exponent
///
/// # Errors
///
/// Returns an error if `N` is not `4` or `6`, if `aa` contains non-finite values, if any
/// eigenvalue is `<= 0`, or if the eigensolver fails to converge.
///
/// # Examples
///
/// ```
/// use russell_tensor::{
///     deriv_inverse_tensor_sym, deriv_t2_pow, t4_approx_eq, SET, StrError, Tensor2, Tensor4,
/// };
///
/// fn main() -> Result<(), StrError> {
///     let aa = Tensor2::<6>::from_std_matrix(&[
///         [3.0, 0.5, -0.2],
///         [0.5, 2.0, 0.4],
///         [-0.2, 0.4, 2.5],
///     ])?;
///     let mut res = Tensor2::<6>::new();
///     let mut dd = Tensor4::<6>::new();
///     deriv_t2_pow(&mut res, &mut dd, SET, 1.0, &aa, -1.0)?;
///
///     let mut expected = Tensor4::<6>::new();
///     deriv_inverse_tensor_sym(&mut expected, &res);
///     t4_approx_eq(&dd, &expected, 1e-13);
///     Ok(())
/// }
/// ```
pub fn deriv_t2_pow<const N: usize>(
    res: &mut Tensor2<N>,
    dd: &mut Tensor4<N>,
    op: TensorOp,
    alpha: f64,
    aa: &Tensor2<N>,
    p: f64,
) -> Result<(), StrError> {
    if !alpha.is_finite() {
        return Err("alpha must be finite");
    }
    if !p.is_finite() {
        return Err("exponent must be finite");
    }
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<N>::new(), Tensor2::<N>::new(), Tensor2::<N>::new()];
    eigen_projectors_sorted(&mut ll, &mut projs, aa)?;
    if ll[2] <= 0.0 {
        return Err("all eigenvalues must be strictly positive");
    }

    if p == 0.0 {
        reconstruct(res, &[1.0, 1.0, 1.0], &projs);
        assemble_iso_deriv(dd, op, alpha, &projs, &[0.0; 3], &[0.0; 3]);
        return Ok(());
    }

    let vals = [ll[0].powf(p), ll[1].powf(p), ll[2].powf(p)];
    let dfs = [p * vals[0] / ll[0], p * vals[1] / ll[1], p * vals[2] / ll[2]];
    reconstruct(res, &vals, &projs);

    let pln = [p * ll[0].ln(), p * ll[1].ln(), p * ll[2].ln()];
    let ee = [
        p * dd_exp(pln[0], pln[1]) * dd_ln(ll[0], ll[1]),
        p * dd_exp(pln[1], pln[2]) * dd_ln(ll[1], ll[2]),
        p * dd_exp(pln[2], pln[0]) * dd_ln(ll[2], ll[0]),
    ];
    assemble_iso_deriv(dd, op, alpha, &projs, &dfs, &ee);
    Ok(())
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{
        dd_exp, dd_ln, deriv_isotropic_fn_t2, deriv_t2_exp, deriv_t2_ln, deriv_t2_pow, deriv_t2_sqrt, isotropic_fn_t2, t2_exp, t2_exp_scaled, t2_ln,
        t2_pow, t2_sqrt,
    };
    use crate::testing::similarity_transform;
    use crate::{
        ADD, SET, SQRT_2, SQRT_3, SQRT_6, Tensor2, Tensor4, deriv_inverse_tensor_sym, deriv_squared_tensor_sym, t2_approx_eq, t2_matmul,
        t4_approx_eq, t4_ddot_t4,
    };
    use russell_lab::approx_eq;

    fn rotated_6d_tensor(l0: f64, l1: f64, l2: f64) -> Tensor2<6> {
        #[rustfmt::skip]
        let qq = [
            [2.0 / SQRT_6, -1.0 / SQRT_6, -1.0 / SQRT_6],
            [1.0 / SQRT_3, 1.0 / SQRT_3, 1.0 / SQRT_3],
            [0.0, -1.0 / SQRT_2, 1.0 / SQRT_2],
        ];
        let mut mat = [[0.0; 3]; 3];
        similarity_transform(&mut mat, &[[l0, 0.0, 0.0], [0.0, l1, 0.0], [0.0, 0.0, l2]], &qq);
        Tensor2::<6>::from_std_matrix(&mat).unwrap()
    }

    fn rotated_4d_tensor(l0: f64, l1: f64, l2: f64, theta: f64) -> Tensor2<4> {
        let (s, c) = theta.sin_cos();
        let a00 = l0 * c * c + l1 * s * s;
        let a11 = l0 * s * s + l1 * c * c;
        let a01 = (l0 - l1) * c * s;
        Tensor2::<4>::from_std_matrix(&[[a00, a01, 0.0], [a01, a11, 0.0], [0.0, 0.0, l2]]).unwrap()
    }

    /// Central finite-difference approximation of `∂f(A)/∂A` in Kelvin-Mandel components
    fn finite_diff_deriv<const N: usize, F>(aa: &Tensor2<N>, h: f64, eval: F) -> Tensor4<N>
    where
        F: Fn(&mut Tensor2<N>, &Tensor2<N>),
    {
        let mut dd_num = Tensor4::<N>::new();
        let mut ap = aa.clone();
        let mut am = aa.clone();
        let mut fp = Tensor2::<N>::new();
        let mut fm = Tensor2::<N>::new();
        for n in 0..N {
            ap.set(n, aa.get(n) + h);
            am.set(n, aa.get(n) - h);
            eval(&mut fp, &ap);
            eval(&mut fm, &am);
            for m in 0..N {
                dd_num.set(m, n, (fp.get(m) - fm.get(m)) / (2.0 * h));
            }
            ap.set(n, aa.get(n));
            am.set(n, aa.get(n));
        }
        dd_num
    }

    fn make_dirty_t4<const N: usize>() -> Tensor4<N> {
        let mut dd = Tensor4::<N>::new();
        for m in 0..N {
            for n in 0..N {
                dd.set(m, n, 1.25 * (m as f64 + 1.0) - 0.75 * (n as f64 + 1.0));
            }
        }
        dd
    }

    fn verify_deriv_set_and_add<const N: usize, F, D>(aa: &Tensor2<N>, h: f64, tol: f64, eval: F, deriv: D)
    where
        F: Fn(&mut Tensor2<N>, &Tensor2<N>),
        D: Fn(&mut Tensor2<N>, &mut Tensor4<N>, crate::TensorOp, f64, &Tensor2<N>),
    {
        let mut expected_val = Tensor2::<N>::new();
        eval(&mut expected_val, aa);
        let dd_num = finite_diff_deriv(aa, h, eval);

        // 1. SET with alpha = 1.0 on dirty outputs
        let mut res = Tensor2::<N>::new();
        for m in 0..N {
            res.set(m, 999.0);
        }
        let mut dd = make_dirty_t4::<N>();
        deriv(&mut res, &mut dd, SET, 1.0, aa);
        t2_approx_eq(&res, &expected_val, 1e-13);
        t4_approx_eq(&dd, &dd_num, tol);

        // 2. SET with non-unit alpha = 2.75
        let alpha = 2.75;
        let mut dd_scaled = make_dirty_t4::<N>();
        deriv(&mut res, &mut dd_scaled, SET, alpha, aa);
        for m in 0..N {
            for n in 0..N {
                approx_eq(
                    dd_scaled.get(m, n),
                    alpha * dd.get(m, n),
                    1e-13 * f64::max(1.0, dd_scaled.get(m, n).abs()),
                );
            }
        }

        // 3. ADD with non-unit alpha = -1.35 onto pre-filled tensor
        let base = make_dirty_t4::<N>();
        let mut dd_add = base.clone();
        let beta = -1.35;
        deriv(&mut res, &mut dd_add, ADD, beta, aa);
        for m in 0..N {
            for n in 0..N {
                let target = base.get(m, n) + beta * dd.get(m, n);
                approx_eq(dd_add.get(m, n), target, 1e-13 * f64::max(1.0, target.abs()));
            }
        }
    }

    #[test]
    fn divided_difference_helpers_are_accurate() {
        // Near-coalescent and exact coalescent pairs for dd_exp
        for x in [-2.5, 0.0, 1.7] {
            approx_eq(dd_exp(x, x), x.exp(), 1e-15);
            let eps = 1e-12;
            let expected = (x + 0.5 * eps).exp();
            approx_eq(dd_exp(x + eps, x), expected, 1e-14);
            approx_eq(dd_exp(x, x + eps), expected, 1e-14);
        }
        // Continuity across threshold h = 1e-4
        let a = 1.3;
        let b_below = a - 1.999999e-4;
        let b_above = a - 2.000001e-4;
        approx_eq(dd_exp(a, b_below), dd_exp(a, b_above), 1e-9);
        // Large negative separation without overflow/NaN
        approx_eq(dd_exp(0.0, -2000.0), 1.0 / 2000.0, 1e-15);
        approx_eq(dd_exp(-2000.0, 0.0), 1.0 / 2000.0, 1e-15);

        // Near-coalescent and exact coalescent pairs for dd_ln
        for x in [0.25, 1.0, 4.5] {
            approx_eq(dd_ln(x, x), 1.0 / x, 1e-15);
            let eps = 1e-12 * x;
            let expected = 1.0 / (x + 0.5 * eps);
            approx_eq(dd_ln(x + eps, x), expected, 1e-14);
            approx_eq(dd_ln(x, x + eps), expected, 1e-14);
        }
        // Continuity across threshold r = 1e-4
        let hi = 2.0;
        let lo_below = hi * (1.0 - 0.999999e-4) / (1.0 + 0.999999e-4);
        let lo_above = hi * (1.0 - 1.000001e-4) / (1.0 + 1.000001e-4);
        approx_eq(dd_ln(hi, lo_below), dd_ln(hi, lo_above), 1e-9);
        approx_eq(dd_ln(lo_above, hi), dd_ln(hi, lo_above), 1e-15);

        // Extreme wide ratio (`d / lo` would overflow f64::MAX) and large sum (`hi + lo` > f64::MAX)
        let exact_wide = (1.0e200_f64.ln() - 1.0e-200_f64.ln()) / 1.0e200;
        approx_eq(dd_ln(1.0e200, 1.0e-200), exact_wide, 1e-14 * exact_wide);
        approx_eq(dd_ln(1.0e-200, 1.0e200), exact_wide, 1e-14 * exact_wide);

        let exact_large = 1.2_f64.ln() / 0.2e308;
        let got_large = dd_ln(1.2e308, 1.0e308);
        assert!(got_large.is_finite() && (got_large - exact_large).abs() <= 1e-14 * exact_large);
        let exact_same_large = 1.0 / 1.0e308;
        let got_same_large = dd_ln(1.0e308, 1.0e308);
        assert!((got_same_large - exact_same_large).abs() <= 1e-14 * exact_same_large);
    }

    #[test]
    fn tensor_identities_work() {
        // N = 6
        let aa6 = rotated_6d_tensor(3.2, 1.7, 0.65);
        let mut exp_a = Tensor2::<6>::new();
        let mut ln_exp_a = Tensor2::<6>::new();
        t2_exp(&mut exp_a, &aa6).unwrap();
        t2_ln(&mut ln_exp_a, &exp_a).unwrap();
        t2_approx_eq(&ln_exp_a, &aa6, 1e-13);

        let mut ln_a = Tensor2::<6>::new();
        let mut exp_ln_a = Tensor2::<6>::new();
        t2_ln(&mut ln_a, &aa6).unwrap();
        t2_exp(&mut exp_ln_a, &ln_a).unwrap();
        t2_approx_eq(&exp_ln_a, &aa6, 1e-13);

        let mut sq_a = Tensor2::<6>::new();
        t2_sqrt(&mut sq_a, &aa6).unwrap();
        let mut sq_sq = Tensor2::<6>::new();
        t2_matmul(&mut sq_sq, 1.0, &sq_a, false, &sq_a, false).unwrap();
        t2_approx_eq(&sq_sq, &aa6, 1e-13);

        let mut pow_half = Tensor2::<6>::new();
        t2_pow(&mut pow_half, &aa6, 0.5).unwrap();
        t2_approx_eq(&pow_half, &sq_a, 1e-14);

        let mut pow_inv = Tensor2::<6>::new();
        t2_pow(&mut pow_inv, &aa6, -1.0).unwrap();
        let mut aa_inv = Tensor2::<6>::new();
        aa6.inverse(&mut aa_inv, 1e-12);
        t2_approx_eq(&pow_inv, &aa_inv, 1e-13);

        let mut pow_sq = Tensor2::<6>::new();
        t2_pow(&mut pow_sq, &aa6, 2.0).unwrap();
        let mut aa_sq = Tensor2::<6>::new();
        t2_matmul(&mut aa_sq, 1.0, &aa6, false, &aa6, false).unwrap();
        t2_approx_eq(&pow_sq, &aa_sq, 1e-13);

        let mut pow_zero = Tensor2::<6>::new();
        t2_pow(&mut pow_zero, &aa6, 0.0).unwrap();
        t2_approx_eq(&pow_zero, &Tensor2::<6>::identity(), 1e-14);

        // Positive semi-definite tensor with exact zero eigenvalue works for t2_sqrt
        let psd6 = Tensor2::<6>::from_std_matrix(&[[2.5, 1.5, 0.0], [1.5, 2.5, 0.0], [0.0, 0.0, 0.0]]).unwrap();
        let mut sq_psd = Tensor2::<6>::new();
        t2_sqrt(&mut sq_psd, &psd6).unwrap();
        let mut rec_psd = Tensor2::<6>::new();
        t2_matmul(&mut rec_psd, 1.0, &sq_psd, false, &sq_psd, false).unwrap();
        t2_approx_eq(&rec_psd, &psd6, 1e-13);

        // N = 4
        let aa4 = rotated_4d_tensor(2.8, 0.9, 1.6, 0.55);
        let mut exp4 = Tensor2::<4>::new();
        let mut ln_exp4 = Tensor2::<4>::new();
        t2_exp(&mut exp4, &aa4).unwrap();
        t2_ln(&mut ln_exp4, &exp4).unwrap();
        t2_approx_eq(&ln_exp4, &aa4, 1e-13);

        let mut ln4 = Tensor2::<4>::new();
        let mut exp_ln4 = Tensor2::<4>::new();
        t2_ln(&mut ln4, &aa4).unwrap();
        t2_exp(&mut exp_ln4, &ln4).unwrap();
        t2_approx_eq(&exp_ln4, &aa4, 1e-13);

        let mut sq4 = Tensor2::<4>::new();
        t2_sqrt(&mut sq4, &aa4).unwrap();
        let mut pow_half4 = Tensor2::<4>::new();
        t2_pow(&mut pow_half4, &aa4, 0.5).unwrap();
        t2_approx_eq(&pow_half4, &sq4, 1e-14);

        let mut pow_inv4 = Tensor2::<4>::new();
        t2_pow(&mut pow_inv4, &aa4, -1.0).unwrap();
        let mut aa4_inv = Tensor2::<4>::new();
        aa4.inverse(&mut aa4_inv, 1e-12);
        t2_approx_eq(&pow_inv4, &aa4_inv, 1e-14);

        let mut pow_sq4 = Tensor2::<4>::new();
        t2_pow(&mut pow_sq4, &aa4, 2.0).unwrap();
        let mut iso_sq4 = Tensor2::<4>::new();
        isotropic_fn_t2(&mut iso_sq4, &aa4, |x| x * x).unwrap();
        t2_approx_eq(&pow_sq4, &iso_sq4, 1e-14);
    }

    #[test]
    fn derivatives_match_finite_differences_across_all_spectral_regimes() {
        let spectra = [
            // 1. Three distinct eigenvalues
            [2.7, 1.4, 0.6],
            // 2. Two repeated eigenvalues (upper and lower pairs)
            [2.2, 2.2, 0.8],
            [2.6, 1.1, 1.1],
            // 3. Near-coalescent eigenvalues (|λ0 - λ1| = 1e-10)
            [1.8 + 1e-10, 1.8, 0.7],
            // 4. Three identical (isotropic) eigenvalues
            [1.9, 1.9, 1.9],
        ];

        let h = 1e-6;
        let tol = 1e-7;

        fn check_all_functions<const N: usize>(aa: &Tensor2<N>, h: f64, tol: f64) {
            // exp
            verify_deriv_set_and_add(
                aa,
                h,
                tol,
                |res, a| t2_exp(res, a).unwrap(),
                |res, dd, op, alpha, a| deriv_t2_exp(res, dd, op, alpha, a).unwrap(),
            );
            // ln
            verify_deriv_set_and_add(
                aa,
                h,
                tol,
                |res, a| t2_ln(res, a).unwrap(),
                |res, dd, op, alpha, a| deriv_t2_ln(res, dd, op, alpha, a).unwrap(),
            );
            // sqrt
            verify_deriv_set_and_add(
                aa,
                h,
                tol,
                |res, a| t2_sqrt(res, a).unwrap(),
                |res, dd, op, alpha, a| deriv_t2_sqrt(res, dd, op, alpha, a).unwrap(),
            );
            // pow for several exponents (negative, zero, fractional, > 1)
            for p in [-1.5_f64, -1.0, 0.0, 0.5, 2.0, 2.5] {
                verify_deriv_set_and_add(
                    aa,
                    h,
                    tol * f64::max(1.0, 5.0 * p.abs()),
                    |res, a| t2_pow(res, a, p).unwrap(),
                    |res, dd, op, alpha, a| deriv_t2_pow(res, dd, op, alpha, a, p).unwrap(),
                );
            }
            // generic deriv_isotropic_fn_t2 (sin / cos)
            verify_deriv_set_and_add(
                aa,
                h,
                tol,
                |res, a| isotropic_fn_t2(res, a, f64::sin).unwrap(),
                |res, dd, op, alpha, a| deriv_isotropic_fn_t2(res, dd, op, alpha, a, f64::sin, f64::cos).unwrap(),
            );
        }

        for &[l0, l1, l2] in &spectra {
            let aa6 = rotated_6d_tensor(l0, l1, l2);
            check_all_functions(&aa6, h, tol);

            let aa4 = rotated_4d_tensor(l0, l1, l2, 0.42);
            check_all_functions(&aa4, h, tol);
        }

        // N = 4 with out-of-plane eigenvalue strictly largest (l2 > l0 > l1) and strictly smallest
        for &[l0, l1, l2] in &[[1.6, 0.8, 3.1], [2.8, 1.7, 0.5]] {
            let aa4 = rotated_4d_tensor(l0, l1, l2, 0.51);
            check_all_functions(&aa4, h, tol);
        }

        // Also test exp on negative & zero isotropic eigenvalues (outside ln/sqrt domain)
        for c in [-1.5, 0.0] {
            let mut aa6 = Tensor2::<6>::identity();
            aa6.scale(c);
            verify_deriv_set_and_add(
                &aa6,
                h,
                tol,
                |res, a| t2_exp(res, a).unwrap(),
                |res, dd, op, alpha, a| deriv_t2_exp(res, dd, op, alpha, a).unwrap(),
            );
            let mut aa4 = Tensor2::<4>::identity();
            aa4.scale(c);
            verify_deriv_set_and_add(
                &aa4,
                h,
                tol,
                |res, a| t2_exp(res, a).unwrap(),
                |res, dd, op, alpha, a| deriv_t2_exp(res, dd, op, alpha, a).unwrap(),
            );
        }
    }

    #[test]
    fn analytical_chain_rule_and_near_coalescent_precision() {
        // Test full machine-precision consistency even at |λ0 - λ1| = 1e-12
        let spectra = [[2.4, 1.3, 0.7], [1.5 + 1e-12, 1.5, 0.8], [1.5, 1.5, 1.5]];
        for &[l0, l1, l2] in &spectra {
            let aa6 = rotated_6d_tensor(l0, l1, l2);
            let aa4 = rotated_4d_tensor(l0, l1, l2, 0.63);

            fn check_identities<const N: usize>(aa: &Tensor2<N>) {
                let mut eye4 = Tensor4::<N>::new();
                for m in 0..N {
                    eye4.set(m, m, 1.0);
                }

                // 1. ∂exp(ln A)/∂(ln A) : ∂ln(A)/∂A = I_sym
                let mut ln_a = Tensor2::<N>::new();
                let mut dln = Tensor4::<N>::new();
                deriv_t2_ln(&mut ln_a, &mut dln, SET, 1.0, aa).unwrap();

                let mut exp_ln_a = Tensor2::<N>::new();
                let mut dexp = Tensor4::<N>::new();
                deriv_t2_exp(&mut exp_ln_a, &mut dexp, SET, 1.0, &ln_a).unwrap();

                let mut prod = Tensor4::<N>::new();
                t4_ddot_t4(&mut prod, SET, 1.0, &dexp, &dln);
                t4_approx_eq(&prod, &eye4, 1e-13);

                // 2. deriv_t2_pow(A, 0.5) == deriv_t2_sqrt(A)
                let mut sq = Tensor2::<N>::new();
                let mut dsq = Tensor4::<N>::new();
                deriv_t2_sqrt(&mut sq, &mut dsq, SET, 1.0, aa).unwrap();

                let mut p05 = Tensor2::<N>::new();
                let mut dp05 = Tensor4::<N>::new();
                deriv_t2_pow(&mut p05, &mut dp05, SET, 1.0, aa, 0.5).unwrap();
                t2_approx_eq(&p05, &sq, 1e-14);
                t4_approx_eq(&dp05, &dsq, 1e-14);

                // 3. deriv_t2_pow(A, 2.0) == deriv_squared_tensor_sym(A)
                let mut p2 = Tensor2::<N>::new();
                let mut dp2 = Tensor4::<N>::new();
                deriv_t2_pow(&mut p2, &mut dp2, SET, 1.0, aa, 2.0).unwrap();
                let mut expected_sq = Tensor4::<N>::new();
                deriv_squared_tensor_sym(&mut expected_sq, aa);
                t4_approx_eq(&dp2, &expected_sq, 1e-13);

                // 4. deriv_t2_pow(A, -1.0) == deriv_inverse_tensor_sym(A⁻¹)
                let mut pm1 = Tensor2::<N>::new();
                let mut dpm1 = Tensor4::<N>::new();
                deriv_t2_pow(&mut pm1, &mut dpm1, SET, 1.0, aa, -1.0).unwrap();
                let mut expected_inv = Tensor4::<N>::new();
                deriv_inverse_tensor_sym(&mut expected_inv, &pm1);
                t4_approx_eq(&dpm1, &expected_inv, 1e-13);

                // 5. deriv_t2_pow(A, 0.0) == 0 and deriv_t2_pow(A, 1.0) == I_sym
                let mut p0 = Tensor2::<N>::new();
                let mut dp0 = Tensor4::<N>::new();
                deriv_t2_pow(&mut p0, &mut dp0, SET, 1.0, aa, 0.0).unwrap();
                t4_approx_eq(&dp0, &Tensor4::<N>::new(), 1e-15);

                let mut p1 = Tensor2::<N>::new();
                let mut dp1 = Tensor4::<N>::new();
                deriv_t2_pow(&mut p1, &mut dp1, SET, 1.0, aa, 1.0).unwrap();
                t4_approx_eq(&dp1, &eye4, 1e-14);
            }

            check_identities(&aa6);
            check_identities(&aa4);
        }
    }

    #[test]
    fn domain_and_dimension_errors_are_handled() {
        // 1. N = 9 rejected cleanly without panicking
        let aa9 = Tensor2::<9>::identity();
        let mut res9 = Tensor2::<9>::new();
        let mut dd9 = Tensor4::<9>::new();
        assert_eq!(isotropic_fn_t2(&mut res9, &aa9, f64::exp), Err("the tensor must be symmetric"));
        assert_eq!(
            deriv_isotropic_fn_t2(&mut res9, &mut dd9, SET, 1.0, &aa9, f64::exp, f64::exp),
            Err("the tensor must be symmetric")
        );
        assert_eq!(t2_exp(&mut res9, &aa9), Err("the tensor must be symmetric"));
        assert_eq!(deriv_t2_exp(&mut res9, &mut dd9, SET, 1.0, &aa9), Err("the tensor must be symmetric"));
        assert_eq!(t2_ln(&mut res9, &aa9), Err("the tensor must be symmetric"));
        assert_eq!(deriv_t2_ln(&mut res9, &mut dd9, SET, 1.0, &aa9), Err("the tensor must be symmetric"));
        assert_eq!(t2_sqrt(&mut res9, &aa9), Err("the tensor must be symmetric"));
        assert_eq!(deriv_t2_sqrt(&mut res9, &mut dd9, SET, 1.0, &aa9), Err("the tensor must be symmetric"));
        assert_eq!(t2_pow(&mut res9, &aa9, 0.5), Err("the tensor must be symmetric"));
        assert_eq!(
            deriv_t2_pow(&mut res9, &mut dd9, SET, 1.0, &aa9, 0.5),
            Err("the tensor must be symmetric")
        );

        // 2. Zero eigenvalue rejected by ln, deriv_ln, deriv_sqrt, pow, deriv_pow (allowed by t2_sqrt)
        let zero_eig6 = Tensor2::<6>::from_std_matrix(&[[1.5, 0.5, 0.0], [0.5, 1.5, 0.0], [0.0, 0.0, 0.0]]).unwrap();
        let mut res6 = Tensor2::<6>::new();
        let mut dd6 = Tensor4::<6>::new();
        assert_eq!(t2_ln(&mut res6, &zero_eig6), Err("all eigenvalues must be strictly positive"));
        assert_eq!(
            deriv_t2_ln(&mut res6, &mut dd6, SET, 1.0, &zero_eig6),
            Err("all eigenvalues must be strictly positive")
        );
        assert_eq!(
            deriv_t2_sqrt(&mut res6, &mut dd6, SET, 1.0, &zero_eig6),
            Err("all eigenvalues must be strictly positive")
        );
        assert_eq!(t2_pow(&mut res6, &zero_eig6, 0.5), Err("all eigenvalues must be strictly positive"));
        assert_eq!(
            deriv_t2_pow(&mut res6, &mut dd6, SET, 1.0, &zero_eig6, 0.5),
            Err("all eigenvalues must be strictly positive")
        );
        assert!(t2_sqrt(&mut res6, &zero_eig6).is_ok());

        // 3. Negative eigenvalue rejected by t2_sqrt, deriv_t2_sqrt, t2_ln, deriv_t2_ln, t2_pow, deriv_t2_pow
        let neg_eig6 = rotated_6d_tensor(2.0, 1.0, -0.5);
        assert_eq!(t2_sqrt(&mut res6, &neg_eig6), Err("all eigenvalues must be non-negative"));
        assert_eq!(
            deriv_t2_sqrt(&mut res6, &mut dd6, SET, 1.0, &neg_eig6),
            Err("all eigenvalues must be strictly positive")
        );
        assert_eq!(t2_ln(&mut res6, &neg_eig6), Err("all eigenvalues must be strictly positive"));
        assert_eq!(
            deriv_t2_ln(&mut res6, &mut dd6, SET, 1.0, &neg_eig6),
            Err("all eigenvalues must be strictly positive")
        );
        assert_eq!(t2_pow(&mut res6, &neg_eig6, 2.0), Err("all eigenvalues must be strictly positive"));
        assert_eq!(
            deriv_t2_pow(&mut res6, &mut dd6, SET, 1.0, &neg_eig6, 2.0),
            Err("all eigenvalues must be strictly positive")
        );

        // 4. Same domain checks for N = 4
        let neg_eig4 = rotated_4d_tensor(2.0, -0.1, 1.0, 0.3);
        let mut res4 = Tensor2::<4>::new();
        let mut dd4 = Tensor4::<4>::new();
        assert_eq!(t2_sqrt(&mut res4, &neg_eig4), Err("all eigenvalues must be non-negative"));
        assert_eq!(t2_ln(&mut res4, &neg_eig4), Err("all eigenvalues must be strictly positive"));
        assert_eq!(
            deriv_t2_ln(&mut res4, &mut dd4, SET, 1.0, &neg_eig4),
            Err("all eigenvalues must be strictly positive")
        );
        assert_eq!(
            deriv_t2_sqrt(&mut res4, &mut dd4, SET, 1.0, &neg_eig4),
            Err("all eigenvalues must be strictly positive")
        );
        assert_eq!(t2_pow(&mut res4, &neg_eig4, 0.5), Err("all eigenvalues must be strictly positive"));
        assert_eq!(
            deriv_t2_pow(&mut res4, &mut dd4, SET, 1.0, &neg_eig4, 0.5),
            Err("all eigenvalues must be strictly positive")
        );

        // 5. Non-finite inputs, exponents, and alpha rejected
        let mut nan6 = Tensor2::<6>::identity();
        nan6.set(0, f64::NAN);
        assert_eq!(t2_exp(&mut res6, &nan6), Err("tensor contains non-finite values"));
        assert_eq!(
            deriv_t2_exp(&mut res6, &mut dd6, SET, 1.0, &nan6),
            Err("tensor contains non-finite values")
        );

        let eye6 = Tensor2::<6>::identity();
        for bad_p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(t2_pow(&mut res6, &eye6, bad_p), Err("exponent must be finite"));
            assert_eq!(deriv_t2_pow(&mut res6, &mut dd6, SET, 1.0, &eye6, bad_p), Err("exponent must be finite"));
        }
        for bad_alpha in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                deriv_isotropic_fn_t2(&mut res6, &mut dd6, SET, bad_alpha, &eye6, f64::exp, f64::exp),
                Err("alpha must be finite")
            );
            assert_eq!(deriv_t2_exp(&mut res6, &mut dd6, SET, bad_alpha, &eye6), Err("alpha must be finite"));
            assert_eq!(t2_exp_scaled(&mut res6, bad_alpha, &eye6), Err("alpha must be finite"));
            assert_eq!(deriv_t2_ln(&mut res6, &mut dd6, SET, bad_alpha, &eye6), Err("alpha must be finite"));
            assert_eq!(deriv_t2_sqrt(&mut res6, &mut dd6, SET, bad_alpha, &eye6), Err("alpha must be finite"));
            assert_eq!(deriv_t2_pow(&mut res6, &mut dd6, SET, bad_alpha, &eye6, 0.5), Err("alpha must be finite"));
        }

        // 6. Extreme wide-ratio (`hi / lo > f64::MAX`) and large-eigenvalue (`hi + lo > f64::MAX`)
        // spectra stay finite in deriv_t2_ln and deriv_t2_pow
        let wide = Tensor2::<6>::from_std_matrix(&[[1.0e160, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e-150]]).unwrap();
        deriv_t2_ln(&mut res6, &mut dd6, SET, 1.0, &wide).unwrap();
        assert!(res6.as_vec().iter().all(|v| v.is_finite()));
        for m in 0..6 {
            for n in 0..6 {
                assert!(dd6.get(m, n).is_finite());
            }
        }
        for p in [0.0, 0.5] {
            deriv_t2_pow(&mut res6, &mut dd6, SET, 1.0, &wide, p).unwrap();
            assert!(res6.as_vec().iter().all(|v| v.is_finite()));
            for m in 0..6 {
                for n in 0..6 {
                    assert!(dd6.get(m, n).is_finite());
                }
            }
            if p == 0.0 {
                t2_approx_eq(&res6, &eye6, 1e-15);
                t4_approx_eq(&dd6, &Tensor4::<6>::new(), 1e-15);
            }
        }
        let large = Tensor2::<6>::from_std_matrix(&[[1.2e308, 0.0, 0.0], [0.0, 1.0e308, 0.0], [0.0, 0.0, 1.0e308]]).unwrap();
        deriv_t2_ln(&mut res6, &mut dd6, SET, 1.0, &large).unwrap();
        let exact_shear = 1.2_f64.ln() / 0.2e308;
        assert!((dd6.get(3, 3) - exact_shear).abs() <= 1e-13 * exact_shear);
    }

    #[test]
    fn t2_exp_scaled_matches_t2_exp_across_regimes() {
        // Distinct, 2-fold coalescent, and 3-fold isotropic spectra for N = 6 and N = 4
        let cases_6 = [
            [[0.3, 0.2, -0.1], [0.2, -0.4, 0.15], [-0.1, 0.15, 0.5]],
            [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, -0.2]],
            [[-0.3, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, -0.3]],
        ];
        for m in &cases_6 {
            let aa = Tensor2::<6>::from_std_matrix(m).unwrap();
            for &alpha in &[-1.5, 0.0, 1.0, 2.0] {
                let mut res = Tensor2::<6>::new();
                t2_exp_scaled(&mut res, alpha, &aa).unwrap();

                let mut scaled = Tensor2::<6>::new();
                scaled.set_tensor(alpha, &aa);
                let mut expected = Tensor2::<6>::new();
                t2_exp(&mut expected, &scaled).unwrap();
                t2_approx_eq(&res, &expected, 1e-13);
            }
        }

        let aa4 = Tensor2::<4>::from_std_matrix(&[[0.25, -0.1, 0.0], [-0.1, 0.4, 0.0], [0.0, 0.0, -0.3]]).unwrap();
        let mut res4 = Tensor2::<4>::new();
        t2_exp_scaled(&mut res4, 2.0, &aa4).unwrap();
        let mut scaled4 = Tensor2::<4>::new();
        scaled4.set_tensor(2.0, &aa4);
        let mut exp4 = Tensor2::<4>::new();
        t2_exp(&mut exp4, &scaled4).unwrap();
        t2_approx_eq(&res4, &exp4, 1e-13);
    }
}
