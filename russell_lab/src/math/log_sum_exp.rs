use crate::StrError;

/// Validates that the scaling parameter `beta` is finite and strictly positive.
#[inline]
fn validate_beta(beta: f64) -> Result<(), StrError> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err("beta must be finite and positive");
    }
    Ok(())
}

/// Finds `(a, k)` where `a = x[k] = max_i x[i]`, or `(NaN, 0)` if any entry is `NaN`.
///
/// Caller must ensure `x` is non-empty.
#[inline]
fn find_max_with_index(x: &[f64]) -> (f64, usize) {
    let mut a = x[0];
    let mut k = 0;
    if a.is_nan() {
        return (f64::NAN, 0);
    }
    for (i, &xi) in x.iter().enumerate().skip(1) {
        if xi.is_nan() {
            return (f64::NAN, 0);
        }
        if xi > a {
            a = xi;
            k = i;
        }
    }
    (a, k)
}

/// Computes `a + ln1p(s) / beta` where `a = x[k] = max_i x[i]` and
/// `s = sum_{i != k} exp(beta * (x[i] - a))` (Blanchard, Higham, and Higham 2021, Algorithm 4.1).
///
/// Caller must ensure `beta` is finite and strictly positive.
#[inline]
fn log_sum_exp_scaled_core(x: &[f64], beta: f64) -> Result<f64, StrError> {
    if x.is_empty() {
        return Err("x must not be empty");
    }
    let (a, k) = find_max_with_index(x);
    if !a.is_finite() {
        return Ok(a);
    }
    let mut s = 0.0;
    for (i, &xi) in x.iter().enumerate() {
        if i != k {
            s += (beta * (xi - a)).exp();
        }
    }
    Ok(a + s.ln_1p() / beta)
}

/// Computes the shifted softmax weights `g[i] = exp(beta * (x[i] - a)) / (1 + s)` into `g`
/// and returns `(a, s)` where `a = x[k] = max_i x[i]` and `s = sum_{i != k} exp(beta * (x[i] - a))`
/// (Blanchard, Higham, and Higham 2021, Algorithm 4.1).
///
/// Caller must ensure `beta` is finite and strictly positive.
#[inline]
fn softmax_scaled_core(g: &mut [f64], x: &[f64], beta: f64) -> Result<(f64, f64), StrError> {
    if x.is_empty() {
        return Err("x must not be empty");
    }
    if g.len() != x.len() {
        return Err("g and x must have the same length");
    }
    let (a, k) = find_max_with_index(x);
    if !a.is_finite() {
        g.fill(f64::NAN);
        return Ok((a, 0.0));
    }
    let mut s = 0.0;
    for i in 0..x.len() {
        if i == k {
            g[i] = 1.0;
        } else {
            let w = (beta * (x[i] - a)).exp();
            g[i] = w;
            s += w;
        }
    }
    let denom = 1.0 + s;
    for gi in g.iter_mut() {
        *gi /= denom;
    }
    Ok((a, s))
}

/// Evaluates the log-sum-exp function using the overflow-safe shifted `ln_1p` algorithm
///
/// ```text
///            ⎛  n             ⎞
/// lse(x) = ln⎜  Σ  exp(xᵢ)    ⎟ = a + ln1p(s)
///            ⎝ i=1            ⎠
/// ```
///
/// where `a = xₖ = max_i xᵢ` and
///
/// ```text
/// s =   Σ   exp(xᵢ - a)
///     i ≠ k
/// ```
///
/// Shifting by `a = max_i xᵢ` prevents exponential overflow and renders underflow harmless,
/// while omitting the `i = k` term from `s` and evaluating `ln_1p(s)` preserves full
/// accuracy when `s` is small (Blanchard, Higham, and Higham 2021, Algorithm 4.1).
///
/// See [modified_log_sum_exp()] for the `β`-scaled smooth-maximum generalization.
///
/// # Input
///
/// * `x` -- Non-empty slice of real values
///
/// # Special cases
///
/// * Returns `Err` if `x` is empty
/// * Returns `Ok(NaN)` if any entry of `x` is `NaN`
/// * Returns `Ok(+Inf)` if any entry is `+Inf` (and none is `NaN`)
/// * Returns `Ok(-Inf)` if all entries are `-Inf`
/// * For a single finite element `[a]`, returns `Ok(a)` exactly
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
///
/// # Examples
///
/// ```
/// use russell_lab::{approx_eq, math, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let y = math::log_sum_exp(&[1000.0, 999.0, 960.0])?;
///     approx_eq(y, 1000.3132616875182, 1e-12);
///     Ok(())
/// }
/// ```
pub fn log_sum_exp(x: &[f64]) -> Result<f64, StrError> {
    log_sum_exp_scaled_core(x, 1.0)
}

/// Evaluates the softmax function (gradient of log-sum-exp) using the overflow-safe shifted algorithm
///
/// ```text
///               exp(xᵢ)            exp(xᵢ - a)
/// gᵢ(x) = ————————————————— = ————————————————————
///          Σⱼ exp(xⱼ)           1 + Σⱼ≠ₖ exp(xⱼ - a)
/// ```
///
/// where `a = xₖ = max_i xᵢ` (Blanchard, Higham, and Higham 2021, Algorithm 4.1).
///
/// See [modified_softmax()] for the `β`-scaled generalization.
///
/// # Output
///
/// * `g` -- Output slice filled with the softmax weights (same length as `x`)
///
/// # Input
///
/// * `x` -- Non-empty slice of real values
///
/// # Special cases
///
/// * Returns `Err` if `x` is empty or if `g.len() != x.len()`
/// * Fills `g` with `NaN` if any entry of `x` is `NaN`, if any entry is `+Inf`, or if all entries are `-Inf`
/// * For a single finite element `[a]`, sets `g[0] = 1.0`
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
///
/// # Examples
///
/// ```
/// use russell_lab::{approx_eq, math, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let mut g = [0.0; 3];
///     math::softmax(&mut g, &[1000.0, 999.0, 960.0])?;
///     approx_eq(g[0], 0.7310585786300049, 1e-15);
///     approx_eq(g[1], 0.2689414213699951, 1e-15);
///     approx_eq(g[0] + g[1] + g[2], 1.0, 1e-15);
///     Ok(())
/// }
/// ```
pub fn softmax(g: &mut [f64], x: &[f64]) -> Result<(), StrError> {
    softmax_scaled_core(g, x, 1.0)?;
    Ok(())
}

/// Evaluates both the log-sum-exp function and its gradient (softmax) in a single pass
///
/// Implements Algorithm 4.1 of Blanchard, Higham, and Higham (2021), computing
///
/// ```text
/// f(x) = a + ln1p(s),     gᵢ(x) = exp(xᵢ - a) / (1 + s)
/// ```
///
/// where `a = xₖ = max_i xᵢ` and `s = Σ_{i ≠ k} exp(xᵢ - a)`.
///
/// See [modified_log_sum_exp_and_softmax()] for the `β`-scaled generalization.
///
/// # Output
///
/// * `g` -- Output slice filled with the softmax gradient `∇f(x)` (same length as `x`)
/// * Returns `f(x) = ln(Σ_i exp(xᵢ))`
///
/// # Input
///
/// * `x` -- Non-empty slice of real values
///
/// # Special cases
///
/// * Returns `Err` if `x` is empty or if `g.len() != x.len()`
/// * If any entry of `x` is `NaN`, fills `g` with `NaN` and returns `Ok(NaN)`
/// * If any entry is `+Inf` (and none is `NaN`), fills `g` with `NaN` and returns `Ok(+Inf)`
/// * If all entries are `-Inf`, fills `g` with `NaN` and returns `Ok(-Inf)`
/// * For a single finite element `[a]`, sets `g[0] = 1.0` and returns `Ok(a)`
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
///
/// # Examples
///
/// ```
/// use russell_lab::{approx_eq, math, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let mut g = [0.0; 2];
///     let f = math::log_sum_exp_and_softmax(&mut g, &[0.0, -40.0])?;
///     approx_eq(f, 4.248_354_255_291_589e-18, 1e-32);
///     approx_eq(g[0] + g[1], 1.0, 1e-15);
///     Ok(())
/// }
/// ```
pub fn log_sum_exp_and_softmax(g: &mut [f64], x: &[f64]) -> Result<f64, StrError> {
    let (a, s) = softmax_scaled_core(g, x, 1.0)?;
    Ok(a + s.ln_1p())
}

/// Evaluates the `β`-scaled (modified) log-sum-exp smooth maximum using the shifted `ln_1p` algorithm
///
/// ```text
///            1    ⎛  n              ⎞          ln1p(s)
/// L_β(x) = ———— ln⎜  Σ  exp(β·xᵢ)   ⎟ = a + ————————————
///            β    ⎝ i=1             ⎠             β
/// ```
///
/// where `β > 0`, `a = xₖ = max_i xᵢ`, and
///
/// ```text
/// s =   Σ   exp(β·(xᵢ - a))
///     i ≠ k
/// ```
///
/// Because `x` is shifted by `a = max_i xᵢ` *before* multiplying by `β`, the product
/// `β·(xᵢ - a)` is always non-positive, preventing overflow even when `β·xᵢ` itself would
/// overflow `f64` and avoiding rounding loss in `(β·a) / β`. Note that `L_β(x)` satisfies
/// `max_i xᵢ ≤ L_β(x) ≤ max_i xᵢ + ln(n) / β` and converges uniformly to `max_i xᵢ` as
/// `β → ∞`, with `modified_log_sum_exp(&[0.0, x], beta) == smooth_ramp(x, beta)`.
///
/// See also [log_sum_exp()], [modified_softmax()], and [crate::math::smooth_ramp()].
///
/// # Input
///
/// * `x` -- Non-empty slice of real values
/// * `beta` -- Positive finite smoothing parameter (`β > 0`)
///
/// # Special cases
///
/// * Returns `Err` if `beta` is not finite or `beta <= 0.0`, or if `x` is empty
/// * Returns `Ok(NaN)` if any entry of `x` is `NaN`
/// * Returns `Ok(+Inf)` if any entry is `+Inf` (and none is `NaN`)
/// * Returns `Ok(-Inf)` if all entries are `-Inf`
/// * For a single finite element `[a]`, returns `Ok(a)` exactly (even when `beta * a` would overflow)
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
/// * Boyd S and Vandenberghe L (2004) *Convex Optimization*, Cambridge University Press, Cambridge, UK.
/// * Nesterov Y (2005) Smooth minimization of non-smooth functions, *Mathematical Programming*,
///   103(1):127–152, <https://doi.org/10.1007/s10107-004-0552-5>
/// * Suryasentana SK and Houlsby GT (2022) A Convex Modular Modeling (CMM) framework for
///   developing thermodynamically consistent constitutive models, *Computers and Geotechnics*,
///   142:104506, <https://doi.org/10.1016/j.compgeo.2021.104506>
///
/// # Examples
///
/// ```
/// use russell_lab::{approx_eq, math, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let y = math::modified_log_sum_exp(&[1000.0, 999.99, 999.6], 100.0)?;
///     approx_eq(y, 1000.0031326168752, 1e-12);
///     Ok(())
/// }
/// ```
pub fn modified_log_sum_exp(x: &[f64], beta: f64) -> Result<f64, StrError> {
    validate_beta(beta)?;
    log_sum_exp_scaled_core(x, beta)
}

/// Evaluates the `β`-scaled (modified) softmax function (gradient of `modified_log_sum_exp`)
///
/// ```text
///           ∂ L_β(x)       exp(β·xᵢ)              exp(β·(xᵢ - a))
/// gᵢ(x) = —————————— = ————————————————— = ———————————————————————————
///             ∂ xᵢ       Σⱼ exp(β·xⱼ)       1 + Σⱼ≠ₖ exp(β·(xⱼ - a))
/// ```
///
/// where `β > 0` and `a = xₖ = max_i xᵢ` (Blanchard, Higham, and Higham 2021, Algorithm 4.1).
/// Shifting by `a` before multiplying by `β` prevents exponential overflow even when `β·xᵢ`
/// exceeds the floating-point range.
///
/// See also [softmax()], [modified_log_sum_exp()], and [modified_log_sum_exp_and_softmax()].
///
/// # Output
///
/// * `g` -- Output slice filled with the softmax weights `∇L_β(x)` (same length as `x`)
///
/// # Input
///
/// * `x` -- Non-empty slice of real values
/// * `beta` -- Positive finite smoothing parameter (`β > 0`)
///
/// # Special cases
///
/// * Returns `Err` if `beta` is not finite or `beta <= 0.0`, if `x` is empty, or if `g.len() != x.len()`
/// * Fills `g` with `NaN` if any entry of `x` is `NaN`, if any entry is `+Inf`, or if all entries are `-Inf`
/// * For a single finite element `[a]`, sets `g[0] = 1.0`
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
/// * Boyd S and Vandenberghe L (2004) *Convex Optimization*, Cambridge University Press, Cambridge, UK.
/// * Nesterov Y (2005) Smooth minimization of non-smooth functions, *Mathematical Programming*,
///   103(1):127–152, <https://doi.org/10.1007/s10107-004-0552-5>
/// * Suryasentana SK and Houlsby GT (2022) A Convex Modular Modeling (CMM) framework for
///   developing thermodynamically consistent constitutive models, *Computers and Geotechnics*,
///   142:104506, <https://doi.org/10.1016/j.compgeo.2021.104506>
///
/// # Examples
///
/// ```
/// use russell_lab::{approx_eq, math, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let mut g = [0.0; 3];
///     math::modified_softmax(&mut g, &[1000.0, 999.984375, 999.375], 64.0)?;
///     approx_eq(g[0], 0.7310585786300049, 1e-15);
///     approx_eq(g[1], 0.2689414213699951, 1e-15);
///     approx_eq(g[0] + g[1] + g[2], 1.0, 1e-15);
///     Ok(())
/// }
/// ```
pub fn modified_softmax(g: &mut [f64], x: &[f64], beta: f64) -> Result<(), StrError> {
    validate_beta(beta)?;
    softmax_scaled_core(g, x, beta)?;
    Ok(())
}

/// Evaluates both the `β`-scaled (modified) log-sum-exp and its gradient (modified softmax) in a single pass
///
/// Computes
///
/// ```text
/// L_β(x) = a + ln1p(s) / β,     gᵢ(x) = exp(β·(xᵢ - a)) / (1 + s)
/// ```
///
/// where `β > 0`, `a = xₖ = max_i xᵢ`, and `s = Σ_{i ≠ k} exp(β·(xᵢ - a))`. Shifting before
/// multiplying by `β` prevents overflow in `β·xᵢ` and avoids rounding error in `(β·a) / β`.
///
/// See also [log_sum_exp_and_softmax()], [modified_log_sum_exp()], and [modified_softmax()].
///
/// # Output
///
/// * `g` -- Output slice filled with the gradient `∇L_β(x)` (same length as `x`)
/// * Returns `L_β(x) = (1 / β) · ln(Σ_i exp(β·xᵢ))`
///
/// # Input
///
/// * `x` -- Non-empty slice of real values
/// * `beta` -- Positive finite smoothing parameter (`β > 0`)
///
/// # Special cases
///
/// * Returns `Err` if `beta` is not finite or `beta <= 0.0`, if `x` is empty, or if `g.len() != x.len()`
/// * If any entry of `x` is `NaN`, fills `g` with `NaN` and returns `Ok(NaN)`
/// * If any entry is `+Inf` (and none is `NaN`), fills `g` with `NaN` and returns `Ok(+Inf)`
/// * If all entries are `-Inf`, fills `g` with `NaN` and returns `Ok(-Inf)`
/// * For a single finite element `[a]`, sets `g[0] = 1.0` and returns `Ok(a)`
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
/// * Boyd S and Vandenberghe L (2004) *Convex Optimization*, Cambridge University Press, Cambridge, UK.
/// * Nesterov Y (2005) Smooth minimization of non-smooth functions, *Mathematical Programming*,
///   103(1):127–152, <https://doi.org/10.1007/s10107-004-0552-5>
/// * Suryasentana SK and Houlsby GT (2022) A Convex Modular Modeling (CMM) framework for
///   developing thermodynamically consistent constitutive models, *Computers and Geotechnics*,
///   142:104506, <https://doi.org/10.1016/j.compgeo.2021.104506>
///
/// # Examples
///
/// ```
/// use russell_lab::{approx_eq, math, StrError};
///
/// fn main() -> Result<(), StrError> {
///     let mut g = [0.0; 2];
///     let f = math::modified_log_sum_exp_and_softmax(&mut g, &[0.0, -4.0], 10.0)?;
///     approx_eq(f, math::smooth_ramp(-4.0, 10.0), 1e-15);
///     approx_eq(g[1], math::smooth_ramp_deriv1(-4.0, 10.0), 1e-15);
///     Ok(())
/// }
/// ```
pub fn modified_log_sum_exp_and_softmax(g: &mut [f64], x: &[f64], beta: f64) -> Result<f64, StrError> {
    validate_beta(beta)?;
    let (a, s) = softmax_scaled_core(g, x, beta)?;
    Ok(a + s.ln_1p() / beta)
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{logistic, smooth_ramp, smooth_ramp_deriv1};
    use crate::{approx_eq, deriv1_approx_eq};

    #[test]
    fn log_sum_exp_and_softmax_capture_errors() {
        let mut g = [0.0; 2];
        assert_eq!(log_sum_exp(&[]).err(), Some("x must not be empty"));
        assert_eq!(softmax(&mut [], &[]).err(), Some("x must not be empty"));
        assert_eq!(log_sum_exp_and_softmax(&mut [], &[]).err(), Some("x must not be empty"));
        assert_eq!(softmax(&mut g, &[1.0, 2.0, 3.0]).err(), Some("g and x must have the same length"));
        assert_eq!(log_sum_exp_and_softmax(&mut g, &[1.0]).err(), Some("g and x must have the same length"));
    }

    #[test]
    fn modified_log_sum_exp_and_softmax_capture_errors() {
        let mut g = [0.0; 2];
        for &bad_beta in &[0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                modified_log_sum_exp(&[1.0, 2.0], bad_beta).err(),
                Some("beta must be finite and positive")
            );
            assert_eq!(
                modified_softmax(&mut g, &[1.0, 2.0], bad_beta).err(),
                Some("beta must be finite and positive")
            );
            assert_eq!(
                modified_log_sum_exp_and_softmax(&mut g, &[1.0, 2.0], bad_beta).err(),
                Some("beta must be finite and positive")
            );
        }
        assert_eq!(modified_log_sum_exp(&[], 2.0).err(), Some("x must not be empty"));
        assert_eq!(modified_softmax(&mut [], &[], 2.0).err(), Some("x must not be empty"));
        assert_eq!(modified_log_sum_exp_and_softmax(&mut [], &[], 2.0).err(), Some("x must not be empty"));
        assert_eq!(
            modified_softmax(&mut g, &[1.0, 2.0, 3.0], 2.0).err(),
            Some("g and x must have the same length")
        );
        assert_eq!(
            modified_log_sum_exp_and_softmax(&mut g, &[1.0], 2.0).err(),
            Some("g and x must have the same length")
        );
    }

    #[test]
    fn log_sum_exp_and_softmax_handle_special_cases() {
        // Single finite element: exact y = x[0], g = [1.0]
        let mut g1 = [0.0; 1];
        assert_eq!(log_sum_exp(&[-1e12]).unwrap(), -1e12);
        assert_eq!(log_sum_exp_and_softmax(&mut g1, &[42.5]).unwrap(), 42.5);
        assert_eq!(g1, [1.0]);

        // Equal elements: lse = c + ln(n), g_i = 1/n
        let mut g4 = [0.0; 4];
        let f4 = log_sum_exp_and_softmax(&mut g4, &[5.0, 5.0, 5.0, 5.0]).unwrap();
        approx_eq(f4, 5.0 + (4.0_f64).ln(), 1e-15);
        for &gi in &g4 {
            approx_eq(gi, 0.25, 1e-15);
        }

        // Mixed finite and -Inf
        let mut g2 = [0.0; 2];
        let f2 = log_sum_exp_and_softmax(&mut g2, &[3.0, f64::NEG_INFINITY]).unwrap();
        assert_eq!(f2, 3.0);
        assert_eq!(g2, [1.0, 0.0]);
        assert_eq!(log_sum_exp(&[f64::NEG_INFINITY, 3.0]).unwrap(), 3.0);

        // All -Inf
        let mut g_neg = [0.0; 2];
        assert_eq!(log_sum_exp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]).unwrap(), f64::NEG_INFINITY);
        assert_eq!(
            log_sum_exp_and_softmax(&mut g_neg, &[f64::NEG_INFINITY, f64::NEG_INFINITY]).unwrap(),
            f64::NEG_INFINITY
        );
        assert!(g_neg[0].is_nan() && g_neg[1].is_nan());

        // +Inf (single and repeated)
        let mut g_pos = [0.0; 2];
        assert_eq!(log_sum_exp(&[1.0, f64::INFINITY]).unwrap(), f64::INFINITY);
        assert_eq!(log_sum_exp(&[f64::INFINITY, f64::INFINITY]).unwrap(), f64::INFINITY);
        assert_eq!(log_sum_exp_and_softmax(&mut g_pos, &[1.0, f64::INFINITY]).unwrap(), f64::INFINITY);
        assert!(g_pos[0].is_nan() && g_pos[1].is_nan());

        // NaN at index 0 and at later index
        let mut g_nan = [0.0; 2];
        assert!(log_sum_exp(&[f64::NAN, 1.0]).unwrap().is_nan());
        assert!(log_sum_exp(&[1.0, f64::NAN]).unwrap().is_nan());
        assert!(log_sum_exp_and_softmax(&mut g_nan, &[f64::NAN, 1.0]).unwrap().is_nan());
        assert!(g_nan[0].is_nan() && g_nan[1].is_nan());
        assert!(log_sum_exp_and_softmax(&mut g_nan, &[1.0, f64::NAN]).unwrap().is_nan());
        assert!(g_nan[0].is_nan() && g_nan[1].is_nan());
    }

    #[test]
    fn modified_log_sum_exp_and_softmax_handle_special_cases() {
        // Single huge element with huge beta where beta * x[0] overflows f64 (1e320)
        let mut g1 = [0.0; 1];
        assert_eq!(modified_log_sum_exp(&[1e300], 1e20).unwrap(), 1e300);
        assert_eq!(modified_log_sum_exp_and_softmax(&mut g1, &[1e300], 1e20).unwrap(), 1e300);
        assert_eq!(g1, [1.0]);
        modified_softmax(&mut g1, &[-1e300], 1e20).unwrap();
        assert_eq!(g1, [1.0]);

        // Equal elements: L_beta([c; n]) = c + ln(n) / beta, g_i = 1/n
        let mut g4 = [0.0; 4];
        let beta = 8.0;
        let f4 = modified_log_sum_exp_and_softmax(&mut g4, &[5.0, 5.0, 5.0, 5.0], beta).unwrap();
        approx_eq(f4, 5.0 + (4.0_f64).ln() / beta, 1e-15);
        for &gi in &g4 {
            approx_eq(gi, 0.25, 1e-15);
        }

        // Mixed finite and -Inf
        let mut g2 = [0.0; 2];
        let f2 = modified_log_sum_exp_and_softmax(&mut g2, &[3.0, f64::NEG_INFINITY], 10.0).unwrap();
        assert_eq!(f2, 3.0);
        assert_eq!(g2, [1.0, 0.0]);
        assert_eq!(modified_log_sum_exp(&[f64::NEG_INFINITY, 3.0], 10.0).unwrap(), 3.0);

        // All -Inf
        let mut g_neg = [0.0; 2];
        assert_eq!(
            modified_log_sum_exp(&[f64::NEG_INFINITY, f64::NEG_INFINITY], 10.0).unwrap(),
            f64::NEG_INFINITY
        );
        assert_eq!(
            modified_log_sum_exp_and_softmax(&mut g_neg, &[f64::NEG_INFINITY, f64::NEG_INFINITY], 10.0).unwrap(),
            f64::NEG_INFINITY
        );
        assert!(g_neg[0].is_nan() && g_neg[1].is_nan());

        // +Inf (single and repeated)
        let mut g_pos = [0.0; 2];
        assert_eq!(modified_log_sum_exp(&[1.0, f64::INFINITY], 10.0).unwrap(), f64::INFINITY);
        assert_eq!(modified_log_sum_exp(&[f64::INFINITY, f64::INFINITY], 10.0).unwrap(), f64::INFINITY);
        assert_eq!(
            modified_log_sum_exp_and_softmax(&mut g_pos, &[1.0, f64::INFINITY], 10.0).unwrap(),
            f64::INFINITY
        );
        assert!(g_pos[0].is_nan() && g_pos[1].is_nan());

        // NaN at index 0 and at later index
        let mut g_nan = [0.0; 2];
        assert!(modified_log_sum_exp(&[f64::NAN, 1.0], 10.0).unwrap().is_nan());
        assert!(modified_log_sum_exp(&[1.0, f64::NAN], 10.0).unwrap().is_nan());
        assert!(modified_log_sum_exp_and_softmax(&mut g_nan, &[f64::NAN, 1.0], 10.0).unwrap().is_nan());
        assert!(g_nan[0].is_nan() && g_nan[1].is_nan());
        assert!(modified_log_sum_exp_and_softmax(&mut g_nan, &[1.0, f64::NAN], 10.0).unwrap().is_nan());
        assert!(g_nan[0].is_nan() && g_nan[1].is_nan());
    }

    #[test]
    fn log_sum_exp_and_softmax_accuracy_and_extremes() {
        // Small s = exp(-40) where 1 + s rounds to 1 without ln_1p
        // 300-digit mpmath & 20-digit WolframScript reference: 4.2483542552915889863e-18
        let ref_lse = 4.248_354_255_291_589e-18;
        let ref_g1 = 4.248_354_255_291_589e-18;
        for &pair in &[[0.0, -40.0], [-40.0, 0.0]] {
            let f_only = log_sum_exp(&pair).unwrap();
            let mut g = [0.0; 2];
            let f_both = log_sum_exp_and_softmax(&mut g, &pair).unwrap();
            let mut g_only = [0.0; 2];
            softmax(&mut g_only, &pair).unwrap();
            assert_eq!(f_only, f_both);
            assert_eq!(g, g_only);
            assert!((f_only - ref_lse).abs() / ref_lse < 1e-14);
            let small_idx = if pair[0] < pair[1] { 0 } else { 1 };
            assert!((g[small_idx] - ref_g1).abs() / ref_g1 < 1e-14);
            approx_eq(g[0] + g[1], 1.0, 1e-15);
        }

        // Large positive and large negative shifted vectors (would overflow/underflow naively)
        // Reference from 300-digit mpmath & 20-digit WolframScript:
        //   lse([1000, 999, 960])     = 1000.3132616875182228
        //   lse([-1000, -1001, -1040])= -999.68673831248177716
        //   softmax                   = [0.73105857863000487698, 0.26894142136999511991, 3.1057958233902019263e-18]
        let ref_g = [0.731_058_578_630_004_9, 0.268_941_421_369_995_1, 3.105_795_823_390_202e-18];
        for (x, ref_f) in [
            ([1000.0, 999.0, 960.0], 1000.3132616875182),
            ([-1000.0, -1001.0, -1040.0], -999.6867383124818),
        ] {
            let mut g = [0.0; 3];
            let f = log_sum_exp_and_softmax(&mut g, &x).unwrap();
            assert_eq!(f, log_sum_exp(&x).unwrap());
            assert!(f.is_finite());
            approx_eq(f, ref_f, 1e-12);
            approx_eq(g[0], ref_g[0], 1e-15);
            approx_eq(g[1], ref_g[1], 1e-15);
            assert!((g[2] - ref_g[2]).abs() / ref_g[2] < 1e-14);
            approx_eq(g[0] + g[1] + g[2], 1.0, 1e-15);
        }

        // Extreme magnitudes ±1e6 and ±1e12
        for &shift in &[-1e12, -1e6, 1e6, 1e12] {
            let x = [shift - 2.0, shift, shift - 1.0];
            let mut g = [0.0; 3];
            let f = log_sum_exp_and_softmax(&mut g, &x).unwrap();
            assert!(f.is_finite());
            assert!(g.iter().all(|v| v.is_finite()));
            let ref_delta = (1.0 + (-1.0_f64).exp() + (-2.0_f64).exp()).ln();
            approx_eq(f - shift, ref_delta, 1e-3);
            approx_eq(g[0] + g[1] + g[2], 1.0, 1e-15);
            // Softmax is strictly shift-invariant
            let mut g_base = [0.0; 3];
            softmax(&mut g_base, &[-2.0, 0.0, -1.0]).unwrap();
            for i in 0..3 {
                approx_eq(g[i], g_base[i], 1e-15);
            }
        }

        // Consistency with smooth_ramp, smooth_ramp_deriv1, and logistic
        for &beta in &[0.5, 2.0, 10.0] {
            for &x in &[-40.0, -1.5, 0.0, 1.5, 40.0] {
                let mut g = [0.0; 2];
                let f = log_sum_exp_and_softmax(&mut g, &[0.0, beta * x]).unwrap();
                approx_eq(smooth_ramp(x, beta), f / beta, 1e-15);
                approx_eq(smooth_ramp_deriv1(x, beta), g[1], 1e-15);
                approx_eq(logistic(beta * x), g[1], 1e-15);
            }
        }
    }

    #[test]
    fn modified_log_sum_exp_and_softmax_accuracy_and_consistency() {
        // Exact dyadic case: beta = 64, x = [1000, 1000 - 1/64, 1000 - 40/64]
        // (beta * x[0] = 64_000 would overflow exp(beta * x) naively)
        // 300-digit mpmath & 20-digit WolframScript references:
        //   lse = 1000.0048947138674722
        //   g   = [0.73105857863000487698, 0.26894142136999511991, 3.1057958233902019263e-18]
        {
            let x = [1000.0, 999.984375, 999.375];
            let mut g = [0.0; 3];
            let mut g_only = [0.0; 3];
            let f = modified_log_sum_exp_and_softmax(&mut g, &x, 64.0).unwrap();
            let f_only = modified_log_sum_exp(&x, 64.0).unwrap();
            modified_softmax(&mut g_only, &x, 64.0).unwrap();
            assert_eq!(f, f_only);
            assert_eq!(g, g_only);
            approx_eq(f, 1000.0048947138675, 1e-12);
            approx_eq(g[0], 0.731_058_578_630_004_9, 1e-15);
            approx_eq(g[1], 0.268_941_421_369_995_1, 1e-15);
            let ref_g2 = 3.105_795_823_390_202e-18;
            assert!((g[2] - ref_g2).abs() / ref_g2 < 1e-14);
            approx_eq(g[0] + g[1] + g[2], 1.0, 1e-15);
        }

        // High-scale decimal cases where beta * x[i] overflows exp naively
        // 300-digit mpmath references evaluated at the exact f64 inputs:
        //   beta = 100, x = [1000.0, 999.99, 999.6]:
        //     lse = 1000.0031326168751847
        //     g   = [0.7310585786298261, 0.2689414213701739, 3.105795823396504e-18]
        //   beta = 1e6, x = [1000.0, 999.999999, 999.99996]:
        //     lse = 1000.0000003132616882
        //     g   = [0.7310585781336075, 0.2689414218663925, 3.1057957818484505e-18]
        //   beta = 1e6, x = [-1000.0, -1000.000001, -1000.00004]:
        //     lse = -999.9999996867383118
        let cases = [
            (
                100.0,
                [1000.0, 999.99, 999.6],
                1000.0031326168752,
                [0.731_058_578_629_826_1, 0.268_941_421_370_173_9, 3.105_795_823_396_504e-18],
            ),
            (
                1e6,
                [1000.0, 999.999999, 999.99996],
                1000.0000003132617,
                [0.731_058_578_133_607_5, 0.268_941_421_866_392_5, 3.105_795_781_848_450_5e-18],
            ),
            (
                1e6,
                [-1000.0, -1000.000001, -1000.00004],
                -999.9999996867383,
                [0.731_058_578_133_607_5, 0.268_941_421_866_392_5, 3.105_795_781_848_450_5e-18],
            ),
        ];
        for (beta, x, ref_f, ref_g) in cases {
            let mut g = [0.0; 3];
            let f = modified_log_sum_exp_and_softmax(&mut g, &x, beta).unwrap();
            assert_eq!(f, modified_log_sum_exp(&x, beta).unwrap());
            assert!(f.is_finite());
            approx_eq(f, ref_f, 1e-12);
            approx_eq(g[0], ref_g[0], 1e-14);
            approx_eq(g[1], ref_g[1], 1e-14);
            assert!((g[2] - ref_g[2]).abs() / ref_g[2] < 1e-13);
            approx_eq(g[0] + g[1] + g[2], 1.0, 1e-15);
        }

        // Exact agreement at beta = 1.0 with standard log_sum_exp and softmax
        for x in [[-1.2, 0.5, 2.3, -0.7], [1000.0, 999.0, 960.0, 998.5], [-40.0, 0.0, -1.0, -80.0]] {
            let f_std = log_sum_exp(&x).unwrap();
            let f_mod = modified_log_sum_exp(&x, 1.0).unwrap();
            assert_eq!(f_std, f_mod);
            let mut g_std = [0.0; 4];
            let mut g_mod = [0.0; 4];
            let f_std2 = log_sum_exp_and_softmax(&mut g_std, &x).unwrap();
            let f_mod2 = modified_log_sum_exp_and_softmax(&mut g_mod, &x, 1.0).unwrap();
            assert_eq!(f_std2, f_mod2);
            assert_eq!(g_std, g_mod);
            let mut g_mod_only = [0.0; 4];
            modified_softmax(&mut g_mod_only, &x, 1.0).unwrap();
            assert_eq!(g_std, g_mod_only);
        }

        // Direct consistency with smooth_ramp(x, beta) and smooth_ramp_deriv1(x, beta)
        for &beta in &[0.5, 2.0, 10.0, 100.0] {
            for &x in &[-40.0, -4.0, -1.5, 0.0, 1.5, 4.0, 40.0, 1000.0, -1000.0] {
                let mut g = [0.0; 2];
                let f = modified_log_sum_exp_and_softmax(&mut g, &[0.0, x], beta).unwrap();
                let r = smooth_ramp(x, beta);
                let d1 = smooth_ramp_deriv1(x, beta);
                if r > 0.0 {
                    assert!((f - r).abs() / r < 1e-14);
                } else {
                    assert_eq!(f, 0.0);
                }
                if d1 > 0.0 {
                    assert!((g[1] - d1).abs() / d1 < 1e-14);
                } else {
                    assert_eq!(g[1], 0.0);
                }
            }
        }
    }

    #[test]
    fn log_sum_exp_and_softmax_derivatives_match_finite_differences() {
        struct Args {
            base: [f64; 4],
            idx: usize,
        }
        let cases = [[-1.2, 0.5, 2.3, -0.7], [1000.0, 999.2, 1001.1, 998.5], [-1000.0, -999.2, -1001.1, -998.5]];
        for base in cases {
            let mut g = [0.0; 4];
            let _ = log_sum_exp_and_softmax(&mut g, &base).unwrap();

            // Check gradient: ∂ lse(x) / ∂ x_j = g_j
            for j in 0..4 {
                let args = &mut Args { base, idx: j };
                deriv1_approx_eq(g[j], base[j], args, 1e-9, |xj, a| {
                    let mut x = a.base;
                    x[a.idx] = xj;
                    log_sum_exp(&x)
                });
            }

            // Check Jacobian of softmax: ∂ g_i / ∂ x_j = g_i * (δ_{ij} - g_j)
            for i in 0..4 {
                for j in 0..4 {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    let dg_i_dx_j = g[i] * (delta - g[j]);
                    let args = &mut Args { base, idx: j };
                    deriv1_approx_eq(dg_i_dx_j, base[j], args, 1e-9, |xj, a| {
                        let mut x = a.base;
                        x[a.idx] = xj;
                        let mut gv = [0.0; 4];
                        softmax(&mut gv, &x)?;
                        Ok(gv[i])
                    });
                }
            }
        }
    }

    #[test]
    fn modified_log_sum_exp_and_softmax_derivatives_match_finite_differences() {
        struct Args {
            base: [f64; 4],
            beta: f64,
            idx: usize,
        }
        let base_cases = [
            [-0.4, 0.1, 0.25, -0.15],
            [1000.0, 999.9, 1000.15, 999.85],
            [-1000.0, -999.9, -1000.15, -999.85],
        ];
        for &beta in &[0.5, 3.5, 20.0] {
            for base in base_cases {
                let mut g = [0.0; 4];
                let _ = modified_log_sum_exp_and_softmax(&mut g, &base, beta).unwrap();

                // Check gradient: ∂ L_beta(x) / ∂ x_j = g_j
                for j in 0..4 {
                    let args = &mut Args { base, beta, idx: j };
                    deriv1_approx_eq(g[j], base[j], args, 1e-8, |xj, a| {
                        let mut x = a.base;
                        x[a.idx] = xj;
                        modified_log_sum_exp(&x, a.beta)
                    });
                }

                // Check Jacobian of modified softmax: ∂ g_i / ∂ x_j = beta * g_i * (δ_{ij} - g_j)
                let jac_tol = 1e-7 * beta;
                for i in 0..4 {
                    for j in 0..4 {
                        let delta = if i == j { 1.0 } else { 0.0 };
                        let dg_i_dx_j = beta * g[i] * (delta - g[j]);
                        let args = &mut Args { base, beta, idx: j };
                        deriv1_approx_eq(dg_i_dx_j, base[j], args, jac_tol, |xj, a| {
                            let mut x = a.base;
                            x[a.idx] = xj;
                            let mut gv = [0.0; 4];
                            modified_softmax(&mut gv, &x, a.beta)?;
                            Ok(gv[i])
                        });
                    }
                }
            }
        }
    }
}
