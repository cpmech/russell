use crate::StrError;

/// Computes the shifted softmax weights into `g` and returns `(a, s)` where `a = max_i x_i`
/// and `s = sum_{i != k} exp(x_i - a)` (Blanchard, Higham, and Higham 2021, Algorithm 4.1).
#[inline]
fn softmax_core(g: &mut [f64], x: &[f64]) -> Result<(f64, f64), StrError> {
    if x.is_empty() {
        return Err("x must not be empty");
    }
    if g.len() != x.len() {
        return Err("g and x must have the same length");
    }
    let mut a = x[0];
    let mut k = 0;
    if a.is_nan() {
        g.fill(f64::NAN);
        return Ok((f64::NAN, 0.0));
    }
    for (i, &xi) in x.iter().enumerate().skip(1) {
        if xi.is_nan() {
            g.fill(f64::NAN);
            return Ok((f64::NAN, 0.0));
        }
        if xi > a {
            a = xi;
            k = i;
        }
    }
    if !a.is_finite() {
        g.fill(f64::NAN);
        return Ok((a, 0.0));
    }
    let mut s = 0.0;
    for i in 0..x.len() {
        if i == k {
            g[i] = 1.0;
        } else {
            let w = (x[i] - a).exp();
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
    if x.is_empty() {
        return Err("x must not be empty");
    }
    let mut a = x[0];
    let mut k = 0;
    if a.is_nan() {
        return Ok(f64::NAN);
    }
    for (i, &xi) in x.iter().enumerate().skip(1) {
        if xi.is_nan() {
            return Ok(f64::NAN);
        }
        if xi > a {
            a = xi;
            k = i;
        }
    }
    if !a.is_finite() {
        return Ok(a);
    }
    let mut s = 0.0;
    for (i, &xi) in x.iter().enumerate() {
        if i != k {
            s += (xi - a).exp();
        }
    }
    Ok(a + s.ln_1p())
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
    softmax_core(g, x)?;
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
    let (a, s) = softmax_core(g, x)?;
    Ok(a + s.ln_1p())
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
}
