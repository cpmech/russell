/// Calculates negative one raised to the power of n  
///
/// Calculates:
///
/// ```text
///           ⎧  1  if n is even
/// (-1)ⁿ = ⎨
///           ⎩ -1  if n is odd
/// ```
///
/// {1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1}
///
/// # Examples
///
/// ```
/// use russell_lab::math;
///
/// let v: Vec<_> = (0..11).into_iter().map(|n| math::neg_one_pow_n(n)).collect();
/// assert_eq!(&v, &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
/// ```
#[inline]
pub fn neg_one_pow_n(n: i32) -> f64 {
    // this formula works for negative integers as well, e.g.,
    // Mathematica: Simplify[(-1)^n == (-1)^-n, Assumptions -> {n \[Element] Integers}]
    //   True
    if n & 1 == 0 {
        // even
        1.0
    } else {
        // odd
        -1.0
    }
}

/// Evaluates the sign function
///
/// ```text
///           ⎧ -1   if x < 0
/// sign(x) = ⎨  0   if x = 0
///           ⎩  1   if x > 0
///
///           |x|    x
/// sign(x) = ——— = ———
///            x    |x|
///
/// sign(x) = 2 · heaviside(x) - 1
/// ```
///
/// See: <https://mathworld.wolfram.com/Sign.html>
///
/// See also: <https://en.wikipedia.org/wiki/Sign_function>
///
/// # Examples
///
/// ![sign](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_sign.svg)
///
/// ```
/// use russell_lab::math;
///
/// assert_eq!(math::sign(-0.5), -1.0);
/// assert_eq!(math::sign( 0.0),  0.0);
/// assert_eq!(math::sign( 0.5),  1.0);
/// ```
#[inline]
pub fn sign(x: f64) -> f64 {
    if x < 0.0 {
        -1.0
    } else if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Evaluates the ramp function (Macaulay brackets)
///
/// ```text
///           ⎧ 0   if x < 0
/// ramp(x) = ⎨
///           ⎩ x   otherwise
///
/// ramp(x) = max(x, 0)
///
///           x + |x|
/// ramp(x) = ———————
///              2
///
/// ramp(x) =〈x〉  (Macaulay brackets)
///
/// ramp(x) = x · heaviside(x)
/// ```
///
/// See: <https://mathworld.wolfram.com/RampFunction.html>
///
/// See also: <https://en.wikipedia.org/wiki/Ramp_function>
///
/// # Examples
///
/// ![ramp](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_ramp.svg)
///
/// ```
/// use russell_lab::math;
///
/// assert_eq!(math::ramp(-0.5), 0.0);
/// assert_eq!(math::ramp( 0.0), 0.0);
/// assert_eq!(math::ramp( 0.5), 0.5);
/// ```
#[inline]
pub fn ramp(x: f64) -> f64 {
    if x < 0.0 { 0.0 } else { x }
}

/// Evaluates the Heaviside step function (derivative of ramp(x))
///
/// ```text
///                ⎧ 0    if x < 0
/// heaviside(x) = ⎨ 1/2  if x = 0
///                ⎩ 1    if x > 0
///
/// heaviside(x) = ½ + ½ · sign(x)
/// ```
///
/// See: <https://mathworld.wolfram.com/HeavisideStepFunction.html>
///
/// See also: <https://en.wikipedia.org/wiki/Heaviside_step_function>
///
/// # Examples
///
/// ![heaviside](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_heaviside.svg)
///
/// ```
/// use russell_lab::math;
///
/// assert_eq!(math::heaviside(-0.5), 0.0);
/// assert_eq!(math::heaviside( 0.0), 0.5);
/// assert_eq!(math::heaviside( 0.5), 1.0);
/// ```
#[inline]
pub fn heaviside(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else if x > 0.0 {
        1.0
    } else {
        0.5
    }
}

/// Evaluates the boxcar function
///
/// ```text
///                   ⎧ 0    if x < a or  x > b
/// boxcar(x; a, b) = ⎨ 1/2  if x = a or  x = b
///                   ⎩ 1    if x > a and x < b
/// with b > a
/// ```
///
/// See <https://mathworld.wolfram.com/BoxcarFunction.html>
///
/// See also: <https://en.wikipedia.org/wiki/Boxcar_function>
///
/// # Panics
///
/// **Warning:** This function panics if `a ≥ b`.
///
/// # Relation with the Heaviside function
///
/// Note that:
///
/// ```text
/// boxcar(x; a, b) = heaviside(x - a) - heaviside(x - b)
/// ```
///
/// Considering that `b > a`, the difference `H(x - a) - H(x - b)` can be tabulated as follows:
///
/// |             |          | `x < b`         | `x = b`               | `x > b`             |
/// |:-----------:|:--------:|:---------------:|:---------------------:|:-------------------:|
/// |             | `H(x-a)` | `H(x-b)=0 `     | `H(x-b)=1/2 `         | `H(x-b)=1 `         |
/// | **`x < a`** | `0`      | `  0 - 0 = 0`   | impossible            | impossible          |
/// | **`x = a`** | `1/2`    | `1/2 - 0 = 1/2` | `1/2 - 1/2 = 0`       | impossible          |
/// | **`x > a`** | `1`      | `  1 - 0 = 1`   | `  1 - 1/2 = 1/2`     | `1 - 1 = 0`         |
///
/// which corresponds to the definition of the `boxcar(x; a, b)` function given earlier.
///
/// # Examples
///
/// ![boxcar](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_boxcar.svg)
///
/// ```
/// use russell_lab::math;
///
/// let (a, b) = (1.0, 2.0);
/// assert_eq!(math::boxcar(      0.0, a, b), 0.0);
/// assert_eq!(math::boxcar(        a, a, b), 0.5);
/// assert_eq!(math::boxcar((a+b)/2.0, a, b), 1.0);
/// assert_eq!(math::boxcar(        b, a, b), 0.5);
/// assert_eq!(math::boxcar(      3.0, a, b), 0.0);
/// ```
#[inline]
pub fn boxcar(x: f64, a: f64, b: f64) -> f64 {
    if a >= b {
        panic!("b must be greater than a");
    }
    if x < a || x > b {
        0.0
    } else if x > a && x < b {
        1.0
    } else {
        0.5
    }
}

/// Evaluates the standard logistic (sigmoid) function
///
/// ```text
///                   1
/// logistic(x) = ———————————
///               1 + exp(-x)
/// ```
///
/// To avoid overflow for large negative `x`, the function is evaluated in the shifted form
/// of Blanchard, Higham, and Higham (2021, Algorithm 4.1):
///
/// ```text
///               ⎧ 1 / (1 + exp(-x))        if x ≥ 0
/// logistic(x) = ⎨
///               ⎩ exp(x) / (1 + exp(x))    if x < 0
/// ```
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
/// * <https://mathworld.wolfram.com/SigmoidFunction.html>
/// * <https://en.wikipedia.org/wiki/Logistic_function>
///
/// # Examples
///
/// ![logistic](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_logistic.svg)
///
/// ```
/// use russell_lab::{approx_eq, math};
///
/// approx_eq(math::logistic(-2.0), 0.11920292202211756, 1e-15);
/// approx_eq(math::logistic( 2.0), 0.88079707797788244, 1e-15);
/// ```
#[inline]
pub fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Returns the first derivative of the standard logistic function
///
/// ```text
/// d logistic(x)                                    exp(-|x|)
/// ————————————— = logistic(x)·(1 - logistic(x)) = ————————————————
///      dx                                         (1 + exp(-|x|))²
/// ```
///
/// Using the symmetric shifted form avoids exponential overflow for large `|x|` and
/// avoids catastrophic cancellation in `1 - logistic(x)` for large positive `x`.
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
/// * <https://en.wikipedia.org/wiki/Logistic_function>
///
/// # Examples
///
/// ![logistic_deriv1](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_logistic_deriv1.svg)
///
/// ```
/// use russell_lab::{approx_eq, math};
///
/// let y = 0.10499358540350652;
/// approx_eq(math::logistic_deriv1(-2.0), y, 1e-15);
/// approx_eq(math::logistic_deriv1( 2.0), y, 1e-15);
/// ```
#[inline]
pub fn logistic_deriv1(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    let d = 1.0 + e;
    e / (d * d)
}

/// Evaluates the smooth ramp (softplus) function
///
/// ```text
///                  ln(1 + exp(β·x))
/// smooth_ramp(x) = ————————————————
///                         β
/// with β > 0
/// ```
///
/// Recognizing that `smooth_ramp(x; β) = log_sum_exp([0, β·x]) / β`, this function uses
/// the overflow-safe shifted `ln_1p` form of Blanchard, Higham, and Higham (2021, Algorithm 4.1)
/// to avoid exponential overflow and preserve accuracy when `exp(-|β·x|)` is small:
///
/// ```text
///                  ⎧ x + ln1p(exp(-β·x)) / β   if β·x ≥ 0
/// smooth_ramp(x) = ⎨
///                  ⎩ ln1p(exp(β·x)) / β        if β·x < 0
/// ```
///
/// See also [crate::math::log_sum_exp()].
///
/// # References
///
/// * Blanchard P, Higham DJ, and Higham NJ (2021) Accurately computing the log-sum-exp and
///   softmax functions, *IMA Journal of Numerical Analysis*, 41(4):2311–2330,
///   <https://doi.org/10.1093/imanum/draa038>
/// * Pedroso DM, Zhang Y, and Ehlers W (2017) Solution of liquid-gas-solid coupled equations
///   for porous media considering dynamics and hysteretic retention behavior,
///   [Journal of Engineering Mechanics](https://ascelibrary.org/doi/10.1061/%28ASCE%29EM.1943-7889.0001208)
///
/// # Examples
///
/// ![smooth_ramp](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_smooth_ramp.svg)
///
/// ```
/// use russell_lab::{approx_eq, math};
///
/// let beta = 10.0;
/// approx_eq(math::smooth_ramp(-2.0, beta), 0.0, 1e-9);
/// approx_eq(math::smooth_ramp( 2.0, beta), 2.0, 1e-9);
/// ```
#[inline]
pub fn smooth_ramp(x: f64, beta: f64) -> f64 {
    let bx = beta * x;
    if bx >= 0.0 {
        x + (-bx).exp().ln_1p() / beta
    } else {
        bx.exp().ln_1p() / beta
    }
}

/// Returns the first derivative of smooth_ramp
///
/// ```text
/// d smooth_ramp(x)                   ⎧ 1 / (1 + exp(-β·x))           if β·x ≥ 0
/// ———————————————— = logistic(β·x) = ⎨
///        dx                          ⎩ exp(β·x) / (1 + exp(β·x))     if β·x < 0
/// ```
///
/// Uses the overflow-safe shifted softmax form of Blanchard, Higham, and Higham (2021, Algorithm 4.1).
/// See [smooth_ramp()] and [logistic()] for further information.
///
/// # Examples
///
/// ![smooth_ramp_deriv1](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_smooth_ramp_deriv1.svg)
///
/// ```
/// use russell_lab::{approx_eq, math};
///
/// let beta = 10.0;
/// approx_eq(math::smooth_ramp_deriv1(-2.0, beta), 0.0, 1e-8);
/// approx_eq(math::smooth_ramp_deriv1( 2.0, beta), 1.0, 1e-8);
/// ```
#[inline]
pub fn smooth_ramp_deriv1(x: f64, beta: f64) -> f64 {
    let bx = beta * x;
    if bx >= 0.0 {
        1.0 / (1.0 + (-bx).exp())
    } else {
        let e = bx.exp();
        e / (1.0 + e)
    }
}

/// Returns the second derivative of smooth_ramp
///
/// ```text
/// d² smooth_ramp(x)       β · exp(-|β·x|)
/// ————————————————— = ——————————————————————
///        dx²           (1 + exp(-|β·x|))²
/// ```
///
/// Uses the symmetric overflow-safe form derived from the shifted softmax of
/// Blanchard, Higham, and Higham (2021, Algorithm 4.1).
/// See [smooth_ramp()] and [logistic_deriv1()] for further information.
///
/// # Examples
///
/// ![smooth_ramp_deriv2](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_smooth_ramp_deriv2.svg)
///
/// ```
/// use russell_lab::{approx_eq, math};
///
/// let beta = 10.0;
/// approx_eq(math::smooth_ramp_deriv2(-2.0, beta), 0.0, 1e-7);
/// approx_eq(math::smooth_ramp_deriv2( 2.0, beta), 0.0, 1e-7);
/// ```
#[inline]
pub fn smooth_ramp_deriv2(x: f64, beta: f64) -> f64 {
    let e = (-(beta * x).abs()).exp();
    let d = 1.0 + e;
    beta * e / (d * d)
}

/// Evaluates the superquadric function involving sin(x)
///
/// ```text
/// suq_sin(x;k) = sign(sin(x)) · |sin(x)|ᵏ
/// ```
///
/// `suq_sin(x;k)` is the `f(ω;m)` function from <https://en.wikipedia.org/wiki/Superquadrics>
///
/// # Examples
///
/// ![suq_sin](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_suq_sin.svg)
///
/// ```
/// use russell_lab::{approx_eq, math};
///
/// approx_eq(math::suq_sin(-math::PI / 2.0, 2.0), -1.0, 1e-15);
/// approx_eq(math::suq_sin(            0.0, 2.0),  0.0, 1e-15);
/// approx_eq(math::suq_sin( math::PI / 2.0, 2.0),  1.0, 1e-15);
/// ```
///
/// This function is useful to plot superquadric surfaces as shown below (see the examples directory).
///
/// ![superquadric](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_superquadric.jpg)
#[inline]
pub fn suq_sin(x: f64, k: f64) -> f64 {
    sign(f64::sin(x)) * f64::powf(f64::abs(f64::sin(x)), k)
}

/// Evaluates the superquadric function involving cos(x)
///
/// ```text
/// suq_cos(x;k) = sign(cos(x)) · |cos(x)|ᵏ
/// ```
///
/// `suq_cos(x;k)` is the `g(ω;m)` function from <https://en.wikipedia.org/wiki/Superquadrics>
///
/// # Examples
///
/// ![suq_cos](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_suq_cos.svg)
///
/// ```
/// use russell_lab::{approx_eq, math};
///
/// approx_eq(math::suq_cos(-math::PI / 2.0, 2.0), 0.0, 1e-15);
/// approx_eq(math::suq_cos(            0.0, 2.0), 1.0, 1e-15);
/// approx_eq(math::suq_cos( math::PI / 2.0, 2.0), 0.0, 1e-15);
/// ```
///
/// This function is useful to plot superquadric surfaces as shown below (see the examples directory).
///
/// ![superquadric](https://raw.githubusercontent.com/cpmech/russell/main/russell_lab/data/figures/math_plot_functions_superquadric.jpg)
#[inline]
pub fn suq_cos(x: f64, k: f64) -> f64 {
    sign(f64::cos(x)) * f64::powf(f64::abs(f64::cos(x)), k)
}

/// Holds factorial numbers up to 22! (exact double precision)
const FACTORIAL_22: [f64; 23] = [
    1.0,                      // 0
    1.0,                      // 1
    2.0,                      // 2
    6.0,                      // 3
    24.0,                     // 4
    120.0,                    // 5
    720.0,                    // 6
    5040.0,                   // 7
    40320.0,                  // 8
    362880.0,                 // 9
    3628800.0,                // 10
    39916800.0,               // 11
    479001600.0,              // 12
    6227020800.0,             // 13
    87178291200.0,            // 14
    1307674368000.0,          // 15
    20922789888000.0,         // 16
    355687428096000.0,        // 17
    6402373705728000.0,       // 18
    121645100408832000.0,     // 19
    2432902008176640000.0,    // 20
    51090942171709440000.0,   // 21
    1124000727777607680000.0, // 22
];

/// Returns the factorial of n smaller than or equal to 22 by table lookup
///
/// See: <https://mathworld.wolfram.com/Factorial.html>
///
/// See also: <https://en.wikipedia.org/wiki/Factorial>
///
/// # Panics
///
/// Will panic if n > 22
///
/// # Reference
///
/// According to the reference, factorials up to 22! have exact double precision representations
/// (52 bits of mantissa, not counting powers of two that are absorbed into the exponent)
///
/// * Press WH, Teukolsky SA, Vetterling WT, Flannery BP (2007) Numerical Recipes: The Art of
///   Scientific Computing. Third Edition. Cambridge University Press. 1235p.
///
/// # Examples
///
/// ```
/// use russell_lab::math;
///
/// assert_eq!(math::factorial_lookup_22(0), 1.0);
/// assert_eq!(math::factorial_lookup_22(1), 1.0);
/// assert_eq!(math::factorial_lookup_22(2), 2.0);
/// assert_eq!(math::factorial_lookup_22(3), 6.0);
/// assert_eq!(math::factorial_lookup_22(22), 1_124_000_727_777_607_680_000.0);
/// ```
pub fn factorial_lookup_22(n: usize) -> f64 {
    if n > 22 {
        panic!("factorial_lookup_22 requires n ≤ 22");
    }
    FACTORIAL_22[n]
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{approx_eq, deriv1_approx_eq};
    use std::f64::consts::PI;

    #[test]
    fn neg_one_pow_n_works() {
        let mut n: i32 = -12;
        while n < 12 {
            assert_eq!(neg_one_pow_n(n), f64::powi(-1.0, n));
            n += 1;
        }
    }

    #[test]
    #[should_panic(expected = "b must be greater than a")]
    fn boxcar_panics_on_incorrect_input() {
        boxcar(0.0, 0.0, 0.0);
    }

    #[test]
    fn sign_ramp_heaviside_boxcar_work() {
        let xx = [-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0];
        let (a, b) = (-1.2, 0.4);
        for x in xx {
            let s = sign(x);
            let r = ramp(x);
            let h = heaviside(x);
            let bxc = boxcar(x, a, b);
            if x == 0.0 {
                assert_eq!(s, 0.0);
            } else {
                assert_eq!(s, f64::abs(x) / x);
            }
            assert_eq!(s, 2.0 * h - 1.0);
            assert_eq!(r, f64::max(x, 0.0));
            assert_eq!(r, (x + f64::abs(x)) / 2.0);
            assert_eq!(r, x * h);
            assert_eq!(h, 0.5 + 0.5 * s);
            assert_eq!(bxc, heaviside(x - a) - heaviside(x - b));
        }
    }

    #[test]
    fn logistic_and_deriv_work() {
        struct Arguments {}
        let args = &mut Arguments {};
        let f = |x: f64, _: &mut Arguments| Ok(logistic(x));
        let xx = [-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0];
        for x in xx {
            let l = logistic(x);
            let d = logistic_deriv1(x);
            approx_eq(l, 0.5 + 0.5 * f64::tanh(x / 2.0), 1e-14);
            deriv1_approx_eq(d, x, args, 1e-10, f);
        }

        // Exact value at zero
        assert_eq!(logistic(0.0), 0.5);
        assert_eq!(logistic_deriv1(0.0), 0.25);

        // Tail accuracy and exact symmetry at x = ±40 (where 1 - logistic(40) would cancel to 0)
        let ref_l_neg40 = 4.248_354_255_291_589e-18;
        let ref_d_40 = 4.248_354_255_291_589e-18;
        assert!((logistic(-40.0) - ref_l_neg40).abs() / ref_l_neg40 < 1e-14);
        assert_eq!(logistic_deriv1(40.0), logistic_deriv1(-40.0));
        assert!((logistic_deriv1(40.0) - ref_d_40).abs() / ref_d_40 < 1e-14);

        // Extreme positive and negative arguments: finite, NaN-free, exact asymptotic limits
        for &mag in &[1000.0, 1e6, 1e12] {
            let lp = logistic(mag);
            let ln = logistic(-mag);
            let dp = logistic_deriv1(mag);
            let dn = logistic_deriv1(-mag);
            assert!(lp.is_finite() && ln.is_finite() && dp.is_finite() && dn.is_finite());
            assert_eq!(lp, 1.0);
            assert_eq!(ln, 0.0);
            assert_eq!(dp, 0.0);
            assert_eq!(dn, 0.0);
        }

        // Non-finite special cases
        assert_eq!(logistic(f64::INFINITY), 1.0);
        assert_eq!(logistic(f64::NEG_INFINITY), 0.0);
        assert!(logistic(f64::NAN).is_nan());
        assert_eq!(logistic_deriv1(f64::INFINITY), 0.0);
        assert_eq!(logistic_deriv1(f64::NEG_INFINITY), 0.0);
        assert!(logistic_deriv1(f64::NAN).is_nan());
    }

    #[test]
    fn smooth_ramp_and_deriv_work() {
        // Values at x = 0
        for &beta in &[0.5, 2.0, 10.0] {
            approx_eq(smooth_ramp(0.0, beta), std::f64::consts::LN_2 / beta, 1e-15);
            assert_eq!(smooth_ramp_deriv1(0.0, beta), 0.5);
            assert_eq!(smooth_ramp_deriv2(0.0, beta), 0.25 * beta);
        }

        // Small s = exp(-|beta * x|) accuracy where 1 + s rounds to 1 without ln_1p
        // Reference from 300-digit mpmath and 20-digit WolframScript:
        //   smooth_ramp(-4, 10)       = 4.2483542552915889863e-19
        //   smooth_ramp_deriv1(-4, 10)= 4.2483542552915889773e-18
        //   smooth_ramp_deriv2(±4, 10)= 4.2483542552915889592e-17
        let ref_r = 4.248_354_255_291_589e-19;
        let ref_d1 = 4.248_354_255_291_589e-18;
        let ref_d2 = 4.248_354_255_291_589e-17;
        assert!((smooth_ramp(-4.0, 10.0) - ref_r).abs() / ref_r < 1e-14);
        assert!((smooth_ramp_deriv1(-4.0, 10.0) - ref_d1).abs() / ref_d1 < 1e-14);
        assert!((smooth_ramp_deriv2(-4.0, 10.0) - ref_d2).abs() / ref_d2 < 1e-14);
        assert_eq!(smooth_ramp_deriv2(4.0, 10.0), smooth_ramp_deriv2(-4.0, 10.0));
        approx_eq(smooth_ramp(4.0, 10.0), 4.0, 1e-15);
        approx_eq(smooth_ramp_deriv1(4.0, 10.0), 1.0, 1e-15);

        // No hard cutoff at |beta * x| = 500: accurate sub-1e-200 tail preserved
        let ref_r_500 = 1.289_058_852_324_645_6e-220;
        let ref_d1_500 = 6.446_583_320_475_553e-218;
        let ref_d2_500 = 3.223_936_318_569_824e-215;
        assert!((smooth_ramp(-1.0, 500.1) - ref_r_500).abs() / ref_r_500 < 1e-13);
        assert!((smooth_ramp_deriv1(-1.0, 500.1) - ref_d1_500).abs() / ref_d1_500 < 1e-13);
        assert!((smooth_ramp_deriv2(1.0, 500.1) - ref_d2_500).abs() / ref_d2_500 < 1e-13);
        assert_eq!(smooth_ramp_deriv2(-1.0, 500.1), smooth_ramp_deriv2(1.0, 500.1));

        // Extreme positive and negative arguments: finite, NaN-free, exact asymptotic limits
        for &beta in &[1.0, 10.0, 100.0] {
            for &mag in &[1000.0, 1e6, 1e12] {
                let rp = smooth_ramp(mag, beta);
                let rn = smooth_ramp(-mag, beta);
                let d1p = smooth_ramp_deriv1(mag, beta);
                let d1n = smooth_ramp_deriv1(-mag, beta);
                let d2p = smooth_ramp_deriv2(mag, beta);
                let d2n = smooth_ramp_deriv2(-mag, beta);
                assert!(rp.is_finite() && rn.is_finite());
                assert!(d1p.is_finite() && d1n.is_finite());
                assert!(d2p.is_finite() && d2n.is_finite());
                assert_eq!(rp, mag);
                assert_eq!(rn, 0.0);
                assert_eq!(d1p, 1.0);
                assert_eq!(d1n, 0.0);
                assert_eq!(d2p, 0.0);
                assert_eq!(d2n, 0.0);
            }
        }

        // Even when beta * x overflows f64, shifted formulas remain finite and exact
        assert_eq!(smooth_ramp(1e308, 10.0), 1e308);
        assert_eq!(smooth_ramp(-1e308, 10.0), 0.0);
        assert_eq!(smooth_ramp_deriv1(1e308, 10.0), 1.0);
        assert_eq!(smooth_ramp_deriv1(-1e308, 10.0), 0.0);
        assert_eq!(smooth_ramp_deriv2(1e308, 10.0), 0.0);
        assert_eq!(smooth_ramp_deriv2(-1e308, 10.0), 0.0);

        // Finite-difference derivative checks across multiple beta values
        struct Arguments {
            beta: f64,
        }
        let f = |x: f64, args: &mut Arguments| Ok(smooth_ramp(x, args.beta));
        let g = |x: f64, args: &mut Arguments| Ok(smooth_ramp_deriv1(x, args.beta));
        let xx = [-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0];
        for &beta in &[0.5, 2.0, 10.0] {
            let args = &mut Arguments { beta };
            for &x in &xx {
                let d = smooth_ramp_deriv1(x, beta);
                let d2 = smooth_ramp_deriv2(x, beta);
                deriv1_approx_eq(d, x, args, 1e-8, f);
                deriv1_approx_eq(d2, x, args, 1e-7, g);
            }
        }
    }

    #[test]
    fn suq_sin_and_cos_work() {
        approx_eq(suq_sin(0.0, 1.0), 0.0, 1e-14);
        approx_eq(suq_sin(PI, 1.0), 0.0, 1e-14);
        approx_eq(suq_sin(PI / 2.0, 0.0), 1.0, 1e-14);
        approx_eq(suq_sin(PI / 2.0, 1.0), 1.0, 1e-14);
        approx_eq(suq_sin(PI / 2.0, 2.0), 1.0, 1e-14);
        approx_eq(suq_sin(PI / 4.0, 2.0), 0.5, 1e-14);
        approx_eq(suq_sin(-PI / 4.0, 2.0), -0.5, 1e-14);

        approx_eq(suq_cos(0.0, 1.0), 1.0, 1e-14);
        approx_eq(suq_cos(PI, 1.0), -1.0, 1e-14);
        approx_eq(suq_cos(PI / 2.0, 0.0), 1.0, 1e-14); // because sign(cos(pi/2))=1
        approx_eq(suq_cos(PI / 2.0, 1.0), 0.0, 1e-14);
        approx_eq(suq_cos(PI / 2.0, 2.0), 0.0, 1e-14);
        approx_eq(suq_cos(PI / 4.0, 2.0), 0.5, 1e-14);
        approx_eq(suq_cos(-PI / 4.0, 2.0), 0.5, 1e-14);
    }

    #[test]
    #[should_panic(expected = "factorial_lookup_22 requires n ≤ 22")]
    fn factorial_lookup_22_captures_error() {
        factorial_lookup_22(23);
    }

    #[test]
    fn factorial_lookup_22_works() {
        assert_eq!(factorial_lookup_22(0), 1.0);
        assert_eq!(factorial_lookup_22(1), 1.0);
        assert_eq!(factorial_lookup_22(2), 2.0);
        assert_eq!(factorial_lookup_22(3), 6.0);
        assert_eq!(factorial_lookup_22(4), 24.0);
        assert_eq!(factorial_lookup_22(10), 3628800.0,);
        assert_eq!(factorial_lookup_22(22), 1_124_000_727_777_607_680_000.0);
    }
}
