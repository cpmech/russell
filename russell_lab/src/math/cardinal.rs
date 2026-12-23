/// Cutoff below which `sinhc`, `tanhc`, `sinc`, `cosc2`, and `expm1c` use their Maclaurin series
const SMALL_Z_TOL: f64 = 1.0e-4;

/// Upper cutoff above which `sinhc` switches to its shifted asymptotic exponential form
/// to avoid premature overflow of `sinh(z)` on `(710.48, 717.04)`
const SINHC_LARGE_Z: f64 = 710.0;

/// Cutoff below which `tanhc_deriv_over_z` evaluates its 9-term Maclaurin polynomial in `z^2`
///
/// Verified against 50-digit arbitrary-precision arithmetic to achieve worst-case relative error
/// `< 3e-15` across the entire real line.
const TANHC_D1_OVER_Z_TOL: f64 = 0.2;

/// Evaluates the hyperbolic sinc function `sinhc(z) = sinh(z) / z`
///
/// Uses a degree-4 Maclaurin expansion for `|z| < 1e-4` to avoid `0/0` indeterminacy at the origin,
/// direct `sinh(z) / z` on `1e-4 <= |z| <= 710.0`, and the factored exponential form
/// `(exp(700) / (2 |z|)) * exp(|z| - 700)` on `710.0 < |z| <= 720.0` so finite values on
/// `(710.48, 717.04)` stay full double precision without premature overflow of `sinh(z)`.
///
/// ```text
///            sinh(z)        z²     z⁴
/// sinhc(z) = ——————— = 1 + ———— + ————— + O(z⁶)
///               z            6     120
/// ```
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::math::sinhc;
///
/// assert_eq!(sinhc(0.0), 1.0);
/// approx_eq(sinhc(1.0), 1.0_f64.sinh(), 1e-15);
/// assert_eq!(sinhc(-2.5), sinhc(2.5));
/// ```
#[inline]
pub fn sinhc(z: f64) -> f64 {
    let az = z.abs();
    if az < SMALL_Z_TOL {
        let z2 = z * z;
        1.0 + z2 * (1.0 / 6.0 + z2 / 120.0)
    } else if az <= SINHC_LARGE_Z {
        z.sinh() / z
    } else if az <= 720.0 {
        (700.0_f64.exp() / (2.0 * az)) * (az - 700.0).exp()
    } else if az.is_nan() {
        f64::NAN
    } else {
        f64::INFINITY
    }
}

/// Evaluates the hyperbolic tangent sinc function `tanhc(z) = tanh(z) / z`
///
/// Uses a degree-4 Maclaurin expansion for `|z| < 1e-4` to avoid `0/0` indeterminacy at the origin.
/// Overflow-safe for all finite arguments and returns `0.0` for `±inf`.
///
/// ```text
///            tanh(z)        z²     2 z⁴
/// tanhc(z) = ——————— = 1 - ———— + —————— + O(z⁶)
///               z            3      15
/// ```
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::math::tanhc;
///
/// assert_eq!(tanhc(0.0), 1.0);
/// approx_eq(tanhc(1.0), 1.0_f64.tanh(), 1e-15);
/// assert_eq!(tanhc(-3.0), tanhc(3.0));
/// ```
#[inline]
pub fn tanhc(z: f64) -> f64 {
    if z.abs() < SMALL_Z_TOL {
        let z2 = z * z;
        1.0 + z2 * (-1.0 / 3.0 + (2.0 / 15.0) * z2)
    } else {
        z.tanh() / z
    }
}

/// Evaluates the scaled derivative `g(z) = tanhc'(z) / z = (sech²(z) - tanhc(z)) / z²`
///
/// Uses a 9-term Horner Maclaurin polynomial in `z²` for `|z| < 0.2` to avoid catastrophic
/// cancellation between `sech²(z)` and `tanh(z) / z` near the origin, achieving `< 3e-15`
/// relative error across the entire real line.
///
/// ```text
///        tanhc'(z)   sech²(z) - tanh(z)/z      2    8       34
/// g(z) = ————————— = ———————————————————— = - ——— + —— z² - ——— z⁴ + ...
///            z                z²               3    15      105
/// ```
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::math::tanhc_deriv_over_z;
///
/// approx_eq(tanhc_deriv_over_z(0.0), -2.0 / 3.0, 1e-15);
/// assert_eq!(tanhc_deriv_over_z(-0.5), tanhc_deriv_over_z(0.5));
/// ```
#[inline]
pub fn tanhc_deriv_over_z(z: f64) -> f64 {
    let az = z.abs();
    if az < TANHC_D1_OVER_Z_TOL {
        let z2 = z * z;
        const C0: f64 = -2.0 / 3.0;
        const C2: f64 = 8.0 / 15.0;
        const C4: f64 = -34.0 / 105.0;
        const C6: f64 = 496.0 / 2835.0;
        const C8: f64 = -2764.0 / 31185.0;
        const C10: f64 = 87376.0 / 2027025.0;
        const C12: f64 = -1859138.0 / 91216125.0;
        const C14: f64 = 102473312.0 / 10854718875.0;
        const C16: f64 = -887722324.0 / 206239658625.0;
        C0 + z2 * (C2 + z2 * (C4 + z2 * (C6 + z2 * (C8 + z2 * (C10 + z2 * (C12 + z2 * (C14 + z2 * C16)))))))
    } else if az.is_infinite() {
        0.0
    } else {
        let t = z.tanh();
        let sech2 = 1.0 - t * t;
        (sech2 - t / z) / (z * z)
    }
}

/// Evaluates `(tanhc(z), tanhc_deriv_over_z(z))` together, sharing a single `tanh(z)` call
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::math::{tanhc, tanhc_and_deriv_over_z, tanhc_deriv_over_z};
///
/// let (c1, c2) = tanhc_and_deriv_over_z(0.75);
/// approx_eq(c1, tanhc(0.75), 1e-15);
/// approx_eq(c2, tanhc_deriv_over_z(0.75), 1e-15);
/// ```
#[inline]
pub fn tanhc_and_deriv_over_z(z: f64) -> (f64, f64) {
    let az = z.abs();
    if az < TANHC_D1_OVER_Z_TOL {
        (tanhc(z), tanhc_deriv_over_z(z))
    } else if az.is_infinite() {
        (0.0, 0.0)
    } else {
        let t = z.tanh();
        let c1 = t / z;
        let sech2 = 1.0 - t * t;
        let c2 = (sech2 - c1) / (z * z);
        (c1, c2)
    }
}

/// Evaluates the unnormalized cardinal sine `sinc(z) = sin(z) / z`
///
/// Note: this is the **unnormalized** mathematical cardinal sine `sin(z) / z`, not the
/// signal-processing convention `sin(π z) / (π z)`.
///
/// ```text
///          sin(z)        z²     z⁴
/// sinc(z) = —————— = 1 - ———— + ————— + O(z⁶)
///             z           6     120
/// ```
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::math::sinc;
///
/// assert_eq!(sinc(0.0), 1.0);
/// approx_eq(sinc(1.0), 1.0_f64.sin(), 1e-15);
/// assert_eq!(sinc(-1.2), sinc(1.2));
/// ```
#[inline]
pub fn sinc(z: f64) -> f64 {
    if z.abs() < SMALL_Z_TOL {
        let z2 = z * z;
        1.0 + z2 * (-1.0 / 6.0 + z2 / 120.0)
    } else {
        z.sin() / z
    }
}

/// Evaluates the quadratic cosine complement `cosc2(z) = (1 - cos(z)) / z²`
///
/// Uses a degree-4 Maclaurin expansion for `|z| < 1e-4` and the cancellation-free half-angle
/// identity `2 sin²(z / 2) / z²` otherwise, avoiding catastrophic cancellation in `1 - cos(z)`
/// for small non-zero angles.
///
/// ```text
///            1 - cos(z)   2 sin²(z/2)   1     z²     z⁴
/// cosc2(z) = —————————— = ——————————— = —— - ———— + ————— + O(z⁶)
///                z²            z²        2    24     720
/// ```
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::math::cosc2;
///
/// assert_eq!(cosc2(0.0), 0.5);
/// approx_eq(cosc2(1e-6), 0.5 - 1e-12 / 24.0, 1e-15);
/// assert_eq!(cosc2(-2.0), cosc2(2.0));
/// ```
#[inline]
pub fn cosc2(z: f64) -> f64 {
    if z.abs() < SMALL_Z_TOL {
        let z2 = z * z;
        0.5 + z2 * (-1.0 / 24.0 + z2 / 720.0)
    } else {
        let s = (0.5 * z).sin();
        2.0 * s * s / (z * z)
    }
}

/// Evaluates the regularized exponential quotient `expm1c(z) = (exp(z) - 1) / z`
///
/// Uses a degree-4 Maclaurin expansion for `|z| < 1e-4` and `f64::exp_m1(z) / z` otherwise,
/// remaining strictly positive and smooth across `z = 0`.
///
/// ```text
///             exp(z) - 1        z    z²    z³    z⁴
/// expm1c(z) = —————————— = 1 + ——— + ——— + ——— + ————— + O(z⁵)
///                 z             2     6    24     120
/// ```
///
/// # Examples
///
/// ```
/// use russell_lab::approx_eq;
/// use russell_lab::math::expm1c;
///
/// assert_eq!(expm1c(0.0), 1.0);
/// approx_eq(expm1c(1.0), 1.0_f64.exp_m1(), 1e-15);
/// ```
#[inline]
pub fn expm1c(z: f64) -> f64 {
    if z.abs() < SMALL_Z_TOL {
        1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
    } else if z.is_infinite() {
        if z.is_sign_positive() { f64::INFINITY } else { 0.0 }
    } else {
        z.exp_m1() / z
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approx_eq;

    #[test]
    fn cardinal_zero_and_parity_identities_hold() {
        assert_eq!(sinhc(0.0), 1.0);
        assert_eq!(tanhc(0.0), 1.0);
        approx_eq(tanhc_deriv_over_z(0.0), -2.0 / 3.0, 1e-15);
        assert_eq!(sinc(0.0), 1.0);
        assert_eq!(cosc2(0.0), 0.5);
        assert_eq!(expm1c(0.0), 1.0);

        for &z in &[1e-15, 1e-8, 5e-5, 1e-4, 0.1, 0.2, 0.5, 2.5, 15.0, 100.0] {
            assert_eq!(sinhc(-z), sinhc(z));
            assert_eq!(tanhc(-z), tanhc(z));
            assert_eq!(tanhc_deriv_over_z(-z), tanhc_deriv_over_z(z));
            assert_eq!(sinc(-z), sinc(z));
            assert_eq!(cosc2(-z), cosc2(z));
            assert!(sinhc(z) >= 1.0);
            assert!(tanhc(z) > 0.0 && tanhc(z) <= 1.0);
            assert!(tanhc_deriv_over_z(z) < 0.0);
            assert!(cosc2(z) >= 0.0);
            assert!(expm1c(z) > 0.0);
            assert!(expm1c(-z) > 0.0);
        }
    }

    #[test]
    fn cardinal_threshold_continuity_is_machine_accurate() {
        let lo = f64::from_bits(SMALL_Z_TOL.to_bits() - 1);
        let hi = SMALL_Z_TOL;
        approx_eq(sinhc(lo), sinhc(hi), 1e-15);
        approx_eq(tanhc(lo), tanhc(hi), 1e-15);
        approx_eq(sinc(lo), sinc(hi), 1e-15);
        approx_eq(cosc2(lo), cosc2(hi), 1e-15);
        approx_eq(expm1c(lo), expm1c(hi), 1e-15);
        approx_eq(expm1c(-lo), expm1c(-hi), 1e-15);

        let d_lo = f64::from_bits(TANHC_D1_OVER_Z_TOL.to_bits() - 1);
        let d_hi = TANHC_D1_OVER_Z_TOL;
        approx_eq(tanhc_deriv_over_z(d_lo), tanhc_deriv_over_z(d_hi), 5e-15);

        let s_lo = SINHC_LARGE_Z;
        let s_hi = f64::from_bits(SINHC_LARGE_Z.to_bits() + 1);
        let rel = (sinhc(s_hi) - sinhc(s_lo)).abs() / sinhc(s_lo);
        assert!(rel < 1e-12, "sinhc large-z jump rel={rel}");
    }

    #[test]
    fn cardinal_matches_high_precision_cas_oracles() {
        // 50-digit SymPy/mpmath + WolframScript reference values
        let cases_sinhc = [
            (1e-6_f64, 1.000_000_000_000_166_8_f64),
            (0.5, 1.042_190_610_987_494_8),
            (2.0, 1.813_430_203_923_509_3),
            (710.5, 2.592_001_892_754_097_0e305),
            (715.0, 2.318_560_983_669_101_1e307),
        ];
        for &(z, ref_val) in &cases_sinhc {
            let rel = (sinhc(z) - ref_val).abs() / ref_val;
            assert!(rel < 1e-14, "sinhc({z}) rel={rel}");
        }

        let cases_tanhc = [
            (1e-6_f64, 0.999_999_999_999_666_7_f64),
            (0.1, 0.996_679_946_249_558_1),
            (1.0, 0.761_594_155_955_764_9),
            (5.0, 0.199_981_840_852_519_02),
        ];
        for &(z, ref_val) in &cases_tanhc {
            let rel = (tanhc(z) - ref_val).abs() / ref_val;
            assert!(rel < 1e-14, "tanhc({z}) rel={rel}");
        }

        let cases_tanhc_d1 = [
            (1e-6_f64, -0.666_666_666_666_133_3_f64),
            (1e-3, -0.666_666_133_333_657_1),
            (0.1, -0.661_365_540_211_839_2),
            (0.2, -0.645_840_453_960_085_0),
            (0.5, -0.551_146_326_216_368_4),
            (2.0, -0.102_840_741_296_186_0),
        ];
        for &(z, ref_val) in &cases_tanhc_d1 {
            let (c1, c2) = tanhc_and_deriv_over_z(z);
            approx_eq(c1, tanhc(z), 1e-15);
            let rel = (c2 - ref_val).abs() / ref_val.abs();
            assert!(rel < 5e-15, "tanhc_deriv_over_z({z}) rel={rel}");
        }

        // cosc2 near theta = 1e-6 where naive (1 - cos(z))/z^2 loses 12 digits
        let z_small = 1.0e-6_f64;
        let ref_cosc2_1e6 = 0.499_999_999_999_958_3_f64;
        assert!((cosc2(z_small) - ref_cosc2_1e6).abs() / ref_cosc2_1e6 < 1e-15);
        approx_eq(cosc2(std::f64::consts::PI), 2.0 / (std::f64::consts::PI * std::f64::consts::PI), 1e-15);
        approx_eq(sinc(std::f64::consts::FRAC_PI_2), 2.0 / std::f64::consts::PI, 1e-15);
        approx_eq(expm1c(-1.0), 1.0 - (-1.0_f64).exp(), 1e-15);
    }

    #[test]
    fn cardinal_extremes_and_non_finite_are_safe() {
        assert!(sinhc(717.0).is_finite());
        assert!(sinhc(720.0).is_infinite());
        assert_eq!(sinhc(f64::INFINITY), f64::INFINITY);
        assert_eq!(sinhc(f64::NEG_INFINITY), f64::INFINITY);
        assert!(sinhc(f64::NAN).is_nan());

        assert_eq!(tanhc(1e300), 1e-300);
        assert_eq!(tanhc(f64::INFINITY), 0.0);
        assert_eq!(tanhc(f64::NEG_INFINITY), 0.0);
        assert!(tanhc(f64::NAN).is_nan());

        assert_eq!(tanhc_deriv_over_z(f64::INFINITY), 0.0);
        assert_eq!(tanhc_deriv_over_z(f64::NEG_INFINITY), 0.0);
        assert_eq!(tanhc_and_deriv_over_z(f64::INFINITY), (0.0, 0.0));
        assert_eq!(tanhc_and_deriv_over_z(f64::NEG_INFINITY), (0.0, 0.0));
        assert!(tanhc_deriv_over_z(f64::NAN).is_nan());
        approx_eq(tanhc_deriv_over_z(1e100), -1e-300, 1e-314);

        assert!(sinc(f64::NAN).is_nan());
        assert!(cosc2(f64::NAN).is_nan());
        assert_eq!(cosc2(1e200), 0.0);

        assert_eq!(expm1c(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1c(f64::NEG_INFINITY), 0.0);
        assert!(expm1c(f64::NAN).is_nan());
    }

    #[test]
    fn tanhc_derivative_matches_fourth_order_finite_differences() {
        let h = 1e-4;
        for &z in &[1e-3, 0.05, 0.19, 0.21, 0.5, 1.5, 4.0] {
            let fd = (-tanhc(z + 2.0 * h) + 8.0 * tanhc(z + h) - 8.0 * tanhc(z - h) + tanhc(z - 2.0 * h)) / (12.0 * h);
            let exact = z * tanhc_deriv_over_z(z);
            approx_eq(exact, fd, 1e-11);
        }
    }
}
