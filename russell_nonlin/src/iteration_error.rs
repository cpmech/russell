use super::{Config, Status};
use russell_lab::Vector;

/// Calculates the iteration error
pub(crate) struct IterationError {
    /// Holds max(‖G‖∞,|N|) at iteration 0
    pub(crate) residual_0: f64,

    /// Indicates whether at least one finite residual was analyzed in the current step attempt
    pub(crate) has_residual: bool,

    /// Holds max(‖G‖∞,|N|)
    pub(crate) residual_max: f64,

    /// Holds max(‖δu‖∞,|δλ|)
    pub(crate) delta_max: f64,

    /// Holds ‖(δu, δλ)‖₂
    pub(crate) delta_l2: f64,

    /// RMS error on (δu,δλ)
    pub(crate) delta_rms: f64,

    /// Holds `c₂ᵏ = ‖(u_cand − u₀, λ_cand − λ₀)‖₂` for the cumulative state-load step chord
    /// (arclength trust ball, distinct from the unit-tangent sphere `chord` used in stepsize control)
    pub(crate) chord_l2: f64,

    /// Converged on (‖G‖∞,|N|)
    pub(crate) residual_converged: bool,

    /// Diverging on (‖G‖∞,|N|)
    pub(crate) residual_diverging: bool,

    /// Converged on RMS(δu,δλ)
    pub(crate) delta_converged: bool,

    /// Diverging on max(‖δu‖∞,|δλ|)
    pub(crate) delta_diverging: bool,

    /// Previous `residual_max`
    residual_max_prev: f64,

    /// Previous `delta_max`
    delta_max_prev: f64,

    /// Tolerance on max(‖G‖∞,|N|)
    tol_abs_residual: f64,

    /// Absolute tolerance on RMS(δu,δλ)
    tol_abs_delta: f64,

    /// Relative tolerance on RMS(δu,δλ)
    tol_rel_delta: f64,

    /// Allowed `delta_max`
    allowed_delta_max: f64,

    /// Allowed Euclidean step length for the single update and the cumulative chord
    allowed_step_l2: f64,

    /// Previous `residual_diverging`
    prev_residual_diverging: bool,

    /// Previous `delta_diverging`
    prev_delta_diverging: bool,

    /// Number of large max(‖δu‖∞,|δλ|)
    n_large_delta: usize,

    /// Number of continued `residual_diverging`
    n_continued_residual_divergence: usize,

    /// Number of continued `delta_diverging`
    n_continued_delta_divergence: usize,

    /// Maximum allowed number of continued divergence on ‖G,N‖∞
    n_cont_residual_divergence_max: usize,

    /// Maximum allowed number of continued divergence on ‖δu,δλ‖∞
    n_cont_delta_divergence_max: usize,

    /// Maximum allowed number of iterations
    n_iteration_max: usize,

    /// Disables the relative delta analysis
    disable_rel_delta_analysis: bool,

    /// Scaling vector for RMS(δu,δλ)
    scaling: Vector,
}

impl IterationError {
    /// Creates a new instance
    pub fn new(config: &Config, ndim: usize) -> Self {
        Self {
            residual_0: 0.0,
            has_residual: false,
            residual_max: 0.0,
            delta_max: 0.0,
            delta_l2: 0.0,
            delta_rms: 0.0,
            chord_l2: 0.0,
            residual_converged: false,
            residual_diverging: false,
            delta_converged: false,
            delta_diverging: false,
            residual_max_prev: 0.0,
            delta_max_prev: 0.0,
            tol_abs_residual: config.tol_abs_residual,
            tol_abs_delta: config.tol_abs_delta,
            tol_rel_delta: config.tol_rel_delta,
            allowed_delta_max: config.delta_max_allowed,
            allowed_step_l2: f64::INFINITY,
            prev_residual_diverging: false,
            prev_delta_diverging: false,
            n_large_delta: 0,
            n_continued_residual_divergence: 0,
            n_continued_delta_divergence: 0,
            n_cont_residual_divergence_max: config.n_cont_residual_divergence_max,
            n_cont_delta_divergence_max: config.n_cont_delta_divergence_max,
            n_iteration_max: config.n_iteration_max,
            disable_rel_delta_analysis: config.disable_rel_delta_analysis,
            scaling: Vector::new(ndim + 1), // +1 for λ
        }
    }

    /// Resets the convergence flags, cached norms, and divergence counters
    pub fn reset(&mut self, u: &Vector, l: f64) {
        self.residual_0 = 0.0;
        self.has_residual = false;
        self.residual_max = 0.0;
        self.delta_max = 0.0;
        self.delta_l2 = 0.0;
        self.delta_rms = 0.0;
        self.chord_l2 = 0.0;
        self.residual_converged = false;
        self.residual_diverging = false;
        self.delta_converged = false;
        self.delta_diverging = false;
        self.residual_max_prev = 0.0;
        self.delta_max_prev = 0.0;
        self.prev_residual_diverging = false;
        self.prev_delta_diverging = false;
        self.n_large_delta = 0;
        self.n_continued_residual_divergence = 0;
        self.n_continued_delta_divergence = 0;
        self.allowed_step_l2 = f64::INFINITY;
        let ndim = self.scaling.dim() - 1; // -1 due to λ
        for i in 0..ndim {
            self.scaling[i] = self.tol_abs_delta + self.tol_rel_delta * f64::abs(u[i]);
        }
        self.scaling[ndim] = self.tol_abs_delta + self.tol_rel_delta * f64::abs(l);
    }

    /// Sets the allowed Euclidean step length for the arclength trust region
    ///
    /// The same bound applies to the single update `‖(δu, δλ)‖₂` and to the cumulative chord
    /// `‖(u_cand − u₀, λ_cand − λ₀)‖₂`. The default `f64::INFINITY` leaves the Natural method
    /// without a relative bound and is also set by [IterationError::reset].
    pub(crate) fn set_allowed_step_l2(&mut self, value: f64) {
        self.allowed_step_l2 = value;
    }

    /// Checks if the solution has converged based on any criterion
    pub fn converged(&self) -> bool {
        self.residual_converged || self.delta_converged
    }

    /// Analyzes convergence on max(‖G‖∞,|N|)
    ///
    /// Returns true if NaN or Inf is found, false otherwise (success)
    pub fn analyze_residual(&mut self, iteration: usize, gg: &Vector, nn: f64) -> bool {
        // Check for NaN or Inf directly without letting idamax or f64::max swallow NaN.
        if !nn.is_finite() {
            self.residual_max = f64::abs(nn);
            return true;
        }
        let mut residual_max = f64::abs(nn);
        for &g in gg.as_data() {
            if !g.is_finite() {
                self.residual_max = f64::abs(g);
                return true;
            }
            let abs_g = f64::abs(g);
            if abs_g > residual_max {
                residual_max = abs_g;
            }
        }
        self.residual_max = residual_max;
        if !self.has_residual {
            self.residual_0 = self.residual_max;
            self.has_residual = true;
        }

        // check convergence
        self.residual_converged = self.residual_max < self.tol_abs_residual;

        // check if diverging
        self.prev_residual_diverging = self.residual_diverging;
        self.residual_diverging = if iteration == 0 {
            false
        } else {
            self.residual_max > self.residual_max_prev
        };

        // increment continued divergence counter, resetting whenever the residual stops growing
        if self.prev_residual_diverging && self.residual_diverging {
            self.n_continued_residual_divergence += 1;
        } else if !self.residual_diverging {
            self.n_continued_residual_divergence = 0;
        }

        // for subsequent iterations
        self.residual_max_prev = self.residual_max;

        // success, no NaN or Inf found
        false
    }

    /// Analyzes convergence on RMS(δu,δλ) and norms of (δu,δλ)
    ///
    /// `x` may be simply `δu` or the augmented vector `(δu, δλ)`
    ///
    /// Returns true if NaN or Inf is found, false otherwise (success)
    pub fn analyze_delta(&mut self, iteration: usize, x: &Vector) -> bool {
        // One pass accumulates everything the three measures need: the max-abs value for the
        // ℓ∞ norm, the sum of squares for the ℓ₂ norm, and the scaled sum for the RMS. The
        // 2-norm uses the same Blue scaling as `dnrm2` (which `Norm::Euc` calls), accumulated
        // in units of the running maximum with no second pass and no allocation. The norms are
        // unconditional because the absolute ceiling and the arclength trust region need them
        // even when the relative analysis is disabled.
        //
        // A NaN never satisfies `abs > delta_max`, so `delta_max` stays finite and it is the
        // sum of squares -- hence `delta_l2` -- that carries the NaN to the check below.
        let dim = x.dim();
        let mut delta_max = 0.0;
        let mut tau = 0.0; // running maximum scale τ
        let mut zeta = 0.0; // dynamically scaled sum of squares ζ (‖x‖₂ = τ √ζ)
        let mut sum_scaled = 0.0;
        for i in 0..dim {
            let xi = x[i];
            let abs = f64::abs(xi);
            if abs > delta_max {
                delta_max = abs;
            }
            let yi = xi / self.scaling[i];
            sum_scaled += yi * yi;

            // Accumulate in units of the running maximum τ so the squares neither overflow nor
            // underflow. The `abs != 0.0` guard only drops exact zeros, whose ratio would be
            // 0/0; a NaN fails it too, so `NaN/tau` still lands in `zeta` and is not lost.
            if abs > tau {
                zeta = 1.0 + zeta * (tau / abs) * (tau / abs);
                tau = abs;
            } else if abs != 0.0 {
                let ratio = abs / tau;
                zeta += ratio * ratio;
            }
        }
        self.delta_max = delta_max;
        self.delta_l2 = tau * f64::sqrt(zeta);

        // check for NaN or Inf
        if !self.delta_max.is_finite() || !self.delta_l2.is_finite() {
            return true;
        }

        // check if diverging
        self.prev_delta_diverging = self.delta_diverging;
        self.delta_diverging = if iteration == 0 { false } else { self.delta_max > self.delta_max_prev };

        // increment continued divergence counter, resetting whenever the step update stops growing
        if self.prev_delta_diverging && self.delta_diverging {
            self.n_continued_delta_divergence += 1;
        } else if !self.delta_diverging {
            self.n_continued_delta_divergence = 0;
        }

        // for subsequent iterations
        self.delta_max_prev = self.delta_max;

        // Gate only the relative analysis; the trust region still works when it is disabled. The
        // scaled sum above is simply ignored here instead of being skipped.
        if self.disable_rel_delta_analysis {
            self.delta_rms = 0.0;
            self.delta_converged = false;
            return false; // ok
        }

        // compute RMS(δu,δλ) from the scaled sum accumulated in the loop above
        self.delta_rms = f64::sqrt(sum_scaled / (dim as f64));

        // check convergence
        self.delta_converged = self.delta_rms <= 1.0;

        // success, no NaN or Inf found
        false
    }

    /// Analyzes the cumulative chord of the current step
    ///
    /// The chord is `‖(u_candidate − u₀, λ_candidate − λ₀)‖₂`, with `u_candidate = u_cur + x[0..ndim]` and
    /// `λ_candidate = l_cur + x[ndim]`, where `x = (δu, δλ)`. `u_candidate` is the corrected iterate after
    /// the current Newton update — the point the iteration would land on if the step were
    /// accepted — not the predictor of the step, which is a different point that the chord does
    /// not measure. It measures how far the corrected point has drifted from the step origin,
    /// not just the size of the last update, and it is what catches a run of individually small
    /// corrections that walk out of the trust region.
    ///
    /// The loop writes only scalars: no heap allocation is performed.
    ///
    /// Returns true if NaN or Inf is found, false otherwise (success)
    pub(crate) fn analyze_chord(&mut self, u0: &Vector, l0: f64, u_cur: &Vector, l_cur: f64, x: &Vector) -> bool {
        let ndim = u0.dim();
        let mut tau = 0.0;
        let mut zeta = 0.0;
        for i in 0..ndim {
            let du = u_cur[i] + x[i] - u0[i];
            let abs = f64::abs(du);
            if abs > tau {
                zeta = 1.0 + zeta * (tau / abs) * (tau / abs);
                tau = abs;
            } else if abs != 0.0 {
                let ratio = abs / tau;
                zeta += ratio * ratio;
            }
        }
        let dl = l_cur + x[ndim] - l0;
        let abs_l = f64::abs(dl);
        if abs_l > tau {
            zeta = 1.0 + zeta * (tau / abs_l) * (tau / abs_l);
            tau = abs_l;
        } else if abs_l != 0.0 {
            let ratio = abs_l / tau;
            zeta += ratio * ratio;
        }
        self.chord_l2 = tau * f64::sqrt(zeta);
        !self.chord_l2.is_finite()
    }

    /// Checks the absolute and arclength trust-region bounds
    ///
    /// The checks are, in order:
    ///
    /// 1. the absolute ℓ∞ ceiling `delta_max > allowed_delta_max`;
    /// 2. the single-update Euclidean bound `delta_l2 > allowed_step_l2`;
    /// 3. the cumulative chord bound `chord_l2 > allowed_step_l2`.
    ///
    /// A violation increments `n_large_delta` once and returns [Status::LargeDelta]. The caller
    /// runs this before [IterationError::converged], so a step that crept outside the ball
    /// cannot be accepted on its delta convergence. When it returns None,
    /// [IterationError::capture_failures] cannot return `LargeDelta` for the same iteration:
    /// its own ℓ∞ test is the same one made here, and the call ordering keeps the counter from
    /// being incremented twice.
    pub(crate) fn check_large_delta(&mut self) -> Option<Status> {
        if self.delta_max > self.allowed_delta_max || self.delta_l2 > self.allowed_step_l2 || self.chord_l2 > self.allowed_step_l2 {
            self.n_large_delta += 1;
            return Some(Status::LargeDelta);
        }
        None
    }

    /// Captures eventual failures
    pub fn capture_failures(&mut self, iteration: usize) -> Status {
        // large (‖δu‖∞,|δλ|)
        //
        // The trust-region path calls check_large_delta first, so this arm only fires for a
        // caller that did not run it; in either case n_large_delta is incremented once.
        if self.delta_max > self.allowed_delta_max {
            self.n_large_delta += 1;
            return Status::LargeDelta;
        }

        // continued divergence on residual
        if self.n_continued_residual_divergence >= self.n_cont_residual_divergence_max {
            return Status::ContinuedResidualDivergence;
        }

        // continued divergence on delta
        if self.n_continued_delta_divergence >= self.n_cont_delta_divergence_max {
            return Status::ContinuedDeltaDivergence;
        }

        // max number of iterations reached
        if iteration == self.n_iteration_max - 1 {
            return Status::ReachedMaxIterations;
        }

        // no failure
        Status::Success
    }
}

#[cfg(test)]
mod tests {
    use super::IterationError;
    use crate::{Config, Status};
    use russell_lab::{Norm, Vector, vec_norm};

    /// The 2-norm the loop computes must agree with `Norm::Euc` for vectors in the normal range.
    #[test]
    fn delta_l2_matches_vec_norm_euc_in_range() {
        let config = Config::new();
        let vectors = [
            &[2.0, -2.0, 2.0, -2.0, -3.0][..],
            &[-3.0, 2.0, 1.0, 1.0, 1.0][..],
            &[1.0e-9, 0.0][..],
            &[0.1, -0.2, 0.3, 0.4][..],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..],
            &[1.0e6, 3.0, -7.0, 1.0e-3][..],
            &[5.0e-12, -2.5e-12, 7.0e-12, 1.0e-13][..],
        ];
        for data in vectors {
            let x = Vector::from(&data);
            let mut err = IterationError::new(&config, x.dim());
            let u = Vector::new(x.dim());
            err.reset(&u, 0.0);
            let nan_or_inf = err.analyze_delta(0, &x);
            assert!(!nan_or_inf);
            let reference = vec_norm(&x, Norm::Euc);
            let rel = f64::abs(err.delta_l2 - reference) / reference;
            assert!(
                rel < 1.0e-15,
                "delta_l2={:?} vec_norm={:?} rel={:e} for {:?}",
                err.delta_l2,
                reference,
                rel,
                data
            );
        }
    }

    /// Out-of-range entries must not overflow or underflow: `[1e200, 1e200]` keeps a finite norm
    /// (the is_finite guard must not fire) and `[1e-200, 1e-200]` must not underflow to zero.
    #[test]
    fn delta_l2_is_scaled_for_huge_and_tiny_entries() {
        let config = Config::new();

        let expected = f64::sqrt(2.0) * 1.0e200;
        let x = Vector::from(&[1.0e200, 1.0e200]);
        let mut err = IterationError::new(&config, x.dim());
        let u = Vector::new(x.dim());
        err.reset(&u, 0.0);
        let nan_or_inf = err.analyze_delta(0, &x);
        assert!(!nan_or_inf);
        assert_eq!(err.delta_max, 1.0e200);
        assert!(err.delta_l2.is_finite());
        assert_eq!(err.delta_l2, expected);

        let expected = f64::sqrt(2.0) * 1.0e-200;
        let x = Vector::from(&[1.0e-200, 1.0e-200]);
        let mut err = IterationError::new(&config, x.dim());
        let u = Vector::new(x.dim());
        err.reset(&u, 0.0);
        let nan_or_inf = err.analyze_delta(0, &x);
        assert!(!nan_or_inf);
        assert_eq!(err.delta_l2, expected);
    }

    #[test]
    fn chord_l2_is_scaled_for_huge_and_tiny_entries() {
        let config = Config::new();
        let u0 = Vector::from(&[0.0]);
        let u_cur = Vector::from(&[0.0]);

        let expected_huge = f64::sqrt(2.0) * 1.0e200;
        let x_huge = Vector::from(&[1.0e200, 1.0e200]);
        let mut err = IterationError::new(&config, 1);
        err.reset(&u0, 0.0);
        assert!(!err.analyze_chord(&u0, 0.0, &u_cur, 0.0, &x_huge));
        assert!(err.chord_l2.is_finite());
        assert_eq!(err.chord_l2, expected_huge);

        let expected_tiny = f64::sqrt(2.0) * 1.0e-200;
        let x_tiny = Vector::from(&[1.0e-200, 1.0e-200]);
        err.reset(&u0, 0.0);
        assert!(!err.analyze_chord(&u0, 0.0, &u_cur, 0.0, &x_tiny));
        assert_eq!(err.chord_l2, expected_tiny);
    }

    #[test]
    fn consecutive_residual_divergence_resets_on_improvement() {
        let mut config = Config::new();
        config.set_n_cont_residual_divergence_max(3);
        let mut err = IterationError::new(&config, 1);
        let u = Vector::new(1);

        // Repeated 3-step bumps separated by reductions must converge rather than accumulating.
        err.reset(&u, 0.0);
        let seq = [1.0, 2.0, 3.0, 1e-2, 2e-2, 3e-2, 1e-4, 2e-4, 3e-4, 1e-11];
        for (k, &r) in seq.iter().enumerate() {
            let gg = Vector::from(&[r]);
            assert!(!err.analyze_residual(k, &gg, 0.0));
            assert_eq!(err.capture_failures(k), Status::Success);
        }
        assert_eq!(err.residual_0, 1.0);
        assert!(err.has_residual);
        assert!(err.residual_converged);

        // Truly sustained divergence still aborts with ContinuedResidualDivergence.
        err.reset(&u, 0.0);
        let bad = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut captured = Status::Success;
        for (k, &r) in bad.iter().enumerate() {
            let gg = Vector::from(&[r]);
            assert!(!err.analyze_residual(k, &gg, 0.0));
            captured = err.capture_failures(k);
            if captured.failure() {
                assert_eq!(k, 4);
                break;
            }
        }
        assert_eq!(captured, Status::ContinuedResidualDivergence);
    }

    #[test]
    fn consecutive_delta_divergence_resets_on_improvement() {
        let mut config = Config::new();
        config.set_n_cont_delta_divergence_max(1);
        let mut err = IterationError::new(&config, 1);
        let u = Vector::new(1);

        // Single isolated increases do not trigger pair-counted max=1.
        err.reset(&u, 0.0);
        let ok_seq = [1.0, 2.0, 0.5, 0.6, 0.1];
        for (k, &d) in ok_seq.iter().enumerate() {
            let x = Vector::from(&[d, 0.0]);
            assert!(!err.analyze_delta(k, &x));
            assert_eq!(err.capture_failures(k), Status::Success);
        }

        // Two consecutive increases after iteration 0 still trigger max=1.
        err.reset(&u, 0.0);
        let bad_seq = [1.0, 2.0, 3.0];
        let mut captured = Status::Success;
        for (k, &d) in bad_seq.iter().enumerate() {
            let x = Vector::from(&[d, 0.0]);
            assert!(!err.analyze_delta(k, &x));
            captured = err.capture_failures(k);
            if captured.failure() {
                assert_eq!(k, 2);
                break;
            }
        }
        assert_eq!(captured, Status::ContinuedDeltaDivergence);
    }

    #[test]
    fn analyze_residual_detects_nan_and_inf_and_reset_clears_cached_norms() {
        let config = Config::new();
        let u = Vector::new(2);

        // All-NaN residual with nn = 0.0 must return true and never mark residual_converged.
        let mut err = IterationError::new(&config, 2);
        err.reset(&u, 0.0);
        let gg_all_nan = Vector::from(&[f64::NAN, f64::NAN]);
        assert!(err.analyze_residual(0, &gg_all_nan, 0.0));
        assert!(!err.residual_converged);
        assert!(!err.converged());

        // Partial-NaN residuals (both leading and trailing) with nn = 0.0 must return true.
        for data in [[1.0, f64::NAN], [f64::NAN, 1.0], [0.0, f64::INFINITY], [f64::NEG_INFINITY, 0.0]] {
            err.reset(&u, 0.0);
            let gg = Vector::from(&data);
            assert!(err.analyze_residual(0, &gg, 0.0));
            assert!(!err.residual_converged);
        }

        // Non-finite nn must also return true even with finite gg.
        let gg_zero = Vector::from(&[0.0, 0.0]);
        for bad_nn in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            err.reset(&u, 0.0);
            assert!(err.analyze_residual(0, &gg_zero, bad_nn));
            assert!(!err.residual_converged);
        }

        // reset() must clear cached residual/delta norms and previous values.
        err.reset(&u, 0.0);
        assert!(!err.analyze_residual(0, &Vector::from(&[1.0, 2.0]), 0.5));
        assert!(!err.analyze_delta(0, &Vector::from(&[3.0, 4.0, 0.0])));
        assert_eq!(err.residual_max, 2.0);
        assert_eq!(err.delta_max, 4.0);
        assert!(err.delta_rms > 0.0);

        err.reset(&u, 0.0);
        assert_eq!(err.residual_max, 0.0);
        assert_eq!(err.delta_max, 0.0);
        assert_eq!(err.delta_rms, 0.0);
        assert_eq!(err.residual_max_prev, 0.0);
        assert_eq!(err.delta_max_prev, 0.0);
    }
}
