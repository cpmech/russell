use crate::StrError;
use crate::{OdeSolverTrait, Params, System, Workspace};
use russell_lab::{Vector, format_fortran, vec_add, vec_all_finite, vec_copy, vec_update};

/// Bias factor of the step-size control (Hairer-N酶rsett-Wanner Part I, Ch. II.9)
const STEP_CONTROL_BIAS: f64 = 0.65;

/// Factor to decrease the order when the cost per unit step of k-1 is smaller (ODEX)
const ORDER_CONTROL1: f64 = 0.8;

/// Factor to increase the order when the cost per unit step of k is smaller (ODEX)
const ORDER_CONTROL2: f64 = 0.9;

/// Factor to reduce the stepsize when the stability check fails (ODEX)
const STABILITY_REDUCTION: f64 = 0.5;

/// Returns the number of sub-steps of column k: n_k = 2 (k + 1)
fn n_substeps(k: usize) -> usize {
    2 * (k + 1)
}

/// Returns the number of function evaluations needed to compute columns 0..=k, including f0
fn cost_per_step(k: usize) -> usize {
    (k + 1) * (k + 2) + 1
}

/// Returns the largest target column index (the last column is reserved for the error estimate)
fn max_target_k(k_max: usize) -> usize {
    k_max.saturating_sub(2).max(1)
}

/// Returns the initial target column based on the relative tolerance (ODEX)
fn initial_target_k(rel_tol: f64, k_max: usize) -> usize {
    let log10_r = f64::log10(f64::max(1.0e-10, rel_tol));
    let target = (0.5 - 0.6 * log10_r).floor() as i64;
    target.clamp(1, max_target_k(k_max) as i64) as usize
}

/// Implements the Gragg-Bulirsch-Stoer (GBS) extrapolation method
///
/// This is an explicit method for non-stiff ODE systems with adaptive order and
/// adaptive step size. The Gragg modified midpoint method is used with the fixed
/// sub-step sequence `n_k = 2 k` and the resulting approximations are extrapolated
/// using the Aitken-Neville algorithm. Order selection, early termination, and the
/// convergence window follow the ODEX algorithm of Hairer-N酶rsett-Wanner.
///
/// # References
///
/// 1. E. Hairer, S. P. N酶rsett, G. Wanner (2008) Solving Ordinary Differential Equations I.
///    Non-stiff Problems. Second Revised Edition. Corrected 3rd printing 2008. Springer Series
///    in Computational Mathematics, 528p
pub(crate) struct Extrapolation<'a, A> {
    /// Holds the parameters
    params: Params,

    /// ODE system
    system: System<'a, A>,

    /// System dimension
    ndim: usize,

    /// Previous row of the extrapolation table (T[k-1][j])
    row_prev: Vec<Vector>,

    /// Current row of the extrapolation table (T[k][j])
    row_cur: Vec<Vector>,

    /// Diagonal approximations T[k][k] of all computed columns
    diag: Vec<Vector>,

    /// Extrapolated solution of the selected column for the next accept
    w: Vector,

    /// Function evaluation scratch vector: f(x, y) at the start of the step
    f0: Vector,

    /// Modified midpoint scratch vectors: z_{m-1}, z_m, z_{m+1}
    z_prev: Vector,
    z_curr: Vector,
    z_next: Vector,

    /// Function evaluation scratch vector used by the modified midpoint method
    zf: Vector,

    /// Index of the selected extrapolation column (0-based)
    selected_k: usize,

    /// Target (optimal) extrapolation column tracked across steps (0-based)
    target_k: usize,

    /// Target column used in the current step
    step_target: usize,

    /// Last computed column with a finite error estimate
    k_last: usize,

    /// Indicates that the current step should be rejected in variable-step mode
    step_rejected: bool,

    /// Stepsize proposed when the current step is rejected
    reject_h_new: f64,

    /// Error estimates of the columns of the current step
    errors: Vec<f64>,

    /// Optimal steps for each order of the current step
    optimal_step: Vec<f64>,

    /// Work per unit step for each order of the current step
    cost_per_time: Vec<f64>,

    /// Indicates that f0 holds f(x, y) from a rejected attempt and can be reused
    f0_valid: bool,
}

impl<'a, A> Extrapolation<'a, A> {
    /// Allocates a new instance
    pub fn new(params: Params, system: System<'a, A>) -> Result<Self, StrError> {
        let ndim = system.ndim;
        let k_max = params.gbs.k_max;
        let target_k = initial_target_k(params.tol.rel, k_max);
        Ok(Extrapolation {
            params,
            system,
            ndim,
            row_prev: vec![Vector::new(ndim); k_max],
            row_cur: vec![Vector::new(ndim); k_max],
            diag: vec![Vector::new(ndim); k_max],
            w: Vector::new(ndim),
            f0: Vector::new(ndim),
            z_prev: Vector::new(ndim),
            z_curr: Vector::new(ndim),
            z_next: Vector::new(ndim),
            zf: Vector::new(ndim),
            selected_k: 1,
            target_k,
            step_target: target_k,
            k_last: 1,
            step_rejected: false,
            reject_h_new: 0.0,
            errors: vec![f64::INFINITY; k_max],
            optimal_step: vec![0.0; k_max],
            cost_per_time: vec![f64::INFINITY; k_max],
            f0_valid: false,
        })
    }

    /// Computes the optimal stepsize for column k, clamped to the ParamsStep limits
    fn optimal_step_size(&self, h: f64, error: f64, k: usize) -> f64 {
        let exp = 1.0 / ((2 * k + 1) as f64);
        let fac = self.params.step.m_safety / f64::powf(error / STEP_CONTROL_BIAS, exp);
        let factor = fac.clamp(self.params.step.m_min, self.params.step.m_max);
        h * factor
    }

    /// Returns the target column decreased by one if the lower order has a smaller cost per unit step
    fn decrease_target(&self, target: usize) -> usize {
        let lower = target > 1 && self.cost_per_time[target - 1] < ORDER_CONTROL1 * self.cost_per_time[target];
        if lower { target - 1 } else { target }
    }

    /// Computes the Gragg modified midpoint approximation over [x, x + h_total]
    /// using n sub-steps and stores the result in row_cur[0]
    ///
    /// f0 must hold f(x, y) and is reused across all extrapolation columns.
    fn modified_midpoint(&mut self, work: &mut Workspace, x: f64, y: &Vector, h_total: f64, n: usize, args: &mut A) -> Result<(), StrError> {
        let h = h_total / (n as f64);

        // z0 = y; z1 = z0 + h f(x, z0)
        vec_copy(&mut self.z_prev, y).unwrap();
        vec_copy(&mut self.z_curr, y).unwrap();
        vec_update(&mut self.z_curr, h, &self.f0).unwrap();

        // z_{m+1} = z_{m-1} + 2 h f(x + m h, z_m), m = 1 .. n-1
        for m in 1..n {
            let xm = x + (m as f64) * h;
            work.stats.n_function += 1;
            (self.system.function)(&mut self.zf, xm, &self.z_curr, args)?;
            vec_copy(&mut self.z_next, &self.z_prev).unwrap();
            vec_update(&mut self.z_next, 2.0 * h, &self.zf).unwrap();
            std::mem::swap(&mut self.z_prev, &mut self.z_curr);
            std::mem::swap(&mut self.z_curr, &mut self.z_next);
        }

        // final extrapolation with the Gragg smoothing step
        work.stats.n_function += 1;
        (self.system.function)(&mut self.zf, x + h_total, &self.z_curr, args)?;
        vec_add(&mut self.row_cur[0], 0.5, &self.z_curr, 0.5, &self.z_prev).unwrap();
        vec_update(&mut self.row_cur[0], 0.5 * h, &self.zf).unwrap();
        Ok(())
    }
}

/// Computes the scaled RMS norm of the difference between a and b
///
/// The scaling factors are `sk_i = abs_tol + rel_tol * max(|y_i|, |a_i|)` and the result
/// is bounded from below by `1e-10`. Non-finite inputs or intermediate values return
/// infinity instead of being masked by `f64::max`.
fn scaled_rms_diff(a: &Vector, b: &Vector, y: &Vector, abs_tol: f64, rel_tol: f64) -> f64 {
    let ndim = a.dim();
    if ndim == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..ndim {
        let sk = abs_tol + rel_tol * f64::max(f64::abs(y[i]), f64::abs(a[i]));
        let diff = a[i] - b[i];
        if !sk.is_finite() || !(sk > 0.0) || !diff.is_finite() {
            return f64::INFINITY;
        }
        let ratio = diff / sk;
        sum += ratio * ratio;
    }
    if !sum.is_finite() {
        return f64::INFINITY;
    }
    let err = f64::sqrt(sum / (ndim as f64));
    f64::max(err, 1.0e-10)
}

impl<'a, A> OdeSolverTrait<A> for Extrapolation<'a, A> {
    /// Enables dense output
    fn enable_dense_output(&mut self) -> Result<(), StrError> {
        Err("dense output is not available for the Gbs method")
    }

    /// Calculates the quantities required to update x and y
    fn step(&mut self, work: &mut Workspace, x: f64, y: &Vector, h: f64, args: &mut A) -> Result<(), StrError> {
        let k_max = self.params.gbs.k_max;
        let max_target = max_target_k(k_max);
        let target = self.target_k.clamp(1, max_target);
        self.step_target = target;
        let previous_rejected = work.follows_reject_step;

        // f0 = f(x, y); reuse it from the previous rejected attempt when possible
        if !(previous_rejected && self.f0_valid) {
            work.stats.n_function += 1;
            (self.system.function)(&mut self.f0, x, y, args)?;
            self.f0_valid = true;
        }

        // Column loop with order selection, early termination, and the convergence window
        let mut max_error = f64::INFINITY;
        let mut reject_target = target;
        let mut reject_h = h;
        let mut last_finite_k = 1;
        let mut stopped = false;

        for k in 0..k_max {
            let n = n_substeps(k);
            self.modified_midpoint(work, x, y, h, n, args)?;

            // Aitken-Neville extrapolation of the current row (incremental form, HNW Eq. 9.10)
            for j in 1..=k {
                let inv_ratio = 1.0 / (((k + 1) as f64 / ((k - j + 1) as f64)).powi(2) - 1.0);
                vec_add(&mut self.z_next, 1.0, &self.row_cur[j - 1], -1.0, &self.row_prev[j - 1]).unwrap();
                vec_copy(&mut self.z_prev, &self.row_cur[j - 1]).unwrap();
                vec_copy(&mut self.row_cur[j], &self.z_prev).unwrap();
                vec_update(&mut self.row_cur[j], inv_ratio, &self.z_next).unwrap();
            }

            if k >= 1 {
                vec_copy(&mut self.diag[k], &self.row_cur[k]).unwrap();
                let error = scaled_rms_diff(&self.row_cur[k], &self.row_cur[k - 1], y, self.params.tol.abs, self.params.tol.rel);
                self.errors[k] = error;

                // stability/divergence check: reject and reduce the stepsize
                if !error.is_finite() || error > 1.0e15 || (k > 1 && error > max_error) {
                    reject_target = target;
                    reject_h = h * STABILITY_REDUCTION;
                    stopped = true;
                } else {
                    last_finite_k = k;
                    max_error = f64::max(4.0 * error, 1.0);

                    // optimal stepsize and work per unit step for this order
                    let opt = self.optimal_step_size(h, error, k);
                    self.optimal_step[k] = opt;
                    self.cost_per_time[k] = (cost_per_step(k) as f64) / opt;

                    // convergence window (HNW Part I, Ch. II.9 / ODEX, Eq. 9.28)
                    if k + 1 == target && target > 1 && !previous_rejected {
                        if error <= 1.0 {
                            stopped = true;
                        } else {
                            let n0 = n_substeps(0) as f64;
                            let ratio = ((n_substeps(target) as f64) * (n_substeps(target + 1) as f64)) / (n0 * n0);
                            if error > ratio * ratio {
                                let new_target = self.decrease_target(k);
                                reject_target = new_target;
                                reject_h = self.optimal_step[new_target];
                                stopped = true;
                            }
                        }
                    } else if k == target {
                        if error <= 1.0 {
                            stopped = true;
                        } else if k + 1 >= k_max || error > f64::powi((n_substeps(k + 1) as f64) / (n_substeps(0) as f64), 2) {
                            let new_target = self.decrease_target(target);
                            reject_target = new_target;
                            reject_h = self.optimal_step[new_target];
                            stopped = true;
                        }
                    } else if k == target + 1 {
                        if error > 1.0 {
                            let new_target = self.decrease_target(target);
                            reject_target = new_target;
                            reject_h = self.optimal_step[new_target];
                        }
                        stopped = true;
                    }
                }
            }

            if stopped {
                break;
            }
            std::mem::swap(&mut self.row_prev, &mut self.row_cur);
        }
        self.k_last = last_finite_k;

        // Prefer the most accurate converged column; never reject a step because of a
        // lower-order column when a higher-order column has already converged.
        let mut converged_k: Option<usize> = None;
        let mut converged_error = f64::INFINITY;
        for k in 1..=self.k_last {
            let error = self.errors[k];
            if error.is_finite() && error <= 1.0 && error <= converged_error {
                converged_k = Some(k);
                converged_error = error;
            }
        }
        if let Some(k) = converged_k {
            self.selected_k = k;
            work.rel_error = converged_error;
            vec_copy(&mut self.w, &self.diag[k]).unwrap();
            self.step_rejected = false;
            self.k_last = k;
            vec_all_finite(&self.w, self.params.debug)?;
            return Ok(());
        }

        // No converged column (variable-step rejection or fixed-step fallback): keep the
        // most accurate finite column so that fixed-step mode never discards a better one.
        let mut best_k: Option<usize> = None;
        let mut best_error = f64::INFINITY;
        for k in 1..=self.k_last {
            let error = self.errors[k];
            if error.is_finite() && error < best_error {
                best_k = Some(k);
                best_error = error;
            }
        }
        let (selected_k, selected_error) = match best_k {
            Some(k) => (k, best_error),
            None => (self.k_last.max(1), f64::INFINITY),
        };
        self.selected_k = selected_k;
        work.rel_error = selected_error;
        vec_copy(&mut self.w, &self.diag[selected_k]).unwrap();
        self.step_rejected = true;
        self.target_k = reject_target.clamp(1, max_target);
        self.reject_h_new = reject_h;
        vec_all_finite(&self.w, self.params.debug)?;
        Ok(())
    }

    /// Updates x and y and computes the next stepsize
    fn accept(&mut self, work: &mut Workspace, x: &mut f64, y: &mut Vector, h: f64, _args: &mut A) -> Result<(), StrError> {
        // update x and y
        *x += h;
        vec_copy(y, &self.w).unwrap();
        self.f0_valid = false;

        // fixed-step mode may accept a step that would be rejected in variable-step mode
        if self.step_rejected {
            self.step_rejected = false;
            work.h_new = h;
            return Ok(());
        }

        // order selection based on the work per unit step (ODEX)
        let k_max = self.params.gbs.k_max;
        let max_target = max_target_k(k_max);
        let k = self.k_last.clamp(1, k_max - 1);
        let target = self.step_target.clamp(1, max_target);
        let mut optimal = if k == 1 {
            if work.follows_reject_step { 1 } else { 2.min(max_target) }
        } else if k <= target {
            let mut o = k;
            if self.cost_per_time[k - 1] < ORDER_CONTROL1 * self.cost_per_time[k] {
                o = k - 1;
            } else if self.cost_per_time[k] < ORDER_CONTROL2 * self.cost_per_time[k - 1] {
                o = (k + 1).min(max_target);
            }
            o
        } else {
            let mut o = k - 1;
            if k > 2 && self.cost_per_time[k - 2] < ORDER_CONTROL1 * self.cost_per_time[k - 1] {
                o = k - 2;
            }
            if self.cost_per_time[k] < ORDER_CONTROL2 * self.cost_per_time[o] {
                o = k.min(max_target);
            }
            o
        };
        optimal = optimal.clamp(1, max_target);

        if work.follows_reject_step {
            // after a rejected step neither order nor stepsize should increase
            self.target_k = optimal.min(k).max(1).min(max_target);
            work.h_new = f64::min(h, self.optimal_step[self.target_k]);
        } else {
            if optimal <= k {
                work.h_new = self.optimal_step[optimal];
            } else {
                let ratio = if k >= 2 && k < target && self.cost_per_time[k] < ORDER_CONTROL2 * self.cost_per_time[k - 1] {
                    (cost_per_step(optimal + 1) as f64) / (cost_per_step(k) as f64)
                } else {
                    (cost_per_step(optimal) as f64) / (cost_per_step(k) as f64)
                };
                let h_new = self.optimal_step[k] * ratio;
                work.h_new = h_new.clamp(h * self.params.step.m_min, h * self.params.step.m_max);
            }
            self.target_k = optimal;
        }

        // print debug messages
        if self.params.debug {
            let (n, k_sel, k_opt) = (work.stats.n_steps, self.selected_k, self.target_k);
            let (err, h_new) = (format_fortran(work.rel_error), format_fortran(work.h_new));
            println!("step(A) ={:>5}, k ={:>3}, k_opt ={:>3}, err ={}, h_new ={}", n, k_sel, k_opt, err, h_new);
        }
        Ok(())
    }

    /// Rejects the update
    fn reject(&mut self, work: &mut Workspace, _h: f64) {
        work.h_new = self.reject_h_new;
        if self.params.debug {
            let (n, k) = (work.stats.n_steps, self.selected_k);
            let (err, h_new) = (format_fortran(work.rel_error), format_fortran(work.h_new));
            println!("step(R) ={:>5}, k ={:>3}, err ={}, h_new ={}", n, k, err, h_new);
        }
    }

    /// Computes the dense output with x-h 鈮?x_out 鈮?x
    fn dense_output(&self, _y_out: &mut Vector, _x_out: f64, _x: f64, _y: &Vector, _h: f64) {}

    /// Resets the internal state of the solver before a new solve call
    fn reset(&mut self) {
        let k_max = self.params.gbs.k_max;
        self.target_k = initial_target_k(self.params.tol.rel, k_max);
        self.step_target = self.target_k;
        self.k_last = 1;
        self.selected_k = 1;
        self.step_rejected = false;
        self.reject_h_new = 0.0;
        self.f0_valid = false;
    }

    /// Update the parameters (e.g., for sensitive analyses)
    fn update_params(&mut self, params: Params) -> Result<(), StrError> {
        let k_max = params.gbs.k_max;
        self.row_prev.resize(k_max, Vector::new(self.ndim));
        self.row_cur.resize(k_max, Vector::new(self.ndim));
        self.diag.resize(k_max, Vector::new(self.ndim));
        self.errors.resize(k_max, f64::INFINITY);
        self.optimal_step.resize(k_max, 0.0);
        self.cost_per_time.resize(k_max, f64::INFINITY);
        self.target_k = initial_target_k(params.tol.rel, k_max);
        self.step_target = self.target_k;
        self.f0_valid = false;
        self.step_rejected = false;
        self.params = params;
        Ok(())
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{Extrapolation, scaled_rms_diff};
    use crate::{Method, OdeSolverTrait, Params, System};
    use russell_lab::{Vector, approx_eq};

    #[test]
    fn dense_output_is_a_no_op() {
        let system = System::new(1, |_: &mut Vector, _: f64, _: &Vector, _: &mut u8| Ok(()));
        let mut f = Vector::new(1);
        (system.function)(&mut f, 0.0, &Vector::new(1), &mut 0).unwrap();
        let solver = Extrapolation::new(Params::new(Method::Gbs), system).unwrap();
        let mut y_out = Vector::from(&[0.0]);
        let y = Vector::from(&[1.0]);
        solver.dense_output(&mut y_out, 0.5, 1.0, &y, 1.0);
        approx_eq(y_out[0], 0.0, 1e-15);
    }

    #[test]
    fn reject_with_debug_enabled_reduces_the_stepsize() {
        let system = System::new(1, |_: &mut Vector, _: f64, _: &Vector, _: &mut u8| Ok(()));
        let mut f = Vector::new(1);
        (system.function)(&mut f, 0.0, &Vector::new(1), &mut 0).unwrap();
        let mut params = Params::new(Method::Gbs);
        params.debug = true;
        let mut solver = Extrapolation::new(params, system).unwrap();
        let mut work = crate::Workspace::new(Method::Gbs);
        work.rel_error = 2.0;
        solver.reject_h_new = 0.05;
        solver.reject(&mut work, 0.1);
        assert_eq!(work.h_new, 0.05);
    }

    #[test]
    fn scaled_rms_diff_handles_empty_tiny_and_non_finite_values() {
        let empty = Vector::new(0);
        assert_eq!(scaled_rms_diff(&empty, &empty, &empty, 1.2e-3, 2.3e-4), 0.0);

        let a = Vector::from(&[1.0]);
        let y = Vector::from(&[1.0]);
        assert_eq!(scaled_rms_diff(&a, &a, &y, 1.0e-4, 1.0e-4), 1.0e-10);
        let b = Vector::from(&[1.0 + 1.0e-12]);
        assert!(scaled_rms_diff(&a, &b, &y, 1.0e-4, 1.0e-4) > 1.0e-10);

        let nan = Vector::from(&[f64::NAN]);
        assert!(scaled_rms_diff(&nan, &b, &y, 1.0e-4, 1.0e-4).is_infinite());

        let inf = Vector::from(&[f64::INFINITY]);
        assert!(scaled_rms_diff(&inf, &b, &y, 1.0e-4, 1.0e-4).is_infinite());

        let huge = Vector::from(&[f64::MAX, f64::MAX]);
        let neg = Vector::from(&[-f64::MAX, -f64::MAX]);
        let zero = Vector::from(&[0.0, 0.0]);
        assert!(scaled_rms_diff(&huge, &neg, &zero, 1.0e-4, 1.0e-4).is_infinite());

        let big = Vector::from(&[1.0e200]);
        let neg_big = Vector::from(&[-1.0e200]);
        let zero_scale = Vector::from(&[0.0]);
        assert!(scaled_rms_diff(&big, &neg_big, &zero_scale, 1.0e-300, 1.0e-300).is_infinite());

        assert!(scaled_rms_diff(&b, &a, &zero_scale, 0.0, 0.0).is_infinite());
    }

    #[test]
    fn f0_is_reused_on_a_rejected_attempt() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let count = AtomicUsize::new(0);
        let system = System::new(1, move |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            count.fetch_add(1, Ordering::Relaxed);
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-4, 1.0e-4, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.target_k = 1; // force convergence at k=1 so both calls use the same columns
        let y = Vector::from(&[0.0]);
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(1.0e-4, 1.0e-4);
        solver.step(&mut work, 0.0, &y, 1.0e-4, &mut 0).unwrap();
        let first_calls = work.stats.n_function;
        work.follows_reject_step = true;
        solver.step(&mut work, 0.0, &y, 1.0e-4, &mut 0).unwrap();
        let second_calls = work.stats.n_function - first_calls;
        assert_eq!(first_calls, 7);
        assert_eq!(second_calls, 6);
    }

    #[test]
    fn fixed_step_accept_after_rejected_step_keeps_the_selected_result() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-14, 1.0e-14, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        let y = Vector::from(&[0.0]);
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(10.0, 1.0e-4);
        solver.step(&mut work, 0.0, &y, 10.0, &mut 0).unwrap();
        assert!(solver.step_rejected);
        let mut y_acc = y.clone();
        let mut x = 0.0;
        solver.accept(&mut work, &mut x, &mut y_acc, 10.0, &mut 0).unwrap();
        assert_eq!(x, 10.0);
        assert_eq!(work.h_new, 10.0);
        assert!(y_acc[0].is_finite());
        assert!(!solver.step_rejected);
    }
}
