use crate::StrError;
use crate::{OdeSolverTrait, Params, System, Workspace};
use russell_lab::{Vector, format_fortran, vec_add, vec_all_finite, vec_copy, vec_update};

/// Bias factor of the step-size control (Hairer-Nørsett-Wanner Part I, Ch. II.9)
const STEP_CONTROL_BIAS: f64 = 0.65;

/// Factor to decrease the order when the cost per unit step of k-1 is smaller (ODEX)
const ORDER_CONTROL1: f64 = 0.8;

/// Factor to increase the order when the cost per unit step of k is smaller (ODEX)
const ORDER_CONTROL2: f64 = 0.9;

/// Factor to reduce the stepsize when the stability check fails (ODEX)
const STABILITY_REDUCTION: f64 = 0.5;

/// Interpolation order control parameter of the ODEX dense output (HNW: mudif = 4)
const MUDIF: usize = 4;

/// Threshold of the dense-output interpolation error for rejecting the current step (ODEX)
const DENSE_ERROR_REJECT_THRESHOLD: f64 = 10.0;

/// Returns the largest MOD4 dense-output column index needed for selected_k
fn dense_last_index(selected_k: usize) -> usize {
    selected_k / 2 + 1
}

/// Returns the number of high-order midpoint derivative terms (mu) for last_dense
fn dense_mu(last_dense: usize) -> usize {
    2 * last_dense + 3 - MUDIF
}

/// Factor of the ODEX/HNW interpolation error estimate (HNW Eq. 9.45)
fn dense_error_factor(mu: usize) -> f64 {
    let mu_f = mu as f64;
    let errx = 0.5 * f64::sqrt(mu_f / (mu_f + 4.0));
    let mut prod = 1.0 / ((mu_f + 4.0) * (mu_f + 4.0));
    for j in 1..=mu {
        prod *= errx / (j as f64);
    }
    prod
}

/// Returns the scaled RMS norm of a dense-output coefficient vector
fn dense_scaled_rms(coeff: &Vector, y_start: &Vector, y_end: &Vector, abs_tol: f64, rel_tol: f64) -> f64 {
    let ndim = coeff.dim();
    if ndim == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..ndim {
        let sk = abs_tol + rel_tol * f64::max(f64::abs(y_start[i]), f64::abs(y_end[i]));
        let value = coeff[i];
        if !sk.is_finite() || sk <= 0.0 || !value.is_finite() {
            return f64::INFINITY;
        }
        let ratio = value / sk;
        sum += ratio * ratio;
    }
    if !sum.is_finite() {
        return f64::INFINITY;
    }
    f64::sqrt(sum / (ndim as f64))
}

/// Returns the step-size multiplier for the dense-output interpolation error
///
/// Implements the ODEX/HNW dense step estimate `h_dense = h / max(errint^(1/degree), 0.01)`
/// clamped to the configured step-size limits; invalid estimates fall back to STABILITY_REDUCTION.
fn dense_step_factor(errint: f64, degree: usize, m_min: f64, m_max: f64) -> f64 {
    let factor = if errint.is_finite() {
        let denom = if errint <= 0.0 { 0.0 } else { errint.powf(1.0 / (degree as f64)) };
        let denom = f64::max(denom, 0.01);
        let f = 1.0 / denom;
        if f.is_finite() && f > 0.0 { f } else { STABILITY_REDUCTION }
    } else {
        STABILITY_REDUCTION
    };
    factor.clamp(m_min, m_max)
}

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
/// convergence window follow the ODEX algorithm of Hairer-Nørsett-Wanner.
///
/// # References
///
/// 1. E. Hairer, S. P. Nørsett, G. Wanner (2008) Solving Ordinary Differential Equations I.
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

    /// Indicates that dense output was requested for the current solve call
    dense_enabled: bool,

    /// Indicates that dense interpolation coefficients are valid for the last accepted step
    dense_valid: bool,

    /// Degree of the dense output interpolation polynomial
    dense_degree: usize,

    /// Derivative grids of the modified midpoint columns (only allocated when dense output is enabled)
    dense_f: Vec<Vec<Vector>>,

    /// Midpoint states of the modified midpoint columns
    dense_mid: Vec<Vector>,

    /// Coefficients of the dense output interpolation polynomial
    dense_poly: Vec<Vector>,

    /// Staging coefficients built in step() and committed in accept()
    dense_poly_try: Vec<Vector>,

    /// Indicates that dense staging coefficients are ready for the current step
    dense_ready: bool,

    /// Degree of the staged dense interpolation polynomial
    dense_degree_try: usize,

    /// Interpolation error estimate of the current/last dense build
    dense_errint: f64,

    /// Step size limited by the dense interpolation error estimate
    dense_h_opt: f64,

    /// Error deferred from step() to accept() when dense build failed
    dense_build_error: Option<StrError>,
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
            dense_enabled: false,
            dense_valid: false,
            dense_degree: 0,
            dense_f: Vec::new(),
            dense_mid: Vec::new(),
            dense_poly: Vec::new(),
            dense_poly_try: Vec::new(),
            dense_ready: false,
            dense_degree_try: 0,
            dense_errint: 0.0,
            dense_h_opt: f64::INFINITY,
            dense_build_error: None,
        })
    }

    /// Allocates (or rebuilds) the dense output buffers for the current k_max
    fn rebuild_dense_buffers(&mut self) {
        let k_max = self.params.gbs.k_max;
        let ndim = self.ndim;
        // Two extra slots allow the dense-only MOD4 column computed in accept()
        self.dense_f = (0..k_max + 2).map(|k| vec![Vector::new(ndim); n_substeps(k) + 1]).collect();
        self.dense_mid = vec![Vector::new(ndim); k_max + 2];
        self.dense_poly = vec![Vector::new(ndim); 2 * k_max + 2];
        self.dense_poly_try = vec![Vector::new(ndim); 2 * k_max + 2];
        self.dense_valid = false;
        self.dense_degree = 0;
        self.dense_ready = false;
        self.dense_degree_try = 0;
        self.dense_errint = 0.0;
        self.dense_h_opt = f64::INFINITY;
        self.dense_build_error = None;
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
    /// When dense output is enabled, the derivative grid and the midpoint state
    /// of column `k` are also stored.
    fn modified_midpoint(
        &mut self,
        work: &mut Workspace,
        x: f64,
        y: &Vector,
        h_total: f64,
        n: usize,
        k: usize,
        args: &mut A,
    ) -> Result<(), StrError> {
        let h = h_total / (n as f64);
        let store_dense = self.dense_enabled && k % 2 == 0;

        // z0 = y; z1 = z0 + h f(x, z0)
        vec_copy(&mut self.z_prev, y).unwrap();
        vec_copy(&mut self.z_curr, y).unwrap();
        vec_update(&mut self.z_curr, h, &self.f0).unwrap();
        if store_dense {
            vec_copy(&mut self.dense_f[k][0], &self.f0).unwrap();
        }

        // z_{m+1} = z_{m-1} + 2 h f(x + m h, z_m), m = 1 .. n-1
        for m in 1..n {
            let xm = x + (m as f64) * h;
            work.stats.n_function += 1;
            (self.system.function)(&mut self.zf, xm, &self.z_curr, args)?;
            if store_dense {
                vec_copy(&mut self.dense_f[k][m], &self.zf).unwrap();
                if m == n / 2 {
                    vec_copy(&mut self.dense_mid[k], &self.z_curr).unwrap();
                }
            }
            vec_copy(&mut self.z_next, &self.z_prev).unwrap();
            vec_update(&mut self.z_next, 2.0 * h, &self.zf).unwrap();
            std::mem::swap(&mut self.z_prev, &mut self.z_curr);
            std::mem::swap(&mut self.z_curr, &mut self.z_next);
        }

        // final extrapolation with the Gragg smoothing step
        work.stats.n_function += 1;
        (self.system.function)(&mut self.zf, x + h_total, &self.z_curr, args)?;
        if store_dense {
            vec_copy(&mut self.dense_f[k][n], &self.zf).unwrap();
        }
        vec_add(&mut self.row_cur[0], 0.5, &self.z_curr, 0.5, &self.z_prev).unwrap();
        vec_update(&mut self.row_cur[0], 0.5 * h, &self.zf).unwrap();
        Ok(())
    }

    /// Builds the ODEX/HNW dense output polynomial for the accepted step
    ///
    /// The main GBS solver uses n_k = 2 (k + 1), but high-order dense output
    /// requires the MOD4 sequence (HNW Eq. 9.34). The dense formula therefore
    /// uses only the even columns n_s = 4 s + 2 (2, 6, 10, 14, ...) and, when
    /// dense output is enabled, computes one extra even column solely for
    /// interpolation. When dense output is enabled, the interpolation error
    /// estimate (HNW Eq. 9.45, ODEX) also controls variable step sizes: steps
    /// with errint > 10 are rejected and otherwise the next step is limited by
    /// the dense step-size estimate. Order selection is not changed, and
    /// fixed-step solves are not affected. The state at the midpoint and
    /// the scaled midpoint derivatives are extrapolated with the incremental
    /// Aitken-Neville recursion (HNW Eq. 9.10). The accepted solution is
    /// y_end = self.w with y_start given by the caller before it is overwritten.
    fn build_dense_coefficients_into(
        &mut self,
        poly: &mut [Vector],
        work: &mut Workspace,
        x_start: f64,
        h: f64,
        y_start: &Vector,
        args: &mut A,
    ) -> Result<usize, StrError> {
        let ndim = self.ndim;
        let last_dense = dense_last_index(self.selected_k);
        let mu = dense_mu(last_dense);
        let degree = mu + 4;

        // Compute the extra dense-only MOD4 column (even index) using the same step start
        let extra_col = 2 * last_dense;
        self.modified_midpoint(work, x_start, y_start, h, n_substeps(extra_col), extra_col, args)?;

        // Derivative at the end of the accepted step (extra evaluation only for dense output)
        work.stats.n_function += 1;
        (self.system.function)(&mut self.zf, x_start + h, &self.w, args)?;

        // Write the cubic Hermite base coefficients p0..p3
        for i in 0..ndim {
            let y0 = y_start[i];
            let y1 = self.w[i];
            let yp0 = h * self.f0[i];
            let yp1 = h * self.zf[i];
            let ydiff = y1 - y0;
            let aspl = ydiff - yp1;
            let bspl = yp0 - ydiff;
            poly[0][i] = y0;
            poly[1][i] = ydiff;
            poly[2][i] = aspl;
            poly[3][i] = bspl;
        }

        // Extrapolate the state at the midpoint of the step (yMidDots[0])
        {
            let dense_mid = &self.dense_mid;
            let prev = &mut self.row_prev;
            let cur = &mut self.row_cur;
            let raw = &mut self.z_next;
            let out = &mut self.z_curr;
            extrapolate_dense_columns(0, last_dense, prev, cur, raw, out, |s, dst| {
                vec_copy(dst, &dense_mid[2 * s]).unwrap();
            });
        }

        // p4 = 16 (y_mid - ph0)
        for i in 0..ndim {
            let ph0 = 0.5 * (y_start[i] + self.w[i]) + 0.125 * (poly[2][i] + poly[3][i]);
            poly[4][i] = 16.0 * (self.z_curr[i] - ph0);
        }

        // High-order terms: l = 0 .. mu computes yMidDots[l+1] and p[l+5]
        for l in 0..mu {
            let start = l / 2;

            // Extrapolate the scaled derivative at the midpoint
            {
                let dense_f = &self.dense_f;
                let prev = &mut self.row_prev;
                let cur = &mut self.row_cur;
                let raw = &mut self.z_next;
                let out = &mut self.z_curr;
                extrapolate_dense_columns(start, last_dense, prev, cur, raw, out, |s, dst| {
                    let middle = 2 * s + 1;
                    let factor = (middle as f64).powi(l as i32);
                    let column = &dense_f[2 * s];
                    for i in 0..ndim {
                        dst[i] = factor * column[middle + l][i];
                    }
                });
            }
            for i in 0..ndim {
                self.z_curr[i] *= h;
            }

            // Build the corresponding polynomial coefficient
            let j = l + 1;
            let p_idx = j + 4;
            if j == 1 {
                // p5 = 16 (yMidDots[1] - ph1)
                for i in 0..ndim {
                    let ph1 = poly[1][i] + 0.25 * (poly[2][i] - poly[3][i]);
                    poly[p_idx][i] = 16.0 * (self.z_curr[i] - ph1);
                }
            } else if j == 2 {
                // p6 = 16 (yMidDots[2] - ph2 + p4), with ph2 = yp1 - yp0
                for i in 0..ndim {
                    let ph2 = h * (self.zf[i] - self.f0[i]);
                    let p4 = poly[4][i];
                    poly[p_idx][i] = 16.0 * (self.z_curr[i] - ph2 + p4);
                }
            } else if j == 3 {
                // p7 = 16 (yMidDots[3] - ph3 + 3 p5), with ph3 = 6 (bspl - aspl)
                for i in 0..ndim {
                    let ph3 = 6.0 * (poly[3][i] - poly[2][i]);
                    let p5 = poly[5][i];
                    poly[p_idx][i] = 16.0 * (self.z_curr[i] - ph3 + 3.0 * p5);
                }
            } else {
                // p[j+4] = 16 (yMidDots[j] + fac1 p[j+2] - fac2 p[j])
                let jf = j as f64;
                let fac1 = 0.5 * jf * (jf - 1.0);
                let fac2 = 2.0 * fac1 * (jf - 2.0) * (jf - 3.0);
                for i in 0..ndim {
                    let p_plus = poly[j + 2][i];
                    let p_base = poly[j][i];
                    poly[p_idx][i] = 16.0 * (self.z_curr[i] + fac1 * p_plus - fac2 * p_base);
                }
            }

            // Update the derivative grids to centered differences of order l + 1
            let threshold = 2 * (l + 1);
            for s in 0..=last_dense {
                let native_col = 2 * s;
                let n = n_substeps(native_col);
                if threshold <= n {
                    let row = &mut self.dense_f[native_col];
                    for m in (threshold..=n).rev() {
                        let (left, right) = row.split_at_mut(m - 1);
                        let prev2 = &left[m - 2];
                        let cur = &mut right[1];
                        for i in 0..ndim {
                            cur[i] -= prev2[i];
                        }
                    }
                }
            }
        }

        // Explicit finiteness check: never publish non-finite dense coefficients
        for idx in 0..=degree {
            vec_all_finite(&poly[idx], self.params.debug)?;
        }
        Ok(degree)
    }

    /// Builds staging dense coefficients in step() and computes the interpolation error estimate
    fn build_dense_staging(
        &mut self,
        work: &mut Workspace,
        x_start: f64,
        h: f64,
        y_start: &Vector,
        args: &mut A,
    ) -> Result<(usize, f64, f64), StrError> {
        let last_dense = dense_last_index(self.selected_k);
        let mu = dense_mu(last_dense);
        let mut poly = std::mem::take(&mut self.dense_poly_try);
        let result = self.build_dense_coefficients_into(&mut poly, work, x_start, h, y_start, args);
        self.dense_poly_try = poly;
        let degree = result?;
        let rms = dense_scaled_rms(&self.dense_poly_try[degree], y_start, &self.w, self.params.tol.abs, self.params.tol.rel);
        let errint = if rms.is_finite() { rms * dense_error_factor(mu) } else { f64::INFINITY };
        let factor = dense_step_factor(errint, degree, self.params.step.m_min, self.params.step.m_max);
        Ok((degree, errint, h * factor))
    }

    /// Builds dense coefficients directly into the committed polynomial (fixed-step fallback)
    fn build_dense_direct(&mut self, work: &mut Workspace, x_start: f64, h: f64, y_start: &Vector, args: &mut A) -> Result<(), StrError> {
        let mut poly = std::mem::take(&mut self.dense_poly);
        let result = self.build_dense_coefficients_into(&mut poly, work, x_start, h, y_start, args);
        self.dense_poly = poly;
        match result {
            Ok(degree) => {
                self.dense_degree = degree;
                self.dense_valid = true;
                Ok(())
            }
            Err(err) => {
                self.dense_valid = false;
                self.dense_degree = 0;
                Err(err)
            }
        }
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
        if !sk.is_finite() || sk <= 0.0 || !diff.is_finite() {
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

/// Extrapolates raw vectors over a contiguous range of MOD4 dense columns
///
/// The dense columns use the ODEX MOD4 sequence n_s = 4 s + 2, formed by the
/// even columns c_s = 2 s of n_k = 2 (k + 1). The raw value of dense column `s`
/// is produced by `fill` into a scratch vector and the Aitken-Neville recursion
/// is applied using the incremental form T_cur + inv_ratio (T_cur - T_prev)
/// (HNW Eq. 9.10).
fn extrapolate_dense_columns<F>(start: usize, end: usize, prev: &mut [Vector], cur: &mut [Vector], raw: &mut Vector, out: &mut Vector, mut fill: F)
where
    F: FnMut(usize, &mut Vector),
{
    fill(start, raw);
    vec_copy(&mut prev[0], raw).unwrap();
    for s in (start + 1)..=end {
        fill(s, raw);
        vec_copy(&mut cur[0], raw).unwrap();
        let n_s = n_substeps(2 * s) as f64;
        let max_order = s - start;
        for d in 1..=max_order {
            let n_prev = n_substeps(2 * (s - d)) as f64;
            let ratio = n_s / n_prev;
            let inv_ratio = 1.0 / (ratio * ratio - 1.0);
            vec_add(raw, 1.0, &cur[d - 1], -1.0, &prev[d - 1]).unwrap();
            {
                let (left, right) = cur.split_at_mut(d);
                for i in 0..raw.dim() {
                    right[0][i] = left[d - 1][i];
                }
            }
            vec_update(&mut cur[d], inv_ratio, raw).unwrap();
        }
        for d in 0..=max_order {
            vec_copy(&mut prev[d], &cur[d]).unwrap();
        }
    }
    vec_copy(out, &prev[end - start]).unwrap();
}

impl<'a, A> OdeSolverTrait<A> for Extrapolation<'a, A> {
    /// Enables dense output
    fn enable_dense_output(&mut self) -> Result<(), StrError> {
        let k_max = self.params.gbs.k_max;
        if self.dense_f.len() != k_max + 2
            || self.dense_mid.len() != k_max + 2
            || self.dense_poly.len() != 2 * k_max + 2
            || self.dense_poly_try.len() != 2 * k_max + 2
        {
            self.rebuild_dense_buffers();
        } else {
            self.dense_valid = false;
            self.dense_degree = 0;
            self.dense_ready = false;
            self.dense_degree_try = 0;
            self.dense_errint = 0.0;
            self.dense_h_opt = f64::INFINITY;
            self.dense_build_error = None;
        }
        self.dense_enabled = true;
        Ok(())
    }

    /// Calculates the quantities required to update x and y
    fn step(&mut self, work: &mut Workspace, x: f64, y: &Vector, h: f64, args: &mut A) -> Result<(), StrError> {
        work.reject_requested = false;
        self.dense_ready = false;
        self.dense_degree_try = 0;
        self.dense_errint = 0.0;
        self.dense_h_opt = f64::INFINITY;
        self.dense_build_error = None;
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
            self.modified_midpoint(work, x, y, h, n, k, args)?;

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
                        if error < 1.0 {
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
                        if error < 1.0 {
                            stopped = true;
                        } else if k + 1 >= k_max || error > f64::powi((n_substeps(k + 1) as f64) / (n_substeps(0) as f64), 2) {
                            let new_target = self.decrease_target(target);
                            reject_target = new_target;
                            reject_h = self.optimal_step[new_target];
                            stopped = true;
                        }
                    } else if k == target + 1 {
                        if error >= 1.0 {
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
            if error.is_finite() && error < 1.0 && error <= converged_error {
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
            if self.dense_enabled {
                match self.build_dense_staging(work, x, h, y, args) {
                    Ok((degree, errint, h_opt)) => {
                        self.dense_ready = true;
                        self.dense_degree_try = degree;
                        self.dense_errint = errint;
                        self.dense_h_opt = h_opt;
                        if errint > DENSE_ERROR_REJECT_THRESHOLD {
                            self.reject_h_new = h_opt;
                            work.reject_requested = true;
                        }
                    }
                    Err(err) => {
                        self.dense_valid = false;
                        self.dense_degree = 0;
                        self.dense_ready = false;
                        self.dense_errint = f64::INFINITY;
                        self.dense_h_opt = f64::INFINITY;
                        self.dense_build_error = Some(err);
                    }
                }
            }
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
    fn accept(&mut self, work: &mut Workspace, x: &mut f64, y: &mut Vector, h: f64, args: &mut A) -> Result<(), StrError> {
        // Commit staged dense coefficients or build them directly for the fixed-step fallback
        let mut dense_h_opt = f64::INFINITY;
        if self.dense_enabled {
            if let Some(err) = self.dense_build_error.take() {
                self.dense_ready = false;
                self.dense_valid = false;
                self.dense_degree = 0;
                return Err(err);
            }
            if self.dense_ready {
                std::mem::swap(&mut self.dense_poly, &mut self.dense_poly_try);
                self.dense_degree = self.dense_degree_try;
                self.dense_valid = true;
                self.dense_ready = false;
                dense_h_opt = self.dense_h_opt;
            } else {
                self.build_dense_direct(work, *x, h, y, args)?;
            }
        }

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
        if dense_h_opt.is_finite() {
            work.h_new = f64::min(work.h_new, dense_h_opt);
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
            let err_value = if work.reject_requested { self.dense_errint } else { work.rel_error };
            let (err, h_new) = (format_fortran(err_value), format_fortran(work.h_new));
            println!("step(R) ={:>5}, k ={:>3}, err ={}, h_new ={}", n, k, err, h_new);
        }
    }

    /// Computes the dense output with x-h ≤ x_out ≤ x
    fn dense_output(&self, y_out: &mut Vector, x_out: f64, x: f64, _y: &Vector, h: f64) {
        if !self.dense_enabled || !self.dense_valid || self.dense_degree < 5 {
            return;
        }
        let theta = 1.0 + (x_out - x) / h;
        if !theta.is_finite() {
            return;
        }
        let degree = self.dense_degree;
        // Explicit finiteness check of the coefficients before modifying y_out
        for idx in 0..=degree {
            for i in 0..self.ndim {
                if !self.dense_poly[idx][i].is_finite() {
                    return;
                }
            }
        }
        let one_minus_theta = 1.0 - theta;
        let theta05 = theta - 0.5;
        let t_om_t = theta * one_minus_theta;
        let t4 = t_om_t * t_om_t;
        for i in 0..self.ndim {
            let p0 = self.dense_poly[0][i];
            let p1 = self.dense_poly[1][i];
            let p2 = self.dense_poly[2][i];
            let p3 = self.dense_poly[3][i];
            let mut value = p0 + theta * (p1 + one_minus_theta * (p2 * theta + p3 * one_minus_theta));
            let mut c = self.dense_poly[degree][i];
            for j in (4..degree).rev() {
                let d = 1.0 / ((j - 3) as f64);
                c = self.dense_poly[j][i] + c * d * theta05;
            }
            value += t4 * c;
            if !value.is_finite() {
                return;
            }
            y_out[i] = value;
        }
    }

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
        self.dense_enabled = false;
        self.dense_valid = false;
        self.dense_degree = 0;
        self.dense_ready = false;
        self.dense_degree_try = 0;
        self.dense_errint = 0.0;
        self.dense_h_opt = f64::INFINITY;
        self.dense_build_error = None;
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
        let had_dense_buffers = !self.dense_f.is_empty();
        self.params = params;
        if had_dense_buffers {
            self.rebuild_dense_buffers();
        } else {
            self.dense_valid = false;
            self.dense_degree = 0;
            self.dense_ready = false;
            self.dense_degree_try = 0;
            self.dense_errint = 0.0;
            self.dense_h_opt = f64::INFINITY;
            self.dense_build_error = None;
        }
        Ok(())
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::dense_last_index;
    use super::{Extrapolation, dense_error_factor, dense_mu, dense_scaled_rms, dense_step_factor, scaled_rms_diff};
    use crate::{Method, OdeSolverTrait, Params, System};
    use russell_lab::{Vector, approx_eq};

    /// Creates a dummy system and exercises its closure (some tests only inspect state)
    fn dummy_system<'a>() -> System<'a, u8> {
        let system = System::new(1, |_: &mut Vector, _: f64, _: &Vector, _: &mut u8| Ok(()));
        let mut f = Vector::new(1);
        (system.function)(&mut f, 0.0, &Vector::new(1), &mut 0).unwrap();
        system
    }

    #[test]
    fn enable_dense_output_returns_ok() {
        let system = dummy_system();
        let mut solver = Extrapolation::new(Params::new(Method::Gbs), system).unwrap();
        assert_eq!(solver.dense_enabled, false);
        assert!(solver.enable_dense_output().is_ok());
        assert_eq!(solver.dense_enabled, true);
    }

    #[test]
    fn dense_output_before_enable_is_noop() {
        let system = dummy_system();
        let solver = Extrapolation::new(Params::new(Method::Gbs), system).unwrap();
        let mut y_out = Vector::from(&[3.0]);
        let y = Vector::from(&[1.0]);
        solver.dense_output(&mut y_out, 0.5, 1.0, &y, 1.0);
        approx_eq(y_out[0], 3.0, 1e-15);
    }

    #[test]
    fn dense_output_without_accepted_step_is_noop() {
        let system = dummy_system();
        let mut solver = Extrapolation::new(Params::new(Method::Gbs), system).unwrap();
        solver.enable_dense_output().unwrap();
        assert_eq!(solver.dense_valid, false);
        let mut y_out = Vector::from(&[7.0]);
        let y = Vector::from(&[1.0]);
        solver.dense_output(&mut y_out, 0.5, 1.0, &y, 1.0);
        approx_eq(y_out[0], 7.0, 1e-15);
    }

    #[test]
    fn reset_disables_dense_state() {
        let system = dummy_system();
        let params = Params::new(Method::Gbs);
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        assert_eq!(solver.dense_f.len(), 10);
        solver.reset();
        assert_eq!(solver.dense_enabled, false);
        assert_eq!(solver.dense_valid, false);
        assert_eq!(solver.dense_degree, 0);
        assert_eq!(solver.dense_f.len(), 10);
        let mut y_out = Vector::from(&[9.0]);
        let y = Vector::from(&[1.0]);
        solver.dense_output(&mut y_out, 0.5, 1.0, &y, 1.0);
        approx_eq(y_out[0], 9.0, 1e-15);
        assert!(solver.enable_dense_output().is_ok());
        assert_eq!(solver.dense_enabled, true);
        assert_eq!(solver.dense_valid, false);
        assert_eq!(solver.dense_degree, 0);
    }

    #[test]
    fn update_params_resizes_dense_buffers() {
        let system = dummy_system();
        let mut solver = Extrapolation::new(Params::new(Method::Gbs), system).unwrap();
        solver.enable_dense_output().unwrap();
        assert_eq!(solver.dense_f.len(), 10);
        assert_eq!(solver.dense_mid.len(), 10);
        assert_eq!(solver.dense_poly.len(), 18);
        for k in 0..10 {
            assert_eq!(solver.dense_f[k].len(), super::n_substeps(k) + 1);
        }

        let mut params = Params::new(Method::Gbs);
        params.gbs.k_max = 2;
        solver.update_params(params).unwrap();
        assert_eq!(solver.dense_f.len(), 4);
        assert_eq!(solver.dense_mid.len(), 4);
        assert_eq!(solver.dense_poly.len(), 6);
        assert_eq!(solver.dense_f[0].len(), 3);
        assert_eq!(solver.dense_f[1].len(), 5);
        assert_eq!(solver.dense_f[2].len(), 7);
        assert_eq!(solver.dense_f[3].len(), 9);
        assert_eq!(solver.dense_valid, false);

        let mut params = Params::new(Method::Gbs);
        params.gbs.k_max = 12;
        solver.update_params(params).unwrap();
        assert_eq!(solver.dense_f.len(), 14);
        assert_eq!(solver.dense_mid.len(), 14);
        assert_eq!(solver.dense_poly.len(), 26);
        assert_eq!(solver.dense_f[11].len(), 25);
    }

    #[test]
    fn dense_output_endpoints_match_step_values() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let y0 = Vector::from(&[0.0]);
        let mut y = y0.clone();
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.step(&mut work, x, &y, h, &mut 0).unwrap();
        solver.accept(&mut work, &mut x, &mut y, h, &mut 0).unwrap();
        assert!(solver.dense_valid);
        assert!(solver.dense_degree >= 3);

        let mut y_out = Vector::new(1);
        solver.dense_output(&mut y_out, 0.0, x, &y, h);
        approx_eq(y_out[0], y0[0], 1.0e-12);
        solver.dense_output(&mut y_out, x, x, &y, h);
        approx_eq(y_out[0], y[0], 1.0e-12);
        assert!(y_out[0].is_finite());
    }

    #[test]
    fn dense_poly_coefficients_are_finite() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.step(&mut work, x, &y, h, &mut 0).unwrap();
        solver.accept(&mut work, &mut x, &mut y, h, &mut 0).unwrap();
        assert!(solver.dense_valid);
        let expected_degree = dense_mu(dense_last_index(solver.selected_k)) + 4;
        assert_eq!(solver.dense_degree, expected_degree);
        for idx in 0..=solver.dense_degree {
            assert!(
                solver.dense_poly[idx].as_data().iter().all(|v| v.is_finite()),
                "non-finite coefficient at index {}",
                idx
            );
        }
    }

    #[test]
    fn dense_midpoint_only_collects_even_columns() {
        let system = System::new(1, |f: &mut Vector, _x: f64, _y: &Vector, _: &mut u8| {
            f[0] = 1.0;
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.step(&mut work, x, &y, h, &mut 0).unwrap();
        solver.accept(&mut work, &mut x, &mut y, h, &mut 0).unwrap();
        assert!(solver.dense_valid);
        assert!(solver.k_last >= 1);

        // Odd columns are computed by step() but must not be copied into dense buffers
        assert!(solver.dense_f[1].iter().all(|v| v.as_data().iter().all(|&x| x == 0.0)));
        assert!(solver.dense_mid[1].as_data().iter().all(|&x| x == 0.0));

        // Even columns (including the dense-only extra column) must be populated
        let extra_col = 2 * dense_last_index(solver.selected_k);
        assert_eq!(extra_col % 2, 0);
        assert!(solver.dense_f[0].iter().any(|v| v.as_data().iter().any(|&x| x != 0.0)));
        assert!(solver.dense_f[extra_col].iter().any(|v| v.as_data().iter().any(|&x| x != 0.0)));
        assert!(solver.dense_mid[0].as_data().iter().any(|&x| x != 0.0));
        assert!(solver.dense_mid[extra_col].as_data().iter().any(|&x| x != 0.0));
    }

    #[test]
    fn dense_degree_and_buffer_bounds_for_all_k_max() {
        for k_max in 2..=12 {
            let system = dummy_system();
            let mut params = Params::new(Method::Gbs);
            params.gbs.k_max = k_max;
            let mut solver = Extrapolation::new(params, system).unwrap();
            solver.enable_dense_output().unwrap();
            assert_eq!(solver.dense_f.len(), k_max + 2);
            assert_eq!(solver.dense_mid.len(), k_max + 2);
            assert_eq!(solver.dense_poly.len(), 2 * k_max + 2);
            for selected_k in 1..k_max {
                let last_dense = dense_last_index(selected_k);
                let mu = dense_mu(last_dense);
                let degree = mu + 4;
                assert_eq!(last_dense, selected_k / 2 + 1);
                assert!(mu >= 1);
                assert_eq!(degree, 2 * last_dense + 3);
                assert!(2 * last_dense < solver.dense_f.len());
                assert_eq!(solver.dense_f[2 * last_dense].len(), super::n_substeps(2 * last_dense) + 1);
                assert!(degree < solver.dense_poly.len());
            }
            // Worst case selected_k = k_max - 1 must also fit in the allocated buffers
            let selected_k = k_max - 1;
            let last_dense = dense_last_index(selected_k);
            assert!(2 * last_dense < solver.dense_f.len());
            assert!(dense_mu(last_dense) + 4 < solver.dense_poly.len());
        }
    }

    #[test]
    fn dense_output_non_finite_coefficients_and_theta_are_safe() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.step(&mut work, x, &y, h, &mut 0).unwrap();
        solver.accept(&mut work, &mut x, &mut y, h, &mut 0).unwrap();
        assert!(solver.dense_valid);

        // Finite coefficients produce a valid finite interpolation
        let mut y_out = Vector::from(&[7.0]);
        solver.dense_output(&mut y_out, 0.05, x, &y, h);
        assert!(y_out[0].is_finite());
        assert!((y_out[0] - 7.0).abs() > 1.0e-12);

        // A non-finite coefficient must leave y_out unchanged
        let saved4 = solver.dense_poly[4][0];
        solver.dense_poly[4][0] = f64::NAN;
        let mut y_out = Vector::from(&[7.0]);
        solver.dense_output(&mut y_out, 0.05, x, &y, h);
        approx_eq(y_out[0], 7.0, 1e-15);
        solver.dense_poly[4][0] = saved4;

        // Finite but overflowing coefficients must also leave y_out unchanged
        let saved0 = solver.dense_poly[0][0];
        let saved1 = solver.dense_poly[1][0];
        solver.dense_poly[0][0] = f64::MAX;
        solver.dense_poly[1][0] = f64::MAX;
        let mut y_out = Vector::from(&[8.0]);
        solver.dense_output(&mut y_out, x, x, &y, h);
        approx_eq(y_out[0], 8.0, 1e-15);
        solver.dense_poly[0][0] = saved0;
        solver.dense_poly[1][0] = saved1;

        // Non-finite theta must also be a no-op
        let mut y_out = Vector::from(&[9.0]);
        solver.dense_output(&mut y_out, f64::NAN, x, &y, h);
        approx_eq(y_out[0], 9.0, 1e-15);
    }

    #[test]
    fn dense_build_rejects_non_finite_coefficients() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let y0 = Vector::from(&[0.0]);
        let mut y = y0.clone();
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.selected_k = 1;
        solver.w = Vector::from(&[0.0]);
        solver.f0 = Vector::from(&[f64::NAN]);
        let err = solver.build_dense_staging(&mut work, x, h, &y0, &mut 0).err();
        assert_eq!(err, Some("an element of the vector is either infinite or NaN"));

        // Pending build errors are reported by accept before x/y are updated
        solver.dense_valid = true;
        solver.dense_degree = 5;
        solver.dense_build_error = err;
        let err = solver.accept(&mut work, &mut x, &mut y, h, &mut 0).err();
        assert_eq!(err, Some("an element of the vector is either infinite or NaN"));
        assert_eq!(solver.dense_valid, false);
        assert_eq!(solver.dense_degree, 0);
        assert_eq!(x, 0.0);
        let mut y_out = Vector::from(&[5.0]);
        solver.dense_output(&mut y_out, 0.05, x, &y, h);
        approx_eq(y_out[0], 5.0, 1e-15);
    }

    #[test]
    fn dense_output_survives_rejected_attempt() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-14, 1.0e-14, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.step(&mut work, x, &y, h, &mut 0).unwrap();
        solver.accept(&mut work, &mut x, &mut y, h, &mut 0).unwrap();
        assert!(solver.dense_valid);
        let degree_before = solver.dense_degree;
        let x_before = x;
        let y_before = y.clone();
        let mut y_mid = Vector::new(1);
        solver.dense_output(&mut y_mid, 0.05, x_before, &y_before, h);

        // A rejected trial must not overwrite the accepted dense coefficients
        solver.step(&mut work, x_before, &y_before, 10.0, &mut 0).unwrap();
        assert!(solver.step_rejected);
        assert!(solver.dense_valid);
        assert_eq!(solver.dense_degree, degree_before);
        solver.reject(&mut work, 10.0);
        let mut y_mid_after = Vector::new(1);
        solver.dense_output(&mut y_mid_after, 0.05, x_before, &y_before, h);
        approx_eq(y_mid_after[0], y_mid[0], 1e-15);
    }

    #[test]
    fn update_params_clears_valid_dense_state() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.step(&mut work, x, &y, h, &mut 0).unwrap();
        solver.accept(&mut work, &mut x, &mut y, h, &mut 0).unwrap();
        assert!(solver.dense_valid);
        assert!(solver.dense_degree > 0);

        let mut params = Params::new(Method::Gbs);
        params.gbs.k_max = 2;
        solver.update_params(params).unwrap();
        assert_eq!(solver.dense_valid, false);
        assert_eq!(solver.dense_degree, 0);
        assert_eq!(solver.dense_f.len(), 4);
        let mut y_out = Vector::from(&[6.0]);
        solver.dense_output(&mut y_out, 0.05, x, &y, h);
        approx_eq(y_out[0], 6.0, 1e-15);
    }

    #[test]
    fn reject_with_debug_enabled_reduces_the_stepsize() {
        let system = dummy_system();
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
        solver.enable_dense_output().unwrap();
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
        assert!(solver.dense_valid);
        assert!(solver.dense_degree >= 5);
    }

    #[test]
    fn dense_step_stages_and_accept_commits() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        assert_eq!(solver.dense_ready, false);
        assert_eq!(solver.dense_errint, 0.0);
        assert_eq!(solver.dense_h_opt, f64::INFINITY);
        assert_eq!(solver.dense_build_error, None);
        solver.enable_dense_output().unwrap();
        let y0 = Vector::from(&[0.0]);
        let mut y = y0.clone();
        let mut x = 0.0;
        let h = 0.1;
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(h, 1.0e-4);
        solver.step(&mut work, x, &y, h, &mut 0).unwrap();
        assert!(solver.dense_ready);
        assert!(!solver.dense_valid);
        assert_eq!(solver.dense_degree, 0);
        let expected_degree = dense_mu(dense_last_index(solver.selected_k)) + 4;
        assert_eq!(solver.dense_degree_try, expected_degree);
        assert!(solver.dense_errint.is_finite() && solver.dense_errint >= 0.0);
        assert!(solver.dense_h_opt.is_finite() && solver.dense_h_opt > 0.0);
        assert_eq!(solver.dense_build_error, None);
        // Staging must not overwrite the committed polynomial before accept
        assert_eq!(solver.dense_poly[0][0], 0.0);
        solver.accept(&mut work, &mut x, &mut y, h, &mut 0).unwrap();
        assert!(solver.dense_valid);
        assert_eq!(solver.dense_degree, expected_degree);
        assert!(!solver.dense_ready);
        assert_eq!(x, h);
        approx_eq(solver.dense_poly[0][0], 0.0, 1.0e-15);
        assert!(solver.dense_poly[1][0] != 0.0);
    }

    #[test]
    fn dense_error_factor_matches_odex_reference() {
        let expected: [(usize, f64); 5] = [
            (1, 0.00894427190999916),
            (3, 0.00011928820530393167),
            (5, 7.396095223550401e-7),
            (9, 6.087325272458579e-12),
            (11, 9.873921158055867e-15),
        ];
        for &(mu, want) in &expected {
            let got = dense_error_factor(mu);
            assert!(got.is_finite() && got > 0.0);
            let rel = (got - want).abs() / want.abs();
            assert!(rel < 1.0e-12, "mu={} got={:.17e} want={:.17e} rel={:.3e}", mu, got, want, rel);
        }
        for mu in 2..=11 {
            assert!(dense_error_factor(mu) < dense_error_factor(mu - 1));
        }
    }

    #[test]
    fn dense_scaled_rms_scales_and_handles_invalid_inputs() {
        let empty = Vector::new(0);
        assert_eq!(dense_scaled_rms(&empty, &empty, &empty, 1.0e-4, 1.0e-4), 0.0);

        let coeff = Vector::from(&[2.0]);
        let y0 = Vector::from(&[1.0]);
        let y1 = Vector::from(&[-3.0]);
        approx_eq(dense_scaled_rms(&coeff, &y0, &y1, 1.0e-4, 1.0e-4), 5000.0, 1.0e-9);

        let coeff2 = Vector::from(&[3.0, 4.0]);
        let one = Vector::from(&[1.0, 1.0]);
        approx_eq(dense_scaled_rms(&coeff2, &one, &one, 1.0, 0.0), 12.5_f64.sqrt(), 1.0e-14);

        // No 1e-10 floor for the dense estimator
        let tiny = Vector::from(&[1.0e-12]);
        let zero = Vector::from(&[0.0]);
        let r = dense_scaled_rms(&tiny, &zero, &zero, 1.0, 0.0);
        assert!((r - 1.0e-12).abs() < 1.0e-24, "r={:.17e}", r);

        let nan = Vector::from(&[f64::NAN]);
        assert!(dense_scaled_rms(&nan, &zero, &zero, 1.0, 0.0).is_infinite());
        let inf = Vector::from(&[f64::INFINITY]);
        assert!(dense_scaled_rms(&inf, &zero, &zero, 1.0, 0.0).is_infinite());

        // Zero or non-finite scale factors must not be masked
        assert!(dense_scaled_rms(&tiny, &zero, &zero, 0.0, 0.0).is_infinite());
        let huge = Vector::from(&[1.0e200]);
        let neg = Vector::from(&[-1.0e200]);
        assert!(dense_scaled_rms(&huge, &zero, &neg, 1.0e-300, 1.0e-300).is_infinite());

        // Sum overflow
        let big = Vector::from(&[1.0e308, 1.0e308]);
        let z2 = Vector::from(&[0.0, 0.0]);
        assert!(dense_scaled_rms(&big, &z2, &z2, 1.0e-308, 0.0).is_infinite());
    }

    #[test]
    fn dense_step_factor_clamps_and_guards() {
        approx_eq(dense_step_factor(1.0, 5, 0.001, 4.0), 1.0, 1.0e-15);
        approx_eq(dense_step_factor(32.0, 5, 0.001, 4.0), 0.5, 1.0e-15);
        approx_eq(dense_step_factor(0.0, 5, 0.001, 4.0), 4.0, 1.0e-15);
        approx_eq(dense_step_factor(-1.0, 5, 0.001, 4.0), 4.0, 1.0e-15);
        approx_eq(dense_step_factor(1.0e300, 5, 0.001, 4.0), 0.001, 1.0e-15);
        approx_eq(dense_step_factor(f64::INFINITY, 5, 0.001, 4.0), 0.5, 1.0e-15);
        approx_eq(dense_step_factor(f64::NAN, 5, 0.001, 4.0), 0.5, 1.0e-15);
        approx_eq(dense_step_factor(f64::INFINITY, 5, 0.001, 0.2), 0.2, 1.0e-15);
    }

    #[test]
    fn dense_step_rejects_large_interpolation_error() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let y = Vector::from(&[0.0]);
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(2.0, 1.0e-4);
        solver.step(&mut work, 0.0, &y, 2.0, &mut 0).unwrap();
        assert!(work.rel_error < 1.0);
        assert!(work.reject_requested);
        assert!(!solver.step_rejected);
        assert!(solver.dense_ready);
        assert!(solver.dense_errint > 10.0);
        assert!(solver.dense_h_opt.is_finite() && solver.dense_h_opt > 0.0 && solver.dense_h_opt < 2.0);
        assert_eq!(solver.reject_h_new, solver.dense_h_opt);
        solver.reject(&mut work, 2.0);
        assert_eq!(work.h_new, solver.dense_h_opt);
    }

    #[test]
    fn dense_step_caps_next_step_without_rejecting_for_small_error() {
        let make = || {
            let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
                f[0] = x + y[0];
                Ok(())
            });
            let mut params = Params::new(Method::Gbs);
            params.set_tolerances(1.0e-6, 1.0e-6, None).unwrap();
            Extrapolation::new(params, system).unwrap()
        };
        let y0 = Vector::from(&[0.0]);
        let h = 0.1;

        let mut plain = make();
        let mut plain_work = crate::Workspace::new(Method::Gbs);
        plain_work.reset(h, 1.0e-4);
        plain.step(&mut plain_work, 0.0, &y0, h, &mut 0).unwrap();
        let mut x_plain = 0.0;
        let mut y_plain = y0.clone();
        plain.accept(&mut plain_work, &mut x_plain, &mut y_plain, h, &mut 0).unwrap();

        let mut dense = make();
        dense.enable_dense_output().unwrap();
        let mut dense_work = crate::Workspace::new(Method::Gbs);
        dense_work.reset(h, 1.0e-4);
        dense.step(&mut dense_work, 0.0, &y0, h, &mut 0).unwrap();
        assert!(!dense_work.reject_requested);
        assert!(dense.dense_errint < 1.0);
        assert!(dense.dense_h_opt > 0.0);
        let mut x_dense = 0.0;
        let mut y_dense = y0.clone();
        dense.accept(&mut dense_work, &mut x_dense, &mut y_dense, h, &mut 0).unwrap();
        assert!(dense_work.h_new <= dense.dense_h_opt);
        assert!(dense_work.h_new < plain_work.h_new);
        approx_eq(dense_work.h_new, dense.dense_h_opt, 1.0e-15);
    }

    #[test]
    fn dense_staging_state_resets_and_handles_non_finite_scale() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let params = Params::new(Method::Gbs);
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let y = Vector::from(&[0.0]);
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(0.1, 1.0e-4);
        solver.step(&mut work, 0.0, &y, 0.1, &mut 0).unwrap();
        assert!(solver.dense_ready);
        solver.reset();
        assert_eq!(solver.dense_ready, false);
        assert_eq!(solver.dense_degree_try, 0);
        assert_eq!(solver.dense_errint, 0.0);
        assert_eq!(solver.dense_h_opt, f64::INFINITY);
        assert_eq!(solver.dense_build_error, None);

        solver.enable_dense_output().unwrap();
        solver.step(&mut work, 0.0, &y, 0.1, &mut 0).unwrap();
        assert!(solver.dense_ready);
        let mut params = Params::new(Method::Gbs);
        params.gbs.k_max = 2;
        solver.update_params(params).unwrap();
        assert_eq!(solver.dense_ready, false);
        assert_eq!(solver.dense_poly_try.len(), 6);
        assert_eq!(solver.dense_errint, 0.0);
        assert_eq!(solver.dense_h_opt, f64::INFINITY);
        assert_eq!(solver.dense_build_error, None);

        // Zero tolerances make the dense scale invalid: errint becomes infinity and h_opt falls back
        solver.enable_dense_output().unwrap();
        solver.params.tol.abs = 0.0;
        solver.params.tol.rel = 0.0;
        solver.selected_k = 1;
        solver.w = Vector::from(&[0.0]);
        solver.f0 = Vector::from(&[0.0]);
        let mut w2 = crate::Workspace::new(Method::Gbs);
        w2.reset(0.1, 1.0e-4);
        let (degree, errint, h_opt) = solver.build_dense_staging(&mut w2, 0.0, 0.1, &y, &mut 0).unwrap();
        assert!(degree >= 5);
        assert!(errint.is_infinite());
        approx_eq(h_opt, 0.05, 1.0e-15);
    }

    #[test]
    fn reject_debug_with_requested_dense_rejection() {
        let system = dummy_system();
        let mut params = Params::new(Method::Gbs);
        params.debug = true;
        let mut solver = Extrapolation::new(params, system).unwrap();
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reject_requested = true;
        solver.dense_errint = 42.0;
        solver.reject_h_new = 0.05;
        solver.reject(&mut work, 0.1);
        assert_eq!(work.h_new, 0.05);
    }

    #[test]
    fn dense_direct_build_error_clears_state() {
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut u8| {
            f[0] = x + y[0];
            Ok(())
        });
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1.0e-10, 1.0e-10, None).unwrap();
        let mut solver = Extrapolation::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        solver.selected_k = 1;
        solver.w = Vector::from(&[0.0]);
        solver.f0 = Vector::from(&[f64::NAN]);
        solver.dense_valid = true;
        solver.dense_degree = 5;
        let y = Vector::from(&[0.0]);
        let mut work = crate::Workspace::new(Method::Gbs);
        work.reset(0.1, 1.0e-4);
        let err = solver.build_dense_direct(&mut work, 0.0, 0.1, &y, &mut 0).err();
        assert_eq!(err, Some("an element of the vector is either infinite or NaN"));
        assert_eq!(solver.dense_valid, false);
        assert_eq!(solver.dense_degree, 0);
    }
}
