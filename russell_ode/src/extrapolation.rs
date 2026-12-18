use crate::StrError;
use crate::{OdeSolverTrait, Params, System, Workspace};
use russell_lab::{Vector, format_fortran, vec_add, vec_all_finite, vec_copy, vec_update};

/// Implements the Gragg-Bulirsch-Stoer (GBS) extrapolation method
///
/// This is an explicit method for non-stiff ODE systems with adaptive order and
/// adaptive step size. The Gragg modified midpoint method is used with the fixed
/// sub-step sequence `n_k = 2 k` and the resulting approximations are extrapolated
/// using the Aitken-Neville algorithm.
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

    /// Extrapolated solution of the step selected for the next accept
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

    /// Auxiliary variable: 1 / m_min
    d_min: f64,

    /// Auxiliary variable: 1 / m_max
    d_max: f64,
}

impl<'a, A> Extrapolation<'a, A> {
    /// Allocates a new instance
    pub fn new(params: Params, system: System<'a, A>) -> Result<Self, StrError> {
        let ndim = system.ndim;
        let k_max = params.gbs.k_max;
        Ok(Extrapolation {
            params,
            system,
            ndim,
            row_prev: vec![Vector::new(ndim); k_max],
            row_cur: vec![Vector::new(ndim); k_max],
            w: Vector::new(ndim),
            f0: Vector::new(ndim),
            z_prev: Vector::new(ndim),
            z_curr: Vector::new(ndim),
            z_next: Vector::new(ndim),
            zf: Vector::new(ndim),
            selected_k: 1,
            d_min: 1.0 / params.step.m_min,
            d_max: 1.0 / params.step.m_max,
        })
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
/// is bounded from below by `1e-10`.
fn scaled_rms_diff(a: &Vector, b: &Vector, y: &Vector, abs_tol: f64, rel_tol: f64) -> f64 {
    let ndim = a.dim();
    let mut sum = 0.0;
    for i in 0..ndim {
        let sk = abs_tol + rel_tol * f64::max(f64::abs(y[i]), f64::abs(a[i]));
        let ratio = (a[i] - b[i]) / sk;
        sum += ratio * ratio;
    }
    f64::max(f64::sqrt(sum / (ndim as f64)), 1.0e-10)
}

impl<'a, A> OdeSolverTrait<A> for Extrapolation<'a, A> {
    /// Enables dense output
    fn enable_dense_output(&mut self) -> Result<(), StrError> {
        Err("dense output is not available for the Gbs method")
    }

    /// Calculates the quantities required to update x and y
    fn step(&mut self, work: &mut Workspace, x: f64, y: &Vector, h: f64, args: &mut A) -> Result<(), StrError> {
        let k_max = self.params.gbs.k_max;

        // f0 = f(x, y), shared by all extrapolation columns
        work.stats.n_function += 1;
        (self.system.function)(&mut self.f0, x, y, args)?;
        let mut n_function = 1;

        // Select the order that maximizes the predicted step per function evaluation.
        // Column k uses n_k = 2(k+1) sub-steps and has order 2k+2.
        // The error estimate of column k (k >= 1) is T[k][k] - T[k][k-1] and has order 2k.
        let mut best_k: usize = 1;
        let mut best_efficiency = f64::NEG_INFINITY;
        let mut best_error = f64::INFINITY;

        for k in 0..k_max {
            let n = 2 * (k + 1);
            n_function += n;
            self.modified_midpoint(work, x, y, h, n, args)?;

            // Aitken-Neville extrapolation of the current row
            for j in 1..=k {
                let inv_ratio = 1.0 / (((k + 1) as f64 / ((k - j + 1) as f64)).powi(2) - 1.0);
                vec_add(&mut self.z_next, 1.0 + inv_ratio, &self.row_cur[j - 1], -inv_ratio, &self.row_prev[j - 1]).unwrap();
                vec_copy(&mut self.row_cur[j], &self.z_next).unwrap();
            }

            // error estimate and order selection (only columns with an error estimate)
            if k >= 1 {
                let err = scaled_rms_diff(&self.row_cur[k], &self.row_cur[k - 1], y, self.params.tol.abs, self.params.tol.rel);
                let exponent_den = (2 * k + 1) as f64;
                let fac = f64::powf(1.0 / err, 1.0 / exponent_den);
                let efficiency = fac / (n_function as f64);
                if efficiency > best_efficiency {
                    best_efficiency = efficiency;
                    best_k = k;
                    best_error = err;
                    vec_copy(&mut self.w, &self.row_cur[k]).unwrap();
                }
            }

            // keep the current row for the extrapolation of the next row
            std::mem::swap(&mut self.row_prev, &mut self.row_cur);
        }

        self.selected_k = best_k;
        work.rel_error = best_error;
        vec_all_finite(&self.w, self.params.debug)?;
        Ok(())
    }

    /// Updates x and y and computes the next stepsize
    fn accept(&mut self, work: &mut Workspace, x: &mut f64, y: &mut Vector, h: f64, _args: &mut A) -> Result<(), StrError> {
        // update x and y
        *x += h;
        vec_copy(y, &self.w).unwrap();

        // estimate the new stepsize
        let exponent = 1.0 / ((2 * self.selected_k + 1) as f64);
        let fac = f64::powf(work.rel_error, exponent);
        let fac = f64::max(self.d_max, f64::min(self.d_min, fac / self.params.step.m_safety));
        work.h_new = h / fac;

        // print debug messages
        if self.params.debug {
            let (n, k) = (work.stats.n_steps, self.selected_k);
            let (err, h_new) = (format_fortran(work.rel_error), format_fortran(work.h_new));
            println!("step(A) ={:>5}, k ={:>3}, err ={}, h_new ={}", n, k, err, h_new);
        }
        Ok(())
    }

    /// Rejects the update
    fn reject(&mut self, work: &mut Workspace, h: f64) {
        // estimate new stepsize
        let exponent = 1.0 / ((2 * self.selected_k + 1) as f64);
        let d = f64::powf(work.rel_error, exponent) / self.params.step.m_safety;
        work.h_new = h / f64::min(self.d_min, d);

        // print debug messages
        if self.params.debug {
            let (n, k) = (work.stats.n_steps, self.selected_k);
            let (err, h_new) = (format_fortran(work.rel_error), format_fortran(work.h_new));
            println!("step(R) ={:>5}, k ={:>3}, err ={}, h_new ={}", n, k, err, h_new);
        }
    }

    /// Computes the dense output with x-h ≤ x_out ≤ x
    fn dense_output(&self, _y_out: &mut Vector, _x_out: f64, _x: f64, _y: &Vector, _h: f64) {}

    /// Resets the internal state of the solver before a new solve call
    fn reset(&mut self) {
        self.selected_k = 1;
    }

    /// Update the parameters (e.g., for sensitive analyses)
    fn update_params(&mut self, params: Params) -> Result<(), StrError> {
        let k_max = params.gbs.k_max;
        self.row_prev.resize(k_max, Vector::new(self.ndim));
        self.row_cur.resize(k_max, Vector::new(self.ndim));
        self.d_min = 1.0 / params.step.m_min;
        self.d_max = 1.0 / params.step.m_max;
        self.params = params;
        Ok(())
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::Extrapolation;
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
        solver.reject(&mut work, 0.1);
        assert!(work.h_new < 0.1);
        assert!(work.h_new >= 0.1 * solver.params.step.m_min);
    }
}
