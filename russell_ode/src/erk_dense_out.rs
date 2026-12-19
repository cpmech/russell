use crate::StrError;
use crate::{DORMAND_PRINCE_5_D, DORMAND_PRINCE_8_AD, DORMAND_PRINCE_8_CD, DORMAND_PRINCE_8_D};
use crate::{Method, System};
use russell_lab::Vector;

/// Handles the dense output of explicit Runge-Kutta methods
pub(crate) struct ErkDenseOut {
    /// Holds the method
    method: Method,

    /// System dimension
    ndim: usize,

    /// Dense output values (nstage_dense * ndim)
    d: Vec<Vector>,

    /// Stage 13 function evaluation f(x + h, w) for DoPri8 dense output
    k13: Vector,

    /// k values for dense output (stages 14, 15, 16 for DoPri8)
    kd: Vec<Vector>,

    /// y values for dense output
    yd: Vector,
}

impl ErkDenseOut {
    /// Allocates a new instance
    pub(crate) fn new(method: Method, ndim: usize) -> Result<Self, StrError> {
        match method {
            Method::Radau5 => Err("INTERNAL ERROR: cannot use Radau5 with ErkDenseOut"),
            Method::BwEuler => Err("INTERNAL ERROR: cannot use BwEuler with ErkDenseOut"),
            Method::FwEuler => Err("INTERNAL ERROR: cannot use FwEuler with ErkDenseOut"),
            Method::Rk2 => Err("dense output is not available for the Rk2 method"),
            Method::Rk3 => Err("dense output is not available for the Rk3 method"),
            Method::Heun3 => Err("dense output is not available for the Heun3 method"),
            Method::Rk4 => Err("dense output is not available for the Rk4 method"),
            Method::Rk4alt => Err("dense output is not available for the Rk4alt method"),
            Method::MdEuler => Err("dense output is not available for the MdEuler method"),
            Method::Merson4 => Err("dense output is not available for the Merson4 method"),
            Method::Zonneveld4 => Err("dense output is not available for the Zonneveld4 method"),
            Method::Fehlberg4 => Err("dense output is not available for the Fehlberg4 method"),
            Method::DoPri5 => Ok(ErkDenseOut {
                method,
                ndim,
                d: vec![Vector::new(ndim); 5],
                k13: Vector::new(0),
                kd: Vec::new(),
                yd: Vector::new(0),
            }),
            Method::Verner6 => Err("dense output is not available for the Verner6 method"),
            Method::Fehlberg7 => Err("dense output is not available for the Fehlberg7 method"),
            Method::DoPri8 => Ok(ErkDenseOut {
                method,
                ndim,
                d: vec![Vector::new(ndim); 8],
                k13: Vector::new(ndim),
                kd: vec![Vector::new(ndim); 3],
                yd: Vector::new(ndim),
            }),
            Method::Gbs => Err("INTERNAL ERROR: cannot use Gbs with ErkDenseOut"),
        }
    }

    /// Updates the data and returns the number of function evaluations
    pub(crate) fn update<A>(
        &mut self,
        system: &System<A>,
        x: f64,
        y: &Vector,
        h: f64,
        w: &Vector,
        k: &[Vector],
        args: &mut A,
    ) -> Result<usize, StrError> {
        let mut n_function_eval = 0;

        if self.method == Method::DoPri5 {
            let dd = &DORMAND_PRINCE_5_D;
            for m in 0..self.ndim {
                let y_diff = w[m] - y[m];
                let b_spl = h * k[0][m] - y_diff;
                self.d[0][m] = y[m];
                self.d[1][m] = y_diff;
                self.d[2][m] = b_spl;
                self.d[3][m] = y_diff - h * k[6][m] - b_spl;
                self.d[4][m] =
                    dd[0][0] * k[0][m] + dd[0][2] * k[2][m] + dd[0][3] * k[3][m] + dd[0][4] * k[4][m] + dd[0][5] * k[5][m] + dd[0][6] * k[6][m];
                self.d[4][m] *= h;
            }
        }

        if self.method == Method::DoPri8 {
            let aad = &DORMAND_PRINCE_8_AD;
            let ccd = &DORMAND_PRINCE_8_CD;
            let dd = &DORMAND_PRINCE_8_D;

            // stage 13 function evaluation at (x + h, w)
            (system.function)(&mut self.k13, x + h, w, args)?;

            // stage 14 function evaluation
            for m in 0..self.ndim {
                self.yd[m] = y[m]
                    + h * (aad[0][0] * k[0][m]
                        + aad[0][6] * k[6][m]
                        + aad[0][7] * k[7][m]
                        + aad[0][8] * k[8][m]
                        + aad[0][9] * k[9][m]
                        + aad[0][10] * k[10][m]
                        + aad[0][11] * k[11][m]
                        + aad[0][12] * self.k13[m]);
            }
            let u = x + ccd[0] * h;
            (system.function)(&mut self.kd[0], u, &self.yd, args)?;

            // stage 15 function evaluation
            for m in 0..self.ndim {
                self.yd[m] = y[m]
                    + h * (aad[1][0] * k[0][m]
                        + aad[1][5] * k[5][m]
                        + aad[1][6] * k[6][m]
                        + aad[1][7] * k[7][m]
                        + aad[1][10] * k[10][m]
                        + aad[1][11] * k[11][m]
                        + aad[1][12] * self.k13[m]
                        + aad[1][13] * self.kd[0][m]);
            }
            let u = x + ccd[1] * h;
            (system.function)(&mut self.kd[1], u, &self.yd, args)?;

            // stage 16 function evaluation
            for m in 0..self.ndim {
                self.yd[m] = y[m]
                    + h * (aad[2][0] * k[0][m]
                        + aad[2][5] * k[5][m]
                        + aad[2][6] * k[6][m]
                        + aad[2][7] * k[7][m]
                        + aad[2][8] * k[8][m]
                        + aad[2][12] * self.k13[m]
                        + aad[2][13] * self.kd[0][m]
                        + aad[2][14] * self.kd[1][m]);
            }
            let u = x + ccd[2] * h;
            (system.function)(&mut self.kd[2], u, &self.yd, args)?;

            // final results
            for m in 0..self.ndim {
                let y_diff = w[m] - y[m];
                let b_spl = h * k[0][m] - y_diff;
                self.d[0][m] = y[m];
                self.d[1][m] = y_diff;
                self.d[2][m] = b_spl;
                self.d[3][m] = y_diff - h * self.k13[m] - b_spl;
                self.d[4][m] = h
                    * (dd[0][0] * k[0][m]
                        + dd[0][5] * k[5][m]
                        + dd[0][6] * k[6][m]
                        + dd[0][7] * k[7][m]
                        + dd[0][8] * k[8][m]
                        + dd[0][9] * k[9][m]
                        + dd[0][10] * k[10][m]
                        + dd[0][11] * k[11][m]
                        + dd[0][12] * self.k13[m]
                        + dd[0][13] * self.kd[0][m]
                        + dd[0][14] * self.kd[1][m]
                        + dd[0][15] * self.kd[2][m]);
                self.d[5][m] = h
                    * (dd[1][0] * k[0][m]
                        + dd[1][5] * k[5][m]
                        + dd[1][6] * k[6][m]
                        + dd[1][7] * k[7][m]
                        + dd[1][8] * k[8][m]
                        + dd[1][9] * k[9][m]
                        + dd[1][10] * k[10][m]
                        + dd[1][11] * k[11][m]
                        + dd[1][12] * self.k13[m]
                        + dd[1][13] * self.kd[0][m]
                        + dd[1][14] * self.kd[1][m]
                        + dd[1][15] * self.kd[2][m]);
                self.d[6][m] = h
                    * (dd[2][0] * k[0][m]
                        + dd[2][5] * k[5][m]
                        + dd[2][6] * k[6][m]
                        + dd[2][7] * k[7][m]
                        + dd[2][8] * k[8][m]
                        + dd[2][9] * k[9][m]
                        + dd[2][10] * k[10][m]
                        + dd[2][11] * k[11][m]
                        + dd[2][12] * self.k13[m]
                        + dd[2][13] * self.kd[0][m]
                        + dd[2][14] * self.kd[1][m]
                        + dd[2][15] * self.kd[2][m]);
                self.d[7][m] = h
                    * (dd[3][0] * k[0][m]
                        + dd[3][5] * k[5][m]
                        + dd[3][6] * k[6][m]
                        + dd[3][7] * k[7][m]
                        + dd[3][8] * k[8][m]
                        + dd[3][9] * k[9][m]
                        + dd[3][10] * k[10][m]
                        + dd[3][11] * k[11][m]
                        + dd[3][12] * self.k13[m]
                        + dd[3][13] * self.kd[0][m]
                        + dd[3][14] * self.kd[1][m]
                        + dd[3][15] * self.kd[2][m]);
            }
            n_function_eval = 4;
        }

        Ok(n_function_eval)
    }

    /// Returns the stage 13 function evaluation f(x + h, w) computed by DoPri8 dense output
    pub(crate) fn k13(&self) -> &Vector {
        &self.k13
    }

    /// Calculates the dense output
    pub(crate) fn calculate(&self, y_out: &mut Vector, x_out: f64, x: f64, h: f64) {
        if self.method == Method::DoPri5 {
            let x_prev = x - h;
            let theta = (x_out - x_prev) / h;
            let u_theta = 1.0 - theta;
            for m in 0..self.ndim {
                y_out[m] = self.d[0][m] + theta * (self.d[1][m] + u_theta * (self.d[2][m] + theta * (self.d[3][m] + u_theta * self.d[4][m])));
            }
        }
        if self.method == Method::DoPri8 {
            let x_prev = x - h;
            let theta = (x_out - x_prev) / h;
            let u_theta = 1.0 - theta;
            for m in 0..self.ndim {
                let par = self.d[4][m] + theta * (self.d[5][m] + u_theta * (self.d[6][m] + theta * self.d[7][m]));
                y_out[m] = self.d[0][m] + theta * (self.d[1][m] + u_theta * (self.d[2][m] + theta * (self.d[3][m] + u_theta * par)));
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::ErkDenseOut;
    use crate::{Method, System};
    use russell_lab::Vector;

    #[test]
    fn new_captures_errors() {
        assert_eq!(
            ErkDenseOut::new(Method::Radau5, 1).err(),
            Some("INTERNAL ERROR: cannot use Radau5 with ErkDenseOut")
        );
        assert_eq!(
            ErkDenseOut::new(Method::BwEuler, 1).err(),
            Some("INTERNAL ERROR: cannot use BwEuler with ErkDenseOut")
        );
        assert_eq!(
            ErkDenseOut::new(Method::FwEuler, 1).err(),
            Some("INTERNAL ERROR: cannot use FwEuler with ErkDenseOut")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Gbs, 1).err(),
            Some("INTERNAL ERROR: cannot use Gbs with ErkDenseOut")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Rk2, 1).err(),
            Some("dense output is not available for the Rk2 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Rk3, 1).err(),
            Some("dense output is not available for the Rk3 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Heun3, 1).err(),
            Some("dense output is not available for the Heun3 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Rk4, 1).err(),
            Some("dense output is not available for the Rk4 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Rk4alt, 1).err(),
            Some("dense output is not available for the Rk4alt method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::MdEuler, 1).err(),
            Some("dense output is not available for the MdEuler method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Merson4, 1).err(),
            Some("dense output is not available for the Merson4 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Zonneveld4, 1).err(),
            Some("dense output is not available for the Zonneveld4 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Fehlberg4, 1).err(),
            Some("dense output is not available for the Fehlberg4 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Verner6, 1).err(),
            Some("dense output is not available for the Verner6 method")
        );
        assert_eq!(
            ErkDenseOut::new(Method::Fehlberg7, 1).err(),
            Some("dense output is not available for the Fehlberg7 method")
        );
    }

    #[test]
    fn update_captures_errors() {
        struct Args {
            count: usize,
            fail: usize,
        }
        let system = System::new(1, |_f: &mut Vector, _x: f64, _y: &Vector, args: &mut Args| {
            args.count += 1;
            if args.count == args.fail { Err("STOP") } else { Ok(()) }
        });
        let mut out = ErkDenseOut::new(Method::DoPri8, system.ndim).unwrap();
        let mut args = Args { count: 0, fail: 1 };
        let h = 0.1;
        let y = Vector::new(system.ndim);
        let w = Vector::new(system.ndim);
        let nstage = 12;
        let k = vec![Vector::new(system.ndim); nstage];
        assert_eq!(out.update(&system, 0.0, &y, h, &w, &k, &mut args).err(), Some("STOP"));
        args.count = 0;
        args.fail = 2;
        assert_eq!(out.update(&system, 0.0, &y, h, &w, &k, &mut args).err(), Some("STOP"));
        args.count = 0;
        args.fail = 3;
        assert_eq!(out.update(&system, 0.0, &y, h, &w, &k, &mut args).err(), Some("STOP"));
        args.count = 0;
        args.fail = 4;
        assert_eq!(out.update(&system, 0.0, &y, h, &w, &k, &mut args).err(), Some("STOP"));
    }

    #[test]
    fn dopri8_dense_output_is_c1_and_high_order() {
        use crate::{ExplicitRungeKutta, NoArgs, OdeSolverTrait, Params, Workspace};
        use russell_lab::approx_eq;

        // Nonlinear ODE with known analytical solution: y' = -2 x y^2, y(0) = 1 => y(x) = 1 / (1 + x^2)
        let system = System::new(1, |f: &mut Vector, x: f64, y: &Vector, _: &mut NoArgs| {
            f[0] = -2.0 * x * y[0] * y[0];
            Ok(())
        });
        let y_exact = |x: f64| 1.0 / (1.0 + x * x);
        let dydx_exact = |x: f64| -2.0 * x / ((1.0 + x * x) * (1.0 + x * x));

        let params = Params::new(Method::DoPri8);
        let mut solver = ExplicitRungeKutta::new(params, system).unwrap();
        solver.enable_dense_output().unwrap();
        let mut work = Workspace::new(Method::DoPri8);
        let mut args = 0;

        let mut x = 0.2;
        let mut y = Vector::from(&[y_exact(x)]);
        let h = 0.2;
        solver.step(&mut work, x, &y, h, &mut args).unwrap();
        work.stats.n_accepted += 1;
        solver.accept(&mut work, &mut x, &mut y, h, &mut args).unwrap();

        // Check endpoints and interior accuracy (DoPri8 dense output is order 7)
        let mut y_out = Vector::new(1);
        for &theta in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            let x_out = (x - h) + theta * h;
            solver.dense_output(&mut y_out, x_out, x, &y, h);
            approx_eq(y_out[0], y_exact(x_out), 1e-9);
        }

        // Check C1 slope continuity at both endpoints via one-sided finite differences:
        // Previously using k[11] instead of k13 broke y'(x) = f(x, y(x)) at the right endpoint.
        let eps = 1e-7;
        let mut y_a = Vector::new(1);
        let mut y_b = Vector::new(1);
        solver.dense_output(&mut y_a, x - h, x, &y, h);
        solver.dense_output(&mut y_b, x - h + eps, x, &y, h);
        let slope_left = (y_b[0] - y_a[0]) / eps;
        approx_eq(slope_left, dydx_exact(x - h), 1e-6);

        solver.dense_output(&mut y_a, x - eps, x, &y, h);
        solver.dense_output(&mut y_b, x, x, &y, h);
        let slope_right = (y_b[0] - y_a[0]) / eps;
        let f_right = -2.0 * x * y[0] * y[0];
        approx_eq(slope_right, f_right, 1e-6);
        approx_eq(slope_right, dydx_exact(x), 1e-6);
    }
}
