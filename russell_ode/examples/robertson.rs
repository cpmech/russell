use figsvg::{Axes, FOREST, LegendPos, Marker, STEEL_BLUE, TERRACOTTA};
use russell_lab::StrError;
use russell_ode::prelude::*;
use std::fs;
use std::path::Path;

// This example solves Robertson's equation
//
// This example corresponds to Fig 1.3 on page 4 of the reference.
// The problem is defined in Eq (1.4) on page 3 of the reference.
//
// This example shows how to enable the output of accepted steps.
//
// # Reference
//
// * Hairer E, Wanner G (2002) Solving Ordinary Differential Equations II.
//   Stiff and Differential-Algebraic Problems. Second Revised Edition.
//   Corrected 2nd printing 2002. Springer Series in Computational Mathematics, 614p

fn main() -> Result<(), StrError> {
    // get the ODE system
    let (system, x0, y0, mut args) = Samples::robertson();

    // final x
    let x1 = 0.3;

    // parameters
    let h_ini = 1e-6;
    let rel_tol = 1e-2;
    let abs_tol = 1e-6 * rel_tol;
    let mut params1 = Params::new(Method::Radau5);
    let mut params2 = Params::new(Method::DoPri5);
    let mut params3 = Params::new(Method::DoPri5);
    params1.step.h_ini = h_ini;
    params2.step.h_ini = h_ini;
    params3.step.h_ini = h_ini;
    params1.set_tolerances(abs_tol, rel_tol, None)?;
    params2.set_tolerances(abs_tol, rel_tol, None)?;
    let rel_tol = 1e-3;
    let abs_tol = 1e-6 * rel_tol;
    params3.set_tolerances(abs_tol, rel_tol, None)?;

    // disable Lund stabilization for DoPri5
    params2.erk.lund_beta = 0.0;
    params3.erk.lund_beta = 0.0;

    // solvers
    let mut radau5 = OdeSolver::new(params1, system.clone())?;
    let mut dopri5 = OdeSolver::new(params2, system)?;

    // selected component for output
    let sel = 1;

    // solve the problem with Radau5
    let mut out_radau5 = Output::new();
    out_radau5.set_step_recording(&[sel]);
    let mut y = y0.clone();
    radau5.solve(&mut y, x0, x1, None, &mut args, Some(&mut out_radau5))?;
    println!("{}", radau5.stats());
    let n_accepted1 = radau5.stats().n_accepted;

    // solve the problem with DoPri5 and Tol = 1e-2
    let mut out_dopri5a = Output::new();
    out_dopri5a.set_step_recording(&[sel]);
    let mut y = y0.clone();
    dopri5.solve(&mut y, x0, x1, None, &mut args, Some(&mut out_dopri5a))?;
    println!("\nTol = 1e-2\n{}", dopri5.stats());
    let n_accepted2 = dopri5.stats().n_accepted;

    // save the results for later
    let out2_x = out_dopri5a.step_x().to_vec();
    let out2_y = out_dopri5a.step_y(sel).to_vec();

    // solve the problem again with DoPri5 and Tol = 1e-3
    let mut out_dopri5b = Output::new();
    out_dopri5b.set_step_recording(&[sel]);
    let mut y = y0.clone();
    dopri5.update_params(params3)?;
    dopri5.solve(&mut y, x0, x1, None, &mut args, Some(&mut out_dopri5b))?;
    println!("\nTol = 1e-3\n{}", dopri5.stats());
    let n_accepted3 = dopri5.stats().n_accepted;

    // save figures
    fs::create_dir_all("/tmp/russell_ode").map_err(|_| "cannot create output directory")?;

    let mut ax1 = Axes::new();
    ax1.plot(out_radau5.step_x(), out_radau5.step_y(sel))
        .color(STEEL_BLUE)
        .marker(Marker::Circle)
        .label(&format!("Radau5, n_accepted = {}", n_accepted1));
    ax1.plot(&out2_x, &out2_y)
        .color(TERRACOTTA)
        .label(&format!("DoPri5, Tol = 1e-2, n_accepted = {}", n_accepted2));
    ax1.plot(out_dopri5b.step_x(), out_dopri5b.step_y(sel))
        .color(FOREST)
        .label(&format!("DoPri5, Tol = 1e-3, n_accepted = {}", n_accepted3));
    ax1.title("Robertson - second element of the solution")
        .grid_and_labels("$x$", &format!("$y_{}$", sel))
        .ymin(0.000032)
        .legend(LegendPos::Best);
    ax1.save(Path::new("/tmp/russell_ode/robertson_a.svg"), 600.0, 400.0)
        .map_err(|_| "cannot save figure")?;

    let mut ax2 = Axes::new();
    ax2.plot(out_dopri5b.step_x(), out_dopri5b.step_h()).color(STEEL_BLUE);
    ax2.title("Robertson - step sizes - DoPri5 - Tol = 1e-2")
        .ymin(0.001)
        .grid_and_labels("$x$", "$h$");
    ax2.save(Path::new("/tmp/russell_ode/robertson_b.svg"), 600.0, 200.0)
        .map_err(|_| "cannot save figure")
}
