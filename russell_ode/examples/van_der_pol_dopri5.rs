use figsvg::{Color, Figure, Marker, STEEL_BLUE, TERRACOTTA};
use russell_lab::{StrError, Vector};
use russell_ode::prelude::*;
use std::fs;
use std::path::Path;

// This example solves Van der Pol's equation
//
// This example corresponds to Fig 2.6 on page 23 of the reference.
// The problem is defined in Eq (1.5') on page 5 of the reference.
//
// This example shows how to enable the stiffness detection.
//
// # Reference
//
// * Hairer E, Wanner G (2002) Solving Ordinary Differential Equations II.
//   Stiff and Differential-Algebraic Problems. Second Revised Edition.
//   Corrected 2nd printing 2002. Springer Series in Computational Mathematics, 614p

fn main() -> Result<(), StrError> {
    // get the ODE system
    const EPS: f64 = 0.003;
    let (system, x0, _, x1, mut args) = Samples::van_der_pol(EPS, false);
    let mut y0 = Vector::from(&[2.0, 0.0]);

    // set configuration parameters
    let mut params = Params::new(Method::DoPri5);
    params.stiffness.enabled = true;
    params.stiffness.stop_with_error = false;
    params.stiffness.save_results = true;
    params.step.h_ini = 1e-4;
    params.set_tolerances(1e-5, 1e-5, None)?;

    // allocate the solver
    let mut solver = OdeSolver::new(params, system)?;

    // enable step and dense output
    let h_out = 0.01;
    let selected_y_components = &[0, 1];
    let mut out = Output::new();
    out.set_dense_h_out(h_out)?
        .set_step_recording(selected_y_components)
        .set_dense_recording(selected_y_components);

    // solve the problem
    solver.solve(&mut y0, x0, x1, None, &mut args, Some(&mut out))?;
    println!("y =\n{}", y0);

    // print stats
    println!("{}", solver.stats());

    // plot the results
    let fac: Vec<_> = out.stiff_h_times_rho().iter().map(|hr| hr / 3.3).collect();
    let cyan = Color::new(0x00, 0xbc, 0xd4);

    let mut fig = Figure::new(800.0, 500.0);
    fig.grid(2, 1);
    {
        let ax = fig.axes(0, 0);
        ax.plot(out.dense_x(), out.dense_y(0)).color(Color::BLACK);
        ax.plot(out.step_x(), out.step_y(0))
            .color(STEEL_BLUE)
            .marker(Marker::Circle)
            .marker_size(2.5)
            .marker_fill(cyan)
            .marker_edge_color(cyan);
        for &sx in out.stiff_x() {
            ax.vline(sx).color(TERRACOTTA).dashed();
        }
        ax.title(r"Van der Pol ($\varepsilon = 0.003$) - DoPri5 - Tol = 1e-5")
            .xlim(x0, x1)
            .grid_and_labels("$x$", "$y_0$");
    }
    {
        let ax = fig.axes(1, 0);
        ax.log_y(true).ylim(7e-3, 2.0).xlim(x0, x1);
        ax.plot(out.step_x(), &fac).color(STEEL_BLUE).marker(Marker::Circle).marker_size(2.5);
        for &sx in out.stiff_x() {
            ax.vline(sx).color(TERRACOTTA).dashed();
        }
        ax.grid_and_labels("$x$", r"$h\,\rho\,/\,3.3$");
    }

    // save figure
    fs::create_dir_all("/tmp/russell_ode").map_err(|_| "cannot create output directory")?;
    fig.save(Path::new("/tmp/russell_ode/van_der_pol_dopri5.svg"))
        .map_err(|_| "cannot save figure")
}
