use figsvg::{FOREST, Figure, Marker, TERRACOTTA};
use russell_lab::{StrError, Vector};
use russell_ode::prelude::*;
use std::fs;
use std::path::Path;

// This example solves Van der Pol's equation
//
// This example corresponds to Fig 8.1 on page 125 of the reference.
// The problem is defined in Eq (1.5') on page 5 of the reference.
//
// This example solves the stiff Van der Pol equation with Radau5.
//
// # Reference
//
// * Hairer E, Wanner G (2002) Solving Ordinary Differential Equations II.
//   Stiff and Differential-Algebraic Problems. Second Revised Edition.
//   Corrected 2nd printing 2002. Springer Series in Computational Mathematics, 614p

fn main() -> Result<(), StrError> {
    // get the ODE system
    const EPS: f64 = 1e-6;
    let (system, x0, _, x1, mut args) = Samples::van_der_pol(EPS, false);
    let mut y0 = Vector::from(&[2.0, -0.6]);

    // set configuration parameters
    let mut params = Params::new(Method::Radau5);
    params.step.h_ini = 1e-4;
    params.set_tolerances(1e-4, 1e-4, None)?;

    // allocate the solver
    let mut solver = OdeSolver::new(params, system)?;

    // enable step output
    let selected_y_components = &[0, 1];
    let mut out = Output::new();
    out.set_step_recording(selected_y_components);

    // solve the problem
    solver.solve(&mut y0, x0, x1, None, &mut args, Some(&mut out))?;
    println!("y =\n{}", y0);

    // print stats
    println!("{}", solver.stats());

    // plot the results
    let mut fig = Figure::new(800.0, 500.0);
    fig.grid(2, 1);
    {
        let ax = fig.axes(0, 0);
        ax.plot(out.step_x(), out.step_y(0))
            .color(TERRACOTTA)
            .marker(Marker::Circle)
            .marker_size(2.5);
        ax.title(r"Van der Pol ($\varepsilon = 10^{-6}$) - Radau5 - Tol = 1e-4")
            .xlim(x0, x1)
            .grid_and_labels("$x$", "$y_0$");
    }
    {
        let ax = fig.axes(1, 0);
        ax.log_y(true).ylim(3e-7, 2.0).xlim(x0, x1);
        ax.plot(out.step_x(), out.step_h()).color(FOREST).marker(Marker::Circle).marker_size(2.5);
        ax.grid_and_labels("$x$", "$h$");
    }

    // save figure
    fs::create_dir_all("/tmp/russell_ode").map_err(|_| "cannot create output directory")?;
    fig.save(Path::new("/tmp/russell_ode/van_der_pol_radau5.svg"))
        .map_err(|_| "cannot save figure")
}
