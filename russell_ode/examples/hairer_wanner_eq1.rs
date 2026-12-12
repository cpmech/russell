use figsvg::{FOREST, Figure, LegendPos, STEEL_BLUE, TERRACOTTA};
use russell_lab::{StrError, Vector};
use russell_ode::prelude::*;
use std::fs;
use std::path::Path;

// This example solves Eq (1.1) of Hairer-Wanner' book (Part II) on page 2
//
// This example corresponds to Fig 1.1 and Fig 1.2 on page 2 of the reference.
// The problem is defined in Eq (1.1) on page 2 of the reference.
//
// This example solves the problem with the BwEuler and FwEuler using
// a range of stepsizes to illustrate the instability behavior.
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
    let (system, x0, y0, mut args, y_fn_x) = Samples::hairer_wanner_eq1();
    let ndim = system.get_ndim();

    // final x
    let x1 = 1.5;

    // solvers
    let mut bweuler = OdeSolver::new(Params::new(Method::BwEuler), system.clone())?;
    let mut fweuler = OdeSolver::new(Params::new(Method::FwEuler), system)?;

    // solve the problem with BwEuler and h = 0.5
    let mut out1 = Output::new();
    out1.set_step_recording(&[0]);
    let h = 0.5;
    let mut y = y0.clone();
    bweuler.solve(&mut y, x0, x1, Some(h), &mut args, Some(&mut out1))?;

    // solve the problem with FwEuler and h = 1.974/50.0
    let mut out2 = Output::new();
    out2.set_step_recording(&[0]);
    let h = 1.974 / 50.0;
    let mut y = y0.clone();
    fweuler.solve(&mut y, x0, x1, Some(h), &mut args, Some(&mut out2))?;

    // save the results for later
    let out2_x = out2.step_x().to_vec();
    let out2_y = out2.step_y(0).to_vec();

    // solve the problem with FwEuler and h = 1.875/50.0
    let mut out3 = Output::new();
    out3.set_step_recording(&[0]);
    let h = 1.875 / 50.0;
    let mut y = y0.clone();
    fweuler.solve(&mut y, x0, x1, Some(h), &mut args, Some(&mut out3))?;

    // analytical solution
    let mut y_aux = Vector::new(ndim);
    let mut x_ana1 = Vector::linspace(0.0, 0.2, 20)?; // small stepsizes
    let mut x_ana2 = Vector::linspace(0.201, x1, 20)?; // larger stepsizes
    x_ana1.as_mut_data().append(x_ana2.as_mut_data()); // merge the two vectors
    let x_ana = Vector::from(x_ana1.as_data());
    let y_ana = x_ana.get_mapped(|x| {
        y_fn_x(&mut y_aux, x, &mut args);
        y_aux[0]
    });

    // save figure
    let mut fig = Figure::new(800.0, 400.0);
    fig.grid(1, 2).title("Hairer-Wanner Part II Eq(1.1)");
    {
        let ax = fig.axes(0, 0);
        ax.plot(x_ana.as_data(), y_ana.as_data()).color(STEEL_BLUE).label("analytical");
        ax.plot(out1.step_x(), out1.step_y(0)).color(TERRACOTTA).label("BwEuler h = 0.5");
        ax.title("Backward Euler").grid_and_labels("$x$", "$y_0$").legend(LegendPos::Best);
    }
    {
        let ax = fig.axes(0, 1);
        ax.plot(x_ana.as_data(), y_ana.as_data()).color(STEEL_BLUE).label("analytical");
        ax.plot(&out2_x, &out2_y).color(TERRACOTTA).label("FwEuler h = 1.974/50");
        ax.plot(out3.step_x(), out3.step_y(0)).color(FOREST).label("FwEuler h = 1.875/50");
        ax.title("Forward Euler").grid_and_labels("$x$", "$y_0$").legend(LegendPos::Best);
    }
    fs::create_dir_all("/tmp/russell_ode").map_err(|_| "cannot create output directory")?;
    fig.save(Path::new("/tmp/russell_ode/hairer_wanner_eq1.svg"))
        .map_err(|_| "cannot save figure")
}
