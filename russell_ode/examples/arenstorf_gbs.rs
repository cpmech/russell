use russell_lab::StrError;
use russell_ode::prelude::*;

// Arenstorf orbit problem, Hairer-Wanner, Part I, Eq(0.1), page 129,
// solved with the Gragg-Bulirsch-Stoer (GBS) extrapolation method.
//
// # Reference
//
// * Hairer E, Nørsett, SP, Wanner G (2008) Solving Ordinary Differential Equations I.
//   Non-stiff Problems. Second Revised Edition. Corrected 3rd printing 2008. Springer Series
//   in Computational Mathematics, 528p

fn main() -> Result<(), StrError> {
    // get the ODE system
    let (system, x0, mut y0, x1, mut args, y_ref) = Samples::arenstorf();

    // set configuration parameters
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-12, 1e-12, None)?;

    // allocate the solver
    let mut solver = OdeSolver::new(params, system)?;

    // solve the problem
    solver.solve(&mut y0, x0, x1, None, &mut args, None)?;

    // print the results and stats
    println!("y_gbs         = {:?}", y0.as_data());
    println!("y_mathematica = {:?}", y_ref.as_data());
    let max_err = y0
        .as_data()
        .iter()
        .zip(y_ref.as_data().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("max error     = {:.3e}", max_err);
    println!("{}", solver.stats());
    Ok(())
}
