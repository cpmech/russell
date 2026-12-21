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

    // dense output
    let h_out = 1.0;
    let selected_y_components = &[0, 1, 2, 3];
    let mut out = Output::new();
    out.set_dense_h_out(h_out)?.set_dense_recording(selected_y_components);

    // solve the problem
    solver.solve(&mut y0, x0, x1, None, &mut args, Some(&mut out))?;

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
    println!("dense points  = {}", out.dense_x().len());
    for &idx in &[0, 4, 8, 12, 16, out.dense_x().len() - 1] {
        println!(
            "dense[{:>2}]    = x={:.6}, y=[{:.12e}, {:.12e}, {:.12e}, {:.12e}]",
            idx,
            out.dense_x()[idx],
            out.dense_y(0)[idx],
            out.dense_y(1)[idx],
            out.dense_y(2)[idx],
            out.dense_y(3)[idx],
        );
    }
    println!("{}", solver.stats());
    Ok(())
}
