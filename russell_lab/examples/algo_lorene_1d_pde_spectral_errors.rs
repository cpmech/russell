use figsvg::{Axes, LegendPos, LineStyle, Marker};
use russell_lab::algo::{InterpGrid, InterpLagrange, InterpParams};
use russell_lab::math::NAPIER;
use russell_lab::{Matrix, NoArgs, StrError, Vector, solve_lin_sys};
use std::path::Path;

const PATH_KEY: &str = "/tmp/russell_lab/pde_1d_lorene_spectral_errors";

/// Runs the simulation
///
/// This example corresponds to LORENE's example on page 25 of the Reference.
///
/// PDE:
///
/// ```text
/// d²u     du          x
/// ——— - 4 —— + 4 u = e  + C
/// dx²     dx
///
///     -4 e
/// C = ——————
///     1 + e²
///
/// x ∈ [-1, 1]
/// ```
///
/// Boundary conditions:
///
/// ```text
/// u(-1) = 0  and  u(1) = 0
/// ```
///
/// Solution:
///
/// ```text
///         x   sinh(1)  2x   C
/// u(x) = e  - ——————— e   + —
///             sinh(2)       4
/// ```
///
/// # Input
///
/// * `nn` -- polynomial degree `N`
/// * `grid_type` -- the type of grid
/// * `do_plot` -- generate plot
/// * `calc_error` -- calculate the interpolation error
///
/// # Output
///
/// * `err_f` -- the interpolation error
///
/// # Reference
///
/// * Gourgoulhon E (2005), An introduction to polynomial interpolation,
///   School on spectral methods: Application to General Relativity and Field Theory
///   Meudon, 14-18 November 2005
fn run(nn: usize, grid_type: InterpGrid, do_plot: bool, calc_error: bool) -> Result<f64, StrError> {
    // interpolant
    let mut params = InterpParams::new();
    params.grid_type = grid_type;
    let mut interp = InterpLagrange::new(nn, Some(params))?;

    // D1 and D2 matrices
    interp.calc_dd1_matrix();
    interp.calc_dd2_matrix();
    let dd1 = interp.get_dd1()?;
    let dd2 = interp.get_dd2()?;

    // source term (right-hand side)
    let xx = interp.get_points();
    let npoint = xx.dim();
    let mut b = Vector::initialized(npoint, |i| f64::exp(xx[i]) + CC);
    b[0] = 0.0;
    b[nn] = 0.0;

    // discrete differential operator
    let mut aa = Matrix::new(npoint, npoint);
    for i in 1..nn {
        for j in 1..nn {
            let o = if i == j { 1.0 } else { 0.0 };
            aa.set(i, j, dd2.get(i, j) - 4.0 * dd1.get(i, j) + 4.0 * o);
        }
    }
    aa.set(0, 0, 1.0);
    aa.set(nn, nn, 1.0);

    // linear system
    solve_lin_sys(&mut b, &mut aa)?;
    let uu = &b;

    // analytical solution
    const CC: f64 = -4.0 * NAPIER / (1.0 + NAPIER * NAPIER);
    let sh1 = f64::sinh(1.0);
    let sh2 = f64::sinh(2.0);
    let analytical = |x, _: &mut NoArgs| Ok(f64::exp(x) - f64::exp(2.0 * x) * sh1 / sh2 + CC / 4.0);

    // plot
    let aa = &mut 0;
    if do_plot {
        let xx_plt = Vector::linspace(-1.0, 1.0, 201)?;
        let yy_num = xx_plt.get_mapped(|x| interp.eval(x, uu).unwrap());
        let yy_ana = xx_plt.get_mapped(|x| analytical(x, aa).unwrap());
        let mut ax = Axes::new();
        ax.plot(xx_plt.as_data(), yy_ana.as_data()).label("analytical");
        ax.plot(xx_plt.as_data(), yy_num.as_data()).label("numerical");
        ax.scatter(xx.as_data(), uu.as_data()).marker(Marker::Circle).marker_hollow(true);
        ax.title(&format!("N = {}", nn)).grid_and_labels("$x$", "$u(x)$").legend(LegendPos::Best);
        std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
        let path = format!("{}.svg", PATH_KEY);
        ax.save(Path::new(&path), 500.0, 300.0).map_err(|_| "cannot save figure")?;
    }

    // done
    let error = if calc_error { interp.estimate_max_error(aa, analytical)? } else { 0.0 };
    Ok(error)
}

fn main() -> Result<(), StrError> {
    // compare with LORENE
    run(4, InterpGrid::ChebyshevGaussLobatto, true, false)?;

    // grid types
    let grid_types = [InterpGrid::Uniform, InterpGrid::ChebyshevGauss, InterpGrid::ChebyshevGaussLobatto];

    // error analysis
    println!("\n... error analysis ...");
    let mut ax = Axes::new();
    for grid_type in &grid_types {
        let gt = format!("{:?}", grid_type);
        let style = match grid_type {
            InterpGrid::Uniform => LineStyle::Dotted,
            InterpGrid::ChebyshevGauss => LineStyle::Dashed,
            InterpGrid::ChebyshevGaussLobatto => LineStyle::Solid,
        };
        let mut nn_values = Vec::new();
        let mut ef_values = Vec::new();
        for nn in (4..40).step_by(2) {
            let err_f = run(nn, *grid_type, false, true)?;
            nn_values.push(nn as f64);
            ef_values.push(err_f);
        }
        ax.plot(&nn_values, &ef_values).label(&gt).style(style);
    }
    ax.log_y(true).grid_and_labels("$N$", "error").legend(LegendPos::Best);
    std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
    let path = format!("{}_errors.svg", PATH_KEY);
    ax.save(Path::new(&path), 500.0, 300.0).map_err(|_| "cannot save figure")?;
    println!("... done ...");
    Ok(())
}
