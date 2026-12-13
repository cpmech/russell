use figsvg::{Axes, LegendPos, Marker};
use russell_lab::math::NAPIER;
use russell_lab::*;
use std::path::Path;

const PATH_KEY: &str = "/tmp/russell_lab/algo_lorene_1d_pde_spectral_collocation";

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
/// # Reference
///
/// * Gourgoulhon E (2005), An introduction to polynomial interpolation,
///   School on spectral methods: Application to General Relativity and Field Theory
///   Meudon, 14-18 November 2005
#[rustfmt::skip]
fn main() -> Result<(), StrError> {
    // interpolant
    let nn = 16;
    let mut interp = InterpLagrange::new(nn, None)?;

    // D1 and D2 matrices
    interp.calc_dd1_matrix();
    interp.calc_dd2_matrix();
    let dd1 = interp.get_dd1()?;
    let dd2 = interp.get_dd2()?;

    // source term (right-hand side)
    const C: f64 = -4.0 * NAPIER / (1.0 + NAPIER*NAPIER);
    let xx = interp.get_points();
    let npoint = xx.dim();
    let mut b = Vector::initialized(
        npoint, |i| f64::exp(xx[i]) + C,
    );
    b[0] = 0.0; // BCs
    b[nn] = 0.0; // BCs

    // discrete differential operator
    let mut aa = Matrix::new(npoint, npoint);
    for i in 1..nn {
        for j in 1..nn {
            let o = if i == j { 1.0 } else { 0.0 };
            aa.set(i, j, dd2.get(i, j) 
                 - 4.0 * dd1.get(i, j) + 4.0 * o);
        }
    }
    aa.set(0, 0, 1.0); // BCs
    aa.set(nn, nn, 1.0); // BCs

    // linear system
    solve_lin_sys(&mut b, &mut aa)?;
    let uu = &b;

    // analytical solution
    let sh1 = f64::sinh(1.0);
    let sh2 = f64::sinh(2.0);
    let analytical = |x| f64::exp(x) - f64::exp(2.0 * x) * sh1 / sh2 + C / 4.0;

    // error at nodes
    let uu_ana = xx.get_mapped(analytical);
    let max_diff = vec_max_abs_diff(uu, &uu_ana)?;
    println!("U (numerical) =\n{}", uu);
    println!("U (analytical) =\n{}", uu_ana);
    println!("error = {}", format_scientific(max_diff.1, 10, 2));

    // plot
    let xx_plt = Vector::linspace(-1.0, 1.0, 201)?;
    let yy_num = xx_plt.get_mapped(|x| interp.eval(x, uu).unwrap());
    let yy_ana = xx_plt.get_mapped(analytical);
    let mut ax = Axes::new();
    ax.plot(xx_plt.as_data(), yy_ana.as_data())
        .label("analytical")
        .width(7.0)
        .alpha(0.35);
    ax.plot(xx_plt.as_data(), yy_num.as_data()).label("numerical");
    ax.scatter(xx.as_data(), uu.as_data())
        .marker(Marker::Circle)
        .marker_hollow(true);
    ax.title(&format!("N = {}, error ={}", nn, format_scientific(max_diff.1, 8, 1)))
        .grid_and_labels("$x$", "$u(x)$")
        .legend(LegendPos::Best);
    std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
    let path = format!("{}.svg", PATH_KEY);
    ax.save(Path::new(&path), 500.0, 300.0)
        .map_err(|_| "cannot save figure")?;

    Ok(())
}
