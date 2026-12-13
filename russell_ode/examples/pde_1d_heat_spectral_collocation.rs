use figsvg::{Axes, FOREST, Figure, LegendPos, LineStyle, Marker, STEEL_BLUE, TERRACOTTA};
use russell_lab::algo::{InterpGrid, InterpLagrange, InterpParams};
use russell_lab::math::{GOLDEN_RATIO, PI};
use russell_lab::{StrError, Vector, mat_vec_mul};
use russell_ode::{Method, OdeSolver, Params, System};
use std::fs;
use std::path::Path;

const PATH_KEY: &str = "/tmp/russell_ode/pde_1d_heat_spectral_collocation";

struct Args {
    interp: InterpLagrange,
}

/// Runs the analysis with polynomial degree N (nn)
///
/// Approximates the solution of the diffusion equation
/// (see Equation 4.82 on page 115 of the Reference):
///
/// ```text
/// du   d²u
/// —— = ———
/// dt   dx²
///
/// x ∈ [-1, 1]
/// ```
///
/// with initial conditions:
///
/// ```text
/// u(x, 0) = sin((x + 1) π)
/// ```
///
/// and homogeneous boundary conditions, i.e.:
///
/// ```text
/// u(-1, t) = u(1, t) = 0
/// ```
///
/// Analytical solution:
///
/// ```text
/// u(x, t) = -exp(-π² t) sin(π x)
/// ```
///
/// Returns `(err_f, err_g, err_h)`
///
/// # Input
///
/// * `nn` -- polynomial degree `N`
/// * `grid_type` -- the type of grid
/// * `print_stats` -- prints the ODE solver
/// * `do_plot` -- generate plot
/// * `calc_errors` -- calculate the interpolation and derivative errors
///
/// # Output
///
/// * `err_f` -- the maximum PDE solution error against the analytical `u(x, t1)`
/// * `err_g` -- the maximum first spatial derivative error against `∂u/∂x(x, t1)`
/// * `err_h` -- the maximum second spatial derivative error against `∂²u/∂x²(x, t1)`
///
/// # Reference
///
/// * Kopriva DA (2009) Implementing Spectral Methods for Partial Differential Equations
///   Springer, 404p
#[rustfmt::skip]
fn run(
    nn: usize,
    grid_type: InterpGrid,
    print_stats: bool,
    do_plot: bool,
    calc_errors: bool,
) -> Result<(f64, f64, f64), StrError> {
    // ChebyshevGauss nodes lie strictly inside (-1, 1) and do not include the boundary
    // points x = -1 and x = 1, so zeroing dudt[0] and dudt[nn] would pin interior nodes
    // rather than imposing the homogeneous Dirichlet BCs u(-1, t) = u(1, t) = 0.
    if grid_type == InterpGrid::ChebyshevGauss {
        return Err("ChebyshevGauss grid does not include boundary nodes x = ±1");
    }

    // ODE system
    let ndim = nn + 1; // degree N plus one
    let system = System::new(
        ndim,
        |dudt, _, u, args: &mut Args| {
            let dd2 = args.interp.get_dd2()?;
            mat_vec_mul(dudt, 1.0, dd2, u)?;
            dudt[0] = 0.0; // homogeneous BCs
            dudt[nn] = 0.0; // homogeneous BCs
            Ok(())
        },
    );

    // ODE solver
    let mut params = Params::new(Method::DoPri8);
    params.set_tolerances(1e-10, 1e-10, None)?;
    let mut ode = OdeSolver::new(params, system)?;

    // interpolant
    let mut par = InterpParams::new();
    par.grid_type = grid_type;
    let mut args = Args {
        interp: InterpLagrange::new(nn, Some(par))?,
    };
    args.interp.calc_dd2_matrix();

    // initial conditions
    let (t0, t1) = (0.0, 0.1);
    let xx = args.interp.get_points().clone();
    let mut uu = xx.get_mapped(
        |x| f64::sin((x + 1.0) * PI));

    // solve the problem
    ode.solve(&mut uu, t0, t1, None,  &mut args, None)?;

    // print stats
    if print_stats {
        println!("\n================================================================");
        println!("N (polynomial degree)            = {}", nn);
        println!("Grid type                        = {:?}", grid_type);
        println!("{}", ode.stats());
    }

    // calc actual PDE errors from the ODE-integrated nodal solution uu
    let f = |x: f64| -f64::exp(-PI * PI * t1) * f64::sin(PI * x);
    let g = |x: f64| -f64::exp(-PI * PI * t1) * f64::cos(PI * x) * PI;
    let h = |x: f64| f64::exp(-PI * PI * t1) * f64::sin(PI * x) * PI * PI;
    let (err_f, err_g, err_h) = if calc_errors {
        let mut ef = 0.0_f64;
        let mut eg = 0.0_f64;
        let mut eh = 0.0_f64;
        let xx_probe = Vector::linspace(-1.0, 1.0, 201)?;
        for &x in xx_probe.as_data() {
            ef = ef.max(f64::abs(args.interp.eval(x, &uu)? - f(x)));
            eg = eg.max(f64::abs(args.interp.eval_deriv1(x, &uu)? - g(x)));
            eh = eh.max(f64::abs(args.interp.eval_deriv2(x, &uu)? - h(x)));
        }
        (ef, eg, eh)
    } else {
        (0.0, 0.0, 0.0)
    };

    // plot the results @ t1
    if do_plot {
        let xx_ana = Vector::linspace(-1.0, 1.0, 201)?;
        let uu_ana = xx_ana.get_mapped(f);
        let mut ax = Axes::new();
        ax.plot(xx_ana.as_data(), uu_ana.as_data()).color(STEEL_BLUE);
        ax.scatter(xx.as_data(), uu.as_data())
            .color(TERRACOTTA)
            .marker(Marker::Circle)
            .marker_hollow(true);
        ax.grid_and_labels("$x$", "$u(x)$");
        let gt = format!("{:?}", grid_type);
        let path = format!("{}_nn{}_{}.svg", PATH_KEY, nn, gt.to_lowercase());
        if let Some(parent) = Path::new(&path).parent() {
            fs::create_dir_all(parent).map_err(|_| "cannot create output directory")?;
        }
        ax.save(Path::new(&path), 600.0, 400.0)
            .map_err(|_| "cannot save figure")?;
    }
    Ok((err_f, err_g, err_h))
}

fn main() -> Result<(), StrError> {
    // grid types that include the boundary points x = -1 and x = 1
    let grid_types = [InterpGrid::Uniform, InterpGrid::ChebyshevGaussLobatto];

    // plot solutions
    for grid_type in &grid_types {
        run(12, *grid_type, true, true, false)?;
    }

    // error analysis
    println!("\n... error analysis ...");
    let mut ax_f = Axes::new();
    let mut fig = Figure::new(400.0, 600.0);
    fig.grid(3, 1);
    for grid_type in &grid_types {
        let gt = format!("{:?}", grid_type);
        let (style, color) = match grid_type {
            InterpGrid::Uniform => (LineStyle::Dotted, STEEL_BLUE),
            InterpGrid::ChebyshevGauss => (LineStyle::Dashed, TERRACOTTA),
            InterpGrid::ChebyshevGaussLobatto => (LineStyle::Solid, FOREST),
        };
        let mut nn_values = Vec::new();
        let mut ef_values = Vec::new();
        let mut eg_values = Vec::new();
        let mut eh_values = Vec::new();
        for nn in (4..40).step_by(2) {
            let (err_f, err_g, err_h) = run(nn, *grid_type, false, false, true)?;
            nn_values.push(nn as f64);
            ef_values.push(err_f);
            eg_values.push(err_g);
            eh_values.push(err_h);
        }
        ax_f.plot(&nn_values, &ef_values).label(&gt).color(color).style(style);
        fig.axes(0, 0).plot(&nn_values, &ef_values).label(&gt).color(color).style(style);
        fig.axes(1, 0).plot(&nn_values, &eg_values).label(&gt).color(color).style(style);
        fig.axes(2, 0).plot(&nn_values, &eh_values).label(&gt).color(color).style(style);
    }
    ax_f.log_y(true).grid_and_labels("$N$", "$err(u)$").legend(LegendPos::Best);
    fig.axes(0, 0).log_y(true).grid_and_labels("$N$", "$err(f)$").legend(LegendPos::Best);
    fig.axes(1, 0).log_y(true).grid_and_labels("$N$", "$err(g)$").legend(LegendPos::Best);
    fig.axes(2, 0).log_y(true).grid_and_labels("$N$", "$err(h)$").legend(LegendPos::Best);
    let path_f = format!("{}_f_errors.svg", PATH_KEY);
    let path_all = format!("{}_errors.svg", PATH_KEY);
    if let Some(parent) = Path::new(&path_f).parent() {
        fs::create_dir_all(parent).map_err(|_| "cannot create output directory")?;
    }
    ax_f.save(Path::new(&path_f), GOLDEN_RATIO * 250.0, 250.0)
        .map_err(|_| "cannot save figure")?;
    fig.save(Path::new(&path_all)).map_err(|_| "cannot save figure")?;
    println!("... done ...");
    Ok(())
}
