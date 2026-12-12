use figsvg::{Axes, LegendPos, Marker, STEEL_BLUE, TERRACOTTA, linspace};
use russell_lab::approx_eq;
use russell_pde::{ProblemSamples, Spc1d, StrError};
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_1d_prob02_spc_sps() -> Result<(), StrError> {
    // problem setup
    let (xmin, xmax, kx, alpha, ebcs, nbcs, source, analytical) = ProblemSamples::d1_problem_02();

    // allocate the solver
    let nx = 7;
    let spc = Spc1d::new(xmin, xmax, nx, ebcs, nbcs, kx)?;

    // solve the problem
    let a = spc.solve_sps(alpha, source)?;

    // analytical solution
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x| {
        let err = f64::abs(a[m] - analytical(x));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x), 4.48e-5);
    });
    println!("N = {}, max(err) = {:>10.5e}", nx - 1, err_max);

    // plot
    if SAVE_FIGURE {
        let xx_ana = linspace(xmin, xmax, 101);
        let uu_ana: Vec<f64> = xx_ana.iter().map(|&x| analytical(x)).collect();
        let mut xx_num = vec![0.0; nx];
        spc.for_each_coord(|i, x| {
            xx_num[i] = x;
        });
        let uu_num = a.as_data();
        let mut ax = Axes::new();
        ax.plot(&xx_ana, &uu_ana).label("Analytical").color(STEEL_BLUE);
        ax.scatter(&xx_num, uu_num).label("Numerical").color(TERRACOTTA).marker(Marker::Circle);
        ax.grid_and_labels(r"$x$", r"$\phi$").legend(LegendPos::Best);
        std::fs::create_dir_all("/tmp/russell_pde").map_err(|_| "failed to create output directory")?;
        ax.save(Path::new("/tmp/russell_pde/test_1d_prob02_spc_sps.svg"), 500.0, 350.0)
            .map_err(|_| "failed to save figure")?;
    }
    Ok(())
}

#[test]
fn test_1d_prob02_spc_lmm() -> Result<(), StrError> {
    // problem setup
    let (xmin, xmax, kx, alpha, ebcs, nbcs, source, analytical) = ProblemSamples::d1_problem_02();

    // allocate the solver
    let nx = 7;
    let spc = Spc1d::new(xmin, xmax, nx, ebcs, nbcs, kx)?;

    // solve the problem
    let a = spc.solve_lmm(alpha, source)?;

    // analytical solution
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x| {
        let err = f64::abs(a[m] - analytical(x));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x), 4.48e-5);
    });
    println!("N = {}, max(err) = {:>10.5e}", nx - 1, err_max);
    Ok(())
}
