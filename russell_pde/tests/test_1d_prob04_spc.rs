use figsvg::{Axes, LegendPos, Marker, STEEL_BLUE, TERRACOTTA, linspace};
use russell_lab::approx_eq;
use russell_pde::{ProblemSamples, Spc1d, StrError};
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_1d_prob04a_spc_sps() -> Result<(), StrError> {
    let (nn, tol) = (5, 3.463e-2);
    // let (nn, tol) = (16, 1.261e-10); // Trefethen, page 64, Output 13

    // problem setup
    let (xmin, xmax, kx, ebcs, nbcs, source, analytical) = ProblemSamples::d1_problem_04a();

    // allocate the solver
    let nx = nn + 1;
    let spc = Spc1d::new(xmin, xmax, nx, ebcs, nbcs, kx)?;

    // solve the problem
    let a = spc.solve_sps(0.0, source)?;

    // analytical solution
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x| {
        let err = f64::abs(a[m] - analytical(x));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x), tol);
    });
    println!("N = {}, max(err) = {:>10.5e}", nn, err_max);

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
        ax.save(Path::new("/tmp/russell_pde/test_1d_prob04a_spc.svg"), 500.0, 350.0)
            .map_err(|_| "failed to save figure")?;
    }
    Ok(())
}

#[test]
fn test_1d_prob04b_spc_sps() -> Result<(), StrError> {
    let (nn, tol) = (7, 2.26e-2);
    // let (nn, tol) = (16, 3.0965e-9); // Trefethen, page 138, Output 33

    // problem setup
    let (xmin, xmax, kx, ebcs, nbcs, source, analytical) = ProblemSamples::d1_problem_04b();

    // allocate the solver
    let nx = nn + 1;
    let spc = Spc1d::new(xmin, xmax, nx, ebcs, nbcs, kx)?;

    // solve the problem
    let a = spc.solve_sps(0.0, source)?;

    // analytical solution
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x| {
        let err = f64::abs(a[m] - analytical(x));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x), tol);
    });
    println!("N = {}, max(err) = {:>10.5e}", nn, err_max);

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
        ax.save(Path::new("/tmp/russell_pde/test_1d_prob04b_spc.svg"), 500.0, 350.0)
            .map_err(|_| "failed to save figure")?;
    }
    Ok(())
}

#[test]
fn test_1d_prob04b_spc_lmm() -> Result<(), StrError> {
    let (nn, tol) = (7, 2.26e-2);
    // let (nn, tol) = (16, 3.0965e-9); // Trefethen, page 138, Output 33

    // problem setup
    let (xmin, xmax, kx, ebcs, nbcs, source, analytical) = ProblemSamples::d1_problem_04b();

    // allocate the solver
    let nx = nn + 1;
    let spc = Spc1d::new(xmin, xmax, nx, ebcs, nbcs, kx)?;

    // solve the problem
    let a = spc.solve_lmm(0.0, source)?;

    // analytical solution
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x| {
        let err = f64::abs(a[m] - analytical(x));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x), tol);
    });
    println!("N = {}, max(err) = {:>10.5e}", nn, err_max);
    Ok(())
}
