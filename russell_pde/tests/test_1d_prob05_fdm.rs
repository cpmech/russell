use figsvg::{Axes, LegendPos, Marker, STEEL_BLUE, TERRACOTTA, linspace};
use russell_lab::approx_eq;
use russell_pde::{Fdm1d, Grid1d, ProblemSamples, StrError};
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_1d_prob05_fdm() -> Result<(), StrError> {
    // problem setup
    let beta = f64::sqrt(87.4);
    let ll = 1.0;
    let g0 = 1.0;
    let phi_ll = 0.2;
    let (xmin, xmax, kx, ebcs, nbcs, source, analytical, _) = ProblemSamples::d1_problem_05(beta, ll, g0, phi_ll);

    // allocate the grid
    let nx = 15;
    let grid = Grid1d::new_uniform(xmin, xmax, nx)?;

    // allocate the solver
    let fdm = Fdm1d::new(grid, ebcs, nbcs, kx)?;

    // solve the problem
    let a = fdm.solve_sps(beta * beta, source)?;

    // analytical solution
    let mut max_err = 0.0;
    fdm.for_each_coord(|m, x| {
        let diff = f64::abs(a[m] - analytical(x));
        if diff > max_err {
            max_err = diff;
        }
        approx_eq(a[m], analytical(x), 0.0381);
    });
    println!("max_err = {:e}", max_err);

    // plot
    if SAVE_FIGURE {
        let xx_ana = linspace(xmin, xmax, 101);
        let uu_ana: Vec<f64> = xx_ana.iter().map(|&x| analytical(x)).collect();
        let mut xx_num = vec![0.0; nx];
        fdm.for_each_coord(|i, x| {
            xx_num[i] = x;
        });
        let uu_num = a.as_data();
        let mut ax = Axes::new();
        ax.plot(&xx_ana, &uu_ana).label("Analytical").color(STEEL_BLUE);
        ax.scatter(&xx_num, uu_num).label("Numerical").color(TERRACOTTA).marker(Marker::Circle);
        ax.grid_and_labels(r"$x$", r"$\phi$").legend(LegendPos::Best);
        std::fs::create_dir_all("/tmp/russell_pde").map_err(|_| "failed to create output directory")?;
        ax.save(Path::new("/tmp/russell_pde/test_1d_prob05_fdm.svg"), 500.0, 350.0)
            .map_err(|_| "failed to save figure")?;
    }
    Ok(())
}
