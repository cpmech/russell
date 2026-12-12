use figsvg::{Axes, Colormap, LineStyle, OCHRE};
use russell_lab::approx_eq;
use russell_pde::{Fdm2d, Grid2d, ProblemSamples, StrError};
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_2d_prob02_fdm_sps() -> Result<(), StrError> {
    // get the problem data
    let (xmin, xmax, ymin, ymax, kx, ky, ebcs, nbcs, source, analytical) = ProblemSamples::d2_problem_02();

    // allocate the grid
    let n = 10;
    let (nx, ny) = (n, n);
    let grid = Grid2d::new_uniform(xmin, xmax, ymin, ymax, nx, ny)?;

    // allocate the solver
    let fdm = Fdm2d::new(grid, ebcs, nbcs, kx, ky)?;

    // solve the problem
    let a = fdm.solve_sps(0.0, &source)?;

    // check
    let mut err_max = 0.0;
    fdm.for_each_coord(|m, x, y| {
        let err = f64::abs(a[m] - analytical(x, y));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x, y), 3.19e-3);
    });
    println!("max(err) = {:>10.5e}", err_max);

    // plot results
    if SAVE_FIGURE {
        let mut xs = vec![0.0; nx];
        let mut ys = vec![0.0; ny];
        let mut zz_num = vec![0.0; nx * ny];
        let mut zz_ana = vec![0.0; nx * ny];
        fdm.for_each_coord(|m, x, y| {
            let row = m / nx;
            let col = m % nx;
            xs[col] = x;
            ys[row] = y;
            zz_num[m] = a[m];
            zz_ana[m] = analytical(x, y);
        });
        let mut ax = Axes::new();
        ax.contour(&xs, &ys, &zz_num)
            .colormap(Colormap::Viridis)
            .filled(true)
            .lines(true)
            .colorbar(true);
        ax.contour(&xs, &ys, &zz_ana)
            .filled(false)
            .lines(true)
            .colorbar(false)
            .line_color(OCHRE)
            .line_style(LineStyle::Dotted)
            .line_width(2.0);
        ax.equal_axes(true);
        std::fs::create_dir_all("/tmp/russell_pde").map_err(|_| "failed to create output directory")?;
        ax.save(Path::new("/tmp/russell_pde/test_2d_prob02_fdm_sps.svg"), 600.0, 600.0)
            .map_err(|_| "failed to save figure")?;
    }
    Ok(())
}

#[test]
fn test_2d_prob02_fdm_lmm() -> Result<(), StrError> {
    // get the problem data
    let (xmin, xmax, ymin, ymax, kx, ky, ebcs, nbcs, source, analytical) = ProblemSamples::d2_problem_02();

    // allocate the grid
    let (nx, ny) = (17, 17);
    let grid = Grid2d::new_uniform(xmin, xmax, ymin, ymax, nx, ny)?;

    // allocate the solver
    let fdm = Fdm2d::new(grid, ebcs, nbcs, kx, ky)?;

    // solve the problem
    let a = fdm.solve_lmm(0.0, &source)?;

    // check
    fdm.for_each_coord(|m, x, y| {
        approx_eq(a[m], analytical(x, y), 0.001036);
    });
    Ok(())
}
