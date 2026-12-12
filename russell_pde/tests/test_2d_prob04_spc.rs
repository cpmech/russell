use figsvg::{Axes, CRIMSON, Color, Figure, Marker, OCHRE};
use russell_lab::approx_eq;
use russell_pde::{ProblemSamples, Spc2d, SpcMap2d, StrError, TransfiniteSamples};
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_2d_prob04_spc() -> Result<(), StrError> {
    // parameters
    let (nn, tol) = (8, 1e-4);
    // let (nn, tol) = (24, 1e-5);

    // get the problem data
    let (xmin, xmax, ymin, ymax, kx, ky, ebcs, nbcs, source, analytical) = ProblemSamples::d2_problem_04(101);

    // allocate the solver
    let (nx, ny) = (nn + 1, nn + 1);
    let spc = Spc2d::new(xmin, xmax, ymin, ymax, nx, ny, ebcs, nbcs, kx, ky)?;

    // solve the problem
    let a = spc.solve_sps(0.0, &source)?;

    // check
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x, y| {
        let err = f64::abs(a[m] - analytical(x, y));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x, y), tol);
    });
    println!("N = {}, max(err) = {:>10.5e}", nn, err_max);

    // plot results
    if SAVE_FIGURE {
        let fn_a = format!("/tmp/russell_pde/test_2d_prob04_spc_{}_a.svg", nn);
        let fn_b = format!("/tmp/russell_pde/test_2d_prob04_spc_{}_b.svg", nn);
        let mut xs = vec![0.0; nx];
        let mut ys = vec![0.0; ny];
        let mut zz_num_flat = vec![0.0; nx * ny];
        let mut zz_ana_flat = vec![0.0; nx * ny];
        let mut xx = vec![vec![0.0; nx]; ny];
        let mut yy = vec![vec![0.0; nx]; ny];
        let mut zz_num = vec![vec![0.0; nx]; ny];
        let mut zz_ana = vec![vec![0.0; nx]; ny];
        let mut xx_serial = Vec::with_capacity(nx * ny);
        let mut yy_serial = Vec::with_capacity(nx * ny);
        spc.for_each_coord(|m, x, y| {
            let row = m / nx;
            let col = m % nx;
            xs[col] = x;
            ys[row] = y;
            zz_num_flat[m] = a[m];
            zz_ana_flat[m] = analytical(x, y);
            xx[row][col] = x;
            yy[row][col] = y;
            zz_num[row][col] = a[m];
            zz_ana[row][col] = analytical(x, y);
            xx_serial.push(x);
            yy_serial.push(y);
        });

        let mut ax = Axes::new();
        ax.contour(&xs, &ys, &zz_num_flat)
            .filled(false)
            .lines(true)
            .colorbar(false)
            .line_color(Color::BLACK)
            .line_width(4.0);
        ax.contour(&xs, &ys, &zz_ana_flat)
            .filled(false)
            .lines(true)
            .colorbar(false)
            .line_color(OCHRE)
            .line_width(1.5);
        ax.scatter(&xx_serial, &yy_serial).color(CRIMSON).marker(Marker::Circle).marker_size(2.5);
        ax.equal_axes(true);

        std::fs::create_dir_all("/tmp/russell_pde").map_err(|_| "failed to create output directory")?;
        ax.save(Path::new(&fn_a), 600.0, 600.0).map_err(|_| "failed to save figure")?;

        let mut fig = Figure::new(600.0, 600.0);
        let ax3d = fig.axes_3d(0, 0);
        ax3d.surface(&xx, &yy, &zz_num).color(Color::BLACK).wireframe(true).edge_width(1.0);
        ax3d.surface(&xx, &yy, &zz_ana).color(OCHRE).wireframe(true).edge_width(1.8);
        ax3d.camera(30.0, 45.0);
        fig.save(Path::new(&fn_b)).map_err(|_| "failed to save figure")?;
    }
    Ok(())
}

#[test]
fn test_2d_prob04_spc_map() -> Result<(), StrError> {
    // parameters
    let (nn, tol) = (8, 1e-4);
    // let (nn, tol) = (24, 1e-5);

    // get the problem data
    let (xmin, xmax, ymin, ymax, k, _, ebcs, nbcs, source, analytical) = ProblemSamples::d2_problem_04(101);

    // transfinite map
    let map = TransfiniteSamples::quadrilateral_2d(&[xmin, ymin], &[xmax, ymin], &[xmax, ymax], &[xmin, ymax]);

    // allocate the solver
    let (nr, ns) = (nn + 1, nn + 1);
    let mut spc = SpcMap2d::new(map, nr, ns, ebcs, nbcs, k)?;

    // solve the problem
    let a = spc.solve_sps(0.0, &source)?;

    // check
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x, y| {
        let err = f64::abs(a[m] - analytical(x, y));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x, y), tol);
    });
    println!("N = {}, max(err) = {:>10.5e}", nn, err_max);
    Ok(())
}
