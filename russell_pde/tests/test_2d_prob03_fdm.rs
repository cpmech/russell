use figsvg::{Axes, CRIMSON, Color, Figure, Marker, OCHRE};
use russell_lab::approx_eq;
use russell_pde::{Fdm2d, Grid2d, ProblemSamples, StrError};
use russell_sparse::Genie;
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_2d_prob03_fdm() -> Result<(), StrError> {
    for bc_case in &["DDDD", "NNDD", "NDND", "DNND", "DDNN"] {
        for helmholtz in &[true, false] {
            for lmm in &[true, false] {
                for sym in &[true, false] {
                    for nd_tol in &[
                        (11, 1.0055e-1), //
                        (12, 0.029),     //
                                         // (101, 1.043e-3), //
                    ] {
                        let (nd, tol) = *nd_tol;
                        run(bc_case, *helmholtz, *lmm, nd, tol, Genie::Iterative, *sym)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "mumps")]
#[test]
fn test_2d_prob03_fdm_mumps_sym() -> Result<(), StrError> {
    for bc_case in &["DDDD", "NNDD", "NDND", "DNND", "DDNN"] {
        for helmholtz in &[true, false] {
            for lmm in &[true, false] {
                for sym in &[true, false] {
                    for nd_tol in &[
                        (11, 0.035), //
                        (12, 0.029), //
                                     // (101, 1.043e-3), //
                    ] {
                        let (nd, tol) = *nd_tol;
                        run(bc_case, *helmholtz, *lmm, nd, tol, Genie::Mumps, *sym)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn run(bc_combo: &str, helmholtz: bool, lmm: bool, nd: usize, tol: f64, genie: Genie, sym: bool) -> Result<(), StrError> {
    // get the problem data
    let alpha = if helmholtz { 1.0 } else { 0.0 };
    let (xmin, xmax, ymin, ymax, kx, ky, ebcs, nbcs, source, analytical, _) = ProblemSamples::d2_problem_03(1.0, alpha, bc_combo);

    // allocate the grid
    let (nx, ny) = (nd, nd);
    let grid = Grid2d::new_uniform(xmin, xmax, ymin, ymax, nx, ny)?;

    // allocate the solver
    let mut fdm = Fdm2d::new(grid, ebcs, nbcs, kx, ky)?;
    fdm.set_solver_options(genie, sym);

    // solve the problem
    let a = if lmm {
        fdm.solve_lmm(alpha, &source)?
    } else {
        fdm.solve_sps(alpha, &source)?
    };

    // check
    let mut err_max = 0.0;
    fdm.for_each_coord(|m, x, y| {
        let err = f64::abs(a[m] - analytical(x, y));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x, y), tol);
    });
    println!("max(err) = {:>10.5e}", err_max);

    // plot results
    if SAVE_FIGURE {
        let fn_a = "/tmp/russell_pde/test_2d_prob03_fdm_a.svg";
        let fn_b = "/tmp/russell_pde/test_2d_prob03_fdm_b.svg";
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
        fdm.for_each_coord(|m, x, y| {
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
        ax.save(Path::new(fn_a), 600.0, 600.0).map_err(|_| "failed to save figure")?;

        let mut fig = Figure::new(600.0, 600.0);
        let ax3d = fig.axes_3d(0, 0);
        ax3d.surface(&xx, &yy, &zz_ana).color(OCHRE).wireframe(true).edge_width(1.8);
        ax3d.surface(&xx, &yy, &zz_num).color(Color::BLACK).wireframe(true).edge_width(0.9);
        ax3d.range_3d(xmin, xmax, ymin, ymax, -1.0, 1.0).camera(30.0, 45.0);
        fig.save(Path::new(fn_b)).map_err(|_| "failed to save figure")?;
    }
    Ok(())
}
