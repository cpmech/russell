use figsvg::{Axes, CRIMSON, Color, Figure, Marker, OCHRE, STEEL_BLUE};
use russell_lab::approx_eq;
use russell_pde::{ProblemSamples, Spc2d, SpcMap2d, StrError, TransfiniteSamples};
use russell_sparse::Genie;
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_2d_prob01_spc() -> Result<(), StrError> {
    for nn_tol in &[
        (7, 1e-6), //
        (8, 1e-8), //
    ] {
        let (nn, tol) = *nn_tol;
        // SPS
        run_spc(true, false, nn, tol, Genie::Iterative)?;
        run_spc(false, false, nn, tol, Genie::Iterative)?;
        // LMM
        run_spc(true, true, nn, tol, Genie::Iterative)?;
        run_spc(false, true, nn, tol, Genie::Iterative)?;
    }
    Ok(())
}

#[test]
fn test_2d_prob01_spc_map() -> Result<(), StrError> {
    for nn_tol in &[
        (7, 1e-6), //
        (8, 1e-8), //
    ] {
        let (nn, tol) = *nn_tol;
        // SPS
        run_spc_map(true, false, nn, tol, Genie::Iterative)?;
        run_spc_map(false, false, nn, tol, Genie::Iterative)?;
        // LMM
        run_spc_map(true, true, nn, tol, Genie::Iterative)?;
        run_spc_map(false, true, nn, tol, Genie::Iterative)?;
    }
    Ok(())
}

#[cfg(feature = "mumps")]
#[test]
fn test_2d_prob01_spc_mumps() -> Result<(), StrError> {
    for nn_tol in &[
        (7, 1e-6), //
        (8, 1e-8), //
    ] {
        let (nn, tol) = *nn_tol;
        // SPS
        run_spc(true, false, nn, tol, Genie::Mumps)?;
        // LMM
        run_spc(true, true, nn, tol, Genie::Mumps)?;
    }
    Ok(())
}

#[cfg(feature = "mumps")]
#[test]
fn test_2d_prob01_spc_map_mumps() -> Result<(), StrError> {
    for nn_tol in &[
        (7, 1e-6), //
        (8, 1e-8), //
    ] {
        let (nn, tol) = *nn_tol;
        // SPS
        run_spc_map(true, false, nn, tol, Genie::Mumps)?;
        // LMM
        run_spc_map(true, true, nn, tol, Genie::Mumps)?;
    }
    Ok(())
}

fn run_spc(case_a: bool, lmm: bool, nn: usize, tol: f64, genie: Genie) -> Result<(), StrError> {
    // get the problem data
    let (xmin, xmax, ymin, ymax, kx, ky, ebcs, nbcs, source, analytical, ana_flow) = ProblemSamples::d2_problem_01(case_a);

    // allocate the solver
    let (nx, ny) = (nn + 1, nn + 1);
    let mut spc = Spc2d::new(xmin, xmax, ymin, ymax, nx, ny, ebcs, nbcs, kx, ky)?;
    spc.set_solver_options(genie);

    // solve the problem
    let a = if lmm {
        spc.solve_lmm(0.0, &source)?
    } else {
        spc.solve_sps(0.0, &source)?
    };

    // check
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x, y| {
        let err = f64::abs(a[m] - analytical(x, y));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x, y), tol);
    });

    // check flow vectors
    let mut flow_err_max = 0.0;
    let (wwx, wwy) = spc.calculate_flow_vectors(&a)?;
    spc.for_each_coord(|m, x, y| {
        let (ana_wx, ana_wy) = ana_flow(x, y);
        approx_eq(wwx[m], ana_wx, 3.0 * tol);
        approx_eq(wwy[m], ana_wy, 3.0 * tol);
        let err_wx = f64::abs(wwx[m] - ana_wx);
        let err_wy = f64::abs(wwy[m] - ana_wy);
        if err_wx > flow_err_max {
            flow_err_max = err_wx;
        }
        if err_wy > flow_err_max {
            flow_err_max = err_wy;
        }
    });
    println!("N = {:>2}, max(err) = {:>10.5e}, max(flow_err) = {:>10.5e}", nn, err_max, flow_err_max);

    // plot results
    if SAVE_FIGURE {
        let case = if case_a { "a" } else { "b" };
        let fn_a = format!("/tmp/russell_pde/test_2d_prob01_spc_{}_contour.svg", case);
        let fn_b = format!("/tmp/russell_pde/test_2d_prob01_spc_{}_surface.svg", case);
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
        let max_w = wwx.iter().zip(wwy.iter()).map(|(&u, &v)| u.hypot(v)).fold(0.0_f64, f64::max);
        let arrow_scale = if max_w > 0.0 { 0.1 * (xmax - xmin) / max_w } else { 1.0 };
        for m in 0..xx_serial.len() {
            let (wx, wy) = (wwx[m], wwy[m]);
            if wx.hypot(wy) > 1e-12 {
                ax.arrow_data(
                    [xx_serial[m], yy_serial[m]],
                    [xx_serial[m] + wx * arrow_scale, yy_serial[m] + wy * arrow_scale],
                )
                .color(STEEL_BLUE)
                .width(0.8);
            }
        }
        ax.equal_axes(true);

        std::fs::create_dir_all("/tmp/russell_pde").map_err(|_| "failed to create output directory")?;
        ax.save(Path::new(&fn_a), 600.0, 600.0).map_err(|_| "failed to save figure")?;

        let mut fig = Figure::new(600.0, 600.0);
        let ax3d = fig.axes_3d(0, 0);
        ax3d.surface(&xx, &yy, &zz_ana).color(OCHRE).wireframe(true).edge_width(1.8);
        ax3d.surface(&xx, &yy, &zz_num).color(Color::BLACK).wireframe(true).edge_width(0.9);
        ax3d.camera(30.0, 45.0);
        fig.save(Path::new(&fn_b)).map_err(|_| "failed to save figure")?;
    }
    Ok(())
}

fn run_spc_map(case_a: bool, lmm: bool, nn: usize, tol: f64, genie: Genie) -> Result<(), StrError> {
    // get the problem data
    let (xmin, xmax, ymin, ymax, k, _, ebcs, nbcs, source, analytical, ana_flow) = ProblemSamples::d2_problem_01(case_a);

    // transfinite map
    let map = TransfiniteSamples::quadrilateral_2d(&[xmin, ymin], &[xmax, ymin], &[xmax, ymax], &[xmin, ymax]);

    // allocate the solver
    let (nx, ny) = (nn + 1, nn + 1);
    let mut spc = SpcMap2d::new(map, nx, ny, ebcs, nbcs, k)?;
    spc.set_solver_options(genie);

    // solve the problem
    let a = if lmm {
        spc.solve_lmm(0.0, &source)?
    } else {
        spc.solve_sps(0.0, &source)?
    };

    // check
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x, y| {
        let err = f64::abs(a[m] - analytical(x, y));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x, y), tol);
    });

    // check flow vectors
    let mut flow_err_max = 0.0;
    let (wwx, wwy) = spc.calculate_flow_vectors(&a)?;
    spc.for_each_coord(|m, x, y| {
        let (ana_wx, ana_wy) = ana_flow(x, y);
        approx_eq(wwx[m], ana_wx, 3.0 * tol);
        approx_eq(wwy[m], ana_wy, 3.0 * tol);
        let err_wx = f64::abs(wwx[m] - ana_wx);
        let err_wy = f64::abs(wwy[m] - ana_wy);
        if err_wx > flow_err_max {
            flow_err_max = err_wx;
        }
        if err_wy > flow_err_max {
            flow_err_max = err_wy;
        }
    });
    println!("N = {:>2}, max(err) = {:>10.5e}, max(flow_err) = {:>10.5e}", nn, err_max, flow_err_max);
    Ok(())
}
