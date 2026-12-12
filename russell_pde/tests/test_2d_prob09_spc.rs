use figsvg::{Color, ColorbarPos, Colormap, Figure, STEEL_BLUE};
use russell_lab::approx_eq;
use russell_pde::{ProblemSamples, SpcMap2d, StrError};
use std::path::Path;

const SAVE_FIGURE: bool = false;

// Figure 7.6 on page 266, Kopriva's book
//  N   Log10(max(err))
// 10        -2
// 15        -3
// 20        -4
// 25        -5
// 30        -6

#[test]
fn test_2d_prob09_spc_map() -> Result<(), StrError> {
    // quarter ring domain
    for nn_tol in &[
        (10, 2.22e-2), //
        (15, 2.62e-3), //
                       // (20, 3.21e-4), //
                       // (25, 3.89e-5), //
                       // (30, 4.64e-6), //
    ] {
        let (nn, tol) = *nn_tol;
        // SPS
        run_spc_map(false, nn, tol)?;
        // LMM
        run_spc_map(true, nn, tol)?;
    }
    Ok(())
}

fn run_spc_map(lmm: bool, nn: usize, tol: f64) -> Result<(), StrError> {
    // get the problem data
    let ra = 0.5;
    let rb = 10.0;
    let v_inf = 0.5;
    let (map, k, ebcs, nbcs, source, analytical) = ProblemSamples::d2_problem_09(ra, rb, v_inf);

    // allocate the solver
    let (nr, ns) = (nn + 1, nn + 1);
    let mut spc = SpcMap2d::new(map, nr, ns, ebcs, nbcs, k)?;

    // solve the problem
    let a = if lmm {
        spc.solve_lmm(0.0, &source)?
    } else {
        spc.solve_sps(0.0, &source)?
    };

    // calculate flow vectors
    let (wwx, wwy) = spc.calculate_flow_vectors(&a)?;

    // check
    let mut err_max = 0.0;
    spc.for_each_coord(|m, x, y| {
        // check ϕ
        let err = f64::abs(a[m] - analytical(x, y));
        if err > err_max {
            err_max = err;
        }
        approx_eq(a[m], analytical(x, y), tol);
        // check w
        if f64::abs(y) < 1e-5 {
            approx_eq(wwy[m], 0.0, 1e-7);
        }
        if f64::abs(x * x + y * y - ra * ra) < 1e-5 {
            let den = f64::sqrt(x * x + y * y);
            let unx = x / den;
            let uny = y / den;
            let w_normal = wwx[m] * unx + wwy[m] * uny;
            approx_eq(w_normal, 0.0, 1e-8);
        }
    });
    println!("N = {} max(err) = {:>10.5e}", nn, err_max);

    // plot the results
    if SAVE_FIGURE {
        let (xx_num, yy_num, tri_num) = spc.get_map().triangulate(nr, ns, true, true);
        let neq = a.dim();
        let mut x_arr = vec![0.0; neq];
        let mut y_arr = vec![0.0; neq];
        let mut zz_num = vec![0.0; xx_num.len()];
        spc.for_each_coord(|m, x, y| {
            approx_eq(x, xx_num[m], 1.0e-15);
            approx_eq(y, yy_num[m], 1.0e-15);
            x_arr[m] = x;
            y_arr[m] = y;
            zz_num[m] = a[m];
        });
        let n_ana = 41;
        let (xx_ana, yy_ana, tri_ana) = spc.get_map().triangulate(n_ana, n_ana, false, false);
        let mut zz = vec![0.0; xx_ana.len()];
        for m in 0..xx_ana.len() {
            zz[m] = analytical(xx_ana[m], yy_ana[m]);
        }
        let tri_ana_arr: Vec<[usize; 3]> = tri_ana.iter().map(|t| [t[0], t[1], t[2]]).collect();
        let tri_num_arr: Vec<[usize; 3]> = tri_num.iter().map(|t| [t[0], t[1], t[2]]).collect();

        let mut fig = Figure::new(800.0, 400.0);
        fig.grid(1, 3).gaps(20.0, 10.0);

        {
            let ax_left = fig.axes_span(0..1, 0..1);
            ax_left
                .contour_tri(&xx_ana, &yy_ana, &zz, &tri_ana_arr)
                .colormap(Colormap::Viridis)
                .colorbar_pos(ColorbarPos::Bottom)
                .colorbar_label(r"$\phi$")
                .lines(true)
                .show_mesh(false);
            ax_left
                .contour_tri(&xx_num, &yy_num, &zz_num, &tri_num_arr)
                .filled(false)
                .lines(true)
                .colorbar(false)
                .show_mesh(false)
                .line_color(Color::new(0x30, 0xff, 0x45))
                .inline_labels(true)
                .label_font_size(10.0);
            ax_left.xlabel("$x$").ylabel("$y$").range(-rb, rb, 0.0, rb).equal_axes(true);
        }

        {
            let ax_right = fig.axes_span(0..1, 1..3);
            let max_w = wwx.iter().zip(wwy.iter()).map(|(&u, &v)| u.hypot(v)).fold(0.0_f64, f64::max);
            let scale_main = if max_w > 0.0 { 0.08 * (2.0 * rb) / max_w } else { 1.0 };
            let scale_zoom = if max_w > 0.0 { 0.12 * 4.0 / max_w } else { 1.0 };
            for m in 0..neq {
                let (wx, wy) = (wwx[m], wwy[m]);
                if wx.hypot(wy) > 1e-12 {
                    ax_right
                        .arrow_data([x_arr[m], y_arr[m]], [x_arr[m] + wx * scale_main, y_arr[m] + wy * scale_main])
                        .color(STEEL_BLUE)
                        .width(0.8);
                }
            }
            {
                let inset = ax_right.inset(0.33, 0.33, 0.66, 0.66);
                let iax = inset.axes_mut();
                for m in 0..neq {
                    let (wx, wy) = (wwx[m], wwy[m]);
                    if wx.hypot(wy) > 1e-12 {
                        iax.arrow_data([x_arr[m], y_arr[m]], [x_arr[m] + wx * scale_zoom, y_arr[m] + wy * scale_zoom])
                            .color(STEEL_BLUE)
                            .width(0.8);
                    }
                }
                iax.range(-2.0, 2.0, 0.0, 2.0).equal_axes(true);
            }
            ax_right.xlabel("$x$").ylabel("$y$").range(-rb, rb, 0.0, rb).equal_axes(true);
        }

        std::fs::create_dir_all("/tmp/russell_pde").map_err(|_| "failed to create output directory")?;
        fig.save(Path::new("/tmp/russell_pde/test_2d_prob09_spc_map.svg"))
            .map_err(|_| "failed to save figure")?;
    }
    Ok(())
}
