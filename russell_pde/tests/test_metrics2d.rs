use figsvg::{Axes, CRIMSON, Color, FOREST, Figure, GRAY_MID, OCHRE, STEEL_BLUE, Stroke, linspace};
use russell_lab::{Matrix, Vector, approx_eq, vec_approx_eq, vec_inner};
use russell_pde::{FnVec1Param1, Metrics, StrError, Transfinite2d};
use std::path::Path;

const SAVE_FIGURE: bool = false;

fn map_fun(x: &mut Vector, t: f64, xa: &[f64], xb: &[f64], cf: f64) {
    let u = [xb[0] - xa[0], xb[1] - xa[1]];
    let n = f64::sqrt(u[0] * u[0] + u[1] * u[1]);
    let v = [-u[1] / n, u[0] / n];
    for d in 0..2 {
        x[d] = xa[d] + (xb[d] - xa[d]) * ((1.0 + t) / 2.0) + cf * (t * t - 1.0) * v[d];
    }
}

fn deriv1_map_fun(x: &mut Vector, t: f64, xa: &[f64], xb: &[f64], cf: f64) {
    let u = [xb[0] - xa[0], xb[1] - xa[1]];
    let n = f64::sqrt(u[0] * u[0] + u[1] * u[1]);
    let v = [-u[1] / n, u[0] / n];
    for d in 0..2 {
        x[d] = (xb[d] - xa[d]) / 2.0 + cf * 2.0 * t * v[d];
    }
}

fn deriv2_map_fun(x: &mut Vector, _t: f64, xa: &[f64], xb: &[f64], cf: f64) {
    let u = [xb[0] - xa[0], xb[1] - xa[1]];
    let n = f64::sqrt(u[0] * u[0] + u[1] * u[1]);
    let v = [-u[1] / n, u[0] / n];
    for d in 0..2 {
        x[d] = cf * 2.0 * v[d];
    }
}

#[test]
fn test_metrics_2d() -> Result<(), StrError> {
    let a = 1.0 / 3.0;
    let b = -1.0 / 2.0;
    let xx = [[2.0, 1.0], [6.0, 3.0], [5.0, 7.0], [1.0, 4.0]];

    let boundary_functions: Vec<FnVec1Param1> = vec![
        // B0(s) with s ϵ [-1,+1]
        Box::new(move |x, s| {
            map_fun(x, s, &xx[0], &xx[3], a);
        }),
        // B1(s) with s ϵ [-1,+1]
        Box::new(move |x, s| {
            map_fun(x, s, &xx[1], &xx[2], a);
        }),
        // B2(r) with r ϵ [-1,+1]
        Box::new(move |x, r| {
            map_fun(x, r, &xx[0], &xx[1], b);
        }),
        // B3(r) with r ϵ [-1,+1]
        Box::new(move |x, r| {
            map_fun(x, r, &xx[3], &xx[2], b);
        }),
    ];

    let mut x = Vector::new(2);
    boundary_functions[0](&mut x, -1.0);
    assert_eq!(x.as_data(), &xx[0]);
    boundary_functions[0](&mut x, 1.0);
    assert_eq!(x.as_data(), &xx[3]);
    boundary_functions[1](&mut x, -1.0);
    assert_eq!(x.as_data(), &xx[1]);
    boundary_functions[1](&mut x, 1.0);
    assert_eq!(x.as_data(), &xx[2]);
    boundary_functions[2](&mut x, -1.0);
    assert_eq!(x.as_data(), &xx[0]);
    boundary_functions[2](&mut x, 1.0);
    assert_eq!(x.as_data(), &xx[1]);
    boundary_functions[3](&mut x, -1.0);
    assert_eq!(x.as_data(), &xx[3]);
    boundary_functions[3](&mut x, 1.0);
    assert_eq!(x.as_data(), &xx[2]);

    let deriv1_boundary_functions: Vec<FnVec1Param1> = vec![
        // dB0/ds
        Box::new(move |dx_ds, s| {
            deriv1_map_fun(dx_ds, s, &xx[0], &xx[3], a);
        }),
        // dB1/ds
        Box::new(move |dx_ds, s| {
            deriv1_map_fun(dx_ds, s, &xx[1], &xx[2], a);
        }),
        // dB2/dr
        Box::new(move |dx_dr, r| {
            deriv1_map_fun(dx_dr, r, &xx[0], &xx[1], b);
        }),
        // dB3/dr
        Box::new(move |dx_dr, r| {
            deriv1_map_fun(dx_dr, r, &xx[3], &xx[2], b);
        }),
    ];

    let deriv2_boundary_functions: Vec<FnVec1Param1> = vec![
        // d²B0/ds²
        Box::new(move |d2x_ds2, s| {
            deriv2_map_fun(d2x_ds2, s, &xx[0], &xx[3], a);
        }),
        // d²B1/ds²
        Box::new(move |d2x_ds2, s| {
            deriv2_map_fun(d2x_ds2, s, &xx[1], &xx[2], a);
        }),
        // d²B2/dr²
        Box::new(move |d2x_dr2, r| {
            deriv2_map_fun(d2x_dr2, r, &xx[0], &xx[1], b);
        }),
        // d²B3/dr²
        Box::new(move |d2x_dr2, r| {
            deriv2_map_fun(d2x_dr2, r, &xx[3], &xx[2], b);
        }),
    ];

    let mut map = Transfinite2d::new(boundary_functions, deriv1_boundary_functions, Some(deriv2_boundary_functions))?;

    let mut met = Metrics::new(2, false);

    let mut dx_dr = Vector::new(2);
    let mut dx_ds = Vector::new(2);
    let mut d2x_dr2 = Vector::new(2);
    let mut d2x_ds2 = Vector::new(2);
    let mut d2x_drs = Vector::new(2);

    for (r, s) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)] {
        map.point_and_derivs(
            &mut x,
            &mut dx_dr,
            &mut dx_ds,
            Some(&mut d2x_dr2),
            Some(&mut d2x_ds2),
            Some(&mut d2x_drs),
            r,
            s,
        );

        let det_g = met.calculate_2d(&dx_dr, &dx_ds, Some(&d2x_dr2), Some(&d2x_ds2), Some(&d2x_drs))?;

        let (g_cov_0, g_cov_1, g_ctr_0, g_ctr_1, det_g_ref) = mathematica(r, s, &xx, a, b);
        vec_approx_eq(&met.g_cov[0], &g_cov_0, 1e-15);
        vec_approx_eq(&met.g_cov[1], &g_cov_1, 1e-15);
        vec_approx_eq(&met.g_ctr[0], &g_ctr_0, 1e-15);
        vec_approx_eq(&met.g_ctr[1], &g_ctr_1, 1e-15);
        approx_eq(det_g, det_g_ref, 1e-14);
    }

    if SAVE_FIGURE {
        map.point_and_derivs(
            &mut x,
            &mut dx_dr,
            &mut dx_ds,
            Some(&mut d2x_dr2),
            Some(&mut d2x_ds2),
            Some(&mut d2x_drs),
            0.0,
            0.0,
        );

        met.calculate_2d(&dx_dr, &dx_ds, Some(&d2x_dr2), Some(&d2x_ds2), Some(&d2x_drs))?;

        let mut fig = Figure::new(800.0, 800.0);
        fig.grid(2, 2).panel_letters(true).gaps(8.0, 8.0);

        // (a) covariant base vectors at center
        {
            let ax = fig.axes(0, 0);
            draw_lines_2d(ax, &mut map, 11, 0.03);
            draw_cov_vectors_2d(ax, &x, &met, 1.0, false, true);
            ax.range(0.5, 6.5, 0.5, 7.5).equal_axes(true).hide_axes(true);
        }

        // (b) contravariant base vectors at center
        {
            let ax = fig.axes(0, 1);
            draw_lines_2d(ax, &mut map, 11, 0.03);
            draw_ctr_vectors_2d(ax, &x, &met, 2.0, false, true);
            ax.range(0.5, 6.5, 0.5, 7.5).equal_axes(true).hide_axes(true);
        }

        // (c) normalized covariant base vectors across domain
        let rr = linspace(-1.0, 1.0, 6);
        let ss = rr.clone();
        {
            let ax = fig.axes(1, 0);
            draw_lines_2d(ax, &mut map, 11, 0.03);
            for &r in &rr {
                for &s in &ss {
                    map.point_and_derivs(
                        &mut x,
                        &mut dx_dr,
                        &mut dx_ds,
                        Some(&mut d2x_dr2),
                        Some(&mut d2x_ds2),
                        Some(&mut d2x_drs),
                        r,
                        s,
                    );
                    met.calculate_2d(&dx_dr, &dx_ds, Some(&d2x_dr2), Some(&d2x_ds2), Some(&d2x_drs))?;
                    draw_cov_vectors_2d(ax, &x, &met, 0.5, true, false);
                }
            }
            ax.range(0.5, 6.5, 0.5, 7.5).equal_axes(true).hide_axes(true);
        }

        // (d) normalized contravariant base vectors across domain
        {
            let ax = fig.axes(1, 1);
            draw_lines_2d(ax, &mut map, 11, 0.03);
            for &r in &rr {
                for &s in &ss {
                    map.point_and_derivs(
                        &mut x,
                        &mut dx_dr,
                        &mut dx_ds,
                        Some(&mut d2x_dr2),
                        Some(&mut d2x_ds2),
                        Some(&mut d2x_drs),
                        r,
                        s,
                    );
                    met.calculate_2d(&dx_dr, &dx_ds, Some(&d2x_dr2), Some(&d2x_ds2), Some(&d2x_drs))?;
                    draw_ctr_vectors_2d(ax, &x, &met, 0.5, true, false);
                }
            }
            ax.range(0.5, 6.5, 0.5, 7.5).equal_axes(true).hide_axes(true);
        }

        std::fs::create_dir_all("/tmp/russell_pde").map_err(|_| "failed to create output directory")?;
        fig.save(Path::new("/tmp/russell_pde/test_metrics_2d.svg"))
            .map_err(|_| "failed to save figure")?;
    }

    Ok(())
}

/// Calculates the base vectors using Mathematica's expressions
///
/// Returns `(g_cov_0, g_cov_1, g_ctr_0, g_ctr_1, det_g)`
fn mathematica(r: f64, s: f64, xx: &[[f64; 2]; 4], a: f64, b: f64) -> (Vector, Vector, Vector, Vector, f64) {
    let x0 = xx[0][0];
    let y0 = xx[0][1];
    let x1 = xx[1][0];
    let y1 = xx[1][1];
    let x2 = xx[2][0];
    let y2 = xx[2][1];
    let x3 = xx[3][0];
    let y3 = xx[3][1];

    let p30 = x3 - x0;
    let q30 = y3 - y0;
    let p21 = x2 - x1;
    let q21 = y2 - y1;
    let p10 = x1 - x0;
    let q10 = y1 - y0;
    let p23 = x2 - x3;
    let q23 = y2 - y3;

    let d30 = f64::sqrt(f64::powi(p30, 2) + f64::powi(q30, 2));
    let d21 = f64::sqrt(f64::powi(p21, 2) + f64::powi(q21, 2));
    let d10 = f64::sqrt(f64::powi(p10, 2) + f64::powi(q10, 2));
    let d23 = f64::sqrt(f64::powi(p23, 2) + f64::powi(q23, 2));

    let dx_dr_0 = ((4.0 * b * q10 * r * (-1.0 + s)) / d10 - (4.0 * b * q23 * r * (1.0 + s)) / d23
        + (2.0 * a * (-(d30 * q21) + d21 * q30) * (-1.0 + f64::powi(s, 2))) / (d21 * d30)
        + (-1.0 + s) * x0
        + x1
        - s * x1
        + (1.0 + s) * (x2 - x3))
        / 4.0;

    let dx_dr_1 = ((-4.0 * b * p10 * r * (-1.0 + s)) / d10
        + (4.0 * b * p23 * r * (1.0 + s)) / d23
        + (2.0 * a * (d30 * p21 - d21 * p30) * (-1.0 + f64::powi(s, 2))) / (d21 * d30)
        + (-1.0 + s) * y0
        + y1
        - s * y1
        + (1.0 + s) * (y2 - y3))
        / 4.0;

    let dx_ds_0 = ((2.0 * b * (d23 * q10 - d10 * q23) * (-1.0 + f64::powi(r, 2))) / (d10 * d23) + (4.0 * a * q30 * (-1.0 + r) * s) / d30
        - (4.0 * a * q21 * (1.0 + r) * s) / d21
        + (-1.0 + r) * x0
        - x1
        - r * x1
        + x2
        + r * x2
        + x3
        - r * x3)
        / 4.0;

    let dx_ds_1 = ((2.0 * b * (-(d23 * p10) + d10 * p23) * (-1.0 + f64::powi(r, 2))) / (d10 * d23) - (4.0 * a * p30 * (-1.0 + r) * s) / d30
        + (4.0 * a * p21 * (1.0 + r) * s) / d21
        + (-1.0 + r) * y0
        - (1.0 + r) * y1
        + y2
        + r * y2
        + y3
        - r * y3)
        / 4.0;

    let g_cov_0 = Vector::from(&[dx_dr_0, dx_dr_1]);
    let g_cov_1 = Vector::from(&[dx_ds_0, dx_ds_1]);

    let g_mat = Matrix::from(&[
        [vec_inner(&g_cov_0, &g_cov_0), vec_inner(&g_cov_0, &g_cov_1)], // g0.g0, g0.g1
        [vec_inner(&g_cov_1, &g_cov_0), vec_inner(&g_cov_1, &g_cov_1)], // g1.g0, g1.g1
    ]);

    let det_g = g_mat.get(0, 0) * g_mat.get(1, 1) - g_mat.get(0, 1) * g_mat.get(1, 0);

    let jj = f64::sqrt(det_g);

    let g_ctr_0 = Vector::from(&[g_cov_1[1] / jj, -g_cov_1[0] / jj]);

    let g_ctr_1 = Vector::from(&[-g_cov_0[1] / jj, g_cov_0[0] / jj]);

    (g_cov_0, g_cov_1, g_ctr_0, g_ctr_1, det_g)
}

fn draw_cov_vectors_2d(ax: &mut Axes, x: &Vector, met: &Metrics, scale: f64, normalize: bool, with_labels: bool) {
    let txt_scale = 1.1 * scale;

    // covariant base vector in r-direction
    let g0 = if normalize {
        let norm = f64::sqrt(vec_inner(&met.g_cov[0], &met.g_cov[0]));
        Vector::from(&[met.g_cov[0][0] / norm, met.g_cov[0][1] / norm])
    } else {
        met.g_cov[0].clone()
    };
    ax.arrow_data([x[0], x[1]], [x[0] + scale * g0[0], x[1] + scale * g0[1]])
        .color(CRIMSON)
        .width(1.2);

    // covariant base vector in s-direction
    let g1 = if normalize {
        let norm = f64::sqrt(vec_inner(&met.g_cov[1], &met.g_cov[1]));
        Vector::from(&[met.g_cov[1][0] / norm, met.g_cov[1][1] / norm])
    } else {
        met.g_cov[1].clone()
    };
    ax.arrow_data([x[0], x[1]], [x[0] + scale * g1[0], x[1] + scale * g1[1]])
        .color(STEEL_BLUE)
        .width(1.2);

    if with_labels {
        ax.text(x[0] + txt_scale * g0[0], x[1] + txt_scale * g0[1], r"$\bm{g}_1$")
            .font_size(12.0)
            .box_fill(Color::WHITE.fill())
            .box_border(Stroke::none())
            .box_pad(2.0, 1.0);
        ax.text(x[0] + txt_scale * g1[0], x[1] + txt_scale * g1[1], r"$\bm{g}_2$")
            .font_size(12.0)
            .box_fill(Color::WHITE.fill())
            .box_border(Stroke::none())
            .box_pad(2.0, 1.0);
    }
}

fn draw_ctr_vectors_2d(ax: &mut Axes, x: &Vector, met: &Metrics, scale: f64, normalize: bool, with_labels: bool) {
    let txt_scale = 1.2 * scale;

    // contravariant base vector in r-direction
    let g0 = if normalize {
        let norm = f64::sqrt(vec_inner(&met.g_ctr[0], &met.g_ctr[0]));
        Vector::from(&[met.g_ctr[0][0] / norm, met.g_ctr[0][1] / norm])
    } else {
        met.g_ctr[0].clone()
    };
    ax.arrow_data([x[0], x[1]], [x[0] + scale * g0[0], x[1] + scale * g0[1]])
        .color(FOREST)
        .width(1.2);

    // contravariant base vector in s-direction
    let g1 = if normalize {
        let norm = f64::sqrt(vec_inner(&met.g_ctr[1], &met.g_ctr[1]));
        Vector::from(&[met.g_ctr[1][0] / norm, met.g_ctr[1][1] / norm])
    } else {
        met.g_ctr[1].clone()
    };
    ax.arrow_data([x[0], x[1]], [x[0] + scale * g1[0], x[1] + scale * g1[1]])
        .color(OCHRE)
        .width(1.2);

    if with_labels {
        ax.text(x[0] + txt_scale * g0[0], x[1] + txt_scale * g0[1], r"$2\bm{g}^1$")
            .font_size(12.0)
            .box_fill(Color::WHITE.fill())
            .box_border(Stroke::none())
            .box_pad(2.0, 1.0);
        ax.text(x[0] + txt_scale * g1[0], x[1] + txt_scale * g1[1], r"$2\bm{g}^2$")
            .font_size(12.0)
            .box_fill(Color::WHITE.fill())
            .box_border(Stroke::none())
            .box_pad(2.0, 1.0);
    }
}

fn draw_lines_2d(ax: &mut Axes, map: &mut Transfinite2d, np: usize, dot_size: f64) {
    let mut x = Vector::new(2);
    let tt = linspace(-1.0, 1.0, np);
    // lines in r-direction
    for &s in &tt {
        let mut pts = Vec::with_capacity(np);
        for &r in &tt {
            map.point(&mut x, r, s);
            pts.push([x[0], x[1]]);
        }
        ax.polyline_data(&pts).color(GRAY_MID).width(0.7);
    }
    // lines in s-direction
    for &r in &tt {
        let mut pts = Vec::with_capacity(np);
        for &s in &tt {
            map.point(&mut x, r, s);
            pts.push([x[0], x[1]]);
        }
        ax.polyline_data(&pts).color(GRAY_MID).width(0.7);
    }
    // points at corners and center
    for (r, s) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)] {
        map.point(&mut x, r, s);
        ax.circle_data([x[0], x[1]], dot_size).color(GRAY_MID);
    }
}
