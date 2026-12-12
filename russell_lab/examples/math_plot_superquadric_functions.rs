use figsvg::{Axes, Figure};
use russell_lab::math::{GOLDEN_RATIO, PI};
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;

    // x
    let xa = Vector::linspace(-PI / 2.0, PI / 2.0, 101)?;

    // suq_sin(x)
    let k = 2.0;
    let y_suq_sin = xa.get_mapped(|x| math::suq_sin(x, k));
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_suq_sin.as_data()).width(2.5);
    ax.grid_and_labels("$x$", &format!("$\\mathrm{{SuqSin}}_{}(x)$", k));
    let path = format!("{}/math_plot_functions_suq_sin.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // suq_cos(x)
    let y_suq_cos = xa.get_mapped(|x| math::suq_cos(x, k));
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_suq_cos.as_data()).width(2.5);
    ax.grid_and_labels("$x$", &format!("$\\mathrm{{SuqCos}}_{}(x)$", k));
    let path = format!("{}/math_plot_functions_suq_cos.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // superquadric
    if true {
        let (n_alpha, n_theta) = (61, 61);
        let (alpha_min, alpha_max) = (-PI, PI);
        let (theta_min, theta_max) = (-PI / 2.0, PI / 2.0);
        let (alp, the) = generate2d(alpha_min, alpha_max, theta_min, theta_max, n_alpha, n_theta);
        let mut xx = vec![vec![0.0; n_alpha]; n_theta];
        let mut yy = vec![vec![0.0; n_alpha]; n_theta];
        let mut zz = vec![vec![0.0; n_alpha]; n_theta];
        let mut fig = Figure::new(800.0, 800.0);
        let ax3d = fig.axes_3d(0, 0);
        let colors = &["#E9708E", "#4C689C", "#58B090", "#F39A27", "#976ED7", "#C23B23"];
        for (index, (r, s, t)) in [(0.5, 0.5, 0.5), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (10.0, 10.0, 10.0)].iter().enumerate() {
            let (a, b, c) = (2.0 / r, 2.0 / s, 2.0 / t);
            let dx = (index as f64) * 2.0;
            let dy = dx;
            for i in 0..n_theta {
                for j in 0..n_alpha {
                    xx[i][j] = math::suq_cos(the.get(i, j), a) * math::suq_cos(alp.get(i, j), a) + dx;
                    yy[i][j] = math::suq_cos(the.get(i, j), b) * math::suq_sin(alp.get(i, j), b) + dy;
                    zz[i][j] = math::suq_sin(the.get(i, j), c);
                }
            }
            ax3d.surface(&xx, &yy, &zz).color_str(colors[index]);
        }
        let path = format!("{}/math_plot_functions_superquadric.svg", OUT_DIR);
        fig.save(Path::new(&path)).map_err(|_| "cannot save figure")?;
    }
    Ok(())
}
