use figsvg::Axes;
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    // values
    let np = 201;
    let xx = Vector::linspace(-2.0, 3.0, np)?;
    let mut bb = xx.get_mapped(|x| math::beta(0.5, x));
    let mut lb = xx.get_mapped(|x| math::ln_beta(0.5, x));
    let mut gg = xx.get_mapped(math::gamma);
    let mut lg = xx.get_mapped(|x| math::ln_gamma(x).0);

    // replace ±Inf with NaN so non-finite points break the polyline cleanly
    bb.as_mut_data().iter_mut().for_each(|y| {
        if !y.is_finite() {
            *y = f64::NAN;
        }
    });
    lb.as_mut_data().iter_mut().for_each(|y| {
        if !y.is_finite() {
            *y = f64::NAN;
        }
    });
    gg.as_mut_data().iter_mut().for_each(|y| {
        if !y.is_finite() {
            *y = f64::NAN;
        }
    });
    lg.as_mut_data().iter_mut().for_each(|y| {
        if !y.is_finite() {
            *y = f64::NAN;
        }
    });

    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;

    // plot beta
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), bb.as_data()).color_str("#C23B23").width(2.5);
    ax.ylim(-10.0, 10.0).grid_and_labels("$x$", "$B(\\frac{1}{2}, x)$");
    let path = format!("{}/math_beta_gamma_functions_bb.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // plot ln_beta
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), lb.as_data()).color_str("#976ED7").width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{Real}[\\log_e(B(\\frac{1}{2}, x))]$");
    let path = format!("{}/math_beta_gamma_functions_lb.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // plot gamma
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), gg.as_data()).color_str("#579ABE").width(2.5);
    ax.ylim(-20.0, 20.0).grid_and_labels("$x$", "$\\Gamma(x)$");
    let path = format!("{}/math_beta_gamma_functions_gg.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // plot ln_gamma
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), lg.as_data()).color_str("#03C03C").width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{Real}[\\log_e(\\Gamma(x))]$");
    let path = format!("{}/math_beta_gamma_functions_lg.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;
    Ok(())
}
