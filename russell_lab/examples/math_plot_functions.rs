use figsvg::{Axes, Fill, Marker, Stroke, TERRACOTTA_TINT};
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;

    // x
    let xa = Vector::linspace(-1.0, 1.0, 101)?;
    let xb = Vector::linspace(0.0, 3.0, 3 * 40 + 1)?;
    let xc = Vector::linspace(-4.0, 4.0, 202)?;

    // sign(x)
    let y_sign = xa.get_mapped(math::sign);
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_sign.as_data()).marker(Marker::Circle);
    ax.grid_and_labels("$x$", "$\\mathrm{sign}(x)$");
    let path = format!("{}/math_plot_functions_sign.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // ramp(x)
    let y_ramp = xa.get_mapped(math::ramp);
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_ramp.as_data()).width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{ramp}(x)$");
    let path = format!("{}/math_plot_functions_ramp.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // heaviside(x)
    let y_heaviside = xa.get_mapped(math::heaviside);
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_heaviside.as_data()).marker(Marker::Circle);
    ax.grid_and_labels("$x$", "$\\mathrm{heaviside}(x)$");
    let path = format!("{}/math_plot_functions_heaviside.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // boxcar(x)
    let (a, b) = (1.0, 2.0);
    let y_boxcar = xb.get_mapped(|x| math::boxcar(x, a, b));
    let mut ax = Axes::new();
    ax.plot(xb.as_data(), y_boxcar.as_data()).marker(Marker::Circle);
    ax.grid_and_labels("$x$", &format!("$\\mathrm{{boxcar}}_{{({},{})}}(x)$", a, b));
    let path = format!("{}/math_plot_functions_boxcar.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // logistic(x)
    let y_logistic = xc.get_mapped(math::logistic);
    let mut ax = Axes::new();
    ax.plot(xc.as_data(), y_logistic.as_data()).width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{logistic}(x)$");
    let path = format!("{}/math_plot_functions_logistic.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // logistic_deriv1(x)
    let y_logistic_deriv1 = xc.get_mapped(math::logistic_deriv1);
    let mut ax = Axes::new();
    ax.plot(xc.as_data(), y_logistic_deriv1.as_data()).width(2.5);
    ax.grid_and_labels("$x$", "$\\frac{d\\mathrm{logistic}(x)}{dx}$");
    let path = format!("{}/math_plot_functions_logistic_deriv1.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // smooth_ramp(x)
    let beta = 10.0;
    let y_smooth_ramp = xa.get_mapped(|x| math::smooth_ramp(x, beta));
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_smooth_ramp.as_data()).width(2.5);
    ax.text(-1.0, 0.85, &format!("$\\beta = {}$", beta))
        .boxed()
        .box_fill(Fill::solid(TERRACOTTA_TINT))
        .box_border(Stroke::hairline());
    ax.grid_and_labels("$x$", "$\\mathrm{SmoothRamp}(x)$");
    let path = format!("{}/math_plot_functions_smooth_ramp.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // smooth_ramp_deriv1(x)
    let beta = 10.0;
    let y_smooth_ramp_deriv1 = xa.get_mapped(|x| math::smooth_ramp_deriv1(x, beta));
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_smooth_ramp_deriv1.as_data()).width(2.5);
    ax.text(-1.0, 0.85, &format!("$\\beta = {}$", beta))
        .boxed()
        .box_fill(Fill::solid(TERRACOTTA_TINT))
        .box_border(Stroke::hairline());
    ax.grid_and_labels("$x$", "$\\frac{d\\mathrm{SmoothRamp}(x)}{dx}$");
    let path = format!("{}/math_plot_functions_smooth_ramp_deriv1.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // smooth_ramp_deriv2(x)
    let beta = 10.0;
    let y_smooth_ramp_deriv2 = xa.get_mapped(|x| math::smooth_ramp_deriv2(x, beta));
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_smooth_ramp_deriv2.as_data()).width(2.5);
    ax.text(-1.0, 0.85, &format!("$\\beta = {}$", beta))
        .boxed()
        .box_fill(Fill::solid(TERRACOTTA_TINT))
        .box_border(Stroke::hairline());
    ax.grid_and_labels("$x$", "$\\frac{d^2\\mathrm{SmoothRamp}(x)}{dx^2}$");
    let path = format!("{}/math_plot_functions_smooth_ramp_deriv2.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    Ok(())
}
