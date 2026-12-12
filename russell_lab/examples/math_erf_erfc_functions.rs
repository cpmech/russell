use figsvg::Axes;
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    // values
    let np = 201;
    let xa = Vector::linspace(-5.0, 5.0, np)?;
    let xb = Vector::linspace(-1.0, 1.0, np)?;
    let xc = Vector::linspace(0.0, 2.0, np)?;
    let y_erf = xa.get_mapped(math::erf);
    let y_erfc = xa.get_mapped(math::erfc);
    let mut y_erf_inv = xb.get_mapped(math::erf_inv);
    let mut y_erfc_inv = xc.get_mapped(math::erfc_inv);

    // replace ±Inf with NaN so non-finite points break the polyline cleanly
    y_erf_inv.as_mut_data().iter_mut().for_each(|y| {
        if !y.is_finite() {
            *y = f64::NAN;
        }
    });
    y_erfc_inv.as_mut_data().iter_mut().for_each(|y| {
        if !y.is_finite() {
            *y = f64::NAN;
        }
    });

    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;

    // plot erf
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_erf.as_data()).color_str("#C23B23").width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{erf}(x)$");
    let path = format!("{}/math_erf_erfc_functions_erf.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // plot erfc
    let mut ax = Axes::new();
    ax.plot(xa.as_data(), y_erfc.as_data()).color_str("#579ABE").width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{erfc}(x)$");
    let path = format!("{}/math_erf_erfc_functions_erfc.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // plot erf_inv
    let mut ax = Axes::new();
    ax.plot(xb.as_data(), y_erf_inv.as_data()).color_str("#976ED7").width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{erf}^{-1}(x)$");
    let path = format!("{}/math_erf_erfc_functions_erf_inv.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // plot erfc_inv
    let mut ax = Axes::new();
    ax.plot(xc.as_data(), y_erfc_inv.as_data()).color_str("#03C03C").width(2.5);
    ax.grid_and_labels("$x$", "$\\mathrm{erfc}^{-1}(x)$");
    let path = format!("{}/math_erf_erfc_functions_erfc_inv.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;
    Ok(())
}
