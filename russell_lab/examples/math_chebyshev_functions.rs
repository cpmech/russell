use figsvg::{Axes, LegendPos};
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    // generate curves
    let np = 201;
    let xx = Vector::linspace(-1.0, 1.0, np)?;
    let mut ax_yy = Axes::new();
    let mut ax_gg = Axes::new();
    let mut ax_hh = Axes::new();
    for n in 0..5 {
        let yy = xx.get_mapped(|x| math::chebyshev_tn(n, x));
        let gg = xx.get_mapped(|x| math::chebyshev_tn_deriv1(n, x));
        let hh = xx.get_mapped(|x| math::chebyshev_tn_deriv2(n, x));
        ax_yy.plot(xx.as_data(), yy.as_data()).label(&format!("$T_{}$", n));
        ax_gg.plot(xx.as_data(), gg.as_data()).label(&format!("$\\frac{{dT_{}}}{{dx}}$", n));
        ax_hh.plot(xx.as_data(), hh.as_data()).label(&format!("$\\frac{{d^2T_{}}}{{dx^2}}$", n));
    }

    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;

    // save Tn figure
    ax_yy.grid_and_labels("$x$", "$T_n(x)$").legend(LegendPos::OutsideTop).num_col(5);
    let path = format!("{}/math_chebyshev_functions_tn.svg", OUT_DIR);
    ax_yy
        .save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0)
        .map_err(|_| "cannot save figure")?;

    // save dTn/dx figure
    ax_gg
        .grid_and_labels("$x$", "$\\frac{dT_n(x)}{dx}$")
        .legend(LegendPos::OutsideTop)
        .num_col(5);
    let path = format!("{}/math_chebyshev_functions_dtn.svg", OUT_DIR);
    ax_gg
        .save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0)
        .map_err(|_| "cannot save figure")?;

    // save d2Tn/dx2 figure
    ax_hh
        .grid_and_labels("$x$", "$\\frac{d^2T_n(x)}{dx^2}$")
        .legend(LegendPos::OutsideTop)
        .num_col(5);
    let path = format!("{}/math_chebyshev_functions_d2tn.svg", OUT_DIR);
    ax_hh
        .save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0)
        .map_err(|_| "cannot save figure")?;
    Ok(())
}
