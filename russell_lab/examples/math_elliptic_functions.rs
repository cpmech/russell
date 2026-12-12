use figsvg::Axes;
use russell_lab::math::{GOLDEN_RATIO, PI};
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;

    // F
    let xx = Vector::linspace(0.0, PI / 2.0, 101)?;
    let yy = xx.get_mapped(|x| math::elliptic_f(x, 0.5).unwrap());
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), yy.as_data()).color_str("#E9708E").width(2.5);
    ax.grid_and_labels("$\\phi$", "$F(\\phi, 1/2)$");
    let path = format!("{}/math_elliptic_functions_f.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // E
    let xx = Vector::linspace(0.0, PI / 2.0, 101)?;
    let yy = xx.get_mapped(|x| math::elliptic_e(x, 0.5).unwrap());
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), yy.as_data()).color_str("#4C689C").width(2.5);
    ax.grid_and_labels("$\\phi$", "$E(\\phi, 1/2)$");
    let path = format!("{}/math_elliptic_functions_e.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    // Π
    let xx = Vector::linspace(0.0, 0.9 * PI / 2.0, 101)?;
    let yy = xx.get_mapped(|x| math::elliptic_pi(1.0, x, 0.5).unwrap());
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), yy.as_data()).color_str("#58B090").width(2.5);
    ax.grid_and_labels("$\\phi$", "$\\Pi(1, \\phi, 1/2)$");
    let path = format!("{}/math_elliptic_functions_pi.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    Ok(())
}
