use figsvg::{Axes, Marker, RayEndpoint, STEEL_BLUE, TERRACOTTA};
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

// Reference: Mathematica
// data = {{0, 1}, {1, 0}, {3, 2}, {5, 4}};
// lm = LinearModelFit[data, x, x]
// NumberForm[Normal[lm], 50]

fn main() -> Result<(), StrError> {
    // model: c is the y value @ x = 0; m is the slope
    let x = [0.0, 1.0, 3.0, 5.0];
    let y = [1.0, 0.0, 2.0, 4.0];
    let (c, m) = linear_fitting(&x, &y, false)?;
    println!("c = {}, m = {}", c, m);
    approx_eq(c, 0.1864406779661015, 1e-15);
    approx_eq(m, 0.6949152542372882, 1e-15);

    // plot
    let mut ax = Axes::new();
    ax.scatter(&x, &y).label("data").marker(Marker::Circle).color(TERRACOTTA);
    ax.ray(0.0, c, RayEndpoint::Slope(m)).color(STEEL_BLUE);
    ax.grid_and_labels("$x$", "$y$");
    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/algo_linear_fitting_1.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;
    Ok(())
}
