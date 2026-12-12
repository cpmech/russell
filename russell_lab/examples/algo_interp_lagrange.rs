use figsvg::{Axes, LegendPos, Marker};
use russell_lab::*;
use std::path::Path;

fn main() -> Result<(), StrError> {
    // function
    let f = |x| 1.0 / (1.0 + 16.0 * x * x);

    // interpolant
    let degree = 10;
    let npoint = degree + 1;
    let interp = InterpLagrange::new(degree, None).unwrap();

    // compute data points
    let mut uu = Vector::new(npoint);
    for (i, x) in interp.get_points().into_iter().enumerate() {
        uu[i] = f(*x);
    }

    // plot
    let xx = Vector::linspace(-1.0, 1.0, 101).unwrap();
    let y_original = xx.get_mapped(f);
    let y_approx = xx.get_mapped(|x| interp.eval(x, &uu).unwrap());
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), y_original.as_data()).label("exact").width(2.0);
    ax.plot(xx.as_data(), y_approx.as_data())
        .label("interpolated")
        .dashed()
        .marker(Marker::Circle)
        .marker_size(3.0);
    let grid = format!("{:?}", interp.get_grid_type());
    ax.title(&format!("N = {}; {}", degree, grid))
        .grid_and_labels("$x$", "$f(x)$")
        .legend(LegendPos::Best);
    let path = "/tmp/russell_lab/algo_interp_lagrange.svg";
    std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
    ax.save(Path::new(path), 440.0, 300.0).map_err(|_| "cannot save figure")?;

    Ok(())
}
