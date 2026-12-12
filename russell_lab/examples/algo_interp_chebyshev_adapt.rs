use figsvg::{Axes, LegendPos, Marker};
use russell_lab::*;
use std::path::Path;

fn main() -> Result<(), StrError> {
    // function
    let f = |x, _: &mut NoArgs| Ok(1.0 / (1.0 + 16.0 * x * x));
    let (xa, xb) = (-1.0, 1.0);

    // interpolant
    let nn_max = 200;
    let tol = 1e-8;
    let args = &mut 0;
    let mut interp = InterpChebyshev::new(nn_max, xa, xb)?;
    interp.adapt_function(tol, args, f)?;
    println!("N = {}", interp.get_degree());

    // plot
    let xx = Vector::linspace(xa, xb, 101).unwrap();
    let y_original = xx.get_mapped(|x| f(x, args).unwrap());
    let y_approx = xx.get_mapped(|x| interp.eval(x).unwrap());
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), y_original.as_data()).label("exact").width(2.0);
    ax.plot(xx.as_data(), y_approx.as_data())
        .label("interpolated")
        .dashed()
        .marker(Marker::Circle)
        .marker_size(3.0)
        .marker_every(2);
    ax.title(&format!("N = {}", interp.get_degree()))
        .grid_and_labels("$x$", "$f(x)$")
        .legend(LegendPos::Best);
    let path = "/tmp/russell_lab/algo_interp_chebyshev_adapt.svg";
    std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
    ax.save(Path::new(path), 440.0, 300.0).map_err(|_| "cannot save figure")?;
    Ok(())
}
