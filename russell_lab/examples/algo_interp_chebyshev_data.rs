use figsvg::{Axes, LegendPos, Marker};
use russell_lab::*;
use std::path::Path;

fn main() -> Result<(), StrError> {
    // data
    let (xa, xb) = (0.0, 1.0);
    let dx = xb - xa;
    let uu = Vector::from(&[-7.0, -4.5, 0.5, 3.0]);
    let np = uu.dim(); // number of points
    let nn = np - 1; // degree
    let mut xx_dat = Vector::new(np);
    let zz = InterpChebyshev::points(nn);
    for i in 0..np {
        xx_dat[i] = (xb + xa + dx * zz[i]) / 2.0;
    }

    // interpolant
    let nn_max = 100;
    let tol = 1e-8;
    let mut interp = InterpChebyshev::new(nn_max, xa, xb)?;
    interp.adapt_data(tol, uu.as_data())?;
    let nn = interp.get_degree();

    // plot
    let xx = Vector::linspace(xa, xb, 201).unwrap();
    let yy_int = xx.get_mapped(|x| interp.eval(x).unwrap());
    let mut ax = Axes::new();
    ax.scatter(xx_dat.as_data(), uu.as_data())
        .label("data")
        .marker(Marker::Circle)
        .marker_hollow(true);
    ax.plot(xx.as_data(), yy_int.as_data())
        .label(&format!("interpolated, N={}", nn))
        .marker_every(5);
    ax.cross(0.0, 0.0)
        .grid_and_labels("$x$", "$f(x)$")
        .legend(LegendPos::OutsideTop)
        .num_col(4);
    std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
    ax.save(Path::new("/tmp/russell_lab/algo_interp_chebyshev_data.svg"), 440.0, 300.0)
        .map_err(|_| "cannot save figure")?;
    Ok(())
}
