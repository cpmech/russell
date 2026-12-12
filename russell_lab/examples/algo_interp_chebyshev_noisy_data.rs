use figsvg::{Axes, LegendPos, Marker};
use russell_lab::*;
use std::path::Path;

fn main() -> Result<(), StrError> {
    // generate data with noise
    let generator = |x: f64| f64::cos(16.0 * (x + 0.2)) * (1.0 + x) * f64::exp(x * x) / (1.0 + 9.0 * x * x);
    let (xa, xb) = (-1.0, 1.0);
    let dx = xb - xa;
    let nn_fit = 30;
    let np_fit = nn_fit + 1;
    let zz = InterpChebyshev::points(nn_fit);
    let mut xx_dat = Vector::new(np_fit);
    let mut uu = Vector::new(np_fit);
    let dy = 0.1;
    for i in 0..np_fit {
        let x = (xb + xa + dx * zz[i]) / 2.0;
        let noise = if i % 2 == 0 { dy } else { -dy };
        xx_dat[i] = x;
        uu[i] = generator(x) + noise;
    }

    // interpolant
    let nn_max = 100;
    let tol = 1e-8;
    let mut interp = InterpChebyshev::new(nn_max, xa, xb)?;
    interp.adapt_data(tol, uu.as_data())?;
    let nn = interp.get_degree();

    // plot
    let xx = Vector::linspace(xa, xb, 201).unwrap();
    let yy_ana = xx.get_mapped(generator);
    let yy_int = xx.get_mapped(|x| interp.eval(x).unwrap());
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), yy_ana.as_data()).label("generator");
    ax.plot(xx.as_data(), yy_int.as_data())
        .label(&format!("interpolated, N={}", nn))
        .dotted()
        .marker(Marker::Circle)
        .marker_size(3.0)
        .marker_every(5);
    ax.scatter(xx_dat.as_data(), uu.as_data()).label("noisy data").marker(Marker::Plus);
    ax.cross(0.0, 0.0)
        .grid_and_labels("$x$", "$f(x)$")
        .legend(LegendPos::OutsideTop)
        .num_col(4);
    std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
    ax.save(Path::new("/tmp/russell_lab/algo_interp_chebyshev_noisy_data.svg"), 440.0, 300.0)
        .map_err(|_| "cannot save figure")?;
    Ok(())
}
