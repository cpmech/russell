use figsvg::{Axes, Color, LegendPos, Marker};
use russell_lab::math::PI;
use russell_lab::*;
use std::path::Path;

fn main() -> Result<(), StrError> {
    // function
    let f = |x, _: &mut NoArgs| Ok(1.0 / (1.0 - f64::exp(-2.0 * x) * f64::powi(f64::sin(5.0 * PI * x), 2)) - 1.5);
    let (xa, xb) = (0.0, 1.0);
    let args = &mut 0;

    // adaptive interpolation
    let nn_max = 200;
    let tol = 1e-8;
    let mut interp = InterpChebyshev::new(nn_max, xa, xb)?;
    interp.adapt_function(tol, args, f)?;
    let nn = interp.get_degree();
    println!("N = {}", nn);

    // find all roots in the interval
    let solver = RootFinder::new();
    let roots = Vector::from(&solver.chebyshev(&interp)?);
    let f_at_roots = roots.get_mapped(|x| f(x, args).unwrap());
    println!("roots =\n{}", roots);
    println!("f @ roots =\n{}", vec_fmt_scientific(&f_at_roots, 2));

    // refine/polish the roots
    let mut roots_refined = roots.clone();
    solver.refine(roots_refined.as_mut_data(), xa, xb, args, f)?;
    let f_at_roots_refined = roots_refined.get_mapped(|x| f(x, args).unwrap());
    println!("refined roots =\n{}", roots_refined);
    println!("f @ refined roots =\n{}", vec_fmt_scientific(&f_at_roots_refined, 2));

    // plot the results
    let nstation = 301;
    let xx = Vector::linspace(xa, xb, nstation).unwrap();
    let yy_ana = xx.get_mapped(|x| f(x, args).unwrap());
    let yy_int = xx.get_mapped(|x| interp.eval(x).unwrap());
    let root_y: Vec<f64> = roots.as_data().iter().map(|r| interp.eval(*r).unwrap()).collect();
    let refined_y: Vec<f64> = roots_refined.as_data().iter().map(|r| f(*r, args).unwrap()).collect();
    let green = Color::new(0x00, 0x76, 0x0f);
    let mut ax = Axes::new();
    ax.plot(xx.as_data(), yy_ana.as_data()).label("analytical");
    ax.plot(xx.as_data(), yy_int.as_data())
        .label("interpolated")
        .dashed()
        .marker(Marker::Circle)
        .marker_size(3.0)
        .marker_every(5);
    ax.scatter(roots.as_data(), &root_y)
        .marker(Marker::Circle)
        .marker_hollow(true)
        .color(green);
    ax.scatter(roots_refined.as_data(), &refined_y)
        .marker(Marker::Square)
        .marker_size(10.0)
        .marker_hollow(true)
        .color(green);
    ax.cross(0.0, 0.0)
        .grid_and_labels("$x$", "$f(x)$")
        .legend(LegendPos::OutsideTop)
        .num_col(2);
    std::fs::create_dir_all("/tmp/russell_lab").map_err(|_| "cannot create output directory")?;
    ax.save(Path::new("/tmp/russell_lab/algo_root_finding_chebyshev.svg"), 440.0, 300.0)
        .map_err(|_| "cannot save figure")?;
    Ok(())
}
