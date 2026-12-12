use figsvg::Axes;
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    // values
    let xi = Vector::linspace(-3.0, 3.0, 101)?;
    let xk = Vector::linspace(0.5, 3.0, 101)?;
    let data = &[
        ("I", &xi, xi.get_mapped(math::bessel_i0)),
        ("I", &xi, xi.get_mapped(math::bessel_i1)),
        ("I", &xi, xi.get_mapped(|x| math::bessel_in(2, x))),
        ("K", &xk, xk.get_mapped(math::bessel_k0)),
        ("K", &xk, xk.get_mapped(math::bessel_k1)),
        ("K", &xk, xk.get_mapped(|x| math::bessel_kn(2, x))),
    ];
    // plots
    let colors = &["#E9708E", "#4C689C", "#58B090", "#F39A27", "#976ED7", "#C23B23"];
    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    for (k, dat) in data.iter().enumerate() {
        let (s, x, y) = dat;
        let n = k % 3;
        let mut ax = Axes::new();
        ax.plot(x.as_data(), y.as_data())
            .label(&format!("{}{}", s, n))
            .color_str(colors[k])
            .width(2.5);
        ax.grid_labels_legend("$x$", &format!("${}_{}(x)$", s, n));
        let path = format!("{}/math_bessel_mod_functions_{}{}.svg", OUT_DIR, s.to_lowercase(), n);
        ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;
    }
    Ok(())
}
