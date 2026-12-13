use figsvg::Axes;
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    // values
    let xj = Vector::linspace(0.0, 15.0, 101)?;
    let xy = Vector::linspace(0.5, 15.0, 101)?;
    let data = &[
        ("J", &xj, xj.get_mapped(math::bessel_j0)),
        ("J", &xj, xj.get_mapped(math::bessel_j1)),
        ("J", &xj, xj.get_mapped(|x| math::bessel_jn(2, x))),
        ("Y", &xy, xy.get_mapped(math::bessel_y0)),
        ("Y", &xy, xy.get_mapped(math::bessel_y1)),
        ("Y", &xy, xy.get_mapped(|x| math::bessel_yn(2, x))),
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
        if *s == "Y" && n == 2 {
            ax.ylim(-1.0, 0.5);
        }
        ax.grid_labels_legend("$x$", &format!("${}_{}(x)$", s, n));
        let path = format!("{}/math_bessel_functions_{}{}.svg", OUT_DIR, s.to_lowercase(), n);
        ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;
    }
    // combined J0, J1, J2 plot for README
    let mut ax = Axes::new();
    for (k, dat) in data.iter().take(3).enumerate() {
        let (_, x, y) = dat;
        ax.plot(x.as_data(), y.as_data()).label(&format!("J{}", k));
    }
    ax.grid_labels_legend("$x$", "$J_0(x),\\; J_1(x),\\; J_2(x)$");
    let path = format!("{}/math_bessel_functions_1.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;
    Ok(())
}
