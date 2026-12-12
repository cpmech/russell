use figsvg::{Axes, Color, Fill, LegendPos, Marker, STEEL_BLUE, Stroke, TERRACOTTA_TINT};
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    let nn = 8;
    let npoint = nn + 1;
    let y_cg: Vec<_> = (0..npoint).map(|_| 1.0).collect();
    let y_cgl: Vec<_> = (0..npoint).map(|_| 0.0).collect();

    // Chebyshev-Gauss
    let x_cg = math::chebyshev_gauss_points(nn);
    println!("\nChebyshev-Gauss points =\n{:.3?}", x_cg.as_data());

    // Chebyshev-Gauss-Lobatto
    let x_cgl = math::chebyshev_lobatto_points(nn);
    println!("\nChebyshev-Gauss-Lobatto points =\n{:.3?}\n", x_cgl.as_data());

    let mut ax = Axes::new();

    // vertical lines
    let vline_color = Color::new(0x83, 0xc3, 0xa1);
    for x in &x_cgl {
        ax.vline(*x).color(vline_color).dashed();
    }

    ax.scatter(x_cg.as_data(), &y_cg)
        .label("Chebyshev-Gauss")
        .marker(Marker::Circle)
        .marker_hollow(true)
        .color(STEEL_BLUE);

    ax.scatter(x_cgl.as_data(), &y_cgl)
        .label("Chebyshev-Gauss-Lobatto")
        .marker(Marker::Circle)
        .marker_hollow(true);

    // text
    ax.text(-1.0, 4.0, &format!("$N = {}$", nn))
        .boxed()
        .box_fill(Fill::solid(TERRACOTTA_TINT))
        .box_border(Stroke::hairline());

    ax.hide_yticks(true).ylim(-5.0, 5.0).legend(LegendPos::Best);

    // save figure
    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/math_chebyshev_points.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0).map_err(|_| "cannot save figure")?;

    Ok(())
}
