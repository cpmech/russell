//! Example: 2D steady-state heat conduction on a curved quarter-ring
//!
//! Uses `SpcMap2d` (Chebyshev-Gauss-Lobatto spectral collocation with
//! transfinite mapping) to solve Laplace's equation on a quarter-annulus
//! `r ∈ [r0, r1]`, `θ ∈ [0, π/2]`:
//!
//! ```text
//!   -k ∇²T = 0                             in Ω
//!   T(r0, θ) = 100 + 20 cos(2θ)            (hot inner wall, Xmin)
//!   T(r1, θ) = 20                          (cold outer wall, Xmax)
//!   ∂T/∂n    = 0                           (insulated edges, θ = 0 and π/2)
//! ```
//!
//! The exact analytical solution in polar coordinates is:
//!
//! ```text
//!   T(r, θ) = 100 - 80 ln(r / r0) / ln(r1 / r0)
//!           + 20 [(r/r1)^(-2) - (r/r1)^2] / [(r0/r1)^(-2) - (r0/r1)^2] cos(2θ)
//! ```
//!
//! ```bash
//! cargo run --release --example heat_ring_spc_map
//! ```

use figsvg::{CRIMSON, Color, Colormap, Figure, STEEL_BLUE, linspace};
use russell_lab::{Vector, approx_eq};
use russell_pde::{EssentialBcs2d, NaturalBcs2d, Side, SpcMap2d, StrError, TransfiniteSamples};
use std::fs;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_pde";

fn main() -> Result<(), StrError> {
    // 1. Geometry: quarter-ring with inner radius r0 = 1 and outer radius r1 = 2
    let r0 = 1.0;
    let r1 = 2.0;
    let nn = 16;
    let (nr, ns) = (nn + 1, nn + 1);
    let map = TransfiniteSamples::quarter_ring_2d(r0, r1);

    // 2. Analytical temperature field T(x, y)
    let ln_ratio = (r1 / r0).ln();
    let denom2 = (r0 / r1).powi(-2) - (r0 / r1).powi(2);
    let analytical = move |x: f64, y: f64| -> f64 {
        let r = x.hypot(y);
        let theta = y.atan2(x);
        let t0 = 100.0 - 80.0 * (r / r0).ln() / ln_ratio;
        let ratio = r / r1;
        let t2 = 20.0 * (ratio.powi(-2) - ratio.powi(2)) / denom2 * (2.0 * theta).cos();
        t0 + t2
    };

    // 3. Boundary conditions:
    //    Xmin (inner arc):  T = 100 + 20 cos(2θ)
    //    Xmax (outer arc):  T = 20
    //    Ymin, Ymax (symmetry edges): zero flux (default natural BC)
    let mut ebcs = EssentialBcs2d::new();
    ebcs.set(Side::Xmin, move |x, y| {
        let theta = y.atan2(x);
        100.0 + 20.0 * (2.0 * theta).cos()
    });
    ebcs.set(Side::Xmax, |_, _| 20.0);
    let mut nbcs = NaturalBcs2d::new();
    nbcs.set(Side::Ymin, |_, _| 0.0);
    nbcs.set(Side::Ymax, |_, _| 0.0);

    // 4. Solve -k ∇²T = 0 with spectral collocation
    let k = 1.0;
    let mut spc = SpcMap2d::new(map, nr, ns, ebcs, nbcs, k)?;
    let temp = spc.solve_sps(0.0, |_, _| 0.0)?;

    // 5. Verify spectral accuracy against the exact polar solution
    let mut max_err = 0.0_f64;
    spc.for_each_coord(|m, x, y| {
        let err = (temp[m] - analytical(x, y)).abs();
        max_err = max_err.max(err);
        approx_eq(temp[m], analytical(x, y), 1e-10);
    });
    println!("Quarter-ring heat conduction (N = {}): max |T_num - T_exact| = {:.3e}", nn, max_err);

    // 6. Build two-panel figure (860 x 400): spectral grid + temperature contours
    let mut fig = Figure::new(860.0, 400.0);
    fig.grid(1, 2).gaps(16.0, 14.0);

    // Left panel: mapped Chebyshev-Gauss-Lobatto grid lines & collocation nodes
    {
        let ax = fig.axes(0, 0);
        let mut p = Vector::new(2);
        let smooth = linspace(-1.0, 1.0, 61);

        // Gauss-Lobatto nodes in reference coordinates [-1, 1]
        let lobatto: Vec<f64> = (0..=nn).map(|i| -(std::f64::consts::PI * (i as f64) / (nn as f64)).cos()).collect();

        // Radial and circumferential grid curves
        for &s in &lobatto {
            let mut pts = Vec::with_capacity(smooth.len());
            for &r in &smooth {
                spc.get_map().point(&mut p, r, s);
                pts.push([p[0], p[1]]);
            }
            ax.polyline_data(&pts).color(STEEL_BLUE).width(0.8);
        }
        for &r in &lobatto {
            let mut pts = Vec::with_capacity(smooth.len());
            for &s in &smooth {
                spc.get_map().point(&mut p, r, s);
                pts.push([p[0], p[1]]);
            }
            ax.polyline_data(&pts).color(STEEL_BLUE).width(0.8);
        }

        // Highlight inner hot arc (red) and outer cold arc (dark gray)
        let mut inner_arc = Vec::with_capacity(smooth.len());
        let mut outer_arc = Vec::with_capacity(smooth.len());
        for &s in &smooth {
            spc.get_map().point(&mut p, -1.0, s);
            inner_arc.push([p[0], p[1]]);
            spc.get_map().point(&mut p, 1.0, s);
            outer_arc.push([p[0], p[1]]);
        }
        ax.polyline_data(&inner_arc).color(CRIMSON).width(2.4);
        ax.polyline_data(&outer_arc).color(Color::new(0x1f, 0x3a, 0x5f)).width(2.4);

        ax.title(&format!("Curvilinear spectral grid ($N = {}$)", nn))
            .grid_and_labels("$x$", "$y$")
            .range(-0.1, 2.15, -0.1, 2.15)
            .equal_axes(true);
    }

    // Right panel: filled temperature contours with isotherm lines
    {
        let (xx_num, yy_num, tri_num) = spc.get_map().triangulate(nr, ns, true, true);
        let mut zz_num = vec![0.0; xx_num.len()];
        spc.for_each_coord(|m, _, _| {
            zz_num[m] = temp[m];
        });
        let tri_arr: Vec<[usize; 3]> = tri_num.iter().map(|t| [t[0], t[1], t[2]]).collect();

        let ax = fig.axes(0, 1);
        ax.contour_tri(&xx_num, &yy_num, &zz_num, &tri_arr)
            .num_levels(15)
            .colormap(Colormap::Inferno)
            .colorbar(true)
            .lines(true)
            .show_mesh(false);
        ax.title(&format!("Temperature $T(x, y)$ (max err = {:.1e})", max_err))
            .xlabel("$x$")
            .ylabel("$y$")
            .range(-0.1, 2.15, -0.1, 2.15)
            .equal_axes(true);
    }

    fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/heat_ring_spc_map.svg", OUT_DIR);
    fig.save(Path::new(&path)).map_err(|_| "cannot save figure")?;
    println!("Saved figure to {}", path);
    Ok(())
}
