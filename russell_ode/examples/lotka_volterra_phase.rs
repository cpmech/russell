//! Example: Lotka-Volterra predator-prey dynamics and phase portrait
//!
//! Solves the nonlinear predator-prey system
//!
//! ```text
//!   y0' =  α y0 - β y0 y1      (prey)
//!   y1' =  δ y0 y1 - γ y1      (predator)
//! ```
//!
//! with Dormand-Prince 8(5,3) (`Method::DoPri8`) and dense output, verifying
//! conservation of the Hamiltonian first integral
//!
//! ```text
//!   H(y0, y1) = δ y0 - γ ln(y0) + β y1 - α ln(y1)
//! ```
//!
//! along four nested periodic orbits around the nontrivial equilibrium
//! `(γ/δ, α/β)`.
//!
//! ```bash
//! cargo run --release --example lotka_volterra_phase
//! ```

use figsvg::{CRIMSON, FOREST, Figure, LegendPos, LineStyle, Marker, OCHRE, STEEL_BLUE, TERRACOTTA};
use russell_lab::{StrError, Vector};
use russell_ode::prelude::*;
use std::fs;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_ode";

fn main() -> Result<(), StrError> {
    // Model parameters: equilibrium at (y0*, y1*) = (γ/δ, α/β) = (4/3, 3/2)
    let alpha = 1.5;
    let beta = 1.0;
    let delta = 0.75;
    let gamma = 1.0;
    let eq_x = gamma / delta;
    let eq_y = alpha / beta;

    let invariant = |y0: f64, y1: f64| delta * y0 - gamma * y0.ln() + beta * y1 - alpha * y1.ln();

    // Four initial conditions spanning small to large nonlinear oscillations
    let cases = [
        ([1.8, 1.5], "Orbit 1: (1.8, 1.5)", STEEL_BLUE, LineStyle::Solid),
        ([2.4, 1.5], "Orbit 2: (2.4, 1.5)", FOREST, LineStyle::Solid),
        ([3.2, 1.5], "Orbit 3: (3.2, 1.5)", OCHRE, LineStyle::Dashed),
        ([4.2, 1.5], "Orbit 4: (4.2, 1.5)", CRIMSON, LineStyle::DashDot),
    ];

    let mut orbits: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::with_capacity(cases.len());

    for &(init, label, _, _) in &cases {
        let system = System::new(2, move |f, _x, y, _args: &mut NoArgs| {
            f[0] = alpha * y[0] - beta * y[0] * y[1];
            f[1] = delta * y[0] * y[1] - gamma * y[1];
            Ok(())
        });

        let mut params = Params::new(Method::DoPri8);
        params.set_tolerances(1e-11, 1e-11, None)?;
        let mut solver = OdeSolver::new(params, system)?;

        let mut out = Output::new();
        out.set_dense_h_out(0.05)?.set_dense_recording(&[0, 1]);

        let mut y = Vector::from(&init);
        let mut args = 0;
        solver.solve(&mut y, 0.0, 20.0, None, &mut args, Some(&mut out))?;

        // Check conservation of the Hamiltonian first integral H(y0, y1)
        let h0 = invariant(init[0], init[1]);
        let max_drift = out
            .dense_y(0)
            .iter()
            .zip(out.dense_y(1).iter())
            .map(|(&u, &v)| (invariant(u, v) - h0).abs())
            .fold(0.0_f64, f64::max);
        println!("{} | max |ΔH| = {:.3e} | steps = {}", label, max_drift, solver.stats().n_accepted);
        assert!(max_drift < 1e-8);

        orbits.push((out.dense_x().to_vec(), out.dense_y(0).to_vec(), out.dense_y(1).to_vec()));
    }

    // Plot two-panel figure (840 x 380)
    let mut fig = Figure::new(840.0, 380.0);
    fig.grid(1, 2).gaps(14.0, 14.0);

    // Left panel: time series for Orbit 3 (distinct nonlinear peaks)
    {
        let (ref t, ref prey, ref pred) = orbits[2];
        let ax = fig.axes(0, 0);
        ax.plot(t, prey).color(STEEL_BLUE).width(2.2).label("Prey $y_0(t)$");
        ax.plot(t, pred)
            .color(TERRACOTTA)
            .style(LineStyle::Dashed)
            .width(2.2)
            .label("Predator $y_1(t)$");
        ax.title("Time series (Orbit 3, DoPri8 dense output)")
            .grid_and_labels("Time $t$", "Population")
            .range(0.0, 20.0, 0.0, 4.3)
            .legend(LegendPos::UpperRight);
    }

    // Right panel: phase portrait with nested periodic orbits
    {
        let ax = fig.axes(0, 1);
        for (k, &(_, label, color, style)) in cases.iter().enumerate() {
            let (_, ref prey, ref pred) = orbits[k];
            ax.plot(prey, pred).color(color).style(style).width(2.0).label(label);
        }
        ax.scatter(&[eq_x], &[eq_y])
            .color(CRIMSON)
            .marker(Marker::Star)
            .marker_size(7.0)
            .label("Equilibrium");
        ax.title("Phase portrait (conserved orbits)")
            .grid_and_labels("Prey $y_0$", "Predator $y_1$")
            .range(0.0, 5.2, 0.0, 5.2)
            .legend(LegendPos::UpperRight);
    }

    fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/lotka_volterra_phase.svg", OUT_DIR);
    fig.save(Path::new(&path)).map_err(|_| "cannot save figure")?;
    println!("Saved figure to {}", path);
    Ok(())
}
