use figsvg::{Color, Figure, GRAY_MID, LegendPos, Marker, STEEL_BLUE, TERRACOTTA};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use russell_stat::{DistributionLognormal, DistributionNormal, ProbabilityDistribution, StrError, latin_hypercube, latin_hypercube_unit};
use std::fs;
use std::path::Path;

const OUT_PATH: &str = "/tmp/russell_stat/latin_hypercube_comparison.svg";

fn main() -> Result<(), StrError> {
    let mut rng = StdRng::seed_from_u64(2026);

    // Panel 1: 2D unit-square stratification comparison (N = 20)
    let n_grid = 20usize;
    let lhs_2d = latin_hypercube_unit(&mut rng, n_grid, 2)?;
    let lhs_x: Vec<f64> = (0..n_grid).map(|i| lhs_2d.get(i, 0)).collect();
    let lhs_y: Vec<f64> = (0..n_grid).map(|i| lhs_2d.get(i, 1)).collect();

    let mc_x: Vec<f64> = (0..n_grid).map(|_| rng.random::<f64>()).collect();
    let mc_y: Vec<f64> = (0..n_grid).map(|_| rng.random::<f64>()).collect();

    // Panel 2: Log-log convergence of sample-mean estimation error
    // Engineering quantity: bending capacity M = fy * Zp (independent Lognormal x Normal)
    let dist_fy = DistributionLognormal::new_from_mu_sig(250.0, 25.0)?;
    let dist_zp = DistributionNormal::new(1.2, 0.08)?;
    let true_mean = dist_fy.mean() * dist_zp.mean();
    let marginals: [&dyn ProbabilityDistribution; 2] = [&dist_fy, &dist_zp];

    let sample_sizes = [10usize, 20, 50, 100, 200, 500, 1000];
    let n_trials = 400usize;
    let mut nn_f64 = Vec::with_capacity(sample_sizes.len());
    let mut rmse_mc = Vec::with_capacity(sample_sizes.len());
    let mut rmse_lhs = Vec::with_capacity(sample_sizes.len());

    for &n in &sample_sizes {
        let mut sq_err_mc = 0.0;
        let mut sq_err_lhs = 0.0;

        for _ in 0..n_trials {
            // Crude Monte Carlo
            let mut sum_mc = 0.0;
            for _ in 0..n {
                sum_mc += dist_fy.sample(&mut rng) * dist_zp.sample(&mut rng);
            }
            let err_mc = sum_mc / (n as f64) - true_mean;
            sq_err_mc += err_mc * err_mc;

            // Latin Hypercube Sampling
            let mat = latin_hypercube(&mut rng, n, &marginals)?;
            let mut sum_lhs = 0.0;
            for i in 0..n {
                sum_lhs += mat.get(i, 0) * mat.get(i, 1);
            }
            let err_lhs = sum_lhs / (n as f64) - true_mean;
            sq_err_lhs += err_lhs * err_lhs;
        }

        let rel_mc = (sq_err_mc / (n_trials as f64)).sqrt() / true_mean;
        let rel_lhs = (sq_err_lhs / (n_trials as f64)).sqrt() / true_mean;
        nn_f64.push(n as f64);
        rmse_mc.push(rel_mc);
        rmse_lhs.push(rel_lhs);
        println!(
            "N = {:4}: MC rel RMSE = {:.4e}, LHS rel RMSE = {:.4e} (reduction = {:.2}x)",
            n,
            rel_mc,
            rel_lhs,
            rel_mc / rel_lhs
        );
    }

    // Theoretical O(N^-1/2) reference curve anchored near the Monte Carlo curve
    let exact_var = (dist_fy.variance() + dist_fy.mean().powi(2)) * (dist_zp.variance() + dist_zp.mean().powi(2)) - true_mean * true_mean;
    let rel_std = exact_var.sqrt() / true_mean;
    let ref_mc: Vec<f64> = nn_f64.iter().map(|&n| 1.35 * rel_std / n.sqrt()).collect();

    // Build 2-panel figure
    let mut fig = Figure::new(820.0, 380.0);
    fig.grid(1, 2);

    // Left panel: 2D unit-square stratification
    {
        let ax = fig.axes(0, 0);
        let grid_color = Color::new(0xd8, 0xdc, 0xe2);
        for k in 1..n_grid {
            let pos = (k as f64) / (n_grid as f64);
            ax.vline(pos).color(grid_color).width(0.7);
            ax.hline(pos).color(grid_color).width(0.7);
        }
        ax.scatter(&mc_x, &mc_y)
            .label("Monte Carlo")
            .color(TERRACOTTA)
            .marker(Marker::Cross)
            .marker_size(6.5);
        ax.scatter(&lhs_x, &lhs_y)
            .label("Latin Hypercube")
            .color(STEEL_BLUE)
            .marker(Marker::Circle)
            .marker_size(5.5);
        ax.xlim(0.0, 1.0)
            .ylim(0.0, 1.0)
            .title("2D Unit Square Stratification (N = 20)")
            .xlabel("$u_1$")
            .ylabel("$u_2$")
            .legend(LegendPos::UpperLeft);
    }

    // Right panel: Log-log RMSE convergence
    {
        let ax = fig.axes(0, 1);
        ax.plot(&nn_f64, &ref_mc)
            .label("$O(N^{-1/2})$ reference")
            .color(GRAY_MID)
            .dashed()
            .width(1.4);
        ax.plot(&nn_f64, &rmse_mc)
            .label("Monte Carlo")
            .color(TERRACOTTA)
            .marker(Marker::Square)
            .marker_size(5.5)
            .width(2.2);
        ax.plot(&nn_f64, &rmse_lhs)
            .label("Latin Hypercube")
            .color(STEEL_BLUE)
            .marker(Marker::Circle)
            .marker_size(5.5)
            .width(2.2);
        ax.log_x(true)
            .log_y(true)
            .title("Mean Estimation Error (Normal × Lognormal)")
            .grid_and_labels("$N$ (samples)", "Relative RMSE of mean")
            .legend(LegendPos::LowerLeft);
    }

    if let Some(parent) = Path::new(OUT_PATH).parent() {
        fs::create_dir_all(parent).map_err(|_| "cannot create output directory")?;
    }
    fig.save(Path::new(OUT_PATH)).map_err(|_| "cannot save figure")?;
    println!("Saved {}", OUT_PATH);
    Ok(())
}
