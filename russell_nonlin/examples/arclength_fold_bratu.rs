//! Example: Pseudo-arclength continuation past the fold of the 1D Bratu problem
//!
//! Solves the nonlinear boundary-value problem
//!
//! ```text
//!   -u''(x) = λ exp(u(x))   on (0, 1),    u(0) = u(1) = 0
//! ```
//!
//! discretized with second-order central finite differences on `N` interior
//! nodes. As `u(0.5)` increases from `0`, the control parameter `λ` rises to
//! the critical fold (turning point) `λ_c ≈ 3.51383` and then decreases along
//! the unstable upper branch. Natural parameter continuation fails at the fold,
//! whereas pseudo-arclength continuation traces both branches smoothly.
//!
//! ```bash
//! cargo run --release --example arclength_fold_bratu
//! ```

use figsvg::{CRIMSON, FOREST, Figure, GRAY_MID, LegendPos, LineStyle, Marker, OCHRE, STEEL_BLUE, TERRACOTTA};
use russell_lab::{StrError, Vector};
use russell_nonlin::{Config, DeltaLambda, IniDir, Method, Output, Solver, Stop, System};
use russell_sparse::Sym;
use std::fs;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_nonlin";

struct BratuHistory {
    lambdas: Vec<f64>,
    profiles: Vec<Vec<f64>>,
}

fn main() -> Result<(), StrError> {
    // 1. Discretize -u'' - λ exp(u) = 0 on N interior points of (0, 1)
    let n = 31; // odd so index mid = n / 2 lies exactly at x = 0.5
    let mid = n / 2;
    let dx = 1.0 / ((n + 1) as f64);
    let inv_dx2 = 1.0 / (dx * dx);
    let nnz = 3 * n - 2;

    let system = System::new(
        n,
        Some(nnz),
        Sym::No,
        move |gg, lambda, u, _args: &mut BratuHistory| {
            for i in 0..n {
                let u_left = if i > 0 { u[i - 1] } else { 0.0 };
                let u_right = if i + 1 < n { u[i + 1] } else { 0.0 };
                gg[i] = (-u_left + 2.0 * u[i] - u_right) * inv_dx2 - lambda * u[i].exp();
            }
            Ok(())
        },
        move |ggu, ggl, lambda, u, _args: &mut BratuHistory| {
            ggu.reset();
            for i in 0..n {
                if i > 0 {
                    ggu.put(i, i - 1, -inv_dx2)?;
                }
                ggu.put(i, i, 2.0 * inv_dx2 - lambda * u[i].exp())?;
                if i + 1 < n {
                    ggu.put(i, i + 1, -inv_dx2)?;
                }
                ggl[i] = -u[i].exp();
            }
            Ok(())
        },
    )?;

    // 2. Configure pseudo-arclength continuation
    let mut config = Config::new();
    config.set_method(Method::Arclength).set_tg_control_tol(0.05).set_n_step_max(200);
    let mut solver = Solver::new(&config, system)?;

    let mut history = BratuHistory {
        lambdas: Vec::new(),
        profiles: Vec::new(),
    };
    let mut out = Output::new();
    out.set_recording(true, &[mid], &[]);
    out.set_callback(|_stats, u, lambda, _h, args: &mut BratuHistory| {
        args.lambdas.push(lambda);
        args.profiles.push(u.as_data().to_vec());
        Ok(false)
    });

    // 3. Trace from (u = 0, λ = 0) past the fold until u(0.5) reaches 3.2
    let mut u = Vector::new(n);
    let mut lambda = 0.0;
    let status = solver.solve(
        &mut history,
        &mut u,
        &mut lambda,
        IniDir::Pos,
        Stop::MaxCompU(mid, 3.2),
        &DeltaLambda::auto(0.15),
        Some(&mut out),
    )?;

    // Locate the turning point (maximum λ) along the recorded branch
    let (fold_idx, &fold_lambda) = history.lambdas.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    let fold_umid = history.profiles[fold_idx][mid];

    println!("1D Bratu continuation status : {:?}", status);
    println!("Fold turning point (N = {:2}) : λ_c = {:.5}, u_c(0.5) = {:.5}", n, fold_lambda, fold_umid);
    println!("Accepted steps               : {}", solver.get_stats().n_accepted);

    // 4. Select four representative states: lower branch, near fold, fold, upper branch
    let pick_closest = |target_umid: f64| -> usize {
        history
            .profiles
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (a[mid] - target_umid).abs().total_cmp(&(b[mid] - target_umid).abs()))
            .unwrap()
            .0
    };
    let idx_low = pick_closest(0.45);
    let idx_up1 = pick_closest(2.15);
    let idx_up2 = history.profiles.len() - 1;
    let chosen = [
        (idx_low, "Lower branch", STEEL_BLUE, LineStyle::Solid),
        (fold_idx, "Fold (limit point)", CRIMSON, LineStyle::Solid),
        (idx_up1, "Upper branch (1)", OCHRE, LineStyle::Dashed),
        (idx_up2, "Upper branch (2)", FOREST, LineStyle::DashDot),
    ];

    // Full spatial grid including Dirichlet boundaries x = 0 and x = 1
    let mut x_grid = Vec::with_capacity(n + 2);
    for i in 0..=n + 1 {
        x_grid.push((i as f64) * dx);
    }
    let full_profile = |idx: usize| -> Vec<f64> {
        let mut p = Vec::with_capacity(n + 2);
        p.push(0.0);
        p.extend_from_slice(&history.profiles[idx]);
        p.push(0.0);
        p
    };

    // Split branch at fold into stable lower and unstable upper segments
    let umid_all: Vec<f64> = history.profiles.iter().map(|p| p[mid]).collect();
    let lam_lower = &history.lambdas[..=fold_idx];
    let umid_lower = &umid_all[..=fold_idx];
    let lam_upper = &history.lambdas[fold_idx..];
    let umid_upper = &umid_all[fold_idx..];

    // 5. Plot two-panel figure (840 x 380)
    let mut fig = Figure::new(840.0, 380.0);
    fig.grid(1, 2).gaps(14.0, 14.0);

    // Left panel: bifurcation diagram u(0.5) vs λ
    {
        let ax = fig.axes(0, 0);
        ax.plot(&[fold_lambda, fold_lambda], &[0.0, 3.4])
            .color(GRAY_MID)
            .style(LineStyle::Dotted)
            .width(1.1);
        ax.plot(lam_lower, umid_lower).color(STEEL_BLUE).width(2.4).label("Lower branch (stable)");
        ax.plot(lam_upper, umid_upper)
            .color(TERRACOTTA)
            .style(LineStyle::Dashed)
            .width(2.4)
            .label("Upper branch (unstable)");
        ax.scatter(&[fold_lambda], &[fold_umid])
            .color(CRIMSON)
            .marker(Marker::Diamond)
            .marker_size(6.5)
            .label(&format!("Fold ($\\lambda_c \\approx {:.3}$)", fold_lambda));
        for &(idx, _lbl, color, _style) in &chosen {
            if idx != fold_idx {
                ax.scatter(&[history.lambdas[idx]], &[umid_all[idx]])
                    .color(color)
                    .marker(Marker::Circle)
                    .marker_size(5.0);
            }
        }
        ax.title("Bifurcation diagram (1D Bratu)")
            .grid_and_labels(r"Parameter $\lambda$", r"Midpoint $u(0.5)$")
            .range(0.0, 3.9, 0.0, 3.5)
            .legend(LegendPos::CenterLeft);
    }

    // Right panel: spatial solution profiles u(x)
    {
        let ax = fig.axes(0, 1);
        for &(idx, lbl, color, style) in &chosen {
            let prof = full_profile(idx);
            let tag = format!("{} ($\\lambda = {:.2}$)", lbl, history.lambdas[idx]);
            ax.plot(&x_grid, &prof).color(color).style(style).width(2.2).label(&tag);
        }
        ax.title("Solution profiles along both branches")
            .grid_and_labels("$x$", "$u(x)$")
            .range(0.0, 1.0, 0.0, 4.6)
            .legend(LegendPos::UpperLeft);
    }

    fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/arclength_fold_bratu.svg", OUT_DIR);
    fig.save(Path::new(&path)).map_err(|_| "cannot save figure")?;
    println!("Saved figure to {}", path);
    Ok(())
}
