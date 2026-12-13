//! Demonstrates warm-starting (`solve_warm`) and multi-RHS (`solve_many`) with `SolverIterative`
//!
//! Solves a sequence of 15 gradually changing 2D elliptic PDE systems (`30 x 30 = 900` unknowns,
//! SPD 5-point Laplacian with a slowly varying reaction term and forcing) comparing cold-start
//! `solve` against warm-start `solve_warm` initialized from the previous step's solution, then
//! solves 4 load cases simultaneously via `solve_many`.

use figsvg::{Axes, FOREST, LegendPos, Marker, STEEL_BLUE, TERRACOTTA};
use russell_lab::{Matrix, Vector, mat_approx_eq, vec_approx_eq};
use russell_sparse::StrError;
use russell_sparse::prelude::*;
use std::f64::consts::PI;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_sparse";

/// Builds the 2D 5-point Laplacian plus a uniform diagonal reaction shift `sigma * I`.
fn build_2d_elliptic(nx: usize, ny: usize, sigma: f64) -> Result<CooMatrix, StrError> {
    let n = nx * ny;
    let mut coo = CooMatrix::new(n, n, 5 * n, Sym::YesFull)?;
    let diag = 4.0 + sigma;
    for j in 0..ny {
        for i in 0..nx {
            let row = j * nx + i;
            coo.put(row, row, diag)?;
            if i > 0 {
                coo.put(row, row - 1, -1.0)?;
            }
            if i + 1 < nx {
                coo.put(row, row + 1, -1.0)?;
            }
            if j > 0 {
                coo.put(row, row - nx, -1.0)?;
            }
            if j + 1 < ny {
                coo.put(row, row + nx, -1.0)?;
            }
        }
    }
    Ok(coo)
}

/// Evaluates a smooth 2D field that approaches steady state exponentially across steps
/// (mimicking pseudo-transient continuation or nonlinear Picard/Newton relaxation).
fn analytical_solution(nx: usize, ny: usize, step: usize) -> Vector {
    let n = nx * ny;
    let decay = 0.25_f64.powi(step as i32);
    let mut u = Vector::new(n);
    for j in 0..ny {
        let y = (j as f64 + 1.0) / (ny as f64 + 1.0);
        for i in 0..nx {
            let x = (i as f64 + 1.0) / (nx as f64 + 1.0);
            u[j * nx + i] = (PI * x).sin() * (PI * y).sin()
                + 0.4 * decay * (2.0 * PI * x).sin() * (PI * y).sin()
                + 0.25 * decay * (PI * x).sin() * (2.0 * PI * y).sin();
        }
    }
    u
}

fn main() -> Result<(), StrError> {
    let (nx, ny) = (30, 30);
    let n = nx * ny;
    let nsteps = 15;

    let mut params = LinSolParams::new();
    params.positive_definite = true;
    params.iterative_rel_tol = 1e-8;

    let mut cold_solver = SolverIterative::new()?;
    let mut warm_solver = SolverIterative::new()?;

    let mut steps = Vec::with_capacity(nsteps);
    let mut cold_iters = Vec::with_capacity(nsteps);
    let mut warm_iters = Vec::with_capacity(nsteps);

    let mut x_cold = Vector::new(n);
    let mut x_warm = Vector::new(n);
    let mut rhs = Vector::new(n);

    println!("2D elliptic PDE sequence (30x30 = {n} unknowns, SPD 5-point Laplacian, tol = 1e-8)");
    println!("{:>4}  {:>10}  {:>10}  {:>10}", "Step", "Cold iters", "Warm iters", "Saved (%)");

    for step in 0..nsteps {
        let sigma = 0.05 * 0.25_f64.powi(step as i32);
        let coo = build_2d_elliptic(nx, ny, sigma)?;
        let u_exact = analytical_solution(nx, ny, step);
        coo.mat_vec_mul(&mut rhs, 1.0, &u_exact)?;

        let p = if step == 0 { Some(params) } else { None };
        cold_solver.preprocess(&coo, p)?;
        warm_solver.preprocess(&coo, p)?;

        // Cold start resets the initial guess to zero on every step.
        cold_solver.solve(&mut x_cold, &rhs, false)?;
        let c_it = cold_solver.stats().map(|s| s.iterations).unwrap_or(0);
        vec_approx_eq(&x_cold, &u_exact, 1e-5);

        // Warm start keeps the previous step's solution in `x_warm` (step 0 starts from 0).
        warm_solver.solve_warm(&mut x_warm, &rhs, false)?;
        let w_it = warm_solver.stats().map(|s| s.iterations).unwrap_or(0);
        vec_approx_eq(&x_warm, &u_exact, 1e-5);

        let saved_pct = if c_it > 0 {
            100.0 * (c_it as f64 - w_it as f64) / (c_it as f64)
        } else {
            0.0
        };
        println!("{:>4}  {:>10}  {:>10}  {:>9.1}%", step + 1, c_it, w_it, saved_pct);

        steps.push((step + 1) as f64);
        cold_iters.push(c_it as f64);
        warm_iters.push(w_it as f64);
    }

    let total_cold: f64 = cold_iters.iter().sum();
    let total_warm: f64 = warm_iters.iter().sum();
    let total_saved = 100.0 * (total_cold - total_warm) / total_cold;
    println!(
        "\nTotal Krylov iterations: cold = {:.0}, warm = {:.0} ({:.1}% reduction)",
        total_cold, total_warm, total_saved
    );

    // -------------------------------------------------------------------------
    // Demonstrate multi-RHS solve (`solve_many`) for 4 simultaneous load cases
    // -------------------------------------------------------------------------
    let nrhs = 4;
    let coo_base = build_2d_elliptic(nx, ny, 0.0)?;
    let mut multi_solver = SolverIterative::new()?;
    multi_solver.preprocess(&coo_base, Some(params))?;

    let mut x_exact_many = Matrix::new(n, nrhs);
    let mut rhs_many = Matrix::new(n, nrhs);
    let mut col_b = Vector::new(n);
    for c in 0..nrhs {
        let u_case = analytical_solution(nx, ny, c * 4);
        coo_base.mat_vec_mul(&mut col_b, 1.0, &u_case)?;
        for i in 0..n {
            x_exact_many.set(i, c, u_case[i]);
            rhs_many.set(i, c, col_b[i]);
        }
    }

    let mut x_many = Matrix::new(n, nrhs);
    multi_solver.solve_many(&mut x_many, &rhs_many, false)?;
    mat_approx_eq(&x_many, &x_exact_many, 1e-5);
    println!("solve_many: solved {nrhs} simultaneous load cases (max error < 1e-5)");

    // -------------------------------------------------------------------------
    // Plot cold-start vs warm-start Krylov iterations with figsvg
    // -------------------------------------------------------------------------
    let mut ax = Axes::new();

    ax.fill_between(&steps, &warm_iters, Some(&cold_iters)).color(FOREST).alpha(0.14);

    ax.plot(&steps, &cold_iters)
        .label(&format!("Cold start — solve (total: {:.0} iters)", total_cold))
        .color(TERRACOTTA)
        .width(2.2)
        .marker(Marker::Square)
        .marker_size(6.0);

    ax.plot(&steps, &warm_iters)
        .label(&format!("Warm start — solve_warm (total: {:.0} iters)", total_warm))
        .color(STEEL_BLUE)
        .width(2.2)
        .marker(Marker::Circle)
        .marker_size(6.0);

    ax.text(11.5, 7.6, &format!("-{:.0}% total iterations", total_saved))
        .color(FOREST)
        .font_size(11.0);

    ax.title("2D Elliptic PDE Sequence (n = 900, PCG + SA-AMG)")
        .xlim(0.5, (nsteps as f64) + 0.5)
        .ylim(0.0, 14.0)
        .ticks_x_labels(&[1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0], &["1", "3", "5", "7", "9", "11", "13", "15"])
        .ticks_y_labels(&[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0], &["0", "2", "4", "6", "8", "10", "12", "14"])
        .grid_and_labels("Continuation step", "Krylov iterations")
        .legend(LegendPos::UpperRight);

    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{OUT_DIR}/iterative_warm_start.svg");
    ax.save(Path::new(&path), 620.0, 360.0).map_err(|_| "cannot save figure")?;
    println!("Saved figure to {path}");

    Ok(())
}
