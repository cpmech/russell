//! Demonstrates line search for optimization
//!
//! This example shows how to use the backtracking Armijo line search algorithm.
//!
//! Line search is typically used in conjunction with gradient-based optimization
//! methods (e.g., gradient descent, Newton's method) to find an appropriate step size.

use figsvg::{Axes, Color, FOREST, GRAY_MID, LegendPos, Marker, PLUM, STEEL_BLUE, TERRACOTTA};
use russell_lab::math::GOLDEN_RATIO;
use russell_lab::{LineSearcher, StrError, Vector};
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    // Function: f(x) = (x-1)^4 + (x-1)^2, minimum at x=1
    // At x=0: f(0) = 2, gradient = 4*(0-1)^3 + 2*(0-1) = -4-2 = -6
    let f = |x: f64| {
        let d = x - 1.0;
        d.powi(4) + d.powi(2)
    };

    let x0 = 0.0_f64;
    let fx0 = f(x0); // 2.0
    let p = 1.0_f64; // descent direction (positive: toward minimum at x=1)
    let slope = -6.0_f64; // directional derivative grad_f(x0) * p

    // Use c1=0.5 (strict) so that alpha=1 is rejected and backtracking is visible.
    // In practice c1 is typically 1e-4; here 0.5 is chosen for illustration.
    let c1 = 0.5_f64;
    let rho = 0.5_f64;

    // Trace the backtracking manually to collect tried alpha values
    // alpha=1.0: f(1.0)=0, target=2+0.5*1*(-6)=-1 → 0 > -1 → rejected
    // alpha=0.5: f(0.5)=0.3125, target=2+0.5*0.5*(-6)=0.5 → 0.3125 ≤ 0.5 → accepted
    let mut tried_alphas: Vec<f64> = Vec::new();
    let mut accepted_alpha = 1.0_f64;
    let mut alpha = 1.0_f64;
    for _ in 0..20 {
        let x_try = x0 + alpha * p;
        let target = fx0 + c1 * alpha * slope;
        tried_alphas.push(alpha);
        if f(x_try) <= target {
            accepted_alpha = alpha;
            break;
        }
        alpha *= rho;
    }

    let x_new = x0 + accepted_alpha * p;
    let fx_new = f(x_new);
    let n_rejected = tried_alphas.len() - 1;

    println!("f(x) = (x-1)^4 + (x-1)^2  (minimum at x=1)");
    println!("Initial point : x0={:.4}  f(x0)={:.4}", x0, fx0);
    println!("Slope         : {:.4}", slope);
    println!("c1 (Armijo)   : {}", c1);
    println!("Tried alphas  : {:?}", tried_alphas);
    println!("Accepted alpha: {:.4}", accepted_alpha);
    println!("New point     : x_new={:.4}  f(x_new)={:.4}", x_new, fx_new);
    println!("Rejected steps: {}", n_rejected);

    // -------------------------------------------------------------------------
    // LineSearcher with c1=0.5 — should agree with the manual trace above
    // -------------------------------------------------------------------------
    struct Args {}
    let ls_args = &mut Args {};
    let ls_f = |x: f64, _: &mut Args| {
        let d = x - 1.0;
        Ok(d.powi(4) + d.powi(2))
    };
    let mut ls = LineSearcher::new();
    ls.c1 = c1; // same c1=0.5 as the manual trace
    ls.rho = rho;
    let (alpha_ls, n_evals_ls) = ls.search(x0, p, fx0, slope, ls_args, ls_f)?;
    let x_new_ls = x0 + alpha_ls * p;
    let fx_new_ls = f(x_new_ls);

    println!("\nLineSearcher (c1={:.1}):", ls.c1);
    println!("  Accepted alpha: {:.4}  (in {} eval)", alpha_ls, n_evals_ls);
    println!("  New point     : x_new={:.4}  f(x_new)={:.4}", x_new_ls, fx_new_ls);

    // -------------------------------------------------------------------------
    // Plot
    // -------------------------------------------------------------------------
    let mut ax = Axes::new();

    // 1. Function curve
    let xx = Vector::linspace(-0.15, 1.65, 300)?;
    let yy = xx.get_mapped(&f);
    ax.plot(xx.as_data(), yy.as_data())
        .label("$f(x)=(x-1)^4+(x-1)^2$")
        .color(STEEL_BLUE)
        .width(2.5);

    // 2. Tangent line (full linear model): y = f(x0) + slope*(x - x0)
    let x_end = 1.3_f64;
    let tan_xx = [x0, x_end];
    let tan_yy: Vec<f64> = tan_xx.iter().map(|&x| fx0 + slope * (x - x0)).collect();
    ax.plot(&tan_xx, &tan_yy)
        .label("tangent (linear model)")
        .dashed()
        .color(GRAY_MID)
        .width(1.5);

    // 3. Armijo acceptance line: y = f(x0) + c1*slope*(x - x0)
    let arm_xx = [x0, x_end];
    let arm_yy: Vec<f64> = arm_xx.iter().map(|&x| fx0 + c1 * slope * (x - x0)).collect();
    ax.plot(&arm_xx, &arm_yy)
        .label(&format!("Armijo line ($c_1={:.1}$)", c1))
        .dash_dot()
        .color(FOREST)
        .width(1.5);

    // 4. Initial point
    ax.scatter(&[x0], &[fx0])
        .label(&format!("initial $(x_0={},\\; f_0={})$", x0, fx0))
        .marker(Marker::Circle)
        .marker_size(10.0)
        .color(STEEL_BLUE);

    // 5. Rejected points (all in one series)
    let rej_xx: Vec<f64> = tried_alphas[..n_rejected].iter().map(|&a| x0 + a * p).collect();
    let rej_yy: Vec<f64> = rej_xx.iter().map(|&x| f(x)).collect();
    ax.scatter(&rej_xx, &rej_yy)
        .label(&format!(
            "rejected ($\\alpha$={})",
            tried_alphas[..n_rejected]
                .iter()
                .map(|a| format!("{:.2}", a))
                .collect::<Vec<_>>()
                .join(", ")
        ))
        .marker(Marker::Cross)
        .marker_size(12.0)
        .color(TERRACOTTA);

    // 6. Accepted (new) point — strict LineSearcher (c1=0.5)
    ax.scatter(&[x_new], &[fx_new])
        .label(&format!("manual: accepted ($x={:.2},\\; \\alpha={:.1}$)", x_new, accepted_alpha))
        .marker(Marker::Star)
        .marker_size(12.0)
        .color(Color::BLACK);

    // 7. Accepted (new) point — LineSearcher
    ax.scatter(&[x_new_ls], &[fx_new_ls])
        .label(&format!("LineSearcher: accepted ($x={:.2},\\; \\alpha={:.1}$)", x_new_ls, alpha_ls))
        .marker(Marker::Diamond)
        .marker_hollow(true)
        .marker_size(10.0)
        .color(PLUM);

    ax.ylim(-1.5, 2.5).grid_and_labels("$x$", "$f(x)$").legend(LegendPos::Best);

    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/algo_line_search.svg", OUT_DIR);
    ax.save(Path::new(&path), GOLDEN_RATIO * 450.0, 450.0).map_err(|_| "cannot save figure")?;

    Ok(())
}
