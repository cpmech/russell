//! Evaluates the reconstruction error of the rank-one eigenprojector functions across
//! the coalescent-limit benchmark cases from Habera & Zilian (2026).
//!
//! The symmetric tensors are built as `A = Q ⋅ diag(d) ⋅ Qᵀ` for two diagonal families
//! that approach repeated eigenvalues as `δ → 0`:
//!
//! * `D1 = diag(1, 1 + δ, 1 + 2δ)` — approaching a triple eigenvalue
//! * `D2 = diag(-1, 1, 1 + δ)` — approaching a double eigenvalue (`1`, `1 + δ`)
//!
//! Three rank-one calls are compared:
//!
//! * `unsorted (N=6)` — `eigen_projectors::<6>` (cyclic Jacobi rotations)
//! * `sorted (N=6)` — `eigen_projectors_sorted::<6>` (descending eigenvalues)
//! * `in-plane (N=4)` — `eigen_projectors::<4>` on a rotated 2D block `[d₀, d₁, d₂]`
//!
//! For each `δ`, the spectral reconstruction `A_rec = Σ_k λ_k P_k` is formed and the
//! maximum absolute Kelvin-Mandel component error `max_m |A_m − A_rec,m|` is reported.

use russell_tensor::{StrError, Tensor2, eigen_projectors, eigen_projectors_sorted};

fn main() -> Result<(), StrError> {
    let q = q_sym();
    let deltas = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14];

    for (label, is_d1) in [
        ("D1: diag(1, 1 + δ, 1 + 2δ)  (approaching a triple eigenvalue)", true),
        ("D2: diag(-1, 1, 1 + δ)      (approaching a double eigenvalue)", false),
    ] {
        println!("\n{}", label);
        println!("{:>8}  {:>14}  {:>14}  {:>14}", "δ", "unsorted (N=6)", "sorted (N=6)", "in-plane (N=4)");
        for &delta in &deltas {
            let d = if is_d1 {
                [1.0, 1.0 + delta, 1.0 + 2.0 * delta]
            } else {
                [-1.0, 1.0, 1.0 + delta]
            };
            let aa6 = Tensor2::<6>::from_std_matrix(&build_a(&q, &d))?;
            let aa4 = build_a_4d(&d)?;
            let err_unsorted = error_n6(&aa6, false)?;
            let err_sorted = error_n6(&aa6, true)?;
            let err_n4 = error_n4(&aa4)?;
            println!("{:>8.0e}  {:>14.2e}  {:>14.2e}  {:>14.2e}", delta, err_unsorted, err_sorted, err_n4);
        }
    }
    Ok(())
}

/// Returns the maximum absolute reconstruction error `max_m |A_m − Σ_k λ_k P_k,m|` for `N = 6`
fn error_n6(aa: &Tensor2<6>, sorted: bool) -> Result<f64, StrError> {
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
    if sorted {
        eigen_projectors_sorted::<6>(&mut ll, &mut projs, aa)?;
    } else {
        eigen_projectors::<6>(&mut ll, &mut projs, aa)?;
    }
    Ok(max_recon_err(aa, &ll, &projs))
}

/// Returns the maximum absolute reconstruction error for `N = 4`
fn error_n4(aa: &Tensor2<4>) -> Result<f64, StrError> {
    let mut ll = [0.0; 3];
    let mut projs = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];
    eigen_projectors::<4>(&mut ll, &mut projs, aa)?;
    Ok(max_recon_err(aa, &ll, &projs))
}

fn max_recon_err<const N: usize>(aa: &Tensor2<N>, ll: &[f64; 3], projs: &[Tensor2<N>; 3]) -> f64 {
    let mut max = 0.0;
    for m in 0..N {
        let rec = ll[0] * projs[0].get(m) + ll[1] * projs[1].get(m) + ll[2] * projs[2].get(m);
        max = f64::max(max, f64::abs(aa.get(m) - rec));
    }
    max
}

/// Orthogonal transformation matrix from the benchmark suite
fn q_sym() -> [[f64; 3]; 3] {
    let r2 = f64::sqrt(2.0);
    [[1.0 / r2, -0.5, 0.5], [1.0 / r2, 0.5, -0.5], [0.0, 1.0 / r2, 1.0 / r2]]
}

/// Builds the rotated generalized-plane tensor with eigenvalues `d = [d0, d1, d2]`
fn build_a_4d(d: &[f64; 3]) -> Result<Tensor2<4>, StrError> {
    let (s, c) = std::f64::consts::FRAC_PI_6.sin_cos();
    let a00 = d[0] * c * c + d[1] * s * s;
    let a11 = d[0] * s * s + d[1] * c * c;
    let a01 = (d[0] - d[1]) * c * s;
    Tensor2::<4>::from_std_matrix(&[[a00, a01, 0.0], [a01, a11, 0.0], [0.0, 0.0, d[2]]])
}

/// Builds the symmetric matrix `A = Q ⋅ diag(d) ⋅ Qᵀ` (and symmetrizes it)
fn build_a(q: &[[f64; 3]; 3], d: &[f64; 3]) -> [[f64; 3]; 3] {
    let mut a = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                a[i][j] += q[i][k] * d[k] * q[j][k];
            }
        }
    }
    for i in 0..3 {
        for j in (i + 1)..3 {
            let m = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = m;
            a[j][i] = m;
        }
    }
    a
}
