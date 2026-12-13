use figsvg::{Axes, FOREST, GRAY_MID, LegendPos, Marker, STEEL_BLUE, TERRACOTTA};
use russell_lab::math::PI;
use russell_lab::*;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab";

fn eval_poly(coeffs: &Vector, x: f64) -> f64 {
    let mut val = 0.0;
    for j in (0..coeffs.dim()).rev() {
        val = val * x + coeffs[j];
    }
    val
}

fn main() -> Result<(), StrError> {
    // True underlying function on [-1, 1]
    let f_true = |x: f64| f64::sin(PI * x) + 0.3 * x * x;

    // Generate deterministic noisy samples
    let m = 31;
    let x_samples = Vector::linspace(-1.0, 1.0, m)?;
    let y_noisy = Vector::initialized(m, |i| {
        let x = x_samples[i];
        let noise = 0.14 * f64::sin(17.3 * (i as f64) + 0.5) + 0.07 * f64::cos(29.1 * (i as f64));
        f_true(x) + noise
    });

    // Fine grid for plotting smooth curves
    let x_fine = Vector::linspace(-1.0, 1.0, 201)?;
    let y_true = x_fine.get_mapped(f_true);

    let degrees = [1usize, 3, 5];
    let mut fits: Vec<(usize, f64, Vector)> = Vec::with_capacity(degrees.len());

    println!("{:>6}  {:>14}  {:>14}  {:>14}", "degree", "residual norm", "‖QᵀQ - I‖_F", "‖QR - A‖_F");
    for &deg in &degrees {
        let n = deg + 1;
        let a = Matrix::initialized(m, n, |i, j| x_samples[i].powi(j as i32));

        // Verify thin Householder QR orthogonality and reconstruction
        let mut q = Matrix::new(m, n);
        let mut r = Matrix::new(n, n);
        mat_qr(&mut q, &mut r, &a)?;

        let mut qtq = Matrix::new(n, n);
        mat_t_mat_mul(&mut qtq, 1.0, &q, &q, 0.0)?;
        let eye = Matrix::diagonal(&vec![1.0; n]);
        let mut diff_orth = Matrix::new(n, n);
        mat_add(&mut diff_orth, 1.0, &qtq, -1.0, &eye)?;
        let err_orth = mat_norm(&diff_orth, Norm::Fro);

        let mut qr = Matrix::new(m, n);
        mat_mat_mul(&mut qr, 1.0, &q, &r, 0.0)?;
        let mut diff_rec = Matrix::new(m, n);
        mat_add(&mut diff_rec, 1.0, &qr, -1.0, &a)?;
        let err_rec = mat_norm(&diff_rec, Norm::Fro);

        // Solve linear least-squares problem min_c ‖A c - y_noisy‖₂
        let mut coeffs = Vector::new(n);
        let res_norm = mat_lstsq(&mut coeffs, &a, &y_noisy)?;

        assert!(err_orth < 1e-14);
        assert!(err_rec < 1e-13);
        println!("{:>6}  {:>14.6e}  {:>14.6e}  {:>14.6e}", deg, res_norm, err_orth, err_rec);

        let y_fit = x_fine.get_mapped(|x| eval_poly(&coeffs, x));
        fits.push((deg, res_norm, y_fit));
    }

    // Plot true curve, noisy data, and polynomial fits
    let mut ax = Axes::new();
    ax.plot(x_fine.as_data(), y_true.as_data())
        .label("true: sin(πx) + 0.3x²")
        .color(GRAY_MID)
        .width(5.0)
        .alpha(0.35);
    ax.scatter(x_samples.as_data(), y_noisy.as_data())
        .label("noisy samples")
        .marker(Marker::Circle)
        .marker_size(3.5)
        .color_str("#222222")
        .marker_hollow(true);

    let (deg1, res1, ref y1) = fits[0];
    ax.plot(x_fine.as_data(), y1.as_data())
        .label(&format!("deg {} (‖r‖₂ = {:.2})", deg1, res1))
        .color(TERRACOTTA)
        .dashed()
        .width(1.8);

    let (deg3, res3, ref y3) = fits[1];
    ax.plot(x_fine.as_data(), y3.as_data())
        .label(&format!("deg {} (‖r‖₂ = {:.2})", deg3, res3))
        .color(FOREST)
        .dash_dot()
        .width(2.0);

    let (deg5, res5, ref y5) = fits[2];
    ax.plot(x_fine.as_data(), y5.as_data())
        .label(&format!("deg {} (‖r‖₂ = {:.2})", deg5, res5))
        .color(STEEL_BLUE)
        .width(2.2);

    ax.title("Least-squares polynomial fit via Householder QR")
        .grid_and_labels("$x$", "$y$")
        .legend(LegendPos::UpperLeft);

    std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/mat_lstsq_polynomial_fit.svg", OUT_DIR);
    ax.save(Path::new(&path), 600.0, 380.0).map_err(|_| "cannot save figure")?;
    println!("saved {}", path);
    Ok(())
}
