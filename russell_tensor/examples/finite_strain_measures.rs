use figsvg::{CRIMSON, FOREST, Figure, GRAY_MID, LegendPos, LineStyle, OCHRE, STEEL_BLUE, linspace};
use russell_tensor::{
    SET, StrError, Tensor2, Tensor4, deriv_t2_exp, deriv_t2_ln, t2_add, t2_approx_eq, t2_ln, t2_matmul, t2_sqrt, t4_approx_eq, t4_ddot_t4,
};
use std::fs;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_tensor";

fn main() -> Result<(), StrError> {
    let eye2 = Tensor2::<6>::identity();
    let np = 201;

    // -------------------------------------------------------------------------
    // 1. Isochoric uniaxial stretch: F = diag(λ, λ^(-1/2), λ^(-1/2))
    // -------------------------------------------------------------------------
    let lam_vals = linspace(0.4, 2.5, np);
    let mut uni_gl = Vec::with_capacity(np);
    let mut uni_biot = Vec::with_capacity(np);
    let mut uni_hencky = Vec::with_capacity(np);
    let mut uni_almansi = Vec::with_capacity(np);

    let mut cc = Tensor2::<6>::new();
    let mut bb = Tensor2::<6>::new();
    let mut bb_inv = Tensor2::<6>::new();
    let mut uu = Tensor2::<6>::new();
    let mut ee_gl = Tensor2::<6>::new();
    let mut ee_biot = Tensor2::<6>::new();
    let mut ee_hencky = Tensor2::<6>::new();
    let mut ee_almansi = Tensor2::<6>::new();

    for &lam in &lam_vals {
        let lat = 1.0 / lam.sqrt();
        let ff = Tensor2::<9>::from_std_matrix(&[[lam, 0.0, 0.0], [0.0, lat, 0.0], [0.0, 0.0, lat]])?;

        // Right Cauchy-Green C = Fᵀ F and left Cauchy-Green b = F Fᵀ
        t2_matmul(&mut cc, 1.0, &ff, true, &ff, false)?;
        t2_matmul(&mut bb, 1.0, &ff, false, &ff, true)?;
        bb.inverse(&mut bb_inv, 1e-12);

        // Right stretch U = √C
        t2_sqrt(&mut uu, &cc)?;

        // Strain measures
        t2_add(&mut ee_gl, 0.5, &cc, -0.5, &eye2); // E = ½ (C - I)
        t2_add(&mut ee_biot, 1.0, &uu, -1.0, &eye2); // E_B = U - I
        t2_ln(&mut ee_hencky, &uu)?; // E_H = ln(U) = ½ ln(C)
        t2_add(&mut ee_almansi, 0.5, &eye2, -0.5, &bb_inv); // e = ½ (I - b⁻¹)

        uni_gl.push(ee_gl.get_std(0, 0));
        uni_biot.push(ee_biot.get_std(0, 0));
        uni_hencky.push(ee_hencky.get_std(0, 0));
        uni_almansi.push(ee_almansi.get_std(0, 0));
    }

    // -------------------------------------------------------------------------
    // 2. Simple shear: F = I + γ e₁ ⊗ e₂
    // -------------------------------------------------------------------------
    let gam_vals = linspace(0.0, 2.0, np);
    let mut sh_gl_xy = Vec::with_capacity(np);
    let mut sh_gl_xx = Vec::with_capacity(np);
    let mut sh_gl_yy = Vec::with_capacity(np);
    let mut sh_hencky_xy = Vec::with_capacity(np);
    let mut sh_hencky_xx = Vec::with_capacity(np);
    let mut sh_hencky_yy = Vec::with_capacity(np);

    let mut ln_cc = Tensor2::<6>::new();

    for &gam in &gam_vals {
        let ff = Tensor2::<9>::from_std_matrix(&[[1.0, gam, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])?;

        t2_matmul(&mut cc, 1.0, &ff, true, &ff, false)?;
        t2_sqrt(&mut uu, &cc)?;

        // Green-Lagrange E = ½ (C - I)
        t2_add(&mut ee_gl, 0.5, &cc, -0.5, &eye2);

        // Hencky logarithmic strain E_H = ½ ln(C) = ln(U)
        t2_ln(&mut ln_cc, &cc)?;
        let mut eh_from_c = ln_cc.clone();
        eh_from_c.scale(0.5);
        t2_ln(&mut ee_hencky, &uu)?;
        t2_approx_eq(&eh_from_c, &ee_hencky, 1e-13);

        sh_gl_xy.push(ee_gl.get_std(0, 1));
        sh_gl_xx.push(ee_gl.get_std(0, 0));
        sh_gl_yy.push(ee_gl.get_std(1, 1));
        sh_hencky_xy.push(ee_hencky.get_std(0, 1));
        sh_hencky_xx.push(ee_hencky.get_std(0, 0));
        sh_hencky_yy.push(ee_hencky.get_std(1, 1));
    }

    // -------------------------------------------------------------------------
    // 3. Verify deriv_t2_ln and deriv_t2_exp consistency at finite shear γ = 1.5
    // -------------------------------------------------------------------------
    let gam_check = 1.5;
    let ff_check = Tensor2::<9>::from_std_matrix(&[[1.0, gam_check, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])?;
    t2_matmul(&mut cc, 1.0, &ff_check, true, &ff_check, false)?;

    let mut dln_dc = Tensor4::<6>::new();
    deriv_t2_ln(&mut ln_cc, &mut dln_dc, SET, 1.0, &cc)?;

    let mut cc_back = Tensor2::<6>::new();
    let mut dexp_dln = Tensor4::<6>::new();
    deriv_t2_exp(&mut cc_back, &mut dexp_dln, SET, 1.0, &ln_cc)?;
    t2_approx_eq(&cc_back, &cc, 1e-13);

    let mut chain = Tensor4::<6>::new();
    t4_ddot_t4(&mut chain, SET, 1.0, &dexp_dln, &dln_dc);
    t4_approx_eq(&chain, &Tensor4::<6>::constant_pp_sym(), 1e-13);

    println!(
        "Verified finite shear (γ = {:.1}): exp(ln(C)) == C and (∂exp/∂lnC):(∂lnC/∂C) == Iˢʸᵐ (tol 1e-13)",
        gam_check
    );

    // -------------------------------------------------------------------------
    // 4. Plot two-panel figure (840 x 380)
    // -------------------------------------------------------------------------
    let mut fig = Figure::new(840.0, 380.0);
    fig.grid(1, 2).gaps(14.0, 14.0);

    // Left panel: Uniaxial stretch
    {
        let ax = fig.axes(0, 0);
        ax.plot(&[0.4, 2.5], &[0.0, 0.0]).color(GRAY_MID).style(LineStyle::Dotted).width(1.0);
        ax.plot(&[1.0, 1.0], &[-2.8, 2.8]).color(GRAY_MID).style(LineStyle::Dotted).width(1.0);
        ax.plot(&lam_vals, &uni_gl).color(STEEL_BLUE).width(2.2).label("Green-Lagrange");
        ax.plot(&lam_vals, &uni_biot)
            .color(OCHRE)
            .style(LineStyle::Dashed)
            .width(2.0)
            .label("Biot (engineering)");
        ax.plot(&lam_vals, &uni_hencky).color(CRIMSON).width(2.2).label("Hencky (logarithmic)");
        ax.plot(&lam_vals, &uni_almansi)
            .color(FOREST)
            .style(LineStyle::DashDot)
            .width(2.0)
            .label("Almansi");
        ax.title("Uniaxial stretch")
            .grid_and_labels(r"Stretch $\lambda$", r"Axial strain $E_{xx}$")
            .range(0.4, 2.5, -2.8, 2.8)
            .legend(LegendPos::UpperLeft);
    }

    // Right panel: Simple shear
    {
        let ax = fig.axes(0, 1);
        ax.plot(&[0.0, 2.0], &[0.0, 0.0]).color(GRAY_MID).style(LineStyle::Dotted).width(1.0);
        ax.plot(&gam_vals, &sh_hencky_xy).color(CRIMSON).width(2.2).label(r"Hencky $E_{H,xy}$");
        ax.plot(&gam_vals, &sh_hencky_yy).color(STEEL_BLUE).width(2.2).label(r"Hencky $E_{H,yy}$");
        ax.plot(&gam_vals, &sh_hencky_xx).color(FOREST).width(2.2).label(r"Hencky $E_{H,xx}$");
        ax.plot(&gam_vals, &sh_gl_xy)
            .color(CRIMSON)
            .style(LineStyle::Dashed)
            .width(1.8)
            .label(r"Green-Lagrange $E_{xy}$");
        ax.plot(&gam_vals, &sh_gl_yy)
            .color(STEEL_BLUE)
            .style(LineStyle::Dashed)
            .width(1.8)
            .label(r"Green-Lagrange $E_{yy}$");
        ax.plot(&gam_vals, &sh_gl_xx)
            .color(FOREST)
            .style(LineStyle::Dashed)
            .width(1.8)
            .label(r"Green-Lagrange $E_{xx}$");
        ax.title("Simple shear")
            .grid_and_labels(r"Shear amount $\gamma$", "Strain components")
            .range(0.0, 2.0, -0.8, 2.15)
            .legend(LegendPos::UpperLeft);
    }

    fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
    let path = format!("{}/finite_strain_measures.svg", OUT_DIR);
    fig.save(Path::new(&path)).map_err(|_| "cannot save figure")?;
    println!("Saved figure to {}", path);
    Ok(())
}
