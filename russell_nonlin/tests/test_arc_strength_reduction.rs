use russell_lab::{Vector, approx_eq};
use russell_nonlin::{Config, DeltaLambda, IniDir, Method, Output, Solver, Status, Stop, SupStatus, System, TrialPhase};
use russell_sparse::Sym;

#[derive(Clone, Debug)]
struct BarState {
    // committed / trial values at Gauss point 0
    sig0: f64,
    a0: f64,
    ctm0: f64,
    sig_lam0: f64,
    // step-start backup snapshot
    sig0_bkp: f64,
    a0_bkp: f64,
}

impl BarState {
    fn new_geostatic(f_dead: f64, e0: f64) -> Self {
        Self {
            sig0: f_dead,
            a0: 0.0,
            ctm0: e0,
            sig_lam0: 0.0,
            sig0_bkp: f_dead,
            a0_bkp: 0.0,
        }
    }
}

/// Builds a 2-DOF pre-stressed elastoplastic strength-reduction problem with a smooth fold:
///
/// * DOF 0: elastoplastic bar under constant dead load `F₀ = 1.0`, initial geostatic stress `σ₀ = 1.0`,
///   and yield strength `b(a, λ) = (1 - λ) c₀ + q a exp(-ω a)` (`msr = 1 - λ`).
/// * DOF 1: uncoupled elastic bar (`E₁ u₁ = 0`) whose displacement remains identically zero throughout.
///
/// Starting from `(u₀ = [0, 0], λ₀ = -1.0)` (`msr₀ = 2.0`), the bar is strictly elastic (`G = 0`, `Gλ = 0`)
/// up to `λ_yield = 1 - F₀ / c₀ = 0.375`, reaches an exact collapse fold at `a* = 1 / ω = 0.1` where
/// `λ_max = 1 - (F₀ - q / (ω e)) / c₀`, and softens post-peak as `u₀` continues growing.
fn make_ssr_fold_system() -> (System<'static, BarState>, Vector, f64, BarState, f64) {
    let e0 = 10.0;
    let e1 = 5.0;
    let f_dead = 1.0;
    let c0 = 1.6;
    let q = 4.0;
    let omega = 10.0;

    let mut system = System::new(
        2,
        Some(2),
        Sym::No,
        move |gg, _l, u, st: &mut BarState| {
            gg[0] = st.sig0 - f_dead;
            gg[1] = e1 * u[1];
            Ok(())
        },
        move |ggu, ggl, _l, _u, st: &mut BarState| {
            ggu.put(0, 0, st.ctm0)?;
            ggu.put(1, 1, e1)?;
            ggl[0] = st.sig_lam0;
            ggl[1] = 0.0;
            Ok(())
        },
    )
    .unwrap();

    system
        .set_backup_secondary_state(|st: &mut BarState| {
            st.sig0_bkp = st.sig0;
            st.a0_bkp = st.a0;
        })
        .set_restore_secondary_state(|st: &mut BarState| {
            st.sig0 = st.sig0_bkp;
            st.a0 = st.a0_bkp;
        })
        .set_update_secondary_state(move |phase, u0, u1, _l0, l1, st: &mut BarState| {
            if phase == TrialPhase::Corrector {
                st.sig0 = st.sig0_bkp;
                st.a0 = st.a0_bkp;
            }
            let deps = u1[0] - u0[0];
            let sig_tr = st.sig0 + e0 * deps;
            let msr = 1.0 - l1;
            let b_tr = msr * c0 + q * st.a0 * f64::exp(-omega * st.a0);
            if sig_tr - b_tr <= 0.0 {
                st.sig0 = sig_tr;
                st.ctm0 = e0;
                st.sig_lam0 = 0.0;
                return Ok(SupStatus::Continue);
            }

            // Backward-Euler return mapping for Λ₁ > 0
            let a_old = st.a0;
            let mut lam_p = (sig_tr - b_tr) / e0;
            let mut converged = false;
            for _ in 0..30 {
                let a_new = a_old + lam_p;
                let exp_term = f64::exp(-omega * a_new);
                let b_new = msr * c0 + q * a_new * exp_term;
                let res = sig_tr - e0 * lam_p - b_new;
                if f64::abs(res) < 1e-14 {
                    converged = true;
                    break;
                }
                let h_new = q * (1.0 - omega * a_new) * exp_term;
                let jac = -(e0 + h_new);
                lam_p -= res / jac;
                if lam_p < 0.0 {
                    lam_p = 0.0;
                }
            }
            if !converged {
                return Ok(SupStatus::Retry);
            }

            let a_new = a_old + lam_p;
            let exp_term = f64::exp(-omega * a_new);
            let h_new = q * (1.0 - omega * a_new) * exp_term;
            st.sig0 = sig_tr - e0 * lam_p;
            st.a0 = a_new;
            st.ctm0 = (e0 * h_new) / (e0 + h_new);
            st.sig_lam0 = -(e0 * c0) / (e0 + h_new);
            Ok(SupStatus::Continue)
        });

    let u_ini = Vector::from(&[0.0, 0.0]);
    let l_ini = -1.0; // M₀ = 2.0 (msr = 2.0)
    let state = BarState::new_geostatic(f_dead, e0);
    let lambda_max_exact = 1.0 - (f_dead - q / (omega * std::f64::consts::E)) / c0;
    (system, u_ini, l_ini, state, lambda_max_exact)
}

#[test]
fn arclength_pre_yield_zero_duds_and_fold_traversal() {
    // Check path-consistent analytical vs FD Gλ at an active plastic step first
    {
        let (system, _u0_unused, _l0_unused, mut state, _) = make_ssr_fold_system();
        let u0 = Vector::from(&[0.0, 0.0]);
        let u_trial = Vector::from(&[0.05, 0.0]);
        russell_nonlin::testing::check_ggl_step(&system, -1.0, &u0, 0.42, &u_trial, &mut state, 1e-9).unwrap();
        // step-start state was restored
        assert_eq!(state.sig0, 1.0);
        assert_eq!(state.a0, 0.0);
    }

    // Run both arclength solver modes: bordering and augmented matrix A
    let mut peak_lambdas = Vec::new();
    let mut final_lambdas = Vec::new();
    for bordering in [true, false] {
        let (system, mut u, mut l, mut state, lambda_max_exact) = make_ssr_fold_system();
        let mut config = Config::new();
        config
            .set_method(Method::Arclength)
            .set_bordering(bordering)
            .set_verbose_header_footer(false)
            .set_h_max(0.05);

        let mut out = Output::new();
        out.set_recording(true, &[0, 1], &[]);

        let mut solver = Solver::new(&config, system).unwrap();
        let status = solver
            .solve(
                &mut state,
                &mut u,
                &mut l,
                IniDir::Pos,
                Stop::MaxCompU(0, 0.30),
                &DeltaLambda::auto(0.05),
                Some(&mut out),
            )
            .unwrap();

        assert_eq!(status, Status::Success);
        let stats = solver.get_stats();

        // Started at λ₀ = -1.0, crossed λ_yield = 0.375, turned around λ_max ≈ 0.46697,
        // and softened post-peak down to λ_final < 0.39 at u₀ = 0.30
        approx_eq(stats.lambda_min, -1.0, 1e-14);
        approx_eq(stats.lambda_max, lambda_max_exact, 2e-4);
        assert!(l < lambda_max_exact - 0.05, "expected post-peak snap-back/softening: l = {}", l);
        assert!(u[0] >= 0.30 - 1e-10);
        approx_eq(u[1], 0.0, 1e-14);

        let rec_max = out.get_l_values().iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(stats.lambda_max, rec_max);

        peak_lambdas.push(stats.lambda_max);
        final_lambdas.push(l);
    }

    approx_eq(peak_lambdas[1], peak_lambdas[0], 1e-12);
    approx_eq(final_lambdas[1], final_lambdas[0], 1e-12);
}

#[test]
fn arclength_negative_pure_lambda_direction_works() {
    let (system, mut u, mut l, mut state, _) = make_ssr_fold_system();
    let mut config = Config::new();
    config.set_method(Method::Arclength).set_verbose_header_footer(false);
    let mut solver = Solver::new(&config, system).unwrap();
    let status = solver
        .solve(
            &mut state,
            &mut u,
            &mut l,
            IniDir::Neg,
            Stop::MinLambda(-1.5),
            &DeltaLambda::constant(0.25),
            None,
        )
        .unwrap();
    assert_eq!(status, Status::Success);
    approx_eq(l, -1.5, 1e-14);
    approx_eq(u[0], 0.0, 1e-15);
    let stats = solver.get_stats();
    approx_eq(stats.lambda_min, -1.5, 1e-14);
    approx_eq(stats.lambda_max, -1.0, 1e-14);
}
