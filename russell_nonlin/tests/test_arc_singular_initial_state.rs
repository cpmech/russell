use figsvg::{Color, Figure, GRAY_MID, Marker, RayEndpoint, linspace};
use russell_lab::approx_eq;
use russell_nonlin::{Config, DeltaLambda, IniDir, Method, Output, Samples, Solver, Status, Stop};
use std::path::Path;

const SAVE_FIGURE: bool = false;
const NAME: &str = "test_arc_singular_initial_state";

#[test]
fn test_arc_singular_initial_state_1() {
    // system
    let alpha = 1.0 / 3.0;
    let perturbation = 1e-6;
    let (system, mut u, mut l, lambda_ana, mut args) = Samples::singular_initial_state(alpha, perturbation);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_hide_timings(true)
        .set_n_cont_delta_divergence_max(2);

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0], &[0]);

    // numerical continuation
    let nstep = 5;
    let ddl = 0.5; // Δλ
    let status = solver
        .solve(
            &mut args,
            &mut u,
            &mut l,
            IniDir::Pos,
            Stop::Steps(nstep),
            &DeltaLambda::constant(ddl),
            Some(out),
        )
        .unwrap();
    assert_eq!(status, Status::Success);

    // results
    let uu = out.get_u_values(0);
    let ll = out.get_l_values();
    let duds = out.get_duds_values(0);
    let dlds = out.get_dlds_values();

    // compare with analytical solution
    for i in 1..uu.len() {
        approx_eq(ll[i], lambda_ana(uu[i]), 1e-10);
    }

    // plot
    if SAVE_FIGURE {
        let hh = out.get_h_values();
        do_plot(1, perturbation, lambda_ana, uu, ll, hh, duds, dlds);
    }
}

#[test]
fn test_arc_singular_initial_state_2() {
    // system
    let alpha = 1.0 / 3.0;
    let perturbation = 0.05;
    let (system, mut u, mut l, lambda_ana, mut args) = Samples::singular_initial_state(alpha, perturbation);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_hide_timings(true)
        .set_n_cont_delta_divergence_max(2);

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0], &[0]);

    // numerical continuation
    let nstep = 5;
    let ddl = 0.5; // Δλ
    let status = solver
        .solve(
            &mut args,
            &mut u,
            &mut l,
            IniDir::Pos,
            Stop::Steps(nstep),
            &DeltaLambda::constant(ddl),
            Some(out),
        )
        .unwrap();
    assert_eq!(status, Status::Success);

    // results
    let uu = out.get_u_values(0);
    let ll = out.get_l_values();
    let duds = out.get_duds_values(0);
    let dlds = out.get_dlds_values();

    // compare with analytical solution
    for i in 1..uu.len() {
        approx_eq(ll[i], lambda_ana(uu[i]), 1e-10);
    }

    // plot
    if SAVE_FIGURE {
        let hh = out.get_h_values();
        do_plot(2, perturbation, lambda_ana, uu, ll, hh, duds, dlds);
    }
}

fn do_plot(index: usize, perturbation: f64, lambda_ana: impl Fn(f64) -> f64, uu: &[f64], ll: &[f64], hh: &[f64], duds: &[f64], dlds: &[f64]) {
    let uu_ana = linspace(0.0, 3.0, 201);
    let ll_ana: Vec<f64> = uu_ana.iter().map(|&u| lambda_ana(u)).collect();

    let mut fig = Figure::new(600.0, 600.0);
    let ax = fig.axes(0, 0);

    for i in 0..uu.len() {
        let xa = uu[i] + hh[i] * duds[i];
        let ya = ll[i] + hh[i] * dlds[i];
        let phi = f64::atan2(dlds[i], duds[i]);
        let xb = xa - f64::sin(phi); // with radius = 1
        let yb = ya + f64::cos(phi);
        ax.ray(xa, ya, RayEndpoint::Coords(xb, yb)).dashed().color(GRAY_MID);
    }

    ax.plot(&uu_ana, &ll_ana).label("analytical");
    ax.scatter(uu, ll).label("numerical").marker(Marker::Circle).marker_hollow(true);

    for i in 0..uu.len() {
        let xf = uu[i] + hh[i] * duds[i];
        let yf = ll[i] + hh[i] * dlds[i];
        ax.annotate_arrow([uu[i], ll[i]], [xf, yf]).color(Color::BLACK);
    }

    ax.title(&format!("perturbation = {:e}", perturbation))
        .labels("$u$", "$\\lambda$")
        .range(-0.1, 3.1, -0.1, 1.5)
        .equal_axes(true);
    std::fs::create_dir_all("/tmp/russell_nonlin").unwrap();
    fig.save(Path::new(&format!("/tmp/russell_nonlin/{}_{}.svg", NAME, index))).unwrap();
}
