use figsvg::{Color, Figure, GRAY_MID, Marker, RayEndpoint, linspace};
use russell_lab::{approx_eq, math::SQRT_2};
use russell_nonlin::{Config, DeltaLambda, IniDir, Method, Output, Samples, Solver, Status, Stop};
use std::path::Path;

const RADIUS: f64 = SQRT_2;

const SAVE_FIGURE: bool = false;

#[test]
fn test_arc_circle_max_lambda() {
    // system
    let (system, mut u, mut l, mut args) = Samples::circle_ul(RADIUS);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_hide_timings(true)
        .set_record_iterations_residuals(true)
        .set_log_file("/tmp/russell_nonlin/test_arc_circle_max_lambda.txt");

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0], &[0]);

    // numerical continuation
    let status = solver
        .solve(
            &mut args,
            &mut u,
            &mut l,
            IniDir::Pos,
            Stop::MaxLambda(RADIUS),
            &DeltaLambda::auto(0.212),
            Some(out),
        )
        .unwrap();
    assert_eq!(status, Status::Success);

    // check the results
    let uu = out.get_u_values(0);
    let ll = out.get_l_values();
    println!("u final = {}", u[0]);
    println!("λ final = {}, err = {}", l, f64::abs(l - RADIUS));
    approx_eq(u[0], 0.0, 1e-5);
    approx_eq(l, RADIUS, 1e-14);

    // check stats
    let stats = solver.get_stats();
    assert_eq!(stats.n_accepted, 5);
    assert_eq!(stats.n_rejected, 0);

    // plot
    if SAVE_FIGURE {
        let hh = out.get_h_values();
        let duds = out.get_duds_values(0);
        let dlds = out.get_dlds_values();
        do_plot("test_arc_circle_max_lambda", uu, ll, duds, dlds, hh);
        do_plot_stepsizes("test_arc_circle_max_lambda", hh);
    }
}

#[test]
fn test_arc_circle_min_lambda() {
    // system
    let (system, mut u, mut l, mut args) = Samples::circle_ul(RADIUS);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_hide_timings(true)
        .set_record_iterations_residuals(true);

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0], &[0]);

    // numerical continuation
    let status = solver
        .solve(
            &mut args,
            &mut u,
            &mut l,
            IniDir::Neg,
            Stop::MinLambda(0.0),
            &DeltaLambda::auto(0.212),
            Some(out),
        )
        .unwrap();
    assert_eq!(status, Status::Success);

    // check the results
    let uu = out.get_u_values(0);
    let ll = out.get_l_values();
    println!("u final = {}", u[0]);
    println!("λ final = {:.7e}", l);
    approx_eq(u[0], RADIUS, 1.64e-7);
    approx_eq(l, 0.0, 1e-14);

    // check stats
    let stats = solver.get_stats();
    assert_eq!(stats.n_accepted, 6);
    assert_eq!(stats.n_rejected, 0);

    // plot
    if SAVE_FIGURE {
        let hh = out.get_h_values();
        let duds = out.get_duds_values(0);
        let dlds = out.get_dlds_values();
        do_plot("test_arc_circle_min_lambda", uu, ll, duds, dlds, hh);
        do_plot_stepsizes("test_arc_circle_min_lambda", hh);
    }
}

#[test]
fn test_arc_circle_max_u() {
    // system
    let (system, mut u, mut l, mut args) = Samples::circle_ul(RADIUS);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_hide_timings(true)
        .set_record_iterations_residuals(true);

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0], &[0]);

    // numerical continuation
    let status = solver
        .solve(
            &mut args,
            &mut u,
            &mut l,
            IniDir::Neg,
            Stop::MaxCompU(0, 1.3),
            &DeltaLambda::auto(0.212),
            Some(out),
        )
        .unwrap();
    assert_eq!(status, Status::Success);

    // check the results
    let uu = out.get_u_values(0);
    let ll = out.get_l_values();
    println!("u final = {}", u[0]);
    println!("λ final = {}, err = {}", l, f64::abs(l - RADIUS));
    approx_eq(u[0], 1.3, 1e-5);
    approx_eq(u[0] * u[0] + l * l, RADIUS * RADIUS, 1e-10);

    // check stats
    let stats = solver.get_stats();
    assert_eq!(stats.n_accepted, 5);
    assert_eq!(stats.n_rejected, 0);
    assert_eq!(stats.n_steps, 5);

    // plot
    if SAVE_FIGURE {
        let hh = out.get_h_values();
        let duds = out.get_duds_values(0);
        let dlds = out.get_dlds_values();
        do_plot("test_arc_circle_max_u", uu, ll, duds, dlds, hh);
        do_plot_stepsizes("test_arc_circle_max_u", hh);
    }
}

#[test]
fn test_arc_circle_min_u() {
    // system
    let (system, mut u, mut l, mut args) = Samples::circle_ul(RADIUS);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_hide_timings(true)
        .set_record_iterations_residuals(true);

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0], &[0]);

    // numerical continuation
    let status = solver
        .solve(
            &mut args,
            &mut u,
            &mut l,
            IniDir::Pos,
            Stop::MinCompU(0, 0.4),
            &DeltaLambda::auto(0.212),
            Some(out),
        )
        .unwrap();
    assert_eq!(status, Status::Success);

    // check the results
    let uu = out.get_u_values(0);
    let ll = out.get_l_values();
    println!("u final = {}", u[0]);
    println!("λ final = {:.7e}", l);
    assert!(u[0] > 0.0 && u[0] < 0.4);
    approx_eq(u[0] * u[0] + l * l, RADIUS * RADIUS, 1e-8);

    // check stats
    let stats = solver.get_stats();
    assert_eq!(stats.n_accepted, 3);
    assert_eq!(stats.n_rejected, 0);
    assert_eq!(stats.n_steps, 3);

    // plot
    if SAVE_FIGURE {
        let hh = out.get_h_values();
        let duds = out.get_duds_values(0);
        let dlds = out.get_dlds_values();
        do_plot("test_arc_circle_min_u", uu, ll, duds, dlds, hh);
        do_plot_stepsizes("test_arc_circle_min_u", hh);
    }
}

fn do_plot(name: &str, uu: &[f64], ll: &[f64], duds: &[f64], dlds: &[f64], stepsizes: &[f64]) {
    let mut fig = Figure::new(800.0, 800.0);
    let ax = fig.axes(0, 0);

    let ref_green = Color::new(0x00, 0xba, 0x7f);

    // Draw a reference circle and tangent line passing through the starting point
    ax.circle_data([0.0, 0.0], RADIUS).color(ref_green).no_fill();
    ax.polyline_data(&[[2.0, 0.0], [0.0, 2.0]]).color(ref_green);
    ax.hline(0.0).color(ref_green).solid().width(1.0);
    ax.vline(0.0).color(ref_green).solid().width(1.0);

    // There are one less arrow than points. Also, the last increment is on the
    // λ axis, i.e., it is not σ, so we cannot calculate the last arrow length.
    let na = uu.len() - 2;

    // Note that the hyperplanes are drawn for the predictor points,
    // thus, the hyperplanes do not pass through zero.
    for i in 0..na {
        let sigma = stepsizes[1 + i]; // the first stepsize is duplicated because of the initial state
        let xa = uu[i] + sigma * duds[i];
        let ya = ll[i] + sigma * dlds[i];
        let phi = f64::atan2(dlds[i], duds[i]);
        let xb = xa - f64::sin(phi);
        let yb = ya + f64::cos(phi);
        ax.ray(xa, ya, RayEndpoint::Coords(xb, yb)).dashed().color(GRAY_MID);
    }

    // Draw the state points
    ax.plot(uu, ll)
        .color(Color::new(0xd6, 0x09, 0x43))
        .marker(Marker::Circle)
        .marker_size(3.5);

    // Draw arrows
    let arrow_gray = Color::new(0x51, 0x51, 0x51);
    for i in 0..na {
        let sigma = stepsizes[1 + i]; // the first stepsize is duplicated because of the initial state
        let xf = uu[i] + sigma * duds[i];
        let yf = ll[i] + sigma * dlds[i];
        ax.annotate_arrow([uu[i], ll[i]], [xf, yf]).color(arrow_gray);
    }

    // Plot everything
    ax.labels("$u$", "$\\lambda$")
        .equal_axes(true)
        .range(-0.1, 0.1 + SQRT_2, -0.1, 0.1 + SQRT_2);
    std::fs::create_dir_all("/tmp/russell_nonlin").unwrap();
    fig.save(Path::new(&format!("/tmp/russell_nonlin/{}.svg", name))).unwrap();
}

fn do_plot_stepsizes(name: &str, stepsizes: &[f64]) {
    let hh = &stepsizes[1..]; // the first one is duplicated
    let n = hh.len();
    let x = linspace(1.0, n as f64, n);

    let mut fig = Figure::new(600.0, 400.0);
    let ax = fig.axes(0, 0);
    ax.plot(&x, hh).label("stepsize").marker(Marker::Circle).marker_size(3.5);
    ax.labels("step number", "stepsize $h$");
    std::fs::create_dir_all("/tmp/russell_nonlin").unwrap();
    fig.save(Path::new(&format!("/tmp/russell_nonlin/{}_stepsizes.svg", name))).unwrap();
}
