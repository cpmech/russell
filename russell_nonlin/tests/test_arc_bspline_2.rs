use figsvg::{Color, Figure, Marker, linspace};
use russell_nonlin::{Config, DeltaLambda, IniDir, Method, Output, Samples, Solver, Status, Stop};
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_arc_bspline_2_default() {
    run_test("test_arc_bspline_2_default", false, None, 98, 0, Status::Success);
}

#[test]
fn test_arc_bspline_2_custom() {
    run_test("test_arc_bspline_2_custom", false, Some(0.2), 34, 1, Status::Success);
}

#[test]
fn test_arc_bspline_2_bordering() {
    run_test("test_arc_bspline_2_bordering", true, Some(0.2), 34, 1, Status::Success);
}

fn run_test(name: &str, bordering: bool, tol: Option<f64>, expected_n_accepted: usize, expected_n_rejected: usize, expected_status: Status) {
    // nonlinear problem
    let (system, mut u, mut l, mut args) = Samples::bspline_problem_1(1.5);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_hide_timings(true)
        .set_bordering(bordering)
        .set_log_file(&format!("/tmp/russell_nonlin/{}.txt", name))
        .set_record_iterations_residuals(true)
        .set_n_cont_delta_divergence_max(1);
    if let Some(t) = tol {
        config.set_tg_control_tol(t);
    }

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0, 1], &[0, 1]);

    // numerical continuation
    let status = solver
        .solve(
            &mut args,
            &mut u,
            &mut l,
            IniDir::Pos,
            Stop::MaxLambda(1.0),
            &DeltaLambda::auto(0.007),
            Some(out),
        )
        .unwrap();
    assert_eq!(status, expected_status);

    // check statistics
    let stats = solver.get_stats();
    assert_eq!(stats.n_accepted, expected_n_accepted);
    assert_eq!(stats.n_rejected, expected_n_rejected);
    assert_eq!(stats.n_steps, expected_n_accepted + expected_n_rejected);

    // plot
    if SAVE_FIGURE {
        // results
        let uu0 = out.get_u_values(0);
        let uu1 = out.get_u_values(1);

        // draw B-spline curve
        let n_station = 201;
        let stations = linspace(0.0, 1.0, n_station);
        let mut xx = vec![0.0; stations.len()];
        let mut yy = vec![0.0; stations.len()];
        for i in 0..n_station {
            args.bspline.calc_point(&mut args.coords, stations[i], false).unwrap();
            xx[i] = args.coords[0];
            yy[i] = args.coords[1];
        }

        let green = Color::parse("green").unwrap();
        let red = Color::parse("red").unwrap();
        let mut fig = Figure::new(600.0, 600.0);
        let ax = fig.axes(0, 0);
        ax.plot(&xx, &yy);
        ax.plot(uu0, uu1)
            .label("numerical")
            .color(green)
            .marker(Marker::Circle)
            .marker_size(3.5)
            .marker_fill(red)
            .marker_edge_color(red);
        ax.labels("$u_1$", "$u_2$").range(-0.1, 2.7, -0.1, 1.2).equal_axes(true);
        std::fs::create_dir_all("/tmp/russell_nonlin").unwrap();
        fig.save(Path::new(&format!("/tmp/russell_nonlin/{}.svg", name))).unwrap();
    }
}
