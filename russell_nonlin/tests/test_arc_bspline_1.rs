use figsvg::{Color, Figure, Marker, RayEndpoint, linspace};
use russell_nonlin::{Config, DeltaLambda, IniDir, Method, Output, Samples, Solver, Status, Stop};
use std::path::Path;

const SAVE_FIGURE: bool = false;

#[test]
fn test_arc_bspline_1_success() {
    let ddl = 0.0835;
    run_test("test_arc_bspline_1_success", ddl, false, Status::Success);
}

#[test]
fn test_arc_bspline_1_fail() {
    let ddl = 0.08351; // this value causes problems; Newton's method diverges
    run_test("test_arc_bspline_1_fail", ddl, false, Status::ReachedMaxIterations);
}

#[test]
fn test_arc_bspline_1_bordering() {
    let ddl = 0.0835;
    run_test("test_arc_bspline_1_bordering", ddl, true, Status::Success);
}

fn run_test(name: &str, ddl: f64, bordering: bool, expected_status: Status) {
    // nonlinear problem
    let (system, mut u, mut l, mut args) = Samples::bspline_problem_1(0.0);

    // configuration
    let mut config = Config::new();
    config.set_method(Method::Arclength);
    config
        .set_verbose(true, true, true)
        .set_bordering(bordering)
        .set_hide_timings(true)
        .set_debug_predictor(true)
        .set_log_file(&format!("/tmp/russell_nonlin/{}.txt", name));

    // define solver
    let mut solver = Solver::new(&config, system).unwrap();

    // output
    let out = &mut Output::new();
    out.set_recording(true, &[0, 1], &[0, 1]);

    // numerical continuation
    let nstep = 6;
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
    assert_eq!(status, expected_status);

    // plot
    if SAVE_FIGURE {
        // results
        let uu0 = out.get_u_values(0);
        let uu1 = out.get_u_values(1);
        let du0ds = out.get_duds_values(0);
        let du1ds = out.get_duds_values(1);
        let stepsizes = out.get_h_values(); // arclength stepsizes

        // debug data
        let (_, u0_predictor, u1_predictor) = solver.get_debug_predictor_values();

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

        // plot
        let mut fig = Figure::new(600.0, 600.0);
        let ax = fig.axes(0, 0);

        // draw hyperplanes
        let hyperplane_color = Color::new(0xd0, 0xd0, 0xd0);
        for i in 0..uu0.len() {
            let dds = stepsizes[i];
            let xa = uu0[i] + dds * du0ds[i];
            let ya = uu1[i] + dds * du1ds[i];
            let phi = f64::atan2(du1ds[i], du0ds[i]);
            let xb = xa - f64::sin(phi);
            let yb = ya + f64::cos(phi);
            ax.ray(xa, ya, RayEndpoint::Coords(xb, yb)).dashed().color(hyperplane_color);
        }

        // draw predictor points
        let magenta = Color::parse("magenta").unwrap();
        ax.scatter(&u0_predictor, &u1_predictor).marker(Marker::Star).color(magenta);

        // draw B-spline curve
        ax.plot(&xx, &yy);

        // draw numerical solution
        let green = Color::parse("green").unwrap();
        let red = Color::parse("red").unwrap();
        ax.plot(uu0, uu1)
            .label("numerical")
            .color(green)
            .marker(Marker::Circle)
            .marker_fill(red)
            .marker_edge_color(red);

        // draw tangent vectors
        for i in 0..uu0.len() {
            let dds = stepsizes[i];
            let xf = uu0[i] + dds * du0ds[i];
            let yf = uu1[i] + dds * du1ds[i];
            ax.annotate_arrow([uu0[i], uu1[i]], [xf, yf]).color(Color::BLACK);
        }

        ax.labels("$u_1$", "$u_2$").range(-0.1, 2.7, -0.1, 1.2).equal_axes(true);
        std::fs::create_dir_all("/tmp/russell_nonlin").unwrap();
        fig.save(Path::new(&format!("/tmp/russell_nonlin/{}.svg", name))).unwrap();
    }
}
