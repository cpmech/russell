use russell_lab::{Vector, approx_eq};
use russell_ode::prelude::*;

fn linear_system<'a>() -> System<'a, u8> {
    System::new(1, |f: &mut Vector, _x: f64, _y: &Vector, _args: &mut u8| {
        f[0] = 1.0;
        Ok(())
    })
}

fn new_solver<'a>(method: Method, system: System<'a, u8>) -> OdeSolver<'a, u8> {
    let mut params = Params::new(method);
    if method == Method::Radau5 {
        params.newton.use_numerical_jacobian = true;
    }
    OdeSolver::new(params, system).unwrap()
}

#[test]
fn terminal_event_stops_at_rising_root() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5)
            .with_direction(EventDirection::Rising)
            .with_terminal(true)
            .with_name("midpoint"),
    );

    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();

    approx_eq(y[0], 0.5, 1e-11);
    assert_eq!(events.hits().len(), 1);
    let hit = &events.hits()[0];
    assert_eq!(hit.index, 0);
    assert_eq!(hit.name.as_deref(), Some("midpoint"));
    assert_eq!(hit.direction, EventDirection::Rising);
    assert!(hit.terminal);
    approx_eq(hit.x, 0.5, 1e-11);
    approx_eq(hit.y[0], 0.5, 1e-11);
    assert!(events.terminated());
}

#[test]
fn nonterminal_event_records_hit_and_continues() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|_x: f64, y: &Vector, _args: &u8| y[0] - 0.25)
            .with_direction(EventDirection::Rising)
            .with_terminal(false),
    );

    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();

    approx_eq(y[0], 1.0, 1e-12);
    assert_eq!(events.hits().len(), 1);
    let hit = &events.hits()[0];
    assert!(!hit.terminal);
    assert_eq!(hit.name, None);
    approx_eq(hit.x, 0.25, 1e-11);
    approx_eq(hit.y[0], 0.25, 1e-11);
    assert!(!events.terminated());
}

#[test]
fn direction_filter_ignores_wrong_way_crossings() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut falling: Events<u8> = Events::new();
    falling.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_direction(EventDirection::Falling));
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut falling).unwrap();
    assert!(falling.hits().is_empty());
    approx_eq(y[0], 1.0, 1e-12);

    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut any: Events<u8> = Events::new();
    any.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_direction(EventDirection::Any));
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut any).unwrap();
    assert_eq!(any.hits().len(), 1);
    approx_eq(any.hits()[0].x, 0.5, 1e-11);
}

#[test]
fn initial_zero_is_ignored() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|_x: f64, y: &Vector, _args: &u8| y[0]).with_direction(EventDirection::Rising));
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert!(events.hits().is_empty());
}

#[test]
fn fixed_step_mode_supports_events() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.55).with_terminal(true));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.2), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 0.55, 1e-11);
    approx_eq(y[0], 0.55, 1e-11);
}

#[test]
fn nonempty_events_reject_methods_without_dense_output() {
    let params = Params::new(Method::BwEuler);
    let mut solver = OdeSolver::new(params, linear_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5));
    let err = solver.solve_with_events(&mut y, 0.0, 0.5, None, &mut args, None, &mut events).err();
    assert_eq!(err, Some("event detection requires dense output (use DoPri5, DoPri8, Gbs, or Radau5)"));

    let params = Params::new(Method::BwEuler);
    let mut solver = OdeSolver::new(params, linear_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut empty: Events<u8> = Events::new();
    solver.solve_with_events(&mut y, 0.0, 0.5, None, &mut args, None, &mut empty).unwrap();
    approx_eq(y[0], 0.5, 1e-1);
}

#[test]
fn all_dense_methods_support_events() {
    for method in [Method::DoPri5, Method::DoPri8, Method::Gbs, Method::Radau5] {
        let mut solver = new_solver(method, linear_system());
        let mut y = Vector::from(&[0.0]);
        let mut args: u8 = 0;
        let mut events: Events<u8> = Events::new();
        events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_terminal(true));
        solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
        assert_eq!(events.hits().len(), 1, "method {:?}", method);
        approx_eq(events.hits()[0].x, 0.5, 1e-9);
        approx_eq(y[0], 0.5, 1e-9);
    }
}

#[test]
fn multiple_crossings_in_one_step_are_recorded_chronologically() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| f64::sin(10.0 * x)).with_direction(EventDirection::Any));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.5), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 3);
    let expected = [
        core::f64::consts::PI / 10.0,
        2.0 * core::f64::consts::PI / 10.0,
        3.0 * core::f64::consts::PI / 10.0,
    ];
    for (hit, x) in events.hits().iter().zip(expected) {
        approx_eq(hit.x, x, 1e-3);
    }
}

#[test]
fn tangent_interior_zero_does_not_trigger() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| (x - 0.5) * (x - 0.5)));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.2), &mut args, None, &mut events)
        .unwrap();
    assert!(events.hits().is_empty());
}

#[test]
fn nonfinite_event_value_returns_error() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| if x > 0.5 { f64::NAN } else { -1.0 }));
    let err = solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).err();
    assert_eq!(err, Some("event function returned a non-finite value"));
}

#[test]
fn invalid_event_tolerance_is_rejected() {
    for tol in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut solver = new_solver(Method::DoPri5, linear_system());
        let mut y = Vector::from(&[0.0]);
        let mut args: u8 = 0;
        let mut events: Events<u8> = Events::new();
        events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_tol(tol));
        let err = solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).err();
        assert_eq!(err, Some("event time tolerance must be finite and > 0"));
    }
}

#[test]
fn events_reuse_clears_hits_and_reads_args() {
    let system = System::new(1, |f: &mut Vector, _x: f64, _y: &Vector, _args: &mut f64| {
        f[0] = 1.0;
        Ok(())
    });
    let mut solver = OdeSolver::new(Params::new(Method::DoPri5), system).unwrap();
    let mut args: f64 = 0.5;
    let mut events: Events<f64> = Events::new();
    events.add(Event::new(|_x: f64, y: &Vector, args: &f64| y[0] - *args).with_terminal(true));

    let mut y = Vector::from(&[0.0]);
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(y[0], 0.5, 1e-11);

    let mut y = Vector::from(&[0.0]);
    solver.solve_with_events(&mut y, 0.0, 0.4, None, &mut args, None, &mut events).unwrap();
    assert!(events.hits().is_empty());
    approx_eq(y[0], 0.4, 1e-11);
}

#[test]
fn simultaneous_events_are_recorded_in_registration_order_and_stop() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5)
            .with_terminal(false)
            .with_name("first"),
    );
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5)
            .with_terminal(true)
            .with_name("second"),
    );
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 2);
    assert_eq!(events.hits()[0].index, 0);
    assert_eq!(events.hits()[1].index, 1);
    assert!(events.hits()[1].terminal);
    approx_eq(y[0], 0.5, 1e-11);
}

#[test]
fn output_sees_truncated_terminal_event_step_and_dense_values() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_terminal(true));

    let mut out = Output::new();
    out.set_step_recording(&[0]);
    out.set_dense_h_out(0.25).unwrap().set_dense_recording(&[0]);

    solver
        .solve_with_events(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out), &mut events)
        .unwrap();
    approx_eq(y[0], 0.5, 1e-11);
    let step_x = out.step_x();
    let step_y = out.step_y(0);
    assert!(!step_x.is_empty());
    approx_eq(*step_x.last().unwrap(), 0.5, 1e-11);
    approx_eq(*step_y.last().unwrap(), 0.5, 1e-11);
    let dense_x = out.dense_x();
    let dense_y = out.dense_y(0);
    assert_eq!(dense_x.len(), 3);
    assert_eq!(dense_y.len(), 3);
    approx_eq(dense_x[0], 0.0, 1e-12);
    approx_eq(dense_x[1], 0.25, 1e-12);
    approx_eq(dense_x[2], 0.5, 1e-12);
    approx_eq(dense_y[0], 0.0, 1e-9);
    approx_eq(dense_y[1], 0.25, 1e-9);
    approx_eq(dense_y[2], 0.5, 1e-9);
}

#[test]
fn output_writes_count_files_on_terminal_event() {
    struct RemoveDirOnDrop(std::path::PathBuf);
    impl Drop for RemoveDirOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // Use the OS temp directory on native targets and a cleaned-up relative path on WASI
    // (where only the current directory is preopened).
    #[cfg(not(target_os = "wasi"))]
    let dir = std::env::temp_dir().join("russell_ode_events_count");
    #[cfg(target_os = "wasi")]
    let dir = std::path::PathBuf::from(".tmp_russell_ode_events_count");

    let _cleanup = RemoveDirOnDrop(dir.clone());
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let step_key = dir.join("step").to_string_lossy().into_owned();
    let dense_key = dir.join("dense").to_string_lossy().into_owned();

    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_terminal(true));

    let mut out = Output::new();
    out.set_step_recording(&[0])
        .set_step_file_writing(&step_key)
        .set_dense_h_out(0.25)
        .unwrap()
        .set_dense_recording(&[0])
        .set_dense_file_writing(&dense_key)
        .unwrap();

    solver
        .solve_with_events(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out), &mut events)
        .unwrap();
    assert_eq!(out.dense_x().len(), 3);
    assert_eq!(out.dense_y(0).len(), 3);
    assert_eq!(
        russell_ode::OutCount::read_json(&format!("{}_count.json", step_key)).unwrap().n,
        out.step_x().len()
    );
    assert_eq!(russell_ode::OutCount::read_json(&format!("{}_count.json", dense_key)).unwrap().n, 3);
}

#[test]
fn falling_direction_detects_falling_crossing() {
    let system = System::new(1, |f: &mut Vector, _x: f64, _y: &Vector, _args: &mut u8| {
        f[0] = -1.0;
        Ok(())
    });
    let mut solver = new_solver(Method::DoPri5, system);
    let mut y = Vector::from(&[1.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|_x: f64, y: &Vector, _args: &u8| y[0] - 0.5)
            .with_direction(EventDirection::Falling)
            .with_terminal(true),
    );
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 1);
    assert_eq!(events.hits()[0].direction, EventDirection::Falling);
    approx_eq(events.hits()[0].x, 0.5, 1e-11);
    approx_eq(y[0], 0.5, 1e-11);
}

#[test]
fn explicit_time_tolerance_is_used() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_tol(1e-10).with_terminal(true));
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    approx_eq(events.hits()[0].x, 0.5, 1e-10);
    approx_eq(y[0], 0.5, 1e-10);
}

#[test]
fn events_after_terminal_event_are_not_recorded() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.25).with_terminal(false));
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_terminal(true));
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.75).with_terminal(false));
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 2);
    assert_eq!(events.hits()[0].index, 0);
    assert_eq!(events.hits()[1].index, 1);
    approx_eq(events.hits()[0].x, 0.25, 1e-11);
    approx_eq(events.hits()[1].x, 0.5, 1e-11);
    approx_eq(y[0], 0.5, 1e-11);
}

#[test]
fn endpoint_root_is_reported_once() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 0.5, 1e-12);
    approx_eq(events.hits()[0].y[0], 0.5, 1e-12);
    approx_eq(y[0], 1.0, 1e-12);
}

#[test]
fn events_metadata_helpers_work() {
    let mut events: Events<u8> = Events::default();
    assert!(events.is_empty());
    assert_eq!(events.len(), 0);
    assert!(!events.terminated());
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x));
    assert!(!events.is_empty());
    assert_eq!(events.len(), 1);
    events.reset_hits();
    assert!(events.hits().is_empty());
}

#[test]
fn fixed_step_terminal_event_output_uses_truncated_step() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.55).with_terminal(true));

    let mut out = Output::new();
    out.set_step_recording(&[0]);

    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.2), &mut args, Some(&mut out), &mut events)
        .unwrap();
    approx_eq(y[0], 0.55, 1e-11);
    let step_x = out.step_x();
    let step_h = out.step_h();
    assert_eq!(step_x.len(), 4);
    approx_eq(*step_x.last().unwrap(), 0.55, 1e-11);
    approx_eq(*step_h.last().unwrap(), 0.15, 1e-11);
}

#[test]
fn identically_zero_event_is_ignored() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|_x: f64, _y: &Vector, _args: &u8| 0.0));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.5), &mut args, None, &mut events)
        .unwrap();
    assert!(events.hits().is_empty());
    approx_eq(y[0], 1.0, 1e-12);
}

#[test]
fn extreme_scaled_event_functions_are_supported() {
    for scale in [1e-12, 1e-9, 1e12, 1e160] {
        let mut solver = new_solver(Method::DoPri5, linear_system());
        let mut y = Vector::from(&[0.0]);
        let mut args: u8 = 0;
        let mut events: Events<u8> = Events::new();
        events.add(Event::new(move |x: f64, _y: &Vector, _args: &u8| scale * (x - 0.5)).with_terminal(true));
        solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
        assert_eq!(events.hits().len(), 1, "scale = {:e}", scale);
        approx_eq(events.hits()[0].x, 0.5, 1e-11);
        approx_eq(y[0], 0.5, 1e-11);
    }
}

#[test]
fn endpoint_tangent_zero_does_not_trigger() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| (x - 0.5) * (x - 0.5)).with_terminal(true));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.5), &mut args, None, &mut events)
        .unwrap();
    assert!(events.hits().is_empty());
    assert!(!events.terminated());
    approx_eq(y[0], 1.0, 1e-12);
}

#[test]
fn simultaneous_terminal_first_sets_terminated() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5)
            .with_terminal(true)
            .with_name("terminal"),
    );
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5)
            .with_terminal(false)
            .with_name("observer"),
    );
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 2);
    assert!(events.hits()[0].terminal);
    assert!(!events.hits()[1].terminal);
    assert!(events.terminated());
    approx_eq(y[0], 0.5, 1e-11);
}

#[test]
fn first_variable_step_terminal_event_updates_stats() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 2.5e-5).with_terminal(true));
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 2.5e-5, 1e-12);
    approx_eq(solver.stats().h_accepted, events.hits()[0].x, 1e-12);
    assert_eq!(solver.stats().n_accepted, 1);
}

#[test]
fn fixed_step_terminal_endpoint_root_is_reported_without_extra_step() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_terminal(true));

    let mut out = Output::new();
    out.set_step_recording(&[0]);

    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, Some(&mut out), &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 0.5, 1e-12);
    approx_eq(y[0], 0.5, 1e-12);
    assert_eq!(solver.stats().n_accepted, 2);
    assert_eq!(solver.stats().n_rejected, 0);
    assert_eq!(solver.stats().n_steps, 3);
    assert_eq!(out.step_x().len(), 3);
    approx_eq(*out.step_x().last().unwrap(), 0.5, 1e-12);
    approx_eq(*out.step_y(0).last().unwrap(), 0.5, 1e-12);
}

#[test]
fn final_endpoint_zero_is_not_reported() {
    for crossing in [true, false] {
        let mut solver = new_solver(Method::DoPri5, linear_system());
        let mut y = Vector::from(&[0.0]);
        let mut args: u8 = 0;
        let mut events: Events<u8> = Events::new();
        events.add(Event::new(
            move |x: f64, _y: &Vector, _args: &u8| {
                if crossing { x - 1.0 } else { (x - 1.0) * (x - 1.0) }
            },
        ));
        solver
            .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, None, &mut events)
            .unwrap();
        assert!(events.hits().is_empty());
        approx_eq(y[0], 1.0, 1e-12);
    }
}

#[test]
fn variable_step_boundary_terminal_event_rolls_back_stats() {
    // Find the exact endpoint of the first adaptive accepted step without events.
    let mut probe = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut out = Output::new();
    out.set_step_recording(&[0]);
    probe.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    let first_step_end = out.step_x()[1];

    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(move |x: f64, _y: &Vector, _args: &u8| first_step_end - x).with_terminal(true));
    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, first_step_end, 1e-14);
    approx_eq(y[0], first_step_end, 1e-14);
    assert_eq!(solver.stats().n_accepted, 1);
    assert_eq!(solver.stats().n_rejected, 0);
    assert_eq!(solver.stats().n_steps, 2);
    assert!(events.terminated());
}

#[test]
fn pending_boundary_survives_zero_plateau_step() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| {
        if x < 0.25 {
            0.25 - x
        } else if x <= 0.5 {
            0.0
        } else {
            0.25 - x
        }
    }));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 0.25, 1e-12);
    approx_eq(events.hits()[0].y[0], 0.25, 1e-12);
    approx_eq(y[0], 1.0, 1e-12);
}

#[test]
fn extreme_asymmetric_scaled_event_function_is_supported() {
    for huge_left in [true, false] {
        let mut solver = new_solver(Method::DoPri5, linear_system());
        let mut y = Vector::from(&[0.0]);
        let mut args: u8 = 0;
        let mut events: Events<u8> = Events::new();
        events.add(
            Event::new(move |x: f64, _y: &Vector, _args: &u8| {
                let d = x - 0.5;
                let scale = if (x < 0.5) == huge_left { 1e300 } else { 1e-300 };
                scale * d
            })
            .with_terminal(true),
        );
        solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
        assert_eq!(events.hits().len(), 1);
        approx_eq(events.hits()[0].x, 0.5, 1e-10);
        approx_eq(y[0], 0.5, 1e-10);
    }
}

#[test]
fn events_reuse_across_dimensions_resizes_cache_and_resets_hits() {
    let mut solver1 = new_solver(Method::DoPri5, linear_system());
    let mut y1 = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|_x: f64, y: &Vector, _args: &u8| y[0] - 0.5).with_terminal(true));
    solver1.solve_with_events(&mut y1, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 0.5, 1e-11);

    let system2 = System::new(2, |f: &mut Vector, _x: f64, _y: &Vector, _args: &mut u8| {
        f[0] = 1.0;
        f[1] = 1.0;
        Ok(())
    });
    let mut solver2 = new_solver(Method::DoPri5, system2);
    let mut y2 = Vector::from(&[0.0, 0.0]);
    solver2.solve_with_events(&mut y2, 0.0, 1.0, None, &mut args, None, &mut events).unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 0.5, 1e-11);
    approx_eq(events.hits()[0].y[1], 0.5, 1e-11);
    approx_eq(y2[1], 0.5, 1e-11);
}

#[test]
fn final_endpoint_zero_can_be_reported_by_opt_in() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 1.0)
            .with_terminal(true)
            .with_report_final_endpoint(true),
    );
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, 1.0, 1e-12);
    approx_eq(events.hits()[0].y[0], 1.0, 1e-12);
    approx_eq(y[0], 1.0, 1e-12);
    assert!(events.terminated());
}

#[test]
fn nonfinite_event_at_step_start_errors() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|_x: f64, _y: &Vector, _args: &u8| f64::NAN));
    let err = solver.solve_with_events(&mut y, 0.0, 1.0, Some(0.5), &mut args, None, &mut events).err();
    assert_eq!(err, Some("event function returned a non-finite value"));
}

#[test]
fn near_start_interior_terminal_root_is_not_rolled_back() {
    let target = 0.25 + 1e-16;
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(move |x: f64, _y: &Vector, _args: &u8| x - target).with_terminal(true));
    let mut out = Output::new();
    out.set_step_recording(&[0]);
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, Some(&mut out), &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(events.hits()[0].x, target, 1e-15);
    approx_eq(y[0], target, 1e-15);
    assert_eq!(solver.stats().n_accepted, 2);
    assert_eq!(out.step_x().len(), 3);
    approx_eq(*out.step_x().last().unwrap(), target, 1e-15);
}

#[test]
fn nonfinite_event_after_terminal_root_is_ignored() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.25).with_terminal(true));
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| if x > 0.4 { f64::NAN } else { x - 0.1 }));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.5), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 2);
    assert_eq!(events.hits()[0].index, 1);
    approx_eq(events.hits()[0].x, 0.1, 1e-12);
    assert_eq!(events.hits()[1].index, 0);
    approx_eq(events.hits()[1].x, 0.25, 1e-12);
    approx_eq(y[0], 0.25, 1e-12);
}

#[test]
fn nonfinite_event_before_terminal_root_still_errors() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.75).with_terminal(true));
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| if x > 0.4 { f64::NAN } else { 1.0 }));
    let err = solver.solve_with_events(&mut y, 0.0, 1.0, Some(1.0), &mut args, None, &mut events).err();
    assert_eq!(err, Some("event function returned a non-finite value"));
}

#[test]
fn tiny_step_crossing_does_not_fail_brent_bracket_guard() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    let target = 0.3e-14;
    events.add(Event::new(move |x: f64, _y: &Vector, _args: &u8| x - target).with_terminal(true));
    solver
        .solve_with_events(&mut y, 0.0, 1.0e-14, Some(1.0e-14), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    let hit_x = events.hits()[0].x;
    assert!(hit_x >= 0.25e-14 && hit_x <= 0.3125e-14);
    approx_eq(y[0], hit_x, 1e-18);
}

#[test]
fn nonfinite_during_refinement_after_terminal_root_is_ignored() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.3).with_terminal(true));
    events.add(Event::new(
        |x: f64, _y: &Vector, _args: &u8| {
            if (x - 0.53).abs() < 0.005 { f64::NAN } else { x - 0.53 }
        },
    ));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(1.0), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    assert_eq!(events.hits()[0].index, 0);
    approx_eq(events.hits()[0].x, 0.3, 1e-11);
    approx_eq(y[0], 0.3, 1e-11);
    assert!(events.terminated());
}

#[test]
fn valid_hits_before_refinement_nonfinite_error_are_preserved() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.25));
    events.add(Event::new(
        |x: f64, _y: &Vector, _args: &u8| {
            if (x - 0.53).abs() < 0.005 { f64::NAN } else { x - 0.53 }
        },
    ));
    let err = solver.solve_with_events(&mut y, 0.0, 1.0, Some(1.0), &mut args, None, &mut events).err();
    assert_eq!(err, Some("event function returned a non-finite value"));
    assert_eq!(events.hits().len(), 1);
    assert_eq!(events.hits()[0].index, 0);
    approx_eq(events.hits()[0].x, 0.25, 1e-11);
}

#[test]
fn simultaneous_grouping_does_not_chain_through_wide_tolerance() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.25).with_terminal(true).with_tol(0.01));
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.3125).with_tol(0.2).with_name("wide"));
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.375).with_tol(0.01).with_name("far"));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(1.0), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 2);
    assert_eq!(events.hits()[0].index, 0);
    assert_eq!(events.hits()[1].index, 1);
    approx_eq(y[0], 0.25, 1e-11);
}

#[test]
fn simultaneous_terminal_group_stops_at_earliest_root() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5625)
            .with_terminal(true)
            .with_tol(0.08),
    );
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_terminal(true).with_tol(0.08));
    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(1.0), &mut args, None, &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 2);
    assert_eq!(events.hits()[0].index, 0);
    assert_eq!(events.hits()[1].index, 1);
    approx_eq(events.hits()[0].x, 0.5625, 1e-12);
    approx_eq(events.hits()[1].x, 0.5, 1e-12);
    approx_eq(y[0], 0.5, 1e-12);
}

#[test]
fn output_truncates_dense_values_on_boundary_terminal_event() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.5).with_terminal(true));

    let mut out = Output::new();
    out.set_step_recording(&[0]);
    out.set_dense_h_out(0.25).unwrap().set_dense_recording(&[0]);

    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, Some(&mut out), &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    approx_eq(y[0], 0.5, 1e-12);
    assert_eq!(solver.stats().n_accepted, 2);
    assert_eq!(out.step_x().len(), 3);
    assert_eq!(out.dense_x().len(), 3);
    assert_eq!(out.dense_y(0).len(), 3);
    approx_eq(out.dense_x()[2], 0.5, 1e-12);
    approx_eq(out.dense_y(0)[2], 0.5, 1e-9);
}

#[test]
fn nonfinite_during_refinement_before_terminal_root_in_same_bracket_errors() {
    // Single step [0, 1] has scan subinterval [0.5, 0.5625].
    // Event 0 has a terminal root at x = 0.55.
    // Event 1 brackets [0.5, 0.5625] with opposite signs at the scan endpoints, but returns NaN
    // at x = 0.53125 (< 0.55) during Brent refinement, so the solve must return an error.
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(Event::new(|x: f64, _y: &Vector, _args: &u8| x - 0.55).with_terminal(true));
    events.add(Event::new(
        |x: f64, _y: &Vector, _args: &u8| {
            if (x - 0.53125).abs() < 0.005 { f64::NAN } else { x - 0.53125 }
        },
    ));
    let err = solver.solve_with_events(&mut y, 0.0, 1.0, Some(1.0), &mut args, None, &mut events).err();
    assert_eq!(err, Some("event function returned a non-finite value"));
}

#[test]
fn final_endpoint_terminal_event_preserves_final_dense_station() {
    let mut solver = new_solver(Method::DoPri5, linear_system());
    let mut y = Vector::from(&[0.0]);
    let mut args: u8 = 0;
    let mut events: Events<u8> = Events::new();
    events.add(
        Event::new(|x: f64, _y: &Vector, _args: &u8| x - 1.0)
            .with_terminal(true)
            .with_report_final_endpoint(true),
    );

    let mut out = Output::new();
    out.set_step_recording(&[0]);
    out.set_dense_h_out(0.25).unwrap().set_dense_recording(&[0]);

    solver
        .solve_with_events(&mut y, 0.0, 1.0, Some(0.25), &mut args, Some(&mut out), &mut events)
        .unwrap();
    assert_eq!(events.hits().len(), 1);
    assert!(events.terminated());
    approx_eq(events.hits()[0].x, 1.0, 1e-12);
    assert_eq!(out.dense_x().len(), 5);
    assert_eq!(out.dense_y(0).len(), 5);
    approx_eq(out.dense_x()[4], 1.0, 1e-12);
    approx_eq(out.dense_y(0)[4], 1.0, 1e-9);
}
