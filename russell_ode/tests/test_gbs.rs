use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use russell_lab::{Vector, vec_approx_eq};
use russell_ode::prelude::*;
use russell_sparse::Genie;

fn simple_system<'a>() -> System<'a, NoArgs> {
    System::new(1, |f: &mut Vector, x: f64, y: &Vector, _args: &mut NoArgs| {
        f[0] = x + y[0];
        Ok(())
    })
}

fn solve_simple(tol: f64, h_equal: Option<f64>) -> (f64, Stats) {
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(tol, tol, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    solver.solve(&mut y, 0.0, 1.0, h_equal, &mut args, None).unwrap();
    (y[0], *solver.stats())
}

#[test]
fn test_gbs_simple_equation_variable_steps() {
    let exact = std::f64::consts::E - 2.0;
    let (y_6, stats_6) = solve_simple(1e-6, None);
    let (y_10, stats_10) = solve_simple(1e-10, None);
    println!("GBS monotonic test: tol=1e-6 y={:.16e}, err={:.3e}", y_6, (y_6 - exact).abs());
    println!("GBS monotonic test: tol=1e-10 y={:.16e}, err={:.3e}", y_10, (y_10 - exact).abs());
    println!("stats (tol=1e-10):\n{}", stats_10);
    assert!((y_6 - exact).abs() < 1e-6);
    assert!((y_10 - exact).abs() < 1e-9);
    assert!((y_10 - exact).abs() < (y_6 - exact).abs());
    assert!(stats_6.n_function > 0);
    assert!(stats_10.n_function > 0);
    assert!(stats_10.n_accepted > 0);
}

#[test]
fn test_gbs_simple_equation_equal_steps() {
    let exact = std::f64::consts::E - 2.0;
    let (y, stats) = solve_simple(1e-8, Some(0.05));
    println!("GBS fixed step: y={:.16e}, err={:.3e}", y, (y - exact).abs());
    println!("stats:\n{}", stats);
    assert!((y - exact).abs() < 1e-9);
    assert_eq!(stats.n_accepted, 20);
    assert_eq!(stats.n_rejected, 0);
    assert!(stats.n_function > 0);
}

#[test]
fn test_gbs_equal_steps_high_order_accuracy() {
    let exact = std::f64::consts::E - 2.0;
    let (y, stats) = solve_simple(1e-8, Some(1.0));
    println!("GBS fixed step (high order): y={:.16e}, err={:.3e}", y, (y - exact).abs());
    println!("stats:\n{}", stats);
    assert!((y - exact).abs() < 1e-8);
    assert_eq!(stats.n_accepted, 1);
    assert_eq!(stats.n_rejected, 0);
}

#[test]
fn test_gbs_arenstorf_loose_tolerance_early_termination() {
    let (system, x0, mut y0, x1, mut args, _y_ref) = Samples::arenstorf();
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-4, 1e-4, None).unwrap();
    let mut solver = OdeSolver::new(params, system).unwrap();
    solver.solve(&mut y0, x0, x1, None, &mut args, None).unwrap();
    println!("GBS Arenstorf loose: y={:?}", y0.as_data());
    println!("{}", solver.stats());
    let stats = solver.stats();
    assert!(
        stats.n_function < 2000,
        "early termination should avoid evaluating all columns every step"
    );
    assert!(stats.n_rejected < stats.n_accepted);
    assert!(y0.as_data().iter().all(|v| v.is_finite()));
}

#[test]
fn test_gbs_tighter_tolerance_gives_smaller_error() {
    let mut prev_err = f64::MAX;
    for tol in [1e-4, 1e-6, 1e-8, 1e-10] {
        let (system, x0, y0, mut args, y_ref) = Samples::brusselator_ode();
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(tol, tol, None).unwrap();
        let mut solver = OdeSolver::new(params, system).unwrap();
        let mut y = y0;
        solver.solve(&mut y, x0, 20.0, None, &mut args, None).unwrap();
        let err = (y[0] - y_ref[0]).abs().max((y[1] - y_ref[1]).abs());
        println!("GBS tolerance test: tol={:.1e}, max err={:.3e}", tol, err);
        assert!(err < prev_err, "err={:.3e} did not decrease for tol={:.1e}", err, tol);
        prev_err = err;
    }
}

#[test]
fn test_gbs_update_params_and_repeat_solve() {
    let (y_first, _) = solve_simple(1e-8, None);
    let reference = std::f64::consts::E - 2.0;
    assert!((y_first - reference).abs() < 1e-5);

    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-9, 1e-9, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut args = 0;

    let mut y = Vector::from(&[0.0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, None).unwrap();
    let y1 = y[0];
    let n1 = solver.stats().n_function;

    // repeated solve must reset the internal state and produce the same result
    let mut y = Vector::from(&[0.0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, None).unwrap();
    assert_eq!(y[0], y1);
    assert_eq!(solver.stats().n_function, n1);

    // update_params with unchanged k_max and new tolerances
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-9, 1e-9, None).unwrap();
    solver.update_params(params).unwrap();
    let mut y = Vector::from(&[0.0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, None).unwrap();
    assert_eq!(y[0], y1);

    // update_params may change k_max and the tolerances
    let mut params = Params::new(Method::Gbs);
    params.gbs.k_max = 12;
    params.set_tolerances(1e-11, 1e-11, None).unwrap();
    solver.update_params(params).unwrap();
    let mut y = Vector::from(&[0.0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, None).unwrap();
    assert!((y[0] - reference).abs() < 1e-9);

    // invalid parameters are rejected by update_params
    let mut params = Params::new(Method::Gbs);
    params.gbs.k_max = 1;
    assert!(solver.update_params(params).is_err());

    // changing the method is rejected
    let params = Params::new(Method::DoPri5);
    assert!(solver.update_params(params).is_err());
}

#[test]
fn test_gbs_dense_output_is_available() {
    let params = Params::new(Method::Gbs);
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.1).unwrap().set_dense_recording(&[0]);
    let res = solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out));
    assert_eq!(res.err(), None);
    assert!(solver.stats().n_accepted > 0);
    assert!(out.dense_x().len() > 2);
    assert_eq!(out.dense_y(0).len(), out.dense_x().len());
}

#[test]
fn test_gbs_dense_disabled_leaves_results_and_stats_unchanged() {
    let (y, stats) = solve_simple(1e-10, None);
    let exact = std::f64::consts::E - 2.0;
    assert!((y - exact).abs() < 1e-9);
    assert_eq!(stats.n_function, 215);
    assert_eq!(stats.n_steps, 7);
    assert_eq!(stats.n_accepted, 7);
    assert_eq!(stats.n_rejected, 0);

    // Output that does not request dense output must not activate the dense path
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_step_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    assert_eq!(solver.stats().n_function, stats.n_function);
    assert_eq!(solver.stats().n_steps, stats.n_steps);
    assert_eq!(solver.stats().n_accepted, stats.n_accepted);
    assert_eq!(solver.stats().n_rejected, stats.n_rejected);
}

fn solve_simple_dense(tol: f64, h_out: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(tol, tol, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(h_out).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    (y[0], out.dense_x().clone(), out.dense_y(0).clone())
}

fn simple_exact(x: f64) -> f64 {
    f64::exp(x) - x - 1.0
}

#[test]
fn test_gbs_dense_output_analytic_simple_ode() {
    let (_, xs, ys) = solve_simple_dense(1e-6, 0.05);
    assert_eq!(xs.len(), 21);
    assert_eq!(ys.len(), xs.len());
    let max_err = xs.iter().zip(ys.iter()).map(|(&x, &y)| (y - simple_exact(x)).abs()).fold(0.0, f64::max);
    assert!(max_err < 1e-5, "max dense error={:.3e}", max_err);
}

#[test]
fn test_gbs_dense_output_tolerance_tightening() {
    let (_, xs_6, ys_6) = solve_simple_dense(1e-6, 0.05);
    let (_, xs_10, ys_10) = solve_simple_dense(1e-10, 0.05);
    let err_6 = xs_6
        .iter()
        .zip(ys_6.iter())
        .map(|(&x, &y)| (y - simple_exact(x)).abs())
        .fold(0.0, f64::max);
    let err_10 = xs_10
        .iter()
        .zip(ys_10.iter())
        .map(|(&x, &y)| (y - simple_exact(x)).abs())
        .fold(0.0, f64::max);
    assert!(err_10 < 1e-8, "max dense error at tol=1e-10 is {:.3e}", err_10);
    assert!(
        err_10 < err_6,
        "dense error must decrease with tolerance: err_6={:.3e}, err_10={:.3e}",
        err_6,
        err_10
    );
}

#[test]
fn test_gbs_dense_output_custom_stations() {
    let stations = [0.13, 0.47, 0.91];
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_x_out(&stations).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    let xs = out.dense_x();
    let ys = out.dense_y(0);
    assert_eq!(xs, &vec![0.0, 0.13, 0.47, 0.91, 1.0]);
    assert_eq!(ys.len(), 5);
    for (x, y) in xs.iter().zip(ys.iter()) {
        let err = (y - simple_exact(*x)).abs();
        assert!(err < 1e-8, "dense station x={} err={:.3e}", x, err);
    }
}

#[test]
fn test_gbs_dense_output_endpoints() {
    let (y_end, xs, ys) = solve_simple_dense(1e-10, 0.05);
    assert_eq!(xs[0], 0.0);
    assert_eq!(ys[0], 0.0);
    assert_eq!(*xs.last().unwrap(), 1.0);
    assert_eq!(*ys.last().unwrap(), y_end);
    assert!(ys.iter().all(|v| v.is_finite()));
}

#[test]
fn test_gbs_dense_output_strict_tolerance_accuracy() {
    let stations: Vec<f64> = (1..=20).map(|i| i as f64 / 21.0).collect();
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_x_out(&stations).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    let xs = out.dense_x();
    let ys = out.dense_y(0);
    assert_eq!(xs.len(), 22);
    assert_eq!(ys.len(), xs.len());
    let mut max_err = 0.0_f64;
    for (x, y) in xs.iter().zip(ys.iter()) {
        max_err = f64::max(max_err, (y - simple_exact(*x)).abs());
    }
    println!("GBS strict dense accuracy: max err={:.3e}", max_err);
    assert!(max_err < 1e-8, "max err={:.3e}", max_err);
}

#[test]
fn test_gbs_dense_output_k_max_bounds() {
    for k_max in [2, 12] {
        let mut params = Params::new(Method::Gbs);
        params.gbs.k_max = k_max;
        params.set_tolerances(1e-8, 1e-8, None).unwrap();
        let mut solver = OdeSolver::new(params, simple_system()).unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut args = 0;
        let mut out = Output::new();
        out.set_dense_h_out(0.1).unwrap().set_dense_recording(&[0]);
        let res = solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out));
        assert_eq!(res.err(), None, "k_max={}", k_max);
        let xs = out.dense_x();
        let ys = out.dense_y(0);
        assert_eq!(xs.len(), 11, "k_max={}", k_max);
        assert_eq!(ys.len(), 11, "k_max={}", k_max);
        assert_eq!(ys[0], 0.0);
        assert_eq!(*ys.last().unwrap(), y[0]);
        assert!(ys.iter().all(|v| v.is_finite()));
        let max_err = xs
            .iter()
            .zip(ys.iter())
            .map(|(&x, &v)| (v - simple_exact(x)).abs())
            .fold(0.0_f64, f64::max);
        println!("GBS dense k_max={}: max err={:.3e}", k_max, max_err);
        assert!(max_err < 1e-7, "k_max={} max err={:.3e}", k_max, max_err);
    }
}

#[test]
fn test_gbs_dense_output_with_rejections() {
    let (system, x0, mut y0, mut args, y_ref) = Samples::brusselator_ode();
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, system).unwrap();
    let mut out = Output::new();
    out.set_dense_h_out(2.0).unwrap().set_dense_recording(&[0, 1]);
    solver.solve(&mut y0, x0, 20.0, None, &mut args, Some(&mut out)).unwrap();
    let stats_dense = *solver.stats();
    assert!(stats_dense.n_rejected > 0);
    let xs = out.dense_x();
    let ys0 = out.dense_y(0);
    let ys1 = out.dense_y(1);
    assert_eq!(xs.len(), 11);
    assert_eq!(ys0.len(), 11);
    assert_eq!(ys1.len(), 11);
    assert!(ys0.iter().all(|v| v.is_finite()));
    assert!(ys1.iter().all(|v| v.is_finite()));
    assert_eq!(*ys0.last().unwrap(), y0[0]);
    assert_eq!(*ys1.last().unwrap(), y0[1]);
    vec_approx_eq(&y0, &y_ref, 1e-7);

    // Dense output may tighten steps via interpolation-error control, so compare within tolerance
    let (system_plain, x0_plain, mut y0_plain, mut args_plain, _) = Samples::brusselator_ode();
    let mut params_plain = Params::new(Method::Gbs);
    params_plain.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver_plain = OdeSolver::new(params_plain, system_plain).unwrap();
    solver_plain.solve(&mut y0_plain, x0_plain, 20.0, None, &mut args_plain, None).unwrap();
    assert!((y0[0] - y0_plain[0]).abs() < 1e-8);
    assert!((y0[1] - y0_plain[1]).abs() < 1e-8);
    assert!(stats_dense.n_steps >= solver_plain.stats().n_steps);
}

#[test]
fn test_gbs_dense_output_interpolation_error_control() {
    let exact = |x: f64| f64::exp(x) - x - 1.0;

    // Plain solve accepts the large initial step
    let mut params_plain = Params::new(Method::Gbs);
    params_plain.set_tolerances(1e-10, 1e-10, None).unwrap();
    params_plain.step.h_ini = 2.0;
    let mut solver_plain = OdeSolver::new(params_plain, simple_system()).unwrap();
    let mut y_plain = Vector::from(&[0.0]);
    let mut args_plain = 0;
    solver_plain.solve(&mut y_plain, 0.0, 2.0, None, &mut args_plain, None).unwrap();
    let stats_plain = *solver_plain.stats();
    assert_eq!(stats_plain.n_rejected, 0);

    // Dense solve rejects the first step because the interpolation error is too large
    let mut params_dense = Params::new(Method::Gbs);
    params_dense.set_tolerances(1e-10, 1e-10, None).unwrap();
    params_dense.step.h_ini = 2.0;
    let mut solver_dense = OdeSolver::new(params_dense, simple_system()).unwrap();
    let mut y_dense = Vector::from(&[0.0]);
    let mut args_dense = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.1).unwrap().set_dense_recording(&[0]);
    out.set_step_recording(&[0]);
    solver_dense.solve(&mut y_dense, 0.0, 2.0, None, &mut args_dense, Some(&mut out)).unwrap();
    let stats_dense = *solver_dense.stats();
    assert!(
        stats_dense.n_steps > stats_plain.n_steps,
        "dense steps={} plain steps={}",
        stats_dense.n_steps,
        stats_plain.n_steps
    );
    assert!(stats_dense.n_accepted > stats_plain.n_accepted);
    // First-step dense rejection uses h_dense, not the m_first_reject=0.1 shortcut
    assert!(out.step_x()[1] > 0.2, "first accepted step={}", out.step_x()[1]);
    // Dense output accuracy is controlled
    let max_err = out
        .dense_x()
        .iter()
        .zip(out.dense_y(0).iter())
        .map(|(&x, &v)| (v - exact(x)).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "GBS dense error control: rejected={}, first_h={}, max_err={:.3e}, final_err={:.3e}",
        stats_dense.n_rejected,
        out.step_x()[1],
        max_err,
        (y_dense[0] - exact(2.0)).abs()
    );
    assert!(max_err < 5e-8, "max dense error={:.3e}", max_err);
    assert!(out.dense_y(0).iter().all(|v| v.is_finite()));
    assert_eq!(*out.dense_y(0).last().unwrap(), y_dense[0]);
    assert!((y_dense[0] - exact(2.0)).abs() < 1e-8);
    assert!((y_dense[0] - y_plain[0]).abs() < 1e-8);
}

#[test]
fn test_gbs_dense_output_fixed_step_ignores_interpolation_error_control() {
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.5).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 2.0, Some(2.0), &mut args, Some(&mut out)).unwrap();
    let stats = *solver.stats();
    assert_eq!(stats.n_accepted, 1);
    assert_eq!(stats.n_rejected, 0);
    assert_eq!(out.dense_x().len(), 5);
    assert!(out.dense_y(0).iter().all(|v| v.is_finite()));
    assert_eq!(*out.dense_y(0).last().unwrap(), y[0]);
}

#[test]
fn test_gbs_dense_output_fixed_step() {
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-8, 1e-8, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.025).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, Some(0.05), &mut args, Some(&mut out)).unwrap();
    assert_eq!(solver.stats().n_accepted, 20);
    assert_eq!(solver.stats().n_rejected, 0);
    let xs = out.dense_x();
    let ys = out.dense_y(0);
    assert_eq!(xs.len(), 41);
    assert_eq!(ys.len(), 41);
    assert_eq!(ys[0], 0.0);
    assert_eq!(*ys.last().unwrap(), y[0]);
    let max_err = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &v)| (v - simple_exact(x)).abs())
        .fold(0.0_f64, f64::max);
    println!("GBS fixed-step dense max err={:.3e}", max_err);
    assert!(max_err < 1e-7, "max err={:.3e}", max_err);
}

#[test]
fn test_gbs_dense_output_fixed_step_rejected_fallback() {
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-14, 1e-14, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_x_out(&[0.25, 0.5, 0.75]).unwrap().set_dense_recording(&[0]);
    let res = solver.solve(&mut y, 0.0, 1.0, Some(0.5), &mut args, Some(&mut out));
    assert_eq!(res.err(), None);
    assert_eq!(solver.stats().n_accepted, 2);
    assert_eq!(solver.stats().n_rejected, 0);
    let xs = out.dense_x();
    let ys = out.dense_y(0);
    assert_eq!(xs, &vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    assert_eq!(ys.len(), 5);
    assert!(ys.iter().all(|v| v.is_finite()));
    assert_eq!(ys[0], 0.0);
    assert_eq!(*ys.last().unwrap(), y[0]);
    assert!(ys[1].abs() > 1e-12, "dense output should be populated after step_rejected fallback");
}

#[test]
fn test_gbs_dense_output_callback() {
    let data = Arc::new(Mutex::new(Vec::<(f64, f64)>::new()));
    let data_cb = data.clone();
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.25).unwrap();
    out.set_dense_callback(move |_stats: &Stats, _h: f64, x: f64, y: &Vector, _args: &mut NoArgs| {
        data_cb.lock().unwrap().push((x, y[0]));
        Ok(false)
    });
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    let records = data.lock().unwrap();
    assert_eq!(records.len(), 5);
    let expected_x = [0.0, 0.25, 0.5, 0.75, 1.0];
    for (idx, (x, v)) in records.iter().enumerate() {
        assert!((x - expected_x[idx]).abs() < 1e-15);
        assert!(v.is_finite());
        let err = (v - simple_exact(*x)).abs();
        assert!(err < 1e-7, "callback station x={} err={:.3e}", x, err);
    }
    assert_eq!(records[4].1, y[0]);
}

#[test]
fn test_gbs_dense_output_repeat_and_toggle() {
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut args = 0;

    // Dense solve
    let mut y = Vector::from(&[0.0]);
    let mut out1 = Output::new();
    out1.set_dense_h_out(0.1).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out1)).unwrap();
    let y_dense1 = y[0];
    let stats_dense1 = *solver.stats();
    let xs1 = out1.dense_x().clone();
    let ys1 = out1.dense_y(0).clone();

    // Solve without requesting dense output (only step recording)
    let mut y = Vector::from(&[0.0]);
    let mut out_plain = Output::new();
    out_plain.set_step_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out_plain)).unwrap();
    let y_plain = y[0];
    let stats_plain = *solver.stats();
    assert!((y_plain - y_dense1).abs() < 1e-10, "plain={:.16e} dense={:.16e}", y_plain, y_dense1);
    assert!(stats_plain.n_function < stats_dense1.n_function);
    assert_eq!(out_plain.step_x().len(), stats_plain.n_accepted + 1);

    // Dense solve again: reset/re-enable must restore the same dense output
    let mut y = Vector::from(&[0.0]);
    let mut out2 = Output::new();
    out2.set_dense_h_out(0.1).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out2)).unwrap();
    let y_dense2 = y[0];
    let stats_dense2 = *solver.stats();
    assert_eq!(y_dense2, y_dense1);
    assert_eq!(stats_dense2.n_steps, stats_dense1.n_steps);
    assert_eq!(stats_dense2.n_accepted, stats_dense1.n_accepted);
    assert_eq!(stats_dense2.n_rejected, stats_dense1.n_rejected);
    assert_eq!(stats_dense2.n_function, stats_dense1.n_function);
    assert_eq!(out2.dense_x(), &xs1);
    assert_eq!(out2.dense_y(0), &ys1);
}

#[test]
fn test_gbs_dense_output_f_error_at_endpoint() {
    let make_params = || {
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1e-8, 1e-8, None).unwrap();
        params
    };

    // Calibrate the total number of function evaluations; the last call is the dense endpoint derivative
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = calls.clone();
    let system = System::new(1, move |f: &mut Vector, x: f64, y: &Vector, _args: &mut NoArgs| {
        calls_cb.fetch_add(1, Ordering::Relaxed);
        f[0] = x + y[0];
        Ok(())
    });
    let mut solver = OdeSolver::new(make_params(), system).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.2).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    let total = calls.load(Ordering::Relaxed);
    let stats_ref = *solver.stats();
    assert!(total > 0);

    let calls2 = Arc::new(AtomicUsize::new(0));
    let calls2_cb = calls2.clone();
    let system2 = System::new(1, move |f: &mut Vector, x: f64, y: &Vector, _args: &mut NoArgs| {
        let n = calls2_cb.fetch_add(1, Ordering::Relaxed) + 1;
        if n == total {
            return Err("f failed at dense endpoint");
        }
        f[0] = x + y[0];
        Ok(())
    });
    let mut solver2 = OdeSolver::new(make_params(), system2).unwrap();
    let mut y2 = Vector::from(&[0.0]);
    let mut args2 = 0;
    let mut out2 = Output::new();
    out2.set_dense_h_out(0.2).unwrap().set_dense_recording(&[0]);
    let res = solver2.solve(&mut y2, 0.0, 1.0, None, &mut args2, Some(&mut out2));
    assert_eq!(res.err(), Some("f failed at dense endpoint"));
    assert_eq!(calls2.load(Ordering::Relaxed), total);
    assert_eq!(solver2.stats().n_steps, stats_ref.n_steps);
    assert_eq!(solver2.stats().n_accepted, stats_ref.n_accepted);
}

#[test]
fn test_gbs_dense_output_non_finite_coefficient_returns_error() {
    let make_params = || {
        let mut params = Params::new(Method::Gbs);
        params.set_tolerances(1e-8, 1e-8, None).unwrap();
        params
    };

    // Calibrate total calls so the NaN occurs only at the dense endpoint derivative
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = calls.clone();
    let system = System::new(1, move |f: &mut Vector, x: f64, y: &Vector, _args: &mut NoArgs| {
        calls_cb.fetch_add(1, Ordering::Relaxed);
        f[0] = x + y[0];
        Ok(())
    });
    let mut solver = OdeSolver::new(make_params(), system).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.2).unwrap().set_dense_recording(&[0]);
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).unwrap();
    let total = calls.load(Ordering::Relaxed);
    let stats_ref = *solver.stats();
    assert!(total > 0);

    let calls2 = Arc::new(AtomicUsize::new(0));
    let calls2_cb = calls2.clone();
    let system2 = System::new(1, move |f: &mut Vector, x: f64, y: &Vector, _args: &mut NoArgs| {
        let n = calls2_cb.fetch_add(1, Ordering::Relaxed) + 1;
        if n == total {
            f[0] = f64::NAN;
        } else {
            f[0] = x + y[0];
        }
        Ok(())
    });
    let mut solver2 = OdeSolver::new(make_params(), system2).unwrap();
    let mut y2 = Vector::from(&[0.0]);
    let mut args2 = 0;
    let mut out2 = Output::new();
    out2.set_dense_h_out(0.2).unwrap().set_dense_recording(&[0]);
    let res = solver2.solve(&mut y2, 0.0, 1.0, None, &mut args2, Some(&mut out2));
    assert_eq!(res.err(), Some("an element of the vector is either infinite or NaN"));
    assert_eq!(calls2.load(Ordering::Relaxed), total);
    assert_eq!(solver2.stats().n_steps, stats_ref.n_steps);
    assert_eq!(solver2.stats().n_accepted, stats_ref.n_accepted);
}

#[test]
fn test_gbs_mass_matrix_is_rejected() {
    let (system, _, _, _, _) = Samples::simple_system_with_mass_matrix(false, Genie::Iterative);
    let params = Params::new(Method::Gbs);
    let err = OdeSolver::new(params, system).err();
    assert_eq!(err, Some("the method must be Radau5 for systems with a mass matrix"));
}

#[test]
fn test_gbs_brusselator_ode() {
    let (system, x0, mut y0, mut args, y_ref) = Samples::brusselator_ode();
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, system).unwrap();
    solver.solve(&mut y0, x0, 20.0, None, &mut args, None).unwrap();
    println!("GBS Brusselator: y={:?}", y0.as_data());
    println!("GBS Brusselator reference: y_ref={:?}", y_ref.as_data());
    println!("{}", solver.stats());
    vec_approx_eq(&y0, &y_ref, 1e-7);
}

#[test]
fn test_gbs_arenstorf() {
    let (system, x0, mut y0, x1, mut args, y_ref) = Samples::arenstorf();
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-12, 1e-12, None).unwrap();
    let mut solver = OdeSolver::new(params, system).unwrap();
    solver.solve(&mut y0, x0, x1, None, &mut args, None).unwrap();
    println!("GBS Arenstorf: y={:?}", y0.as_data());
    println!("GBS Arenstorf reference: y_ref={:?}", y_ref.as_data());
    println!("{}", solver.stats());
    vec_approx_eq(&y0, &y_ref, 1e-7);
}

#[test]
fn test_gbs_van_der_pol() {
    let epsilon = 1.0;
    let x0 = 0.0;
    let x1 = 2.0;

    // reference solution from DoPri8 with tight tolerances
    let (system_ref, _, mut y_ref, _, mut args_ref) = Samples::van_der_pol(epsilon, false);
    let mut params_ref = Params::new(Method::DoPri8);
    params_ref.set_tolerances(1e-12, 1e-12, None).unwrap();
    let mut solver_ref = OdeSolver::new(params_ref, system_ref).unwrap();
    solver_ref.solve(&mut y_ref, x0, x1, None, &mut args_ref, None).unwrap();

    // GBS solution
    let (system, _, mut y, _, mut args) = Samples::van_der_pol(epsilon, false);
    let mut params = Params::new(Method::Gbs);
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, system).unwrap();
    solver.solve(&mut y, x0, x1, None, &mut args, None).unwrap();
    println!("GBS Van der Pol: y={:?}", y.as_data());
    println!("GBS Van der Pol ref (DoPri8): y_ref={:?}", y_ref.as_data());
    println!("{}", solver.stats());
    vec_approx_eq(&y, &y_ref, 1e-7);
}

#[test]
fn test_gbs_k_max_bounds_work() {
    let exact = std::f64::consts::E - 2.0;
    for k_max in [2, 12] {
        let mut params = Params::new(Method::Gbs);
        params.gbs.k_max = k_max;
        params.set_tolerances(1e-9, 1e-9, None).unwrap();
        let mut solver = OdeSolver::new(params, simple_system()).unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut args = 0;
        solver.solve(&mut y, 0.0, 1.0, None, &mut args, None).unwrap();
        assert!((y[0] - exact).abs() < 1e-8, "k_max={} err={:.3e}", k_max, (y[0] - exact).abs());
    }
}

#[test]
fn test_gbs_equal_steps_accepts_large_error() {
    let (y, stats) = solve_simple(1e-14, Some(0.5));
    println!("GBS equal steps with huge error: y={:.16e}, stats:\n{}", y, stats);
    assert!(y.is_finite());
    assert_eq!(stats.n_accepted, 2);
    assert_eq!(stats.n_rejected, 0);
}

#[test]
fn test_gbs_f_function_error_is_propagated() {
    for fail_at in [1usize, 2, 3, 5, 10] {
        let count = AtomicUsize::new(0);
        let system = System::new(1, move |f: &mut Vector, x: f64, y: &Vector, _args: &mut NoArgs| {
            let n = count.fetch_add(1, Ordering::Relaxed) + 1;
            if n == fail_at {
                return Err("f failed");
            }
            f[0] = x + y[0];
            Ok(())
        });
        let params = Params::new(Method::Gbs);
        let mut solver = OdeSolver::new(params, system).unwrap();
        let mut y = Vector::from(&[0.0]);
        let mut args = 0;
        let res = solver.solve(&mut y, 0.0, 1.0, None, &mut args, None);
        assert_eq!(res.err(), Some("f failed"), "fail_at={}", fail_at);
    }
}

#[test]
fn test_gbs_non_finite_solution_is_captured() {
    let system = System::new(1, |f: &mut Vector, _x: f64, _y: &Vector, _args: &mut NoArgs| {
        f[0] = f64::NAN;
        Ok(())
    });
    let params = Params::new(Method::Gbs);
    let mut solver = OdeSolver::new(params, system).unwrap();
    let mut y = Vector::from(&[1.0]);
    let mut args = 0;
    let res = solver.solve(&mut y, 0.0, 1.0, None, &mut args, None);
    assert_eq!(res.err(), Some("an element of the vector is either infinite or NaN"));
}

#[test]
fn test_gbs_max_steps_is_captured() {
    let mut params = Params::new(Method::Gbs);
    params.step.n_step_max = 1;
    params.set_tolerances(1e-12, 1e-12, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let res = solver.solve(&mut y, 0.0, 1.0, None, &mut args, None);
    assert_eq!(res.err(), Some("variable stepping did not converge"));
}

#[test]
fn test_gbs_debug_output_runs() {
    let mut params = Params::new(Method::Gbs);
    params.debug = true;
    params.set_tolerances(1e-10, 1e-10, None).unwrap();
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    solver.solve(&mut y, 0.0, 1.0, None, &mut args, None).unwrap();
    assert!(solver.stats().n_accepted > 0);
}
