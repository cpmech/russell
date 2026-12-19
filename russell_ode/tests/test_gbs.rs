use std::sync::atomic::{AtomicUsize, Ordering};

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
fn test_gbs_dense_output_is_not_available() {
    let params = Params::new(Method::Gbs);
    let mut solver = OdeSolver::new(params, simple_system()).unwrap();
    let mut y = Vector::from(&[0.0]);
    let mut args = 0;
    let mut out = Output::new();
    out.set_dense_h_out(0.1).unwrap().set_dense_recording(&[0]);
    let err = solver.solve(&mut y, 0.0, 1.0, None, &mut args, Some(&mut out)).err();
    assert_eq!(err, Some("dense output is not available for the Gbs method"));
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
