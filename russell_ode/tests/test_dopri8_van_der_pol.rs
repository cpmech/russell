use russell_lab::{Vector, approx_eq, array_approx_eq, format_fortran};
use russell_ode::{Method, OdeSolver, Output, Params, Samples};

#[test]
fn test_dopri8_van_der_pol() {
    // get the ODE system
    const EPS: f64 = 1e-3; // this problem would need many more steps with ε < 1e-3
    let (system, _, _, _, mut args) = Samples::van_der_pol(EPS, false);

    // set configuration parameters
    let mut params = Params::new(Method::DoPri8);
    params.step.h_ini = 1e-6;
    params.set_tolerances(1e-9, 1e-9, None).unwrap();

    // allocate the solver
    let mut solver = OdeSolver::new(params, system).unwrap();

    // dense output
    let mut out = Output::new();
    out.set_dense_h_out(0.1).unwrap().set_dense_recording(&[0, 1]);

    // solve the ODE system
    let mut y0 = Vector::from(&[2.0, 0.0]);
    let x0 = 0.0;
    let x1 = 2.0;
    solver.solve(&mut y0, x0, x1, None, &mut args, Some(&mut out)).unwrap();

    // get statistics
    let stat = solver.stats();

    // compare with dop853.f
    approx_eq(y0[0], 1.763234540172087E+00, 1e-13);
    approx_eq(y0[1], -8.356886819301910E-01, 1e-12);
    approx_eq(stat.h_accepted, 8.656983588595286E-04, 1e-5);

    // print dense output
    let n_dense = out.dense_x().len();
    for i in 0..n_dense {
        println!(
            "x ={:5.2}, y ={}{}",
            out.dense_x()[i],
            format_fortran(out.dense_y(0)[i]),
            format_fortran(out.dense_y(1)[i]),
        );
    }

    // compare dense output with fortran_dop853_van_der_pol.txt
    let y0_fortran = &[
        2.000000000000000E+00,
        1.931611417501184E+00,
        1.858493744364602E+00,
        1.779738552663070E+00,
        1.693630125574239E+00,
        1.597323684590663E+00,
        1.485399833444327E+00,
        1.344513388516560E+00,
        1.102733648413240E+00,
        -1.959570969570627E+00,
        -1.888370653007531E+00,
        -1.812037940682048E+00,
        -1.729133704161278E+00,
        -1.637364675331517E+00,
        -1.532633806061223E+00,
        -1.406045188743373E+00,
        -1.227570508060995E+00,
        1.986867061114394E+00,
        1.917429871210668E+00,
        1.843292936171062E+00,
        1.763234540172087E+00,
    ];
    let y1_fortran = &[
        0.000000000000000E+00,
        -7.070951240604973E-01,
        -7.571048730691862E-01,
        -8.207783428730331E-01,
        -9.059325720860119E-01,
        -1.028599021502069E+00,
        -1.229027713191856E+00,
        -1.655964097245392E+00,
        -4.482889108091831E+00,
        6.898639929483857E-01,
        7.357375003150176E-01,
        7.932568811217787E-01,
        8.685148673473582E-01,
        9.733118754352394E-01,
        1.134615914816403E+00,
        1.434684142405845E+00,
        2.379082947865465E+00,
        -6.739232474182355E-01,
        -7.162099941399320E-01,
        -7.685214701753735E-01,
        -8.356886819301910E-01,
    ];
    array_approx_eq(out.dense_y(0), y0_fortran, 1e-12);
    array_approx_eq(out.dense_y(1), y1_fortran, 5e-10);

    // print and check statistics
    println!("{}", stat.summary());
    println!("y ={}{}", format_fortran(y0[0]), format_fortran(y0[1]));
    println!("h ={}", format_fortran(stat.h_accepted));
    assert_eq!(stat.n_function, 21553 - 1); // -1 when compared with dop853
    assert_eq!(stat.n_steps, 1469);
    assert_eq!(stat.n_accepted, 1348);
    assert_eq!(stat.n_rejected, 121);
}
