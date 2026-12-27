use russell_pde::ProblemSamples;

#[test]
fn brusselator_pde_sample_has_expected_shape() {
    let (system, t0, yy0, fdm) = ProblemSamples::brusselator_pde(2e-3, 3, false, true);
    assert_eq!(system.get_ndim(), 18);
    assert_eq!(t0, 0.0);
    assert_eq!(yy0.dim(), 18);
    let _ = fdm;
}
