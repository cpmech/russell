use super::{FnVec1Param1, FnVec1Param2, FnVec2Param2, FnVec3Param2, Transfinite2d, Transfinite3d};
use russell_lab::Vector;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

/// Provides sample transfinite mappings for testing and documentation
pub struct TransfiniteSamples {}

impl TransfiniteSamples {
    /// Generates a transfinite mapping of a quadrilateral
    ///
    /// A,B,C,D -- the four corners (counter-clockwise order)
    ///
    /// ```text
    ///             Γ3(r)
    ///           D───────C
    ///           │       │
    ///      Γ0(s)│       │Γ1(s)
    ///           │       │
    ///           A───────B
    ///             Γ2(r)
    /// ```
    ///
    /// Note that: r ϵ [-1,+1] and s ϵ [-1,+1]
    pub fn quadrilateral_2d(xa: &[f64], xb: &[f64], xc: &[f64], xd: &[f64]) -> Transfinite2d {
        let (xa_0, xa_1) = (xa[0], xa[1]);
        let (xb_0, xb_1) = (xb[0], xb[1]);
        let (xc_0, xc_1) = (xc[0], xc[1]);
        let (xd_0, xd_1) = (xd[0], xd[1]);

        let (scale0_0, scale0_1) = ((xd_0 - xa_0) / 2.0, (xd_1 - xa_1) / 2.0);
        let (scale1_0, scale1_1) = ((xc_0 - xb_0) / 2.0, (xc_1 - xb_1) / 2.0);
        let (scale2_0, scale2_1) = ((xb_0 - xa_0) / 2.0, (xb_1 - xa_1) / 2.0);
        let (scale3_0, scale3_1) = ((xc_0 - xd_0) / 2.0, (xc_1 - xd_1) / 2.0);

        let boundary_functions: Vec<FnVec1Param1> = vec![
            // Γ0(s) with s ϵ [-1,+1]
            Box::new(move |x, s| {
                x[0] = xa_0 + (1.0 + s) * scale0_0;
                x[1] = xa_1 + (1.0 + s) * scale0_1;
            }),
            // Γ1(s) with s ϵ [-1,+1]
            Box::new(move |x, s| {
                x[0] = xb_0 + (1.0 + s) * scale1_0;
                x[1] = xb_1 + (1.0 + s) * scale1_1;
            }),
            // Γ2(r) with r ϵ [-1,+1]
            Box::new(move |x, r| {
                x[0] = xa_0 + (1.0 + r) * scale2_0;
                x[1] = xa_1 + (1.0 + r) * scale2_1;
            }),
            // Γ3(r) with r ϵ [-1,+1]
            Box::new(move |x, r| {
                x[0] = xd_0 + (1.0 + r) * scale3_0;
                x[1] = xd_1 + (1.0 + r) * scale3_1;
            }),
        ];

        let deriv1_boundary_functions: Vec<FnVec1Param1> = vec![
            // dΓ0/ds
            Box::new(move |dx_ds, _| {
                dx_ds[0] = scale0_0;
                dx_ds[1] = scale0_1;
            }),
            // dΓ1/ds
            Box::new(move |dx_ds, _| {
                dx_ds[0] = scale1_0;
                dx_ds[1] = scale1_1;
            }),
            // dΓ2/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = scale2_0;
                dx_dr[1] = scale2_1;
            }),
            // dΓ3/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = scale3_0;
                dx_dr[1] = scale3_1;
            }),
        ];

        Transfinite2d::new(boundary_functions, deriv1_boundary_functions, None).unwrap()
    }

    /// Generates a transfinite mapping of a quarter of a ring centered @ (0,0)
    ///
    /// ```text
    ///      ,- ,
    ///    B3|    ' ,B1       B0(s)
    ///      |        ,       B1(s)
    ///      ''-.B0    ,      B2(r)
    ///          \      ,     B3(r)
    ///      .    |_B2__,
    ///      |←a →|
    ///      |←    b   →|
    /// ```
    ///
    /// a -- inner radius
    /// b -- outer radius
    ///
    /// The mapping is as follows:
    ///
    /// ```text
    /// Reference square [-1,+1] × [-1,+1]:
    ///             B3
    ///        ┌───────────┐
    ///        │  (YMax)   │
    ///   B0   │           │   B1
    /// (Xmin) │           │ (Xmax)
    ///        │  (Ymin)   │
    ///        └───────────┘
    ///             B2
    ///
    /// Mapped quarter ring (inner radius = a, outer radius = b):
    ///     ┌──----__
    ///     │        '*._
    ///  B3 │ (YMax)     *._
    ///     │               *.  B1 (Xmax)
    ///     └──--__           *.
    ///            '-.          *
    ///               *.         *
    ///            B0   *         *
    ///          (Xmin)  *         *
    ///                   *         *
    ///                   │  (YMin) │
    ///                   └─────────┘
    ///                        B2
    /// ```
    pub fn quarter_ring_2d(a: f64, b: f64) -> Transfinite2d {
        let boundary_functions: Vec<FnVec1Param1> = vec![
            // B0(s)
            Box::new(move |x, s| {
                let theta = PI * (1.0 + s) / 4.0;
                x[0] = a * theta.cos();
                x[1] = a * theta.sin();
            }),
            // B1(s)
            Box::new(move |x, s| {
                let theta = PI * (1.0 + s) / 4.0;
                x[0] = b * theta.cos();
                x[1] = b * theta.sin();
            }),
            // B2(r)
            Box::new(move |x, r| {
                x[0] = a + 0.5 * (1.0 + r) * (b - a);
                x[1] = 0.0;
            }),
            // B3(r)
            Box::new(move |x, r| {
                x[0] = 0.0;
                x[1] = a + 0.5 * (1.0 + r) * (b - a);
            }),
        ];

        let deriv1_boundary_functions: Vec<FnVec1Param1> = vec![
            // dB0/ds
            Box::new(move |dx_ds, s| {
                let theta = PI * (1.0 + s) / 4.0;
                dx_ds[0] = -a * theta.sin() * PI / 4.0;
                dx_ds[1] = a * theta.cos() * PI / 4.0;
            }),
            // dB1/ds
            Box::new(move |dx_ds, s| {
                let theta = PI * (1.0 + s) / 4.0;
                dx_ds[0] = -b * theta.sin() * PI / 4.0;
                dx_ds[1] = b * theta.cos() * PI / 4.0;
            }),
            // dB2/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = 0.5 * (b - a);
                dx_dr[1] = 0.0;
            }),
            // dB3/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = 0.0;
                dx_dr[1] = 0.5 * (b - a);
            }),
        ];

        let deriv2_boundary_functions: Vec<FnVec1Param1> = vec![
            // d²B0/ds²
            Box::new(move |d2x_ds2, s| {
                let theta = PI * (1.0 + s) / 4.0;
                d2x_ds2[0] = -a * theta.cos() * PI * PI / 16.0;
                d2x_ds2[1] = -a * theta.sin() * PI * PI / 16.0;
            }),
            // d²B1/ds²
            Box::new(move |d2x_ds2, s| {
                let theta = PI * (1.0 + s) / 4.0;
                d2x_ds2[0] = -b * theta.cos() * PI * PI / 16.0;
                d2x_ds2[1] = -b * theta.sin() * PI * PI / 16.0;
            }),
            // d²B2/dr²
            Box::new(move |d2x_dr2, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
            }),
            // d²B3/dr²
            Box::new(move |d2x_dr2, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
            }),
        ];

        Transfinite2d::new(boundary_functions, deriv1_boundary_functions, Some(deriv2_boundary_functions)).unwrap()
    }

    /// Generates a transfinite mapping of a half of a ring centered @ (0,0)
    ///
    /// ```text
    ///                 B1
    ///               , - - ,
    ///           , '         ' ,        B0(s)
    ///         ,       B0        ,      B1(s)
    ///        ,      .-'''-.      ,     B2(r)
    ///       ,      /       \      ,    B3(r)
    ///       ,_B3__|    .    |_B2__,
    ///                  |←a →|
    ///                  |←    b   →|
    /// ```
    ///
    /// a -- inner radius
    /// b -- outer radius
    ///
    /// The mapping is as follows:
    ///
    /// ```text
    /// Reference square [-1,+1] × [-1,+1]:
    ///             B3
    ///        ┌───────────┐
    ///        │  (YMax)   │
    ///   B0   │           │   B1
    /// (Xmin) │           │ (Xmax)
    ///        │  (Ymin)   │
    ///        └───────────┘
    ///             B2
    ///
    /// Mapped half ring (inner radius = a, outer radius = b):
    ///                  __----──-──----__
    ///              _.*'                 '*._
    ///           _.*                         *._
    ///         .*                               *.  B1 (Xmax)
    ///       .*           __--──-──--__           *.
    ///      *          .-'             '-.          *
    ///     *         .*                   *.         *
    ///    *         *                  B0   *         *
    ///   *         *                 (Xmin)  *         *
    ///  *         *                           *         *
    ///  │  (Ymax) │                           │  (YMin) │
    ///  └─────────┘                           └─────────┘
    ///       B3                                    B2
    /// ```
    pub fn half_ring_2d(a: f64, b: f64) -> Transfinite2d {
        let boundary_functions: Vec<FnVec1Param1> = vec![
            // B0(s)
            Box::new(move |x, s| {
                let theta = PI * (s + 1.0) / 2.0;
                x[0] = a * theta.cos();
                x[1] = a * theta.sin();
            }),
            // B1(s)
            Box::new(move |x, s| {
                let theta = PI * (s + 1.0) / 2.0;
                x[0] = b * theta.cos();
                x[1] = b * theta.sin();
            }),
            // B2(r)
            Box::new(move |x, r| {
                x[0] = a + (b - a) * (r + 1.0) / 2.0;
                x[1] = 0.0;
            }),
            // B3(r)
            Box::new(move |x, r| {
                x[0] = -a - (b - a) * (r + 1.0) / 2.0;
                x[1] = 0.0;
            }),
        ];

        let deriv1_boundary_functions: Vec<FnVec1Param1> = vec![
            // dB0/ds
            Box::new(move |dx_ds, s| {
                let theta = PI * (s + 1.0) / 2.0;
                dx_ds[0] = -a * theta.sin() * PI / 2.0;
                dx_ds[1] = a * theta.cos() * PI / 2.0;
            }),
            // dB1/ds
            Box::new(move |dx_ds, s| {
                let theta = PI * (s + 1.0) / 2.0;
                dx_ds[0] = -b * theta.sin() * PI / 2.0;
                dx_ds[1] = b * theta.cos() * PI / 2.0;
            }),
            // dB2/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = (b - a) / 2.0;
                dx_dr[1] = 0.0;
            }),
            // dB3/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = -(b - a) / 2.0;
                dx_dr[1] = 0.0;
            }),
        ];

        let deriv2_boundary_functions: Vec<FnVec1Param1> = vec![
            // d²B0/ds²
            Box::new(move |d2x_ds2, s| {
                let theta = PI * (s + 1.0) / 2.0;
                d2x_ds2[0] = -a * theta.cos() * PI * PI / 4.0;
                d2x_ds2[1] = -a * theta.sin() * PI * PI / 4.0;
            }),
            // d²B1/ds²
            Box::new(move |d2x_ds2, s| {
                let theta = PI * (s + 1.0) / 2.0;
                d2x_ds2[0] = -b * theta.cos() * PI * PI / 4.0;
                d2x_ds2[1] = -b * theta.sin() * PI * PI / 4.0;
            }),
            // d²B2/dr²
            Box::new(move |d2x_dr2, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
            }),
            // d²B3/dr²
            Box::new(move |d2x_dr2, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
            }),
        ];

        Transfinite2d::new(boundary_functions, deriv1_boundary_functions, Some(deriv2_boundary_functions)).unwrap()
    }

    /// Generates a transfinite mapping of a quarter of a perforated lozenge
    /// (diamond shape) centered @ (0,0)
    ///
    /// a -- inner radius
    /// b -- diagonal of lozenge (diamond)
    pub fn quarter_perforated_lozenge_2d(a: f64, b: f64) -> Transfinite2d {
        let boundary_functions: Vec<FnVec1Param1> = vec![
            // B0(s)
            Box::new(move |x, s| {
                let theta = PI * (1.0 + s) / 4.0;
                x[0] = a * theta.cos();
                x[1] = a * theta.sin();
            }),
            // B1(s)
            Box::new(move |x, s| {
                x[0] = b * 0.5 * (1.0 - s);
                x[1] = b * 0.5 * (1.0 + s);
            }),
            // B2(r)
            Box::new(move |x, r| {
                x[0] = a + 0.5 * (1.0 + r) * (b - a);
                x[1] = 0.0;
            }),
            // B3(r)
            Box::new(move |x, r| {
                x[0] = 0.0;
                x[1] = a + 0.5 * (1.0 + r) * (b - a);
            }),
        ];

        let deriv1_boundary_functions: Vec<FnVec1Param1> = vec![
            // dB0/ds
            Box::new(move |dx_ds, s| {
                let theta = PI * (1.0 + s) / 4.0;
                dx_ds[0] = -a * theta.sin() * PI / 4.0;
                dx_ds[1] = a * theta.cos() * PI / 4.0;
            }),
            // dB1/ds
            Box::new(move |dx_ds, _| {
                dx_ds[0] = -b * 0.5;
                dx_ds[1] = b * 0.5;
            }),
            // dB2/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = 0.5 * (b - a);
                dx_dr[1] = 0.0;
            }),
            // dB3/dr
            Box::new(move |dx_dr, _| {
                dx_dr[0] = 0.0;
                dx_dr[1] = 0.5 * (b - a);
            }),
        ];

        let deriv2_boundary_functions: Vec<FnVec1Param1> = vec![
            // d²B0/ds²
            Box::new(move |d2x_ds2, s| {
                let theta = PI * (1.0 + s) / 4.0;
                d2x_ds2[0] = -a * theta.cos() * PI * PI / 16.0;
                d2x_ds2[1] = -a * theta.sin() * PI * PI / 16.0;
            }),
            // d²B1/ds²
            Box::new(move |d2x_ds2, _| {
                d2x_ds2[0] = 0.0;
                d2x_ds2[1] = 0.0;
            }),
            // d²B2/dr²
            Box::new(move |d2x_dr2, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
            }),
            // d²B3/dr²
            Box::new(move |d2x_dr2, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
            }),
        ];

        Transfinite2d::new(boundary_functions, deriv1_boundary_functions, Some(deriv2_boundary_functions)).unwrap()
    }

    /// Generates a transfinite mapping of a "brick"
    pub fn brick_3d(lx: f64, ly: f64, lz: f64) -> Transfinite3d {
        let boundary_functions: Vec<FnVec1Param2> = vec![
            // B0(s,t)
            Box::new(move |x, s, t| {
                x[0] = 0.0;
                x[1] = (1.0 + s) * ly / 2.0;
                x[2] = (1.0 + t) * lz / 2.0;
            }),
            // B1(s,t)
            Box::new(move |x, s, t| {
                x[0] = lx;
                x[1] = (1.0 + s) * ly / 2.0;
                x[2] = (1.0 + t) * lz / 2.0;
            }),
            // B2(r,t)
            Box::new(move |x, r, t| {
                x[0] = (1.0 + r) * lx / 2.0;
                x[1] = 0.0;
                x[2] = (1.0 + t) * lz / 2.0;
            }),
            // B3(r,t)
            Box::new(move |x, r, t| {
                x[0] = (1.0 + r) * lx / 2.0;
                x[1] = ly;
                x[2] = (1.0 + t) * lz / 2.0;
            }),
            // B4(r,s)
            Box::new(move |x, r, s| {
                x[0] = (1.0 + r) * lx / 2.0;
                x[1] = (1.0 + s) * ly / 2.0;
                x[2] = 0.0;
            }),
            // B5(r,s)
            Box::new(move |x, r, s| {
                x[0] = (1.0 + r) * lx / 2.0;
                x[1] = (1.0 + s) * ly / 2.0;
                x[2] = lz;
            }),
        ];

        let deriv1_boundary_functions: Vec<FnVec2Param2> = vec![
            // Bd0(s,t)
            Box::new(move |dx_ds, dx_dt, _, _| {
                dx_ds[0] = 0.0;
                dx_ds[1] = ly / 2.0;
                dx_ds[2] = 0.0;
                dx_dt[0] = 0.0;
                dx_dt[1] = 0.0;
                dx_dt[2] = lz / 2.0;
            }),
            // Bd1(s,t)
            Box::new(move |dx_ds, dx_dt, _, _| {
                dx_ds[0] = 0.0;
                dx_ds[1] = ly / 2.0;
                dx_ds[2] = 0.0;
                dx_dt[0] = 0.0;
                dx_dt[1] = 0.0;
                dx_dt[2] = lz / 2.0;
            }),
            // Bd2(r,t)
            Box::new(move |dx_dr, dx_dt, _, _| {
                dx_dr[0] = lx / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_dt[0] = 0.0;
                dx_dt[1] = 0.0;
                dx_dt[2] = lz / 2.0;
            }),
            // Bd3(r,t)
            Box::new(move |dx_dr, dx_dt, _, _| {
                dx_dr[0] = lx / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_dt[0] = 0.0;
                dx_dt[1] = 0.0;
                dx_dt[2] = lz / 2.0;
            }),
            // Bd4(r,s)
            Box::new(move |dx_dr, dx_ds, _, _| {
                dx_dr[0] = lx / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_ds[0] = 0.0;
                dx_ds[1] = ly / 2.0;
                dx_ds[2] = 0.0;
            }),
            // Bd5(r,s)
            Box::new(move |dx_dr, dx_ds, _, _| {
                dx_dr[0] = lx / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_ds[0] = 0.0;
                dx_ds[1] = ly / 2.0;
                dx_ds[2] = 0.0;
            }),
        ];

        Transfinite3d::new(boundary_functions, deriv1_boundary_functions, None).unwrap()
    }

    /// Generates a transfinite mapping of a quarter of a 3d ring centered @ (0,0)
    ///
    /// a -- inner radius
    /// b -- outer radius
    /// h -- thickness along x-direction
    pub fn quarter_ring_3d(a: f64, b: f64, h: f64) -> Transfinite3d {
        let surf = Arc::new(Mutex::new(TransfiniteSamples::quarter_ring_2d(a, b)));

        let surf_0 = surf.clone();
        let surf_1 = surf.clone();
        let boundary_functions: Vec<FnVec1Param2> = vec![
            // B0(s,t)
            Box::new(move |x, s, t| {
                let mut surf = surf_0.lock().unwrap();
                let mut x2d = Vector::new(2);
                surf.point(&mut x2d, s, t);
                x[0] = 0.0;
                x[1] = x2d[0];
                x[2] = x2d[1];
            }),
            // B1(s,t)
            Box::new(move |x, s, t| {
                let mut surf = surf_1.lock().unwrap();
                let mut x2d = Vector::new(2);
                surf.point(&mut x2d, s, t);
                x[0] = h;
                x[1] = x2d[0];
                x[2] = x2d[1];
            }),
            // B2(r,t)
            Box::new(move |x, r, t| {
                let theta = (1.0 + t) * PI / 4.0;
                x[0] = (1.0 + r) * h / 2.0;
                x[1] = a * theta.cos();
                x[2] = a * theta.sin();
            }),
            // B3(r,t)
            Box::new(move |x, r, t| {
                let theta = (1.0 + t) * PI / 4.0;
                x[0] = (1.0 + r) * h / 2.0;
                x[1] = b * theta.cos();
                x[2] = b * theta.sin();
            }),
            // B4(r,s)
            Box::new(move |x, r, s| {
                x[0] = (1.0 + r) * h / 2.0;
                x[1] = a + (1.0 + s) * (b - a) / 2.0;
                x[2] = 0.0;
            }),
            // B5(r,s)
            Box::new(move |x, r, s| {
                x[0] = (1.0 + r) * h / 2.0;
                x[1] = 0.0;
                x[2] = a + (1.0 + s) * (b - a) / 2.0;
            }),
        ];

        let surf_d0 = surf.clone();
        let surf_d1 = surf.clone();
        let deriv1_boundary_functions: Vec<FnVec2Param2> = vec![
            // Bd0(s,t)
            Box::new(move |dx_ds, dx_dt, s, t| {
                let mut surf = surf_d0.lock().unwrap();
                let mut tmp = Vector::new(2);
                let mut dx_dr_2d = Vector::new(2);
                let mut dx_ds_2d = Vector::new(2);
                surf.point_and_derivs(&mut tmp, &mut dx_dr_2d, &mut dx_ds_2d, None, None, None, s, t);
                dx_ds[0] = 0.0;
                dx_ds[1] = dx_dr_2d[0];
                dx_ds[2] = dx_dr_2d[1];
                dx_dt[0] = 0.0;
                dx_dt[1] = dx_ds_2d[0];
                dx_dt[2] = dx_ds_2d[1];
            }),
            // Bd1(s,t)
            Box::new(move |dx_ds, dx_dt, s, t| {
                let mut surf = surf_d1.lock().unwrap();
                let mut tmp = Vector::new(2);
                let mut dx_dr_2d = Vector::new(2);
                let mut dx_ds_2d = Vector::new(2);
                surf.point_and_derivs(&mut tmp, &mut dx_dr_2d, &mut dx_ds_2d, None, None, None, s, t);
                dx_ds[0] = 0.0;
                dx_ds[1] = dx_dr_2d[0];
                dx_ds[2] = dx_dr_2d[1];
                dx_dt[0] = 0.0;
                dx_dt[1] = dx_ds_2d[0];
                dx_dt[2] = dx_ds_2d[1];
            }),
            // Bd2(r,t)
            Box::new(move |dx_dr, dx_dt, _, t| {
                let theta = (1.0 + t) * PI / 4.0;
                dx_dr[0] = h / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_dt[0] = 0.0;
                dx_dt[1] = -a * theta.sin() * PI / 4.0;
                dx_dt[2] = a * theta.cos() * PI / 4.0;
            }),
            // Bd3(r,t)
            Box::new(move |dx_dr, dx_dt, _, t| {
                let theta = (1.0 + t) * PI / 4.0;
                dx_dr[0] = h / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_dt[0] = 0.0;
                dx_dt[1] = -b * theta.sin() * PI / 4.0;
                dx_dt[2] = b * theta.cos() * PI / 4.0;
            }),
            // Bd4(r,s)
            Box::new(move |dx_dr, dx_ds, _, _| {
                dx_dr[0] = h / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_ds[0] = 0.0;
                dx_ds[1] = (b - a) / 2.0;
                dx_ds[2] = 0.0;
            }),
            // Bd5(r,s)
            Box::new(move |dx_dr, dx_ds, _, _| {
                dx_dr[0] = h / 2.0;
                dx_dr[1] = 0.0;
                dx_dr[2] = 0.0;
                dx_ds[0] = 0.0;
                dx_ds[1] = 0.0;
                dx_ds[2] = (b - a) / 2.0;
            }),
        ];

        let surf_dd0 = surf.clone();
        let surf_dd1 = surf.clone();
        let deriv2_boundary_functions: Vec<FnVec3Param2> = vec![
            // Bdd0(s,t)
            Box::new(move |d2x_ds2, d2x_dt2, d2x_dst, s, t| {
                let mut surf = surf_dd0.lock().unwrap();
                let mut x_tmp = Vector::new(2);
                let mut dx_dr_tmp = Vector::new(2);
                let mut dx_ds_tmp = Vector::new(2);
                let mut d2x_dr2_2d = Vector::new(2);
                let mut d2x_ds2_2d = Vector::new(2);
                let mut d2x_drs_2d = Vector::new(2);
                surf.point_and_derivs(
                    &mut x_tmp,
                    &mut dx_dr_tmp,
                    &mut dx_ds_tmp,
                    Some(&mut d2x_dr2_2d),
                    Some(&mut d2x_ds2_2d),
                    Some(&mut d2x_drs_2d),
                    s,
                    t,
                );
                d2x_ds2[0] = 0.0;
                d2x_ds2[1] = d2x_dr2_2d[0];
                d2x_ds2[2] = d2x_dr2_2d[1];

                d2x_dt2[0] = 0.0;
                d2x_dt2[1] = d2x_ds2_2d[0];
                d2x_dt2[2] = d2x_ds2_2d[1];

                d2x_dst[0] = 0.0;
                d2x_dst[1] = d2x_drs_2d[0];
                d2x_dst[2] = d2x_drs_2d[1];
            }),
            // Bdd1(s,t)
            Box::new(move |d2x_ds2, d2x_dt2, d2x_dst, s, t| {
                let mut surf = surf_dd1.lock().unwrap();
                let mut x_tmp = Vector::new(2);
                let mut dx_dr_tmp = Vector::new(2);
                let mut dx_ds_tmp = Vector::new(2);
                let mut d2x_dr2_2d = Vector::new(2);
                let mut d2x_ds_2d = Vector::new(2);
                let mut d2x_drs_2d = Vector::new(2);
                surf.point_and_derivs(
                    &mut x_tmp,
                    &mut dx_dr_tmp,
                    &mut dx_ds_tmp,
                    Some(&mut d2x_dr2_2d),
                    Some(&mut d2x_ds_2d),
                    Some(&mut d2x_drs_2d),
                    s,
                    t,
                );
                d2x_ds2[0] = 0.0;
                d2x_ds2[1] = d2x_dr2_2d[0];
                d2x_ds2[2] = d2x_dr2_2d[1];

                d2x_dt2[0] = 0.0;
                d2x_dt2[1] = d2x_ds_2d[0];
                d2x_dt2[2] = d2x_ds_2d[1];

                d2x_dst[0] = 0.0;
                d2x_dst[1] = d2x_drs_2d[0];
                d2x_dst[2] = d2x_drs_2d[1];
            }),
            // Bdd2(r,t)
            Box::new(move |d2x_dr2, d2x_dt2, d2x_drt, _, t| {
                let theta = (1.0 + t) * PI / 4.0;
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
                d2x_dr2[2] = 0.0;

                d2x_dt2[0] = 0.0;
                d2x_dt2[1] = -a * theta.cos() * PI * PI / 16.0;
                d2x_dt2[2] = -a * theta.sin() * PI * PI / 16.0;

                d2x_drt[0] = 0.0;
                d2x_drt[1] = 0.0;
                d2x_drt[2] = 0.0;
            }),
            // Bdd3(r,t)
            Box::new(move |d2x_dr2, d2x_dt2, d2x_drt, _, t| {
                let theta = (1.0 + t) * PI / 4.0;
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
                d2x_dr2[2] = 0.0;

                d2x_dt2[0] = 0.0;
                d2x_dt2[1] = -b * theta.cos() * PI * PI / 16.0;
                d2x_dt2[2] = -b * theta.sin() * PI * PI / 16.0;

                d2x_drt[0] = 0.0;
                d2x_drt[1] = 0.0;
                d2x_drt[2] = 0.0;
            }),
            // Bdd4(r,s)
            Box::new(move |d2x_dr2, d2x_ds2, d2x_drs, _, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
                d2x_dr2[2] = 0.0;

                d2x_ds2[0] = 0.0;
                d2x_ds2[1] = 0.0;
                d2x_ds2[2] = 0.0;

                d2x_drs[0] = 0.0;
                d2x_drs[1] = 0.0;
                d2x_drs[2] = 0.0;
            }),
            // Bdd5(r,s)
            Box::new(move |d2x_dr2, d2x_ds2, d2x_drs, _, _| {
                d2x_dr2[0] = 0.0;
                d2x_dr2[1] = 0.0;
                d2x_dr2[2] = 0.0;

                d2x_ds2[0] = 0.0;
                d2x_ds2[1] = 0.0;
                d2x_ds2[2] = 0.0;

                d2x_drs[0] = 0.0;
                d2x_drs[1] = 0.0;
                d2x_drs[2] = 0.0;
            }),
        ];

        Transfinite3d::new(boundary_functions, deriv1_boundary_functions, Some(deriv2_boundary_functions)).unwrap()
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::TransfiniteSamples;
    use crate::{Transfinite2d, Transfinite3d};
    use figsvg::{Axes, Axes3D, CRIMSON, FOREST, Figure, MeshStyle, STEEL_BLUE, Stroke, linspace};
    use russell_lab::{Vector, vec_approx_eq};
    use std::path::Path;

    const SAVE_FIGURE: bool = false;

    fn draw_lines_2d(ax: &mut Axes, map: &mut Transfinite2d, np: usize, dot_size: f64) {
        let mut x = Vector::new(2);
        let tt = linspace(-1.0, 1.0, np);
        // lines in r-direction
        for &s in &tt {
            let mut pts = Vec::with_capacity(np);
            for &r in &tt {
                map.point(&mut x, r, s);
                pts.push([x[0], x[1]]);
            }
            ax.polyline_data(&pts).color(STEEL_BLUE).width(0.8);
        }
        // lines in s-direction
        for &r in &tt {
            let mut pts = Vec::with_capacity(np);
            for &s in &tt {
                map.point(&mut x, r, s);
                pts.push([x[0], x[1]]);
            }
            ax.polyline_data(&pts).color(STEEL_BLUE).width(0.8);
        }
        // points at corners and center
        for (r, s) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)] {
            map.point(&mut x, r, s);
            ax.circle_data([x[0], x[1]], dot_size).color(STEEL_BLUE);
        }
    }

    fn draw_surface_lines_3d(ax: &mut Axes3D, map: &mut Transfinite3d, np: usize) {
        let mut x = Vector::new(3);
        let param = linspace(-1.0, 1.0, np);

        // surface @ r_min and r_max
        for r in [-1.0, 1.0] {
            // lines along s (varying s, fixed t)
            for &t in &param {
                let (mut xs, mut ys, mut zs) = (Vec::with_capacity(np), Vec::with_capacity(np), Vec::with_capacity(np));
                for &s in &param {
                    map.point(&mut x, r, s, t);
                    xs.push(x[0]);
                    ys.push(x[1]);
                    zs.push(x[2]);
                }
                ax.curve(&xs, &ys, &zs).color(STEEL_BLUE).width(0.8);
            }
            // lines along t (varying t, fixed s)
            for &s in &param {
                let (mut xs, mut ys, mut zs) = (Vec::with_capacity(np), Vec::with_capacity(np), Vec::with_capacity(np));
                for &t in &param {
                    map.point(&mut x, r, s, t);
                    xs.push(x[0]);
                    ys.push(x[1]);
                    zs.push(x[2]);
                }
                ax.curve(&xs, &ys, &zs).color(STEEL_BLUE).width(0.8);
            }
        }

        // surface @ s_min and s_max
        for s in [-1.0, 1.0] {
            // lines along r (varying r, fixed t)
            for &t in &param {
                let (mut xs, mut ys, mut zs) = (Vec::with_capacity(np), Vec::with_capacity(np), Vec::with_capacity(np));
                for &r in &param {
                    map.point(&mut x, r, s, t);
                    xs.push(x[0]);
                    ys.push(x[1]);
                    zs.push(x[2]);
                }
                ax.curve(&xs, &ys, &zs).color(STEEL_BLUE).width(0.8);
            }
            // lines along t (varying t, fixed r)
            for &r in &param {
                let (mut xs, mut ys, mut zs) = (Vec::with_capacity(np), Vec::with_capacity(np), Vec::with_capacity(np));
                for &t in &param {
                    map.point(&mut x, r, s, t);
                    xs.push(x[0]);
                    ys.push(x[1]);
                    zs.push(x[2]);
                }
                ax.curve(&xs, &ys, &zs).color(STEEL_BLUE).width(0.8);
            }
        }

        // surface @ t_min and t_max
        for t in [-1.0, 1.0] {
            // lines along r (varying r, fixed s)
            for &s in &param {
                let (mut xs, mut ys, mut zs) = (Vec::with_capacity(np), Vec::with_capacity(np), Vec::with_capacity(np));
                for &r in &param {
                    map.point(&mut x, r, s, t);
                    xs.push(x[0]);
                    ys.push(x[1]);
                    zs.push(x[2]);
                }
                ax.curve(&xs, &ys, &zs).color(STEEL_BLUE).width(0.8);
            }
            // lines along s (varying s, fixed r)
            for &r in &param {
                let (mut xs, mut ys, mut zs) = (Vec::with_capacity(np), Vec::with_capacity(np), Vec::with_capacity(np));
                for &s in &param {
                    map.point(&mut x, r, s, t);
                    xs.push(x[0]);
                    ys.push(x[1]);
                    zs.push(x[2]);
                }
                ax.curve(&xs, &ys, &zs).color(STEEL_BLUE).width(0.8);
            }
        }
    }

    #[test]
    fn test_draw_functions_work() {
        // np = 1 would leave every inner loop empty, so the polyline construction --
        // the part that can index a bad parametric map -- would never run
        let mut ax_2d = Axes::new();
        let mut map_2d = TransfiniteSamples::quadrilateral_2d(&[0.0, 0.0], &[1.0, 0.0], &[1.0, 1.0], &[0.0, 1.0]);
        draw_lines_2d(&mut ax_2d, &mut map_2d, 5, 0.02);

        let mut ax_3d = Axes3D::new();
        let mut map_3d = TransfiniteSamples::brick_3d(1.0, 1.0, 1.0);
        draw_surface_lines_3d(&mut ax_3d, &mut map_3d, 5);
    }

    #[test]
    fn test_quadrilateral_2d() {
        let xa = &[1.0, 0.0];
        let xb = &[6.0, 4.0];
        let xc = &[1.0, 6.0];
        let xd = &[0.0, 5.0];
        let mut map = TransfiniteSamples::quadrilateral_2d(xa, xb, xc, xd);

        let mut x = Vector::new(2);

        map.point(&mut x, -1.0, -1.0);
        vec_approx_eq(&x, xa, 1e-15);

        map.point(&mut x, 1.0, -1.0);
        vec_approx_eq(&x, xb, 1e-15);

        map.point(&mut x, 1.0, 1.0);
        vec_approx_eq(&x, xc, 1e-15);

        map.point(&mut x, -1.0, 1.0);
        vec_approx_eq(&x, xd, 1e-15);

        if SAVE_FIGURE {
            let mut ax = Axes::new();
            draw_lines_2d(&mut ax, &mut map, 21, 0.03);
            ax.range(-0.05, 6.05, -0.05, 6.05).equal_axes(true);
            std::fs::create_dir_all("/tmp/russell_pde").unwrap();
            ax.save(Path::new("/tmp/russell_pde/test_quadrilateral_2d.svg"), 600.0, 600.0).unwrap();
        }
    }

    #[test]
    fn test_quarter_ring_2d() {
        let r_in = 1.0;
        let r_out = 6.0;
        let mut map = TransfiniteSamples::quarter_ring_2d(r_in, r_out);

        let mut x = Vector::new(2);

        map.point(&mut x, -1.0, -1.0);
        vec_approx_eq(&x, &[r_in, 0.0], 1e-15);

        map.point(&mut x, 1.0, -1.0);
        vec_approx_eq(&x, &[r_out, 0.0], 1e-15);

        map.point(&mut x, 1.0, 1.0);
        vec_approx_eq(&x, &[0.0, r_out], 1e-15);

        map.point(&mut x, -1.0, 1.0);
        vec_approx_eq(&x, &[0.0, r_in], 1e-15);

        if SAVE_FIGURE {
            let mut ax = Axes::new();
            ax.circle_data([0.0, 0.0], r_in).color(CRIMSON).width(2.0);
            ax.circle_data([0.0, 0.0], r_out).color(CRIMSON).width(2.0);
            draw_lines_2d(&mut ax, &mut map, 21, 0.03);
            ax.range(-1.05, 6.5, -1.05, 6.5).equal_axes(true);
            std::fs::create_dir_all("/tmp/russell_pde").unwrap();
            ax.save(Path::new("/tmp/russell_pde/test_quarter_ring_2d.svg"), 600.0, 600.0).unwrap();
        }
    }

    #[test]
    fn test_half_ring_2d() {
        let r_in = 1.0;
        let r_out = 6.0;
        let mut map = TransfiniteSamples::half_ring_2d(r_in, r_out);

        let mut x = Vector::new(2);

        map.point(&mut x, -1.0, -1.0);
        vec_approx_eq(&x, &[r_in, 0.0], 1e-15);

        map.point(&mut x, 1.0, -1.0);
        vec_approx_eq(&x, &[r_out, 0.0], 1e-15);

        map.point(&mut x, 1.0, 1.0);
        vec_approx_eq(&x, &[-r_out, 0.0], 1e-15);

        map.point(&mut x, -1.0, 1.0);
        vec_approx_eq(&x, &[-r_in, 0.0], 1e-15);

        if SAVE_FIGURE {
            let mut ax = Axes::new();
            ax.circle_data([0.0, 0.0], r_in).color(CRIMSON).width(2.0);
            ax.circle_data([0.0, 0.0], r_out).color(CRIMSON).width(2.0);
            draw_lines_2d(&mut ax, &mut map, 41, 0.03);
            ax.range(-6.05, 6.05, -1.05, 6.5).equal_axes(true);
            std::fs::create_dir_all("/tmp/russell_pde").unwrap();
            ax.save(Path::new("/tmp/russell_pde/test_half_ring_2d.svg"), 800.0, 600.0).unwrap();
        }
    }

    #[test]
    fn test_quarter_perforated_lozenge_2d() {
        let radius = 1.0;
        let diagonal = 3.0;
        let mut map = TransfiniteSamples::quarter_perforated_lozenge_2d(radius, diagonal);

        let mut x = Vector::new(2);

        map.point(&mut x, -1.0, -1.0);
        vec_approx_eq(&x, &[radius, 0.0], 1e-15);

        map.point(&mut x, 1.0, -1.0);
        vec_approx_eq(&x, &[diagonal, 0.0], 1e-15);

        map.point(&mut x, 1.0, 1.0);
        vec_approx_eq(&x, &[0.0, diagonal], 1e-15);

        map.point(&mut x, -1.0, 1.0);
        vec_approx_eq(&x, &[0.0, radius], 1e-15);

        if SAVE_FIGURE {
            let mut ax = Axes::new();
            ax.circle_data([0.0, 0.0], radius).color(CRIMSON).width(2.0);
            draw_lines_2d(&mut ax, &mut map, 21, 0.02);
            let (xx, yy, triangles) = map.triangulate(11, 11, false, false);
            let nodes: Vec<[f64; 2]> = xx.iter().zip(yy.iter()).map(|(&x, &y)| [x, y]).collect();
            let cells: Vec<&[usize]> = triangles.iter().map(|t| t.as_slice()).collect();
            let style = MeshStyle::new()
                .element_fill(None)
                .edge_stroke(Stroke::hairline().with_color(FOREST).with_width(0.5))
                .boundary_stroke(None)
                .show_nodes(false);
            ax.mesh_2d(&nodes, &cells, style);
            ax.range(-1.05, 3.05, -1.05, 3.05).equal_axes(true);
            std::fs::create_dir_all("/tmp/russell_pde").unwrap();
            ax.save(Path::new("/tmp/russell_pde/test_quarter_perforated_lozenge_2d.svg"), 600.0, 600.0)
                .unwrap();
        }
    }

    #[test]
    fn test_brick_3d() {
        let (lx, ly, lz) = (2.0, 3.0, 4.0);
        let mut map = TransfiniteSamples::brick_3d(lx, ly, lz);

        let mut x = Vector::new(3);

        // z = 0 //////////

        map.point(&mut x, -1.0, -1.0, -1.0);
        vec_approx_eq(&x, &[0.0, 0.0, 0.0], 1e-15);

        map.point(&mut x, 1.0, -1.0, -1.0);
        vec_approx_eq(&x, &[lx, 0.0, 0.0], 1e-15);

        map.point(&mut x, 1.0, 1.0, -1.0);
        vec_approx_eq(&x, &[lx, ly, 0.0], 1e-15);

        map.point(&mut x, -1.0, 1.0, -1.0);
        vec_approx_eq(&x, &[0.0, ly, 0.0], 1e-15);

        // z = lz //////////

        map.point(&mut x, -1.0, -1.0, 1.0);
        vec_approx_eq(&x, &[0.0, 0.0, lz], 1e-15);

        map.point(&mut x, 1.0, -1.0, 1.0);
        vec_approx_eq(&x, &[lx, 0.0, lz], 1e-15);

        map.point(&mut x, 1.0, 1.0, 1.0);
        vec_approx_eq(&x, &[lx, ly, lz], 1e-15);

        map.point(&mut x, -1.0, 1.0, 1.0);
        vec_approx_eq(&x, &[0.0, ly, lz], 1e-15);

        if SAVE_FIGURE {
            let mut fig = Figure::new(800.0, 800.0);
            let ax = fig.axes_3d(0, 0);
            draw_surface_lines_3d(ax, &mut map, 11);
            ax.triad([0.0, 0.0, 4.0], 1.0);
            ax.camera(30.0, 30.0);
            std::fs::create_dir_all("/tmp/russell_pde").unwrap();
            fig.save(Path::new("/tmp/russell_pde/test_brick_3d.svg")).unwrap();
        }
    }

    #[test]
    fn test_quarter_ring_3d() {
        let r_in = 1.0;
        let r_out = 6.0;
        let thickness = 2.0;
        let mut map = TransfiniteSamples::quarter_ring_3d(r_in, r_out, thickness);

        let mut x = Vector::new(3);

        // t = -1.0 //////////

        map.point(&mut x, -1.0, -1.0, -1.0);
        vec_approx_eq(&x, &[0.0, r_in, 0.0], 1e-15);

        map.point(&mut x, 1.0, -1.0, -1.0);
        vec_approx_eq(&x, &[thickness, r_in, 0.0], 1e-15);

        map.point(&mut x, 1.0, 1.0, -1.0);
        vec_approx_eq(&x, &[thickness, r_out, 0.0], 1e-15);

        map.point(&mut x, -1.0, 1.0, -1.0);
        vec_approx_eq(&x, &[0.0, r_out, 0.0], 1e-15);

        // t = 1.0 //////////

        map.point(&mut x, -1.0, -1.0, 1.0);
        vec_approx_eq(&x, &[0.0, 0.0, r_in], 1e-15);

        map.point(&mut x, 1.0, -1.0, 1.0);
        vec_approx_eq(&x, &[thickness, 0.0, r_in], 1e-15);

        map.point(&mut x, 1.0, 1.0, 1.0);
        vec_approx_eq(&x, &[thickness, 0.0, r_out], 1e-15);

        map.point(&mut x, -1.0, 1.0, 1.0);
        vec_approx_eq(&x, &[0.0, 0.0, r_out], 1e-15);

        if SAVE_FIGURE {
            let mut fig = Figure::new(800.0, 800.0);
            let ax = fig.axes_3d(0, 0);
            draw_surface_lines_3d(ax, &mut map, 21);
            ax.triad([0.0, 0.0, r_out], 1.5);
            ax.camera(30.0, 30.0);
            std::fs::create_dir_all("/tmp/russell_pde").unwrap();
            fig.save(Path::new("/tmp/russell_pde/test_quarter_ring_3d.svg")).unwrap();
        }
    }
}
