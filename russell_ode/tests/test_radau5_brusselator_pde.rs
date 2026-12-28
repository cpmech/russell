use figsvg::{Figure, STEEL_BLUE, TERRACOTTA};
use russell_lab::algo::num_jacobian;
use russell_lab::{Vector, approx_eq, mat_approx_eq};
use russell_ode::{Method, OdeSolver, Params, System};
use russell_sparse::{CooMatrix, Sym};
use serde::Deserialize;
use std::{
    env,
    fs::{self, File},
    io::BufReader,
    path::Path,
};

const SAVE_FIGURE: bool = false;

/// Compact, allocation-free 2D uniform finite-difference discretization of the Brusselator PDE.
///
/// Approximates the reaction-diffusion system:
///
/// ```text
/// ∂u                         ⎛ ∂²u   ∂²u ⎞
/// ——— = 1 - 4.4 u + u² v + α ⎜ ——— + ——— ⎟ + I(t, x, y)
/// ∂t                         ⎝ ∂x²   ∂y² ⎠
///
/// ∂v                         ⎛ ∂²v   ∂²v ⎞
/// ——— =     3.4 u - u² v + α ⎜ ——— + ——— ⎟
/// ∂t                         ⎝ ∂x²   ∂y² ⎠
/// ```
///
/// * First book (`second_book = false`, Hairer-Nørsett-Wanner Vol. I Eqs. 10.10-10.14):
///   homogeneous Neumann BCs on `[0, 1]²` (`h = 1 / (n - 1)`), `I(t, x, y) = 0`,
///   `u(0, x, y) = 0.5 + y`, `v(0, x, y) = 1 + 5 x`.
/// * Second book (`second_book = true`, Hairer-Wanner Vol. II Eqs. 10.15-10.16):
///   periodic BCs on the unit torus `[0, 1)²` (`h = 1 / n`),
///   `I(t, x, y) = 5` if `(x - 0.3)² + (y - 0.6)² ≤ 0.1²` and `t ≥ 1.1`,
///   `u(0, x, y) = 22 y (1 - y)^(3/2)`, `v(0, x, y) = 27 x (1 - x)^(3/2)`.
#[derive(Clone, Copy)]
struct BrusselatorFdm2d {
    n: usize,
    h: f64,
    c: f64, // alpha / h^2
    second_book: bool,
    ignore_diffusion: bool,
}

impl BrusselatorFdm2d {
    fn new(alpha: f64, npoint: usize, second_book: bool, ignore_diffusion: bool) -> Self {
        assert!(npoint >= 2, "npoint must be >= 2");
        let h = if second_book {
            1.0 / (npoint as f64)
        } else {
            1.0 / ((npoint - 1) as f64)
        };
        BrusselatorFdm2d {
            n: npoint,
            h,
            c: alpha / (h * h),
            second_book,
            ignore_diffusion,
        }
    }

    #[inline]
    fn ndim(&self) -> usize {
        2 * self.n * self.n
    }

    #[inline]
    fn jac_nnz(&self) -> usize {
        let n = self.n;
        let s = n * n;
        if self.ignore_diffusion {
            4 * s
        } else if self.second_book {
            if n == 2 { 8 * s } else { 12 * s }
        } else {
            12 * s - 8 * n
        }
    }

    #[inline]
    fn neighbors(&self, i: usize, j: usize) -> (usize, usize, usize, usize) {
        let n = self.n;
        let (i_lef, i_rig, j_bot, j_top) = if self.second_book {
            (
                if i > 0 { i - 1 } else { n - 1 },
                if i + 1 < n { i + 1 } else { 0 },
                if j > 0 { j - 1 } else { n - 1 },
                if j + 1 < n { j + 1 } else { 0 },
            )
        } else {
            (
                if i > 0 { i - 1 } else { 1 },
                if i + 1 < n { i + 1 } else { n - 2 },
                if j > 0 { j - 1 } else { 1 },
                if j + 1 < n { j + 1 } else { n - 2 },
            )
        };
        let row = j * n;
        (row + i_lef, row + i_rig, j_bot * n + i, j_top * n + i)
    }

    fn rhs(&self, f: &mut Vector, t: f64, yy: &Vector) {
        let n = self.n;
        let s = n * n;
        let c = self.c;
        let u = &yy.as_data()[..s];
        let v = &yy.as_data()[s..2 * s];
        let (fu, fv) = f.as_mut_data().split_at_mut(s);
        for j in 0..n {
            let y = (j as f64) * self.h;
            let row = j * n;
            for i in 0..n {
                let m = row + i;
                let um = u[m];
                let vm = v[m];
                let u2v = um * um * vm;
                let mut du = 1.0 - 4.4 * um + u2v;
                let mut dv = 3.4 * um - u2v;
                if !self.ignore_diffusion {
                    let (lef, rig, bot, top) = self.neighbors(i, j);
                    du += c * (u[lef] + u[rig] + u[bot] + u[top] - 4.0 * um);
                    dv += c * (v[lef] + v[rig] + v[bot] + v[top] - 4.0 * vm);
                }
                if self.second_book && t >= 1.1 {
                    let x = (i as f64) * self.h;
                    let dx = x - 0.3;
                    let dy = y - 0.6;
                    if dx * dx + dy * dy <= 0.01 + 1e-12 {
                        du += 5.0;
                    }
                }
                fu[m] = du;
                fv[m] = dv;
            }
        }
    }

    fn jacobian(&self, jj: &mut CooMatrix, aa: f64, yy: &Vector) {
        let n = self.n;
        let s = n * n;
        let c = self.c;
        let diag_lap = if self.ignore_diffusion { 0.0 } else { -4.0 * c };
        let ac = aa * c;
        let ac2 = 2.0 * ac;
        let u = &yy.as_data()[..s];
        let v = &yy.as_data()[s..2 * s];
        jj.reset();
        let mut nnz_count = 0;
        for j in 0..n {
            let row = j * n;
            for i in 0..n {
                let m = row + i;
                let um = u[m];
                let vm = v[m];
                let um2 = um * um;
                let two_uv = 2.0 * um * vm;
                jj.put(m, m, aa * (-4.4 + two_uv + diag_lap)).unwrap();
                jj.put(m, s + m, aa * um2).unwrap();
                jj.put(s + m, m, aa * (3.4 - two_uv)).unwrap();
                jj.put(s + m, s + m, aa * (-um2 + diag_lap)).unwrap();
                nnz_count += 4;
                if !self.ignore_diffusion {
                    let (lef, rig, bot, top) = self.neighbors(i, j);
                    if lef == rig {
                        jj.put(m, lef, ac2).unwrap();
                        jj.put(s + m, s + lef, ac2).unwrap();
                        nnz_count += 2;
                    } else {
                        jj.put(m, lef, ac).unwrap();
                        jj.put(m, rig, ac).unwrap();
                        jj.put(s + m, s + lef, ac).unwrap();
                        jj.put(s + m, s + rig, ac).unwrap();
                        nnz_count += 4;
                    }
                    if bot == top {
                        jj.put(m, bot, ac2).unwrap();
                        jj.put(s + m, s + bot, ac2).unwrap();
                        nnz_count += 2;
                    } else {
                        jj.put(m, bot, ac).unwrap();
                        jj.put(m, top, ac).unwrap();
                        jj.put(s + m, s + bot, ac).unwrap();
                        jj.put(s + m, s + top, ac).unwrap();
                        nnz_count += 4;
                    }
                }
            }
        }
        assert_eq!(nnz_count, self.jac_nnz());
    }

    fn initial_values(&self) -> Vector {
        let n = self.n;
        let s = n * n;
        let mut yy0 = Vector::new(2 * s);
        for j in 0..n {
            let y = (j as f64) * self.h;
            let row = j * n;
            for i in 0..n {
                let x = (i as f64) * self.h;
                let m = row + i;
                if self.second_book {
                    yy0[m] = 22.0 * y * f64::powf(1.0 - y, 1.5);
                    yy0[s + m] = 27.0 * x * f64::powf(1.0 - x, 1.5);
                } else {
                    yy0[m] = 0.5 + y;
                    yy0[s + m] = 1.0 + 5.0 * x;
                }
            }
        }
        yy0
    }

    #[allow(dead_code)]
    fn for_each_coord(&self, mut callback: impl FnMut(usize, f64, f64)) {
        for j in 0..self.n {
            let y = (j as f64) * self.h;
            let row = j * self.n;
            for i in 0..self.n {
                callback(row + i, (i as f64) * self.h, y);
            }
        }
    }
}

fn brusselator_pde(
    alpha: f64,
    npoint: usize,
    second_book: bool,
    ignore_diffusion: bool,
) -> (System<'static, BrusselatorFdm2d>, f64, Vector, BrusselatorFdm2d) {
    let fdm = BrusselatorFdm2d::new(alpha, npoint, second_book, ignore_diffusion);
    let mut system = System::new(fdm.ndim(), |f, t, yy, args: &mut BrusselatorFdm2d| {
        args.rhs(f, t, yy);
        Ok(())
    });
    system
        .set_jacobian(Some(fdm.jac_nnz()), Sym::No, |jj, aa, _t, yy, args: &mut BrusselatorFdm2d| {
            args.jacobian(jj, aa, yy);
            Ok(())
        })
        .unwrap();
    let yy0 = fdm.initial_values();
    (system, 0.0, yy0, fdm)
}

#[test]
fn brusselator_pde_no_diffusion_jacobian_works() {
    let jac_alpha = 2.0;
    let fdm = BrusselatorFdm2d::new(2e-3, 3, false, true);
    let y0 = fdm.initial_values();
    let mut jj = CooMatrix::new(fdm.ndim(), fdm.ndim(), fdm.jac_nnz(), Sym::No).unwrap();
    fdm.jacobian(&mut jj, jac_alpha, &y0);
    let mut args = fdm;
    let num = num_jacobian(fdm.ndim(), 0.0, &y0, jac_alpha, &mut args, |f, t, y, a| {
        a.rhs(f, t, y);
        Ok(())
    })
    .unwrap();
    mat_approx_eq(&jj.as_dense(), &num, 1e-11);
}

#[test]
fn brusselator_pde_neumann_jacobian_works() {
    let jac_alpha = 2.0;
    let fdm = BrusselatorFdm2d::new(2e-3, 3, false, false);
    let y0 = fdm.initial_values();
    let mut jj = CooMatrix::new(fdm.ndim(), fdm.ndim(), fdm.jac_nnz(), Sym::No).unwrap();
    fdm.jacobian(&mut jj, jac_alpha, &y0);
    let mut args = fdm;
    let num = num_jacobian(fdm.ndim(), 0.0, &y0, jac_alpha, &mut args, |f, t, y, a| {
        a.rhs(f, t, y);
        Ok(())
    })
    .unwrap();
    mat_approx_eq(&jj.as_dense(), &num, 1e-11);
}

#[test]
fn brusselator_pde_periodic_2nd_jacobian_works() {
    for npoint in [2, 6] {
        let fdm = BrusselatorFdm2d::new(0.1, npoint, true, false);
        let y0 = fdm.initial_values();
        for t in [0.9, 1.2] {
            let jac_alpha = 2.0;
            let mut jj = CooMatrix::new(fdm.ndim(), fdm.ndim(), fdm.jac_nnz(), Sym::No).unwrap();
            fdm.jacobian(&mut jj, jac_alpha, &y0);
            let mut args = fdm;
            let num = num_jacobian(fdm.ndim(), t, &y0, jac_alpha, &mut args, |f, x, y, a| {
                a.rhs(f, x, y);
                Ok(())
            })
            .unwrap();
            mat_approx_eq(&jj.as_dense(), &num, 1e-9);
        }
    }
}

#[test]
fn test_radau5_brusselator_pde() {
    // get ODE system
    let alpha = 2e-3;
    let npoint = 9;
    let (system, t0, mut yy0, mut args) = brusselator_pde(alpha, npoint, false, false);

    // final time
    let t1 = 0.1;

    // set configuration parameters
    let mut params = Params::new(Method::Radau5);
    params.set_tolerances(1e-3, 1e-3, None).unwrap();

    // allocate the solver
    let mut solver = OdeSolver::new(params, system).unwrap();

    // solve the ODE system
    let yy = &mut yy0;
    solver.solve(yy, t0, t1, None, &mut args, None).unwrap();

    // get statistics
    let stat = solver.stats();
    println!("{}", stat);
    assert_eq!(stat.n_function, 24);

    // check results at middle node
    let ij_mid = (npoint - 1) / 2; // i or j indices of middle node
    let m_mid = ij_mid + ij_mid * npoint; // vector index of middle node
    let s = npoint * npoint;
    let ndim = 2 * s;
    let uu = &yy.as_data()[0..s];
    let vv = &yy.as_data()[s..ndim];
    let math = ReferenceData::read("data/reference/brusselator_pde_2d_n9_mathematica.json");
    approx_eq(uu[m_mid], math.uu[ij_mid][ij_mid], 1e-7);
    approx_eq(vv[m_mid], math.vv[ij_mid][ij_mid], 1e-7);

    if SAVE_FIGURE {
        fs::create_dir_all("/tmp/russell_ode").unwrap();
        let plot = |v_field: bool| {
            let mut grid_x = vec![vec![0.0; npoint]; npoint];
            let mut grid_y = vec![vec![0.0; npoint]; npoint];
            let mut grid_z = vec![vec![0.0; npoint]; npoint];
            args.for_each_coord(|m, x, y| {
                let row = m / npoint;
                let col = m % npoint;
                grid_x[col][row] = x;
                grid_y[col][row] = y;
                if v_field {
                    let s = npoint * npoint;
                    grid_z[col][row] = yy[s + m];
                } else {
                    grid_z[col][row] = yy[m];
                }
            });
            let z_ref = if v_field { &math.vv } else { &math.uu };
            let field = if v_field { "v" } else { "u" };
            let field_upper = field.to_uppercase();
            let mut fig = Figure::new(600.0, 600.0);
            {
                let ax = fig.axes_3d(0, 0);
                ax.surface(&grid_x, &grid_y, &grid_z).color(STEEL_BLUE).wireframe(true).edge_width(0.8);
                ax.surface(&math.xx, &math.yy, z_ref).color(TERRACOTTA).wireframe(true).edge_width(1.0);
                ax.box_aspect([1.0, 1.0, 0.78])
                    .show_box(true)
                    .labels("$x$", "$y$", &format!("${}$", field_upper))
                    .tick_font_size(9.5)
                    .camera(28.0, 225.0)
                    .title(&format!("{} @ t = {}", field_upper, t1));
            }
            let path = format!("/tmp/russell_ode/test_radau5_brusselator_pde_{}.svg", field);
            fig.save(Path::new(&path)).unwrap();
        };
        plot(false);
        plot(true);
    }
}

#[derive(Deserialize)]
struct ReferenceData {
    #[allow(unused)]
    pub t: f64,
    pub xx: Vec<Vec<f64>>,
    pub yy: Vec<Vec<f64>>,
    pub uu: Vec<Vec<f64>>,
    pub vv: Vec<Vec<f64>>,
}

impl ReferenceData {
    pub fn read(rel_path: &str) -> Self {
        let full_path = match env::var("CARGO_MANIFEST_DIR") {
            Ok(root) => format!("{root}/{rel_path}"),
            // WASI has no environment; cargo runs the test from the package root.
            Err(_) => rel_path.to_string(),
        };
        let path = Path::new(&full_path).to_path_buf();
        let input = File::open(path).map_err(|_| "cannot open file").unwrap();
        let buffered = BufReader::new(input);

        serde_json::from_reader(buffered).map_err(|_| "cannot parse JSON file").unwrap()
    }
}
