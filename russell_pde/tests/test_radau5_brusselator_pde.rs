use figsvg::{Figure, STEEL_BLUE, TERRACOTTA};
use russell_lab::approx_eq;
use russell_ode::{Method, OdeSolver, Params};
use russell_pde::ProblemSamples;
use serde::Deserialize;
use std::{
    env,
    fs::{self, File},
    io::BufReader,
    path::Path,
};

const SAVE_FIGURE: bool = false;

#[test]
fn test_radau5_brusselator_pde() {
    // get ODE system
    let alpha = 2e-3;
    let npoint = 9;
    let (system, t0, mut yy0, mut args) = ProblemSamples::brusselator_pde(alpha, npoint, false, false);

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
        fs::create_dir_all("/tmp/russell_pde").unwrap();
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
            let path = format!("/tmp/russell_pde/test_radau5_brusselator_pde_{}.svg", field);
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
