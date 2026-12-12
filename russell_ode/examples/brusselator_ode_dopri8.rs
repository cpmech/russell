use figsvg::{Axes, LegendPos, Marker, STEEL_BLUE, TERRACOTTA};
use russell_lab::StrError;
use russell_ode::prelude::*;
use serde::Deserialize;
use std::{
    env,
    fs::{self, File},
    io::BufReader,
    path::Path,
};

// This example solves the brusselator equation
//
// This example corresponds to Fig 16.4 on page 116 of the reference.
// The problem is defined in Eq (16.12) on page 116 of the reference.
//
// # Reference
//
// * Hairer E, Nørsett, SP, Wanner G (2008) Solving Ordinary Differential Equations I.
//   Non-stiff Problems. Second Revised Edition. Corrected 3rd printing 2008. Springer Series
//   in Computational Mathematics, 528p

fn main() -> Result<(), StrError> {
    // get the ODE system
    let (system, x0, mut y0, mut args, y_ref) = Samples::brusselator_ode();

    // final x
    let x1 = 20.0;

    // set configuration parameters
    let params = Params::new(Method::DoPri8);

    // allocate the solver
    let mut solver = OdeSolver::new(params, system)?;

    // dense output
    let h_out = 0.01;
    let selected_y_components = &[0, 1];
    let mut out = Output::new();
    out.set_dense_h_out(h_out)?.set_dense_recording(selected_y_components);

    // solve the problem
    solver.solve(&mut y0, x0, x1, None, &mut args, Some(&mut out))?;

    // print the results and stats
    println!("y_russell     = {:?}", y0.as_data());
    println!("y_mathematica = {:?}", y_ref.as_data());
    println!("{}", solver.stats());

    // load reference data (from Mathematica)
    let math = ReferenceData::read("data/reference/brusselator_mathematica.json")?;

    // plot the results
    let mut ax = Axes::new();
    ax.plot(out.dense_y(0), out.dense_y(1)).color(STEEL_BLUE).label("russell");
    ax.scatter(&math.y0, &math.y1)
        .color(TERRACOTTA)
        .marker(Marker::Circle)
        .marker_size(2.5)
        .label("mathematica");

    // save figure
    ax.title("Brusselator ODE - DoPri8")
        .equal_axes(true)
        .grid_and_labels("$y_0$", "$y_1$")
        .legend(LegendPos::Best);
    fs::create_dir_all("/tmp/russell_ode").map_err(|_| "cannot create output directory")?;
    ax.save(Path::new("/tmp/russell_ode/brusselator_dopri8.svg"), 600.0, 600.0)
        .map_err(|_| "cannot save figure")
}

#[derive(Deserialize)]
struct ReferenceData {
    #[allow(unused)]
    pub x: Vec<f64>,
    pub y0: Vec<f64>,
    pub y1: Vec<f64>,
}

impl ReferenceData {
    pub fn read(rel_path: &str) -> Result<Self, StrError> {
        let full_path = format!("{}/{}", env::var("CARGO_MANIFEST_DIR").unwrap(), rel_path);
        let path = Path::new(&full_path).to_path_buf();
        let input = File::open(path).map_err(|_| "cannot open file")?;
        let buffered = BufReader::new(input);
        let data = serde_json::from_reader(buffered).map_err(|_| "cannot parse JSON file")?;
        Ok(data)
    }
}
