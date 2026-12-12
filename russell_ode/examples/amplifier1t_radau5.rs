use figsvg::{Axes, Color, LegendPos, Marker};
use russell_lab::StrError;
use russell_ode::prelude::*;
use serde::Deserialize;
use std::{
    env,
    fs::{self, File},
    io::BufReader,
    path::Path,
};

// This example solves the DAE representing a one-transistor amplifier
//
// This example corresponds to Fig 1.3 on page 377 and Fig 1.4 on page 379 of the reference.
// The problem is defined in Eq (1.14) on page 377 of the reference.
//
// # Reference
//
// * Hairer E, Wanner G (2002) Solving Ordinary Differential Equations II.
//   Stiff and Differential-Algebraic Problems. Second Revised Edition.
//   Corrected 2nd printing 2002. Springer Series in Computational Mathematics, 614p

fn main() -> Result<(), StrError> {
    // get the ODE system
    let (system, x0, mut y0, mut args) = Samples::amplifier1t();

    // solver
    let params = Params::new(Method::Radau5);
    let mut solver = OdeSolver::new(params, system)?;

    // dense output
    let h_out = 0.0001;
    let selected_y_components = &[0, 4];
    let mut out = Output::new();
    out.set_dense_h_out(h_out)?.set_dense_recording(selected_y_components);

    // solve the problem
    let x1 = 0.2;
    solver.solve(&mut y0, x0, x1, None, &mut args, Some(&mut out))?;

    // print the results and stats
    let y_ref = &[
        -0.0222670928295124,
        3.068708898325494,
        2.898349447438977,
        1.4994388165471992,
        -1.735056659198201,
    ];
    println!("y_russell     = {:.6?}", y0.as_data());
    println!("y_mathematica = {:.6?}", y_ref);
    println!("{}", solver.stats());

    // load reference data (from Mathematica)
    let math = ReferenceData::read("data/reference/amplifier1t_mathematica.json")?;

    // plot the results
    let blue = Color::new(0x30, 0x7b, 0xc2);
    let red = Color::new(0xc2, 0x30, 0x48);

    let mut ax = Axes::new();
    ax.plot(out.dense_x(), out.dense_y(0)).color(blue).label("y0: russell");
    ax.scatter(&math.x, &math.y0)
        .color(blue)
        .marker(Marker::Circle)
        .marker_size(2.5)
        .label("y0: mathematica");
    ax.plot(out.dense_x(), out.dense_y(4)).color(red).label("y4: russell");
    ax.scatter(&math.x, &math.y4)
        .color(red)
        .marker(Marker::Plus)
        .marker_size(4.5)
        .label("y4: mathematica");

    // save figure
    ax.title("One-transistor Amplifier - Radau5")
        .grid_and_labels("$y_0$", "$y_1$")
        .legend(LegendPos::Best);
    fs::create_dir_all("/tmp/russell_ode").map_err(|_| "cannot create output directory")?;
    ax.save(Path::new("/tmp/russell_ode/amplifier1t_radau5.svg"), 800.0, 400.0)
        .map_err(|_| "cannot save figure")
}

#[derive(Deserialize)]
struct ReferenceData {
    pub x: Vec<f64>,
    pub y0: Vec<f64>,
    pub y4: Vec<f64>,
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
