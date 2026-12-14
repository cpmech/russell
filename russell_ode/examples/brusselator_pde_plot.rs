use figsvg::{Color, Colormap, Figure, STEEL_BLUE};
use russell_lab::{StrError, Vector};
use russell_ode::prelude::*;
use russell_pde::Grid2d;
use serde::Deserialize;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;
use structopt::StructOpt;

const OUT_DIR: &str = "/tmp/russell_ode/";

/// Command line options
#[derive(StructOpt)]
#[structopt(name = "BrusselatorPlotter", about = "Plot Brusselator PDE Results")]
struct Options {
    /// Second book
    #[structopt(long)]
    second_book: bool,
}

fn main() -> Result<(), StrError> {
    // parse options
    let opt = Options::from_args();
    let version = if opt.second_book { "_2nd" } else { "" };
    let path_key = format!("{}/brusselator_pde_radau5{}", OUT_DIR, version);

    // read summary
    println!("... generating figures ...");
    let count = OutCount::read_json(&format!("{}_count.json", path_key))?;
    let mut uu_plot = Graph::new(opt.second_book, &path_key, count.n)?;
    let mut vv_plot = Graph::new(opt.second_book, &path_key, count.n)?;

    // loop over time stations
    for idx in 0..count.n {
        let path = format!("{}_{}.json", path_key, idx);
        let res = OutData::read_json(&path)?;
        uu_plot.draw(res.x, &res.y, false)?;
        vv_plot.draw(res.x, &res.y, true)?;
    }

    // save figures
    uu_plot.save(false)?;
    vv_plot.save(true)?;
    println!("... {} ...", path_key);
    Ok(())
}

#[derive(Deserialize)]
pub struct ProblemData {
    pub alpha: f64,
    pub npoint: usize,
}

impl ProblemData {
    pub fn read_json(full_path: &str) -> Result<Self, StrError> {
        let path = Path::new(full_path).to_path_buf();
        let input = File::open(path).map_err(|_| "cannot open file")?;
        let buffered = BufReader::new(input);
        let stat = serde_json::from_reader(buffered).map_err(|_| "cannot parse JSON file")?;
        Ok(stat)
    }
}

struct Graph {
    second_book: bool,
    path_key: String,
    npoint: usize,
    grid: Grid2d,
    grid_x: Vec<Vec<f64>>,
    grid_y: Vec<Vec<f64>>,
    grid_z: Vec<Vec<f64>>,
    fig: Figure,
    ncol: usize,
    index: usize,
}

fn subsample_indices(n: usize, stride: usize) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..n).step_by(stride.max(1)).collect();
    if let Some(&last) = idxs.last() {
        if last != n - 1 {
            idxs.push(n - 1);
        }
    }
    idxs
}

fn subsample_grid(g: &[Vec<f64>], idxs: &[usize]) -> Vec<Vec<f64>> {
    idxs.iter().map(|&i| idxs.iter().map(|&j| g[i][j]).collect()).collect()
}

impl Graph {
    pub fn new(second_book: bool, path_key: &String, n_files: usize) -> Result<Self, StrError> {
        let problem_data = ProblemData::read_json(&format!("{}_problem_data.json", path_key))?;
        let npoint = problem_data.npoint;
        let grid = Grid2d::new_uniform(0.0, 1.0, 0.0, 1.0, npoint, npoint)?;
        let mut grid_x = vec![vec![0.0; npoint]; npoint];
        let mut grid_y = vec![vec![0.0; npoint]; npoint];
        grid.for_each_coord(|m, x, y| {
            let i = m % npoint;
            let j = m / npoint;
            grid_x[i][j] = x;
            grid_y[i][j] = y;
        });
        let (nrow, ncol) = if second_book { (4, 3) } else { (6, 4) };
        let (width, height) = if second_book { (900.0, 1120.0) } else { (1040.0, 1520.0) };
        assert_eq!(nrow * ncol, n_files);
        let mut fig = Figure::new(width, height);
        fig.grid(nrow, ncol).gaps(10.0, 14.0);
        Ok(Graph {
            second_book,
            path_key: path_key.clone(),
            npoint,
            grid,
            grid_x,
            grid_y,
            grid_z: vec![vec![0.0; npoint]; npoint],
            fig,
            ncol,
            index: 0,
        })
    }

    pub fn draw(&mut self, t: f64, yy: &Vector, v_field: bool) -> Result<(), StrError> {
        let field = if v_field { "V" } else { "U" };
        self.grid.for_each_coord(|m, _, _| {
            let i = m % self.npoint;
            let j = m / self.npoint;
            let s = if v_field { self.npoint * self.npoint } else { 0 };
            self.grid_z[i][j] = yy[s + m];
        });
        let row = self.index / self.ncol;
        let col = self.index % self.ncol;
        let title = format!("{} @ t = {:?}", field, t);
        let ax = self.fig.axes_3d(row, col);
        if self.second_book {
            let idxs = subsample_indices(self.npoint, 6);
            let sx = subsample_grid(&self.grid_x, &idxs);
            let sy = subsample_grid(&self.grid_y, &idxs);
            let sz = subsample_grid(&self.grid_z, &idxs);
            ax.surface(&sx, &sy, &sz)
                .colormap(Colormap::Terrain)
                .edge_color(Color::new(0x22, 0x22, 0x22))
                .edge_width(0.28);
            ax.box_aspect([1.0, 1.0, 0.78])
                .show_box(true)
                .labels("$x$", "$y$", &format!("${}$", field))
                .tick_font_size(8.5)
                .camera(28.0, -52.0)
                .title(&title);
        } else {
            ax.surface(&self.grid_x, &self.grid_y, &self.grid_z).color(STEEL_BLUE).wireframe(true);
            ax.box_aspect([1.0, 1.0, 0.78])
                .show_box(true)
                .labels("$x$", "$y$", &format!("${}$", field))
                .tick_font_size(7.5)
                .camera(28.0, 225.0)
                .title(&title);
        }
        self.index += 1;
        Ok(())
    }

    pub fn save(&mut self, v_field: bool) -> Result<(), StrError> {
        let field = if v_field { "v" } else { "u" };
        let path = format!("{}_{}.svg", self.path_key, field);
        if let Some(parent) = Path::new(&path).parent() {
            fs::create_dir_all(parent).map_err(|_| "cannot create output directory")?;
        }
        self.fig.save(Path::new(&path)).map_err(|_| "cannot save figure")
    }
}
