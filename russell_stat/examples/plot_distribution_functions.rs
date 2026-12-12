use figsvg::{Color, Figure};
use russell_lab::*;
use russell_stat::{
    DistributionFrechet, DistributionGumbel, DistributionLognormal, DistributionNormal, DistributionUniform, ProbabilityDistribution,
};
use std::fs;
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_stat/";

fn save_plot(title: &str, path: &str, xx: &[f64], pdf: &[f64], cdf: &[f64]) -> Result<(), StrError> {
    let pdf_color = Color::new(0x97, 0x6e, 0xd7);
    let cdf_color = Color::new(0xc2, 0x3b, 0x23);
    let mut fig = Figure::new(350.0, 500.0);
    fig.grid(2, 1).title(title);
    {
        let ax = fig.axes(0, 0);
        ax.plot(xx, pdf).color(pdf_color).width(2.5);
        ax.grid_and_labels("$x$", "$PDF(x)$");
    }
    {
        let ax = fig.axes(1, 0);
        ax.plot(xx, cdf).color(cdf_color).width(2.5);
        ax.grid_and_labels("$x$", "$CDF(x)$");
    }
    if let Some(parent) = Path::new(path).parent() {
        fs::create_dir_all(parent).map_err(|_| "cannot create output directory")?;
    }
    fig.save(Path::new(path)).map_err(|_| "cannot save figure")
}

fn main() -> Result<(), StrError> {
    // Frechet
    let (location, scale, shape) = (0.0, 1.0, 3.0);
    let dist = DistributionFrechet::new(location, scale, shape)?;
    let xx = Vector::linspace(0.0, 4.0, 201)?;
    let pdf = xx.get_mapped(|x| dist.pdf(x));
    let cdf = xx.get_mapped(|x| dist.cdf(x));
    let title = format!("Frechet: location(min) = {}, scale = {}, shape = {}", location, scale, shape);
    let path = format!("{}/plot_distribution_functions_frechet.svg", OUT_DIR);
    save_plot(&title, &path, xx.as_data(), pdf.as_data(), cdf.as_data())?;

    // Gumbel
    let (location, scale) = (1.0, 2.0);
    let dist = DistributionGumbel::new(location, scale)?;
    let xx = Vector::linspace(-5.0, 15.0, 201)?;
    let pdf = xx.get_mapped(|x| dist.pdf(x));
    let cdf = xx.get_mapped(|x| dist.cdf(x));
    let title = format!("Gumbel: location = {}, scale = {}", location, scale);
    let path = format!("{}/plot_distribution_functions_gumbel.svg", OUT_DIR);
    save_plot(&title, &path, xx.as_data(), pdf.as_data(), cdf.as_data())?;

    // Lognormal
    let (mu_logx, sig_logx) = (0.0, 0.25);
    let dist = DistributionLognormal::new(mu_logx, sig_logx)?;
    let xx = Vector::linspace(0.0, 3.0, 201)?;
    let pdf = xx.get_mapped(|x| dist.pdf(x));
    let cdf = xx.get_mapped(|x| dist.cdf(x));
    let title = format!("Lognormal: mu_logx = {}, sig_logx = {}", mu_logx, sig_logx);
    let path = format!("{}/plot_distribution_functions_lognormal.svg", OUT_DIR);
    save_plot(&title, &path, xx.as_data(), pdf.as_data(), cdf.as_data())?;

    // Normal
    let (mu, sig) = (0.0, 1.0);
    let dist = DistributionNormal::new(mu, sig)?;
    let xx = Vector::linspace(-4.0, 4.0, 201)?;
    let pdf = xx.get_mapped(|x| dist.pdf(x));
    let cdf = xx.get_mapped(|x| dist.cdf(x));
    let title = format!("Normal: mu = {}, sig = {}", mu, sig);
    let path = format!("{}/plot_distribution_functions_normal.svg", OUT_DIR);
    save_plot(&title, &path, xx.as_data(), pdf.as_data(), cdf.as_data())?;

    // Uniform
    let (xmin, xmax) = (1.0, 2.0);
    let dist = DistributionUniform::new(xmin, xmax)?;
    let xx = Vector::linspace(0.0, 3.0, 201)?;
    let pdf = xx.get_mapped(|x| dist.pdf(x));
    let cdf = xx.get_mapped(|x| dist.cdf(x));
    let title = format!("Uniform: xmin = {}, xmax = {}", xmin, xmax);
    let path = format!("{}/plot_distribution_functions_uniform.svg", OUT_DIR);
    save_plot(&title, &path, xx.as_data(), pdf.as_data(), cdf.as_data())?;

    Ok(())
}
