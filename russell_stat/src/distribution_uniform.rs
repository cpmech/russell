use crate::{ProbabilityDistribution, StrError};
use rand::Rng;
use rand_distr::{Distribution, Uniform};

/// Implements the continuous Uniform distribution
///
/// See: <https://en.wikipedia.org/wiki/Continuous_uniform_distribution>
///
/// ![Uniform](https://raw.githubusercontent.com/cpmech/russell/main/russell_stat/data/figures/plot_distribution_functions_uniform.svg)
pub struct DistributionUniform {
    xmin: f64, // min x value
    xmax: f64, // max x value

    sampler: Uniform<f64>, // sampler
}

impl DistributionUniform {
    /// Allocates a new instance
    ///
    /// # Input
    ///
    /// * `xmin` -- min x value
    /// * `xmax` -- max x value
    pub fn new(xmin: f64, xmax: f64) -> Result<Self, StrError> {
        if xmax < xmin {
            return Err("invalid parameters");
        }
        Ok(DistributionUniform {
            xmin,
            xmax,
            sampler: Uniform::new(xmin, xmax).map_err(|_| "invalid parameters")?,
        })
    }
}

impl ProbabilityDistribution for DistributionUniform {
    /// Evaluates the Probability Density Function (PDF)
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_stat::*;
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let dist = DistributionUniform::new(1.0, 2.0)?;
    ///     assert_eq!(dist.pdf(1.5), 1.0);
    ///     Ok(())
    /// }
    /// ```
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < self.xmin || x > self.xmax {
            return 0.0;
        }
        1.0 / (self.xmax - self.xmin)
    }

    /// Evaluates the Cumulative Distribution Function (CDF)
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_stat::*;
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let dist = DistributionUniform::new(1.0, 2.0)?;
    ///     assert_eq!(dist.cdf(1.5), 0.5);
    ///     Ok(())
    /// }
    /// ```
    fn cdf(&self, x: f64) -> f64 {
        if x < self.xmin {
            return 0.0;
        }
        if x > self.xmax {
            return 1.0;
        }
        (x - self.xmin) / (self.xmax - self.xmin)
    }

    /// Evaluates the Inverse Cumulative Distribution Function (quantile / percent-point function)
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_stat::*;
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let dist = DistributionUniform::new(1.0, 3.0)?;
    ///     assert_eq!(dist.inv_cdf(0.0), 1.0);
    ///     assert_eq!(dist.inv_cdf(0.5), 2.0);
    ///     assert_eq!(dist.inv_cdf(1.0), 3.0);
    ///     Ok(())
    /// }
    /// ```
    fn inv_cdf(&self, p: f64) -> f64 {
        if !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 1.0 {
            return self.xmax;
        }
        self.xmin + p * (self.xmax - self.xmin)
    }

    /// Returns the Mean
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_stat::*;
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let dist = DistributionUniform::new(1.0, 2.0)?;
    ///     assert_eq!(dist.mean(), 1.5);
    ///     Ok(())
    /// }
    /// ```
    fn mean(&self) -> f64 {
        self.xmin + 0.5 * (self.xmax - self.xmin)
    }

    /// Returns the Variance
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_stat::*;
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let dist = DistributionUniform::new(1.0, 2.0)?;
    ///     assert_eq!(dist.variance(), 1.0 / 12.0);
    ///     Ok(())
    /// }
    /// ```
    fn variance(&self) -> f64 {
        (self.xmax - self.xmin) * (self.xmax - self.xmin) / 12.0
    }

    /// Generates a pseudo-random number belonging to this probability distribution
    ///
    /// # Examples
    ///
    /// ```
    /// use russell_stat::*;
    ///
    /// fn main() -> Result<(), StrError> {
    ///     let dist = DistributionUniform::new(1.0, 2.0)?;
    ///     let mut rng = get_rng();
    ///     println!("sample = {}", dist.sample(&mut rng));
    ///     Ok(())
    /// }
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        self.sampler.sample(rng)
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use crate::{DistributionUniform, ProbabilityDistribution};
    use rand::SeedableRng;
    use rand::prelude::StdRng;
    use russell_lab::approx_eq;

    // Data from the following R-code (run with Rscript uniform.R):
    /*
    a <- 1.5 # xmin
    b <- 2.5 # xmax
    X <- seq(0.5, 3.0, 0.5)
    Y <- matrix(ncol=5)
    first <- TRUE
    pdf <- dunif(X, a, b)
    cdf <- punif(X, a, b)
    for (i in 1:length(X)) {
        if (first) {
            Y <- rbind(c(X[i], a, b, pdf[i], cdf[i]))
            first <- FALSE
        } else {
            Y <- rbind(Y, c(X[i], a, b, pdf[i], cdf[i]))
        }
    }
    write.table(format(Y, digits=15), "/tmp/uniform.dat", row.names=FALSE, col.names=c("x","xmin","xmax","pdf","cdf"), quote=FALSE)
    print("file </tmp/uniform.dat> written")
    */

    #[test]
    fn uniform_handles_errors() {
        assert_eq!(DistributionUniform::new(2.0, 1.0).err(), Some("invalid parameters"));
    }

    #[test]
    fn uniform_works() {
        #[rustfmt::skip]
        // x, xmin, xmax, pdf, cdf
        let data = [
            [0.5, 1.5, 2.5, 0.0, 0.0],
            [1.0, 1.5, 2.5, 0.0, 0.0],
            [1.5, 1.5, 2.5, 1.0, 0.0],
            [2.0, 1.5, 2.5, 1.0, 0.5],
            [2.5, 1.5, 2.5, 1.0, 1.0],
            [3.0, 1.5, 2.5, 0.0, 1.0],
        ];
        for row in data {
            let [x, xmin, xmax, pdf, cdf] = row;
            let d = DistributionUniform::new(xmin, xmax).unwrap();
            approx_eq(d.pdf(x), pdf, 1e-14);
            approx_eq(d.cdf(x), cdf, 1e-14);
        }
    }

    #[test]
    fn mean_and_variance_work() {
        let d = DistributionUniform::new(1.0, 3.0).unwrap();
        approx_eq(d.mean(), 2.0, 1e-14);
        approx_eq(d.variance(), 1.0 / 3.0, 1e-14);

        // Large bounds where (xmin + xmax) would overflow f64
        let d_large = DistributionUniform::new(1.0e308, 1.5e308).unwrap();
        assert!(d_large.mean().is_finite());
        assert!((d_large.mean() - 1.25e308).abs() / 1.25e308 < 1e-15);
    }

    #[test]
    fn uniform_nan_propagates() {
        let d = DistributionUniform::new(1.0, 3.0).unwrap();
        assert!(d.pdf(f64::NAN).is_nan());
        assert!(d.cdf(f64::NAN).is_nan());
    }

    #[test]
    fn sample_works() {
        let mut rng = StdRng::seed_from_u64(1234);
        let dist_x = DistributionUniform::new(0.0, 2.0).unwrap();
        let dist_y = DistributionUniform::new(0.0, 1.0).unwrap();
        let x = dist_x.sample(&mut rng);
        let y = dist_y.sample(&mut rng);
        approx_eq(x, 0.23691851694908816, 1e-15);
        approx_eq(y, 0.16964948689475423, 1e-15);
    }

    #[test]
    fn uniform_inv_cdf_works() {
        let d = DistributionUniform::new(-2.5, 4.5).unwrap();

        // median and endpoints (exact at 0.0 and 1.0)
        assert_eq!(d.inv_cdf(0.0), -2.5);
        assert_eq!(d.inv_cdf(0.5), 1.0);
        assert_eq!(d.inv_cdf(1.0), 4.5);

        // round-trips cdf(inv_cdf(p)) == p including extreme tails
        let probs = [1e-12, 1e-8, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-8, 1.0 - 1e-12];
        for p in probs {
            approx_eq(d.cdf(d.inv_cdf(p)), p, 1e-14);
        }

        // round-trips inv_cdf(cdf(x)) == x inside support
        for x in [-2.5, -1.0, 0.0, 1.0, 3.25, 4.5] {
            approx_eq(d.inv_cdf(d.cdf(x)), x, 1e-14);
        }

        // invalid inputs
        assert!(d.inv_cdf(-1e-15).is_nan());
        assert!(d.inv_cdf(1.0 + 1e-15).is_nan());
        assert!(d.inv_cdf(f64::NAN).is_nan());
    }
}
