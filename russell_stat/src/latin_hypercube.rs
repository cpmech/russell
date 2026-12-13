use crate::{ProbabilityDistribution, StrError};
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};
use russell_lab::Matrix;

/// Largest `f64` strictly less than `1.0` (`1.0 - 2^-53`)
const ONE_MINUS_HALF_EPS: f64 = 1.0 - 0.5 * f64::EPSILON;

/// Generates a Latin Hypercube Sample in the unit hypercube `[0, 1)^n_dim`
///
/// Each column `j` is partitioned into `n_samples` equal-probability strata
/// `[k / n_samples, (k + 1) / n_samples)` for `k = 0, ..., n_samples - 1`.
/// A single point is drawn uniformly at random within each stratum, and the
/// strata are independently permuted across columns so every marginal projection
/// has exact one-per-stratum coverage.
///
/// # Input
///
/// * `rng` -- random number generator (pass a seeded generator such as `StdRng` for reproducibility)
/// * `n_samples` -- number of sample rows (`>= 1`)
/// * `n_dim` -- number of dimensions / columns (`>= 1`)
///
/// # Output
///
/// * Returns an `n_samples × n_dim` [`Matrix`] whose entries lie in `[0, 1)`.
///
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand::rngs::StdRng;
/// use russell_stat::*;
///
/// fn main() -> Result<(), StrError> {
///     let mut rng = StdRng::seed_from_u64(42);
///     let samples = latin_hypercube_unit(&mut rng, 10, 2)?;
///     assert_eq!(samples.dims(), (10, 2));
///     for i in 0..10 {
///         for j in 0..2 {
///             let u = samples.get(i, j);
///             assert!((0.0..1.0).contains(&u));
///         }
///     }
///     Ok(())
/// }
/// ```
pub fn latin_hypercube_unit<R: Rng + ?Sized>(rng: &mut R, n_samples: usize, n_dim: usize) -> Result<Matrix, StrError> {
    if n_samples == 0 {
        return Err("n_samples must be at least 1");
    }
    if n_dim == 0 {
        return Err("n_dim must be at least 1");
    }

    let mut samples = Matrix::new(n_samples, n_dim);
    let mut perm: Vec<usize> = (0..n_samples).collect();
    let n_f64 = n_samples as f64;

    for j in 0..n_dim {
        perm.shuffle(rng);
        for (i, &stratum) in perm.iter().enumerate() {
            let u_local: f64 = rng.random();
            // Clamp below 1.0 to guard against floating-point rounding when stratum == n_samples - 1
            let u = ((stratum as f64 + u_local) / n_f64).min(ONE_MINUS_HALF_EPS);
            samples.set(i, j, u);
        }
    }

    Ok(samples)
}

/// Generates a Latin Hypercube Sample mapped through marginal probability distributions
///
/// First generates a unit-hypercube Latin Hypercube Sample of shape
/// `n_samples × distributions.len()` and then maps each column `j` through
/// `distributions[j].inv_cdf(u)`.
///
/// Unit probabilities are clamped into the open interval `(0, 1)` (specifically
/// `[f64::MIN_POSITIVE, 1 - 2^-53]`) before calling `inv_cdf`, so unbounded
/// distributions (such as Normal or Gumbel) never return `-∞` or `+∞`.
///
/// # Input
///
/// * `rng` -- random number generator (pass a seeded generator such as `StdRng` for reproducibility)
/// * `n_samples` -- number of sample rows (`>= 1`)
/// * `distributions` -- slice of marginal probability distributions (length `>= 1`)
///
/// # Output
///
/// * Returns an `n_samples × distributions.len()` [`Matrix`] where column `j`
///   follows `distributions[j]`.
///
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand::rngs::StdRng;
/// use russell_stat::*;
///
/// fn main() -> Result<(), StrError> {
///     let mut rng = StdRng::seed_from_u64(42);
///     let normal = DistributionNormal::new(10.0, 2.0)?;
///     let lognormal = DistributionLognormal::new_from_mu_sig(5.0, 1.0)?;
///     let marginals: [&dyn ProbabilityDistribution; 2] = [&normal, &lognormal];
///     let samples = latin_hypercube(&mut rng, 100, &marginals)?;
///     assert_eq!(samples.dims(), (100, 2));
///     Ok(())
/// }
/// ```
pub fn latin_hypercube<R: Rng + ?Sized>(rng: &mut R, n_samples: usize, distributions: &[&dyn ProbabilityDistribution]) -> Result<Matrix, StrError> {
    if distributions.is_empty() {
        return Err("distributions must not be empty");
    }
    let mut samples = latin_hypercube_unit(rng, n_samples, distributions.len())?;
    for (j, dist) in distributions.iter().enumerate() {
        for i in 0..n_samples {
            let u = samples.get(i, j).max(f64::MIN_POSITIVE);
            samples.set(i, j, dist.inv_cdf(u));
        }
    }
    Ok(samples)
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{latin_hypercube, latin_hypercube_unit};
    use crate::{
        DistributionFrechet, DistributionGumbel, DistributionLognormal, DistributionNormal, DistributionUniform, ProbabilityDistribution, Statistics,
    };
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn latin_hypercube_handles_errors() {
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(latin_hypercube_unit(&mut rng, 0, 2).err(), Some("n_samples must be at least 1"));
        assert_eq!(latin_hypercube_unit(&mut rng, 5, 0).err(), Some("n_dim must be at least 1"));
        assert_eq!(latin_hypercube(&mut rng, 5, &[]).err(), Some("distributions must not be empty"));
        let d = DistributionUniform::new(0.0, 1.0).unwrap();
        assert_eq!(latin_hypercube(&mut rng, 0, &[&d]).err(), Some("n_samples must be at least 1"));
    }

    #[test]
    fn latin_hypercube_unit_exact_stratification_and_independence() {
        let mut rng = StdRng::seed_from_u64(12345);
        let n_samples = 50;
        let n_dim = 4;
        let samples = latin_hypercube_unit(&mut rng, n_samples, n_dim).unwrap();
        assert_eq!(samples.dims(), (n_samples, n_dim));

        let mut bin_orders: Vec<Vec<usize>> = Vec::with_capacity(n_dim);
        for j in 0..n_dim {
            let mut counts = vec![0usize; n_samples];
            let mut order = Vec::with_capacity(n_samples);
            for i in 0..n_samples {
                let u = samples.get(i, j);
                assert!((0.0..1.0).contains(&u));
                let bin = (u * n_samples as f64).floor() as usize;
                assert!(bin < n_samples);
                counts[bin] += 1;
                order.push(bin);
            }
            // Exact stratification: every bin [k/N, (k+1)/N) has exactly one sample
            assert!(counts.iter().all(|&c| c == 1));
            bin_orders.push(order);
        }

        // Columns are independently permuted (all pairs have distinct permutations)
        for j1 in 0..n_dim {
            for j2 in (j1 + 1)..n_dim {
                assert_ne!(bin_orders[j1], bin_orders[j2]);
            }
        }
    }

    #[test]
    fn latin_hypercube_single_sample_works() {
        let mut rng = StdRng::seed_from_u64(7);
        let d = DistributionNormal::new(3.0, 0.5).unwrap();
        let samples = latin_hypercube(&mut rng, 1, &[&d]).unwrap();
        assert_eq!(samples.dims(), (1, 1));
        assert!(samples.get(0, 0).is_finite());
    }

    #[test]
    fn latin_hypercube_marginals_converge_to_mean_and_variance() {
        let mut rng = StdRng::seed_from_u64(2026);
        let normal = DistributionNormal::new(10.0, 2.5).unwrap();
        let lognormal = DistributionLognormal::new_from_mu_sig(5.0, 1.0).unwrap();
        let uniform = DistributionUniform::new(-3.0, 7.0).unwrap();
        let gumbel = DistributionGumbel::new(2.0, 1.5).unwrap();
        let frechet = DistributionFrechet::new(0.5, 2.0, 5.0).unwrap();
        let dists: [&dyn ProbabilityDistribution; 5] = [&normal, &lognormal, &uniform, &gumbel, &frechet];

        let n_samples = 4000;
        let samples = latin_hypercube(&mut rng, n_samples, &dists).unwrap();
        assert_eq!(samples.dims(), (n_samples, 5));

        for (j, dist) in dists.iter().enumerate() {
            let col: Vec<f64> = (0..n_samples).map(|i| samples.get(i, j)).collect();
            assert!(col.iter().all(|x| x.is_finite()));
            let stats = Statistics::new(&col);
            let true_mean = dist.mean();
            let true_std = dist.variance().sqrt();
            // LHS achieves much tighter mean convergence than crude Monte Carlo
            assert!(
                (stats.mean - true_mean).abs() < 0.02 * true_std,
                "col {j}: sample mean {} vs true mean {}",
                stats.mean,
                true_mean
            );
            assert!(
                (stats.std_dev - true_std).abs() < 0.05 * true_std,
                "col {j}: sample std {} vs true std {}",
                stats.std_dev,
                true_std
            );
        }
    }
}
