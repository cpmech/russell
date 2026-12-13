use crate::{CONFIG_H_MIN, Stop, StrError};

/// Defines how Δλ is adjusted between steps
///
/// Three strategies are available:
///
/// * [`DeltaLambda::auto`] — automatic stepsize control driven by the tangent/secant
///   direction change (PID/Soderlind controller) and step-failure cutback.
/// * [`DeltaLambda::constant`] — a fixed Δλ applied at every step. Useful for
///   simple problems or when a uniform spacing along λ is required.
/// * [`DeltaLambda::list`] — a prescribed sequence of Δλ values, one per step.
///   Useful when specific λ-levels must be visited exactly.
#[derive(Debug, Clone)]
pub struct DeltaLambda {
    /// Automatic Δλ
    pub(crate) auto: bool,

    /// Initial Δλ (or constant)
    pub(crate) ddl_ini: f64,

    /// List-based Δλ
    pub(crate) list: Vec<f64>,
}

impl DeltaLambda {
    /// New automatic Δλ
    ///
    /// The solver adapts the stepsize automatically using tangent/secant direction
    /// changes and cuts back the step on iteration failures.
    ///
    /// # Arguments
    ///
    /// * `ddl_ini` -- the initial Δλ value; the solver adjusts from here
    pub fn auto(ddl_ini: f64) -> Self {
        Self {
            auto: true,
            ddl_ini,
            list: Vec::new(),
        }
    }

    /// New constant Δλ
    ///
    /// A fixed Δλ is applied at every step.
    ///
    /// # Arguments
    ///
    /// * `ddl` -- the fixed Δλ value to use at every step
    pub fn constant(ddl: f64) -> Self {
        Self {
            auto: false,
            ddl_ini: ddl,
            list: Vec::new(),
        }
    }

    /// New list-based Δλ
    ///
    /// # Panics
    ///
    /// Panics if the list is empty.
    pub fn list(list: &[f64]) -> Self {
        assert!(!list.is_empty());
        Self {
            auto: false,
            ddl_ini: list[0],
            list: list.to_vec(),
        }
    }

    /// Returns true if automatic Δλ
    ///
    /// Automatic mode means the solver adapts the stepsize based on tangent/secant
    /// direction changes and iteration failures rather than using a fixed or list-based Δλ.
    pub fn is_auto(&self) -> bool {
        self.auto
    }

    /// Calculates the initial stepsize Δλ
    pub(crate) fn ini(&self, stop: &Stop, l0: f64) -> Result<f64, StrError> {
        if !self.ddl_ini.is_finite() || self.ddl_ini <= CONFIG_H_MIN {
            return Err("requirement: ddl_ini > 1e-10");
        }
        let mut ddl_ini = self.ddl_ini;
        match stop {
            Stop::MinCompU(..) => (),
            Stop::MaxCompU(..) => (),
            Stop::MaxNormU(..) => (),
            Stop::MinLambda(l1) => {
                ddl_ini = f64::min(ddl_ini, f64::abs(l0 - l1));
            }
            Stop::MaxLambda(l1) => {
                ddl_ini = f64::min(ddl_ini, f64::abs(l1 - l0));
            }
            Stop::Steps(..) => (),
        }
        if !ddl_ini.is_finite() || ddl_ini <= CONFIG_H_MIN {
            Err("requirement: ddl_ini > 1e-10")
        } else {
            Ok(ddl_ini)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DeltaLambda;
    use crate::Stop;

    #[test]
    fn ini_rejects_non_finite_and_small_values_before_clamping() {
        let stop = Stop::MaxLambda(1.0);
        assert_eq!(DeltaLambda::auto(f64::NAN).ini(&stop, 0.0).err(), Some("requirement: ddl_ini > 1e-10"));
        assert_eq!(
            DeltaLambda::auto(f64::INFINITY).ini(&stop, 0.0).err(),
            Some("requirement: ddl_ini > 1e-10")
        );
        assert_eq!(DeltaLambda::auto(-0.1).ini(&stop, 0.0).err(), Some("requirement: ddl_ini > 1e-10"));
        assert_eq!(DeltaLambda::auto(1e-12).ini(&stop, 0.0).err(), Some("requirement: ddl_ini > 1e-10"));
        assert_eq!(DeltaLambda::auto(0.5).ini(&stop, 0.0).unwrap(), 0.5);
        assert_eq!(DeltaLambda::auto(2.0).ini(&stop, 0.0).unwrap(), 1.0);
    }
}
