use crate::StrError;
use crate::{Params, Workspace};
use russell_lab::Vector;

/// Defines the numerical solver
pub(crate) trait OdeSolverTrait<A>: Send {
    /// Enables dense output
    fn enable_dense_output(&mut self) -> Result<(), StrError>;

    /// Calculates the quantities required to update x and y
    fn step(&mut self, work: &mut Workspace, x: f64, y: &Vector, h: f64, args: &mut A) -> Result<(), StrError>;

    /// Updates x and y and computes the next stepsize
    fn accept(&mut self, work: &mut Workspace, x: &mut f64, y: &mut Vector, h: f64, args: &mut A) -> Result<(), StrError>;

    /// Rejects the update
    fn reject(&mut self, work: &mut Workspace, h: f64);

    /// Computes the dense output with x-h ≤ x_out ≤ x
    fn dense_output(&self, y_out: &mut Vector, x_out: f64, x: f64, y: &Vector, h: f64);

    /// Resets the internal state of the solver before a new solve call
    fn reset(&mut self) {}

    /// Update the parameters (e.g., for sensitive analyses)
    fn update_params(&mut self, params: Params) -> Result<(), StrError>;
}
