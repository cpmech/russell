use russell_lab::{StrError, Vector};
use russell_ode::prelude::*;

fn main() -> Result<(), StrError> {
    // y' = 1, y(0) = 0 => y(x) = x
    let system = System::new(1, |f: &mut Vector, _x: f64, _y: &Vector, _args: &mut NoArgs| {
        f[0] = 1.0;
        Ok(())
    });

    let mut solver = OdeSolver::new(Params::new(Method::DoPri5), system)?;
    let mut y = Vector::from(&[0.0]);
    let mut args: NoArgs = 0;

    // Non-terminal event at y = 0.25 and terminal event at y = 0.5
    let mut events: Events<NoArgs> = Events::new();
    events.add(
        Event::new(|_x: f64, y: &Vector, _args: &NoArgs| y[0] - 0.25)
            .with_direction(EventDirection::Rising)
            .with_name("quarter"),
    );
    events.add(
        Event::new(|_x: f64, y: &Vector, _args: &NoArgs| y[0] - 0.5)
            .with_direction(EventDirection::Rising)
            .with_terminal(true)
            .with_name("half"),
    );

    solver.solve_with_events(&mut y, 0.0, 1.0, None, &mut args, None, &mut events)?;
    for hit in events.hits() {
        println!(
            "event {:?} at x = {:.6}, y = {:.6}, terminal = {}",
            hit.name, hit.x, hit.y[0], hit.terminal
        );
    }
    Ok(())
}
