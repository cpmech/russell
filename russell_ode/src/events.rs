use crate::OdeSolverTrait;
use crate::StrError;
use russell_lab::{RootFinder, Vector};
use std::cmp::Ordering;
use std::sync::Arc;

/// Number of equal subintervals used to scan an accepted step with dense output.
pub(crate) const EVENT_SCAN_SUBDIVISIONS: usize = 16;

/// Multiplier applied to machine epsilon when choosing an automatic event-time tolerance.
const EVENT_AUTO_TOL_FACTOR: f64 = 64.0;

/// Direction of an event crossing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventDirection {
    /// Only crossings from negative to positive are detected.
    Rising,
    /// Only crossings from positive to negative are detected.
    Falling,
    /// Any strict sign-changing crossing is detected.
    Any,
}

type EventFunction<'a, A> = Arc<dyn Fn(f64, &Vector, &A) -> f64 + Send + Sync + 'a>;

/// Defines one scalar event `g(x, y) = 0`.
pub struct Event<'a, A> {
    /// Event function `g(x, y, args)`.
    pub(crate) function: EventFunction<'a, A>,
    /// Crossing direction filter.
    pub(crate) direction: EventDirection,
    /// Whether hitting this event terminates the solve.
    pub(crate) terminal: bool,
    /// Optional user-readable event name.
    pub(crate) name: Option<String>,
    /// Optional absolute time tolerance for root bracketing.
    pub(crate) tol: Option<f64>,
    /// Whether a zero at the final solve endpoint is reported using the incoming crossing direction.
    pub(crate) report_final_endpoint: bool,
}

impl<'a, A> Event<'a, A> {
    /// Allocates a new event with `direction = Any`, `terminal = false`, no name, and automatic tolerance.
    ///
    /// The event function is evaluated repeatedly during dense-output scanning and root refinement,
    /// so it must be deterministic and should not mutate external state.
    pub fn new<F>(function: F) -> Self
    where
        F: Fn(f64, &Vector, &A) -> f64 + Send + Sync + 'a,
    {
        Event {
            function: Arc::new(function),
            direction: EventDirection::Any,
            terminal: false,
            name: None,
            tol: None,
            report_final_endpoint: false,
        }
    }

    /// Sets the crossing direction filter.
    pub fn with_direction(mut self, direction: EventDirection) -> Self {
        self.direction = direction;
        self
    }

    /// Sets whether hitting this event stops the solve.
    pub fn with_terminal(mut self, terminal: bool) -> Self {
        self.terminal = terminal;
        self
    }

    /// Sets an optional user-readable name for this event.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Sets an optional absolute time tolerance for event-time root bracketing.
    ///
    /// The tolerance must be finite and strictly positive; it is validated when the solve starts.
    /// When omitted, an automatic machine/scale-aware tolerance is used.
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = Some(tol);
        self
    }

    /// Controls whether a zero at the final solve endpoint is reported.
    ///
    /// By default, an endpoint zero on the final solve step is left unresolved and not reported because
    /// there is no outgoing sample to distinguish a crossing from a tangency. Set this to `true` to
    /// report such a zero using the incoming crossing direction; this opt-in can report a tangency at
    /// the final endpoint as a crossing.
    pub fn with_report_final_endpoint(mut self, report: bool) -> Self {
        self.report_final_endpoint = report;
        self
    }

    /// Evaluates the event function and rejects non-finite values.
    fn eval(&self, x: f64, y: &Vector, args: &A) -> Result<f64, StrError> {
        let value = (self.function)(x, y, args);
        if !value.is_finite() {
            return Err("event function returned a non-finite value");
        }
        Ok(value)
    }
}

/// Record of one detected event crossing.
#[derive(Clone, Debug)]
pub struct EventHit {
    /// Registration index of the event in the `Events` collection.
    pub index: usize,
    /// Optional user-readable event name.
    pub name: Option<String>,
    /// Event time.
    pub x: f64,
    /// Full state vector interpolated at the event time.
    pub y: Vector,
    /// Configured direction filter of the event.
    pub direction: EventDirection,
    /// Whether the event is terminal.
    pub terminal: bool,
}

/// Pending zero at the end of an accepted step whose crossing direction is not known yet.
struct PendingBoundary {
    /// Boundary time.
    x: f64,
    /// State at the boundary.
    y: Vector,
    /// Whether the last non-zero event value before the boundary was positive.
    incoming_positive: bool,
}

/// Collection of event definitions and detected event hits.
///
/// Event definitions persist across calls, while recorded hits are cleared at the beginning of
/// each `OdeSolver::solve_with_events` call.
pub struct Events<'a, A> {
    /// Registered event definitions.
    pub(crate) definitions: Vec<Event<'a, A>>,
    /// Hits recorded during the last solve.
    pub(crate) hits: Vec<EventHit>,
    /// Pending step-boundary zeros, one per event definition.
    pending: Vec<Option<PendingBoundary>>,
    /// Reusable dense-state samples at the scan nodes, shared by all events.
    sample_y: Vec<Vector>,
}

impl<'a, A> Default for Events<'a, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, A> Events<'a, A> {
    /// Allocates an empty event collection.
    pub fn new() -> Self {
        Events {
            definitions: Vec::new(),
            hits: Vec::new(),
            pending: Vec::new(),
            sample_y: Vec::new(),
        }
    }

    /// Adds an event definition.
    ///
    /// The event's registration index is the order in which it was added.
    pub fn add(&mut self, event: Event<'a, A>) -> &mut Self {
        self.definitions.push(event);
        self.pending.push(None);
        self
    }

    /// Returns the number of registered event definitions.
    pub fn len(&self) -> usize {
        self.definitions.len()
    }

    /// Returns `true` when no event definitions are registered.
    pub fn is_empty(&self) -> bool {
        self.definitions.is_empty()
    }

    /// Returns the hits recorded during the last `solve_with_events` call.
    pub fn hits(&self) -> &[EventHit] {
        &self.hits
    }

    /// Clears the recorded hits and pending boundary state while keeping all event definitions.
    pub fn reset_hits(&mut self) {
        self.hits.clear();
        self.pending.clear();
        self.pending.resize_with(self.definitions.len(), || None);
    }

    /// Returns `true` when any hit recorded in the last solve was a terminal event.
    pub fn terminated(&self) -> bool {
        self.hits.iter().any(|hit| hit.terminal)
    }

    /// Validates configuration constraints that are checked at solve time.
    pub(crate) fn validate(&self) -> Result<(), StrError> {
        for event in &self.definitions {
            if let Some(tol) = event.tol {
                if !tol.is_finite() || tol <= 0.0 {
                    return Err("event time tolerance must be finite and > 0");
                }
            }
        }
        Ok(())
    }
}

/// Candidate event hit plus the effective tolerance used for simultaneous grouping.
struct Candidate {
    hit: EventHit,
    tol: f64,
    boundary: bool,
}

/// Computes an automatic event-time tolerance scaled by machine precision and time scale.
fn auto_event_tol(x_end: f64, h: f64) -> f64 {
    EVENT_AUTO_TOL_FACTOR * f64::EPSILON * f64::max(1.0, f64::max(x_end.abs(), h.abs()))
}

/// Returns true when the crossing direction matches the configured filter.
fn direction_matches(filter: EventDirection, crossing: EventDirection) -> bool {
    filter == EventDirection::Any || filter == crossing
}

/// Interpolates and evaluates an event at one dense-output time.
fn eval_dense<A>(
    event: &Event<'_, A>,
    solver: &dyn OdeSolverTrait<A>,
    y_buf: &mut Vector,
    x_out: f64,
    x_end: f64,
    y_end: &Vector,
    h: f64,
    args: &A,
) -> Result<f64, StrError> {
    solver.dense_output(y_buf, x_out, x_end, y_end, h);
    event.eval(x_out, y_buf, args)
}

/// Refines a bracketed event root with Brent's method and returns the root time.
///
/// The callback passed to Brent is scaled by the smaller endpoint magnitude (and clamped) so
/// the root finder's absolute `fa * fb >= -EPSILON` bracket check cannot reject tiny or
/// overflow large event values while preserving linear interpolation when scales are moderate.
fn refine_root<A>(
    event: &Event<'_, A>,
    solver: &dyn OdeSolverTrait<A>,
    xa: f64,
    fa: f64,
    xb: f64,
    fb: f64,
    x_end: f64,
    y_end: &Vector,
    h: f64,
    args: &A,
    time_tol: f64,
) -> Result<f64, (StrError, Option<f64>)> {
    // RootFinder::brent rejects brackets narrower than 10 * EPSILON, while adaptive steps can
    // produce subintervals of width h / 16 below that threshold.
    if (xb - xa).abs() <= (2.0 * time_tol).max(10.0 * f64::EPSILON) {
        return Ok(0.5 * (xa + xb));
    }
    let mut root_finder = RootFinder::new();
    root_finder.brent_tolerance = 2.0 * time_tol;
    let mut y_buf = Vector::new(y_end.dim());
    let scale = fa.abs().min(fb.abs());
    let normalize = move |value: f64| -> f64 {
        let scaled = value / scale;
        if scaled.is_finite() {
            scaled.clamp(-1.0e100, 1.0e100)
        } else if value > 0.0 {
            1.0e100
        } else {
            -1.0e100
        }
    };
    let mut failed_x: Option<f64> = None;
    let xo = root_finder
        .brent(xa, xb, &mut (), |x, _| {
            let value = match eval_dense(event, solver, &mut y_buf, x, x_end, y_end, h, args) {
                Ok(v) => v,
                Err(err) => {
                    failed_x = Some(x);
                    return Err(err);
                }
            };
            Ok(normalize(value))
        })
        .map_err(|err| (err, failed_x))?;
    Ok(xo)
}

/// Records one candidate crossing with an already interpolated event state.
#[allow(clippy::too_many_arguments)]
fn push_candidate_with_y<A>(
    candidates: &mut Vec<Candidate>,
    event_index: usize,
    event: &Event<'_, A>,
    x_root: f64,
    y_hit: Vector,
    effective_tol: f64,
    boundary: bool,
) {
    candidates.push(Candidate {
        hit: EventHit {
            index: event_index,
            name: event.name.clone(),
            x: x_root,
            y: y_hit,
            direction: event.direction,
            terminal: event.terminal,
        },
        tol: effective_tol,
        boundary,
    });
}

/// Records one candidate crossing and interpolates its full state vector.
#[allow(clippy::too_many_arguments)]
fn push_candidate<A>(
    candidates: &mut Vec<Candidate>,
    event_index: usize,
    event: &Event<'_, A>,
    solver: &dyn OdeSolverTrait<A>,
    x_root: f64,
    x_end: f64,
    y_end: &Vector,
    h: f64,
    effective_tol: f64,
) {
    let mut y_hit = Vector::new(y_end.dim());
    solver.dense_output(&mut y_hit, x_root, x_end, y_end, h);
    push_candidate_with_y(candidates, event_index, event, x_root, y_hit, effective_tol, false);
}

/// Result of a terminal event stop returned by step detection.
pub(crate) enum EventStop {
    /// Terminal root inside the current accepted step.
    Inside {
        /// Event time.
        x: f64,
        /// State at the event time.
        y: Vector,
    },
    /// Terminal root at the previous accepted step boundary, confirmed by outgoing sign.
    Boundary {
        /// Event time.
        x: f64,
        /// State at the event time.
        y: Vector,
    },
}

/// Scans one accepted step for event crossings.
///
/// Returns a terminal stop when a terminal event is hit; all hits up to and including
/// simultaneous terminal hits are appended to events.hits in chronological/registration order.
/// Non-finite event values are deferred until after the earliest terminal root is known: they
/// are ignored only when a terminal root occurs strictly before the failing sample time.
#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_events_in_step<A>(
    events: &mut Events<'_, A>,
    solver: &dyn OdeSolverTrait<A>,
    x_end: f64,
    y_end: &Vector,
    h: f64,
    args: &A,
    is_final_step: bool,
) -> Result<Option<EventStop>, StrError> {
    let x_start = x_end - h;
    let mut candidates: Vec<Candidate> = Vec::new();
    let n_samples = EVENT_SCAN_SUBDIVISIONS + 1;

    // Reusable dense-state sample cache shared by all events on every step.
    let dim = y_end.dim();
    if events.sample_y.len() != n_samples || events.sample_y.iter().any(|v| v.dim() != dim) {
        events.sample_y = (0..n_samples).map(|_| Vector::new(dim)).collect();
    }
    let mut xs = [0.0; EVENT_SCAN_SUBDIVISIONS + 1];
    for j in 0..=EVENT_SCAN_SUBDIVISIONS {
        let xj = if j == 0 {
            x_start
        } else if j == EVENT_SCAN_SUBDIVISIONS {
            x_end
        } else {
            x_start + h * (j as f64) / (EVENT_SCAN_SUBDIVISIONS as f64)
        };
        xs[j] = xj;
        solver.dense_output(&mut events.sample_y[j], xj, x_end, y_end, h);
    }

    let mut nonfinite_x: Option<f64> = None;
    for event_index in 0..events.definitions.len() {
        let event = &events.definitions[event_index];
        let effective_tol = event.tol.unwrap_or_else(|| auto_event_tol(x_end, h));
        let mut gvals = [0.0; EVENT_SCAN_SUBDIVISIONS + 1];
        let mut valid_len = n_samples;
        for j in 0..n_samples {
            match event.eval(xs[j], &events.sample_y[j], args) {
                Ok(value) => gvals[j] = value,
                Err(_) => {
                    if nonfinite_x.is_none_or(|x0| xs[j] < x0) {
                        nonfinite_x = Some(xs[j]);
                    }
                    valid_len = j;
                    break;
                }
            }
        }
        if valid_len == 0 {
            continue;
        }

        let mut pending_old = events.pending[event_index].take();
        let mut keep_pending = false;
        if let Some(pending) = pending_old.as_ref() {
            // Resolve a zero at the previous step's endpoint using the first outgoing non-zero sample.
            if let Some(&first) = gvals[..valid_len].iter().find(|&&g| g != 0.0) {
                let outgoing_positive = first > 0.0;
                if outgoing_positive != pending.incoming_positive {
                    let crossing = if pending.incoming_positive {
                        EventDirection::Falling
                    } else {
                        EventDirection::Rising
                    };
                    if direction_matches(event.direction, crossing) {
                        push_candidate_with_y(&mut candidates, event_index, event, pending.x, pending.y.clone(), effective_tol, true);
                    }
                }
            } else {
                keep_pending = true;
            }
        }

        let mut new_pending: Option<PendingBoundary> = None;
        let mut prev: Option<(f64, f64)> = None;
        for j in 0..valid_len {
            let xj = xs[j];
            let gj = gvals[j];
            if gj == 0.0 {
                // Initial-point zeros are ignored; interior zeros are resolved by the surrounding
                // non-zero samples. Endpoint zeros are deferred to the next accepted step; a zero
                // at the final solve endpoint remains unresolved and is not reported, avoiding
                // false events for tangencies where the outgoing sign cannot be observed.
                if j == EVENT_SCAN_SUBDIVISIONS {
                    if let Some((_, gp)) = prev {
                        if is_final_step && event.report_final_endpoint {
                            let crossing = if gp < 0.0 { EventDirection::Rising } else { EventDirection::Falling };
                            if direction_matches(event.direction, crossing) {
                                push_candidate(&mut candidates, event_index, event, solver, x_end, x_end, y_end, h, effective_tol);
                            }
                        } else {
                            new_pending = Some(PendingBoundary {
                                x: x_end,
                                y: y_end.clone(),
                                incoming_positive: gp > 0.0,
                            });
                        }
                    }
                }
                continue;
            }

            if let Some((xp, gp)) = prev {
                let opposite = (gp < 0.0 && gj > 0.0) || (gp > 0.0 && gj < 0.0);
                if opposite {
                    let crossing = if gp < 0.0 { EventDirection::Rising } else { EventDirection::Falling };
                    if direction_matches(event.direction, crossing) {
                        match refine_root(event, solver, xp, gp, xj, gj, x_end, y_end, h, args, effective_tol) {
                            Ok(x_root) => {
                                push_candidate(&mut candidates, event_index, event, solver, x_root, x_end, y_end, h, effective_tol);
                            }
                            Err((_, fail_x)) => {
                                let err_x = fail_x.unwrap_or(xp);
                                if nonfinite_x.is_none_or(|x0| err_x < x0) {
                                    nonfinite_x = Some(err_x);
                                }
                            }
                        }
                    }
                }
            }
            prev = Some((xj, gj));
        }

        if let Some(pending) = new_pending {
            events.pending[event_index] = Some(pending);
        } else if keep_pending {
            events.pending[event_index] = pending_old.take();
        }
    }

    // Sort candidates chronologically, with registration order as tie-breaker.
    candidates.sort_by(|a, b| {
        a.hit
            .x
            .partial_cmp(&b.hit.x)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.hit.index.cmp(&b.hit.index))
    });

    let n = candidates.len();
    let mut used = vec![false; n];
    let mut new_hits: Vec<EventHit> = Vec::new();
    let mut stop: Option<EventStop> = None;

    for i in 0..n {
        if used[i] {
            continue;
        }
        used[i] = true;
        let base_x = candidates[i].hit.x;
        let mut group = vec![i];
        let base_tol = candidates[i].tol;
        for j in (i + 1)..n {
            if used[j] || candidates[j].hit.index == candidates[i].hit.index {
                continue;
            }
            let dt = (candidates[j].hit.x - base_x).abs();
            let tol = base_tol.max(candidates[j].tol);
            if dt <= tol {
                used[j] = true;
                group.push(j);
            }
        }
        // Simultaneous hits are recorded in registration order.
        group.sort_by_key(|&idx| candidates[idx].hit.index);
        for &idx in &group {
            new_hits.push(candidates[idx].hit.clone());
        }
        let term_idx = group.iter().copied().filter(|&idx| candidates[idx].hit.terminal).min_by(|&a, &b| {
            candidates[a]
                .hit
                .x
                .partial_cmp(&candidates[b].hit.x)
                .unwrap_or(Ordering::Equal)
                .then_with(|| candidates[a].hit.index.cmp(&candidates[b].hit.index))
        });
        if let Some(term_idx) = term_idx {
            let hit = &candidates[term_idx].hit;
            stop = Some(if candidates[term_idx].boundary {
                EventStop::Boundary { x: hit.x, y: hit.y.clone() }
            } else {
                EventStop::Inside { x: hit.x, y: hit.y.clone() }
            });
            break;
        }
    }

    if let Some(err_x) = nonfinite_x {
        let stop_before_error = match &stop {
            Some(EventStop::Inside { x, .. }) | Some(EventStop::Boundary { x, .. }) => *x < err_x,
            None => false,
        };
        if !stop_before_error {
            let valid_hits: Vec<EventHit> = new_hits.into_iter().filter(|hit| hit.x < err_x).collect();
            events.hits.extend(valid_hits);
            return Err("event function returned a non-finite value");
        }
    }

    events.hits.extend(new_hits);
    Ok(stop)
}
