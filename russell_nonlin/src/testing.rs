//! Non-intrusive verification helpers for [`System`] derivatives (`Gu` and `Gλ`).

use crate::{StrError, SupStatus, System, TrialPhase};
use russell_lab::{Vector, algo::num_jacobian, mat_approx_eq, vec_approx_eq};
use russell_sparse::CooMatrix;

/// Relative perturbation stepsize (`6e-6 ≈ ε^(1/3)`) for central finite-difference verification of `Gλ`
const CHECK_GGL_H_REL: f64 = 6.0e-6;

/// Checks `Gu = ∂G/∂u` at `(u_at, l_at)` against central finite differences
pub fn check_ggu<'a, A>(system: &System<'a, A>, l_at: f64, u_at: &Vector, args: &mut A, tol: f64) -> Result<(), StrError> {
    if u_at.dim() != system.ndim {
        return Err("u_at.dim() must be equal to ndim");
    }

    // analytical Gu
    let mut ggu = CooMatrix::new(system.ndim, system.ndim, system.nnz_ggu, system.sym_ggu).unwrap();
    let mut ggl = Vector::new(system.ndim);
    (system.calc_jac)(&mut ggu, &mut ggl, l_at, u_at, args)?;

    // numerical Jacobian
    let num = num_jacobian(system.ndim, l_at, u_at, 1.0, args, system.calc_gg.as_ref())?;
    let ana = ggu.as_dense();

    // check
    mat_approx_eq(&ana, &num, tol);
    Ok(())
}

/// Evaluates `Gλ = ∂G/∂λ` at `(u_at, l_at)` from step-start `(u0, l0)` via central finite differences
///
/// When `update_secondary_state` is registered, `backup_secondary_state` must already hold the
/// step-start `(u0, l0)` snapshot. Each probe restores that snapshot, updates secondary variables
/// to `(u_at, l_at ± δ)` with [`TrialPhase::Corrector`], evaluates `calc_gg`, and finally restores
/// `(u_at, l_at)` so `args` keeps its current trial state on return.
#[allow(clippy::too_many_arguments)]
fn calc_num_ggl<'a, A>(
    system: &System<'a, A>,
    ggl_out: &mut Vector,
    u0: &Vector,
    l0: f64,
    u_at: &Vector,
    l_at: f64,
    h_rel: f64,
    gg_plus: &mut Vector,
    gg_minus: &mut Vector,
    args: &mut A,
) -> Result<SupStatus, StrError> {
    let delta = h_rel * f64::max(1.0, f64::abs(l_at));
    if let Some(sup) = system.update_secondary_state.as_ref() {
        // +δ probe
        if let Some(restore) = system.restore_secondary_state.as_ref() {
            restore(args);
        }
        let ok_plus = match sup(TrialPhase::Corrector, u0, u_at, l0, l_at + delta, args) {
            Ok(SupStatus::Continue) => {
                if let Err(e) = (system.calc_gg)(gg_plus, l_at + delta, u_at, args) {
                    if let Some(restore) = system.restore_secondary_state.as_ref() {
                        restore(args);
                    }
                    let _ = sup(TrialPhase::Corrector, u0, u_at, l0, l_at, args);
                    return Err(e);
                }
                true
            }
            Ok(_) => false,
            Err(e) => {
                if let Some(restore) = system.restore_secondary_state.as_ref() {
                    restore(args);
                }
                let _ = sup(TrialPhase::Corrector, u0, u_at, l0, l_at, args);
                return Err(e);
            }
        };

        // -δ probe
        if let Some(restore) = system.restore_secondary_state.as_ref() {
            restore(args);
        }
        let ok_minus = match sup(TrialPhase::Corrector, u0, u_at, l0, l_at - delta, args) {
            Ok(SupStatus::Continue) => {
                if let Err(e) = (system.calc_gg)(gg_minus, l_at - delta, u_at, args) {
                    if let Some(restore) = system.restore_secondary_state.as_ref() {
                        restore(args);
                    }
                    let _ = sup(TrialPhase::Corrector, u0, u_at, l0, l_at, args);
                    return Err(e);
                }
                true
            }
            Ok(_) => false,
            Err(e) => {
                if let Some(restore) = system.restore_secondary_state.as_ref() {
                    restore(args);
                }
                let _ = sup(TrialPhase::Corrector, u0, u_at, l0, l_at, args);
                return Err(e);
            }
        };

        // restore trial state (u_at, l_at)
        if let Some(restore) = system.restore_secondary_state.as_ref() {
            restore(args);
        }
        let status_at = sup(TrialPhase::Corrector, u0, u_at, l0, l_at, args)?;
        if status_at != SupStatus::Continue {
            return Ok(status_at);
        }

        match (ok_plus, ok_minus) {
            (true, true) => {
                let inv_two_delta = 0.5 / delta;
                for i in 0..system.ndim {
                    ggl_out[i] = (gg_plus[i] - gg_minus[i]) * inv_two_delta;
                }
            }
            (false, true) => {
                (system.calc_gg)(gg_plus, l_at, u_at, args)?;
                let inv_delta = 1.0 / delta;
                for i in 0..system.ndim {
                    ggl_out[i] = (gg_plus[i] - gg_minus[i]) * inv_delta;
                }
            }
            (true, false) => {
                (system.calc_gg)(gg_minus, l_at, u_at, args)?;
                let inv_delta = 1.0 / delta;
                for i in 0..system.ndim {
                    ggl_out[i] = (gg_plus[i] - gg_minus[i]) * inv_delta;
                }
            }
            (false, false) => return Ok(SupStatus::Retry),
        }
        return Ok(SupStatus::Continue);
    }

    (system.calc_gg)(gg_plus, l_at + delta, u_at, args)?;
    (system.calc_gg)(gg_minus, l_at - delta, u_at, args)?;
    let inv_two_delta = 0.5 / delta;
    for i in 0..system.ndim {
        ggl_out[i] = (gg_plus[i] - gg_minus[i]) * inv_two_delta;
    }
    Ok(SupStatus::Continue)
}

/// Checks `Gλ = ∂G/∂λ` at `(u_at, l_at)` against central finite differences
///
/// Evaluates around `(u₀, λ₀) = (u_at, l_at)`. For path-dependent systems with secondary state
/// evaluated at an incremented trial state `(u_at, l_at) ≠ (u₀, λ₀)`, use [`check_ggl_step`].
pub fn check_ggl<'a, A>(system: &System<'a, A>, l_at: f64, u_at: &Vector, args: &mut A, tol: f64) -> Result<(), StrError> {
    check_ggl_step(system, l_at, u_at, l_at, u_at, args, tol)
}

/// Checks `Gλ = ∂G/∂λ` at trial state `(u_at, l_at)` reached from step-start `(u0, l0)`
///
/// `args` must hold the committed secondary state at `(u0, l0)` on entry. When secondary-state
/// callbacks are registered, this function snapshots `(u0, l0)`, updates `args` to `(u_at, l_at)`
/// before calling `calc_jac`, evaluates central finite differences with path-consistent secondary
/// updates from `(u0, l0)`, and restores `args` back to `(u0, l0)` before returning.
pub fn check_ggl_step<'a, A>(system: &System<'a, A>, l0: f64, u0: &Vector, l_at: f64, u_at: &Vector, args: &mut A, tol: f64) -> Result<(), StrError> {
    if u0.dim() != system.ndim || u_at.dim() != system.ndim {
        return Err("u0.dim() and u_at.dim() must be equal to ndim");
    }
    if let Some(backup) = system.backup_secondary_state.as_ref() {
        backup(args);
    }
    if let Some(prep) = system.prepare_to_iterate.as_ref() {
        prep(args);
    }
    if let Some(sup) = system.update_secondary_state.as_ref() {
        let status = sup(TrialPhase::Predictor, u0, u_at, l0, l_at, args);
        if status != Ok(SupStatus::Continue) {
            if let Some(restore) = system.restore_secondary_state.as_ref() {
                restore(args);
            }
            return match status {
                Err(e) => Err(e),
                Ok(_) => Err("secondary state update did not continue at (u_at, l_at)"),
            };
        }
    }

    let mut ggu = CooMatrix::new(system.ndim, system.ndim, system.nnz_ggu, system.sym_ggu).unwrap();
    let mut ggl_ana = Vector::new(system.ndim);
    let ana_res = (system.calc_jac)(&mut ggu, &mut ggl_ana, l_at, u_at, args);
    if let Err(e) = ana_res {
        if let Some(restore) = system.restore_secondary_state.as_ref() {
            restore(args);
        }
        return Err(e);
    }

    let mut ggl_num = Vector::new(system.ndim);
    let mut gg_plus = Vector::new(system.ndim);
    let mut gg_minus = Vector::new(system.ndim);
    let num_res = calc_num_ggl(
        system,
        &mut ggl_num,
        u0,
        l0,
        u_at,
        l_at,
        CHECK_GGL_H_REL,
        &mut gg_plus,
        &mut gg_minus,
        args,
    );
    if let Some(restore) = system.restore_secondary_state.as_ref() {
        restore(args);
    }
    if num_res? != SupStatus::Continue {
        return Err("secondary state update did not continue during numerical Gλ evaluation");
    }

    vec_approx_eq(&ggl_ana, &ggl_num, tol);
    Ok(())
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::{check_ggl, check_ggl_step, check_ggu};
    use crate::{SupStatus, System, TrialPhase};
    use russell_lab::Vector;
    use russell_sparse::Sym;

    #[test]
    fn check_ggu_and_check_ggl_work_at_nonzero_lambda_and_with_secondary_state() {
        // 1. Stateless system whose Gu and Gλ both depend explicitly on λ ≠ 0:
        //    G(u, λ) = [ (1 + 2λ) u₀² - λ³ ,  u₁ - λ u₀ ]
        let system = System::new(
            2,
            Some(4),
            Sym::No,
            |gg, l, u, _args: &mut u8| {
                gg[0] = (1.0 + 2.0 * l) * u[0] * u[0] - l * l * l;
                gg[1] = u[1] - l * u[0];
                Ok(())
            },
            |ggu, ggl, l, u, _args: &mut u8| {
                ggu.put(0, 0, 2.0 * (1.0 + 2.0 * l) * u[0]).unwrap();
                ggu.put(1, 0, -l).unwrap();
                ggu.put(1, 1, 1.0).unwrap();
                ggl[0] = 2.0 * u[0] * u[0] - 3.0 * l * l;
                ggl[1] = -u[0];
                Ok(())
            },
        )
        .unwrap();
        let u = Vector::from(&[1.3, -0.4]);
        check_ggu(&system, 0.75, &u, &mut 0u8, 1e-10).unwrap();
        check_ggl(&system, 0.75, &u, &mut 0u8, 1e-9).unwrap();
        assert_eq!(
            check_ggu(&system, 0.75, &Vector::new(3), &mut 0u8, 1e-10),
            Err("u_at.dim() must be equal to ndim")
        );

        // 2. Stateful path-dependent system: σ₁ = σ₀ + E (u₁ - u₀) - (1 - λ₁)² c₀ when plastic
        #[derive(Clone, Debug, PartialEq)]
        struct Local {
            sig: f64,
            sig_bkp: f64,
            prep_calls: usize,
        }
        let e_mod = 100.0;
        let c0 = 10.0;
        let f_ext = 15.0;
        let mut stateful = System::new(
            1,
            Some(1),
            Sym::No,
            move |gg, _l, _u, st: &mut Local| {
                gg[0] = st.sig - f_ext;
                Ok(())
            },
            move |ggu, ggl, l, _u, _st: &mut Local| {
                ggu.put(0, 0, e_mod).unwrap();
                ggl[0] = 2.0 * (1.0 - l) * c0;
                Ok(())
            },
        )
        .unwrap();
        stateful
            .set_backup_secondary_state(|st: &mut Local| {
                st.sig_bkp = st.sig;
            })
            .set_restore_secondary_state(|st: &mut Local| {
                st.sig = st.sig_bkp;
            })
            .set_prepare_to_iterate(|st: &mut Local| {
                st.prep_calls += 1;
            })
            .set_update_secondary_state(move |phase, u0, u1, _l0, l1, st: &mut Local| {
                if phase == TrialPhase::Corrector {
                    st.sig = st.sig_bkp;
                }
                if l1 > 2.0 {
                    return Ok(SupStatus::Retry);
                }
                let msr = 1.0 - l1;
                st.sig = st.sig + e_mod * (u1[0] - u0[0]) - msr * msr * c0;
                Ok(SupStatus::Continue)
            });

        let u0 = Vector::from(&[0.1]);
        let u_at = Vector::from(&[0.25]);
        let mut st = Local {
            sig: 12.0,
            sig_bkp: 0.0,
            prep_calls: 0,
        };
        check_ggl_step(&stateful, -0.5, &u0, 0.3, &u_at, &mut st, 1e-9).unwrap();
        // committed step-start secondary state is restored cleanly on exit
        assert_eq!(st.sig, 12.0);
        assert_eq!(st.prep_calls, 1);

        // dimension mismatch and non-continue SUP status are reported cleanly
        assert_eq!(
            check_ggl_step(&stateful, 0.0, &Vector::new(2), 0.3, &u_at, &mut st, 1e-9),
            Err("u0.dim() and u_at.dim() must be equal to ndim")
        );
        assert_eq!(
            check_ggl_step(&stateful, 0.0, &u0, 2.5, &u_at, &mut st, 1e-9),
            Err("secondary state update did not continue at (u_at, l_at)")
        );
        assert_eq!(st.sig, 12.0);
    }
}
