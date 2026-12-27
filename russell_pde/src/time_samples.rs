use crate::{EssentialBcs2d, Fdm2d, Grid2d, NaturalBcs2d, ProblemSamples, Side};
use russell_lab::Vector;
use russell_ode::System;
use russell_sparse::Sym;

impl ProblemSamples {
    /// Returns the Brusselator reaction-diffusion problem in 2D (parabolic PDE)
    ///
    /// Returns `(system, t0, yy0, args)`
    ///
    /// This example corresponds to Fig 10.4(a,b) on pages 250 and 251 of Reference #1.
    /// The problem is defined in Eqs (10.10-10.14) on pages 248 and 249 of Reference #1.
    ///
    /// If `second_book` is true, this example corresponds to Fig 10.7 on page 151 of Reference #2.
    /// Also, in this case, the problem is defined in Eqs (10.15-10.16) on pages 151 and 152 of Reference #2.
    ///
    /// While in the first book the boundary conditions are Neumann-type, in the second book the
    /// boundary conditions are periodic. Also the initial values in the second book are different
    /// than those in the first book.
    ///
    /// The model is given by:
    ///
    /// ```text
    /// ∂u                         ⎛ ∂²u   ∂²u ⎞
    /// ——— = 1 - 4.4 u + u² v + α ⎜ ——— + ——— ⎟ + I(t,x,y)
    /// ∂t                         ⎝ ∂x²   ∂y² ⎠
    ///
    /// ∂v                         ⎛ ∂²v   ∂²v ⎞
    /// ——— =     3.4 u - u² v + α ⎜ ——— + ——— ⎟
    /// ∂t                         ⎝ ∂x²   ∂y² ⎠
    ///
    /// with:  t ≥ 0,  0 ≤ x ≤ 1,  0 ≤ y ≤ 1
    /// ```
    ///
    /// where `I(t,x,y)` is the inhomogeneity function (second book) given by:
    ///
    /// ```text
    ///             ⎧ 5  if (x-0.3)²+(y-0.6)² ≤ 0.1² and t ≥ 1.1
    /// I(t,x,y) =  ⎨
    ///             ⎩ 0  otherwise
    /// ```
    ///
    /// The first book considers the following Neumann boundary conditions:
    ///
    /// ```text
    /// ∂u          ∂v     
    /// ——— = 0     ——— = 0
    ///  →           →
    /// ∂n          ∂n     
    /// ```
    ///
    /// and the following initial conditions (first book):
    ///
    /// ```text
    /// u(t=0,x,y) = 0.5 + y    v(t=0,x,y) = 1 + 5 x
    /// ```
    ///
    /// The second book considers periodic boundary conditions on `u`.
    /// However, here we assume periodic on `u` and `v`:
    ///
    /// ```text
    /// u(t, 0, y) = u(t, 1, y)
    /// u(t, x, 0) = u(t, x, 1)
    /// v(t, 0, y) = v(t, 1, y)   ← Not in the book
    /// v(t, x, 0) = v(t, x, 1)   ← Not in the book
    /// ```
    ///
    /// The second book considers the following initial conditions:
    ///
    /// ```text
    /// u(0, x, y) = 22 y pow(1 - y, 1.5)
    /// v(0, x, y) = 27 x pow(1 - x, 1.5)
    /// ```
    ///
    /// The scalar fields u(t, x, y) and v(t, x, y) are mapped over a rectangular grid with
    /// their discrete counterparts represented by:
    ///
    /// ```text
    /// pᵢⱼ(t) := u(t, xᵢ, yⱼ)
    /// qᵢⱼ(t) := v(t, xᵢ, yⱼ)
    /// ```
    ///
    /// Thus `ndim = 2 npoint²` with npoint being the number of points along the x or y line.
    ///
    /// The second partial derivatives over x and y (Laplacian) are approximated using the
    /// Finite Differences Method (FDM).
    ///
    /// The pᵢⱼ and qᵢⱼ values are mapped onto the vectors `U` and `V` as follows:
    ///
    /// ```text
    /// pᵢⱼ → Uₘ
    /// qᵢⱼ → Vₘ
    ///
    /// with m = i + j nx
    /// ```
    ///
    /// Then, they are stored in a single vector `Y`:
    ///
    /// ```text
    ///     ┌   ┐
    ///     │ U │
    /// Y = │   │
    ///     │ V │
    ///     └   ┘
    /// ```
    ///
    /// Thus:
    ///
    /// ```text
    /// Uₘ = Yₘ  and  Vₘ = Yₛ₊ₘ
    ///
    /// where  0 ≤ m ≤ s - 1  and (shift)  s = npoint²
    /// ```
    ///
    /// In terms of components, we can write:
    ///
    /// ```text
    ///       ⎧ Uₐ    if a < s
    /// Yₐ =  ⎨
    ///       ⎩ Vₐ₋ₛ  if a ≥ s
    ///
    /// where  0 ≤ a ≤ ndim - 1  and  ndim = 2 s
    /// ```
    ///
    /// The components of the resulting system of equations are defined by:
    /// (the prime indicates time-derivative; no summation over repeated indices):
    ///
    /// ```text
    /// Uₘ' = 1 - 4.4 Uₘ + Uₘ² Vₘ + Σ Aₘₖ Uₖ
    ///                            k
    /// Vₘ' =     3.4 Uₘ - Uₘ² Vₘ + Σ Aₘₖ Vₖ
    ///                            k
    ///
    /// where Aₘₖ are the elements of the discrete Laplacian matrix
    /// ```
    ///
    /// The components to build the Jacobian matrix are:
    /// (no summation over repeated indices):
    ///
    /// ```text
    /// ∂Uₘ'
    /// ———— = -4.4 δₘₙ + 2 Uₘ δₘₙ Vₘ + Aₘₙ
    /// ∂Uₙ
    ///
    /// ∂Uₘ'
    /// ———— = Uₘ² δₘₙ
    /// ∂Vₙ
    ///
    /// ∂Vₘ'
    /// ———— = 3.4 δₘₙ - 2 Uₘ δₘₙ Vₘ
    /// ∂Uₙ
    ///
    /// ∂Vₘ'
    /// ———— = -Uₘ² δₘₙ + Aₘₙ
    /// ∂Vₙ
    ///
    /// where δₘₙ is the Kronecker delta
    /// ```
    ///
    /// With `Fₐ := ∂Yₐ/∂t`, the components of the Jacobian matrix can be "assembled" as follows:
    ///
    /// ```text
    ///       ⎧  ⎧ ∂Uₐ'/∂Uₑ      if e < s
    ///       │  ⎨                          if a < s
    /// ∂Fₐ   │  ⎩ ∂Uₐ'/∂Vₑ₋ₛ    if e ≥ s
    /// ——— = ⎨
    /// ∂Yₑ   │  ⎧ ∂Vₐ₋ₛ'/∂Uₑ    if e < s
    ///       │  ⎨                          if a ≥ s
    ///       ⎩  ⎩ ∂Vₐ₋ₛ'/∂Vₑ₋ₛ  if e ≥ s
    ///
    /// where  0 ≤ a ≤ ndim - 1  and  0 ≤ e ≤ ndim - 1
    /// ```
    ///
    /// # Input
    ///
    /// * `alpha` -- the α coefficient
    /// * `npoint` -- the number of points along one direction on the grid
    /// * `second_book` -- implements the model from the second book (Reference #2)
    /// * `ignore_diffusion` -- ignore the diffusion term (convenient for debugging)
    ///
    /// # Output
    ///
    /// * `system` -- the ODE system
    /// * `t0` -- initial t
    /// * `yy0` -- initial `Y0 = [U0, V0]ᵀ`
    /// * `args: Fdm2d` -- the 2D finite-difference grid and discrete Laplacian
    ///
    /// # References
    ///
    /// 1. Hairer E, Nørsett, SP, Wanner G (2008) Solving Ordinary Differential Equations I.
    ///    Non-stiff Problems. Second Revised Edition. Corrected 3rd printing 2008. Springer Series
    ///    in Computational Mathematics, 528p
    /// 2. Hairer E, Wanner G (2002) Solving Ordinary Differential Equations II.
    ///    Stiff and Differential-Algebraic Problems. Second Revised Edition.
    ///    Corrected 2nd printing 2002. Springer Series in Computational Mathematics, 614p
    ///
    /// # Note
    ///
    /// To solve the returned `System`, add `russell_ode` to your dependencies and use its
    /// `OdeSolver` and `Params` types.
    pub fn brusselator_pde<'a>(
        alpha: f64,
        npoint: usize,
        second_book: bool,
        ignore_diffusion: bool,
    ) -> (System<'a, Fdm2d<'a>>, f64, Vector, Fdm2d<'a>) {
        // constants
        let (kx, ky) = (-alpha, -alpha);
        let (xmin, xmax) = (0.0, 1.0);
        let (ymin, ymax) = (0.0, 1.0);
        let (nx, ny) = (npoint, npoint);
        let s = npoint * npoint;
        let ndim = 2 * s;

        // number of non-zeros in the Jacobian
        let band = 5;
        let jac_nnz = if ignore_diffusion {
            4 * s // 4 diagonal matrices (diffusion ignored)
        } else {
            4 * s + 2 * s * band // 4 diagonal matrices + 2 banded (laplacian) matrices
        };

        // system
        let mut system = System::new(ndim, move |f, t, yy, fdm: &mut Fdm2d<'a>| {
            fdm.for_each_coord(|m, x, y| {
                let um = yy[m];
                let vm = yy[s + m];
                let um2 = um * um;
                f[m] = 1.0 - 4.4 * um + um2 * vm;
                f[s + m] = 3.4 * um - um2 * vm;
                if !ignore_diffusion {
                    fdm.loop_over_molecule(m, |k, amk| {
                        let uk = yy[k];
                        let vk = yy[s + k];
                        f[m] += amk * uk;
                        f[s + m] += amk * vk;
                    });
                }
                if second_book {
                    if t >= 1.1 {
                        let dx = x - 0.3;
                        let dy = y - 0.6;
                        let inhomogeneity = if dx * dx + dy * dy <= 0.01 { 5.0 } else { 0.0 };
                        f[m] += inhomogeneity;
                    }
                }
            });
            Ok(())
        });

        // function to compute the Jacobian matrix
        system
            .set_jacobian(Some(jac_nnz), Sym::No, move |jj, aa, _x, yy, fdm: &mut Fdm2d<'a>| {
                jj.reset();
                let mut nnz_count = 0;
                for m in 0..s {
                    let um = yy[m];
                    let vm = yy[s + m];
                    let um2 = um * um;
                    jj.put(m, m, aa * (-4.4 + 2.0 * um * vm)).unwrap();
                    jj.put(m, s + m, aa * (um2)).unwrap();
                    jj.put(s + m, m, aa * (3.4 - 2.0 * um * vm)).unwrap();
                    jj.put(s + m, s + m, aa * (-um2)).unwrap();
                    nnz_count += 4;
                    if !ignore_diffusion {
                        fdm.loop_over_molecule(m, |n, amn| {
                            jj.put(m, n, aa * (amn)).unwrap();
                            jj.put(s + m, s + n, aa * (amn)).unwrap();
                            nnz_count += 2;
                        });
                    }
                }
                assert_eq!(nnz_count, jac_nnz);
                Ok(())
            })
            .unwrap();

        // allocate the grid
        let grid = Grid2d::new_uniform(xmin, xmax, ymin, ymax, nx, ny).unwrap();

        // allocate the essential boundary conditions (EBCs) handler
        let mut ebcs = EssentialBcs2d::new();
        if second_book {
            ebcs.set_periodic(true, true);
        }

        // natural boundary conditions (NBCs) handler
        let mut nbcs = NaturalBcs2d::new();
        if !second_book {
            nbcs.set(Side::Xmin, |_, _| 0.0);
            nbcs.set(Side::Xmax, |_, _| 0.0);
            nbcs.set(Side::Ymin, |_, _| 0.0);
            nbcs.set(Side::Ymax, |_, _| 0.0);
        }

        // discrete laplacian
        let fdm = Fdm2d::new(grid, ebcs, nbcs, kx, ky).unwrap();

        // initial values
        let t0 = 0.0;
        let mut yy0 = Vector::new(ndim);
        if second_book {
            fdm.for_each_coord(|m, x, y| {
                yy0[m] = 22.0 * y * f64::powf(1.0 - y, 1.5);
                yy0[s + m] = 27.0 * x * f64::powf(1.0 - x, 1.5);
            });
        } else {
            fdm.for_each_coord(|m, x, y| {
                yy0[m] = 0.5 + y; // u0
                yy0[s + m] = 1.0 + 5.0 * x; // v0
            });
        }

        // results
        (system, t0, yy0, fdm)
    }
}

#[cfg(test)]
mod tests {
    use crate::ProblemSamples;
    use russell_ode::{Method, OdeSolver, Params};

    #[test]
    fn brusselator_pde_no_diffusion_works() {
        let (system, t0, mut yy0, mut args) = ProblemSamples::brusselator_pde(2e-3, 3, false, true);
        assert_eq!(system.get_ndim(), 18);
        assert_eq!(system.get_jac_nnz(), 36);
        let mut params = Params::new(Method::Radau5);
        params.set_tolerances(1e-3, 1e-3, None).unwrap();
        let mut solver = OdeSolver::new(params, system).unwrap();
        solver.solve(&mut yy0, t0, 0.01, Some(0.01), &mut args, None).unwrap();
        assert!(yy0.as_data().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn brusselator_pde_works() {
        let (system, t0, mut yy0, mut args) = ProblemSamples::brusselator_pde(2e-3, 3, false, false);
        assert_eq!(system.get_ndim(), 18);
        assert_eq!(system.get_jac_nnz(), 126);
        let mut params = Params::new(Method::Radau5);
        params.set_tolerances(1e-3, 1e-3, None).unwrap();
        let mut solver = OdeSolver::new(params, system).unwrap();
        solver.solve(&mut yy0, t0, 0.01, Some(0.01), &mut args, None).unwrap();
        assert!(yy0.as_data().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn brusselator_pde_second_book_inhomogeneity_works() {
        let (system, _t0, yy0, mut args) = ProblemSamples::brusselator_pde(0.1, 9, true, true);
        assert_eq!(system.get_ndim(), 162);
        assert_eq!(system.get_jac_nnz(), 324);

        // One explicit Euler step from t=1.1 to t=1.2 checks the second-book
        // periodic setup and the inhomogeneity applied at t >= 1.1.
        let s = 81;
        let mut yy = yy0.clone();
        let mut expected = yy0.clone();
        args.for_each_coord(|m, x, y| {
            let u = yy0[m];
            let v = yy0[s + m];
            let u2v = u * u * v;
            let mut du = 1.0 - 4.4 * u + u2v;
            let dv = 3.4 * u - u2v;
            let dx = x - 0.3;
            let dy = y - 0.6;
            if dx * dx + dy * dy <= 0.01 {
                du += 5.0;
            }
            expected[m] = u + 0.1 * du;
            expected[s + m] = v + 0.1 * dv;
        });

        let params = Params::new(Method::FwEuler);
        let mut solver = OdeSolver::new(params, system).unwrap();
        solver.solve(&mut yy, 1.1, 1.2, Some(0.1), &mut args, None).unwrap();
        russell_lab::vec_approx_eq(&yy, &expected, 1e-13);
    }
}
