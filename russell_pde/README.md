# Russell PDE - Essential tools to solve partial differential equations; not a full-fledged PDE solver <!-- omit from toc -->

[![documentation](https://docs.rs/russell_pde/badge.svg)](https://docs.rs/russell_pde/)

_This crate is part of [Russell - Rust Scientific Library](https://github.com/cpmech/russell)_

## Contents <!-- omit from toc --> 

- [Introduction](#introduction)
  - [Documentation](#documentation)
  - [References](#references)
- [Installation](#installation)
  - [Setting Cargo.toml](#setting-cargotoml)
  - [Optional features](#optional-features)
- [🌟 Examples](#-examples)
  - [Example 1: Solving 1D Poisson equation with Finite Differences](#example-1-solving-1d-poisson-equation-with-finite-differences)
  - [Example 2: Solving 1D problems with Spectral Collocation](#example-2-solving-1d-problems-with-spectral-collocation)
  - [Example 3: Spectral collocation in 2D with transfinite mapping](#example-3-spectral-collocation-in-2d-with-transfinite-mapping)
  - [Example 4: Steady-state heat conduction on a curved quarter-ring](#example-4-steady-state-heat-conduction-on-a-curved-quarter-ring)
  - [Example 5: Brusselator PDE with an ODE solver](#example-5-brusselator-pde-with-an-ode-solver)
- [Test Problems](#test-problems)
  - [Problem 01 — 2D Poisson with mixed BCs](#problem-01--2d-poisson-with-mixed-bcs)
  - [Problem 02 — 2D Poisson `ϕ = y·sin(πx)`](#problem-02--2d-poisson-ϕ--ysinπx)
  - [Problem 03 — 2D Helmholtz/Poisson with mixed BCs](#problem-03--2d-helmholtzpoisson-with-mixed-bcs)
  - [Problem 04 — 2D Poisson on `[-1,1]²` (benchmark)](#problem-04--2d-poisson-on--11-benchmark)
  - [Problem 05 — 2D Poisson polynomial](#problem-05--2d-poisson-polynomial)
  - [Problem 06 — 2D Poisson `ϕ = tanh(1−x+y)`](#problem-06--2d-poisson-ϕ--tanh1xy)
  - [Problem 08 — 2D Poisson on curvilinear domains](#problem-08--2d-poisson-on-curvilinear-domains)
  - [Problem 09 — 2D Laplace (potential flow)](#problem-09--2d-laplace-potential-flow)
  - [1D Problem 02 — Helmholtz heat conduction-convection](#1d-problem-02--helmholtz-heat-conduction-convection)
  - [1D Problem 03 — Helmholtz with flux BC](#1d-problem-03--helmholtz-with-flux-bc)
  - [1D Problem 04 — Trefethen programs 13 and 33](#1d-problem-04--trefethen-programs-13-and-33)
  - [1D Problem 05 — Pozrikidis Helmholtz](#1d-problem-05--pozrikidis-helmholtz)
  - [Metrics — Curvilinear coordinates](#metrics--curvilinear-coordinates)
- [For developers](#for-developers)



## Introduction

This library implements essential tools to solve partial differential equations (PDEs). It does not implement full-fledged PDE solvers for general problems and, hence, this library is quite limited.

A goal is to provide tools to test other crates such as `russell_ode` and `russell_nonlin` because they employ PDE problems as **testing** platforms. The crate also depends on `russell_ode` for the time-dependent Brusselator PDE example and for future time-stepping features.

Currently, simple finite difference operators are implemented, in addition to spectral collocation methods in 1D and 2D. The library also implements the transfinite mapping method to generate meshes on non-rectangular domains.

The linear systems are solved using the System Partitioning Strategy (SPS) or the Lagrange Multipliers Method (LMM).

### Documentation

* [![documentation](https://docs.rs/russell_pde/badge.svg)](https://docs.rs/russell_pde/) — [russell_pde documentation](https://docs.rs/russell_pde/)

### References

1. Kopriva DA (2009) [Implementing Spectral Methods for Partial Differential Equations: Algorithms for Scientists and Engineers](https://link.springer.com/book/10.1007/978-90-481-2261-5), Springer, 394p
2. Trefethen LN (2000) [Spectral Methods in MATLAB](https://epubs.siam.org/doi/book/10.1137/1.9780898719598), SIAM, 165p
3. Pozrikidis C (2014) [Introduction to Finite and Spectral Element Methods Using MATLAB](https://www.routledge.com/9780367378974), 2nd ed, Chapman and Hall/CRC, 806p



## Installation

The default build needs no external library: `russell_lab` ships pure-Rust BLAS/LAPACK kernels and `russell_sparse` has the Iterative solver (pure Rust), so `cargo build` works on every platform, WebAssembly included. See the [main README file](https://github.com/cpmech/russell) for the installation steps of each platform.



### Setting Cargo.toml

[![Crates.io](https://img.shields.io/crates/v/russell_pde.svg)](https://crates.io/crates/russell_pde)

👆 Check the crate version and update your Cargo.toml accordingly:

```toml
[dependencies]
russell_pde = "*"
```

The ODE-coupled example (`ProblemSamples::brusselator_pde`) returns a `russell_ode::System`; add `russell_ode` to your dependencies (for example, `russell_ode = "*"`) to solve it.

### Optional features

The following optional (Rust) features are available:

* `open_blas`: Use OpenBLAS for the dense kernels (needs its development headers)
* `intel_mkl`: Use Intel oneAPI MKL for the dense kernels; takes precedence over `open_blas` when both are enabled
* `umfpack`: Add UMFPACK (SuiteSparse) as a sparse direct solver; a local install under `RUSSELL_LOCAL_PREFIX` takes precedence over the package-manager library
* `mumps`: Add MUMPS as a sparse direct solver; requires a locally compiled MUMPS under `RUSSELL_LOCAL_PREFIX` (Linux, macOS, and Windows with the GNU toolchain)

Without any of these features the build uses the native Rust kernels and the Iterative solver (pure Rust).




## 🌟 Examples

This section illustrates how to use `russell_pde`. See also:

* [More examples in the documentation](https://docs.rs/russell_pde/)
* [Examples directory](https://github.com/cpmech/russell/tree/main/russell_pde/examples)



### Example 1: Solving 1D Poisson equation with Finite Differences

This example solves the Poisson equation in 1D using the Finite Difference Method (FDM):

```text
  ∂²ϕ
- ——— = x    on [0, 1]
  ∂x²

With boundary conditions: ϕ(0) = 0, ϕ(1) = 0
```

The analytical solution is: `ϕ(x) = (x - x³) / 6`

```rust
use russell_lab::approx_eq;
use russell_pde::{Fdm1d, Grid1d, EssentialBcs1d, NaturalBcs1d, StrError};

fn main() -> Result<(), StrError> {
    // Define the problem domain and diffusion coefficient
    let (xmin, xmax) = (0.0, 1.0);
    let kx = 1.0;

    // Set up boundary conditions
    let mut ebcs = EssentialBcs1d::new();
    ebcs.set_homogeneous(); // ϕ(0) = 0, ϕ(1) = 0

    let nbcs = NaturalBcs1d::new();

    // Create uniform grid with 10 subdivisions
    let nx = 10;
    let grid = Grid1d::new_uniform(xmin, xmax, nx)?;

    // Create the solver
    let fdm = Fdm1d::new(grid, ebcs, nbcs, kx)?;

    // Define the source term f(x) = x
    let source = |x: f64| x;

    // Solve using System Partitioning Strategy
    let solution = fdm.solve_sps(0.0, source)?;

    // Verify against analytical solution
    let analytical = |x: f64| (x - x.powi(3)) / 6.0;
    fdm.for_each_coord(|m, x| {
        let error = f64::abs(solution[m] - analytical(x));
        approx_eq(solution[m], analytical(x), 1e-15);
        println!("x = {:.3}, ϕ = {:.6}, error = {:.e}", x, solution[m], error);
    });

    Ok(())
}
```

The output looks like this:

```text
x = 0.000, ϕ = 0.000000, error = 0e0
x = 0.111, ϕ = 0.018290, error = 0e0
x = 0.222, ϕ = 0.035208, error = 0e0
x = 0.333, ϕ = 0.049383, error = 6.938893903907228e-18
x = 0.444, ϕ = 0.059442, error = 6.938893903907228e-18
x = 0.556, ϕ = 0.064015, error = 0e0
x = 0.667, ϕ = 0.061728, error = 0e0
x = 0.778, ϕ = 0.051212, error = 2.7755575615628914e-17
x = 0.889, ϕ = 0.031093, error = 3.469446951953614e-18
x = 1.000, ϕ = 0.000000, error = 0e0
```

### Example 2: Solving 1D problems with Spectral Collocation

This example solves the Poisson equation in 1D using Spectral Collocation:

```text
  ∂²ϕ
- ——— = x    on [0, 1]
  ∂x²

With boundary conditions: ϕ(0) = 0, ϕ(1) = 0
```

The analytical solution is: `ϕ(x) = (x - x³) / 6`

```rust
use russell_lab::approx_eq;
use russell_pde::{Spc1d, EssentialBcs1d, NaturalBcs1d, StrError};

fn main() -> Result<(), StrError> {
    let (xmin, xmax) = (0.0, 1.0);
    let kx = 1.0;

    // Set up boundary conditions
    let mut ebcs = EssentialBcs1d::new();
    ebcs.set_homogeneous();
    let nbcs = NaturalBcs1d::new();

    // Create spectral collocation solver with N=8 polynomial degree
    let nx = 8;
    let spc = Spc1d::new(xmin, xmax, nx, ebcs, nbcs, kx)?;

    // Solve the problem
    let source = |x: f64| x;
    let solution = spc.solve_sps(0.0, source)?;

    // Verify against analytical solution
    let analytical = |x: f64| (x - x.powi(3)) / 6.0;
    spc.for_each_coord(|m, x| {
        let error = f64::abs(solution[m] - analytical(x));
        approx_eq(solution[m], analytical(x), 1e-15);
        println!("x = {:.3}, ϕ = {:.6}, error = {:.e}", x, solution[m], error);
    });

    Ok(())
}
```

Output:

```text
x = 0.000, ϕ = 0.000000, error = 0e0
x = 0.050, ϕ = 0.008232, error = 0e0
x = 0.188, ϕ = 0.030264, error = 1.0408340855860843e-17
x = 0.389, ϕ = 0.054999, error = 4.163336342344337e-17
x = 0.611, ϕ = 0.063812, error = 4.163336342344337e-17
x = 0.812, ϕ = 0.046144, error = 3.469446951953614e-17
x = 0.950, ϕ = 0.015300, error = 2.949029909160572e-17
x = 1.000, ϕ = 0.000000, error = 0e0
```

### Example 3: Spectral collocation in 2D with transfinite mapping

Example: Solving a 2D Poisson equation on a rotated square domain

This example demonstrates the use of `SpcMap2d` (spectral collocation with transfinite mapping) to solve the Poisson equation:

```text
  -k · ∇²u = f    on a unit square rotated by angle α
  u = g           on the boundary (Dirichlet conditions)
```

The analytical solution used for verification is:
```text
  u(x,y) = sin(π·x·cos(α) + π·y·sin(α)) · exp(π·y·cos(α) - π·x·sin(α))
```

The domain is mapped from the reference square (r,s) ∈ [-1,1]×[-1,1] to the physical rotated square via transfinite interpolation.


[See the code](https://github.com/cpmech/russell/tree/main/russell_pde/examples/doc_example_spc_map.rs)

The output looks like this:

```text
N = 20 max(err) = 3.90799e-14
```

And the plot looks like this:

![Solution](data/figures/doc_example_spc_map.svg)

### Example 4: Steady-state heat conduction on a curved quarter-ring

This example solves Laplace's equation `-k ∇²T = 0` on a quarter-annulus (`r ∈ [1, 2]`, `θ ∈ [0, π/2]`) using `SpcMap2d` and `TransfiniteSamples::quarter_ring_2d` with a non-uniform hot inner wall (`T = 100 + 20 cos(2θ)`), a cold outer wall (`T = 20`), and insulated symmetry boundaries (`∂T/∂n = 0`). With `N = 16`, the spectral collocation solution matches the exact polar series solution to `1.6e-11`.

[See the code](https://github.com/cpmech/russell/tree/main/russell_pde/examples/heat_ring_spc_map.rs)

![Quarter-ring heat conduction](data/figures/heat_ring_spc_map.svg)

### Example 5: Brusselator PDE with an ODE solver

> **References for this example**: #1 = Hairer, Nørsett & Wanner (2008), Solving Ordinary Differential Equations I; #2 = Hairer & Wanner (2002), Solving Ordinary Differential Equations II.


This example corresponds to Fig 10.4(a,b) on pages 250 and 251 of Reference #1.
The problem is defined in Eqs (10.10-10.14) on pages 248 and 249 of Reference #1.

If `second_book` is true, this example corresponds to Fig 10.7 on page 151 of Reference #2.
Also, in this case, the problem is defined in Eqs (10.15-10.16) on pages 151 and 152 of Reference #2.

While in the first book the boundary conditions are Neumann-type, in the second book the
boundary conditions are periodic. Also the initial values in the second book are different
from those in the first book.

The model is given by:

```text
∂u                         ⎛ ∂²u   ∂²u ⎞
——— = 1 - 4.4 u + u² v + α ⎜ ——— + ——— ⎟ + I(t,x,y)
∂t                         ⎝ ∂x²   ∂y² ⎠

∂v                         ⎛ ∂²v   ∂²v ⎞
——— =     3.4 u - u² v + α ⎜ ——— + ——— ⎟
∂t                         ⎝ ∂x²   ∂y² ⎠

with:  t ≥ 0,  0 ≤ x ≤ 1,  0 ≤ y ≤ 1
```

where `I(t,x,y)` is the inhomogeneity function (second book) given by:

```text
            ⎧ 5  if (x-0.3)²+(y-0.6)² ≤ 0.1² and t ≥ 1.1
I(t,x,y) =  ⎨
            ⎩ 0  otherwise
```

The first book considers the following Neumann boundary conditions:

```text
∂u          ∂v     
——— = 0     ——— = 0
 →           →
∂n          ∂n     
```

and the following initial conditions (first book):

```text
u(t=0,x,y) = 0.5 + y    v(t=0,x,y) = 1 + 5 x
```

The second book considers periodic boundary conditions on `u`.
However, here we assume periodic on `u` and `v`:

```text
u(t, 0, y) = u(t, 1, y)
u(t, x, 0) = u(t, x, 1)
v(t, 0, y) = v(t, 1, y)   ← Not in the book
v(t, x, 0) = v(t, x, 1)   ← Not in the book
```

The second book considers the following initial conditions:

```text
u(0, x, y) = 22 y pow(1 - y, 1.5)
v(0, x, y) = 27 x pow(1 - x, 1.5)
```

The scalar fields u(x, y) and v(x, y) are mapped over a rectangular grid with
their discrete counterparts represented by:

```text
pᵢⱼ(t) := u(t, xᵢ, yⱼ)
qᵢⱼ(t) := v(t, xᵢ, yⱼ)
```

Thus `ndim = 2 npoint²` with npoint being the number of points along the x or y line.

The second partial derivatives over x and y (Laplacian) are approximated using the
Finite Differences Method (FDM).

The pᵢⱼ and qᵢⱼ values are mapped onto the vectors `U` and `V` as follows:

```text
pᵢⱼ → Uₘ
qᵢⱼ → Vₘ

with m = i + j nx
```

Then, they are stored in a single vector `Y`:

```text
    ┌   ┐
    │ U │
Y = │   │
    │ V │
    └   ┘
```

Thus:

```text
Uₘ = Yₘ  and  Vₘ = Yₛ₊ₘ

where  0 ≤ m ≤ s - 1  and (shift)  s = npoint²
```

In terms of components, we can write:

```text
      ⎧ Uₐ    if a < s
Yₐ =  ⎨
      ⎩ Vₐ₋ₛ  if a ≥ s

where  0 ≤ a ≤ ndim - 1  and  ndim = 2 s
```

The components of the resulting system of equations are defined by:
(the prime indicates time-derivative; no summation over repeated indices):

```text
Uₘ' = 1 - 4.4 Uₘ + Uₘ² Vₘ + Σ Aₘₖ Uₖ
                           k
Vₘ' =     3.4 Uₘ - Uₘ² Vₘ + Σ Aₘₖ Vₖ
                           k

where Aₘₖ are the elements of the discrete Laplacian matrix
```

The components to build the Jacobian matrix are:
(no summation over repeated indices):

```text
∂Uₘ'
———— = -4.4 δₘₙ + 2 Uₘ δₘₙ Vₘ + Aₘₙ
∂Uₙ

∂Uₘ'
———— = Uₘ² δₘₙ
∂Vₙ

∂Vₘ'
———— = 3.4 δₘₙ - 2 Uₘ δₘₙ Vₘ
∂Uₙ

∂Vₘ'
———— = -Uₘ² δₘₙ + Aₘₙ
∂Vₙ

where δₘₙ is the Kronecker delta
```

With `Fₐ := ∂Yₐ/∂t`, the components of the Jacobian matrix can be "assembled" as follows:

```text
      ⎧  ⎧ ∂Uₐ'/∂Uₑ      if e < s
      │  ⎨                          if a < s
∂Fₐ   │  ⎩ ∂Uₐ'/∂Vₑ₋ₛ    if e ≥ s
——— = ⎨
∂Yₑ   │  ⎧ ∂Vₐ₋ₛ'/∂Uₑ    if e < s
      │  ⎨                          if a ≥ s
      ⎩  ⎩ ∂Vₐ₋ₛ'/∂Vₑ₋ₛ  if e ≥ s

where  0 ≤ a ≤ ndim - 1  and  0 ≤ e ≤ ndim - 1
```

#### First book

We solve this problem with Radau5. The approximated solution is generated with `npoint = 21` and is implemented in [brusselator_pde_radau5.rs](https://github.com/cpmech/russell/tree/main/russell_pde/examples/brusselator_pde_radau5.rs). This code will generate a series of files, one for each (dense) output time with `h_out = 0.5`.

The results can then be plotted with [brusselator_pde_plot.rs](https://github.com/cpmech/russell/tree/main/russell_pde/examples/brusselator_pde_plot.rs)

The results are shown below for the `U` field:

![brusselator_pde_radau5_u.svg](data/figures/brusselator_pde_radau5_u.svg)

And below for the `V` field:

![brusselator_pde_radau5_v.svg](data/figures/brusselator_pde_radau5_v.svg)

These figures compare well with the corresponding ones on pages 250 and 251 of Reference #1.

The computations with `russell` are also compared with values obtained with Mathematica. The verification is implemented in [test_radau5_brusselator_pde](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_radau5_brusselator_pde.rs).

The figure below shows the `russell` (blue lines) and Mathematica (red lines) results for the `U` field:

![test_radau5_brusselator_pde_u.svg](data/figures/test_radau5_brusselator_pde_u.svg)

The figure below shows the `russell` (blue lines) and Mathematica (red lines) results for the `V` field:

![test_radau5_brusselator_pde_v.svg](data/figures/test_radau5_brusselator_pde_v.svg)

#### Second book

For the problem in the second book, we run [brusselator_pde_radau5_2nd.rs](https://github.com/cpmech/russell/tree/main/russell_pde/examples/brusselator_pde_radau5_2nd.rs) with `npoint = 129` and `h_out = 1.0`.

The results are shown below for the `U` field:

![brusselator_pde_radau5_2nd_u.svg](data/figures/brusselator_pde_radau5_2nd_u.svg)

And below for the `V` field:

![brusselator_pde_radau5_2nd_v.svg](data/figures/brusselator_pde_radau5_2nd_v.svg)

The code [brusselator_pde_2nd_comparison.rs](https://github.com/cpmech/russell/tree/main/russell_pde/examples/brusselator_pde_2nd_comparison.rs) compares `russell` results with Mathematica results.

The figure below shows the `russell` (blue lines) and Mathematica (red lines) results for the `U` field:

![comparison U](data/figures/brusselator_pde_2nd_comparison_t1_u.svg)

The figure below shows the `russell` (blue lines) and Mathematica (red lines) results for the `V` field:

![comparison V](data/figures/brusselator_pde_2nd_comparison_t1_v.svg)




## Test Problems

The figures below are generated by the tests in the [tests directory](https://github.com/cpmech/russell/tree/main/russell_pde/tests). Each test verifies the numerical solution against an analytical solution with a given tolerance.

### Problem 01 — 2D Poisson with mixed BCs

On `[0,1]²`, two cases: (a) homogeneous Dirichlet all sides, (b) mixed Neumann/Dirichlet. [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob01_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob01_spc.rs)

| FDM                                                    | SPC contour (case a)                                           | SPC contour (case b)                                           |
| ------------------------------------------------------ | -------------------------------------------------------------- | -------------------------------------------------------------- |
| ![prob01 FDM](data/figures/test_2d_prob01_fdm_sps.svg) | ![prob01 SPC a](data/figures/test_2d_prob01_spc_a_contour.svg) | ![prob01 SPC b](data/figures/test_2d_prob01_spc_b_contour.svg) |

### Problem 02 — 2D Poisson `ϕ = y·sin(πx)`

On `[0,1]²` with Dirichlet BCs. Source: `s = −π²y·sin(πx)`. [test code](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob02_fdm.rs)

![prob02 FDM](data/figures/test_2d_prob02_fdm_sps.svg)

### Problem 03 — 2D Helmholtz/Poisson with mixed BCs

On `[0,1]²` with five combinations of Dirichlet/Neumann BCs (DDDD, NNDD, NDND, DNND, DDNN), tested with and without Helmholtz term. [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob03_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob03_spc.rs)

| FDM (case a)                                           | FDM (case b)                                           |
| ------------------------------------------------------ | ------------------------------------------------------ |
| ![prob03 FDM a](data/figures/test_2d_prob03_fdm_a.svg) | ![prob03 FDM b](data/figures/test_2d_prob03_fdm_b.svg) |

| SPC DDDD contour                                                           | SPC DDDD surface                                                                   |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| ![prob03 SPC DDDD hz](data/figures/test_2d_prob03_spc_DDDD_hz_contour.svg) | ![prob03 SPC DDDD hz surface](data/figures/test_2d_prob03_spc_DDDD_hz_surface.svg) |

| SPC Map DDDD contour                                                               | SPC Map DDDD surface                                                                       |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| ![prob03 SPC Map DDDD hz](data/figures/test_2d_prob03_spc_map_DDDD_hz_contour.svg) | ![prob03 SPC Map DDDD hz surface](data/figures/test_2d_prob03_spc_map_DDDD_hz_surface.svg) |

### Problem 04 — 2D Poisson on `[-1,1]²` (benchmark)

Laplace with source `s = 1` and homogeneous Dirichlet BCs. [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob04_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob04_spc.rs)

| FDM                                                    | SPC                                                    |
| ------------------------------------------------------ | ------------------------------------------------------ |
| ![prob04 FDM](data/figures/test_2d_prob04_fdm_sps.svg) | ![prob04 SPC](data/figures/test_2d_prob04_spc_8_a.svg) |

### Problem 05 — 2D Poisson polynomial

On `[-1,1]²`, source `s = −6x`, analytical `ϕ = 1 + x³`. Dirichlet on x-edges, Neumann on y-edges. [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob05_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob05_spc.rs)

| FDM grid (a)                                           | FDM solution (b)                                       | SPC grid (a)                                           | SPC solution (b)                                       |
| ------------------------------------------------------ | ------------------------------------------------------ | ------------------------------------------------------ | ------------------------------------------------------ |
| ![prob05 FDM a](data/figures/test_2d_prob05_fdm_a.svg) | ![prob05 FDM b](data/figures/test_2d_prob05_fdm_b.svg) | ![prob05 SPC a](data/figures/test_2d_prob05_spc_a.svg) | ![prob05 SPC b](data/figures/test_2d_prob05_spc_b.svg) |

### Problem 06 — 2D Poisson `ϕ = tanh(1−x+y)`

On `[-1,1]²` with mixed Dirichlet/Neumann BCs. Source is the Laplacian of the analytical solution. [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob06_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob06_spc.rs)

| FDM grid (a)                                           | FDM solution (b)                                       | SPC grid (a)                                           | SPC solution (b)                                       |
| ------------------------------------------------------ | ------------------------------------------------------ | ------------------------------------------------------ | ------------------------------------------------------ |
| ![prob06 FDM a](data/figures/test_2d_prob06_fdm_a.svg) | ![prob06 FDM b](data/figures/test_2d_prob06_fdm_b.svg) | ![prob06 SPC a](data/figures/test_2d_prob06_spc_a.svg) | ![prob06 SPC b](data/figures/test_2d_prob06_spc_b.svg) |

### Problem 08 — 2D Poisson on curvilinear domains

Kopriva benchmark 7.1.4: `∇²ϕ = −16·ln(r)/r²·sin(4θ)` on quarter-annulus or perforated lozenge. [test code](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob08_spc.rs)

| Ring domain                                                  | Lozenge domain                                                     |
| ------------------------------------------------------------ | ------------------------------------------------------------------ |
| ![prob08 ring](data/figures/test_2d_prob08_spc_map_ring.svg) | ![prob08 lozenge](data/figures/test_2d_prob08_spc_map_lozenge.svg) |

### Problem 09 — 2D Laplace (potential flow)

Kopriva benchmark 7.1.5: Potential flow around a cylinder on a half-ring domain. [test code](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_2d_prob09_spc.rs)

![prob09 SPC Map](data/figures/test_2d_prob09_spc_map.svg)

### 1D Problem 02 — Helmholtz heat conduction-convection

`−k·∂²ϕ/∂x² + α·ϕ = α·ϕ∞` on `[0,0.05]` with fixed left temperature (320°C) and insulated right. [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_1d_prob02_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_1d_prob02_spc.rs)

| FDM                                                       | SPC                                                       |
| --------------------------------------------------------- | --------------------------------------------------------- |
| ![1d prob02 FDM](data/figures/test_1d_prob02_fdm_sps.svg) | ![1d prob02 SPC](data/figures/test_1d_prob02_spc_sps.svg) |

### 1D Problem 03 — Helmholtz with flux BC

`−∂²ϕ/∂x² + ϕ = x²` on `[0,1]` with fixed left (2°C) and flux input (−3 W) at right. [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_1d_prob03_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_1d_prob03_spc.rs)

| FDM                                                       | SPC                                                       |
| --------------------------------------------------------- | --------------------------------------------------------- |
| ![1d prob03 FDM](data/figures/test_1d_prob03_fdm_sps.svg) | ![1d prob03 SPC](data/figures/test_1d_prob03_spc_sps.svg) |

### 1D Problem 04 — Trefethen programs 13 and 33

Program 13: homogeneous Dirichlet; Program 33: Neumann left + Dirichlet right. PDE: `∂²ϕ/∂x² = exp(4x)` on `[−1,1]`. [test code](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_1d_prob04_spc.rs)

| Program 13 (Dirichlet)                                  | Program 33 (Neumann+Dirichlet)                          |
| ------------------------------------------------------- | ------------------------------------------------------- |
| ![1d prob04a SPC](data/figures/test_1d_prob04a_spc.svg) | ![1d prob04b SPC](data/figures/test_1d_prob04b_spc.svg) |

### 1D Problem 05 — Pozrikidis Helmholtz

`∂²ϕ/∂x² + β²·ϕ = 0` on `[0,L]` with Neumann left (g0=1) and Dirichlet right (ϕL=0.2). [test code (FDM)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_1d_prob05_fdm.rs) · [test code (SPC)](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_1d_prob05_spc.rs)

| FDM                                                   | SPC                                                   |
| ----------------------------------------------------- | ----------------------------------------------------- |
| ![1d prob05 FDM](data/figures/test_1d_prob05_fdm.svg) | ![1d prob05 SPC](data/figures/test_1d_prob05_spc.svg) |

### Metrics — Curvilinear coordinates

Covariant and contravariant basis vectors on a curved quadrilateral domain. [test code](https://github.com/cpmech/russell/tree/main/russell_pde/tests/test_metrics2d.rs)

![Metrics](data/figures/test_metrics_2d.svg)

## For developers

* This crate is pure Rust with no C dependencies
* Run the examples with `cargo run --example <name>`
