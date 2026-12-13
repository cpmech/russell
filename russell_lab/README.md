# Russell Lab - Scientific laboratory for linear algebra and numerical mathematics <!-- omit from toc --> 

[![documentation](https://docs.rs/russell_lab/badge.svg)](https://docs.rs/russell_lab/)


_This crate is part of [Russell - Rust Scientific Library](https://github.com/cpmech/russell)_



## Contents <!-- omit from toc --> 

- [Introduction](#introduction)
  - [Documentation](#documentation)
  - [External crates](#external-crates)
- [Installation](#installation)
  - [Setting Cargo.toml up](#setting-cargotoml-up)
  - [Optional features](#optional-features)
  - [Performance of the backends](#performance-of-the-backends)
- [🌟 Examples](#-examples)
  - [Running an example with Intel MKL](#running-an-example-with-intel-mkl)
  - [Sorting a few values in place](#sorting-a-few-values-in-place)
  - [Check first and second derivatives](#check-first-and-second-derivatives)
  - [Bessel functions](#bessel-functions)
  - [Linear fitting](#linear-fitting)
  - [Chebyshev adaptive interpolation (given function)](#chebyshev-adaptive-interpolation-given-function)
  - [Chebyshev adaptive interpolation (given data)](#chebyshev-adaptive-interpolation-given-data)
  - [Chebyshev adaptive interpolation (given noisy data)](#chebyshev-adaptive-interpolation-given-noisy-data)
  - [Lagrange interpolation](#lagrange-interpolation)
  - [Solution of a 1D PDE using spectral collocation](#solution-of-a-1d-pde-using-spectral-collocation)
  - [Numerical integration: perimeter of ellipse](#numerical-integration-perimeter-of-ellipse)
  - [Finding a local minimum and a root](#finding-a-local-minimum-and-a-root)
  - [Finding all roots in an interval](#finding-all-roots-in-an-interval)
  - [Computing the pseudo-inverse matrix](#computing-the-pseudo-inverse-matrix)
  - [Matrix visualization](#matrix-visualization)
  - [Computing eigenvalues and eigenvectors](#computing-eigenvalues-and-eigenvectors)
  - [Cholesky factorization](#cholesky-factorization)
  - [QR factorization and linear least squares](#qr-factorization-and-linear-least-squares)
  - [Read a table-formatted data file](#read-a-table-formatted-data-file)
- [OS information](#os-information)
- [About the column major representation](#about-the-column-major-representation)
- [Benchmarks](#benchmarks)
  - [Chebyshev polynomial evaluation](#chebyshev-polynomial-evaluation)
  - [Jacobi Rotation versus LAPACK DSYEV](#jacobi-rotation-versus-dsyev)
- [For developers](#for-developers)



## Introduction

This library implements specialized mathematical functions (e.g., Bessel, Erf, Gamma) and functions to perform linear algebra computations (e.g., Matrix, Vector, Matrix-Vector, Eigen-decomposition, SVD). This library also implements a set of helpful functions for comparing floating-point numbers, measuring computer time, reading table-formatted data, and more.

The code shall be implemented in *native Rust* code as much as possible. However, light interfaces ("wrappers") are implemented for some of the best tools available in numerical mathematics, including [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) and [Intel MKL](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2023-2/overview.html).

The code is organized in modules:

* `algo` — algorithms that depend on the other modules (e.g., Lagrange interpolation)
* `base` — "base" functionality to help other modules
* `check` — functions to assist in unit and integration testing
* `math` — mathematical (specialized) functions and constants
* `matrix` — [NumMatrix] struct and associated functions
* `matvec` — functions operating on matrices and vectors
* `os_info` — operating-system, hardware, and CPU-topology information
* `small` — calculations with small matrices and vectors on the stack
* `vector` — [NumVector] struct and associated functions

For linear algebra, the main structures are `NumVector` and `NumMatrix`, which are generic Vector and Matrix structures. The Matrix data is stored as [column-major](#about-the-column-major-representation). `Vector` and `Matrix` are `f64` aliases of `NumVector` and `NumMatrix`, respectively, while `ComplexVector` and `ComplexMatrix` are their `Complex64` aliases.

The linear algebra functions currently handle only `(f64, i32)` pairs, i.e., accessing the `(double, int)` C functions. We also consider `(Complex64, i32)` pairs.

There are many functions for linear algebra, such as (for Real and Complex types):

* Vector addition, copy, inner and outer products, norms, and more
* Matrix addition, multiplication, copy, singular-value decomposition, eigenvalues, pseudo-inverse, inverse, norms, and more
* Matrix-vector multiplication, and more
* Solution of dense linear systems with symmetric or non-symmetric coefficient matrices, and more
* Reading and writing files, `linspace`, grid generators, Stopwatch, linear fitting, and more
* Checking results, comparing floating point numbers, and verifying the correctness of derivatives; see `russell_lab::check`

### Documentation

* [![documentation](https://docs.rs/russell_lab/badge.svg)](https://docs.rs/russell_lab/) — [russell_lab documentation](https://docs.rs/russell_lab/)

### External crates

A few other third-party crates related to numerical mathematics and associated disciplines are listed below:

* [lambert_w](https://github.com/JSorngard/lambert_w) — Computes the [Lambert W function](https://mathworld.wolfram.com/LambertW-Function.html)
* [figsvg](https://github.com/cpmech/figsvg) — Pure-Rust zero-dependency SVG generator for publication plots and diagrams
* [vismatrix](https://github.com/cpmech/vismatrix) — Visualize the pattern of non-zero values of a matrix
* [benchmark-russell](https://github.com/cpmech/benchmark-russell) — Performance benchmarks for this project



## Installation

The default build needs no external library: the BLAS/LAPACK kernels are pure Rust (`algebra_linear`). The optional `open_blas` and `intel_mkl` features link an accelerator instead; [the main README file](https://github.com/cpmech/russell) has the installation steps for each platform.



### Setting Cargo.toml up

[![Crates.io](https://img.shields.io/crates/v/russell_lab.svg)](https://crates.io/crates/russell_lab)

👆 Check the crate version and update your Cargo.toml accordingly:

```toml
[dependencies]
russell_lab = "*"
```

### Optional features

The default build uses [`algebra_linear`](https://crates.io/crates/algebra_linear),
a crate of pure-Rust BLAS/LAPACK kernels: no external library to install, nothing to
link, and every target -- `wasm32-unknown-unknown` included -- builds. The following
optional (Rust) features are available:

* `open_blas`: Use OpenBLAS for the dense kernels (needs its development headers)
* `intel_mkl`: Use Intel oneAPI MKL for the dense kernels; takes precedence over `open_blas` when both are enabled

The [main README file](https://github.com/cpmech/russell) has the installation
steps for each platform.

`algebra_linear` is licensed BSD-3-Clause, because it is a port of LAPACK, which is also BSD-3-Clause.
This crate is MIT. A binary distribution of this crate links `algebra_linear` into
the executable, so it must reproduce that crate's copyright notice and conditions
as well as this one.

### Performance of the backends

The native routines are the default because they need nothing installed, but an
accelerator is faster for large problems. Measured with `--release` (this
workspace's profile: `lto = true`, `codegen-units = 1`) on an Intel Core
i9-13900KF, best of 5 to 20 runs, with OpenBLAS pinned to one thread so the
kernels are compared like for like:

| operation | size | native | `open_blas` | ratio |
| --- | --- | --- | --- | --- |
| `mat_mat_mul` (`dgemm`) | 256 × 256 | 0.85 ms (39 GFLOP/s) | 0.43 ms (79 GFLOP/s) | 2.0x |
| `mat_mat_mul` (`dgemm`) | 512 × 512 | 6.76 ms (40 GFLOP/s) | 3.31 ms (81 GFLOP/s) | 2.0x |
| `mat_mat_mul` (`dgemm`) | 1024 × 1024 | 51.04 ms (42 GFLOP/s) | 24.69 ms (87 GFLOP/s) | 2.1x |
| `solve_lin_sys` (`dgesv`) | 128 | 0.94 ms | 0.05 ms | 19x |
| `solve_lin_sys` (`dgesv`) | 512 | 98.02 ms | 1.60 ms | 61x |

The matrix multiplication kernels reach about half the throughput of a tuned
BLAS on one core, roughly 2x slower -- OpenBLAS uses a more developed micro-kernel
and packing scheme than the AVX2 kernel here. The linear solver is further behind:
`dgetrf` is not blocked, so the LU factorization misses the cache on larger
matrices, and that is where most of the gap comes from.

OpenBLAS also threads by default. With its own thread count on the same 32-core
machine, `dgemm` at 1024 × 1024 takes 2.97 ms (723 GFLOP/s) and `dgesv` at 512
takes 1.06 ms; the native routines run on one thread and have no threading of
their own.

Reproduce with the example, once per backend (run-to-run variation is about 5%):

```bash
cargo run --release --example backend_benchmark
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    cargo run --release --example backend_benchmark --features open_blas
```

Both thread variables are needed because OpenMP builds of OpenBLAS read
`OMP_NUM_THREADS` and ignore `OPENBLAS_NUM_THREADS`.



## 🌟 Examples

This section illustrates how to use `russell_lab`. See also:

* [More examples in the documentation](https://docs.rs/russell_lab/)
* [Examples directory](https://github.com/cpmech/russell/tree/main/russell_lab/examples)



### Running an example with Intel MKL

Consider the following [code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/base_auxiliary_blas.rs):

```rust
use russell_lab::*;

fn main() -> Result<(), StrError> {
    println!("Using Intel MKL  = {}", using_intel_mkl());
    println!("BLAS num threads = {}", get_num_threads());
    set_num_threads(2);
    println!("BLAS num threads = {}", get_num_threads());
    Ok(())
}
```

First, run the example with the native routines (default). There is no BLAS
library, so the thread count is one and setting it is a no-op:

```bash
cargo run --example base_auxiliary_blas
```

```text
Using Intel MKL  = false
BLAS num threads = 1
BLAS num threads = 1
```

Second, run the code with the `intel_mkl` feature (or `open_blas` for OpenBLAS):

```bash
cargo run --example base_auxiliary_blas --features intel_mkl
```

Then, the output looks like this:

```text
Using Intel MKL  = true
BLAS num threads = 24
BLAS num threads = 2
```



### Sorting a few values in place

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/base_sort_small.rs)

```rust
use russell_lab::base::{sort2, sort3, sort4};
use russell_lab::StrError;

fn main() -> Result<(), StrError> {
    // sorting slices with the standard function
    let mut u2 = vec![2.0, 1.0];
    let mut u3 = vec![3.0, 1.0, 2.0];
    let mut u4 = vec![3.0, 1.0, 4.0, 2.0];
    u2.sort_by(|a, b| a.partial_cmp(b).unwrap());
    u3.sort_by(|a, b| a.partial_cmp(b).unwrap());
    u4.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("u2 = {:?}", u2);
    println!("u3 = {:?}", u3);
    println!("u4 = {:?}", u4);
    assert_eq!(&u2, &[1.0, 2.0]);
    assert_eq!(&u3, &[1.0, 2.0, 3.0]);
    assert_eq!(&u4, &[1.0, 2.0, 3.0, 4.0]);

    // sorting a small number of values
    let (mut a2, mut b2) = (2.0, 1.0);
    sort2(&mut a2, &mut b2);
    println!("a2, b2 = {:?}, {:?}", a2, b2);
    assert_eq!((a2, b2), (1.0, 2.0));

    let (mut a3, mut b3, mut c3) = (3.0, 1.0, 2.0);
    sort3(&mut a3, &mut b3, &mut c3);
    println!("a3, b3, c3 = {:?}, {:?}, {:?}", a3, b3, c3);
    assert_eq!((a3, b3, c3), (1.0, 2.0, 3.0));

    let (mut a4, mut b4, mut c4, mut d4) = (3.0, 1.0, 4.0, 2.0);
    sort4(&mut a4, &mut b4, &mut c4, &mut d4);
    println!("a4, b4, c4, d4 = {:?}, {:?}, {:?}, {:?}", a4, b4, c4, d4);
    assert_eq!((a4, b4, c4, d4), (1.0, 2.0, 3.0, 4.0));
    Ok(())
}
```



### Check first and second derivatives

Check the implementation of the first and second derivatives of f(x) (illustrated below).

![Inverted and shifted Runge's equation](data/figures/test_function_002.svg)

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/check_1st_and_2nd_derivatives.rs)

```rust
use russell_lab::algo::NoArgs;
use russell_lab::check::{deriv1_approx_eq, deriv2_approx_eq};
use russell_lab::{StrError, Vector};

fn main() -> Result<(), StrError> {
    // f(x)
    let f = |x: f64, _: &mut NoArgs| Ok(1.0 / 2.0 - 1.0 / (1.0 + 16.0 * x * x));

    // g(x) = df/dx(x)
    let g = |x: f64, _: &mut NoArgs| Ok((32.0 * x) / f64::powi(1.0 + 16.0 * f64::powi(x, 2), 2));

    // h(x) = d²f/dx²(x)
    let h = |x: f64, _: &mut NoArgs| {
        Ok((-2048.0 * f64::powi(x, 2)) / f64::powi(1.0 + 16.0 * f64::powi(x, 2), 3)
            + 32.0 / f64::powi(1.0 + 16.0 * f64::powi(x, 2), 2))
    };

    let xx = Vector::linspace(-2.0, 2.0, 9)?;
    let args = &mut 0;
    println!("{:>4}{:>23}{:>23}", "x", "df/dx", "d²f/dx²");
    for x in xx {
        let dfdx = g(x, args)?;
        let d2dfx2 = h(x, args)?;
        println!("{:>4}{:>23}{:>23}", x, dfdx, d2dfx2);
        deriv1_approx_eq(dfdx, x, args, 1e-10, f);
        deriv2_approx_eq(d2dfx2, x, args, 1e-9, f);
    }
    Ok(())
}
```

Output:

```text
   x                  df/dx                d²f/dx²
  -2   -0.01514792899408284  -0.022255803368229403
-1.5   -0.03506208911614317   -0.06759718081851025
  -1   -0.11072664359861592   -0.30612660289029103
-0.5                  -0.64                 -2.816
   0                      0                     32
 0.5                   0.64                 -2.816
   1    0.11072664359861592   -0.30612660289029103
 1.5    0.03506208911614317   -0.06759718081851025
   2    0.01514792899408284  -0.022255803368229403
```



### Bessel functions

Plotting the Bessel J0, J1, and J2 functions:

```rust
use figsvg::Axes;
use russell_lab::math::{bessel_j0, bessel_j1, bessel_jn, GOLDEN_RATIO};
use russell_lab::{StrError, Vector};
use std::path::Path;

const OUT_DIR: &str = "/tmp/russell_lab/";

fn main() -> Result<(), StrError> {
    // values
    let xx = Vector::linspace(0.0, 15.0, 101)?;
    let j0 = xx.get_mapped(|x| bessel_j0(x));
    let j1 = xx.get_mapped(|x| bessel_j1(x));
    let j2 = xx.get_mapped(|x| bessel_jn(2, x));
    // plot
    if false {
        // switch to true to generate the SVG figure
        let mut ax = Axes::new();
        ax.plot(xx.as_data(), j0.as_data()).label("J0");
        ax.plot(xx.as_data(), j1.as_data()).label("J1");
        ax.plot(xx.as_data(), j2.as_data()).label("J2");
        ax.grid_labels_legend("$x$", "$J_0(x),\\,J_1(x),\\,J_2(x)$");
        std::fs::create_dir_all(OUT_DIR).map_err(|_| "cannot create output directory")?;
        let path = format!("{}/math_bessel_functions_1.svg", OUT_DIR);
        ax.save(Path::new(&path), GOLDEN_RATIO * 280.0, 280.0)
            .map_err(|_| "cannot save figure")?;
    }
    Ok(())
}
```

Output:

![Bessel functions](data/figures/math_bessel_functions_1.svg)



### Linear fitting

Fit a line through a set of points. The line has slope `m` and intercepts the y axis at `x=0` with `y(x=0) = c`.

```rust
use russell_lab::algo::linear_fitting;
use russell_lab::{approx_eq, StrError};

fn main() -> Result<(), StrError> {
    // model: c is the y value @ x = 0; m is the slope
    let x = [0.0, 1.0, 3.0, 5.0];
    let y = [1.0, 0.0, 2.0, 4.0];
    let (c, m) = linear_fitting(&x, &y, false)?;
    println!("c = {}, m = {}", c, m);
    approx_eq(c, 0.1864406779661015, 1e-15);
    approx_eq(m, 0.6949152542372882, 1e-15);
    Ok(())
}
```

Results:

![Linear fitting](data/figures/algo_linear_fitting_1.svg)



### Chebyshev adaptive interpolation (given function)

This example illustrates the use of `InterpChebyshev` to interpolate data given a function.

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/algo_interp_chebyshev_adapt.rs)

Results:

![Chebyshev interpolation (given function)](data/figures/algo_interp_chebyshev_adapt.svg)



### Chebyshev adaptive interpolation (given data)

This example illustrates the use of `InterpChebyshev` to interpolate discrete data.

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/algo_interp_chebyshev_data.rs)

Results:

![Chebyshev interpolation (given data)](data/figures/algo_interp_chebyshev_data.svg)



### Chebyshev adaptive interpolation (given noisy data)

This example illustrates the use of `InterpChebyshev` to interpolate noisy data.

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/algo_interp_chebyshev_noisy_data.rs)

Results:

![Chebyshev interpolation (given noisy data)](data/figures/algo_interp_chebyshev_noisy_data.svg)



### Lagrange interpolation

This example illustrates the use of `InterpLagrange` with a Chebyshev-Gauss-Lobatto grid to interpolate Runge's equation.

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/algo_interp_lagrange.rs)

Results:

![algo_interp_lagrange](data/figures/algo_interp_lagrange.svg)



### Solution of a 1D PDE using spectral collocation

This example illustrates the solution of a 1D PDE using the spectral collocation method. It employs the InterpLagrange struct.

```text
d²u     du          x
——— - 4 —— + 4 u = e  + C
dx²     dx

    -4 e
C = ——————
    1 + e²

x ∈ [-1, 1]
```

Boundary conditions:

```text
u(-1) = 0  and  u(1) = 0
```

Reference solution:

```text
        x   sinh(1)  2x   C
u(x) = e  - ——————— e   + —
            sinh(2)       4
```

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/algo_lorene_1d_pde_spectral_collocation.rs)

Results:

![algo_lorene_1d_pde_spectral_collocation](data/figures/algo_lorene_1d_pde_spectral_collocation.svg)



### Numerical integration: perimeter of ellipse

```rust
use russell_lab::algo::Quadrature;
use russell_lab::math::{elliptic_e, PI};
use russell_lab::{approx_eq, StrError};

fn main() -> Result<(), StrError> {
    //  Determine the perimeter P of an ellipse of length 2 and width 1
    //
    //      2π
    //     ⌠   ____________________
    // P = │ \╱ ¼ sin²(θ) + cos²(θ)  dθ
    //     ⌡
    //    0

    let mut quad = Quadrature::new();
    let args = &mut 0;
    let perimeter = quad.integrate(0.0, 2.0 * PI, args, |theta, _| {
        Ok(f64::sqrt(
            0.25 * f64::powi(f64::sin(theta), 2) + f64::powi(f64::cos(theta), 2),
        ))
    })?;
    println!("\nperimeter = {}", perimeter);

    // complete elliptic integral of the second kind E(0.75)
    let ee = elliptic_e(PI / 2.0, 0.75)?;

    // reference solution
    let ref_perimeter = 4.0 * ee;
    approx_eq(perimeter, ref_perimeter, 1e-14);
    Ok(())
}
```



### Finding a local minimum and a root

This example finds the local minimum between 0.1 and 0.3 and the root between 0.3 and 0.4 for the function illustrated below

![finding a local minimum](data/figures/test_function_005.svg)

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/algo_min_and_root_solver_brent.rs)

The output looks like:

```text
x_optimal = 0.20000000003467466

Number of function evaluations   = 18
Number of Jacobian evaluations   = 0
Number of iterations             = 18
Error estimate                   = unavailable
Total computation time           = 6.11µs

x_root = 0.3397874957748173

Number of function evaluations   = 10
Number of Jacobian evaluations   = 0
Number of iterations             = 9
Error estimate                   = unavailable
Total computation time           = 907ns
```


### Finding all roots in an interval

This example employs a Chebyshev interpolant to find all roots of a function in an interval. The method uses adaptive interpolation followed by calculating the eigenvalues of the companion matrix. These eigenvalues equal the roots of the polynomial. After that, a simple Newton refining (polishing) algorithm is applied.

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/algo_root_finding_chebyshev.rs)

The output looks like:

```text
N = 184
roots =
┌                     ┐
│ 0.04109147217011577 │
│  0.1530172326889439 │
│ 0.25340124027487965 │
│ 0.33978749525956276 │
│ 0.47590538542276967 │
│  0.5162732673126048 │
└                     ┘
f @ roots =
┌           ┐
│  1.84E-08 │
│ -1.51E-08 │
│ -2.40E-08 │
│  9.53E-09 │
│ -1.16E-08 │
│ -5.80E-09 │
└           ┘
refined roots =
┌                     ┐
│ 0.04109147155278252 │
│ 0.15301723213859994 │
│ 0.25340124149692184 │
│   0.339787495774806 │
│ 0.47590538689192813 │
│  0.5162732665558162 │
└                     ┘
f @ refined roots =
┌           ┐
│  6.66E-16 │
│ -2.22E-16 │
│ -2.22E-16 │
│  1.33E-15 │
│  4.44E-16 │
│ -2.22E-16 │
└           ┘
```

The function and the roots are illustrated in the figure below.

![All roots in an interval](data/figures/algo_root_finding_chebyshev.svg)

**References**

1. Boyd JP (2002) Computing zeros on a real interval through Chebyshev expansion
   and polynomial rootfinding, SIAM Journal of Numerical Analysis, 40(5):1666-1682
2. Boyd JP (2013) Finding the zeros of a univariate equation: proxy rootfinders,
   Chebyshev interpolation, and the companion matrix, SIAM Journal of Numerical
   Analysis, 55(2):375-396.
3. Boyd JP (2014) Solving Transcendental Equations: The Chebyshev Polynomial Proxy
   and Other Numerical Rootfinders, Perturbation Series, and Oracles, SIAM, pp460



### Computing the pseudo-inverse matrix

```rust
use russell_lab::{mat_pseudo_inverse, Matrix, StrError};

fn main() -> Result<(), StrError> {
    // set matrix
    let mut a = Matrix::from(&[
      [1.0, 0.0], //
      [0.0, 1.0], //
      [0.0, 1.0], //
    ]);
    let a_copy = a.clone();

    // compute pseudo-inverse matrix
    let mut ai = Matrix::new(2, 3);
    mat_pseudo_inverse(&mut ai, &mut a)?;

    // compare with solution
    let ai_correct = "┌                ┐\n\
                      │ 1.00 0.00 0.00 │\n\
                      │ 0.00 0.50 0.50 │\n\
                      └                ┘";
    assert_eq!(format!("{:.2}", ai), ai_correct);

    // compute a ⋅ ai
    let (m, n) = a.dims();
    let mut a_ai = Matrix::new(m, m);
    for i in 0..m {
        for j in 0..m {
            for k in 0..n {
                a_ai.add(i, j, a_copy.get(i, k) * ai.get(k, j));
            }
        }
    }

    // check: a ⋅ ai ⋅ a = a
    let mut a_ai_a = Matrix::new(m, n);
    for i in 0..m {
        for j in 0..n {
            for k in 0..m {
                a_ai_a.add(i, j, a_ai.get(i, k) * a_copy.get(k, j));
            }
        }
    }
    let a_ai_a_correct = "┌           ┐\n\
                          │ 1.00 0.00 │\n\
                          │ 0.00 1.00 │\n\
                          │ 0.00 1.00 │\n\
                          └           ┘";
    assert_eq!(format!("{:.2}", a_ai_a), a_ai_a_correct);
    Ok(())
}
```



### Matrix visualization

We can use the fantastic tool named [vismatrix](https://github.com/cpmech/vismatrix/) to visualize the pattern of non-zero values of a matrix. With `vismatrix`, we can click on each circle and investigate the numeric values as well.

The function `mat_write_vismatrix` writes the input data file for `vismatrix`.

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/matrix_visualization.rs)

After generating the "dot-smat" file, run the following command:

```bash
vismatrix /tmp/russell_lab/matrix_visualization.smat
```

Output:

![Matrix visualization](data/figures/matrix_vizualization.png)



### Computing eigenvalues and eigenvectors

```rust
use russell_lab::*;

fn main() -> Result<(), StrError> {
    // set matrix
    let data = [[2.0, 0.0, 0.0], [0.0, 3.0, 4.0], [0.0, 4.0, 9.0]];
    let mut a = Matrix::from(&data);

    // allocate output arrays
    let m = a.nrow();
    let mut l_real = Vector::new(m);
    let mut l_imag = Vector::new(m);
    let mut v_real = Matrix::new(m, m);
    let mut v_imag = Matrix::new(m, m);

    // perform the eigen-decomposition
    mat_eigen(&mut l_real, &mut l_imag, &mut v_real, &mut v_imag, &mut a)?;

    // check results
    assert_eq!(
        format!("{:.1}", l_real),
        "┌      ┐\n\
         │ 11.0 │\n\
         │  1.0 │\n\
         │  2.0 │\n\
         └      ┘"
    );
    assert_eq!(
        format!("{}", l_imag),
        "┌   ┐\n\
         │ 0 │\n\
         │ 0 │\n\
         │ 0 │\n\
         └   ┘"
    );

    // check eigen-decomposition (similarity transformation) of a
    // symmetric matrix with real-only eigenvalues and eigenvectors
    let a_copy = Matrix::from(&data);
    let lam = Matrix::diagonal(l_real.as_data());
    let mut a_v = Matrix::new(m, m);
    let mut v_l = Matrix::new(m, m);
    let mut err = Matrix::filled(m, m, f64::MAX);
    mat_mat_mul(&mut a_v, 1.0, &a_copy, &v_real, 0.0)?;
    mat_mat_mul(&mut v_l, 1.0, &v_real, &lam, 0.0)?;
    mat_add(&mut err, 1.0, &a_v, -1.0, &v_l)?;
    approx_eq(mat_norm(&err, Norm::Max), 0.0, 1e-15);
    Ok(())
}
```



### Cholesky factorization

```rust
use russell_lab::*;

fn main() -> Result<(), StrError> {
    // set the matrix
    #[rustfmt::skip]
    let mut a = Matrix::from(&[
        [  4.0,  12.0, -16.0],
        [ 12.0,  37.0, -43.0],
        [-16.0, -43.0,  98.0],
    ]);

    // create a copy because the factorization will overwrite the
    // lower part of the original matrix
    let a_original = a.clone();

    // perform factorization
    mat_cholesky(&mut a, false)?;

    // the result is stored in the lower triangle of a
    // so, let's extract it into a separate matrix
    let (m, n) = a.dims();
    let mut l = Matrix::new(m, n);
    for i in 0..m {
        for j in 0..=i {
            l.set(i, j, a.get(i, j));
        }
    }

    // compare with the solution
    #[rustfmt::skip]
    let l_correct = Matrix::from(&[
        [ 2.0, 0.0, 0.0],
        [ 6.0, 1.0, 0.0],
        [-8.0, 5.0, 3.0],
    ]);
    mat_approx_eq(&l, &l_correct, 1e-15);

    // check:  l ⋅ lᵀ = a
    let m = a.nrow();
    let mut l_lt = Matrix::new(m, m);
    for i in 0..m {
        for j in 0..m {
            for k in 0..m {
                l_lt.add(i, j, l.get(i, k) * l.get(j, k));
            }
        }
    }
    mat_approx_eq(&l_lt, &a_original, 1e-15);
    Ok(())
}
```



### QR factorization and linear least squares

Compute full or reduced (thin) Householder QR factorizations with `mat_qr` and solve full-column-rank linear least-squares problems `min_x ‖A ⋅ x - b‖₂` with `mat_lstsq` (without explicitly forming `Q`).

[See the code](https://github.com/cpmech/russell/tree/main/russell_lab/examples/mat_lstsq_polynomial_fit.rs)

```rust
use russell_lab::{approx_eq, mat_lstsq, vec_approx_eq, Matrix, StrError, Vector};

fn main() -> Result<(), StrError> {
    // Fit y = c0 + c1 * x to noisy samples
    let x = [0.0, 1.0, 3.0, 5.0];
    let b = Vector::from(&[1.0, 0.0, 2.0, 4.0]);
    let a = Matrix::initialized(4, 2, |i, j| if j == 0 { 1.0 } else { x[i] });

    let mut coeffs = Vector::new(2);
    let residual_norm = mat_lstsq(&mut coeffs, &a, &b)?;

    vec_approx_eq(&coeffs, &[0.1864406779661015, 0.6949152542372882], 1e-14);
    approx_eq(residual_norm, 1.2755856082865611, 1e-14);
    Ok(())
}
```

Results for fitting noisy samples of `y = sin(π x) + 0.3 x²` with polynomials of degree 1, 3, and 5:

![Least-squares polynomial fit via Householder QR](data/figures/mat_lstsq_polynomial_fit.svg)



### Read a table-formatted data file

The goal is to read the following file (`clay-data.txt`):

```text
# Fujinomori clay test results

     sr        ea        er   # header
1.00000  -6.00000   0.10000   
2.00000   7.00000   0.20000   
3.00000   8.00000   0.20000   # << look at this line

# comments plus new lines are OK

4.00000   9.00000   0.40000   
5.00000  10.00000   0.50000   

# bye
```

The code below illustrates how to do it.

Each column (`sr`, `ea`, `er`) is accessible via the `get` method of the [HashMap].

```rust
use russell_lab::{read_table, StrError};
use std::collections::HashMap;
use std::env;
use std::path::PathBuf;

fn main() -> Result<(), StrError> {
    // get the asset's full path
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let full_path = root.join("data/tables/clay-data.txt");

    // read the file
    let labels = &["sr", "ea", "er"];
    let table: HashMap<String, Vec<f64>> = read_table(&full_path, Some(labels))?;

    // check the columns
    assert_eq!(table.get("sr").unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(table.get("ea").unwrap(), &[-6.0, 7.0, 8.0, 9.0, 10.0]);
    assert_eq!(table.get("er").unwrap(), &[0.1, 0.2, 0.2, 0.4, 0.5]);
    Ok(())
}
```



## OS information

`get_os_info()` reports the Linux distribution, kernel, GPU, CPU, memory, and
hybrid CPU topology. The `os_info` binary prints the same report, and its
`--cpu-plan` mode prints the P/E topology and benchmark thread plan as shell
assignments:

```bash
cargo run --release --bin os_info
cargo run --release --bin os_info -- --cpu-plan
```

## About the column major representation

Only the COL-MAJOR representation is considered here.

```text
    ┌     ┐  row_major = {0, 3,
    │ 0 3 │               1, 4,
A = │ 1 4 │               2, 5};
    │ 2 5 │
    └     ┘  col_major = {0, 1, 2,
    (m × n)               3, 4, 5}

Aᵢⱼ = col_major[i + j·m] = row_major[i·n + j]
        ↑
COL-MAJOR IS ADOPTED HERE
```

The main reason to use the **col-major** representation is to make the code work better with BLAS/LAPACK written in Fortran. Although those libraries have functions to handle row-major data, they usually add an overhead due to temporary memory allocation and copies, including transposing matrices. Moreover, the row-major versions of some BLAS/LAPACK libraries produce incorrect results (notably the DSYEV).



## Benchmarks

Need to install:

```bash
cargo install cargo-criterion
```

Run the benchmarks with:

```bash
bash ./zscripts/benchmark.bash
```

### Chebyshev polynomial evaluation

Comparison of the performances of `InterpChebyshev::eval` implementing the Clenshaw algorithm and `InterpChebyshev::eval_using_trig` using the trigonometric functions.

![Chebyshev evaluation (small)](data/figures/bench_chebyshev_eval_small.svg)

![Chebyshev evaluation (large)](data/figures/bench_chebyshev_eval_large.svg)


### Jacobi rotation versus DSYEV

Comparison of the performances of `mat_eigen_sym_jacobi` (Jacobi rotation) versus
`mat_eigen_sym`, which runs the tridiagonal `dsyev` pipeline: the native Rust
implementation by default, or LAPACK through the C shim with `open_blas`/`intel_mkl`.

![Jacobi Rotation versus LAPACK DSYEV (1-5)](data/figures/bench_mat_eigen_sym_1-5.svg)

![Jacobi Rotation versus LAPACK DSYEV (1-32)](data/figures/bench_mat_eigen_sym_1-32.svg)



## For developers

* The `c_code` directory contains a thin C shim for the optional external BLAS/LAPACK libraries (OpenBLAS or Intel MKL)
* The `build.rs` file uses the crate `cc` to compile the C shim when `open_blas` or `intel_mkl` is enabled
