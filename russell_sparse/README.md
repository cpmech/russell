# Russell Sparse — Sparse matrices and linear solvers <!-- omit from toc -->

<p align="left">
  <a href="https://docs.rs/russell_sparse/"><img alt="documentation" src="https://docs.rs/russell_sparse/badge.svg"></a>
  <a href="https://crates.io/crates/russell_sparse"><img alt="crates.io" src="https://img.shields.io/crates/v/russell_sparse.svg"></a>
  <a href="https://github.com/cpmech/matrix-market"><img alt="matrix assets" src="https://img.shields.io/badge/assets-cpmech%2Fmatrix--market-1f425f"></a>
  <a href="https://doi.org/10.1002/nme.7545"><img alt="DOI" src="https://img.shields.io/badge/DOI-10.1002%2Fnme.7545-blue"></a>
</p>

`russell_sparse` provides sparse matrix storage (COO, CSC, CSR), three solver backends,
Matrix Market I/O, and the benchmark tools used to compare them. It is part of the
[Russell - Rust Scientific Library](https://github.com/cpmech/russell).

> **Benchmark assets:** the 44 Matrix Market matrices used by the tools in
> [`src/bin`](https://github.com/cpmech/russell/tree/main/russell_sparse/src/bin)
> are hosted separately in [cpmech/matrix-market](https://github.com/cpmech/matrix-market).
> That repository contains seven compressed archives, SHA-256 checksums, and
> extraction instructions.

## Contents <!-- omit from toc -->

- [References](#references)
- [Introduction](#introduction)
  - [Solver backends](#solver-backends)
  - [Complex Numbers Support](#complex-numbers-support)
  - [Documentation](#documentation)
- [Installation](#installation)
  - [Setting Cargo.toml](#setting-cargotoml)
  - [Optional features](#optional-features)
- [🌟 Examples](#-examples)
  - [Solve a tiny sparse linear system using the Iterative solver](#solve-a-tiny-sparse-linear-system-using-the-iterative-solver)
  - [Solve a complex sparse linear system using the Iterative solver](#solve-a-complex-sparse-linear-system-using-the-iterative-solver)
  - [Warm-start (`solve_warm`) and multiple right-hand sides (`solve_many`)](#warm-start-solve_warm-and-multiple-right-hand-sides-solve_many)
- [Tools](#tools)
  - [Matrix Market assets](#matrix-market-assets)
  - [solve_matrix_market](#solve_matrix_market)
  - [xtract_matrix_market](#xtract_matrix_market)
  - [xcompare_matrix_market](#xcompare_matrix_market)
  - [Matrix metadata](#matrix-metadata)
  - [machine_info](#machine_info)
  - [Benchmark runner](#benchmark-runner)
- [For developers](#for-developers)

## References

1. Pedroso DM (2024) [Caveats of three direct linear solvers for finite element analyses](https://onlinelibrary.wiley.com/doi/10.1002/nme.7545), _International Journal for Numerical Methods in Engineering_, doi.org/10.1002/nme.7545.

## Introduction

This library implements tools for handling sparse matrices and functions to solve sparse linear systems with three backends:

### Solver backends

| Backend | Kind | Availability | Notes |
|---|---|---|---|
| **Iterative** | Krylov + AMG / ILUTP / RAS | Pure Rust, always available | The default backend (via `algebra_linear::iterative`); `Auto` selects dense LU (`n <= 256`), `AutoSpd`, or `AutoGeneral`, and `IterativeMethod` overrides with explicit presets |
| [**UMFPACK**](https://github.com/DrTimothyAldenDavis/SuiteSparse) | Unsymmetric multifrontal LU | `umfpack` feature | Recommended for general sequential use |
| [**MUMPS**](https://mumps-solver.org) | Multifrontal LU | `mumps` feature | Very large systems; supports multithreaded execution |

Performance benchmarks and the comparison harness are available in
[benchmark-russell](https://github.com/cpmech/benchmark-russell).

### Complex Numbers Support

This crate fully supports both real (`f64`) and complex (`Complex64`) numbers. You can use the complex variants of the data structures and solvers, such as `ComplexCooMatrix` and `ComplexSolverUMFPACK`, seamlessly.

This library implements three storage formats for sparse matrices:

* COO: COOrdinates matrix, also known as a sparse triplet.
* CSC: Compressed Sparse Column matrix
* CSR: Compressed Sparse Row matrix

The COO matrix is the best when we need to update the values of the matrix because it has easy access to the triples (i, j, aij). For instance, the repetitive access is the primary use case for codes based on the finite element method (FEM) for approximating partial differential equations. Moreover, the COO matrix allows storing duplicate entries; for example, the triple `(0, 0, 123.0)` can be stored as two triples `(0, 0, 100.0)` and `(0, 0, 23.0)`. Again, this is the primary need for FEM codes because of the so-called assembly process where elements add to the same positions in the "global stiffness" matrix. Nonetheless, the duplicate entries must be summed up at some stage for the linear solver (e.g., MUMPS, UMFPACK). These linear solvers also use the more memory-efficient storage formats CSC and CSR. See the [russell_sparse documentation](https://docs.rs/russell_sparse) for further information.

This library also provides functions to read and write Matrix Market files containing (huge) sparse matrices that can be used in performance benchmarking or other studies. The `read_matrix_market()` function reads a Matrix Market file and returns a `CooMatrix` or `ComplexCooMatrix`. To write a Matrix Market file, convert a COO matrix to `CscMatrix` (summing any duplicates) and call `CscMatrix::write_matrix_market()` (or `ComplexCscMatrix::write_matrix_market()`). The `write_matrix_market` method also writes an SMAT file (almost like the Matrix Market format) without the header and with zero-based indices. The SMAT file can be given to the fantastic [Vismatrix](https://github.com/cpmech/vismatrix) tool to visualize the sparse matrix structure and values interactively; see the example below.

![readme-vismatrix](https://raw.githubusercontent.com/cpmech/russell/main/russell_sparse/data/figures/readme-vismatrix.png)

### Documentation

* [![documentation](https://docs.rs/russell_sparse/badge.svg)](https://docs.rs/russell_sparse/) — [russell_sparse documentation](https://docs.rs/russell_sparse/)
* See also a [paper concerning some caveats with the sparse solvers (freely available)](https://onlinelibrary.wiley.com/doi/10.1002/nme.7545).


## Installation

The default build needs no external library: the sparse solver is pure Rust (the Iterative backend from `algebra_linear::iterative`). The optional `umfpack` and `mumps` features link external direct solvers, and `open_blas`/`intel_mkl` accelerate the dense kernels; [the main README file](https://github.com/cpmech/russell) has the installation steps for each platform.

### Setting Cargo.toml

[![Crates.io](https://img.shields.io/crates/v/russell_sparse.svg)](https://crates.io/crates/russell_sparse)

👆 Check the crate version and update your Cargo.toml accordingly:

```toml
[dependencies]
russell_sparse = "*"
```

### Optional features

The following optional (Rust) features are available:

* `open_blas`: Use OpenBLAS for the dense kernels (needs its development headers)
* `intel_mkl`: Use Intel oneAPI MKL for the dense kernels; takes precedence over `open_blas` when both are enabled
* `umfpack`: Add UMFPACK (SuiteSparse) as a sparse direct solver; a local install under `RUSSELL_LOCAL_PREFIX` takes precedence over the package-manager library
* `mumps`: Add MUMPS as a sparse direct solver; requires a locally compiled MUMPS under `RUSSELL_LOCAL_PREFIX` (Linux, macOS, and Windows with the GNU toolchain)

UMFPACK is optional and off by default. With `umfpack`, the build first checks for a local install at `$RUSSELL_LOCAL_PREFIX/include/umfpack` and `$RUSSELL_LOCAL_PREFIX/lib/umfpack`. If that installation is not there — or `RUSSELL_LOCAL_PREFIX` is unset — it falls back to the system library found with `pkg-config` (or the usual include/library directories), and fails as usual if neither is available. The local installation therefore takes precedence, and a build links only one of the two sources. The default build uses the Iterative solver; enable `umfpack` to add UMFPACK. On Windows the sources differ by toolchain: the GNU toolchain uses the MSYS2 package (through `MSYS2_PREFIX`), and the MSVC toolchain uses a vcpkg install (`VCPKG_ROOT` or `VCPKG_INSTALLATION_ROOT`). MUMPS needs the GNU toolchain there: its Windows build is MinGW objects plus gfortran, which MSVC cannot link.

MUMPS is independent of UMFPACK and always comes from `RUSSELL_LOCAL_PREFIX`, which must then be set and exported. The layout is fixed:

```text
$RUSSELL_LOCAL_PREFIX/include/umfpack     $RUSSELL_LOCAL_PREFIX/lib/umfpack
$RUSSELL_LOCAL_PREFIX/include/mumps       $RUSSELL_LOCAL_PREFIX/lib/mumps
```

A prefix that is set but does not contain UMFPACK produces a build warning and the system fallback; a missing MUMPS install fails the build naming the path it expected. The directory of the selected UMFPACK must also be reachable by the dynamic loader at run time, since the two SuiteSparse builds share the `libumfpack.so.6` soname.

The [main README file](https://github.com/cpmech/russell) has the installation steps for each platform.



### WebAssembly

With the default features (Iterative solver, no external libraries) the crate builds for `wasm32-unknown-unknown` and `wasm32-wasip1`. On the browser target the Matrix Market and JSON file helpers compile but return errors, since there is no filesystem; WASI provides one when the runtime preopens a directory. A smoke test preprocesses and solves a small system on the browser target, where there is no `std::time::Instant` (timers use `web-time`) and no filesystem, so the Iterative path is exercised there rather than only compiled.

## 🌟 Examples

This section illustrates how to use `russell_sparse`. See also:

* [More examples in the documentation](https://docs.rs/russell_sparse/)
* [Examples directory](https://github.com/cpmech/russell/tree/main/russell_sparse/examples)



### Solve a tiny sparse linear system using the Iterative solver

```rust
use russell_lab::{vec_approx_eq, Vector};
use russell_sparse::prelude::*;
use russell_sparse::StrError;

fn main() -> Result<(), StrError> {
    // constants
    let ndim = 3; // number of rows = number of columns
    let nnz = 5; // number of non-zero values

    // allocate solver
    let mut solver = SolverIterative::new()?;

    // allocate the coefficient matrix
    let mut coo = CooMatrix::new(ndim, ndim, nnz, Sym::No)?;
    coo.put(0, 0, 0.2)?;
    coo.put(0, 1, 0.2)?;
    coo.put(1, 0, 0.5)?;
    coo.put(1, 1, -0.25)?;
    coo.put(2, 2, 0.25)?;

    // print matrix
    let a = coo.as_dense();
    let correct = "┌                   ┐\n\
                   │   0.2   0.2     0 │\n\
                   │   0.5 -0.25     0 │\n\
                   │     0     0  0.25 │\n\
                   └                   ┘";
    assert_eq!(format!("{}", a), correct);

    // call preprocess
    solver.preprocess(&coo, None)?;

    // allocate two right-hand side vectors
    let b = Vector::from(&[1.0, 1.0, 1.0]);

    // calculate the solution
    let mut x = Vector::new(ndim);
    solver.solve(&mut x, &b, false)?;
    let correct = vec![3.0, 2.0, 4.0];
    vec_approx_eq(&x, &correct, 1e-14);
    Ok(())
}
```

### Solve a complex sparse linear system using the Iterative solver

```rust
use russell_lab::{complex_vec_approx_eq, cpx, ComplexVector};
use russell_sparse::prelude::*;
use russell_sparse::StrError;

fn main() -> Result<(), StrError> {
    let ndim = 3;
    let nnz = 7;

    // allocate solver
    let mut solver = ComplexSolverIterative::new()?;

    // allocate the coefficient matrix
    //   ┌                      ┐
    //   │  2+1i  -1-1i     0   │
    //   │ -1-1i   2+2i  -1+1i  │
    //   │   0    -1+1i   2-1i  │
    //   └                      ┘
    let mut coo = ComplexCooMatrix::new(ndim, ndim, nnz, Sym::No)?;
    coo.put(0, 0, cpx!(2.0, 1.0))?;
    coo.put(0, 1, cpx!(-1.0, -1.0))?;
    coo.put(1, 0, cpx!(-1.0, -1.0))?;
    coo.put(1, 1, cpx!(2.0, 2.0))?;
    coo.put(1, 2, cpx!(-1.0, 1.0))?;
    coo.put(2, 1, cpx!(-1.0, 1.0))?;
    coo.put(2, 2, cpx!(2.0, -1.0))?;

    // call preprocess
    solver.preprocess(&coo, None)?;

    // right-hand side vector
    let b = ComplexVector::from(&[cpx!(-3.0, 3.0), cpx!(2.0, -2.0), cpx!(9.0, 7.0)]);

    // calculate the solution
    let mut x = ComplexVector::new(ndim);
    solver.solve(&mut x, &b, false)?;

    // check the result
    let correct = &[cpx!(1.0, 1.0), cpx!(2.0, -2.0), cpx!(3.0, 3.0)];
    complex_vec_approx_eq(&x, correct, 1e-14);
    Ok(())
}
```

### Warm-start (`solve_warm`) and multiple right-hand sides (`solve_many`)

When solving a sequence of nearby systems (such as Newton steps in nonlinear FEM or continuation), `LinSolTrait::solve_warm` (and `ComplexLinSolTrait::solve_warm`) reuses the incoming entries of `x` as the initial guess for the Krylov iteration. When solving multiple load cases against the same factorized or preconditioned matrix, `LinSolTrait::solve_many` (and `ComplexLinSolTrait::solve_many`) solves `A · X = B` column by column without recomputing the factorization:

```rust
use russell_lab::{mat_approx_eq, vec_approx_eq, Matrix, Vector};
use russell_sparse::prelude::*;
use russell_sparse::StrError;

fn main() -> Result<(), StrError> {
    let ndim = 3;
    let mut coo = CooMatrix::new(ndim, ndim, 7, Sym::YesFull)?;
    coo.put(0, 0, 4.0)?;
    coo.put(0, 1, -1.0)?;
    coo.put(1, 0, -1.0)?;
    coo.put(1, 1, 4.0)?;
    coo.put(1, 2, -1.0)?;
    coo.put(2, 1, -1.0)?;
    coo.put(2, 2, 4.0)?;

    let mut params = LinSolParams::new();
    params.positive_definite = true;

    let mut solver = SolverIterative::new()?;
    solver.preprocess(&coo, Some(params))?;

    // Warm start from an initial guess in `x`
    let rhs = Vector::from(&[3.0, 2.0, 3.0]);
    let mut x = Vector::from(&[0.95, 1.05, 0.95]);
    solver.solve_warm(&mut x, &rhs, false)?;
    vec_approx_eq(&x, &[1.0, 1.0, 1.0], 1e-12);

    // Solve multiple right-hand sides stored as columns of a Matrix
    let rhs_many = Matrix::from(&[
        [3.0, 6.0],
        [2.0, 4.0],
        [3.0, 6.0],
    ]);
    let mut x_many = Matrix::new(ndim, 2);
    solver.solve_many(&mut x_many, &rhs_many, false)?;
    let expected = Matrix::from(&[
        [1.0, 2.0],
        [1.0, 2.0],
        [1.0, 2.0],
    ]);
    mat_approx_eq(&x_many, &expected, 1e-12);
    Ok(())
}
```

Running `cargo run --release -p russell_sparse --example iterative_warm_start` compares cold-start `solve` against warm-start `solve_warm` on a 15-step sequence of 2D elliptic PDEs (`n = 900`, PCG + SA-AMG), reducing total Krylov iterations by 38%:

![iterative-warm-start](https://raw.githubusercontent.com/cpmech/russell/main/russell_sparse/data/figures/iterative_warm_start.svg)

See [russell_sparse documentation](https://docs.rs/russell_sparse) for more examples.

See also the folder `examples`.

## Tools

The [`src/bin`](https://github.com/cpmech/russell/tree/main/russell_sparse/src/bin)
directory contains command-line tools for testing and comparing the sparse solvers:

| Tool | Purpose |
|---|---|
| `solve_matrix_market` | Solves one Matrix Market system with a selected backend and writes JSON statistics |
| `xtract_matrix_market` | Reads a directory of result JSON files and prints a solver comparison table |
| `xcompare_matrix_market` | Compares solver times across CPU-labeled result directories and reports speedup statistics |
| `machine_info` | Exports OS, GPU, CPU, CPU-topology, memory, and solver-library versions |
| `mem_check` | Minimal binary used with Valgrind to check for memory leaks in the C wrappers |
| `run_solve_matrix_market.bash` | Runs the benchmark suite over the standard matrix set, one result per matrix and solver |

### Matrix Market assets

The 44 matrices used by these tools (34 real and 10 complex, 13.565 GB uncompressed)
are not stored in this repository. They live in
[**cpmech/matrix-market**](https://github.com/cpmech/matrix-market), split into seven
`tar.xz` archives with SHA-256 checksums and extraction instructions.

Download the archives from the latest release, extract them, and flatten the files
into one directory:

```bash
# Follow the instructions in cpmech/matrix-market first.
export INPUT_DIR="$HOME/Downloads/matrix-market"
```

The benchmark runner expects that single flat directory. You can also use a single
matrix directly with `solve_matrix_market`; the crate includes a small example at
`russell_sparse/data/matrix_market/bfwb62.mtx`.

### solve_matrix_market

`solve_matrix_market` reads a [Matrix Market file](https://math.nist.gov/MatrixMarket/formats.html)
and solves:

```text
A ⋅ x = b
```

with a right-hand side `b` containing only ones.

```bash
cargo run --release --bin solve_matrix_market -- ~/Downloads/matrix-market/bfwb62.mtx
cargo run --release --bin solve_matrix_market -- --help
```

The default backend is Iterative. Use `--genie` (`-g`) to select another one:
`iterative`, `mumps`, or `umfpack`.

```bash
cargo run --release --bin solve_matrix_market -- -g mumps ~/Downloads/matrix-market/bfwb62.mtx
```

By default, the binary detects the hybrid CPU topology through
`russell_lab::os_info` and applies the benchmark policy: MUMPS uses one thread per
physical core (P + E) and is left unpinned; Iterative and UMFPACK use one BLAS thread per
physical P-core and pin to the P-core logical CPUs. Explicit flags override the
environment (`P_CORES`, `E_CORES`, `MUMPS_THREADS`, `BLAS_THREADS`), which overrides
the detected plan. Use `--no-auto-config` to leave the library defaults and skip
pinning, or `--verbose` to print the effective values.

Useful options:

| Option | Meaning |
|---|---|
| `-g, --genie <name>` | Solver backend |
| `-n, --nt <n>` | BLAS/OpenMP threads; `0` = auto |
| `-m, --mumps-nt <n>` | MUMPS threads; `0` = auto |
| `--cpu-affinity <list or none>` | Pin to Linux CPUs (e.g. `0-7`) or disable pinning; overrides the auto plan |
| `--no-auto-config` | Disable automatic CPU detection and pinning |
| `--iterative-method` | Iterative strategy: `auto`, `pcg-amg`, `pcg-block-jacobi`, `pcg-ssor`, `gmres-ilut`, or `bicgstab-ilu0` |
| `--iterative-rel-tol <f>` | Relative residual tolerance for the Iterative solver (default `1e-8`) |
| `--iterative-block-size <n>` | Nodal DOF block size for Iterative `BlockJacobi` / `SA-AMG` (default `1`) |
| `--iterative-equilibrate` | Enable diagonal/Ruiz matrix equilibration for the Iterative solver |
| `-r, --nrun <n>` | Number of runs; timing statistics are averaged |
| `--time-guard <seconds>` | Abort each run after this many seconds; every repetition gets its own budget. Default `200`; `0` disables it |
| `--information` | Read the matrix, print its metadata, and exit |
| `--hide-json` | Suppress the JSON output |
| `--vismatrix` | Also write a Vismatrix `.smat` file |

### xtract_matrix_market

`xtract_matrix_market` reads the JSON files produced by `solve_matrix_market`
(recursively) and prints timing tables for real and complex matrices, followed
by accuracy tables for the same groups:

```bash
cargo run --release --bin xtract_matrix_market -- [results_dir]
```

With no argument it uses `$OUTPUT_DIR` when set, otherwise
`/tmp/russell_sparse/results/$SYSTEM` (`SYSTEM` defaults to `arch`).

- Every solver column shows the median total time (initialize + preprocess +
  solve) over the runs; no MUMPS baseline is required. The median comes from
  `total_ifs_array`, with `total_ifs` as the fallback.
- The relative-time tables show `median_solver_time / median_mumps_time`:
  values below `1.00x` are faster than MUMPS, and the MUMPS column is `1.00x`.
  Matrices without a MUMPS time have blank solver cells in these tables.
- Failed runs appear as keys such as `stop-time`, `no-mem`, `not-pd`,
  `singular`, `bad-input`, `not-avail`, and `too-big`; the key descriptions are
  printed after the tables.
- Blank cells mean no result file was found for that matrix/solver.
- The accuracy tables show `rel_error`, `rel_res_b`, `rel_res_ax`, and a
  `pass`/`warn`/`fail` tier. `rel_res_b` is `max_abs_diff / ||b||∞` and
  `rel_res_ax` is `max_abs_diff / max(max_abs_ax, ||b||∞)`, with
  `||b||∞ = 1` for real systems and `sqrt(2)` for complex ones. `fail` means
  `rel_res_b > 0.1`; `warn` means `rel_res_b > 1e-4` or
  `rel_error > 2.5e-6`.
- The accuracy columns are computed from the existing `verify` object, so no
  rerun is needed.
- The `sym` column uses the canonical metadata embedded from
  `russell_sparse/data/matrix_market/matrices.json`. It provides the real/complex
  type, symmetry, Hermitian flag, SPD flag, stored entries, and full pattern
  entries. The JSON `requests.positive_definite` field is only a request flag,
  not the mathematical classification.

### xcompare_matrix_market

`xcompare_matrix_market` compares solver times across CPU-labeled result
directories and reports speedup statistics:

```bash
cargo run --release --bin xcompare_matrix_market -- \
  /path/to/benchmark-sparse/arch
```

The path may be a base name (`.../arch`), one CPU directory (`.../arch-i7`), or
a parent containing CPU directories. CPU labels are detected from trailing
`-i<number>` suffixes, such as `arch-i7` and `arch-i9`. The lowest-numbered CPU
is the baseline.

For each target CPU, the tool prints:

- an overall/by-scope table with the number of paired cells, geometric mean,
  median, and arithmetic mean of `time_baseline / time_target`
- a by-solver table with the same statistics
- real/complex and `nnz >= 1M` / `nnz < 1M` strata

Times are the median of `time_nanoseconds.total_ifs_array`, with
`time_nanoseconds.total_ifs` as the fallback. Values above `1.00x` mean the
target CPU is faster.

### Matrix metadata

The canonical benchmark metadata is stored at
`russell_sparse/data/matrix_market/matrices.json` and embedded into the binaries
at build time. It is a snapshot of
[`cpmech/matrix-market`](https://github.com/cpmech/matrix-market) and contains 44
entries with dimensions, stored entries, full pattern entries, real/complex type,
symmetry, Hermitian and positive-definite flags, kind, and description.

`Pattern Entries` is the full-pattern size; `Stored Entries` is the smaller count
in the `.mtx` header when only one triangle is stored. `xtract` uses the metadata
for its `sym`/`spd` labels instead of the per-run `requests.positive_definite`
flag. `run_solve_matrix_market.bash` reads the same file with `jq` to build its
real/complex and SPD matrix lists.

### machine_info

`machine_info` exports the OS, GPU, CPU, CPU-topology, memory, and solver-library
versions. The OS and hardware sections come from `russell_lab::get_os_info`; the
solver-library versions come from `russell_sparse`, so they follow the features the
report is built with:

```bash
cargo run --release --bin machine_info
cargo run --release --bin machine_info -- system-information.txt
```

With no file argument it prints to stdout. `machine_info --cpu-plan` prints the
hybrid P/E topology and the benchmark thread plan as shell assignments; the
benchmark runner uses that mode to configure MUMPS and the BLAS backends.

### Benchmark runner

`run_solve_matrix_market.bash` runs the standard matrix set and stores one JSON file
per matrix and solver under `$OUTPUT_DIR/<solver>/`. Before running, it writes the
benchmark configuration and the `machine_info` report to
`$OUTPUT_DIR/system-information.txt` (override with `INFO_FILE`). The provenance
header records the date, Russell version and commit, system, features, solvers,
`nrun`, `time_guard`, detected CPU topology, thread settings, input/output paths,
solver arguments, selected matrices, and SPD matrices.

```bash
cd russell_sparse/src/bin
export INPUT_DIR="$HOME/Downloads/matrix-market"

# One solver:
./run_solve_matrix_market.bash -s -g mumps -f 10

# Every available genie, solving the systems:
./run_solve_matrix_market.bash -s -G -f 10

# Compare the results:
cargo run --release --bin xtract_matrix_market
```

| Option | Meaning |
|---|---|
| `-i, --information` | Only print matrix metadata (default) |
| `-s, --solve` | Solve the systems |
| `-g, --genie <name>` | Run one solver |
| `-G, --all-genies` | Run every available solver |
| `-f, --first <n>` | First `n` real matrices |
| `-F, --first-complex <n>` | First `n` complex matrices |
| `-1` … `-5` | Number of runs per matrix |

The runner requires `jq` and reads
`russell_sparse/data/matrix_market/matrices.json` to build its matrix lists. Set
`MATRICES_JSON` to use another metadata file, and set `TIME_GUARD` to override the
per-run time guard (default `200` seconds).

The default `OUTPUT_DIR` is `/tmp/russell_sparse/results/$SYSTEM`. Results are split
by solver, so a MUMPS run, an UMFPACK run, and an Iterative run can coexist and then be
combined by `xtract_matrix_market`.

The runner auto-detects the Linux CPU topology:

- **MUMPS** uses one thread per physical core, including P-cores and E-cores.
- **Iterative and UMFPACK** are pinned to the P-core logical CPUs.
- Their BLAS work uses one thread per physical P-core.

Overrides are available through `P_CORES`, `E_CORES`, `MUMPS_THREADS`, and
`BLAS_THREADS`. A non-hybrid CPU falls back to all available logical CPUs and no
pinning.

## For developers

* The `c_code` directory contains a thin wrapper to the sparse solvers (MUMPS, UMFPACK)
* The `build.rs` file uses the crate `cc` to build the C-wrappers
* The `zscripts` directory also contains the following:
    * `download-matrix-market.bash`: Downloads sample Matrix Market matrices
    * `memcheck.bash`: Checks for memory leaks on the C-code using Valgrind
    * `run-examples.bash`: Runs all examples in the `examples` directory
* The `src/bin/run_solve_matrix_market.bash` script runs the `solve_matrix_market` tool over the standard matrix set
