//! Benchmarks for the eigen-evaluation stages of `russell_tensor`:
//!
//! 1. `eigenvalues_{case}` — `EigenValuesT2::calculate_mx` (values only, 3D)
//! 2. `eigen_projectors_{case}` — `eigen_projectors` / `eigen_projectors_sorted`
//!    (`N = 6` cyclic Jacobi and `N = 4` closed-form `2×2` rotation)
//! 3. `spectral_hessian` — `spectral_hessian_t2` (`N = 6` and `N = 4`)
//!
//! The eigenvalue methods for `EigenValuesT2` are:
//!
//! * `EigenValMethod::AnalyticalHZ` — stable closed-form (Habera & Zilian 2025)
//! * `EigenValMethod::AnalyticalHA22` — Box-1 discriminant (Harari & Albocher 2022)
//! * `EigenValMethod::AnalyticalHA23` — seven-square discriminant (Harari & Albocher 2023)
//! * `EigenValMethod::Iterative` — iterative Jacobi rotations
//!
//! In `eigen_projectors_{case}`, four rank-one configurations are benchmarked:
//!
//! * `unsorted_n6` — `eigen_projectors::<6>` (unsorted eigenvalues and projectors)
//! * `sorted_n6` — `eigen_projectors_sorted::<6>` (descending eigenvalues and projectors)
//! * `unsorted_n4` — `eigen_projectors::<4>` (closed-form 2D + out-of-plane)
//! * `sorted_n4` — `eigen_projectors_sorted::<4>` (closed-form 2D, descending order)
//!
//! Two symmetric input cases are used:
//!
//! 1. `distinct` — well-separated eigenvalues
//! 2. `coalescent` — two nearly equal eigenvalues (`gap ≈ 1e-9`)

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use russell_tensor::{EigenValMethod, EigenValuesT2, SET, Tensor2, Tensor4, eigen_projectors, eigen_projectors_sorted, spectral_hessian_t2};

/// Symmetric 3D tensor with well-separated eigenvalues
const DISTINCT: [[f64; 3]; 3] = [
    [1.0, 0.1, 0.2], // 1
    [0.1, 2.0, 0.3], // 2
    [0.2, 0.3, 3.0], // 3
];

/// Symmetric 3D tensor with two nearly equal eigenvalues
const COALESCENT: [[f64; 3]; 3] = [
    [1.0, 0.1, 0.2],        // 1
    [0.1, 1.0 + 1e-9, 0.3], // 2
    [0.2, 0.3, 3.0],        // 3
];

/// Generalized-plane tensor with well-separated eigenvalues
const DISTINCT_4D: [[f64; 3]; 3] = [
    [1.0, 0.2, 0.0], // 1
    [0.2, 2.0, 0.0], // 2
    [0.0, 0.0, 3.0], // 3
];

/// Generalized-plane tensor with nearly equal in-plane eigenvalues (gap = 1e-9)
const COALESCENT_4D: [[f64; 3]; 3] = [
    [1.0 + 0.25e-9, 4.330127018922193e-10, 0.0], // 1
    [4.330127018922193e-10, 1.0 + 0.75e-9, 0.0], // 2
    [0.0, 0.0, 3.0],                             // 3
];

/// Eigenvalue methods, in benchmark order
const METHODS: [(&str, EigenValMethod); 4] = [
    ("analytical_hz", EigenValMethod::AnalyticalHZ),
    ("analytical_ha22", EigenValMethod::AnalyticalHA22),
    ("analytical_ha23", EigenValMethod::AnalyticalHA23),
    ("iterative", EigenValMethod::Iterative),
];

/// Benchmarks `EigenValuesT2::calculate_mx` for the four methods
fn bench_eigenvalues(crit: &mut Criterion, name: &str, matrix: &[[f64; 3]; 3]) {
    let mut group = crit.benchmark_group(format!("eigenvalues_{}", name));

    for (label, method) in METHODS {
        group.bench_with_input(BenchmarkId::new(label, ""), &(), |b, _| {
            let aa = Tensor2::<6>::from_std_matrix(matrix).unwrap();
            let mut calc = EigenValuesT2::new();
            let mut ll = [0.0; 3];
            b.iter(|| {
                calc.calculate_mx(&mut ll, &aa, method).unwrap();
                std::hint::black_box(&ll);
            });
        });
    }

    group.finish();
}

/// Benchmarks `eigen_projectors` and `eigen_projectors_sorted` for `N = 6` and `N = 4`
fn bench_projectors(crit: &mut Criterion, name: &str, mat6: &[[f64; 3]; 3], mat4: &[[f64; 3]; 3]) {
    let mut group = crit.benchmark_group(format!("eigen_projectors_{}", name));

    group.bench_with_input(BenchmarkId::new("unsorted_n6", ""), &(), |b, _| {
        let aa = Tensor2::<6>::from_std_matrix(mat6).unwrap();
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
        b.iter(|| {
            eigen_projectors::<6>(&mut ll, &mut projs, &aa).unwrap();
            std::hint::black_box((&ll, &projs));
        });
    });

    group.bench_with_input(BenchmarkId::new("sorted_n6", ""), &(), |b, _| {
        let aa = Tensor2::<6>::from_std_matrix(mat6).unwrap();
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
        b.iter(|| {
            eigen_projectors_sorted::<6>(&mut ll, &mut projs, &aa).unwrap();
            std::hint::black_box((&ll, &projs));
        });
    });

    group.bench_with_input(BenchmarkId::new("unsorted_n4", ""), &(), |b, _| {
        let aa = Tensor2::<4>::from_std_matrix(mat4).unwrap();
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];
        b.iter(|| {
            eigen_projectors::<4>(&mut ll, &mut projs, &aa).unwrap();
            std::hint::black_box((&ll, &projs));
        });
    });

    group.bench_with_input(BenchmarkId::new("sorted_n4", ""), &(), |b, _| {
        let aa = Tensor2::<4>::from_std_matrix(mat4).unwrap();
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];
        b.iter(|| {
            eigen_projectors_sorted::<4>(&mut ll, &mut projs, &aa).unwrap();
            std::hint::black_box((&ll, &projs));
        });
    });

    group.finish();
}

/// Benchmarks `spectral_hessian_t2` for `N = 6` and `N = 4`
fn bench_spectral_hessian(crit: &mut Criterion) {
    let mut group = crit.benchmark_group("spectral_hessian");
    let dd = [[1.5, -0.4, -0.3], [-0.4, 2.0, -0.5], [-0.3, -0.5, 2.5]];
    let vartheta = [0.8, 1.1, 1.4];

    group.bench_with_input(BenchmarkId::new("n6", ""), &(), |b, _| {
        let aa = Tensor2::<6>::from_std_matrix(&DISTINCT).unwrap();
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<6>::new(), Tensor2::<6>::new(), Tensor2::<6>::new()];
        eigen_projectors::<6>(&mut ll, &mut projs, &aa).unwrap();
        let mut hh = Tensor4::<6>::new();
        b.iter(|| {
            spectral_hessian_t2(&mut hh, SET, &projs, &dd, &vartheta);
            std::hint::black_box(&hh);
        });
    });

    group.bench_with_input(BenchmarkId::new("n4", ""), &(), |b, _| {
        let aa = Tensor2::<4>::from_std_matrix(&DISTINCT_4D).unwrap();
        let mut ll = [0.0; 3];
        let mut projs = [Tensor2::<4>::new(), Tensor2::<4>::new(), Tensor2::<4>::new()];
        eigen_projectors::<4>(&mut ll, &mut projs, &aa).unwrap();
        let mut hh = Tensor4::<4>::new();
        b.iter(|| {
            spectral_hessian_t2(&mut hh, SET, &projs, &dd, &vartheta);
            std::hint::black_box(&hh);
        });
    });

    group.finish();
}

fn bench_distinct(crit: &mut Criterion) {
    bench_eigenvalues(crit, "distinct", &DISTINCT);
}

fn bench_coalescent(crit: &mut Criterion) {
    bench_eigenvalues(crit, "coalescent", &COALESCENT);
}

fn bench_projectors_distinct(crit: &mut Criterion) {
    bench_projectors(crit, "distinct", &DISTINCT, &DISTINCT_4D);
}

fn bench_projectors_coalescent(crit: &mut Criterion) {
    bench_projectors(crit, "coalescent", &COALESCENT, &COALESCENT_4D);
}

criterion_group!(
    benches,
    bench_distinct,
    bench_coalescent,
    bench_projectors_distinct,
    bench_projectors_coalescent,
    bench_spectral_hessian
);
criterion_main!(benches);
