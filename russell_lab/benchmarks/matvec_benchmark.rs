use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::{criterion_group, criterion_main};
use russell_lab::{Matrix, Vector};
use russell_lab::{mat_eigen_sym, mat_eigen_sym_jacobi, vec_add};

fn bench_vec_add(c: &mut Criterion) {
    // let sizes = &[1, 4, 16, 32, 64, 128];
    let sizes = &[1];
    let mut group = c.benchmark_group("vec_add");
    for size in sizes {
        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            let u = Vector::new(size);
            let v = Vector::new(size);
            let mut w = Vector::new(size);
            b.iter(|| vec_add(&mut w, 1.0, &u, 1.0, &v));
        });
    }
    group.finish();
}

fn bench_mat_eigen_sym(c: &mut Criterion) {
    // let sizes: Vec<usize> = (1..33).collect();
    let sizes = [1];
    let mut group = c.benchmark_group("mat_eigen_sym");
    for size in &sizes {
        group.throughput(Throughput::Elements(*size as u64));
        group.bench_with_input(BenchmarkId::new("JacobiRotation", size), size, |b, &size| {
            let a_init = Matrix::filled(size, size, 2.0);
            let mut v = Matrix::new(size, size);
            let mut l = Vector::new(size);
            b.iter_batched(
                || a_init.clone(),
                |mut a| mat_eigen_sym_jacobi(&mut l, &mut v, &mut a).unwrap(),
                BatchSize::SmallInput,
            );
        });
        group.bench_with_input(BenchmarkId::new("DSYEV", size), size, |b, &size| {
            let a_init = Matrix::filled(size, size, 2.0);
            let mut l = Vector::new(size);
            b.iter_batched(
                || a_init.clone(),
                |mut a| mat_eigen_sym(&mut l, &mut a, false).unwrap(),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, bench_vec_add, bench_mat_eigen_sym);
criterion_main!(benches);
