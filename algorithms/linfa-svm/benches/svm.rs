use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use linfa::benchmarks::config;
use linfa::{traits::Fit, Dataset};
use linfa_svm::Svm;
use ndarray::{Array1, Array2};
use ndarray_rand::{rand::SeedableRng, rand_distr::StandardNormal, RandomExt};
use rand_xoshiro::Xoshiro256Plus;

fn records(nsamples: usize) -> Array2<f64> {
    let mut rng = Xoshiro256Plus::seed_from_u64(42);
    Array2::random_using((nsamples, 10), StandardNormal, &mut rng)
}

fn bench(c: &mut Criterion) {
    let sizes = [500, 1_000, 3_000];

    let mut group = c.benchmark_group("SVM classification");
    config::set_default_benchmark_configs(&mut group);
    for &nsamples in sizes.iter() {
        let x = records(nsamples);
        let y: Array1<bool> = x
            .rows()
            .into_iter()
            .map(|r| r[0] * r[1] + r[2] > 0.)
            .collect();
        let dataset = Dataset::new(x, y);
        let params = Svm::<f64, bool>::params().gaussian_kernel(10.);
        group.bench_with_input(BenchmarkId::from_parameter(nsamples), &dataset, |b, ds| {
            b.iter(|| params.fit(ds).unwrap())
        });
    }
    group.finish();

    let mut group = c.benchmark_group("SVM regression");
    config::set_default_benchmark_configs(&mut group);
    for &nsamples in sizes.iter() {
        let x = records(nsamples);
        let y: Array1<f64> = x
            .rows()
            .into_iter()
            .map(|r| (r[0] * r[1]).sin() + r[2])
            .collect();
        let dataset = Dataset::new(x, y);
        let params = Svm::<f64, f64>::params()
            .c_svr(1., Some(0.1))
            .gaussian_kernel(10.);
        group.bench_with_input(BenchmarkId::from_parameter(nsamples), &dataset, |b, ds| {
            b.iter(|| params.fit(ds).unwrap())
        });
    }
    group.finish();
}

#[cfg(not(target_os = "windows"))]
criterion_group! {
    name = benches;
    config = config::get_default_profiling_configs();
    targets = bench
}
#[cfg(target_os = "windows")]
criterion_group!(benches, bench);

criterion_main!(benches);
