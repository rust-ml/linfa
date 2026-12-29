use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use linfa::benchmarks::config;
use linfa::{traits::Fit, DatasetBase};
use linfa_reduction::Pca;
use ndarray::Array2;
use ndarray_rand::{rand_distr::StandardNormal, RandomExt};
use rand::{rngs::SmallRng, SeedableRng};

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("PCA fit");
    config::set_default_benchmark_configs(&mut group);

    // (samples, features, components)
    let shapes = [
        (1_000, 10, 2),
        (10_000, 20, 5),
        (10_000, 50, 5),
        (100_000, 20, 5),
        (2_000, 200, 10),
        (50, 2_000, 5),
    ];
    for &(nsamples, nfeatures, ncomponents) in shapes.iter() {
        let mut rng = SmallRng::seed_from_u64(42);
        let records = Array2::<f64>::random_using((nsamples, nfeatures), StandardNormal, &mut rng);
        let dataset = DatasetBase::from(records);
        let params = Pca::params(ncomponents);
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{nsamples}x{nfeatures}/k={ncomponents}")),
            &dataset,
            |b, dataset| b.iter(|| params.fit(dataset).unwrap()),
        );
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
