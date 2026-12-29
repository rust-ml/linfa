use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use linfa::benchmarks::config;
use linfa::prelude::{Fit, Predict};
use linfa::Dataset;
use linfa_bayes::{GaussianNb, NaiveBayes};
use ndarray::{Array1, Array2, Ix1};
use ndarray_rand::rand::distributions::Uniform;
use ndarray_rand::RandomExt;
use rand::rngs::SmallRng;
use rand::SeedableRng;

const N_CLASSES: usize = 4;

fn get_dataset(
    rng: &mut SmallRng,
    n_samples: usize,
    n_features: usize,
) -> Dataset<f64, usize, Ix1> {
    let records = Array2::random_using((n_samples, n_features), Uniform::from(-10.0..10.0), rng);
    let targets = Array1::from_shape_fn(n_samples, |i| i % N_CLASSES);
    Dataset::new(records, targets)
}

fn bench_predict(c: &mut Criterion) {
    let mut rng = SmallRng::seed_from_u64(42);
    let mut group = c.benchmark_group("GaussianNb");
    config::set_default_benchmark_configs(&mut group);

    let sample_sizes = [1_000, 10_000, 20_000];
    let feature_dims = [5, 10];

    for &n_features in &feature_dims {
        for &n_samples in &sample_sizes {
            let dataset = get_dataset(&mut rng, n_samples, n_features);
            let model = GaussianNb::params().fit(&dataset).unwrap();
            let records = dataset.records();

            group.bench_function(
                BenchmarkId::new(
                    "predict",
                    format!("{N_CLASSES}classes-{n_features}feats-{n_samples}samples"),
                ),
                |bencher| {
                    bencher.iter(|| black_box(model.predict(black_box(records))));
                },
            );

            group.bench_function(
                BenchmarkId::new(
                    "predict_proba",
                    format!("{N_CLASSES}classes-{n_features}feats-{n_samples}samples"),
                ),
                |bencher| {
                    bencher.iter(|| black_box(model.predict_proba(black_box(records.view()))));
                },
            );
        }
    }

    group.finish();
}

#[cfg(not(target_os = "windows"))]
criterion_group! {
    name = benches;
    config = config::get_default_profiling_configs();
    targets = bench_predict
}
#[cfg(target_os = "windows")]
criterion_group!(benches, bench_predict);

criterion_main!(benches);
