use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use linfa::benchmarks::config;
use linfa::prelude::*;
use linfa_trees::{DecisionTreeRegressor, RegressionCriterion};
use ndarray::{Array1, Array2, Axis};
use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand_distr::{StandardNormal, Uniform};
use ndarray_rand::RandomExt;
use rand::rngs::SmallRng;

fn generate_regression_dataset(
    samples: usize,
    features: usize,
    rng: &mut SmallRng,
) -> DatasetBase<Array2<f64>, Array1<f64>> {
    let records = Array2::random_using((samples, features), Uniform::new(-5., 5.), rng);
    let noise: Array1<f64> = Array1::random_using(samples, StandardNormal, rng);

    // A target that is neither purely linear nor purely additive, so the tree has to keep
    // splitting rather than bottoming out immediately.
    let targets =
        records.map_axis(Axis(1), |row| 2.0 * row[0] - 3.0 * row[1] + row[2] * row[2]) + noise;

    DatasetBase::new(records, targets)
}

fn regression_tree_bench(c: &mut Criterion) {
    let n_features = 4;

    let mut group = c.benchmark_group("regression_tree");
    config::set_default_benchmark_configs(&mut group);

    // MSE scores each candidate split in O(1) from running prefix sums, so it scales the same
    // way the classification tree does and can take the same sizes.
    let mut rng = SmallRng::seed_from_u64(42);
    for n in [100usize, 1_000, 10_000, 100_000] {
        let dataset = generate_regression_dataset(n, n_features, &mut rng);
        let hyperparams = DecisionTreeRegressor::params().criterion(RegressionCriterion::Mse);

        group.bench_with_input(BenchmarkId::new("mse", n), &dataset, |b, d| {
            b.iter(|| hyperparams.fit(d))
        });
    }

    // MAE has to re-locate the weighted median of both sides at every candidate, which costs
    // O(log n) per candidate even with a Fenwick tree. It is benchmarked over a shorter range
    // because the largest size above would dominate the whole run.
    let mut rng = SmallRng::seed_from_u64(42);
    for n in [100usize, 1_000, 10_000] {
        let dataset = generate_regression_dataset(n, n_features, &mut rng);
        let hyperparams = DecisionTreeRegressor::params().criterion(RegressionCriterion::Mae);

        group.bench_with_input(BenchmarkId::new("mae", n), &dataset, |b, d| {
            b.iter(|| hyperparams.fit(d))
        });
    }

    group.finish();
}

#[cfg(not(target_os = "windows"))]
criterion_group! {
    name = benches;
    config = config::get_default_profiling_configs();
    targets = regression_tree_bench
}
#[cfg(target_os = "windows")]
criterion_group!(benches, regression_tree_bench);

criterion_main!(benches);
