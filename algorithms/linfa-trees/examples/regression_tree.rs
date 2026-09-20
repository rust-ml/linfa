use std::fs::File;
use std::io::Write;

use linfa::prelude::*;
use linfa_trees::{DecisionTreeRegressor, RegressionCriterion, Result};
use rand::rngs::SmallRng;
use rand::SeedableRng;

fn main() -> Result<()> {
    // The diabetes dataset: 441 samples, 10 standardised features, and a continuous measure of
    // disease progression one year after baseline as the target.
    //
    // `split_with_ratio` takes a contiguous slice, so shuffle first -- taking the last 44 rows
    // as they come happens to land near the 98th percentile of what a random split gives.
    //
    // Even shuffled, 44 validation samples is few enough that the scores below move a lot with
    // the seed: across random splits this model averages an R2 of about 0.32, with a 90% range
    // of roughly 0.11 to 0.52. Read the shape of the sweep, not the individual numbers.
    let mut rng = SmallRng::seed_from_u64(42);
    let (train, valid) = linfa_datasets::diabetes()
        .shuffle(&mut rng)
        .split_with_ratio(0.90);

    // A single tree will happily memorise the training set, so the depth limit is doing all the
    // work here. Sweeping it shows the training score climbing towards a perfect fit while the
    // validation score peaks early and then falls away.
    println!("Fitting regression trees with the MSE criterion ...\n");
    println!(" depth | leaves | train R2 | valid R2 | valid MAE");
    println!("-------+--------+----------+----------+----------");

    for max_depth in [2usize, 3, 5, 10] {
        let model = DecisionTreeRegressor::params()
            .criterion(RegressionCriterion::Mse)
            .max_depth(Some(max_depth))
            .min_weight_leaf(5.0)
            .fit(&train)?;

        let prediction = model.predict(&valid);

        // Note the receiver is the prediction and the argument is the ground truth: `r2` takes
        // both the mean and the variance of its argument.
        println!(
            "{:6} | {:6} | {:8.3} | {:8.3} | {:9.1}",
            max_depth,
            model.num_leaves(),
            model.predict(&train).r2(&train)?,
            prediction.r2(&valid)?,
            prediction.mean_absolute_error(&valid)?,
        );
    }

    // The MAE criterion splits on, and predicts, the weighted median rather than the weighted
    // mean. That is more robust to outlying targets but throws away more information, so on a
    // dataset this small it usually trails MSE.
    let best_depth = 2;
    println!("\nComparing criteria at depth {best_depth} ...\n");

    let mut best_model = None;
    for criterion in [RegressionCriterion::Mse, RegressionCriterion::Mae] {
        let model = DecisionTreeRegressor::params()
            .criterion(criterion)
            .max_depth(Some(best_depth))
            .min_weight_leaf(5.0)
            .fit(&train)?;

        let prediction = model.predict(&valid);
        println!(
            "{:?}: valid R2 {:.3}, valid MAE {:.1}, features used {:?}",
            criterion,
            prediction.r2(&valid)?,
            prediction.mean_absolute_error(&valid)?,
            model.features(),
        );

        if criterion == RegressionCriterion::Mse {
            best_model = Some(model);
        }
    }

    // Export the shallow MSE tree to TikZ
    let model = best_model.expect("the MSE model is always fitted");
    let mut tikz = File::create("regression_tree_example.tex").unwrap();
    tikz.write_all(model.export_to_tikz().with_legend().to_string().as_bytes())
        .unwrap();
    println!("\n => Generate a visualization with `latex regression_tree_example.tex`!");

    Ok(())
}
