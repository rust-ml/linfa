# Decision tree learning

`linfa-trees` provides methods for decision tree learning algorithms.

## The Big Picture

`linfa-trees` is a crate in the [`linfa`](https://crates.io/crates/linfa) ecosystem, an effort to create a toolkit for classical Machine Learning implemented in pure Rust, akin to Python's `scikit-learn`.

Decision Trees (DTs) are a non-parametric supervised learning method used for classification and regression. The goal is to create a model that predicts the value of a target variable by learning simple decision rules inferred from the data features.

## Current state

`linfa-trees` currently provides single tree fitting for both tasks:

- **Classification** via `DecisionTree`, splitting on Gini impurity or entropy.
- **Regression** via `DecisionTreeRegressor`, splitting on mean squared error (MSE) or mean
  absolute error (MAE). Leaves predict the weighted mean under MSE and the weighted median
  under MAE, i.e. whichever constant minimises the criterion being split on.

## Examples

### Classification

There is an example in the `examples/` directory showing how to use decision trees. To run, use:

```bash
$ cargo run --release --example decision_tree
```

This generates the following tree: 

<p align="center">
   <img src="./iris-decisiontree.svg">
</p>

### Regression

```bash
$ cargo run --release --example regression_tree
```

This fits trees of several depths to the diabetes dataset and reports how each one scores:

```
 depth | leaves | train R2 | valid R2 | valid MAE
-------+--------+----------+----------+----------
     2 |      4 |    0.434 |    0.445 |      48.0
     3 |      8 |    0.508 |    0.322 |      53.4
     5 |     28 |    0.670 |    0.254 |      52.6
    10 |     64 |    0.771 |    0.173 |      55.4
```

A single unconstrained tree will overfit, so `max_depth` is usually the parameter worth tuning
first: the training score keeps climbing while the validation score peaks early.

With only 44 validation samples the individual figures move a good deal with the split — this
model averages an R2 of about 0.32 across random splits, with a 90% range of roughly 0.11 to
0.52 — so it is the shape of the sweep that carries the point, not any one number. For
reference, ordinary least squares averages about 0.48 on the same splits: diabetes is a
near-linear problem, and a single tree needs ensembling to be competitive on it.

## Usage

Regression trees predict `Array1<F>`, so linfa's regression metrics apply directly to their
output. Note the receiver is the prediction and the argument is the ground truth, since `r2`
takes both the mean and the variance of its argument.

```rust
use linfa::prelude::*;
use linfa_trees::{DecisionTreeRegressor, RegressionCriterion, Result};

fn main() -> Result<()> {
    let (train, valid) = linfa_datasets::diabetes().split_with_ratio(0.9);

    let model = DecisionTreeRegressor::params()
        .criterion(RegressionCriterion::Mse)
        .max_depth(Some(3))
        .fit(&train)?;

    let prediction = model.predict(&valid);
    println!("R2:  {}", prediction.r2(&valid)?);
    println!("MAE: {}", prediction.mean_absolute_error(&valid)?);

    Ok(())
}
```

## License
Dual-licensed to be compatible with the Rust project.

Licensed under the Apache License, Version 2.0 <http://www.apache.org/licenses/LICENSE-2.0> or the MIT license <http://opensource.org/licenses/MIT>, at your option. This file may not be copied, modified, or distributed except according to those terms.
