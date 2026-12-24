//!
//! # Decision tree learning
//! `linfa-trees` aims to provide pure rust implementations
//! of decison trees learning algorithms.
//!
//! # The big picture
//!
//! `linfa-trees` is a crate in the [linfa](https://github.com/rust-ml/linfa) ecosystem,
//! an effort to create a toolkit for classical Machine Learning implemented in pure Rust, akin to Python's scikit-learn.
//!
//! Decision Trees (DTs) are a non-parametric supervised learning method used for classification and regression.
//! The goal is to create a model that predicts the value of a target variable by learning simple decision rules
//! inferred from the data features.
//!
//! # Current state
//!
//! `linfa-trees` currently provides single-tree fitting for both tasks:
//!
//! * [`DecisionTree`] for classification, splitting on Gini impurity or entropy;
//! * [`DecisionTreeRegressor`] for regression, splitting on mean squared error or mean
//!   absolute error.
//!
//! Regression trees predict `Array1<F>`, so linfa's regression metrics apply to their output
//! directly:
//!
//! ```rust
//! use linfa::prelude::*;
//! use linfa_trees::DecisionTreeRegressor;
//!
//! let (train, valid) = linfa_datasets::diabetes().split_with_ratio(0.9);
//!
//! let model = DecisionTreeRegressor::params().max_depth(Some(3)).fit(&train).unwrap();
//! println!("R2: {}", model.predict(&valid).r2(&valid).unwrap());
//! ```
//!

mod common;
mod decision_trees;
mod regression_trees;

pub use decision_trees::*;
pub use linfa::error::Result;
pub use regression_trees::*;
