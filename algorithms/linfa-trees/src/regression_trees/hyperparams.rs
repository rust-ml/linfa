use linfa::{
    error::{Error, Result},
    Float, ParamGuard,
};

#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};

use crate::DecisionTreeRegressor;

/// The metric used to determine the feature and threshold by which a node is split.
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum RegressionCriterion {
    /// Mean squared error: the weighted variance of the targets in a node.
    ///
    /// The value predicted by a leaf is the weighted **mean** of its samples, which is the
    /// constant minimising this criterion. Split search costs `O(n)` per feature per node.
    #[default]
    Mse,
    /// Mean absolute error: the weighted mean absolute deviation of the targets in a node
    /// about their weighted median.
    ///
    /// The value predicted by a leaf is the weighted **median** of its samples, which is the
    /// constant minimising this criterion. Less sensitive to outliers than [`Self::Mse`], but
    /// split search costs `O(n log n)` per feature per node rather than `O(n)`, because each
    /// candidate threshold requires re-locating the median of both sides.
    Mae,
}

/// The set of hyperparameters that can be specified for fitting a
/// [regression tree](DecisionTreeRegressor).
///
/// ### Example
///
/// ```rust
/// use linfa_trees::{DecisionTreeRegressor, RegressionCriterion};
/// use linfa::prelude::*;
///
/// // Initialize the default set of parameters
/// let params = DecisionTreeRegressor::params();
/// // Set the parameters to the desired values
/// let params = params.criterion(RegressionCriterion::Mae).max_depth(Some(4)).min_weight_leaf(5.0);
///
/// // Load the data
/// let (train, valid) = linfa_datasets::diabetes().split_with_ratio(0.9);
/// // Fit the regression tree on the training data
/// let tree = params.fit(&train).unwrap();
/// // Predict on the validation set and check the coefficient of determination
/// let r2 = tree.predict(&valid).r2(&valid).unwrap();
/// assert!(r2 > 0.0);
/// ```
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionTreeRegressorValidParams<F> {
    criterion: RegressionCriterion,
    max_depth: Option<usize>,
    min_weight_split: f32,
    min_weight_leaf: f32,
    min_samples_split: usize,
    min_samples_leaf: usize,
    min_impurity_decrease: F,
}

impl<F: Float> DecisionTreeRegressorValidParams<F> {
    pub fn criterion(&self) -> RegressionCriterion {
        self.criterion
    }

    pub fn max_depth(&self) -> Option<usize> {
        self.max_depth
    }

    pub fn min_weight_split(&self) -> f32 {
        self.min_weight_split
    }

    pub fn min_weight_leaf(&self) -> f32 {
        self.min_weight_leaf
    }

    pub fn min_samples_split(&self) -> usize {
        self.min_samples_split
    }

    pub fn min_samples_leaf(&self) -> usize {
        self.min_samples_leaf
    }

    pub fn min_impurity_decrease(&self) -> F {
        self.min_impurity_decrease
    }
}

#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionTreeRegressorParams<F>(DecisionTreeRegressorValidParams<F>);

impl<F: Float> DecisionTreeRegressorParams<F> {
    pub fn new() -> Self {
        Self(DecisionTreeRegressorValidParams {
            criterion: RegressionCriterion::Mse,
            max_depth: None,
            min_weight_split: 2.0,
            min_weight_leaf: 1.0,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: F::cast(0.00001),
        })
    }

    /// Sets the metric used to decide the feature and threshold on which to split a node
    pub fn criterion(mut self, criterion: RegressionCriterion) -> Self {
        self.0.criterion = criterion;
        self
    }

    /// Sets the optional limit to the depth of the regression tree
    pub fn max_depth(mut self, max_depth: Option<usize>) -> Self {
        self.0.max_depth = max_depth;
        self
    }

    /// Sets the minimum weight of samples required to split a node.
    ///
    /// If the observations do not have associated weights, this value represents
    /// the minimum number of samples required to split a node.
    pub fn min_weight_split(mut self, min_weight_split: f32) -> Self {
        self.0.min_weight_split = min_weight_split;
        self
    }

    /// Sets the minimum weight of samples that a split has to place in each leaf
    ///
    /// If the observations do not have associated weights, this value represents
    /// the minimum number of samples that a split has to place in each leaf.
    pub fn min_weight_leaf(mut self, min_weight_leaf: f32) -> Self {
        self.0.min_weight_leaf = min_weight_leaf;
        self
    }

    /// Sets the minimum number of observations required to split a node.
    ///
    /// Unlike [`Self::min_weight_split`] this counts observations rather than summing their
    /// weights, so the two express different constraints on a weighted dataset.
    pub fn min_samples_split(mut self, min_samples_split: usize) -> Self {
        self.0.min_samples_split = min_samples_split;
        self
    }

    /// Sets the minimum number of observations that a split has to place in each leaf.
    ///
    /// Unlike [`Self::min_weight_leaf`] this counts observations rather than summing their
    /// weights, so the two express different constraints on a weighted dataset.
    pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
        self.0.min_samples_leaf = min_samples_leaf;
        self
    }

    /// Sets the minimum decrease in impurity that a split needs to bring in order for it to be
    /// applied, **as a fraction of the impurity of the whole training set**.
    ///
    /// A node is split only when
    ///
    /// ```text
    /// impurity(node) - weighted_impurity(children) >= min_impurity_decrease * impurity(root)
    /// ```
    ///
    /// Expressing the threshold relative to the root makes it scale-invariant, which an
    /// absolute threshold cannot be for a regression tree: under `y -> c * y + b`, the MSE
    /// impurity and its decrease both scale by `c^2` and the MAE impurity and its decrease both
    /// scale by `|c|`, so in either case the *ratio* is unchanged. A single default therefore
    /// behaves the same way on targets measured in millimetres and in kilometres.
    ///
    /// Note this differs from [`DecisionTreeParams::min_impurity_decrease`], which is an
    /// absolute threshold — workable there because Gini impurity and entropy are already
    /// confined to a fixed range, which a regression impurity is not.
    ///
    /// Setting this to `0.0` disables the criterion and lets the tree grow until the depth,
    /// weight and sample-count limits stop it.
    ///
    /// [`DecisionTreeParams::min_impurity_decrease`]: crate::DecisionTreeParams::min_impurity_decrease
    pub fn min_impurity_decrease(mut self, min_impurity_decrease: F) -> Self {
        self.0.min_impurity_decrease = min_impurity_decrease;
        self
    }
}

impl<F: Float> Default for DecisionTreeRegressorParams<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> DecisionTreeRegressor<F> {
    /// Defaults are provided if the optional parameters are not specified:
    /// * `criterion = RegressionCriterion::Mse`
    /// * `max_depth = None`
    /// * `min_weight_split = 2.0`
    /// * `min_weight_leaf = 1.0`
    /// * `min_samples_split = 2`
    /// * `min_samples_leaf = 1`
    /// * `min_impurity_decrease = 0.00001` (relative to the root impurity)
    // Violates the convention that new should return a value of type `Self`
    #[allow(clippy::new_ret_no_self)]
    pub fn params() -> DecisionTreeRegressorParams<F> {
        DecisionTreeRegressorParams::new()
    }
}

impl<F: Float> ParamGuard for DecisionTreeRegressorParams<F> {
    type Checked = DecisionTreeRegressorValidParams<F>;
    type Error = Error;

    fn check_ref(&self) -> Result<&Self::Checked> {
        let params = &self.0;

        // The finiteness test comes first so that a NaN threshold is rejected rather than
        // slipping through a comparison that is false for NaN in both directions.
        if !params.min_impurity_decrease.is_finite() || params.min_impurity_decrease < F::zero() {
            return Err(Error::Parameters(format!(
                "Minimum impurity decrease should be non-negative and finite, but was {}",
                params.min_impurity_decrease
            )));
        }
        if params.min_samples_leaf == 0 {
            return Err(Error::Parameters(
                "Minimum number of samples per leaf should be at least one".into(),
            ));
        }
        if params.min_samples_split < 2 {
            return Err(Error::Parameters(format!(
                "Minimum number of samples to split should be at least two, but was {}",
                params.min_samples_split
            )));
        }
        if !params.min_weight_leaf.is_finite() || params.min_weight_leaf < 0.0 {
            return Err(Error::Parameters(format!(
                "Minimum weight per leaf should be non-negative and finite, but was {}",
                params.min_weight_leaf
            )));
        }
        if !params.min_weight_split.is_finite() || params.min_weight_split < 0.0 {
            return Err(Error::Parameters(format!(
                "Minimum weight to split should be non-negative and finite, but was {}",
                params.min_weight_split
            )));
        }
        if params.max_depth == Some(0) {
            return Err(Error::Parameters(
                "Maximum depth should be at least one when set".into(),
            ));
        }

        Ok(&self.0)
    }

    fn check(self) -> Result<Self::Checked> {
        self.check_ref()?;
        Ok(self.0)
    }
}
