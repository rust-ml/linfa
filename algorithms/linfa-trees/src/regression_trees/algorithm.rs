//! Regression trees
//!
//! NOTE: `RegressionTreeNode` is intentionally parallel to `decision_trees::TreeNode` rather
//! than a generalisation of it. `TreeNode`, `NodeIter` and `Tikz` are all public and
//! parameterised over the label type, so unifying the two would be a breaking API change. The
//! genuinely shared machinery — `RowMask`, `SortedIndex` and the LaTeX preamble — lives in
//! `crate::common`.

use std::collections::{HashSet, VecDeque};

use linfa::dataset::AsSingleTargets;
use ndarray::{Array1, ArrayBase, Data, Ix1, Ix2};

use crate::common::{RowMask, SortedIndex};

use super::criterion::{leaf_value, node_impurity, SplitAccumulator};
use super::{DecisionTreeRegressorValidParams, RegressionNodeIter, RegressionTikz};
use linfa::{dataset::Records, error::Error, error::Result, traits::*, DatasetBase, Float};

#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};

/// The two fit-time limits that depend on the scale of the targets.
///
/// Both are derived once from the impurity of the whole training set, so that neither the
/// stopping rule nor the purity test changes when the targets are rescaled.
#[derive(Clone, Copy, Debug)]
struct Thresholds {
    /// Absolute impurity decrease a split must achieve, resolved from the relative parameter.
    min_decrease: f64,
    /// Impurity at or below which a node counts as pure and becomes a leaf.
    purity_tolerance: f64,
}

/// A node in a regression tree
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionTreeNode<F> {
    feature_idx: usize,
    feature_name: String,
    split_value: F,
    impurity: F,
    impurity_decrease: F,
    left_child: Option<Box<RegressionTreeNode<F>>>,
    right_child: Option<Box<RegressionTreeNode<F>>>,
    leaf_node: bool,
    prediction: F,
    n_samples: usize,
    weight: f32,
    depth: usize,
}

impl<F: Float> RegressionTreeNode<F> {
    fn leaf(prediction: F, impurity: F, n_samples: usize, weight: f32, depth: usize) -> Self {
        RegressionTreeNode {
            feature_idx: 0,
            feature_name: "".to_string(),
            split_value: F::zero(),
            impurity,
            impurity_decrease: F::zero(),
            left_child: None,
            right_child: None,
            leaf_node: true,
            prediction,
            n_samples,
            weight,
            depth,
        }
    }

    /// Returns true if the node has no children
    pub fn is_leaf(&self) -> bool {
        self.leaf_node
    }

    /// Return the depth of the node in the tree, with the root at depth zero
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Return the value this node predicts, or `None` if it is not a leaf
    pub fn prediction(&self) -> Option<F> {
        if self.is_leaf() {
            Some(self.prediction)
        } else {
            None
        }
    }

    /// Return the impurity of the samples reaching this node
    pub fn impurity(&self) -> F {
        self.impurity
    }

    /// Return the number of training observations that reached this node
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Return the total weight of the training observations that reached this node
    pub fn weight(&self) -> f32 {
        self.weight
    }

    /// Return the children of this node, both `None` for a leaf
    pub fn children(&self) -> Vec<&Option<Box<RegressionTreeNode<F>>>> {
        vec![&self.left_child, &self.right_child]
    }

    /// Return the split of this node as `(feature index, split value, impurity decrease)`
    pub fn split(&self) -> (usize, F, F) {
        (self.feature_idx, self.split_value, self.impurity_decrease)
    }

    /// Return the name of the feature this node splits on, or `None` for a leaf
    pub fn feature_name(&self) -> Option<&String> {
        if self.leaf_node {
            None
        } else {
            Some(&self.feature_name)
        }
    }

    /// Recursively fits the node.
    ///
    /// `values` holds the `(target, weight)` pair of every observation in the whole dataset,
    /// in f64; `local_of` maps a global observation index to its index within `node_values`.
    fn fit<D: Data<Elem = F>, T: AsSingleTargets<Elem = F>>(
        data: &DatasetBase<ArrayBase<D, Ix2>, T>,
        values: &[(f64, f64)],
        mask: &RowMask,
        hyperparameters: &DecisionTreeRegressorValidParams<F>,
        sorted_indices: &[SortedIndex<F>],
        thresholds: Thresholds,
        depth: usize,
    ) -> Result<Self> {
        let criterion = hyperparameters.criterion();

        // Gather this node's observations, keeping a map back to their global indices so the
        // feature scans can address them by node-local index.
        let global_of: Vec<usize> = (0..values.len()).filter(|&i| mask.is_set(i)).collect();
        let mut local_of = vec![usize::MAX; values.len()];
        for (local, &global) in global_of.iter().enumerate() {
            local_of[global] = local;
        }
        let node_values: Vec<(f64, f64)> = global_of.iter().map(|&i| values[i]).collect();

        let total_weight: f64 = node_values.iter().map(|(_, w)| *w).sum();
        let impurity = node_impurity(criterion, &node_values);
        let prediction = leaf_value(criterion, &node_values);

        let as_leaf = || {
            Self::leaf(
                F::cast(prediction),
                F::cast(impurity),
                node_values.len(),
                total_weight as f32,
                depth,
            )
        };

        // Stop when the node is too small or too deep to split, or is already pure. The purity
        // check is what collapses a constant-target node into a single leaf.
        if node_values.len() < hyperparameters.min_samples_split()
            || (total_weight as f32) < hyperparameters.min_weight_split()
            || impurity <= thresholds.purity_tolerance
            || hyperparameters
                .max_depth()
                .map(|max_depth| depth >= max_depth)
                .unwrap_or(false)
        {
            return Ok(as_leaf());
        }

        // Find the best split across all features.
        let mut accumulator = SplitAccumulator::new(criterion, node_values.clone());
        let mut best: Option<(usize, F, f64)> = None;

        for (feature_idx, sorted_index) in sorted_indices.iter().enumerate() {
            accumulator.reset();

            let mut n_left = 0usize;
            let mut left_weight = 0.0f64;
            let mut previous: Option<F> = None;

            for &(global_idx, value) in sorted_index.sorted_values.iter() {
                if !mask.is_set(global_idx) {
                    continue;
                }

                // A candidate threshold sits between two *distinct* values that are adjacent
                // among the observations present in this node. Both the neighbour and the
                // distinctness test must ignore masked-out rows, otherwise the threshold
                // encodes observations the node never sees.
                if let Some(previous_value) = previous {
                    if value > previous_value {
                        let n_right = node_values.len() - n_left;
                        let right_weight = total_weight - left_weight;

                        if n_left >= hyperparameters.min_samples_leaf()
                            && n_right >= hyperparameters.min_samples_leaf()
                            && left_weight as f32 >= hyperparameters.min_weight_leaf()
                            && right_weight as f32 >= hyperparameters.min_weight_leaf()
                        {
                            let proxy = accumulator.proxy();
                            if best.is_none() || proxy > best.unwrap().2 {
                                let split_value = split_threshold(previous_value, value);
                                best = Some((feature_idx, split_value, proxy));
                            }
                        }
                    }
                }

                let local = local_of[global_idx];
                accumulator.push_left(local);
                n_left += 1;
                left_weight += node_values[local].1;
                previous = Some(value);
            }
        }

        let Some((best_feature_idx, best_split_value, _)) = best else {
            // No admissible split exists, e.g. every feature is constant within this node.
            return Ok(as_leaf());
        };

        // Replay the winning split to recover its exact impurity decrease. The scan itself uses
        // a cheap proxy that is monotone in the decrease but not equal to it.
        accumulator.reset();
        let mut left_mask = RowMask::none(data.nsamples());
        let mut right_mask = RowMask::none(data.nsamples());
        for &global_idx in &global_of {
            if data.records()[(global_idx, best_feature_idx)] <= best_split_value {
                left_mask.mark(global_idx);
                accumulator.push_left(local_of[global_idx]);
            } else {
                right_mask.mark(global_idx);
            }
        }
        let impurity_decrease = accumulator.decrease(impurity);

        if impurity_decrease < thresholds.min_decrease {
            return Ok(as_leaf());
        }

        // With in-node midpoints both sides are non-empty by construction, but never emit a
        // node that claims to be a leaf while still holding a child.
        debug_assert!(left_mask.nsamples > 0 && right_mask.nsamples > 0);
        if left_mask.nsamples == 0 || right_mask.nsamples == 0 {
            return Ok(as_leaf());
        }

        let left_child = Box::new(RegressionTreeNode::fit(
            data,
            values,
            &left_mask,
            hyperparameters,
            sorted_indices,
            thresholds,
            depth + 1,
        )?);
        let right_child = Box::new(RegressionTreeNode::fit(
            data,
            values,
            &right_mask,
            hyperparameters,
            sorted_indices,
            thresholds,
            depth + 1,
        )?);

        Ok(RegressionTreeNode {
            feature_idx: best_feature_idx,
            feature_name: sorted_indices[best_feature_idx].feature_name.to_owned(),
            split_value: best_split_value,
            impurity: F::cast(impurity),
            impurity_decrease: F::cast(impurity_decrease),
            left_child: Some(left_child),
            right_child: Some(right_child),
            leaf_node: false,
            prediction: F::cast(prediction),
            n_samples: node_values.len(),
            weight: total_weight as f32,
            depth,
        })
    }
}

/// A fitted decision tree model for regression.
///
/// ### Structure
///
/// A regression tree is a binary tree where each internal node specifies a decision, represented
/// by a choice of feature and a "split value" such that all observations for which
/// `feature <= split_value` holds fall in the left subtree and the others in the right subtree.
/// Each leaf predicts a single constant.
///
/// ### Algorithm
///
/// The tree is grown recursively. At each node every candidate threshold of every feature is
/// scored by the impurity it would leave in the two children, and the best is applied; growth
/// stops when a depth, size or impurity-decrease limit is reached. The constant a leaf predicts
/// is the one minimising the chosen criterion over the observations that reach it: the weighted
/// mean for [`RegressionCriterion::Mse`](crate::RegressionCriterion::Mse), the weighted median for [`RegressionCriterion::Mae`](crate::RegressionCriterion::Mae).
///
/// ### Predictions
///
/// Predictions are `Array1<F>`, so linfa`s regression metrics apply directly:
///
/// ```rust
/// use linfa::prelude::*;
/// use linfa_trees::DecisionTreeRegressor;
///
/// let (train, valid) = linfa_datasets::diabetes().split_with_ratio(0.9);
///
/// let model = DecisionTreeRegressor::params()
///     .max_depth(Some(3))
///     .fit(&train)
///     .unwrap();
///
/// let prediction = model.predict(&valid);
/// println!("R2:  {}", prediction.r2(&valid).unwrap());
/// println!("MAE: {}", prediction.mean_absolute_error(&valid).unwrap());
/// ```
///
/// Note the receiver is the *prediction* and the argument is the ground truth: `r2` takes both
/// the mean and the variance of its argument.
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionTreeRegressor<F: Float> {
    root_node: RegressionTreeNode<F>,
    num_features: usize,
}

impl<F: Float, D: Data<Elem = F>> PredictInplace<ArrayBase<D, Ix2>, Array1<F>>
    for DecisionTreeRegressor<F>
{
    /// Make predictions for each row of a matrix of features `x`.
    fn predict_inplace(&self, x: &ArrayBase<D, Ix2>, y: &mut Array1<F>) {
        assert_eq!(
            x.nrows(),
            y.len(),
            "The number of data points must match the number of output targets."
        );

        for (row, target) in x.rows().into_iter().zip(y.iter_mut()) {
            *target = make_prediction(&row, &self.root_node);
        }
    }

    fn default_target(&self, x: &ArrayBase<D, Ix2>) -> Array1<F> {
        Array1::zeros(x.nrows())
    }
}

impl<F: Float, D, T> Fit<ArrayBase<D, Ix2>, T, Error> for DecisionTreeRegressorValidParams<F>
where
    D: Data<Elem = F>,
    T: AsSingleTargets<Elem = F>,
{
    type Object = DecisionTreeRegressor<F>;

    /// Fit a regression tree using `hyperparameters` on the dataset consisting of a matrix of
    /// features `x` and an array of continuous targets `y`.
    fn fit(&self, dataset: &DatasetBase<ArrayBase<D, Ix2>, T>) -> Result<Self::Object> {
        let x = dataset.records();
        if x.nrows() == 0 {
            return Err(Error::NotEnoughSamples);
        }

        let feature_names = if dataset.feature_names().is_empty() {
            (0..x.nfeatures())
                .map(|idx| format!("feature-{idx}"))
                .collect()
        } else {
            dataset.feature_names().to_vec()
        };

        // Split statistics are accumulated in f64 regardless of `F`, so that an `f32` tree does
        // not lose precision in the running sums.
        let targets = dataset.as_single_targets();
        let values: Vec<(f64, f64)> = (0..x.nrows())
            .map(|idx| {
                (
                    targets[idx].to_f64().unwrap_or(0.0),
                    dataset.weight_for(idx) as f64,
                )
            })
            .collect();

        let all_idxs = RowMask::all(x.nrows());
        let sorted_indices: Vec<_> = (0..(x.ncols()))
            .map(|feature_idx| {
                SortedIndex::of_array_column(x, feature_idx, &feature_names[feature_idx])
            })
            .collect();

        // `min_impurity_decrease` is a fraction of the impurity of the whole training set, which
        // makes the threshold scale-invariant. Resolve it to an absolute value once here.
        let root_impurity = node_impurity(self.criterion(), &values);
        let thresholds = Thresholds {
            min_decrease: self.min_impurity_decrease().to_f64().unwrap_or(0.0) * root_impurity,
            // Relative, for the same reason `min_decrease` is: an absolute purity test would
            // treat a node as pure or not depending only on the unit the targets are measured
            // in. A node whose targets are all equal has an impurity of exactly zero and so
            // is caught by this regardless of the tolerance.
            purity_tolerance: root_impurity * f64::EPSILON,
        };

        let root_node = RegressionTreeNode::fit(
            dataset,
            &values,
            &all_idxs,
            self,
            &sorted_indices,
            thresholds,
            0,
        )?;

        Ok(DecisionTreeRegressor {
            root_node,
            num_features: x.ncols(),
        })
    }
}

impl<F: Float> DecisionTreeRegressor<F> {
    /// Create a node iterator in level-order (BFT)
    pub fn iter_nodes(&self) -> RegressionNodeIter<'_, F> {
        RegressionNodeIter::new(VecDeque::from(vec![&self.root_node]))
    }

    /// Return the indices of the features this tree splits on, in ascending order
    pub fn features(&self) -> Vec<usize> {
        let mut fitted_features = HashSet::new();

        for node in self.iter_nodes().filter(|node| !node.is_leaf()) {
            fitted_features.insert(node.feature_idx);
        }

        // Sorted rather than in `HashSet` order, which varies from run to run.
        let mut fitted_features = fitted_features.into_iter().collect::<Vec<_>>();
        fitted_features.sort_unstable();
        fitted_features
    }

    /// Return the mean impurity decrease for each feature
    pub fn mean_impurity_decrease(&self) -> Vec<F> {
        let mut impurity_decrease = vec![F::zero(); self.num_features];
        let mut num_nodes = vec![0; self.num_features];

        for node in self.iter_nodes().filter(|node| !node.leaf_node) {
            impurity_decrease[node.feature_idx] += node.impurity_decrease;
            num_nodes[node.feature_idx] += 1;
        }

        impurity_decrease
            .into_iter()
            .zip(num_nodes)
            .map(|(val, n)| if n == 0 { F::zero() } else { val / F::cast(n) })
            .collect()
    }

    /// Return the relative impurity decrease for each feature
    pub fn relative_impurity_decrease(&self) -> Vec<F> {
        let mean_impurity_decrease = self.mean_impurity_decrease();
        let sum = mean_impurity_decrease.iter().cloned().sum();

        mean_impurity_decrease
            .into_iter()
            .map(|x| x / sum)
            .collect()
    }

    /// Return the feature importance, i.e. the relative impurity decrease, for each feature
    pub fn feature_importance(&self) -> Vec<F> {
        self.relative_impurity_decrease()
    }

    /// Return root node of the tree
    pub fn root_node(&self) -> &RegressionTreeNode<F> {
        &self.root_node
    }

    /// Return max depth of the tree
    pub fn max_depth(&self) -> usize {
        self.iter_nodes()
            .fold(0, |max, node| usize::max(max, node.depth))
    }

    /// Return the number of leaves in this tree
    pub fn num_leaves(&self) -> usize {
        self.iter_nodes().filter(|node| node.is_leaf()).count()
    }

    /// Generates a [`RegressionTikz`] structure to print the fitted tree in Tex using tikz and
    /// forest, with the following default parameters:
    ///
    /// * `legend=false`
    /// * `complete=true`
    ///
    pub fn export_to_tikz(&self) -> RegressionTikz<'_, F> {
        RegressionTikz::new(self)
    }
}

/// Threshold for a split between two adjacent distinct feature values `lower < upper`.
///
/// Usually the midpoint, so that unseen values falling in the gap are divided evenly between the
/// two children. Observations go left when `feature <= threshold`, so the threshold must satisfy
/// `lower <= threshold < upper` for the fitted partition to be the one that was scored. The
/// midpoint can violate this: when `lower` and `upper` are adjacent floats it may round up to
/// `upper`. Falling back to `lower` in that case still produces the same partition.
///
/// Halving each value before adding, rather than adding first, keeps the midpoint finite for
/// values near `F::max_value()`.
fn split_threshold<F: Float>(lower: F, upper: F) -> F {
    let two = F::cast(2.0);
    let midpoint = lower / two + upper / two;
    if lower <= midpoint && midpoint < upper {
        midpoint
    } else {
        lower
    }
}

/// Predict for a sample `x` recursively using the tree node `node`.
///
/// Routes `feature <= split_value` to the left child, matching how `fit` partitions the
/// observations, so the fitted and predicted partitions are identical.
fn make_prediction<F: Float>(
    x: &ArrayBase<impl Data<Elem = F>, Ix1>,
    node: &RegressionTreeNode<F>,
) -> F {
    if node.leaf_node {
        node.prediction
    } else if x[node.feature_idx] <= node.split_value {
        make_prediction(x, node.left_child.as_ref().unwrap())
    } else {
        make_prediction(x, node.right_child.as_ref().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use approx::assert_abs_diff_eq;
    use linfa::prelude::SingleTargetRegression;
    use linfa::{Dataset, ParamGuard};
    use ndarray::{array, Array, Array1, Array2, Axis};
    use ndarray_rand::{rand::SeedableRng, rand_distr::Uniform, RandomExt};
    use rand::rngs::SmallRng;

    use crate::{
        DecisionTreeRegressorParams, RegressionCriterion, RegressionNodeIter, RegressionTikz,
    };

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<DecisionTreeRegressor<f64>>();
        has_autotraits::<RegressionTreeNode<f64>>();
        has_autotraits::<DecisionTreeRegressorValidParams<f64>>();
        has_autotraits::<DecisionTreeRegressorParams<f64>>();
        has_autotraits::<RegressionNodeIter<f64>>();
        has_autotraits::<RegressionTikz<f64>>();
        has_autotraits::<RegressionCriterion>();
    }

    /// Six points that split cleanly at x = 2.5 under either criterion, with a weight of 3 on
    /// the first point of the right group so that its mean and median differ.
    ///
    /// left  y = [1, 2, 3]            w = [1, 1, 1] -> mean 2.0,  median 2.0
    /// right y = [10, 11, 12]         w = [3, 1, 1] -> mean 10.6, median 10.0
    fn split_fixture() -> Dataset<f64, f64, ndarray::Ix1> {
        let records = array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
        let targets = array![1.0, 2.0, 3.0, 10.0, 11.0, 12.0];
        Dataset::new(records, targets).with_weights(array![1.0, 1.0, 1.0, 3.0, 1.0, 1.0])
    }

    fn leaf_predictions(model: &DecisionTreeRegressor<f64>) -> Vec<f64> {
        let mut values: Vec<f64> = model
            .iter_nodes()
            .filter_map(|node| node.prediction())
            .collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        values
    }

    #[test]
    fn leaf_value_is_weighted_mean_under_mse() {
        let model = DecisionTreeRegressor::params()
            .criterion(RegressionCriterion::Mse)
            .max_depth(Some(1))
            .fit(&split_fixture())
            .unwrap();

        assert_eq!(model.num_leaves(), 2);
        assert_abs_diff_eq!(model.root_node().split().1, 2.5, epsilon = 1e-12);

        // (30 + 11 + 12) / 5 = 10.6 on the right, 6 / 3 = 2.0 on the left
        let leaves = leaf_predictions(&model);
        assert_abs_diff_eq!(leaves[0], 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(leaves[1], 10.6, epsilon = 1e-12);
    }

    #[test]
    fn leaf_value_is_weighted_median_under_mae() {
        let model = DecisionTreeRegressor::params()
            .criterion(RegressionCriterion::Mae)
            .max_depth(Some(1))
            .fit(&split_fixture())
            .unwrap();

        assert_eq!(model.num_leaves(), 2);
        assert_abs_diff_eq!(model.root_node().split().1, 2.5, epsilon = 1e-12);

        // The right group's weighted median is 10.0, which differs from its mean of 10.6, so
        // this test cannot pass against a mean-valued leaf.
        let leaves = leaf_predictions(&model);
        assert_abs_diff_eq!(leaves[0], 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(leaves[1], 10.0, epsilon = 1e-12);
    }

    #[test]
    fn deep_tree_recovers_linear_target() {
        let records = Array::from_shape_fn((64, 1), |(i, _)| i as f64);
        let targets = Array::from_shape_fn(64, |i| 2.0 * i as f64);
        let dataset = Dataset::new(records, targets);

        let model = DecisionTreeRegressor::params()
            .max_depth(None)
            .min_impurity_decrease(0.0)
            .fit(&dataset)
            .unwrap();

        let prediction = model.predict(&dataset);
        assert!(
            prediction.mean_squared_error(&dataset).unwrap() < 1e-12,
            "a fully grown tree should interpolate an exactly monotone target"
        );
    }

    type DiabetesSplit = DatasetBase<Array2<f64>, Array1<f64>>;

    /// A shuffled 90/10 split of the diabetes dataset, which `split_with_ratio` alone does not
    /// give: it takes a contiguous slice, and the tail of this dataset happens to be an
    /// unusually easy validation set.
    fn shuffled_diabetes(seed: u64) -> (DiabetesSplit, DiabetesSplit) {
        let mut rng = SmallRng::seed_from_u64(seed);
        linfa_datasets::diabetes()
            .shuffle(&mut rng)
            .split_with_ratio(0.9)
    }

    #[test]
    fn diabetes_r2_above_threshold() {
        // Averaged over several splits rather than asserted on one. With only 44 validation
        // samples a single split ranges from about 0.11 to 0.52, so a one-split assertion
        // would either be vacuous or flaky depending on which split it happened to pick.
        let splits = 10;
        let mean_r2: f64 = (0..splits)
            .map(|seed| {
                let (train, valid) = shuffled_diabetes(seed);
                let model = DecisionTreeRegressor::params()
                    .criterion(RegressionCriterion::Mse)
                    .max_depth(Some(2))
                    .min_weight_leaf(5.0)
                    .fit(&train)
                    .unwrap();
                model.predict(&valid).r2(&valid).unwrap()
            })
            .sum::<f64>()
            / splits as f64;

        // Measured at 0.324 over 200 splits when this test was written.
        assert!(mean_r2 > 0.25, "mean validation R2 was {}", mean_r2);
    }

    #[test]
    fn diabetes_shallow_tree_beats_deep_tree() {
        // The property the example demonstrates: past a shallow depth, extra capacity buys
        // training fit at the cost of generalisation. Averaged for the same reason as above.
        let splits = 10;
        let mean_r2 = |depth| {
            (0..splits)
                .map(|seed| {
                    let (train, valid) = shuffled_diabetes(seed);
                    let model = DecisionTreeRegressor::params()
                        .max_depth(Some(depth))
                        .min_weight_leaf(5.0)
                        .fit(&train)
                        .unwrap();
                    model.predict(&valid).r2(&valid).unwrap()
                })
                .sum::<f64>()
                / splits as f64
        };

        let shallow = mean_r2(2);
        let deep = mean_r2(10);
        assert!(
            shallow > deep,
            "depth 2 scored {} but depth 10 scored {}",
            shallow,
            deep
        );
    }

    #[test]
    fn deep_tree_fits_diabetes_training_set() {
        let (train, _) = shuffled_diabetes(0);

        let model = DecisionTreeRegressor::params()
            .max_depth(Some(12))
            .min_impurity_decrease(0.0)
            .fit(&train)
            .unwrap();

        // Deterministic: no validation split sensitivity. Measured at 0.9967.
        let r2 = model.predict(&train).r2(&train).unwrap();
        assert!(r2 > 0.95, "training R2 was {}", r2);
    }

    #[test]
    fn diabetes_mae_criterion_beats_baseline() {
        let (train, valid) = shuffled_diabetes(0);

        let model = DecisionTreeRegressor::params()
            .criterion(RegressionCriterion::Mae)
            .max_depth(Some(3))
            .min_weight_leaf(5.0)
            .fit(&train)
            .unwrap();
        let tree_mae = model.predict(&valid).mean_absolute_error(&valid).unwrap();

        // Baseline: predict the training mean for every sample.
        let mean = train.targets().mean().unwrap();
        let baseline = Array1::from_elem(valid.nsamples(), mean);
        let baseline_mae = baseline.mean_absolute_error(&valid).unwrap();

        assert!(
            tree_mae < baseline_mae,
            "tree MAE {} should beat the mean baseline {}",
            tree_mae,
            baseline_mae
        );
    }

    fn random_dataset(seed: u64, n: usize) -> Dataset<f64, f64, ndarray::Ix1> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let records = Array2::random_using((n, 3), Uniform::new(-5.0, 5.0), &mut rng);
        let targets =
            records.map_axis(Axis(1), |row| 2.0 * row[0] - 3.0 * row[1] + row[2] * row[2]);
        Dataset::new(records, targets)
    }

    #[test]
    fn max_depth_is_honoured() {
        let dataset = random_dataset(42, 200);

        for depth in [1usize, 2, 3, 5, 10] {
            let model = DecisionTreeRegressor::params()
                .max_depth(Some(depth))
                .min_impurity_decrease(0.0)
                .fit(&dataset)
                .unwrap();
            assert_eq!(model.max_depth(), depth, "max_depth({})", depth);
        }
    }

    #[test]
    fn min_samples_leaf_is_honoured() {
        let dataset = random_dataset(1, 200);

        for min_samples in [5usize, 20, 50] {
            let model = DecisionTreeRegressor::params()
                .min_samples_leaf(min_samples)
                .min_impurity_decrease(0.0)
                .fit(&dataset)
                .unwrap();

            for node in model.iter_nodes().filter(|n| n.is_leaf()) {
                assert!(
                    node.n_samples() >= min_samples,
                    "leaf with {} samples under min_samples_leaf({})",
                    node.n_samples(),
                    min_samples
                );
            }
        }
    }

    #[test]
    fn min_weight_leaf_is_honoured() {
        let dataset = random_dataset(2, 200);

        for min_weight in [5.0f32, 20.0, 50.0] {
            let model = DecisionTreeRegressor::params()
                .min_weight_leaf(min_weight)
                .min_impurity_decrease(0.0)
                .fit(&dataset)
                .unwrap();

            for node in model.iter_nodes().filter(|n| n.is_leaf()) {
                assert!(
                    node.weight() >= min_weight,
                    "leaf with weight {} under min_weight_leaf({})",
                    node.weight(),
                    min_weight
                );
            }
        }
    }

    #[test]
    fn min_weight_split_prevents_split() {
        let dataset = random_dataset(3, 50);

        let model = DecisionTreeRegressor::params()
            .min_weight_split(1000.0)
            .fit(&dataset)
            .unwrap();

        assert_eq!(model.num_leaves(), 1);
        assert_eq!(model.max_depth(), 0);
    }

    #[test]
    fn min_samples_split_prevents_split() {
        let dataset = random_dataset(4, 50);

        let model = DecisionTreeRegressor::params()
            .min_samples_split(1000)
            .fit(&dataset)
            .unwrap();

        assert_eq!(model.num_leaves(), 1);
    }

    #[test]
    fn sample_weights_change_the_fit() {
        // Unweighted, the best threshold is 1.5 (proxy 136.0) ahead of 2.5 (133.33).
        // Loading the last point by 20x promotes 2.5 (2033.33) past 1.5 (2028.76).
        let records = array![[0.0], [1.0], [2.0], [3.0]];
        let targets = array![0.0, 4.0, 6.0, 10.0];

        let unweighted = DecisionTreeRegressor::params()
            .max_depth(Some(1))
            .fit(&Dataset::new(records.clone(), targets.clone()))
            .unwrap();
        assert_abs_diff_eq!(unweighted.root_node().split().1, 1.5, epsilon = 1e-12);

        let weighted = DecisionTreeRegressor::params()
            .max_depth(Some(1))
            .fit(&Dataset::new(records, targets).with_weights(array![1.0, 1.0, 1.0, 20.0]))
            .unwrap();
        assert_abs_diff_eq!(weighted.root_node().split().1, 2.5, epsilon = 1e-12);
    }

    #[test]
    fn constant_target_yields_single_leaf() {
        let records = Array2::from_shape_fn((20, 3), |(i, j)| (i * j) as f64);
        let dataset = Dataset::new(records, Array1::from_elem(20, 5.0));

        let model = DecisionTreeRegressor::params()
            .min_impurity_decrease(0.0)
            .fit(&dataset)
            .unwrap();

        assert_eq!(model.num_leaves(), 1);
        assert_eq!(model.max_depth(), 0);
        assert_abs_diff_eq!(model.root_node().prediction().unwrap(), 5.0);
    }

    #[test]
    fn single_sample_does_not_panic() {
        let dataset = Dataset::new(array![[1.0, 2.0, 3.0]], array![7.0]);

        let model = DecisionTreeRegressor::params().fit(&dataset).unwrap();

        assert_eq!(model.num_leaves(), 1);
        assert_abs_diff_eq!(model.root_node().prediction().unwrap(), 7.0);
    }

    #[test]
    fn two_identical_rows_do_not_panic() {
        // No feature has two distinct values, so no candidate threshold exists at all.
        let dataset = Dataset::new(array![[1.0, 2.0], [1.0, 2.0]], array![3.0, 5.0]);

        let model = DecisionTreeRegressor::params()
            .min_impurity_decrease(0.0)
            .fit(&dataset)
            .unwrap();

        assert_eq!(model.num_leaves(), 1);
        assert_abs_diff_eq!(model.root_node().prediction().unwrap(), 4.0);
    }

    #[test]
    fn zero_rows_returns_error_not_panic() {
        let dataset = Dataset::new(Array2::<f64>::zeros((0, 3)), Array1::<f64>::zeros(0));

        assert!(DecisionTreeRegressor::<f64>::params()
            .fit(&dataset)
            .is_err());
    }

    #[test]
    fn target_rescaling_preserves_structure() {
        // `min_impurity_decrease` is a fraction of the root impurity and the purity test is
        // relative to it too, so an affine rescaling of the targets must not change where the
        // tree stops growing. Under an *absolute* threshold, multiplying the targets by 1000
        // would inflate every impurity decrease by 10^6 and let far more splits through.
        //
        // Asserted over several seeds because a single one could pass by luck. The exact shape
        // of the whole tree is deliberately not asserted: both criteria pick the argmax over
        // candidate splits, and deep in the tree near-ties are resolved differently once the
        // rescaling perturbs the last bits. The stopping behaviour, which is what the relative
        // threshold governs, is stable.
        for seed in 0..6 {
            let dataset = random_dataset(seed, 150);
            let rescaled = Dataset::new(
                dataset.records().clone(),
                dataset.targets().mapv(|y| 1000.0 * y + 7.0),
            );

            for criterion in [RegressionCriterion::Mse, RegressionCriterion::Mae] {
                let params = || {
                    DecisionTreeRegressor::params()
                        .criterion(criterion)
                        .max_depth(Some(4))
                };
                let base = params().fit(&dataset).unwrap();
                let scaled = params().fit(&rescaled).unwrap();

                let context = format!("seed {seed}, {criterion:?}");
                assert_eq!(base.num_leaves(), scaled.num_leaves(), "{}", context);
                assert_eq!(base.max_depth(), scaled.max_depth(), "{}", context);
                assert_eq!(
                    base.root_node().split().0,
                    scaled.root_node().split().0,
                    "{}",
                    context
                );
                assert_abs_diff_eq!(
                    base.root_node().split().1,
                    scaled.root_node().split().1,
                    epsilon = 1e-12
                );
            }
        }
    }

    #[test]
    fn param_guard_rejects_bad_params() {
        assert!(DecisionTreeRegressor::<f64>::params()
            .min_impurity_decrease(-1.0)
            .check()
            .is_err());
        assert!(DecisionTreeRegressor::<f64>::params()
            .min_impurity_decrease(f64::NAN)
            .check()
            .is_err());
        assert!(DecisionTreeRegressor::<f64>::params()
            .min_samples_leaf(0)
            .check()
            .is_err());
        assert!(DecisionTreeRegressor::<f64>::params()
            .min_samples_split(1)
            .check()
            .is_err());
        assert!(DecisionTreeRegressor::<f64>::params()
            .max_depth(Some(0))
            .check()
            .is_err());
        assert!(DecisionTreeRegressor::<f64>::params()
            .min_weight_leaf(f32::NAN)
            .check()
            .is_err());

        // Zero is a meaningful setting for a *relative* threshold: grow until the depth,
        // weight and sample-count limits stop the tree.
        assert!(DecisionTreeRegressor::<f64>::params()
            .min_impurity_decrease(0.0)
            .check()
            .is_ok());
    }

    #[test]
    fn predict_routes_boundary_value_left() {
        // The single split lands at the midpoint 1.0. `fit` sends `feature <= split` left, so
        // `predict` must do the same for a query sitting exactly on the boundary.
        let dataset = Dataset::new(array![[0.0], [2.0]], array![0.0, 10.0]);
        let model = DecisionTreeRegressor::params().fit(&dataset).unwrap();
        assert_abs_diff_eq!(model.root_node().split().1, 1.0, epsilon = 1e-12);

        let prediction = model.predict(&array![[1.0]]);
        assert_abs_diff_eq!(prediction[0], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn predict_is_consistent_with_fit_partition() {
        let dataset = random_dataset(6, 120);
        let model = DecisionTreeRegressor::params()
            .max_depth(Some(4))
            .fit(&dataset)
            .unwrap();
        let prediction = model.predict(&dataset);

        // Walk each training row down the tree independently of `make_prediction`.
        for (row, predicted) in dataset.records().rows().into_iter().zip(prediction.iter()) {
            let mut node = model.root_node();
            while !node.is_leaf() {
                let (feature_idx, split_value, _) = node.split();
                node = if row[feature_idx] <= split_value {
                    node.left_child.as_ref().unwrap()
                } else {
                    node.right_child.as_ref().unwrap()
                };
            }
            assert_abs_diff_eq!(*predicted, node.prediction().unwrap(), epsilon = 1e-12);
        }
    }

    #[test]
    fn features_are_returned_in_ascending_order() {
        let dataset = random_dataset(9, 200);
        let model = DecisionTreeRegressor::params()
            .max_depth(Some(4))
            .fit(&dataset)
            .unwrap();

        let features = model.features();
        assert!(
            features.len() > 1,
            "test needs a tree that splits on several features"
        );
        assert!(
            features.windows(2).all(|w| w[0] < w[1]),
            "features() should be sorted and free of duplicates, got {:?}",
            features
        );
    }

    #[test]
    fn tikz_leaf_renders_value_not_debug() {
        let dataset = random_dataset(7, 60);
        let model = DecisionTreeRegressor::params()
            .max_depth(Some(2))
            .fit(&dataset)
            .unwrap();

        let tex = model.export_to_tikz().with_legend().to_string();
        assert!(tex.contains("Value: "), "leaves should render a number");
        assert!(!tex.contains("Label: "), "leaves should not render a label");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trip() {
        let dataset = random_dataset(8, 80);
        let model = DecisionTreeRegressor::params()
            .max_depth(Some(3))
            .fit(&dataset)
            .unwrap();

        let encoded = serde_json::to_string(&model).unwrap();
        let decoded: DecisionTreeRegressor<f64> = serde_json::from_str(&encoded).unwrap();

        let original = model.predict(&dataset);
        let restored = decoded.predict(&dataset);
        assert_abs_diff_eq!(original, restored, epsilon = 1e-12);
    }

    #[test]
    fn split_threshold_is_the_midpoint_when_representable() {
        assert_eq!(split_threshold(2.0f64, 3.0), 2.5);
        assert_eq!(split_threshold(-1.0f32, 1.0), 0.0);
    }

    #[test]
    fn split_threshold_stays_below_the_upper_value() {
        // Adjacent f64s: the midpoint rounds (ties-to-even) up to `upper`.
        let lower = 1.0 + f64::EPSILON;
        let upper = lower + f64::EPSILON;
        assert_eq!(
            (lower + upper) / 2.0,
            upper,
            "precondition: naive midpoint rounds up"
        );
        assert_eq!(split_threshold(lower, upper), lower);

        // Adjacent f32s above 2^24, where consecutive integers are no longer representable.
        let (lower, upper) = (16_777_218.0f32, 16_777_220.0f32);
        assert_eq!(
            (lower + upper) / 2.0,
            upper,
            "precondition: naive midpoint rounds up"
        );
        assert_eq!(split_threshold(lower, upper), lower);

        // Near the top of the range, where adding before halving would overflow.
        let threshold = split_threshold(f64::MAX / 2.0, f64::MAX);
        assert!(threshold.is_finite());
        assert!((f64::MAX / 2.0..f64::MAX).contains(&threshold));
    }

    #[test]
    fn adjacent_float_features_are_separated() {
        // The two groups differ only by one ulp in f32, so a naive midpoint threshold would
        // send both groups left and the tree could not separate them.
        let records = array![
            [16_777_218.0f32],
            [16_777_218.0],
            [16_777_220.0],
            [16_777_220.0]
        ];
        let targets = array![0.0f32, 0.0, 1.0, 1.0];
        let dataset = Dataset::new(records, targets);

        let model = DecisionTreeRegressor::params()
            .max_depth(Some(1))
            .fit(&dataset)
            .unwrap();

        assert_eq!(model.num_leaves(), 2);
        assert_eq!(model.predict(&dataset), array![0.0f32, 0.0, 1.0, 1.0]);
    }
}
