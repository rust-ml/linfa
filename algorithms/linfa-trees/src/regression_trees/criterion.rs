//! Impurity criteria and incremental accumulators for regression split search.
//!
//! All arithmetic here is performed in `f64` regardless of the tree's float type, so that a
//! `DecisionTreeRegressor<f32>` does not accumulate its split statistics in `f32`.

use super::RegressionCriterion;

/// Weighted mean of `(value, weight)` pairs. Returns `0.0` for an empty or zero-weight slice.
pub(crate) fn weighted_mean(values: &[(f64, f64)]) -> f64 {
    let total_weight: f64 = values.iter().map(|(_, weight)| *weight).sum();
    if total_weight <= 0.0 {
        return 0.0;
    }
    values
        .iter()
        .map(|(value, weight)| value * weight)
        .sum::<f64>()
        / total_weight
}

/// Weighted variance about the weighted mean — the MSE impurity of a node.
///
/// Computed in two passes (mean, then squared deviations) rather than via the
/// `E[y^2] - E[y]^2` identity, which loses precision catastrophically when the mean is large
/// relative to the spread. This runs once per node, not once per candidate split, so the
/// second pass is not a hot path.
pub(crate) fn weighted_variance(values: &[(f64, f64)]) -> f64 {
    let total_weight: f64 = values.iter().map(|(_, weight)| *weight).sum();
    if total_weight <= 0.0 {
        return 0.0;
    }
    let mean = weighted_mean(values);
    values
        .iter()
        .map(|(value, weight)| weight * (value - mean) * (value - mean))
        .sum::<f64>()
        / total_weight
}

/// Lower weighted median: the smallest value whose cumulative weight reaches half the total.
///
/// Returns `0.0` for an empty or zero-weight slice. The result is always an observed value.
pub(crate) fn weighted_median(values: &[(f64, f64)]) -> f64 {
    let total_weight: f64 = values.iter().map(|(_, weight)| *weight).sum();
    if total_weight <= 0.0 {
        return 0.0;
    }
    let mut sorted: Vec<(f64, f64)> = values.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let half = total_weight / 2.0;
    let mut cumulative = 0.0;
    for (value, weight) in &sorted {
        cumulative += weight;
        if cumulative >= half {
            return *value;
        }
    }
    sorted[sorted.len() - 1].0
}

/// Weighted mean absolute deviation about the weighted median — the MAE impurity of a node.
pub(crate) fn weighted_mad(values: &[(f64, f64)]) -> f64 {
    let total_weight: f64 = values.iter().map(|(_, weight)| *weight).sum();
    if total_weight <= 0.0 {
        return 0.0;
    }
    let median = weighted_median(values);
    values
        .iter()
        .map(|(value, weight)| weight * (value - median).abs())
        .sum::<f64>()
        / total_weight
}

/// Impurity of a node under the given criterion.
pub(crate) fn node_impurity(criterion: RegressionCriterion, values: &[(f64, f64)]) -> f64 {
    match criterion {
        RegressionCriterion::Mse => weighted_variance(values),
        RegressionCriterion::Mae => weighted_mad(values),
    }
}

/// The constant a leaf predicts under the given criterion: the value minimising that criterion.
pub(crate) fn leaf_value(criterion: RegressionCriterion, values: &[(f64, f64)]) -> f64 {
    match criterion {
        RegressionCriterion::Mse => weighted_mean(values),
        RegressionCriterion::Mae => weighted_median(values),
    }
}

/// A binary indexed tree (Fenwick tree) over ranks, storing weight and weight-times-value sums.
///
/// Supports `O(log n)` point updates, prefix queries, and a descent that locates the rank at
/// which a given cumulative weight is first reached — which is exactly a weighted median query.
///
/// Fenwick, P. M. (1994). "A new data structure for cumulative frequency tables."
/// Software: Practice and Experience, 24(3), 327-336.
#[derive(Clone, Debug)]
pub(crate) struct BinaryIndexedTree {
    /// 1-indexed; `weight[0]` and `weighted_sum[0]` are unused.
    weight: Vec<f64>,
    weighted_sum: Vec<f64>,
    /// The number of ranks the tree covers, i.e. the number of samples in the node.
    size: usize,
    total_weight: f64,
    total_weighted_sum: f64,
}

impl BinaryIndexedTree {
    pub(crate) fn new(size: usize) -> Self {
        BinaryIndexedTree {
            weight: vec![0.0; size + 1],
            weighted_sum: vec![0.0; size + 1],
            size,
            total_weight: 0.0,
            total_weighted_sum: 0.0,
        }
    }

    /// Adds `(weight_delta, weight_delta * target)` at the given 0-indexed rank. A negative
    /// `weight_delta` removes.
    pub(crate) fn add(&mut self, rank: usize, weight_delta: f64, weighted_sum_delta: f64) {
        self.total_weight += weight_delta;
        self.total_weighted_sum += weighted_sum_delta;
        let mut i = rank + 1;
        while i <= self.size {
            self.weight[i] += weight_delta;
            self.weighted_sum[i] += weighted_sum_delta;
            i += lowest_set_bit(i);
        }
    }

    /// Sums over ranks `[0, exclusive_end)`.
    pub(crate) fn prefix(&self, exclusive_end: usize) -> (f64, f64) {
        let mut i = exclusive_end.min(self.size);
        let (mut weight, mut weighted_sum) = (0.0, 0.0);
        while i > 0 {
            weight += self.weight[i];
            weighted_sum += self.weighted_sum[i];
            i -= lowest_set_bit(i);
        }
        (weight, weighted_sum)
    }

    pub(crate) fn total(&self) -> (f64, f64) {
        (self.total_weight, self.total_weighted_sum)
    }

    /// Smallest 0-indexed rank at which the cumulative weight reaches `target_weight`.
    ///
    /// Assumes all stored weights are non-negative.
    pub(crate) fn find_by_weight(&self, target_weight: f64) -> usize {
        let mut rank = 0usize;
        let mut remaining_weight = target_weight;
        let mut step = self.size.next_power_of_two();
        while step > 0 {
            let next_rank = rank + step;
            if next_rank <= self.size && self.weight[next_rank] < remaining_weight {
                rank = next_rank;
                remaining_weight -= self.weight[next_rank];
            }
            step >>= 1;
        }
        rank.min(self.size.saturating_sub(1))
    }

    /// `sum(weight * |target - median|)` over everything currently in the tree, where `median`
    /// is the lower weighted median. Returns the **unnormalised** sum, and `0.0` when empty.
    fn absolute_deviation_sum(&self, sorted_targets: &[f64]) -> f64 {
        let (total_weight, total_weighted_sum) = self.total();
        if total_weight <= 0.0 {
            return 0.0;
        }
        let median_rank = self.find_by_weight(total_weight / 2.0);
        let median = sorted_targets[median_rank];

        // Ranks strictly below the median's rank, and strictly above it. The element at
        // `median_rank` itself contributes `weight * |target - median| == 0`, so it can be
        // excluded from both sides.
        let (weight_below, weighted_sum_below) = self.prefix(median_rank);
        let (weight_through, weighted_sum_through) = self.prefix(median_rank + 1);
        let weight_above = total_weight - weight_through;
        let weighted_sum_above = total_weighted_sum - weighted_sum_through;

        (median * weight_below - weighted_sum_below) + (weighted_sum_above - median * weight_above)
    }
}

/// The value of the lowest set bit of `i`, e.g. `12 -> 4`. `i` must be non-zero.
///
/// Equivalent to `usize::isolate_lowest_one`, which is newer than the crate's MSRV.
fn lowest_set_bit(i: usize) -> usize {
    debug_assert!(i != 0);
    1 << i.trailing_zeros()
}

/// MSE split statistics: running weighted prefix sums of `(weight, weight * target)`.
pub(crate) struct MseState {
    values: Vec<(f64, f64)>,
    total_weight: f64,
    total_weighted_sum: f64,
    left_weight: f64,
    left_weighted_sum: f64,
}

/// MAE split statistics: two binary indexed trees over a node-local ranking of the targets.
pub(crate) struct MaeState {
    values: Vec<(f64, f64)>,
    rank_of: Vec<usize>,
    sorted_targets: Vec<f64>,
    full: BinaryIndexedTree,
    left: BinaryIndexedTree,
    right: BinaryIndexedTree,
}

/// Incremental split statistics for one feature scan within one node.
///
/// Samples start entirely on the right; [`Self::push_left`] moves them across one at a time in
/// feature-sorted order. [`Self::proxy`] is a quantity that is monotonically increasing in the
/// impurity decrease and cheap to evaluate, so the scan can rank candidates with it and compute
/// the true decrease only once, for the winner.
pub(crate) enum SplitAccumulator {
    Mse(MseState),
    /// Boxed because the MAE state is several times larger than the MSE state.
    Mae(Box<MaeState>),
}

impl SplitAccumulator {
    /// Builds an accumulator over a node's samples. `values` is indexed by *node-local* index,
    /// which is what [`Self::push_left`] takes.
    pub(crate) fn new(criterion: RegressionCriterion, values: Vec<(f64, f64)>) -> Self {
        match criterion {
            RegressionCriterion::Mse => {
                let total_weight = values.iter().map(|(_, weight)| *weight).sum();
                let total_weighted_sum =
                    values.iter().map(|(target, weight)| target * weight).sum();
                SplitAccumulator::Mse(MseState {
                    values,
                    total_weight,
                    total_weighted_sum,
                    left_weight: 0.0,
                    left_weighted_sum: 0.0,
                })
            }
            RegressionCriterion::Mae => {
                let sample_count = values.len();

                // Rank every sample by its target value, so the binary indexed trees are
                // indexed by a dense target-order that is stable across the whole node.
                let mut order: Vec<usize> = (0..sample_count).collect();
                order.sort_by(|&a, &b| {
                    values[a]
                        .0
                        .partial_cmp(&values[b].0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut rank_of = vec![0usize; sample_count];
                let mut sorted_targets = vec![0.0; sample_count];
                for (rank, &local) in order.iter().enumerate() {
                    rank_of[local] = rank;
                    sorted_targets[rank] = values[local].0;
                }

                let mut full = BinaryIndexedTree::new(sample_count);
                for (local, (target, weight)) in values.iter().enumerate() {
                    full.add(rank_of[local], *weight, weight * target);
                }

                SplitAccumulator::Mae(Box::new(MaeState {
                    left: BinaryIndexedTree::new(sample_count),
                    right: full.clone(),
                    values,
                    rank_of,
                    sorted_targets,
                    full,
                }))
            }
        }
    }

    /// Returns every sample to the right side, ready for a fresh feature scan.
    pub(crate) fn reset(&mut self) {
        match self {
            SplitAccumulator::Mse(state) => {
                state.left_weight = 0.0;
                state.left_weighted_sum = 0.0;
            }
            SplitAccumulator::Mae(state) => {
                // Cloning is O(n); rebuilding by repeated insertion would be O(n log n).
                state.left = BinaryIndexedTree::new(state.full.size);
                state.right = state.full.clone();
            }
        }
    }

    /// Moves the sample at node-local index `local` from the right side to the left side.
    pub(crate) fn push_left(&mut self, local: usize) {
        match self {
            SplitAccumulator::Mse(state) => {
                let (target, weight) = state.values[local];
                state.left_weight += weight;
                state.left_weighted_sum += target * weight;
            }
            SplitAccumulator::Mae(state) => {
                let (target, weight) = state.values[local];
                let rank = state.rank_of[local];
                state.left.add(rank, weight, weight * target);
                state.right.add(rank, -weight, -(weight * target));
            }
        }
    }

    /// A quantity monotonically increasing in the impurity decrease of the current partition.
    ///
    /// Only meaningful for comparing candidates within the same node.
    pub(crate) fn proxy(&self) -> f64 {
        match self {
            // The weighted child impurity is `(SSE_L + SSE_R) / W` with
            // `SSE_L = Q_L - S_L^2 / W_L`, so the `Q = sum(weight * target^2)` terms cancel
            // against the parent and never need to be accumulated at all. Maximising
            // `S_L^2 / W_L + S_R^2 / W_R` therefore minimises the weighted child impurity,
            // while avoiding the cancellation-prone `E[y^2] - E[y]^2` form in the hot loop.
            SplitAccumulator::Mse(state) => {
                let right_weight = state.total_weight - state.left_weight;
                let right_weighted_sum = state.total_weighted_sum - state.left_weighted_sum;
                let left_term = if state.left_weight > 0.0 {
                    state.left_weighted_sum * state.left_weighted_sum / state.left_weight
                } else {
                    0.0
                };
                let right_term = if right_weight > 0.0 {
                    right_weighted_sum * right_weighted_sum / right_weight
                } else {
                    0.0
                };
                left_term + right_term
            }
            // Negated so that, as for MSE, larger is better.
            SplitAccumulator::Mae(state) => {
                -(state.left.absolute_deviation_sum(&state.sorted_targets)
                    + state.right.absolute_deviation_sum(&state.sorted_targets))
            }
        }
    }

    /// The true impurity decrease of the current partition, clamped at zero.
    ///
    /// Mathematically non-negative; the clamp only absorbs floating-point noise around a
    /// decrease of exactly zero.
    pub(crate) fn decrease(&self, node_impurity: f64) -> f64 {
        let decrease = match self {
            SplitAccumulator::Mse(state) => {
                if state.total_weight <= 0.0 {
                    return 0.0;
                }
                // `node_impurity` is not needed here: the `Q` terms cancel exactly.
                (self.proxy()
                    - state.total_weighted_sum * state.total_weighted_sum / state.total_weight)
                    / state.total_weight
            }
            SplitAccumulator::Mae(state) => {
                let (total_weight, _) = state.full.total();
                if total_weight <= 0.0 {
                    return 0.0;
                }
                node_impurity + self.proxy() / total_weight
            }
        };
        decrease.max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    /// `y = [0, 1, 4]` with weights `[1, 1, 2]`, used across the hand-computed tests.
    fn fixture() -> Vec<(f64, f64)> {
        vec![(0.0, 1.0), (1.0, 1.0), (4.0, 2.0)]
    }

    #[test]
    fn weighted_mean_hand_computed() {
        // (0*1 + 1*1 + 4*2) / 4 = 9 / 4
        assert_abs_diff_eq!(weighted_mean(&fixture()), 2.25, epsilon = 1e-12);
        assert_abs_diff_eq!(weighted_mean(&[]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn weighted_variance_hand_computed() {
        // (1*2.25^2 + 1*1.25^2 + 2*1.75^2) / 4 = 12.75 / 4
        assert_abs_diff_eq!(weighted_variance(&fixture()), 3.1875, epsilon = 1e-12);
        assert_abs_diff_eq!(weighted_variance(&[(7.0, 3.0)]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn weighted_median_hand_computed() {
        // total weight 4, half 2; cumulative weights are 1, 2, 4 -> first to reach 2 is y = 1
        assert_abs_diff_eq!(weighted_median(&fixture()), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn weighted_mad_hand_computed() {
        // (1*|0-1| + 1*|1-1| + 2*|4-1|) / 4 = 7 / 4
        assert_abs_diff_eq!(weighted_mad(&fixture()), 1.75, epsilon = 1e-12);
    }

    #[test]
    fn weighted_median_unweighted_even_length() {
        // Pins the *lower* weighted median convention: 2.0, not the midpoint 2.5.
        let values = vec![(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0)];
        assert_abs_diff_eq!(weighted_median(&values), 2.0, epsilon = 1e-12);
    }

    #[test]
    fn weighted_median_single_dominant_weight() {
        // total weight 7, half 3.5; cumulative 1, 6, 7 -> y = 2 carries the median
        let values = vec![(1.0, 1.0), (2.0, 5.0), (3.0, 1.0)];
        assert_abs_diff_eq!(weighted_median(&values), 2.0, epsilon = 1e-12);
        // (1*1 + 5*0 + 1*1) / 7
        assert_abs_diff_eq!(weighted_mad(&values), 2.0 / 7.0, epsilon = 1e-12);
    }

    #[test]
    fn weighted_median_is_order_independent() {
        let ascending = vec![(1.0, 1.0), (2.0, 5.0), (3.0, 1.0)];
        let descending = vec![(3.0, 1.0), (2.0, 5.0), (1.0, 1.0)];
        assert_abs_diff_eq!(
            weighted_median(&ascending),
            weighted_median(&descending),
            epsilon = 1e-12
        );
    }

    fn random_values(rng: &mut SmallRng, n: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|_| (rng.gen_range(-50.0..50.0), rng.gen_range(0.1..3.0)))
            .collect()
    }

    /// Naive `(SSE_L + SSE_R)` over an explicit partition, for use as a test oracle.
    fn naive_child_sse(values: &[(f64, f64)], n_left: usize) -> f64 {
        let sse = |side: &[(f64, f64)]| {
            if side.is_empty() {
                return 0.0;
            }
            let mean = weighted_mean(side);
            side.iter()
                .map(|(value, weight)| weight * (value - mean) * (value - mean))
                .sum::<f64>()
        };
        sse(&values[..n_left]) + sse(&values[n_left..])
    }

    #[test]
    fn mse_proxy_matches_naive_sse() {
        let mut rng = SmallRng::seed_from_u64(42);
        let values = random_values(&mut rng, 200);
        let total_weight: f64 = values.iter().map(|(_, weight)| *weight).sum();
        let impurity = weighted_variance(&values);

        let mut acc = SplitAccumulator::new(RegressionCriterion::Mse, values.clone());
        for n_left in 1..values.len() {
            acc.push_left(n_left - 1);

            // The incremental decrease must equal the naive one at *every* split position.
            let expected = impurity - naive_child_sse(&values, n_left) / total_weight;
            assert_abs_diff_eq!(acc.decrease(impurity), expected.max(0.0), epsilon = 1e-9);
        }
    }

    /// Naive `sum(weight * |target - median|)` over each side of an explicit partition.
    fn naive_child_mad_sum(values: &[(f64, f64)], n_left: usize) -> f64 {
        let mad_sum = |side: &[(f64, f64)]| {
            if side.is_empty() {
                return 0.0;
            }
            let median = weighted_median(side);
            side.iter()
                .map(|(value, weight)| weight * (value - median).abs())
                .sum::<f64>()
        };
        mad_sum(&values[..n_left]) + mad_sum(&values[n_left..])
    }

    #[test]
    fn mae_binary_indexed_tree_matches_naive() {
        let mut rng = SmallRng::seed_from_u64(7);
        let values = random_values(&mut rng, 200);
        let total_weight: f64 = values.iter().map(|(_, weight)| *weight).sum();
        let impurity = weighted_mad(&values);

        let mut acc = SplitAccumulator::new(RegressionCriterion::Mae, values.clone());
        for n_left in 1..values.len() {
            acc.push_left(n_left - 1);

            let expected = impurity - naive_child_mad_sum(&values, n_left) / total_weight;
            assert_abs_diff_eq!(acc.decrease(impurity), expected.max(0.0), epsilon = 1e-9);
        }
    }

    #[test]
    fn reset_restores_the_initial_partition() {
        let mut rng = SmallRng::seed_from_u64(11);
        let values = random_values(&mut rng, 40);

        for criterion in [RegressionCriterion::Mse, RegressionCriterion::Mae] {
            let mut acc = SplitAccumulator::new(criterion, values.clone());
            let initial = acc.proxy();
            for local in 0..values.len() / 2 {
                acc.push_left(local);
            }
            assert!((acc.proxy() - initial).abs() > 1e-9, "scan had no effect");
            acc.reset();
            assert_abs_diff_eq!(acc.proxy(), initial, epsilon = 1e-9);
        }
    }

    #[test]
    fn binary_indexed_tree_prefix_and_descent() {
        let mut rng = SmallRng::seed_from_u64(99);
        let size = 64;
        let weights: Vec<f64> = (0..size).map(|_| rng.gen_range(0.1..3.0)).collect();
        let targets: Vec<f64> = (0..size).map(|i| i as f64 * 0.5).collect();

        let mut tree = BinaryIndexedTree::new(size);
        for i in 0..size {
            tree.add(i, weights[i], weights[i] * targets[i]);
        }

        // Prefix sums agree with a linear scan at every cut point.
        for exclusive_end in 0..=size {
            let (weight, weighted_sum) = tree.prefix(exclusive_end);
            let expected_weight: f64 = weights[..exclusive_end].iter().sum();
            let expected_weighted_sum: f64 =
                (0..exclusive_end).map(|i| weights[i] * targets[i]).sum();
            assert_abs_diff_eq!(weight, expected_weight, epsilon = 1e-9);
            assert_abs_diff_eq!(weighted_sum, expected_weighted_sum, epsilon = 1e-9);
        }

        // Descent finds the same rank a linear cumulative scan would.
        let total_weight: f64 = weights.iter().sum();
        for fraction in [0.01, 0.25, 0.5, 0.75, 0.99] {
            let target_weight = total_weight * fraction;
            let mut cumulative = 0.0;
            let mut expected_rank = size - 1;
            for (i, weight) in weights.iter().enumerate() {
                cumulative += weight;
                if cumulative >= target_weight {
                    expected_rank = i;
                    break;
                }
            }
            assert_eq!(
                tree.find_by_weight(target_weight),
                expected_rank,
                "fraction {fraction}"
            );
        }

        // Removal is exact: emptying the tree returns it to zero.
        for i in 0..size {
            tree.add(i, -weights[i], -(weights[i] * targets[i]));
        }
        let (weight, weighted_sum) = tree.total();
        assert_abs_diff_eq!(weight, 0.0, epsilon = 1e-9);
        assert_abs_diff_eq!(weighted_sum, 0.0, epsilon = 1e-9);
    }
}
