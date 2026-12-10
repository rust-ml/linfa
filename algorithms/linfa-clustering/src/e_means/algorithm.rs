use std::f64::consts::PI;

use linfa::{prelude::*, DatasetBase, Float};
use linfa_nn::distance::L2Dist;
use ndarray::parallel::prelude::*;
use ndarray::{
    s, Array1, Array2, ArrayBase, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis, Data,
    Ix2, Zip,
};
use ndarray_rand::rand::seq::SliceRandom;
use ndarray_rand::rand::{Rng, SeedableRng};
use ndarray_rand::rand_distr::StandardNormal;
use rand_xoshiro::Xoshiro256Plus;

use super::errors::EMeansError;
use super::hyperparams::{EMeansParams, EMeansValidParams};
use crate::{KMeans, KMeansInit};

/// e-means: mini-batch k-means with exponential moving averages and scaling laws.
///
/// e-means minimises the same objective as [K-means](crate::KMeans), the sum of squared
/// euclidean distances between observations and their closest centroid, in a few passes over the
/// data (5 by default). Each pass visits the observations in a new random order, in batches.
/// Each batch is assigned to the current centroids, then every centroid moves towards the mean
/// of its observations in the batch, as an exponential moving average (EMA) of the cluster sums
/// and counts. The EMA step follows a cosine schedule, and the batch size and the initial step
/// are derived from the number of observations, clusters and passes by fitted scaling laws, so
/// the number of passes is the only parameter to choose. Every 5 batches, centroids that cost
/// little to remove (an EMA of the extra distance their observations would have to their second
/// closest centroid) are moved to split the most elongated clusters. Each final centroid is the
/// mean of the observations assigned to it during the last pass.
///
/// The fitted model is a [`KMeans`](crate::KMeans) with the euclidean distance: use it to
/// predict clusters, transform observations into distances, or serialize it. Its inertia is
/// computed with the final centroids, which costs one assignment of all observations after
/// training, and its cluster counts come from the same assignment.
///
/// e-means is useful when there are many observations: each pass costs as much as one Lloyd
/// iteration, and a few passes typically reach a lower inertia than Lloyd's algorithm at
/// convergence. On small datasets, where Lloyd converges in a few iterations, or when the
/// result must be the exact fixed point of Lloyd's algorithm, use [`KMeans`](crate::KMeans).
///
/// This implementation follows the CPU reference implementation (`NumpyEmeans`) of
/// [faiss](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means), including its
/// scaling laws and cost-based revival, at commit `a47e23b` (December 2026). It does not
/// implement the spherical variant, mass-based revival or the closing-pass relabelling of
/// observations held by centroids revived during the last pass: the means of those centroids
/// start over when they move, as in the reference implementation without captured labels.
///
/// Reference: S. Bessa et al., "e-means: outperforming k-means (in one-tenth the epochs)",
/// 2026, <https://arxiv.org/abs/2611.09501>.
///
/// ## Example
///
/// ```
/// use linfa::DatasetBase;
/// use linfa::traits::{Fit, Predict};
/// use linfa_clustering::EMeans;
/// use linfa_datasets::generate;
/// use ndarray::array;
/// use ndarray_rand::rand::SeedableRng;
/// use rand_xoshiro::Xoshiro256Plus;
///
/// let mut rng = Xoshiro256Plus::seed_from_u64(42);
/// let expected_centroids = array![[0., 1.], [-10., 20.], [-1., 10.]];
/// let data = generate::blobs(1000, &expected_centroids, &mut rng);
/// let dataset = DatasetBase::from(data);
///
/// let model = EMeans::params_with_rng(3, rng)
///     .n_epochs(5.)
///     .fit(&dataset)
///     .expect("e-means fitted");
///
/// let cluster = model.predict(&array![[-9., 20.5]]);
/// assert_eq!(model.centroids().row(cluster[0]).map(|x| x.round()), array![-10., 20.]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EMeans;

impl EMeans {
    /// Default hyperparameters with a [`Xoshiro256Plus`] random number generator seeded with 42.
    pub fn params<F: Float>(n_clusters: usize) -> EMeansParams<F, Xoshiro256Plus> {
        EMeansParams::new(n_clusters, Xoshiro256Plus::seed_from_u64(42))
    }

    /// Default hyperparameters with the given random number generator.
    pub fn params_with_rng<F: Float, R: Rng>(n_clusters: usize, rng: R) -> EMeansParams<F, R> {
        EMeansParams::new(n_clusters, rng)
    }
}

/// Ratio between the last and the first step of the cosine schedule.
const ALPHA_MIN_FACTOR: f64 = 0.1;
/// Number of batches between two revivals.
const CHECK_UNUSED_EVERY: usize = 5;
/// Initial EMA mass of every cluster.
const INIT_USAGE: f64 = 1. / 65536.;
/// A centroid may move if its removal cost is below this fraction of the median removal cost.
const REMOVAL_THRESHOLD: f64 = 0.3;
/// Batch law `B = C * k^a * n^b * T^c`, picking a batch 8 times smaller (quality) up to this
/// dimension, and the larger one (throughput) above it.
const QUALITY_MAX_FEATURES: usize = 16;
const BATCH_LAW: [f64; 4] = [0.014486, -0.023788, 1.028066, 0.900220];
const QUALITY_BATCH_COEFFICIENT: f64 = 0.00181075;
/// Step law `alpha0 = C * k^a * B^b * n^c * T^d`, clamped to `[1e-4, 1]`.
const STEP_LAW: [f64; 5] = [1.1171, -0.5596, 0.9644, -0.4310, -0.1379];

/// Batch size, initial step and number of observations of each pass of an e-means run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Recipe {
    pub(crate) batch_size: usize,
    pub(crate) alpha0: f64,
    full_epochs: usize,
    partial_rows: usize,
    pub(crate) total_steps: usize,
}

impl Recipe {
    pub(crate) fn new(
        n_samples: usize,
        n_clusters: usize,
        n_features: usize,
        n_epochs: f64,
        batch_size: Option<usize>,
        alpha0: Option<f64>,
    ) -> Result<Self, EMeansError> {
        if n_epochs >= usize::MAX as f64 {
            return Err(EMeansError::ScheduleTooLarge);
        }
        let (n, k) = (n_samples as f64, n_clusters as f64);
        let batch_size = match batch_size {
            Some(batch_size) => batch_size.min(n_samples),
            None => {
                let [c, a, b, t] = BATCH_LAW;
                let quality = n_features <= QUALITY_MAX_FEATURES;
                let c = if quality {
                    QUALITY_BATCH_COEFFICIENT
                } else {
                    c
                };
                let batch = round_power_of_two(c * k.powf(a) * n.powf(b) * n_epochs.powf(t));
                let cap = if quality {
                    n_samples / 2
                } else {
                    round_power_of_two(n / 2.)
                };
                batch.min(cap).min(n_samples).max(1)
            }
        };
        let alpha0 = alpha0.unwrap_or_else(|| {
            let [c, a, b, m, t] = STEP_LAW;
            let alpha0 = c * k.powf(a) * (batch_size as f64).powf(b) * n.powf(m) * n_epochs.powf(t);
            alpha0.clamp(1e-4, 1.)
        });
        let full_epochs = n_epochs.floor() as usize;
        let partial_rows =
            ((n_epochs.fract() * n).round_ties_even() as usize).max(usize::from(full_epochs == 0));
        let total_steps = full_epochs
            .checked_mul(n_samples.div_ceil(batch_size))
            .and_then(|steps| steps.checked_add(partial_rows.div_ceil(batch_size)))
            .ok_or(EMeansError::ScheduleTooLarge)?;
        Ok(Self {
            batch_size,
            alpha0,
            full_epochs,
            partial_rows,
            total_steps,
        })
    }

    fn epoch_rows(&self, n: usize) -> impl ExactSizeIterator<Item = usize> {
        let partial = self.partial_rows;
        let full = self.full_epochs;
        (0..full + usize::from(partial > 0)).map(move |i| {
            if partial > 0 && i == full.saturating_sub(1) {
                partial
            } else {
                n
            }
        })
    }

    /// EMA step of the batch `step`, annealed with a cosine from `alpha0` to a tenth of it.
    fn alpha(&self, step: usize) -> f64 {
        let fraction = step.min(self.total_steps) as f64 / self.total_steps.max(1) as f64;
        let cosine = 0.5 * (1. + (PI * fraction).cos());
        self.alpha0 * (ALPHA_MIN_FACTOR + (1. - ALPHA_MIN_FACTOR) * cosine)
    }
}

/// Round a positive value to the nearest power of two.
fn round_power_of_two(value: f64) -> usize {
    if value <= 1. {
        return 1;
    }
    let low = 2f64.powi(value.log2().floor() as i32);
    let high = 2. * low;
    (if value / low < high / value {
        low
    } else {
        high
    }) as usize
}

/// Statistics of cost-based revival.
struct Removal<F> {
    /// EMA of the removal cost of each cluster: the extra squared distance its observations
    /// would have to their second closest centroid.
    cost: Array1<F>,
    /// EMA of `p * y` where `y` is an observation minus its centroid and `p` its projection on
    /// the cluster axis (Oja's rule), divided by `axis_scale`. Its norm is the variance along
    /// the axis. Keeping the decay in one scalar avoids rescaling all clusters at every batch.
    axis_sums: Array2<F>,
    axis_scale: f64,
    /// Unit long axis of each cluster.
    axes: Array2<F>,
    batch_cost: Array1<F>,
    batch_axis_sums: Array2<F>,
}

/// The state of one e-means run.
struct State<F> {
    centroids: Array2<F>,
    /// EMA mass of each cluster.
    usage: Array1<F>,
    /// `None` with a single cluster, which is never revived.
    removal: Option<Removal<F>>,
    // Widen before summing so f32 observations retain a representable mean.
    batch_sums: Array2<f64>,
    batch_counts: Array1<usize>,
    /// Sums and counts of the observations assigned during the last pass.
    pass_sums: Option<(Array2<f64>, Array1<usize>)>,
}

impl<F: Float> State<F> {
    fn new(centroids: Array2<F>, axes: Array2<F>) -> Self {
        let (k, d) = centroids.dim();
        let removal = (k > 1).then(|| Removal {
            cost: Array1::zeros(k),
            axis_sums: Array2::zeros((k, d)),
            axis_scale: 1.,
            axes,
            batch_cost: Array1::zeros(k),
            batch_axis_sums: Array2::zeros((k, d)),
        });
        Self {
            centroids,
            usage: Array1::from_elem(k, F::cast(INIT_USAGE)),
            removal,
            batch_sums: Array2::zeros((k, d)),
            batch_counts: Array1::zeros(k),
            pass_sums: None,
        }
    }

    /// Add the batch `rows`, assigned to `labels` at squared distances `nearest` and `second`
    /// (from the second closest centroid), to the batch statistics.
    fn accumulate(
        &mut self,
        observations: &ArrayView2<F>,
        rows: &[usize],
        labels: &[usize],
        nearest: &[F],
        second: &[F],
    ) {
        self.batch_sums.fill(0.);
        self.batch_counts.fill(0);
        let Some(removal) = &mut self.removal else {
            for &i in rows {
                Zip::from(self.batch_sums.row_mut(0))
                    .and(observations.row(i))
                    .for_each(|s, &x| *s += x.to_f64().unwrap());
            }
            self.batch_counts[0] = rows.len();
            return;
        };
        removal.batch_cost.fill(F::zero());
        removal.batch_axis_sums.fill(F::zero());

        // Adds the observations of the clusters `first..first + counts.len()`, in batch order.
        let add = |first: usize,
                   mut sums: ArrayViewMut2<f64>,
                   mut counts: ArrayViewMut1<usize>,
                   mut cost: ArrayViewMut1<F>,
                   mut axis_sums: ArrayViewMut2<F>,
                   centroids: ArrayView2<F>,
                   axes: ArrayView2<F>| {
            let clusters = first..first + counts.len();
            for (((&i, &label), &d1), &d2) in rows.iter().zip(labels).zip(nearest).zip(second) {
                if !clusters.contains(&label) {
                    continue;
                }
                let (j, x) = (label - first, observations.row(i));
                Zip::from(sums.row_mut(j))
                    .and(&x)
                    .for_each(|s, &v| *s += v.to_f64().unwrap());
                counts[j] += 1;
                let centroid = centroids.row(j);
                let p = Zip::from(&x)
                    .and(&centroid)
                    .and(axes.row(j))
                    .fold(F::zero(), |p, &x, &c, &a| p + (x - c) * a);
                Zip::from(axis_sums.row_mut(j))
                    .and(&x)
                    .and(&centroid)
                    .for_each(|s, &x, &c| *s += p * (x - c));
                let margin = d2 - d1;
                if margin.is_finite() {
                    cost[j] += margin;
                }
            }
        };
        let (k, d) = self.centroids.dim();
        // Small batches are added in one pass: threads would cost more than they save.
        if rows.len().saturating_mul(d * 32) < PARALLEL_WORK {
            add(
                0,
                self.batch_sums.view_mut(),
                self.batch_counts.view_mut(),
                removal.batch_cost.view_mut(),
                removal.batch_axis_sums.view_mut(),
                self.centroids.view(),
                removal.axes.view(),
            );
            return;
        }
        // Each range of clusters scans the whole batch, so the sums do not depend on the
        // number of threads.
        let per = k.div_ceil(32);
        self.batch_sums
            .axis_chunks_iter_mut(Axis(0), per)
            .into_par_iter()
            .zip(self.batch_counts.axis_chunks_iter_mut(Axis(0), per))
            .zip(removal.batch_cost.axis_chunks_iter_mut(Axis(0), per))
            .zip(removal.batch_axis_sums.axis_chunks_iter_mut(Axis(0), per))
            .zip(self.centroids.axis_chunks_iter(Axis(0), per))
            .zip(removal.axes.axis_chunks_iter(Axis(0), per))
            .enumerate()
            .for_each(
                |(r, (((((sums, counts), cost), axis_sums), centroids), axes))| {
                    add(r * per, sums, counts, cost, axis_sums, centroids, axes)
                },
            );
    }

    /// Move the centroids towards the batch means, with EMA step `alpha`.
    fn update(&mut self, alpha: f64) {
        let replace = alpha == 1.;
        let (alpha_f64, decay_f64) = (alpha, 1. - alpha);
        let (alpha, decay) = (F::cast(alpha_f64), F::cast(decay_f64));
        if let Some(removal) = &mut self.removal {
            Zip::from(&mut removal.cost)
                .and(&removal.batch_cost)
                .for_each(|r, &b| *r = decay * *r + alpha * b);
            let mut scale = removal.axis_scale * decay_f64;
            // `scale` is finite and non-negative: it only shrinks from 1.
            if scale <= 2f64.powi(-32) {
                removal.axis_sums *= F::cast(scale);
                scale = 1.;
            }
            removal.axis_scale = scale;
            let weight = F::cast(alpha_f64 / scale);
            Zip::from(removal.axis_sums.rows_mut())
                .and(removal.axes.rows_mut())
                .and(removal.batch_axis_sums.rows())
                .and(&self.batch_counts)
                .for_each(|mut u, mut axis, b, &count| {
                    if count > 0 {
                        u.scaled_add(weight, &b);
                        let norm = norm_f64(u.view());
                        if norm > 0. {
                            Zip::from(&mut axis)
                                .and(&u)
                                .for_each(|a, &u| *a = F::cast(u.to_f64().unwrap() / norm));
                        }
                    }
                });
        }
        if let Some((sums, counts)) = &mut self.pass_sums {
            *sums += &self.batch_sums;
            *counts += &self.batch_counts;
        }
        if !replace {
            self.usage *= decay;
        }
        Zip::from(self.centroids.rows_mut())
            .and(&mut self.usage)
            .and(self.batch_sums.rows())
            .and(&self.batch_counts)
            .for_each(|mut centroid, usage, sum, &count| {
                if count == 0 {
                    return;
                }
                let n = count as f64;
                let count = F::cast(count);
                let retained = if replace { F::zero() } else { *usage };
                let mass = retained + alpha * count;
                let weight = alpha * count / mass;
                if weight == F::one() {
                    Zip::from(&mut centroid)
                        .and(&sum)
                        .for_each(|c, &s| *c = F::cast(s / n));
                } else {
                    Zip::from(&mut centroid).and(&sum).for_each(|c, &s| {
                        *c = F::cast(
                            c.to_f64().unwrap()
                                + weight.to_f64().unwrap() * (s / n - c.to_f64().unwrap()),
                        )
                    });
                }
                *usage = mass;
            });
    }

    /// Move the centroids that cost little to remove to split the clusters with the longest
    /// axes, as long as the split gain exceeds the removal cost.
    fn revive(&mut self) {
        let Some(removal) = &mut self.removal else {
            return;
        };
        let usage = &mut self.usage;
        let k = self.centroids.nrows();
        let cost = removal.cost.mapv(|r| r.to_f64().unwrap());
        let mut sorted = cost.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = if k % 2 == 1 {
            sorted[k / 2]
        } else {
            (sorted[k / 2 - 1] + sorted[k / 2]) / 2.
        };
        let mut candidates: Vec<usize> = (0..k)
            .filter(|&j| cost[j] <= 0. || cost[j] < REMOVAL_THRESHOLD * median)
            .collect();
        if candidates.is_empty() {
            return;
        }
        candidates.sort_by(|&a, &b| cost[a].total_cmp(&cost[b]));
        let mut is_candidate = vec![false; k];
        candidates.iter().for_each(|&j| is_candidate[j] = true);
        let axis_norm: Vec<f64> = removal
            .axis_sums
            .rows()
            .into_iter()
            .map(|u| removal.axis_scale * norm_f64(u))
            .collect();
        // Donors are ranked, and split gains computed, at the precision of the data.
        let rounded_norm: Vec<F> = axis_norm.iter().map(|&n| F::cast(n)).collect();
        let mut donors: Vec<usize> = (0..k)
            .filter(|&j| usage[j] > F::zero() && !is_candidate[j])
            .collect();
        donors.sort_by(|&a, &b| {
            let norm = |j: usize| rounded_norm[j].to_f64().unwrap();
            norm(b).total_cmp(&norm(a))
        });

        for (&source, &target) in donors.iter().zip(&candidates) {
            let gain = 2. / PI * rounded_norm[source].to_f64().unwrap();
            if !(cost[target] <= 0. || gain > cost[target]) {
                break;
            }
            // The donor and the moved centroid go to the half-means of a gaussian along the
            // donor's axis, c -/+ s u with s = sqrt(2 |U| / (pi N)).
            let mass = usage[source].to_f64().unwrap();
            let norm = axis_norm[source];
            let spread = if norm > 0. && mass > 0. && norm.is_finite() && mass.is_finite() {
                (2. * norm / mass / PI).sqrt()
            } else {
                0.
            };
            let mut collapsed = true;
            for j in 0..self.centroids.ncols() {
                let c = self.centroids[(source, j)].to_f64().unwrap();
                let offset = spread * removal.axes[(source, j)].to_f64().unwrap();
                let (donor, child) = (F::cast(c - offset), F::cast(c + offset));
                collapsed &= donor == child;
                self.centroids[(source, j)] = donor;
                self.centroids[(target, j)] = child;
            }
            if collapsed && self.centroids.ncols() > 0 {
                let c = &mut self.centroids[(target, 0)];
                *c = next_after(*c);
            }
            // Both halves share the donor's mass and statistics.
            let two = F::cast(2);
            usage[source] /= two;
            usage[target] = usage[source];
            removal.cost[source] /= two;
            removal.cost[target] = removal.cost[source];
            for array in [&mut removal.axis_sums, &mut removal.axes] {
                let (from, mut to) = array.multi_slice_mut((s![source, ..], s![target, ..]));
                to.assign(&from);
            }
            removal.axis_sums.row_mut(source).mapv_inplace(|u| u / two);
            removal.axis_sums.row_mut(target).mapv_inplace(|u| u / two);
            // Neither centroid keeps the observations it was assigned before the split.
            if let Some((sums, counts)) = &mut self.pass_sums {
                for j in [source, target] {
                    sums.row_mut(j).fill(0.);
                    counts[j] = 0;
                }
            }
        }
    }
}

/// The next representable value above `value` (below it if that is infinite), to separate two
/// otherwise identical centroids. `linfa::Float` is either `f32` or `f64`.
fn next_after<F: Float>(value: F) -> F {
    if std::mem::size_of::<F>() == std::mem::size_of::<f32>() {
        let v = value.to_f32().unwrap();
        let up = v.next_up();
        F::cast(if up.is_finite() { up } else { v.next_down() })
    } else {
        let v = value.to_f64().unwrap();
        let up = v.next_up();
        F::cast(if up.is_finite() { up } else { v.next_down() })
    }
}

/// Euclidean norm, accumulated in `f64`.
fn norm_f64<F: Float>(v: ArrayView1<F>) -> f64 {
    v.iter()
        .map(|&x| x.to_f64().unwrap().powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Rows assigned together to the final centroids, bounding the memory of that assignment.
const FINAL_ASSIGNMENT_CHUNK: usize = 1 << 16;

/// Most rows assigned together, bounding the temporary distance matrix of each thread. Smaller
/// batches are split in at least 32 parts of at least 16 rows, to keep the threads busy.
const ASSIGNMENT_CHUNK: usize = 256;
/// Below this number of multiply-adds, a batch is assigned in one piece: splitting it between
/// threads costs more than it saves.
const PARALLEL_WORK: usize = 1 << 20;

/// Resolve ambiguous or overflowing scores using the original coordinates.
fn direct_assignment<F: Float>(x: ArrayView1<F>, centroids: &Array2<F>) -> (usize, F, F) {
    let (mut label, mut first, mut second) = (0, f64::INFINITY, f64::INFINITY);
    for (j, c) in centroids.rows().into_iter().enumerate() {
        let norm = x.iter().zip(c).fold(0.0_f64, |norm, (&x, &c)| {
            norm.hypot(x.to_f64().unwrap() - c.to_f64().unwrap())
        });
        if norm < first {
            second = first;
            first = norm;
            label = j;
        } else if norm < second {
            second = norm;
        }
    }
    (label, F::cast(first * first), F::cast(second * second))
}

/// Assign the observations `rows` to their closest centroid: write its index, the squared
/// distance to it and the squared distance to the second closest centroid (infinite with a
/// single centroid). Ties go to the lowest index.
///
/// Squared distances are computed as `|x|^2 - 2 x.c + |c|^2` with a matrix product, after
/// subtracting `mean` from the observations and the centroids to limit cancellation, and
/// clamped at zero.
fn assign<F: Float>(
    observations: &ArrayView2<F>,
    rows: &[usize],
    mean: &ArrayView1<F>,
    centroids: &Array2<F>,
    labels: &mut [usize],
    nearest: &mut [F],
    second: &mut [F],
) {
    let centered = centroids - &mean.broadcast(centroids.dim()).unwrap();
    // The closest centroid minimises |c|^2 / 2 - x.c.
    let half_norms: Vec<F> = centered
        .rows()
        .into_iter()
        .map(|c| c.dot(&c) / F::cast(2))
        .collect();
    // A dot product and the subtraction of the scores lose precision at the
    // scale of the squared norms, even when both resulting scores are finite.
    let max_half_norm = half_norms.iter().copied().fold(F::zero(), F::max);
    let roundoff = F::epsilon() * F::cast(8. * (centroids.ncols() as f64 + 1.));
    let finite_centroids = half_norms.iter().all(|norm| norm.is_finite());
    let two = F::cast(2);
    let assign_chunk =
        |rows: &[usize], labels: &mut [usize], nearest: &mut [F], second: &mut [F]| {
            let mut x = observations.select(Axis(0), rows);
            x -= mean;
            let dots = x.dot(&centered.t());
            for (i, (x, dots)) in x.rows().into_iter().zip(dots.rows()).enumerate() {
                let (mut label, mut s1, mut s2) = (0, F::infinity(), F::infinity());
                for (j, (&dot, &half_norm)) in dots.iter().zip(&half_norms).enumerate() {
                    let score = half_norm - dot;
                    if score < s1 {
                        s2 = s1;
                        s1 = score;
                        label = j;
                    } else if score < s2 {
                        s2 = score;
                    }
                }
                let x_norm = x.dot(&x);
                let d1 = x_norm + two * s1;
                let d2 = x_norm + two * s2;
                if finite_centroids
                    && d1.is_finite()
                    && (centroids.nrows() == 1
                        || (d2.is_finite() && s2 - s1 > roundoff * (x_norm + max_half_norm)))
                {
                    labels[i] = label;
                    nearest[i] = d1.max(F::zero());
                    second[i] = d2.max(F::zero());
                } else {
                    (labels[i], nearest[i], second[i]) =
                        direct_assignment(observations.row(rows[i]), centroids);
                }
            }
        };
    if rows.len().saturating_mul(centroids.len()) < PARALLEL_WORK {
        assign_chunk(rows, labels, nearest, second);
        return;
    }
    let chunk = (rows.len() / 32).clamp(16, ASSIGNMENT_CHUNK);
    ArrayView1::from(rows)
        .axis_chunks_iter(Axis(0), chunk)
        .into_par_iter()
        .zip(ArrayViewMut1::from(labels).axis_chunks_iter_mut(Axis(0), chunk))
        .zip(ArrayViewMut1::from(nearest).axis_chunks_iter_mut(Axis(0), chunk))
        .zip(ArrayViewMut1::from(second).axis_chunks_iter_mut(Axis(0), chunk))
        .for_each(|(((rows, mut labels), mut nearest), mut second)| {
            assign_chunk(
                rows.as_slice().unwrap(),
                labels.as_slice_mut().unwrap(),
                nearest.as_slice_mut().unwrap(),
                second.as_slice_mut().unwrap(),
            )
        });
}

/// Run e-means from `centroids` with initial cluster axes `axes`. `shuffle` sets the order of
/// the observations at the start of each pass. Returns the final centroids.
pub(crate) fn train<F: Float>(
    observations: ArrayView2<F>,
    mean: ArrayView1<F>,
    recipe: &Recipe,
    centroids: Array2<F>,
    axes: Array2<F>,
    mut shuffle: impl FnMut(&mut [usize]),
) -> Array2<F> {
    let mut state = State::new(centroids, axes);
    let epochs = recipe.epoch_rows(observations.nrows());
    let n_epochs = epochs.len();
    let batch_size = recipe.batch_size;
    let mut order: Vec<usize> = (0..observations.nrows()).collect();
    let mut labels = vec![0; batch_size];
    let mut nearest = vec![F::zero(); batch_size];
    let mut second = vec![F::zero(); batch_size];
    let mut step = 0;

    for (epoch, rows) in epochs.enumerate() {
        shuffle(&mut order);
        if epoch == n_epochs - 1 {
            let (k, d) = state.centroids.dim();
            state.pass_sums = Some((Array2::zeros((k, d)), Array1::zeros(k)));
        }
        for batch in order[..rows].chunks(batch_size) {
            let len = batch.len();
            assign(
                &observations,
                batch,
                &mean,
                &state.centroids,
                &mut labels[..len],
                &mut nearest[..len],
                &mut second[..len],
            );
            state.accumulate(
                &observations,
                batch,
                &labels[..len],
                &nearest[..len],
                &second[..len],
            );
            state.update(recipe.alpha(step));
            if (step + 1) % CHECK_UNUSED_EVERY == 0 {
                state.revive();
            }
            step += 1;
        }
    }

    let State {
        mut centroids,
        pass_sums,
        ..
    } = state;
    if let Some((sums, counts)) = pass_sums {
        Zip::from(centroids.rows_mut())
            .and(sums.rows())
            .and(&counts)
            .for_each(|mut centroid, sum, &count| {
                if count > 0 {
                    let n = count as f64;
                    Zip::from(&mut centroid)
                        .and(&sum)
                        .for_each(|c, &s| *c = F::cast(s / n));
                }
            });
    }
    centroids
}

/// Random unit vectors, one per cluster.
fn random_axes<F: Float>(n_clusters: usize, n_features: usize, rng: &mut impl Rng) -> Array2<F> {
    let mut axes = Array2::from_shape_simple_fn((n_clusters, n_features), || {
        F::cast(rng.sample::<f64, _>(StandardNormal))
    });
    for mut axis in axes.rows_mut() {
        let norm = axis.dot(&axis).sqrt();
        if norm > F::zero() {
            axis /= norm;
        }
    }
    axes
}

impl<F: Float, R: Rng + Clone, DA: Data<Elem = F>, T> Fit<ArrayBase<DA, Ix2>, T, EMeansError>
    for EMeansValidParams<F, R>
{
    type Object = KMeans<F, L2Dist>;

    /// Given an input matrix `observations`, with shape `(n_observations, n_features)`,
    /// `fit` identifies `n_clusters` centroids based on the training data distribution.
    fn fit(
        &self,
        dataset: &DatasetBase<ArrayBase<DA, Ix2>, T>,
    ) -> Result<Self::Object, EMeansError> {
        let observations = dataset.records().view();
        let (n_samples, n_features) = observations.dim();
        let n_clusters = self.n_clusters();
        if n_samples < n_clusters {
            return Err(EMeansError::NotEnoughSamples {
                n_samples,
                n_clusters,
            });
        }
        if n_features == 0 {
            return Err(EMeansError::NoFeatures);
        }
        if let KMeansInit::Precomputed(centroids) = self.init_method() {
            if centroids.ncols() != n_features {
                return Err(EMeansError::PrecomputedFeatures {
                    expected: n_features,
                    found: centroids.ncols(),
                });
            }
            if !centroids.iter().all(|x| x.is_finite()) {
                return Err(EMeansError::NonFinite);
            }
        }
        let recipe = Recipe::new(
            n_samples,
            n_clusters,
            n_features,
            self.n_epochs().to_f64().unwrap(),
            self.batch_size(),
            self.alpha0().map(|a| a.to_f64().unwrap()),
        )?;

        // The mean, accumulated in f64, centres the distance computations.
        let mut mean = Array1::zeros(n_features);
        for (m, column) in mean.iter_mut().zip(observations.columns()) {
            let mut sum = 0f64;
            for &x in column {
                if !x.is_finite() {
                    return Err(EMeansError::NonFinite);
                }
                sum += x.to_f64().unwrap();
            }
            *m = F::cast(sum / n_samples as f64);
        }

        let mut rng = self.rng().clone();
        let centroids = self
            .init_method()
            .run(&L2Dist, n_clusters, observations, &mut rng);
        let axes = random_axes(n_clusters, n_features, &mut rng);
        let centroids = train(
            observations,
            mean.view(),
            &recipe,
            centroids,
            axes,
            |order| order.shuffle(&mut rng),
        );

        // Assign every observation to the final centroids, then recompute the distance to the
        // assigned centroid directly, without cancellation.
        let mut cluster_count = Array1::<usize>::zeros(n_clusters);
        let mut inertia = 0f64;
        let chunk = FINAL_ASSIGNMENT_CHUNK.min(n_samples);
        let mut distances = vec![0f64; chunk];
        let (mut labels, mut nearest, mut second) = (
            vec![0; chunk],
            vec![F::zero(); chunk],
            vec![F::zero(); chunk],
        );
        let mut rows = Vec::with_capacity(chunk);
        for start in (0..n_samples).step_by(chunk) {
            rows.clear();
            rows.extend(start..(start + chunk).min(n_samples));
            let len = rows.len();
            let (labels, nearest) = (&mut labels[..len], &mut nearest[..len]);
            assign(
                &observations,
                &rows,
                &mean.view(),
                &centroids,
                labels,
                nearest,
                &mut second[..len],
            );
            Zip::from(observations.slice(s![start..start + len, ..]).rows())
                .and(ArrayViewMut1::from(&mut distances[..len]))
                .and(ArrayView1::from(&*labels))
                .par_for_each(|x, dist, &c| {
                    *dist = x
                        .iter()
                        .zip(centroids.row(c))
                        .map(|(&v, &center)| {
                            (v.to_f64().unwrap() - center.to_f64().unwrap()).powi(2)
                        })
                        .sum();
                });
            for (&c, &dist) in labels.iter().zip(&distances[..len]) {
                cluster_count[c] += 1;
                inertia += dist;
            }
        }
        let inertia = F::cast(inertia / n_samples as f64);
        Ok(KMeans::from_parts(
            centroids,
            cluster_count.mapv(F::cast),
            inertia,
            L2Dist,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EMeansParamsError, KMeansInit};
    use approx::assert_abs_diff_eq;
    use linfa_datasets::generate;
    use linfa_nn::distance::Distance;
    use ndarray::{array, concatenate, Array, Axis};
    use ndarray_rand::rand_distr::Uniform;
    use ndarray_rand::RandomExt;

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<EMeans>();
        has_autotraits::<EMeansError>();
    }

    /// Batch sizes, initial steps and passes of the reference implementation's recipe.
    #[test]
    fn recipe_matches_reference() {
        // n, k, d, n_epochs, batch_size, alpha0, then the expected batch size, initial step and
        // rows of each pass.
        type Case = (usize, usize, usize, f64, Option<usize>, Option<f64>);
        #[rustfmt::skip]
        let cases: [(Case, usize, f64, &[usize]); 10] = [
            ((1_000_000, 1024, 128, 5., None, None), 65536, 1.0, &[1_000_000; 5]),
            ((100_000, 256, 16, 5., None, None), 1024, 0.22500194991130204, &[100_000; 5]),
            ((100_000, 256, 17, 5., None, None), 8192, 1.0, &[100_000; 5]),
            ((1000, 8, 2, 5., None, None), 8, 0.10574867023980519, &[1000; 5]),
            ((50, 50, 5, 3., None, None), 1, 0.01992036742053552, &[50; 3]),
            ((10_000_000, 65536, 768, 2.5, None, None), 524288, 0.6264222628134825, &[10_000_000, 5_000_000, 10_000_000]),
            ((20000, 64, 32, 5., None, None), 2048, 1.0, &[20000; 5]),
            ((3001, 30, 24, 5., Some(333), Some(0.3)), 333, 0.3, &[3001; 5]),
            ((500, 4, 3, 1., Some(10_000), None), 500, 1.0, &[500]),
            ((7, 3, 2, 0.1, None, None), 1, 0.3587217771159707, &[1]),
        ];
        for ((n, k, d, t, batch, alpha0), expected_batch, expected_alpha0, rows) in cases {
            let recipe = Recipe::new(n, k, d, t, batch, alpha0).unwrap();
            assert_eq!(recipe.batch_size, expected_batch);
            assert_abs_diff_eq!(recipe.alpha0, expected_alpha0, epsilon = 1e-12);
            assert_eq!(recipe.epoch_rows(n).collect::<Vec<_>>(), rows);
            let steps: usize = rows.iter().map(|r| r.div_ceil(expected_batch)).sum();
            assert_eq!(recipe.total_steps, steps);
        }
    }

    #[test]
    fn epoch_rows_and_rounding() {
        let epoch_rows = |n, t| {
            Recipe::new(n, 1, 1, t, None, None)
                .unwrap()
                .epoch_rows(n)
                .collect::<Vec<_>>()
        };
        assert_eq!(epoch_rows(10, 2.5), [10, 5, 10]);
        // Half rows round to even, as in the reference implementation.
        assert_eq!(epoch_rows(10, 0.25), [2]);
        assert_eq!(epoch_rows(10, 0.35), [4]);
        assert_eq!(epoch_rows(10, 3.), [10, 10, 10]);
        assert_eq!(epoch_rows(10, 1.01), [10]);
        assert_eq!(round_power_of_two(0.3), 1);
        assert_eq!(round_power_of_two(5.), 4);
        assert_eq!(round_power_of_two(6.), 8);
        assert_eq!(round_power_of_two(1023.), 1024);
    }

    #[test]
    fn cosine_schedule() {
        let recipe = Recipe {
            batch_size: 1,
            alpha0: 0.5,
            full_epochs: 1,
            partial_rows: 0,
            total_steps: 10,
        };
        assert_abs_diff_eq!(recipe.alpha(0), 0.5);
        assert_abs_diff_eq!(recipe.alpha(5), 0.275, epsilon = 1e-15);
        assert_abs_diff_eq!(recipe.alpha(10), 0.05, epsilon = 1e-15);
        assert_abs_diff_eq!(recipe.alpha(20), 0.05, epsilon = 1e-15);
    }

    /// N' = (1 - a) N + a n and c' = c + (a n / N') (s / n - c); empty clusters keep their
    /// position and only lose mass.
    #[test]
    fn ema_update() {
        let centroids = array![[0., 0.], [10., 10.], [5., 5.]];
        let mut state = State::new(centroids, Array2::zeros((3, 2)));
        state.usage = array![2., 1., 4.];
        let x = array![[1., 2.], [3., 2.], [9., 9.]];
        state.accumulate(&x.view(), &[0, 1, 2], &[0, 0, 1], &[0.; 3], &[0.; 3]);
        assert_eq!(state.batch_counts, array![2, 1, 0]);
        state.update(0.25);
        let mass0 = 0.75 * 2. + 0.25 * 2.;
        let mass1 = 0.75 * 1. + 0.25 * 1.;
        assert_abs_diff_eq!(
            state.usage,
            array![mass0, mass1, 0.75 * 4.],
            epsilon = 1e-12
        );
        let w0 = 0.25 * 2. / mass0;
        let w1 = 0.25 * 1. / mass1;
        let expected = array![
            [w0 * 2., w0 * 2.],
            [10. + w1 * (9. - 10.), 10. + w1 * (9. - 10.)],
            [5., 5.]
        ];
        assert_abs_diff_eq!(state.centroids, expected, epsilon = 1e-12);

        // A step of one replaces the occupied centroids by the batch means.
        state.accumulate(&x.view(), &[0, 1], &[2, 2], &[0.; 2], &[0.; 2]);
        state.update(1.);
        assert_abs_diff_eq!(state.centroids.row(2), array![2., 2.], epsilon = 1e-12);
        assert_abs_diff_eq!(state.usage[2], 2., epsilon = 1e-12);
    }

    /// Two centroids on top of each other cost nothing to remove: one of them moves to split
    /// the cluster with the longest axis, at its half-means c -/+ sqrt(2 |U| / (pi N)) u.
    #[test]
    fn revival_splits_longest_cluster() {
        let centroids = array![[0., 0.], [0., 0.], [10., 0.]];
        let mut state = State::new(centroids, array![[1., 0.], [1., 0.], [1., 0.]]);
        // Observations spread along the first axis around the third centroid.
        let x = array![[8., 0.], [12., 0.], [0., 0.1], [0., -0.1]];
        let labels = [2, 2, 0, 0];
        let mut nearest = [0.; 4];
        let mut second = [0.; 4];
        for (i, row) in x.rows().into_iter().enumerate() {
            (_, nearest[i], second[i]) = two_nearest(&state.centroids, row);
        }
        state.accumulate(&x.view(), &[0, 1, 2, 3], &labels, &nearest, &second);
        state.update(0.5);
        let removal = state.removal.as_ref().unwrap();
        // The centroids 0 and 1 are at the same position: removing 0 costs nothing.
        assert_eq!(removal.cost[0], 0.);
        let axis = removal.axis_scale * norm_f64(removal.axis_sums.row(2));
        assert_abs_diff_eq!(axis, 0.5 * 8., epsilon = 1e-12);
        let (mass, c) = (state.usage[2], state.centroids[(2, 0)]);
        state.pass_sums = Some((array![[2., 4.], [6., 8.], [10., 12.]], array![2, 2, 2]));
        state.revive();
        let (sums, counts) = state.pass_sums.as_ref().unwrap();
        assert_eq!(sums, &array![[0., 0.], [6., 8.], [0., 0.]]);
        assert_eq!(counts, &array![0, 2, 0]);
        let spread = (2. * axis / mass / PI).sqrt();
        let mut moved = [state.centroids[(2, 0)], state.centroids[(0, 0)]];
        moved.sort_by(f64::total_cmp);
        assert_abs_diff_eq!(moved[0], c - spread, epsilon = 1e-12);
        assert_abs_diff_eq!(moved[1], c + spread, epsilon = 1e-12);
        assert_abs_diff_eq!(state.usage[0], mass / 2.);
        assert_abs_diff_eq!(state.usage[2], mass / 2.);
    }

    #[test]
    fn next_after_moves_one_ulp() {
        assert_eq!(next_after(1f32), 1f32.next_up());
        assert_eq!(next_after(-1f64), (-1f64).next_up());
        assert_eq!(next_after(0f32), f32::from_bits(1));
        assert_eq!(next_after(f64::MAX), f64::MAX.next_down());
    }

    /// Direct computation of `assign` for one observation.
    /// Index and squared distance of the closest centroid, and squared distance of the second
    /// closest one (infinite with a single centroid). Ties go to the lowest index.
    fn two_nearest<F: Float>(centroids: &Array2<F>, observation: ArrayView1<F>) -> (usize, F, F) {
        let (mut label, mut nearest, mut second) = (0, F::infinity(), F::infinity());
        for (j, centroid) in centroids.rows().into_iter().enumerate() {
            let d = L2Dist.rdistance(observation, centroid);
            if d < nearest {
                second = nearest;
                nearest = d;
                label = j;
            } else if d < second {
                second = d;
            }
        }
        (label, nearest, second)
    }

    fn blobs(rng: &mut Xoshiro256Plus) -> (Array2<f64>, Array2<f64>) {
        let centers = array![[0., 0.], [10., 0.], [0., 10.], [10., 10.], [-10., 5.]];
        (generate::blobs(400, &centers, rng), centers)
    }

    #[test]
    fn finds_blobs() {
        let mut rng = Xoshiro256Plus::seed_from_u64(42);
        let (x, centers) = blobs(&mut rng);
        let model = EMeans::params_with_rng(5, rng.clone())
            .fit(&DatasetBase::from(x.clone()))
            .unwrap();
        for center in centers.rows() {
            let closest = model.predict(&center.insert_axis(Axis(0)))[0];
            assert_abs_diff_eq!(model.centroids().row(closest), center, epsilon = 0.2);
        }
        assert_eq!(model.cluster_count().sum(), 2000.);
        // The inertia is the mean squared distance to the final centroids.
        let inertia = model.transform(&x).mean().unwrap();
        assert_abs_diff_eq!(model.inertia(), inertia, epsilon = 1e-12);
        let lloyd = KMeans::params_with_rng(5, rng)
            .fit(&DatasetBase::from(x))
            .unwrap();
        assert!(model.inertia() <= lloyd.inertia() * 1.001);
    }

    #[test]
    fn reproducible() {
        let mut rng = Xoshiro256Plus::seed_from_u64(7);
        let x: Array2<f32> = Array::random_using((3000, 8), Uniform::new(-1., 1.), &mut rng);
        let dataset = DatasetBase::from(x);
        let fit = |seed| {
            EMeans::params_with_rng(32, Xoshiro256Plus::seed_from_u64(seed))
                .n_epochs(2.5)
                .fit(&dataset)
                .unwrap()
        };
        assert_eq!(fit(1).centroids(), fit(1).centroids());
        assert_ne!(fit(1).centroids(), fit(2).centroids());
    }

    #[test]
    fn f32_and_f64_agree() {
        let mut rng = Xoshiro256Plus::seed_from_u64(3);
        let (x, _) = blobs(&mut rng);
        let m64 = EMeans::params_with_rng(5, rng.clone())
            .batch_size(64)
            .fit(&DatasetBase::from(x.clone()))
            .unwrap();
        let m32 = EMeans::params_with_rng(5, rng)
            .batch_size(64)
            .fit(&DatasetBase::from(x.mapv(|v| v as f32)))
            .unwrap();
        assert_abs_diff_eq!(
            m32.centroids().mapv(f64::from),
            m64.centroids(),
            epsilon = 1e-3
        );
        assert_abs_diff_eq!(m32.inertia() as f64, m64.inertia(), epsilon = 1e-4);
    }

    #[test]
    fn non_contiguous_records() {
        let mut rng = Xoshiro256Plus::seed_from_u64(5);
        let (x, _) = blobs(&mut rng);
        let fortran = x.t().as_standard_layout().into_owned().reversed_axes();
        let padded = concatenate![Axis(1), x, Array2::zeros((x.nrows(), 3))];
        let strided = padded.slice(s![.., ..2]);
        let fit = |records: ArrayView2<f64>| {
            EMeans::params_with_rng(5, rng.clone())
                .fit(&DatasetBase::from(records))
                .unwrap()
        };
        let expected = fit(x.view());
        assert_eq!(fit(fortran.view()).centroids(), expected.centroids());
        assert_eq!(fit(strided).centroids(), expected.centroids());
    }

    #[test]
    fn invalid_data() {
        let fit = |x: Array2<f64>, k| EMeans::params(k).fit(&DatasetBase::from(x));
        assert!(matches!(
            fit(Array2::zeros((0, 3)), 1),
            Err(EMeansError::NotEnoughSamples {
                n_samples: 0,
                n_clusters: 1
            })
        ));
        assert!(matches!(
            fit(Array2::zeros((3, 2)), 4),
            Err(EMeansError::NotEnoughSamples { .. })
        ));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut x = Array2::zeros((10, 2));
            x[(4, 1)] = bad;
            assert!(matches!(fit(x, 2), Err(EMeansError::NonFinite)));
        }
        assert!(matches!(
            fit(Array2::zeros((10, 0)), 3),
            Err(EMeansError::NoFeatures)
        ));
        let init = KMeansInit::Precomputed(Array2::zeros((2, 3)));
        let res = EMeans::params(2)
            .init_method(init)
            .fit(&DatasetBase::from(Array2::<f64>::zeros((10, 2))));
        assert!(matches!(
            res,
            Err(EMeansError::PrecomputedFeatures {
                expected: 2,
                found: 3
            })
        ));
        let init = KMeansInit::Precomputed(array![[0., f64::NAN], [0., 0.]]);
        let res = EMeans::params(2)
            .init_method(init)
            .fit(&DatasetBase::from(Array2::<f64>::zeros((10, 2))));
        assert!(matches!(res, Err(EMeansError::NonFinite)));
        let res = EMeans::params(2)
            .n_epochs(0.)
            .fit(&DatasetBase::from(Array2::<f64>::zeros((10, 2))));
        assert!(matches!(
            res,
            Err(EMeansError::InvalidParams(EMeansParamsError::NEpochs))
        ));
    }

    #[test]
    fn degenerate_data() {
        let fit = |x: Array2<f64>, k: usize| EMeans::params(k).fit(&DatasetBase::from(x)).unwrap();
        // A single observation and a single cluster.
        let model = fit(array![[1., 2.]], 1);
        assert_eq!(model.centroids(), array![[1., 2.]]);
        assert_eq!(model.inertia(), 0.);
        // As many clusters as observations: every observation is its own cluster.
        let x = array![[0., 0.], [1., 0.], [0., 5.], [3., 3.]];
        let model = fit(x.clone(), 4);
        assert_eq!(model.inertia(), 0.);
        assert_eq!(model.cluster_count(), array![1., 1., 1., 1.]);
        // Identical observations.
        let model = fit(Array2::from_elem((100, 3), 2.5), 4);
        assert!(model.centroids().iter().all(|&c| c == 2.5));
        assert_eq!(model.inertia(), 0.);
        // Many duplicates of a few observations, with more clusters than distinct values. Like
        // the reference implementation, e-means does not always give each distinct observation
        // its own centroid on such a tiny dataset.
        let x = concatenate![Axis(0), x, x, x, x, x];
        let model = fit(x, 8);
        assert!(model.inertia() <= 2.);
        assert_eq!(model.cluster_count().sum(), 20.);
        // Extreme scales stay finite.
        let mut rng = Xoshiro256Plus::seed_from_u64(9);
        let x = Array::random_using((500, 4), Uniform::new(-1., 1.), &mut rng);
        for scale in [1e-150, 1e150] {
            let model = fit(&x * scale, 8);
            assert!(model.centroids().iter().all(|c| c.is_finite()));
            assert!(model.inertia().is_finite());
        }
    }

    #[test]
    fn parallel_fit_matches_known_clusters() {
        let (k, d) = (33, 16);
        let n = 64 * k + 1;
        let centers = Array2::from_shape_fn(
            (k, d),
            |(j, col)| {
                if col == 0 {
                    (8 * j) as f64
                } else {
                    0.
                }
            },
        );
        // Both parallel paths have a short final chunk. Each cluster has
        // 32 pairs at offsets +/-1; the final row is exactly at the last center.
        let mut x = Array2::zeros((n, d));
        for i in 0..n - 1 {
            let offset = if (i / k) % 2 == 0 { -1. } else { 1. };
            x[(i, 0)] = centers[(i % k, 0)] + offset;
        }
        x[(n - 1, 0)] = centers[(k - 1, 0)];
        let mut init = centers.clone();
        init.column_mut(0).mapv_inplace(|v| v + 2.);
        let model = EMeans::params(k)
            .init_method(KMeansInit::Precomputed(init))
            .batch_size(n)
            .n_epochs(1.)
            .fit(&DatasetBase::from(x))
            .unwrap();

        let mut counts = Array1::from_elem(k, 64.);
        counts[k - 1] = 65.;
        assert_eq!(model.centroids(), &centers);
        assert_eq!(model.cluster_count(), &counts);
        assert_abs_diff_eq!(model.inertia(), (n - 1) as f64 / n as f64, epsilon = 1e-14);
    }

    #[test]
    fn widely_separated_exact_matches_agree_with_prediction() {
        let x = array![[0f32], [1.], [10_000_000.]];
        let model = EMeans::params(3)
            .init_method(KMeansInit::Precomputed(x.clone()))
            .n_epochs(1.)
            .batch_size(3)
            .fit(&DatasetBase::from(x.clone()))
            .unwrap();
        assert_eq!(model.centroids(), &x);
        assert_eq!(model.predict(&x), array![0, 1, 2]);
        assert_eq!(model.cluster_count(), &array![1., 1., 1.]);
        assert_eq!(model.inertia(), 0.);
    }

    #[test]
    fn repeated_f32_values_preserve_the_mean() {
        for (value, rows) in [(1_000_000.25f32, 4096), (f32::MAX, 2)] {
            let x = Array2::from_elem((rows, 1), value);
            let m = EMeans::params(1)
                .n_epochs(1.)
                .batch_size(rows)
                .fit(&DatasetBase::from(x))
                .unwrap();
            assert_eq!(m.centroids()[[0, 0]], value);
            assert_eq!(m.inertia(), 0.);
        }
    }

    #[test]
    fn f32_mean_inertia_can_fit_when_the_sum_overflows() {
        let a = 2f32.powi(63);
        let x = array![[-a], [a], [-a], [a]];
        let m = EMeans::params(1)
            .n_epochs(1.)
            .batch_size(4)
            .fit(&DatasetBase::from(x))
            .unwrap();
        assert_eq!(m.centroids()[[0, 0]], 0.);
        assert_eq!(m.inertia(), a * a);
    }

    #[test]
    fn fractional_epoch_visits_at_least_one_row() {
        let x = array![[1f64], [1.]];
        let m = EMeans::params(1)
            .init_method(KMeansInit::Precomputed(array![[100.]]))
            .n_epochs(0.1)
            .fit(&DatasetBase::from(x))
            .unwrap();
        assert_eq!(m.centroids()[[0, 0]], 1.);
    }

    #[test]
    fn unrepresentable_schedule_returns_an_error() {
        let x = DatasetBase::from(array![[0f64], [2.]]);
        for epochs in [f64::MAX, (usize::MAX / 2 + 1) as f64] {
            assert!(matches!(
                EMeans::params(1).n_epochs(epochs).batch_size(1).fit(&x),
                Err(EMeansError::ScheduleTooLarge)
            ));
        }
    }

    #[test]
    fn f32_overflow_preserves_exact_matches() {
        let a = 2.0_f32.powi(70);
        let centers = array![[-a], [a]];
        let observations = array![[-a], [a], [3. * a], [0.]];
        let mean = array![0.];
        let mut labels = [usize::MAX; 4];
        let mut nearest = [f32::NAN; 4];
        let mut second = [f32::NAN; 4];
        assign(
            &observations.view(),
            &[0, 1, 2, 3],
            &mean.view(),
            &centers,
            &mut labels,
            &mut nearest,
            &mut second,
        );
        // For the last two rows both squared distances overflow f32.
        // Keep their true ordering, including the tie at zero.
        assert_eq!(labels, [0, 1, 1, 0]);
        assert_eq!(nearest, [0., 0., f32::INFINITY, f32::INFINITY]);
        assert_eq!(second, [f32::INFINITY; 4]);
    }

    /// Values whose squares overflow `f32` do not panic.
    #[test]
    fn overflowing_values() {
        let mut rng = Xoshiro256Plus::seed_from_u64(9);
        let x: Array2<f32> = Array::random_using((500, 4), Uniform::new(-1e25, 1e25), &mut rng);
        let model = EMeans::params(8).fit(&DatasetBase::from(x)).unwrap();
        assert!(model.centroids().iter().all(|c| c.is_finite()));
    }

    /// With more clusters than the data supports, no cluster is left far from the data.
    #[test]
    fn no_wasted_clusters() {
        let mut rng = Xoshiro256Plus::seed_from_u64(11);
        // A large cluster and a tiny far away one, with random initial centroids that all start
        // in the large cluster.
        let big = Array::random_using((5000, 2), Uniform::new(0., 1.), &mut rng);
        let small = Array::random_using((50, 2), Uniform::new(100., 100.1), &mut rng);
        let x = concatenate![Axis(0), big, small];
        let init = KMeansInit::Precomputed(big.slice(s![..16, ..]).to_owned());
        let model = EMeans::params_with_rng(16, rng)
            .init_method(init)
            .fit(&DatasetBase::from(x))
            .unwrap();
        assert_eq!(
            model.cluster_count().iter().filter(|&&c| c == 0.).count(),
            0
        );
        assert!(model.inertia() < 0.05);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_roundtrip() {
        let mut rng = Xoshiro256Plus::seed_from_u64(13);
        let (x, _) = blobs(&mut rng);
        let dataset = DatasetBase::from(x);
        let model = EMeans::params_with_rng(5, rng).fit(&dataset).unwrap();
        let json = serde_json::to_string(&model).unwrap();
        let restored: KMeans<f64, L2Dist> = serde_json::from_str(&json).unwrap();
        assert_eq!(
            restored.predict(dataset.records()),
            model.predict(dataset.records())
        );
    }
}
