//! Principal Component Analysis
//!
//! Principal Component Analysis is a common technique for data and dimensionality reduction. It
//! reduces the dimensionality of the data while retaining most of the variance. This is
//! done by projecting the data to a lower dimensional space with SVD and eigenvalue analysis.
//!
//! When the data has few features or few samples, the singular vectors are computed from a dense
//! eigendecomposition of the smaller Gram matrix (`XᵀX` or `XXᵀ`). Otherwise, this implementation
//! uses a truncated SVD based on LOBPCG.
//!
//! # Example
//!
//! ```
//! use linfa::traits::{Fit, Predict};
//! use linfa_reduction::Pca;
//!
//! let dataset = linfa_datasets::iris();
//!
//! // apply PCA projection along a line which maximizes the spread of the data
//! let embedding = Pca::params(1)
//!     .fit(&dataset).unwrap();
//!
//! // reduce dimensionality of the dataset
//! let dataset = embedding.predict(dataset);
//! ```
//!
use crate::error::{ReductionError, Result};
use linfa_linalg::eigh::{EigSort, EighInto};
#[cfg(not(feature = "blas"))]
use linfa_linalg::{lobpcg::TruncatedSvd, Order};
use ndarray::{s, Array1, Array2, ArrayBase, ArrayView2, Axis, Data, Ix2};
#[cfg(feature = "blas")]
use ndarray_linalg::{TruncatedOrder, TruncatedSvd};
use rand::{prelude::SmallRng, SeedableRng};
#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};

use linfa::{
    dataset::Records,
    traits::{Fit, PredictInplace, Transformer},
    DatasetBase, Float,
};

/// Pincipal Component Analysis parameters
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcaParams {
    embedding_size: usize,
    apply_whitening: bool,
}

impl PcaParams {
    /// Apply whitening to the embedding vector
    ///
    /// Whitening will scale the eigenvalues of the transformation such that the covariance will be
    /// unit diagonal for the original data.
    pub fn whiten(mut self, apply: bool) -> Self {
        self.apply_whitening = apply;

        self
    }
}

/// Whether to decompose an `nrows × ncols` matrix with a dense eigendecomposition of its Gram
/// matrix rather than with LOBPCG.
///
/// The dense route costs about `s³` for `s = min(nrows, ncols)`, and is faster unless `s` is large
/// and the matrix is close to square. It is also always reliable, while LOBPCG can fail to converge.
fn use_dense_solver(nrows: usize, ncols: usize, k: usize) -> bool {
    let (small, large) = (nrows.min(ncols), nrows.max(ncols));
    k <= small && (small <= 200 || (small <= 700 && large >= 10 * small))
}

/// The `k` largest singular values of `x` and the matching right singular vectors (as rows),
/// computed from the eigendecomposition of the smaller of `xᵀx` and `xxᵀ`.
fn dense_svd(x: ArrayView2<f64>, k: usize) -> Result<(Array1<f64>, Array2<f64>)> {
    let tall = x.nrows() >= x.ncols();
    let gram = if tall { x.t().dot(&x) } else { x.dot(&x.t()) };
    let (eigvals, eigvecs) = gram.eigh_into()?.sort_eig_desc();

    let sigma = eigvals.slice(s![..k]).mapv(|v| v.max(0.).sqrt());
    let eigvecs = eigvecs.slice(s![.., ..k]);

    let v_t = if tall {
        // The eigenvectors of `xᵀx` are the right singular vectors.
        eigvecs.t().to_owned()
    } else {
        // The eigenvectors of `xxᵀ` are the left singular vectors `u`, and `v = xᵀu / σ`.
        // Normalising instead of dividing by `σ` gives the same vectors and stays finite when `σ`
        // is zero.
        let mut v_t = eigvecs.t().dot(&x);
        for mut row in v_t.rows_mut() {
            let norm = row.dot(&row).sqrt();
            if norm > 0. {
                row /= norm;
            }
        }
        v_t
    };

    Ok((sigma, v_t))
}

/// Fit a PCA model given a dataset
///
/// The Principal Component Analysis takes the records of a dataset and tries to find the best
/// fit in a lower dimensional space such that the maximal variance is retained.
///
/// # Parameters
///
/// * `dataset`: A dataset with records in N dimensions
///
/// # Returns
///
/// A fitted PCA model with origin and hyperplane
impl<T, D: Data<Elem = f64>> Fit<ArrayBase<D, Ix2>, T, ReductionError> for PcaParams {
    type Object = Pca<f64>;

    fn fit(&self, dataset: &DatasetBase<ArrayBase<D, Ix2>, T>) -> Result<Pca<f64>> {
        if dataset.nsamples() == 0 {
            return Err(ReductionError::NotEnoughSamples);
        } else if dataset.nfeatures() < self.embedding_size || self.embedding_size == 0 {
            return Err(ReductionError::EmbeddingTooSmall(self.embedding_size));
        }

        let x = dataset.records();
        // calculate mean of data and subtract it
        // safe because of above 0 samples check
        let mean = x.mean_axis(Axis(0)).unwrap();
        let x = x - &mean;

        // estimate Singular Value Decomposition
        // explained variance is the spectral distribution of the eigenvalues
        let (sigma, mut v_t) = if use_dense_solver(x.nrows(), x.ncols(), self.embedding_size) {
            dense_svd(x.view(), self.embedding_size)?
        } else {
            #[cfg(feature = "blas")]
            let result =
                TruncatedSvd::new(x, TruncatedOrder::Largest).decompose(self.embedding_size)?;
            #[cfg(not(feature = "blas"))]
            let result = TruncatedSvd::new_with_rng(x, Order::Largest, SmallRng::seed_from_u64(42))
                .decompose(self.embedding_size)?;
            let (_, sigma, v_t) = result.values_vectors();
            (sigma, v_t)
        };

        // cut singular values to avoid numerical problems
        let sigma = sigma.mapv(|x| x.max(1e-8));

        // scale the embedding with the square root of the dimensionality and eigenvalue such that
        // the product of the resulting matrix gives the unit covariance.
        if self.apply_whitening {
            let cov_scale = (dataset.nsamples() as f64 - 1.).sqrt();
            for (mut v_t, sigma) in v_t.axis_iter_mut(Axis(0)).zip(sigma.iter()) {
                v_t *= cov_scale / *sigma;
            }
        }

        Ok(Pca {
            embedding: v_t,
            sigma,
            mean,
            n_samples: dataset.nsamples(),
        })
    }
}

/// Fitted Principal Component Analysis model
///
/// The model contains the mean and hyperplane for the projection of data.
///
/// # Example
///
/// ```
/// use linfa::traits::{Fit, Predict};
/// use linfa_reduction::Pca;
///
/// let dataset = linfa_datasets::iris();
///
/// // apply PCA projection along a line which maximizes the spread of the data
/// let embedding = Pca::params(1)
///     .fit(&dataset).unwrap();
///
/// // reduce dimensionality of the dataset
/// let dataset = embedding.predict(dataset);
/// ```
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Debug, Clone, PartialEq)]
pub struct Pca<F> {
    embedding: Array2<F>,
    sigma: Array1<F>,
    mean: Array1<F>,
    /// Number of samples the model was fitted on, needed to scale the explained variance
    n_samples: usize,
}

impl Pca<f64> {
    /// Create default parameter set
    ///
    /// # Parameters
    ///
    ///  * `embedding_size`: the target dimensionality
    pub fn params(embedding_size: usize) -> PcaParams {
        PcaParams {
            embedding_size,
            apply_whitening: false,
        }
    }

    /// Return the amount of explained variance per element
    ///
    /// The variance along a principal component is the corresponding eigenvalue of the covariance
    /// matrix, i.e. the squared singular value scaled by the number of samples the model was
    /// fitted on. Returns zeros for a single sample, whose variance is undefined.
    pub fn explained_variance(&self) -> Array1<f64> {
        if self.n_samples <= 1 {
            return Array1::zeros(self.sigma.len());
        }

        self.sigma.mapv(|x| x * x / (self.n_samples as f64 - 1.0))
    }

    /// Return the normalized amount of explained variance per element
    ///
    /// The ratios are normalized by the variance retained by the model, so they always sum to one.
    /// Note that this differs from scikit-learn, which normalizes by the total variance of the
    /// training data.
    pub fn explained_variance_ratio(&self) -> Array1<f64> {
        let ex_var = self.explained_variance();
        let sum_ex_var = ex_var.sum();

        ex_var / sum_ex_var
    }

    /// Return the components
    pub fn components(&self) -> &Array2<f64> {
        &self.embedding
    }

    /// Return the mean
    pub fn mean(&self) -> &Array1<f64> {
        &self.mean
    }

    /// Return the singular values
    pub fn singular_values(&self) -> &Array1<f64> {
        &self.sigma
    }

    /// Transform data back to its original space
    pub fn inverse_transform(
        &self,
        prediction: ArrayBase<ndarray::OwnedRepr<f64>, ndarray::Dim<[usize; 2]>>,
    ) -> ArrayBase<ndarray::OwnedRepr<f64>, ndarray::Dim<[usize; 2]>> {
        prediction.dot(&self.embedding) + &self.mean
    }
}

impl<F: Float, D: Data<Elem = F>> PredictInplace<ArrayBase<D, Ix2>, Array2<F>> for Pca<F> {
    fn predict_inplace(&self, records: &ArrayBase<D, Ix2>, targets: &mut Array2<F>) {
        assert_eq!(
            targets.shape(),
            &[records.nrows(), self.embedding.nrows()],
            "The number of data points must match the number of output targets."
        );
        *targets = (records - &self.mean).dot(&self.embedding.t());
    }

    fn default_target(&self, x: &ArrayBase<D, Ix2>) -> Array2<F> {
        Array2::zeros((x.nrows(), self.embedding.nrows()))
    }
}

impl<F: Float, D: Data<Elem = F>, T>
    Transformer<DatasetBase<ArrayBase<D, Ix2>, T>, DatasetBase<Array2<F>, T>> for Pca<F>
{
    fn transform(&self, ds: DatasetBase<ArrayBase<D, Ix2>, T>) -> DatasetBase<Array2<F>, T> {
        let DatasetBase {
            records,
            targets,
            weights,
            ..
        } = ds;

        let mut new_records = self.default_target(&records);
        self.predict_inplace(&records, &mut new_records);

        DatasetBase::new(new_records, targets).with_weights(weights)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DiffusionMap, DiffusionMapParams, DiffusionMapValidParams};
    use approx::assert_abs_diff_eq;
    use linfa::{traits::Predict, Dataset};
    use ndarray::{array, Array2};
    use ndarray_rand::{
        rand_distr::{StandardNormal, Uniform},
        RandomExt,
    };
    use rand::{rngs::SmallRng, SeedableRng};

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<DiffusionMap<f64>>();
        has_autotraits::<DiffusionMapValidParams>();
        has_autotraits::<DiffusionMapParams>();
        has_autotraits::<ReductionError>();
        has_autotraits::<PcaParams>();
        has_autotraits::<Pca<f64>>();
    }

    /// Small whitening test
    ///
    /// This test rotates 2-dimensional data by 45° and checks whether the whitening transformation
    /// creates a diagonal covariance matrix.
    #[test]
    fn test_whitening_small() {
        // create random number generator
        let mut rng = SmallRng::seed_from_u64(42);

        // rotate data by 45°
        let tmp = Array2::random_using((300, 2), Uniform::new(-1.0f64, 1.), &mut rng);
        let q = array![[1., 1.], [-1., 1.]];

        let dataset = Dataset::from(tmp.dot(&q));

        let model = Pca::params(2).whiten(true).fit(&dataset).unwrap();
        let proj = model.predict(&dataset);

        // check that the covariance is unit diagonal
        let cov = proj.t().dot(&proj);
        assert_abs_diff_eq!(cov / (300. - 1.), Array2::eye(2), epsilon = 1e-5);
    }

    /// Random number whitening test
    ///
    /// This test creates a large number of uniformly distributed random numbers and asserts that
    /// the whitening routine is able to diagonalize the covariance matrix.
    #[test]
    fn test_whitening_rand() {
        // create random number generator
        let mut rng = SmallRng::seed_from_u64(42);

        // generate random data
        let data = Array2::random_using((300, 50), Uniform::new(-1.0f64, 1.), &mut rng);
        let dataset = Dataset::from(data);

        let model = Pca::params(10).whiten(true).fit(&dataset).unwrap();
        let proj = model.predict(&dataset);

        // check that the covariance is unit diagonal
        let cov = proj.t().dot(&proj);
        assert_abs_diff_eq!(cov / (300. - 1.), Array2::eye(10), epsilon = 1e-5);
    }

    /// Eigenvalue structure in high dimensions
    ///
    /// This test checks that the eigenvalues are following the Marchensko-Pastur law. The data is
    /// standard uniformly distributed (i.e. E(x) = 0, E^2(x) = 1) and we have twice the amount of
    /// data when compared to features. The probability density of the eigenvalues should then follow
    /// a special densitiy function, described by the Marchenko-Pastur law.
    ///
    /// See also https://en.wikipedia.org/wiki/Marchenko%E2%80%93Pastur_distribution
    #[test]
    fn test_marchenko_pastur() {
        // create random number generator
        let mut rng = SmallRng::seed_from_u64(3);

        // generate normal distribution random data with N >> p
        let data = Array2::random_using((1000, 500), StandardNormal, &mut rng);
        let dataset = Dataset::from(data / 1000f64.sqrt());

        let model = Pca::params(500).fit(&dataset).unwrap();
        let sv = model.singular_values().mapv(|x| x * x);

        // we have created a random spectrum and can apply the Marchenko-Pastur law
        // with variance 1 and p/n = 0.5
        let (a, b) = (
            1. * (1. - 0.5f64.sqrt()).powf(2.0),
            1. * (1. + 0.5f64.sqrt()).powf(2.0),
        );

        // check that the spectrum has correct boundaries
        assert_abs_diff_eq!(b, sv[0], epsilon = 0.1);
        assert_abs_diff_eq!(a, sv[sv.len() - 1], epsilon = 0.1);

        // estimate density empirical and compare with Marchenko-Pastur law
        let mut i = 0;
        'outer: for th in Array1::linspace(0.1, 2.8, 28).iter().rev() {
            let mut count = 0;
            while sv[i] >= *th {
                count += 1;
                i += 1;

                if i == sv.len() {
                    break 'outer;
                }
            }

            let x = th + 0.05;
            let mp_law = ((b - x) * (x - a)).sqrt() / std::f64::consts::PI / x;
            let empirical = count as f64 / 500. / ((2.8 - 0.1) / 28.);

            assert_abs_diff_eq!(mp_law, empirical, epsilon = 0.06);
        }
    }

    #[test]
    fn test_explained_variance_cutoff() {
        // create random number generator
        let mut rng = SmallRng::seed_from_u64(42);

        // generate high dimensional data with two orthogonal vectors
        let n = 500;
        let mut a = Array1::<f64>::random_using(n, StandardNormal, &mut rng);
        a /= (a.t().dot(&a)).sqrt();

        // perform a single step of the Gram-Schmidt process
        let mut b = Array1::random_using(n, StandardNormal, &mut rng);
        b -= &(b.t().dot(&a) * &a);
        b /= (b.t().dot(&b)).sqrt();

        // construct matrix with rank 2
        let data =
            Array2::from_shape_fn((500, 500), |dim| a[dim.0] * a[dim.1] + b[dim.0] * b[dim.1]);

        let dataset = Dataset::from(data);

        // fit PCA with 10 possible embeddings
        let model = Pca::params(10).fit(&dataset).unwrap();

        // only two eigenvalues are relevant
        assert_eq!(model.explained_variance_ratio().len(), 2);
        // both of them explain approximately the same variance
        assert_abs_diff_eq!(
            model.explained_variance_ratio(),
            array![1. / 2., 1. / 2.],
            epsilon = 1e-2
        );
    }

    /// Explained variance scales with the number of samples, not the number of components
    ///
    /// Reference values produced with `PCA(n_components=k).explained_variance_` on
    /// scikit-learn 1.5.2. Scaling by the number of components instead would inflate these values
    /// and divide by zero for a single component; the ratio test above cannot detect either,
    /// because normalizing by the sum cancels any constant factor out.
    #[test]
    fn test_explained_variance_reference() {
        // the LOBPCG solver defaults to `2 * n_samples` iterations and does not converge on very
        // small inputs, so the fixture is large enough for the reference values to be reproducible
        let dataset = Dataset::from(Array2::from_shape_fn((30, 6), |(i, j)| {
            ((i * 7 + j * 13) % 11) as f64
        }));

        let model = Pca::params(3).fit(&dataset).unwrap();
        assert_abs_diff_eq!(
            model.explained_variance(),
            array![22.451872994138, 19.832008107037, 7.285770939254],
            epsilon = 1e-6
        );

        // a single retained component must stay finite
        let model = Pca::params(1).fit(&dataset).unwrap();
        assert_abs_diff_eq!(
            model.explained_variance(),
            array![22.451872994138],
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_explained_variance_diag() {
        let dataset = Dataset::from(Array2::from_diag(&array![1., 1., 1., 1.]));
        let model = Pca::params(3).fit(&dataset).unwrap();

        assert_abs_diff_eq!(
            model.explained_variance_ratio(),
            array![1. / 3., 1. / 3., 1. / 3.],
            epsilon = 1e-6
        );
    }

    /// PCA used to panic in LOBPCG ("NaN values in array") on most datasets of this kind.
    #[test]
    fn test_correlated_features() {
        for seed in 0..4 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let z = Array2::random_using((10_000, 20), StandardNormal, &mut rng);
            let mixing: Array2<f64> = Array2::random_using((20, 20), StandardNormal, &mut rng);
            let dataset = Dataset::from(z.dot(&mixing));

            let model = Pca::params(2).fit(&dataset).unwrap();
            let components = model.components();
            assert_abs_diff_eq!(
                components.dot(&components.t()),
                Array2::eye(2),
                epsilon = 1e-10
            );
        }
    }

    /// With fewer samples than features, `k = nsamples - 1` components span the centred data, so
    /// projecting and reconstructing gives the data back.
    #[test]
    fn test_more_features_than_samples() {
        let mut rng = SmallRng::seed_from_u64(42);
        let x: Array2<f64> = Array2::random_using((20, 300), StandardNormal, &mut rng);
        let dataset = Dataset::from(x.clone());

        let model = Pca::params(19).fit(&dataset).unwrap();
        let components = model.components();
        assert_abs_diff_eq!(
            components.dot(&components.t()),
            Array2::eye(19),
            epsilon = 1e-10
        );

        let reconstructed = model.inverse_transform(model.predict(&dataset));
        assert_abs_diff_eq!(reconstructed, x, epsilon = 1e-10);
    }
}
