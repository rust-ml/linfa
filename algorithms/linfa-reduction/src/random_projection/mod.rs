//! # Random Projections
//!
//! These algorithms build a low-distortion embedding of the input data
//! in a low-dimensional Euclidean space by projecting the data onto a random subspace.
//! The embedding is a randomly chosen matrix (either Gaussian or sparse),
//! following the [Johnson-Lindenstrauss Lemma](https://en.wikipedia.org/wiki/Johnson%E2%80%93Lindenstrauss_lemma).
//!
//! This result states that, if the dimension of the embedding is `Ω(log(n_samples)/eps^2)`,
//! then with high probability, the projection `p` has distortion less than `eps`,
//! where `eps` is parameter, with `0 < eps < 1`.
//! "Distortion less than `eps`" means that for all vectors `u, v` in the original dataset,
//! we have `(1 - eps) d(u, v) <= d(p(u), p(v)) <= (1 + eps) d(u, v)`,
//! where `d` denotes the distance between two vectors.
//!
//! Note that the dimension of the embedding does not
//! depend on the original dimension of the data set (the number of features).
//!
//! ## Comparison with other methods
//!
//! To obtain a given accuracy on a given task, random projections will
//! often require a larger embedding dimension than other reduction methods such as PCA.
//! However, random projections have a very low computational cost,
//! since they only consist in sampling a random matrix,
//! whereas the PCA requires computing the pseudoinverse of a large matrix,
//! which is computationally expensive.
mod algorithms;
mod common;
mod hyperparams;
mod methods;

pub use algorithms::RandomProjection;
pub use hyperparams::{RandomProjectionParams, RandomProjectionValidParams};

use self::methods::{Gaussian, Sparse};

pub type GaussianRandomProjection<F> = RandomProjection<Gaussian, F>;
pub type GaussianRandomProjectionParams<R> = RandomProjectionParams<Gaussian, R>;
pub type GaussianRandomProjectionValidParams<R> = RandomProjectionValidParams<Gaussian, R>;
pub type SparseRandomProjection<F> = RandomProjection<Sparse, F>;
pub type SparseRandomProjectionParams<R> = RandomProjectionParams<Sparse, R>;
pub type SparseRandomProjectionValidParams<R> = RandomProjectionValidParams<Sparse, R>;

#[cfg(test)]
mod tests {
    use super::*;

    use rand_xoshiro::Xoshiro256Plus;

    #[test]
    fn autotraits_gaussian() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<GaussianRandomProjection<f64>>();
        has_autotraits::<GaussianRandomProjection<f32>>();
        has_autotraits::<GaussianRandomProjectionValidParams<Xoshiro256Plus>>();
        has_autotraits::<GaussianRandomProjectionParams<Xoshiro256Plus>>();
    }

    #[test]
    fn autotraits_sparse() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<SparseRandomProjection<f64>>();
        has_autotraits::<SparseRandomProjection<f32>>();
        has_autotraits::<SparseRandomProjectionValidParams<Xoshiro256Plus>>();
        has_autotraits::<SparseRandomProjectionParams<Xoshiro256Plus>>();
    }

    use linfa::{traits::Fit, Dataset};

    #[test]
    fn gaussian_dim_increase_error() {
        let records = array![[10., 10.], [1., 12.], [20., 30.], [-20., 30.],];
        let dataset = Dataset::from(records);
        let res = GaussianRandomProjection::<f32>::params()
            .target_dim(10)
            .fit(&dataset);
        assert!(res.is_err())
    }
    #[test]
    fn sparse_dim_increase_error() {
        let records = array![[10., 10.], [1., 12.], [20., 30.], [-20., 30.],];
        let dataset = Dataset::from(records);
        let res = SparseRandomProjection::<f32>::params()
            .target_dim(10)
            .fit(&dataset);
        assert!(res.is_err())
    }

    #[test]
    fn rejects_nan_eps_and_single_sample_eps() {
        use linfa::ParamGuard;
        use ndarray::Array2;

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.1, 1.0] {
            assert!(GaussianRandomProjection::<f64>::params()
                .eps(bad)
                .check()
                .is_err());
            assert!(SparseRandomProjection::<f64>::params()
                .eps(bad)
                .check()
                .is_err());
        }

        let ds_one = Dataset::from(array![[1.0_f64, 2.0, 3.0]]);
        assert!(GaussianRandomProjection::<f64>::params()
            .eps(0.5)
            .fit(&ds_one)
            .is_err());
        assert!(SparseRandomProjection::<f64>::params()
            .eps(0.5)
            .fit(&ds_one)
            .is_err());

        let ds_empty = Dataset::from(Array2::<f64>::zeros((0, 3)));
        assert!(GaussianRandomProjection::<f64>::params()
            .eps(0.5)
            .fit(&ds_empty)
            .is_err());
        assert!(SparseRandomProjection::<f64>::params()
            .eps(0.5)
            .fit(&ds_empty)
            .is_err());
    }

    #[test]
    fn preserves_expected_squared_norm() {
        use linfa::traits::Transformer;
        use ndarray::Array2;
        use rand::SeedableRng;

        let n_samples = 50usize;
        let n_features = 200usize;
        let target_dim = 50usize;
        let x = Array2::from_shape_fn((n_samples, n_features), |(i, j)| {
            ((i * 37 + j * 13) % 101) as f64 / 50.0 - 1.0
        });
        let ds = Dataset::from(x.clone());

        let g = GaussianRandomProjection::<f64>::params_with_rng(Xoshiro256Plus::seed_from_u64(42))
            .target_dim(target_dim)
            .fit(&ds)
            .unwrap();
        let gx = g.transform(&x);
        let g_ratio: f64 = (0..n_samples)
            .map(|i| gx.row(i).dot(&gx.row(i)) / x.row(i).dot(&x.row(i)))
            .sum::<f64>()
            / n_samples as f64;
        assert!(
            (0.7..=1.3).contains(&g_ratio),
            "unexpected Gaussian squared-norm ratio: {}",
            g_ratio
        );

        let s = SparseRandomProjection::<f64>::params_with_rng(Xoshiro256Plus::seed_from_u64(42))
            .target_dim(target_dim)
            .fit(&ds)
            .unwrap();
        let sx = s.transform(&x);
        let s_ratio: f64 = (0..n_samples)
            .map(|i| sx.row(i).dot(&sx.row(i)) / x.row(i).dot(&x.row(i)))
            .sum::<f64>()
            / n_samples as f64;
        assert!(
            (0.7..=1.3).contains(&s_ratio),
            "unexpected Sparse squared-norm ratio: {}",
            s_ratio
        );
    }
}
