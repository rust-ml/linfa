use crate::KMeansInit;
use linfa::{Float, ParamGuard};
use ndarray_rand::rand::Rng;
#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};

use super::errors::EMeansParamsError;

#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Clone, Debug, PartialEq)]
/// The set of hyperparameters that can be specified for the execution of
/// the [e-means algorithm](crate::EMeans).
pub struct EMeansValidParams<F: Float, R: Rng> {
    n_clusters: usize,
    n_epochs: F,
    batch_size: Option<usize>,
    alpha0: Option<F>,
    init: KMeansInit<F>,
    rng: R,
}

#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Clone, Debug, PartialEq)]
/// A helper struct used to construct a set of [valid hyperparameters](EMeansValidParams) for
/// the [e-means algorithm](crate::EMeans) (using the builder pattern).
pub struct EMeansParams<F: Float, R: Rng>(EMeansValidParams<F, R>);

impl<F: Float, R: Rng> EMeansParams<F, R> {
    /// Create e-means hyperparameters looking for `n_clusters` clusters.
    ///
    /// Defaults are provided if optional parameters are not specified:
    /// * `n_epochs = 5`
    /// * `batch_size` and `alpha0` derived from the scaling laws
    /// * `init = Random` (random observations, as in the reference implementation)
    pub fn new(n_clusters: usize, rng: R) -> Self {
        Self(EMeansValidParams {
            n_clusters,
            n_epochs: F::cast(5),
            batch_size: None,
            alpha0: None,
            init: KMeansInit::Random,
            rng,
        })
    }

    /// Number of passes over the data. Fractional values are allowed: with `2.5`, the second
    /// pass only visits half of the observations, followed by a full pass. Values below
    /// one request a single partial pass, rounded to the nearest row (at least one).
    pub fn n_epochs(mut self, n_epochs: F) -> Self {
        self.0.n_epochs = n_epochs;
        self
    }

    /// Override the number of observations per update, instead of the batch size law.
    /// Values larger than the number of observations are capped to it.
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.0.batch_size = Some(batch_size);
        self
    }

    /// Override the initial step of the moving averages, in `(0, 1]`, instead of the step law.
    pub fn alpha0(mut self, alpha0: F) -> Self {
        self.0.alpha0 = Some(alpha0);
        self
    }

    /// Change the initialization strategy.
    pub fn init_method(mut self, init: KMeansInit<F>) -> Self {
        self.0.init = init;
        self
    }
}

impl<F: Float, R: Rng> ParamGuard for EMeansParams<F, R> {
    type Checked = EMeansValidParams<F, R>;
    type Error = EMeansParamsError;

    fn check_ref(&self) -> Result<&Self::Checked, Self::Error> {
        let p = &self.0;
        if p.n_clusters == 0 {
            Err(EMeansParamsError::NClusters)
        } else if !(p.n_epochs.is_finite() && p.n_epochs > F::zero()) {
            Err(EMeansParamsError::NEpochs)
        } else if p.batch_size == Some(0) {
            Err(EMeansParamsError::BatchSize)
        } else if p.alpha0.is_some_and(|a| !(a > F::zero() && a <= F::one())) {
            Err(EMeansParamsError::Alpha0)
        } else if matches!(&p.init, KMeansInit::Precomputed(c) if c.nrows() != p.n_clusters) {
            Err(EMeansParamsError::PrecomputedCentroids)
        } else {
            Ok(p)
        }
    }

    fn check(self) -> Result<Self::Checked, Self::Error> {
        self.check_ref()?;
        Ok(self.0)
    }
}

impl<F: Float, R: Rng> EMeansValidParams<F, R> {
    /// The number of clusters.
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The number of passes over the data.
    pub fn n_epochs(&self) -> F {
        self.n_epochs
    }

    /// The batch size, if overridden.
    pub fn batch_size(&self) -> Option<usize> {
        self.batch_size
    }

    /// The initial step, if overridden.
    pub fn alpha0(&self) -> Option<F> {
        self.alpha0
    }

    /// The initialization strategy.
    pub fn init_method(&self) -> &KMeansInit<F> {
        &self.init
    }

    /// The random number generator.
    pub fn rng(&self) -> &R {
        &self.rng
    }
}

#[cfg(test)]
mod tests {
    use crate::{EMeans, EMeansParams, EMeansParamsError, EMeansValidParams, KMeansInit};
    use linfa::ParamGuard;
    use ndarray::Array2;
    use rand_xoshiro::Xoshiro256Plus;

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<EMeansParams<f64, Xoshiro256Plus>>();
        has_autotraits::<EMeansValidParams<f32, Xoshiro256Plus>>();
        has_autotraits::<EMeansParamsError>();
    }

    #[test]
    fn invalid_params() {
        let check = |p: EMeansParams<f64, Xoshiro256Plus>| p.check().unwrap_err();
        assert!(matches!(
            check(EMeans::params(0)),
            EMeansParamsError::NClusters
        ));
        for n_epochs in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(matches!(
                check(EMeans::params(2).n_epochs(n_epochs)),
                EMeansParamsError::NEpochs
            ));
        }
        assert!(matches!(
            check(EMeans::params(2).batch_size(0)),
            EMeansParamsError::BatchSize
        ));
        for alpha0 in [0., -0.5, 1.5, f64::NAN] {
            assert!(matches!(
                check(EMeans::params(2).alpha0(alpha0)),
                EMeansParamsError::Alpha0
            ));
        }
        let init = KMeansInit::Precomputed(Array2::zeros((3, 2)));
        assert!(matches!(
            check(EMeans::params(2).init_method(init)),
            EMeansParamsError::PrecomputedCentroids
        ));
    }

    #[test]
    fn valid_params() {
        let p = EMeans::params::<f32>(3)
            .n_epochs(2.5)
            .batch_size(64)
            .alpha0(1.)
            .check()
            .unwrap();
        assert_eq!(p.n_clusters(), 3);
        assert_eq!(p.n_epochs(), 2.5);
        assert_eq!(p.batch_size(), Some(64));
        assert_eq!(p.alpha0(), Some(1.));
    }
}
