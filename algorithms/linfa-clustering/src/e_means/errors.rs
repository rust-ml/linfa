use thiserror::Error;

/// An error when checking e-means hyperparameters
#[derive(Error, Debug)]
pub enum EMeansParamsError {
    #[error("n_clusters cannot be 0")]
    NClusters,
    #[error("n_epochs must be finite and greater than 0")]
    NEpochs,
    #[error("batch_size cannot be 0")]
    BatchSize,
    #[error("alpha0 must be in (0, 1]")]
    Alpha0,
    #[error("precomputed centroids must have n_clusters rows")]
    PrecomputedCentroids,
}

/// An error when fitting e-means
#[derive(Error, Debug)]
pub enum EMeansError {
    /// When any of the hyperparameters are set the wrong value
    #[error("Invalid hyperparameter: {0}")]
    InvalidParams(#[from] EMeansParamsError),
    /// The number of training steps exceeds the platform limit.
    #[error("training schedule is too large")]
    ScheduleTooLarge,
    /// When there are fewer observations than clusters
    #[error("{n_samples} observations cannot be split into {n_clusters} clusters")]
    NotEnoughSamples { n_samples: usize, n_clusters: usize },
    /// When the observations have no features
    #[error("the observations have no features")]
    NoFeatures,
    /// When precomputed centroids and observations have a different number of features
    #[error("precomputed centroids have {found} features, the observations have {expected}")]
    PrecomputedFeatures { expected: usize, found: usize },
    /// When the observations contain NaN or infinite values
    #[error("the observations contain NaN or infinite values")]
    NonFinite,
    #[error(transparent)]
    LinfaError(#[from] linfa::error::Error),
}
