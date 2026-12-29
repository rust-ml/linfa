#![doc = include_str!("../README.md")]
use std::convert::TryFrom;

use linfa_nn::distance::Distance;
use ndarray::{Array2, ArrayView1};

use linfa::{dataset::DatasetBase, traits::Transformer, Float, ParamGuard};

mod error;
mod hyperparams;

pub use error::{Result, TSneError};
pub use hyperparams::{TSneParams, TSneValidParams};

impl<F: Float, D: Distance<F>> Transformer<Array2<F>, Result<Array2<F>>> for TSneValidParams<F, D> {
    fn transform(&self, data: Array2<F>) -> Result<Array2<F>> {
        let (nfeatures, nsamples) = (data.ncols(), data.nrows());

        // validate parameter-data constraints
        if self.embedding_size() > nfeatures {
            return Err(TSneError::EmbeddingSizeTooLarge);
        }

        let Ok(embedding_size) = u8::try_from(self.embedding_size()) else {
            return Err(TSneError::EmbeddingSizeTooLarge);
        };

        if nsamples <= 1 || F::cast(nsamples - 1) < F::cast(3) * self.perplexity() {
            return Err(TSneError::PerplexityTooLarge);
        }

        if embedding_size == 0 || nfeatures == 0 {
            return Ok(Array2::zeros((nsamples, self.embedding_size())));
        }

        // estimate number of preliminary iterations if not given
        let preliminary_iter = match self.preliminary_iter() {
            Some(x) => *x,
            None => usize::min(self.max_iter() / 2, 250),
        };

        let data = data.as_standard_layout();
        let data: Vec<_> = data.as_slice().unwrap().chunks(nfeatures).collect();

        let mut tsne = bhtsne::tSNE::new(&data);
        let tsne = tsne
            .embedding_dim(embedding_size)
            .perplexity(self.perplexity())
            .epochs(self.max_iter())
            .stop_lying_epoch(preliminary_iter)
            .momentum_switch_epoch(preliminary_iter);

        let tsne = if self.approx_threshold() <= F::zero() {
            // compute exact t-SNE
            tsne.exact(|a, b| {
                let a = ArrayView1::from(a);
                let b = ArrayView1::from(b);
                self.metric().distance(a, b)
            })
        } else {
            // compute barnes-hut t-SNE
            tsne.barnes_hut(self.approx_threshold(), |a, b| {
                let a = ArrayView1::from(a);
                let b = ArrayView1::from(b);
                self.metric().distance(a, b)
            })
        };

        let embedding = tsne.embedding();

        Array2::from_shape_vec((nsamples, self.embedding_size()), embedding).map_err(|e| e.into())
    }
}

impl<F: Float, D: Distance<F>> Transformer<Array2<F>, Result<Array2<F>>> for TSneParams<F, D> {
    fn transform(&self, x: Array2<F>) -> Result<Array2<F>> {
        self.check_ref()?.transform(x)
    }
}

impl<T, F: Float, D: Distance<F>>
    Transformer<DatasetBase<Array2<F>, T>, Result<DatasetBase<Array2<F>, T>>>
    for TSneValidParams<F, D>
{
    fn transform(&self, ds: DatasetBase<Array2<F>, T>) -> Result<DatasetBase<Array2<F>, T>> {
        let DatasetBase {
            records,
            targets,
            weights,
            ..
        } = ds;

        self.transform(records)
            .map(|new_records| DatasetBase::new(new_records, targets).with_weights(weights))
    }
}

impl<T, F: Float, D: Distance<F>>
    Transformer<DatasetBase<Array2<F>, T>, Result<DatasetBase<Array2<F>, T>>> for TSneParams<F, D>
{
    fn transform(&self, ds: DatasetBase<Array2<F>, T>) -> Result<DatasetBase<Array2<F>, T>> {
        self.check_ref()?.transform(ds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{Array, Array1, Axis};
    use ndarray_rand::{rand_distr::Normal, RandomExt};
    use rand::{rngs::SmallRng, SeedableRng};

    use linfa::{dataset::Dataset, metrics::SilhouetteScore};

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<TSneParams<f64, linfa_nn::distance::L2Dist>>();
        has_autotraits::<TSneValidParams<f64, linfa_nn::distance::L2Dist>>();
        has_autotraits::<TSneError>();
    }

    #[test]
    fn iris_separate() -> Result<()> {
        let ds = linfa_datasets::iris();

        let ds = TSneParams::embedding_size(2)
            .perplexity(10.0)
            .approx_threshold(0.0)
            .transform(ds)?;

        assert!(ds.silhouette_score()? > 0.6);

        Ok(())
    }

    #[test]
    fn iris_separate_bharnes_hut() -> Result<()> {
        let ds = linfa_datasets::iris();

        let ds = TSneParams::embedding_size(2)
            .perplexity(10.0)
            .transform(ds)?;

        assert!(ds.silhouette_score()? > 0.4);

        Ok(())
    }

    #[test]
    fn blob_separate() -> Result<()> {
        let mut rng = SmallRng::seed_from_u64(42);
        let entries: Array2<f64> = ndarray::concatenate(
            Axis(0),
            &[
                Array::random_using((100, 2), Normal::new(-10., 0.5).unwrap(), &mut rng).view(),
                Array::random_using((100, 2), Normal::new(10., 0.5).unwrap(), &mut rng).view(),
            ],
        )?;

        let targets = (0..200).map(|x| x < 100).collect::<Array1<_>>();
        let dataset = Dataset::new(entries, targets);

        let ds = TSneParams::embedding_size(2)
            .perplexity(60.0)
            .approx_threshold(0.0)
            .transform(dataset)?;

        assert_abs_diff_eq!(ds.silhouette_score()?, 0.945, epsilon = 0.01);

        Ok(())
    }

    #[test]
    #[should_panic(expected = "NegativePerplexity")]
    fn perplexity_panic() {
        let ds = linfa_datasets::iris();

        TSneParams::embedding_size(2)
            .perplexity(-10.0)
            .transform(ds)
            .unwrap();
    }

    #[test]
    #[should_panic(expected = "NegativeApproximationThreshold")]
    fn approx_threshold_panic() {
        let ds = linfa_datasets::iris();

        TSneParams::embedding_size(2)
            .approx_threshold(-10.0)
            .transform(ds)
            .unwrap();
    }
    #[test]
    #[should_panic(expected = "EmbeddingSizeTooLarge")]
    fn embedding_size_panic() {
        let ds = linfa_datasets::iris();

        TSneParams::embedding_size(5).transform(ds).unwrap();
    }

    #[test]
    fn non_contiguous_input_works() -> Result<()> {
        use ndarray::ShapeBuilder;
        let raw: Vec<f64> = (0..60).map(|i| i as f64).collect();
        let c_order = Array2::from_shape_vec((20, 3), raw.clone())?;
        let f_order = Array2::from_shape_vec((20, 3).f(), raw)?;
        let reversed = c_order.clone().reversed_axes();

        let emb_c = TSneParams::embedding_size(2)
            .perplexity(5.0)
            .max_iter(10)
            .transform(c_order)?;
        let emb_f = TSneParams::embedding_size(2)
            .perplexity(5.0)
            .max_iter(10)
            .transform(f_order)?;
        assert_eq!(emb_f.dim(), (20, 2));
        assert!(emb_f.iter().all(|v| v.is_finite()));
        assert_ne!(emb_c.dim(), (0, 0));

        // reversed_axes gives shape (3, 20) — also non-C-contiguous
        let emb_r = TSneParams::embedding_size(2)
            .perplexity(0.5)
            .max_iter(10)
            .transform(reversed)?;
        assert_eq!(emb_r.dim(), (3, 2));
        assert!(emb_r.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn empty_and_zero_dim_inputs_no_panic() {
        let empty: Array2<f64> = Array2::zeros((0, 3));
        assert!(matches!(
            TSneParams::embedding_size(2).transform(empty),
            Err(TSneError::PerplexityTooLarge)
        ));

        let zero_feats: Array2<f64> = Array2::zeros((20, 0));
        let emb = TSneParams::embedding_size(0).transform(zero_feats).unwrap();
        assert_eq!(emb.dim(), (20, 0));

        let ds = Array2::from_shape_vec((20, 3), (0..60).map(|i| i as f64).collect()).unwrap();
        let emb = TSneParams::embedding_size(0).transform(ds).unwrap();
        assert_eq!(emb.dim(), (20, 0));
    }

    #[test]
    fn non_finite_hyperparams_rejected() {
        let data = Array2::from_shape_vec((20, 3), (0..60).map(|i| i as f64).collect()).unwrap();
        assert!(matches!(
            TSneParams::embedding_size(2)
                .perplexity(f64::NAN)
                .transform(data.clone()),
            Err(TSneError::NegativePerplexity)
        ));
        assert!(matches!(
            TSneParams::embedding_size(2)
                .perplexity(f64::INFINITY)
                .transform(data.clone()),
            Err(TSneError::PerplexityTooLarge)
        ));
        assert!(matches!(
            TSneParams::embedding_size(2)
                .approx_threshold(f64::NAN)
                .transform(data.clone()),
            Err(TSneError::NegativeApproximationThreshold)
        ));
        assert!(matches!(
            TSneParams::embedding_size(2)
                .approx_threshold(f64::INFINITY)
                .transform(data),
            Err(TSneError::NegativeApproximationThreshold)
        ));
    }
}
