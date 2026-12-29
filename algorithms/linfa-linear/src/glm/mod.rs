//! Generalized Linear Models (GLM)

mod distribution;
mod hyperparams;
mod link;

use crate::error::{LinearError, Result};
use crate::float::Float;
use argmin_math::{
    ArgminAdd, ArgminDot, ArgminL1Norm, ArgminL2Norm, ArgminMinMax, ArgminMul, ArgminSignum,
    ArgminSub, ArgminZero,
};
use distribution::TweedieDistribution;
pub use hyperparams::TweedieRegressorParams;
pub use hyperparams::TweedieRegressorValidParams;
use linfa::dataset::AsSingleTargets;
pub use link::Link;

use argmin::core::{CostFunction, Executor, Gradient};
use argmin::solver::linesearch::MoreThuenteLineSearch;
use argmin::solver::quasinewton::LBFGS;
use ndarray::{array, concatenate, s};
use ndarray::{Array, Array1, ArrayBase, ArrayView1, ArrayView2, Axis, Data, Ix2};
#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};

use linfa::traits::*;
use linfa::DatasetBase;

/// Validates sample weights prior to fitting the model.
fn validate_sample_weights<F: Float>(weights: &[f32], n_samples: usize) -> Result<(), F> {
    if weights.len() != n_samples {
        return Err(linfa::Error::MismatchedShapes(weights.len(), n_samples).into());
    }

    let mut has_positive_weight = false;

    for &weight in weights {
        if !weight.is_finite() || weight < 0.0 {
            return Err(LinearError::InvalidWeights(F::cast(weight)));
        }

        if weight > 0.0 {
            has_positive_weight = true;
        }
    }

    if !has_positive_weight {
        return Err(LinearError::InvalidWeights(F::zero()));
    }

    Ok(())
}

/// Computes the weighted mean of the targets using validated sample weights
fn weighted_target_mean<F: Float>(targets: ArrayView1<'_, F>, weights: &[f32]) -> F {
    let total_weight: f64 = weights.iter().map(|&weight| f64::from(weight)).sum();
    let mut weighted_mean = F::zero();

    for (&target, &weight) in targets.iter().zip(weights) {
        let normalized_weight = F::cast(f64::from(weight) / total_weight);
        weighted_mean += target * normalized_weight;
    }

    weighted_mean
}

/// Represenrs normalized sample weights and the number of observations that
/// contribute to the objective
struct SampleWeights<F: Float> {
    values: Array1<F>,
    positive_count: usize,
}

/// Scales the positive weights to have a mean of one
fn normalize_sample_weights<F: Float>(weights: &[f32]) -> SampleWeights<F> {
    let mut total_weight = 0.0f64;
    let mut positive_count = 0;

    for &weight in weights {
        total_weight += f64::from(weight);

        if weight > 0.0 {
            positive_count += 1;
        }
    }

    let scale = positive_count as f64 / total_weight;
    let values = Array1::from_iter(
        weights
            .iter()
            .map(|&weight| F::cast(f64::from(weight) * scale)),
    );

    SampleWeights {
        values,
        positive_count,
    }
}

impl<F: Float, D: Data<Elem = F>, T: AsSingleTargets<Elem = F>>
    Fit<ArrayBase<D, Ix2>, T, LinearError<F>> for TweedieRegressorValidParams<F>
where
    Array1<F>: ArgminAdd<Array1<F>, Array1<F>>
        + ArgminSub<Array1<F>, Array1<F>>
        + ArgminSub<F, Array1<F>>
        + ArgminAdd<F, Array1<F>>
        + ArgminMul<F, Array1<F>>
        + ArgminMul<Array1<F>, Array1<F>>
        + ArgminDot<Array1<F>, F>
        + ArgminL2Norm<F>
        + ArgminL1Norm<F>
        + ArgminSignum
        + ArgminMinMax,
    F: ArgminMul<Array1<F>, Array1<F>> + ArgminZero,
{
    type Object = TweedieRegressor<F>;

    fn fit(&self, ds: &DatasetBase<ArrayBase<D, Ix2>, T>) -> Result<Self::Object, F> {
        let (x, y) = (ds.records(), ds.as_single_targets());

        if let Some(weights) = ds.weights() {
            validate_sample_weights::<F>(weights, x.nrows())?;
        }

        let dist = TweedieDistribution::new(self.power())?;
        let link = self.link();

        // If link is not set we automatically select an appropriate
        // link function

        if !dist.in_range(&y) {
            // An error is sent when y has values in the range not applicable
            // for the distribution
            return Err(LinearError::InvalidTargetRange(self.power()));
        }
        // We initialize the coefficients and intercept
        let mut coef = Array::zeros(x.ncols());
        if self.fit_intercept() {
            let target_mean = match ds.weights() {
                Some(weights) => weighted_target_mean(y.view(), weights),
                None => y.mean().unwrap(),
            };

            let initial_intercept = link.link(&array![target_mean]);
            coef = concatenate!(Axis(0), initial_intercept, coef);
        }

        // Constructing a struct that satisfies the requirements of the L-BFGS solver
        // with functions implemented for the objective function and the parameter
        // gradient
        let problem = TweedieProblem {
            x: x.view(),
            y,
            weights: ds.weights().map(normalize_sample_weights::<F>),
            fit_intercept: self.fit_intercept(),
            link: &link,
            dist,
            alpha: self.alpha(),
        };

        let linesearch = MoreThuenteLineSearch::new();

        // L-BFGS maintains a history of the past m updates of the
        // position x and gradient ∇f(x), where generally the history
        // size m can be small (often m < 10)
        // For our problem we set m as 7
        let solver = LBFGS::new(linesearch, 7).with_tolerance_grad(F::cast(self.tol()))?;

        let mut result = Executor::new(problem, solver)
            .configure(|state| state.param(coef).max_iters(self.max_iter() as u64))
            .run()?;
        coef = result.state.take_best_param().unwrap();

        if self.fit_intercept() {
            Ok(TweedieRegressor {
                coef: coef.slice(s![1..]).to_owned(),
                intercept: *coef.get(0).unwrap(),
                link,
            })
        } else {
            Ok(TweedieRegressor {
                coef: coef.to_owned(),
                intercept: F::cast(0.0),
                link,
            })
        }
    }
}

struct TweedieProblem<'a, F: Float> {
    x: ArrayView2<'a, F>,
    y: ArrayView1<'a, F>,
    weights: Option<SampleWeights<F>>,
    fit_intercept: bool,
    link: &'a Link,
    dist: TweedieDistribution<F>,
    alpha: F,
}

impl<A: Float> TweedieProblem<'_, A> {
    /// Applies normalized sample weights to individual loss or gradient values
    fn apply_sample_weights(values: &mut Array1<A>, weights: &SampleWeights<A>) {
        values.zip_mut_with(&weights.values, |value, &weight| {
            if weight == A::zero() {
                *value = A::zero();
            } else {
                *value *= weight;
            }
        });
    }

    /// Zero-weight observations shouldn't change the regularization strength
    fn normalization_count(&self) -> A {
        let count = match &self.weights {
            Some(weights) => weights.positive_count,
            None => self.y.len(),
        };

        A::cast(count)
    }

    fn ypred(&self, p: &Array1<A>) -> (Array1<A>, Array1<A>, usize) {
        let mut offset = 0;
        let mut intercept = A::from(0.0).unwrap();
        if self.fit_intercept {
            offset = 1;
            intercept = *p.get(0).unwrap();
        }

        let lin_pred = self
            .x
            .view()
            .dot(&p.slice(s![offset..]))
            .mapv(|x| x + intercept);

        (self.link.inverse(&lin_pred), lin_pred, offset)
    }
}

impl<A: Float> CostFunction for TweedieProblem<'_, A> {
    type Param = Array1<A>;
    type Output = A;

    // This function calculates the value of the objective function we are trying
    // to minimize,
    //
    // 0.5 * (deviance(y, ypred) + alpha * |p|_2^2) / n_samples
    //
    // - `p` is the parameter we are optimizing (coefficients and intercept)
    // - `alpha` is the regularization hyperparameter
    //
    // Dividing by the number of samples doesn't change the minimum, but keeps the gradient
    // independent of it: with the plain sum, the first step of L-BFGS (along the gradient, with
    // no curvature information yet) grows with the number of samples, and can overflow the
    // inverse link (`exp`), after which the line search never terminates.
    fn cost(&self, p: &Self::Param) -> std::result::Result<Self::Output, argmin::core::Error> {
        let (ypred, _, offset) = self.ypred(p);

        let deviance = match &self.weights {
            Some(weights) => {
                let mut contributions = self.dist.unit_deviance(self.y, ypred.view())?;
                Self::apply_sample_weights(&mut contributions, weights);
                contributions.sum()
            }
            None => self.dist.deviance(self.y, ypred.view())?,
        };

        let pscaled = p
            .slice(s![offset..])
            .mapv(|x| x * A::from(self.alpha).unwrap());

        let obj = A::from(0.5).unwrap() * (deviance + p.slice(s![offset..]).dot(&pscaled));

        Ok(obj / self.normalization_count())
    }
}

impl<A: Float> Gradient for TweedieProblem<'_, A> {
    type Param = Array1<A>;
    type Gradient = Array1<A>;

    fn gradient(&self, p: &Self::Param) -> std::result::Result<Self::Param, argmin::core::Error> {
        let (ypred, lin_pred, offset) = self.ypred(p);

        let devp;
        let der = self.link.inverse_derviative(&lin_pred);
        let mut contributions = der * self.dist.deviance_derivative(self.y, ypred.view());

        if let Some(weights) = &self.weights {
            Self::apply_sample_weights(&mut contributions, weights);
        }

        if self.fit_intercept {
            devp = concatenate![
                Axis(0),
                array![contributions.sum()],
                contributions.dot(&self.x)
            ];
        } else {
            devp = contributions.dot(&self.x);
        }

        let pscaled = p
            .slice(s![offset..])
            .mapv(|x| x * A::from(self.alpha).unwrap());

        let mut objp = devp.mapv(|x| x * A::from(0.5).unwrap());
        objp.slice_mut(s![offset..]).zip_mut_with(&pscaled, |x, y| {
            *x += *y;
        });

        // The gradient of the cost, divided by the number of samples as well
        Ok(objp / self.normalization_count())
    }
}

/// Generalized Linear Model (GLM) with a Tweedie distribution
///
/// The Regressor can be used to model different GLMs depending on
/// [`power`](TweedieRegressorParams),
/// which determines the underlying distribution.
///
/// | Power  | Distribution           |
/// | ------ | ---------------------- |
/// | 0      | Normal                 |
/// | 1      | Poisson                |
/// | (1, 2) | Compound Poisson Gamma |
/// | 2      | Gamma                  |
/// | 3      | Inverse Gaussian       |
///
/// NOTE: No distribution exists between 0 and 1
///
/// Learn more from sklearn's excellent [User Guide](https://scikit-learn.org/stable/modules/linear_model.html#generalized-linear-regression)
///
/// ## Examples
///
/// Here's an example on how to train a GLM on the `diabetes` dataset
/// ```rust
/// use linfa::traits::{Fit, Predict};
/// use linfa_linear::TweedieRegressor;
/// use linfa::prelude::SingleTargetRegression;
///
/// let dataset = linfa_datasets::diabetes();
/// let model = TweedieRegressor::params().fit(&dataset).unwrap();
/// let pred = model.predict(&dataset);
/// let r2 = pred.r2(&dataset).unwrap();
/// println!("r2 from prediction: {}", r2);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
pub struct TweedieRegressor<A> {
    /// Estimated coefficients for the linear predictor
    pub coef: Array1<A>,
    /// Intercept or bias added to the linear model
    pub intercept: A,
    link: Link,
}

impl<A: Float, D: Data<Elem = A>> PredictInplace<ArrayBase<D, Ix2>, Array1<A>>
    for TweedieRegressor<A>
{
    /// Predict the target
    fn predict_inplace(&self, x: &ArrayBase<D, Ix2>, y: &mut Array1<A>) {
        assert_eq!(
            x.nrows(),
            y.len(),
            "The number of data points must match the number of output targets."
        );

        let ypred = x.dot(&self.coef) + self.intercept;
        *y = self.link.inverse(&ypred);
    }

    fn default_target(&self, x: &ArrayBase<D, Ix2>) -> Array1<A> {
        Array1::zeros(x.nrows())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm::hyperparams::TweedieRegressorParams;
    use approx::assert_abs_diff_eq;
    use linfa::Dataset;
    use ndarray::{array, Array2};

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<TweedieRegressor<f64>>();
        has_autotraits::<TweedieRegressorValidParams<f64>>();
        has_autotraits::<TweedieRegressorParams<f64>>();
    }

    #[test]
    fn test_glm_ignores_zero_weight_outlier() {
        // The first three samples follow y = 2x + 3,
        // The final sample should have no influence on the fitted model.
        let features = array![[-1.0f64], [0.0], [1.0], [1.0]];
        let targets = array![1.0, 3.0, 5.0, 16.0];
        let weights = array![1.0f32, 1.0, 1.0, 0.0];

        let dataset = Dataset::new(features, targets).with_weights(weights);

        let model = TweedieRegressor::params()
            .power(0.0)
            .alpha(0.0)
            .tol(1e-8)
            .fit(&dataset)
            .unwrap();

        assert_abs_diff_eq!(model.coef[0], 2.0, epsilon = 1e-6);
        assert_abs_diff_eq!(model.intercept, 3.0, epsilon = 1e-6);
    }

    #[test]
    fn test_glm_zero_weight_preserves_regularization() {
        let original = Dataset::new(array![[-1.0f64], [1.0]], array![-2.0, 2.0]);

        let weighted = Dataset::new(array![[-1.0f64], [1.0], [100.0]], array![-2.0, 2.0, 500.0])
            .with_weights(array![1.0f32, 1.0, 0.0]);

        let params = TweedieRegressor::params().power(0.0).alpha(1.0).tol(1e-8);

        let original_model = params.fit(&original).unwrap();
        let weighted_model = params.fit(&weighted).unwrap();

        assert_abs_diff_eq!(weighted_model.coef, original_model.coef, epsilon = 1e-6);

        assert_abs_diff_eq!(
            weighted_model.intercept,
            original_model.intercept,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_glm_uniform_weights_match_unweighted_fit() {
        let features = array![[-1.0f64], [0.0], [1.0], [2.0]];
        let targets = array![1.0, 3.0, 2.0, 6.0];
        let dataset = Dataset::new(features, targets);

        let params = TweedieRegressor::params().power(0.0).alpha(0.75).tol(1e-8);

        let unweighted_model = params.fit(&dataset).unwrap();

        for weight in [1.0f32, 5.0] {
            let weights = Array1::from_elem(dataset.records().nrows(), weight);
            let weighted_dataset = dataset.clone().with_weights(weights);
            let weighted_model = params.fit(&weighted_dataset).unwrap();

            assert_abs_diff_eq!(weighted_model.coef, unweighted_model.coef, epsilon = 1e-6);

            assert_abs_diff_eq!(
                weighted_model.intercept,
                unweighted_model.intercept,
                epsilon = 1e-6
            );
        }
    }

    #[test]
    fn test_glm_integer_weights_match_duplicated_samples() {
        let weighted_dataset = Dataset::new(array![[-1.0f64], [0.0], [1.0]], array![1.0, 4.0, 5.0])
            .with_weights(array![1.0f32, 3.0, 2.0]);

        let duplicated_dataset = Dataset::new(
            array![[-1.0f64], [0.0], [0.0], [0.0], [1.0], [1.0]],
            array![1.0, 4.0, 4.0, 4.0, 5.0, 5.0],
        );

        let params = TweedieRegressor::params().power(0.0).alpha(0.0).tol(1e-8);

        let weighted_model = params.fit(&weighted_dataset).unwrap();
        let duplicated_model = params.fit(&duplicated_dataset).unwrap();

        assert_abs_diff_eq!(weighted_model.coef, duplicated_model.coef, epsilon = 1e-6);

        assert_abs_diff_eq!(
            weighted_model.intercept,
            duplicated_model.intercept,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_glm_rescaling_weights_preserves_fit() {
        let features = array![[-1.0f64], [0.0], [1.0], [2.0]];
        let targets = array![1.0, 3.0, 2.0, 6.0];
        let dataset = Dataset::new(features, targets);

        let original_weights = array![1.0f32, 2.0, 0.5, 3.0];
        let scaled_weights = &original_weights * 10.0;

        let original_dataset = dataset.clone().with_weights(original_weights);
        let scaled_dataset = dataset.with_weights(scaled_weights);

        let params = TweedieRegressor::params().power(0.0).alpha(0.75).tol(1e-8);

        let original_model = params.fit(&original_dataset).unwrap();
        let scaled_model = params.fit(&scaled_dataset).unwrap();

        assert_abs_diff_eq!(original_model.coef, scaled_model.coef, epsilon = 1e-6);

        assert_abs_diff_eq!(
            original_model.intercept,
            scaled_model.intercept,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_glm_weighted_fit_f32() {
        let features = array![[-1.0f32], [0.0], [1.0], [1.0]];
        let targets = array![1.0f32, 3.0, 5.0, 16.0];
        let weights = array![1.0f32, 1.0, 1.0, 0.0];

        let dataset = Dataset::new(features, targets).with_weights(weights);

        let model = TweedieRegressor::params()
            .power(0.0)
            .alpha(0.0)
            .tol(1e-5)
            .fit(&dataset)
            .unwrap();

        assert_abs_diff_eq!(model.coef[0], 2.0, epsilon = 1e-4);
        assert_abs_diff_eq!(model.intercept, 3.0, epsilon = 1e-4);
    }

    #[test]
    fn test_glm_rejects_negative_weights() {
        let dataset = Dataset::new(array![[0.0f64], [1.0]], array![1.0, 2.0])
            .with_weights(array![1.0f32, -0.5]);

        let result = TweedieRegressor::params().fit(&dataset);

        assert!(matches!(
            result,
            Err(LinearError::InvalidWeights(weight)) if weight < 0.0
        ));
    }

    #[test]
    fn test_glm_rejects_all_zero_weights() {
        let dataset = Dataset::new(array![[0.0f64], [1.0]], array![1.0, 2.0])
            .with_weights(array![0.0f32, 0.0]);

        let result = TweedieRegressor::params().fit(&dataset);

        assert!(matches!(
            result,
            Err(LinearError::InvalidWeights(weight)) if weight == 0.0
        ));
    }

    #[test]
    fn test_glm_rejects_mismatched_weights_length() {
        let dataset =
            Dataset::new(array![[0.0f64], [1.0]], array![1.0, 2.0]).with_weights(array![1.0f32]);

        let result = TweedieRegressor::params().fit(&dataset);

        assert!(matches!(
            result,
            Err(LinearError::BaseCrate(linfa::Error::MismatchedShapes(1, 2)))
        ));
    }

    #[test]
    fn test_glm_rejects_non_finite_weights() {
        for invalid_weight in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let dataset = Dataset::new(array![[0.0f64], [1.0]], array![1.0, 2.0])
                .with_weights(array![1.0f32, invalid_weight]);

            let result = TweedieRegressor::params().fit(&dataset);

            assert!(matches!(
                result,
                Err(LinearError::InvalidWeights(weight)) if !weight.is_finite()
            ));
        }
    }

    #[test]
    fn test_weighted_target_mean() {
        let targets = array![2.0f64, 4.0, 8.0];
        let weights = [1.0f32, 2.0, 3.0];

        let mean = weighted_target_mean(targets.view(), &weights);

        assert_abs_diff_eq!(mean, 34.0 / 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_weighted_target_mean_ignores_zero_weight() {
        let targets = array![1.0f64, 3.0, 5.0, 16.0];
        let weights = [1.0f32, 1.0, 1.0, 0.0];

        let mean = weighted_target_mean(targets.view(), &weights);

        assert_abs_diff_eq!(mean, 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_weighted_target_mean_uniform_weights() {
        let targets = array![2.0f64, 4.0, 6.0];
        let weights = [5.0f32, 5.0, 5.0];

        let mean = weighted_target_mean(targets.view(), &weights);

        assert_abs_diff_eq!(mean, targets.mean().unwrap(), epsilon = 1e-10);
    }

    #[test]
    fn test_weighted_tweedie_cost_and_gradient() {
        let features = array![[0.0f64], [1.0], [2.0]];
        let targets = array![2.0, 5.0, 11.0];
        let parameters = array![1.0, 2.0];

        for weights in [[1.0f32, 3.0, 0.0], [10.0, 30.0, 0.0]] {
            let problem = TweedieProblem {
                x: features.view(),
                y: targets.view(),
                weights: Some(normalize_sample_weights(&weights)),
                fit_intercept: true,
                link: &Link::Identity,
                dist: TweedieDistribution::new(0.0).unwrap(),
                alpha: 0.75,
            };

            let cost = problem.cost(&parameters).unwrap();
            let gradient = problem.gradient(&parameters).unwrap();

            assert_abs_diff_eq!(cost, 2.375, epsilon = 1e-10);
            assert_abs_diff_eq!(gradient, array![-1.75, -0.75], epsilon = 1e-10);
        }
    }

    /// With many samples, the first step of L-BFGS must not overflow the inverse link: the
    /// objective is scaled by the number of samples. Without that, this fit never terminates.
    #[test]
    fn test_glm_poisson_many_samples() {
        let coef = array![0.5, -0.3, 0.2, 0.1];
        // Deterministic features, uniform-like in [-1, 1)
        let x = Array2::from_shape_fn((2000, 4), |(i, j)| {
            (((i as f64) * 12.9898 + (j as f64) * 78.233).sin() * 43758.5453).fract()
        });
        let y = x.dot(&coef).mapv(|v| (v + 0.2).exp());
        let glm = TweedieRegressor::params()
            .alpha(0.0)
            .power(1.0)
            .link(Link::Log)
            .tol(1e-8)
            .fit(&Dataset::new(x, y))
            .unwrap();
        assert_abs_diff_eq!(glm.intercept, 0.2, epsilon = 1e-4);
        assert_abs_diff_eq!(glm.coef, coef, epsilon = 1e-4);
    }

    /// Checks the analytical gradient against finite differences of the
    /// objective for each supported distribution
    fn check_gradient_matches_cost(weights: Option<&[f32]>, fit_intercept: bool) {
        let x = Array2::from_shape_fn((50, 3), |(i, j)| {
            ((i as f64 * 12.9898 + j as f64 * 78.233).sin() * 43758.5453).fract()
        });

        let y = x.dot(&array![0.3, -0.2, 0.1]).mapv(|v| (v + 0.5).exp());

        let links = [
            (0., Link::Identity),
            (1., Link::Log),
            (1.5, Link::Log),
            (2., Link::Log),
            (3., Link::Log),
        ];

        for (power, link) in links {
            let problem = TweedieProblem {
                x: x.view(),
                y: y.view(),
                weights: weights.map(normalize_sample_weights::<f64>),
                fit_intercept,
                link: &link,
                dist: TweedieDistribution::new(power).unwrap(),
                alpha: 0.1,
            };

            let parameters = if fit_intercept {
                array![0.4, 0.2, -0.1, 0.05]
            } else {
                array![0.2, -0.1, 0.05]
            };

            let h = 1e-6;

            let finite_differences = Array1::from_shape_fn(parameters.len(), |k| {
                let mut upper = parameters.clone();
                let mut lower = parameters.clone();

                upper[k] += h;
                lower[k] -= h;

                (problem.cost(&upper).unwrap() - problem.cost(&lower).unwrap()) / (2.0 * h)
            });

            assert_abs_diff_eq!(
                problem.gradient(&parameters).unwrap(),
                finite_differences,
                epsilon = 1e-6
            );
        }
    }

    #[test]
    fn test_gradient_matches_cost() {
        check_gradient_matches_cost(None, true);
    }

    #[test]
    fn test_weighted_gradient_matches_cost() {
        let weights = [0.0f32, 1.0, 2.0, 0.5, 3.0].repeat(10);

        check_gradient_matches_cost(Some(&weights), true);
    }

    #[test]
    fn test_weighted_gradient_matches_cost_without_intercept() {
        let weights = [0.0f32, 1.0, 2.0, 0.5, 3.0].repeat(10);

        check_gradient_matches_cost(Some(&weights), false);
    }
    macro_rules! test_tweedie {
        ($($name:ident: { power: $power:expr, intercept: $intercept:expr, },)*) => {
            $(
                #[test]
                fn $name() {
                    let coef = array![0.2, -0.1];
                    let mut x: Array2<f64> = array![[1., 1., 1., 1., 1.], [0., 1., 2., 3., 4.]].reversed_axes();
                    let y = x.dot(&coef).mapv(|x| x.exp());

                    let glm = TweedieRegressor::params()
                        .alpha(0.)
                        .power($power)
                        .link(Link::Log)
                        .tol(1e-7)
                        .fit_intercept($intercept);

                    if $intercept {
                        x = x.slice(s![.., 1..]).to_owned();
                        let dataset = Dataset::new(x, y);
                        let glm = glm.fit(&dataset).unwrap();

                        assert_abs_diff_eq!(glm.intercept, coef.get(0).unwrap(), epsilon = 1e-3);
                        assert_abs_diff_eq!(glm.coef, coef.slice(s![1..]), epsilon = 1e-3);
                    } else {
                        let dataset = Dataset::new(x, y);
                        let glm = glm.fit(&dataset).unwrap();

                        assert_abs_diff_eq!(glm.coef, coef, epsilon = 1e-3);
                    }
                }
            )*
        };
    }

    test_tweedie! {
        test_glm_normal1: {
            power: 0.,
            intercept: true,
        },
        test_glm_normal2: {
            power: 0.,
            intercept: false,
        },
        test_glm_poisson1: {
            power: 1.,
            intercept: true,
        },
        test_glm_poisson2: {
            power: 1.,
            intercept: false,
        },
        test_glm_gamma1: {
            power: 2.,
            intercept: true,
        },
        test_glm_gamma2: {
            power: 2.,
            intercept: false,
        },
        test_glm_inverse_gaussian1: {
            power: 3.,
            intercept: true,
        },
        test_glm_inverse_gaussian2: {
            power: 3.,
            intercept: false,
        },
        test_glm_tweedie1: {
            power: 1.5,
            intercept: true,
        },
        test_glm_tweedie2: {
            power: 1.5,
            intercept: false,
        },
    }
}
