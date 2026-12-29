use crate::ols::solve_least_squares;
use crate::{FittedLinearRegression, LinearError, Result};
use linfa::dataset::AsSingleTargets;
use linfa::traits::Fit;
use linfa::{DatasetBase, Float, ParamGuard};
use ndarray::{s, Array1, Array2, ArrayBase, Axis, Data, Ix2};

/// Ridge regression for a single target.
///
/// Fits coefficients `beta` and an optional, unpenalized intercept `b` by minimizing
///
/// `sum(w_i * (y_i - x_i.dot(beta) - b)^2) / sum(w_i) + alpha * ||beta||²`.
///
/// Weights default to one. They must be finite and non-negative, with at
/// least one positive weight. As in elastic net, the loss is averaged, so scaling
/// all sample weights by a positive constant does not change the fit.
/// The solver uses an augmented least-squares system, which remains full rank
/// even with collinear features or more features than samples.
///
/// ```
/// use linfa::{Dataset, traits::{Fit, Predict}};
/// use linfa_linear::Ridge;
/// use ndarray::array;
///
/// let data = Dataset::new(array![[0.], [2.], [4.]], array![1., 5., 9.])
///     .with_weights(array![1., 2., 1.]);
/// let model = Ridge::params().alpha(2.0_f64).fit(&data).unwrap();
/// let prediction = model.predict(&array![[3.]]);
/// assert!((prediction[0] - 6.).abs() < 1e-10);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Ridge<F> {
    alpha: F,
    fit_intercept: bool,
}

/// Unchecked parameters for [`Ridge`].
#[derive(Debug, Clone, PartialEq)]
pub struct RidgeParams<F>(Ridge<F>);

impl<F: Float> Ridge<F> {
    /// Use a penalty of one and fit an intercept by default.
    pub fn params() -> RidgeParams<F> {
        RidgeParams(Self {
            alpha: F::one(),
            fit_intercept: true,
        })
    }
}

impl<F: Float> RidgeParams<F> {
    /// Set a finite, strictly positive L2 penalty.
    pub fn alpha(mut self, alpha: F) -> Self {
        self.0.alpha = alpha;
        self
    }

    /// Choose whether to fit an intercept or force it to zero.
    pub fn with_intercept(mut self, fit_intercept: bool) -> Self {
        self.0.fit_intercept = fit_intercept;
        self
    }
}

impl<F: Float> ParamGuard for RidgeParams<F> {
    type Checked = Ridge<F>;
    type Error = LinearError<F>;

    fn check_ref(&self) -> Result<&Ridge<F>, F> {
        if !self.0.alpha.is_finite() || self.0.alpha <= F::zero() {
            return Err(LinearError::InvalidPenalty(self.0.alpha));
        }
        Ok(&self.0)
    }

    fn check(self) -> Result<Ridge<F>, F> {
        self.check_ref()?;
        Ok(self.0)
    }
}

impl<F: Float, D: Data<Elem = F>, T: AsSingleTargets<Elem = F>>
    Fit<ArrayBase<D, Ix2>, T, LinearError<F>> for Ridge<F>
{
    type Object = FittedLinearRegression<F>;

    fn fit(&self, dataset: &DatasetBase<ArrayBase<D, Ix2>, T>) -> Result<Self::Object, F> {
        let x = dataset.records();
        let y = dataset.as_single_targets();
        let (n, p) = x.dim();
        if n == 0 {
            return Err(LinearError::NotEnoughSamples);
        }
        if y.len() != n {
            return Err(linfa::Error::MismatchedShapes(n, y.len()).into());
        }

        let weights = &dataset.weights;
        let normalized = if weights.is_empty() {
            None
        } else {
            if weights.len() != n {
                return Err(linfa::Error::MismatchedShapes(weights.len(), n).into());
            }
            // Accumulate in f64 because even two finite f32 weights can overflow.
            let mut total = 0.0;
            for &w in weights {
                if w < 0. || !w.is_finite() {
                    return Err(LinearError::InvalidWeights(F::cast(w)));
                }
                total += f64::from(w);
            }
            if total == 0. {
                return Err(LinearError::ZeroWeightSum);
            }
            Some(weights.mapv(|w| F::cast(f64::from(w) / total)))
        };

        let y_mean = if !self.fit_intercept {
            F::zero()
        } else if let Some(w) = &normalized {
            w.dot(&y)
        } else {
            y.mean().unwrap()
        };
        if p == 0 {
            return Ok(FittedLinearRegression {
                intercept: y_mean,
                params: Array1::zeros(0),
            });
        }
        let x_mean = if !self.fit_intercept {
            Array1::zeros(p)
        } else if let Some(w) = &normalized {
            w.dot(x)
        } else {
            x.mean_axis(Axis(0)).unwrap()
        };

        // Augment the centered design with sqrt(n * alpha) I. This avoids
        // forming X^T X and lets both OLS backends use the same system.
        let mut design = Array2::zeros((n + p, p));
        let mut rhs = Array1::zeros(n + p);
        let mut rows = design.slice_mut(s![..n, ..]);
        let mut targets = rhs.slice_mut(s![..n]);
        rows.assign(x);
        targets.assign(&y);
        if self.fit_intercept {
            rows -= &x_mean;
            targets -= y_mean;
        }
        if let Some(mut w) = normalized {
            w.mapv_inplace(|v| (F::cast(n) * v).sqrt());
            targets *= &w;
            rows *= &w.insert_axis(Axis(1));
        }
        design
            .slice_mut(s![n.., ..])
            .diag_mut()
            .fill(F::cast(n).sqrt() * self.alpha.sqrt());
        let params = solve_least_squares(design, rhs)?;
        let intercept = y_mean - x_mean.dot(&params);
        Ok(FittedLinearRegression { intercept, params })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use linfa::{traits::Predict, Dataset};
    use ndarray::array;

    #[test]
    fn matches_scalar_normal_equations() {
        let data = Dataset::new(array![[0.], [2.], [4.]], array![1., 5., 9.]);
        let ridge = Ridge::params().alpha(2_f64);
        // beta = cov(x, y) / (var(x) + alpha).
        let fit = ridge.fit(&data.view()).unwrap();
        assert_abs_diff_eq!(fit.params(), &array![8. / 7.], epsilon = 1e-12);
        assert_abs_diff_eq!(fit.intercept(), 19. / 7., epsilon = 1e-12);

        let weighted = data.with_weights(array![1., 1., 2.]);
        let fit = ridge.fit(&weighted).unwrap();
        assert_abs_diff_eq!(fit.params(), &array![22. / 19.], epsilon = 1e-12);
        assert_abs_diff_eq!(fit.intercept(), 59. / 19., epsilon = 1e-12);

        let fit = ridge.with_intercept(false).fit(&weighted).unwrap();
        assert_abs_diff_eq!(fit.params(), &array![41. / 22.], epsilon = 1e-12);
        assert_eq!(fit.intercept(), 0.);
    }

    #[test]
    fn fits_wide_collinear_design() {
        let x = array![[0_f32, 0., 0.], [2., 2., 2.]];
        let data = Dataset::new(x, array![1., 5.]);
        let fit = Ridge::params().fit(&data).unwrap();
        assert_abs_diff_eq!(fit.params(), &array![0.5, 0.5, 0.5], epsilon = 1e-5);
        assert_abs_diff_eq!(fit.predict(&data), array![1.5, 4.5], epsilon = 1e-5);
    }

    #[test]
    fn empty_feature_set_fits_only_the_intercept() {
        let data =
            Dataset::new(Array2::<f64>::zeros((2, 0)), array![2., 6.]).with_weights(array![1., 3.]);
        let fit = Ridge::params().fit(&data).unwrap();
        assert!(fit.params().is_empty());
        assert_eq!(fit.intercept(), 5.);
        let through_origin = Ridge::params().with_intercept(false).fit(&data).unwrap();
        assert!(through_origin.params().is_empty());
        assert_eq!(through_origin.intercept(), 0.);
    }

    #[test]
    fn uniform_weights_match_unweighted_fit() {
        let data = Dataset::new(array![[0., 2.], [1., 3.], [3., 1.]], array![2., 6., 1.]);
        let ridge = Ridge::params().alpha(1_f64);
        let expected = ridge.fit(&data).unwrap();
        for weight in [1., 7.] {
            let weighted = data.clone().with_weights(Array1::from_elem(3, weight));
            let fit = ridge.fit(&weighted.view()).unwrap();
            assert_abs_diff_eq!(fit.params(), expected.params(), epsilon = 1e-12);
            assert_abs_diff_eq!(fit.intercept(), expected.intercept(), epsilon = 1e-12);
        }
    }

    #[test]
    fn intercept_is_unpenalized() {
        let ridge = Ridge::params().alpha(100_f64);
        let data = Dataset::new(array![[2.], [4.], [6.]], array![2., 7., 4.])
            .with_weights(array![1., 2., 3.]);
        let fit = ridge.fit(&data).unwrap();
        let shifted = data.clone().with_targets(data.targets() + 10.);
        let other = ridge.fit(&shifted).unwrap();
        assert_abs_diff_eq!(fit.params(), other.params(), epsilon = 1e-12);
        assert_abs_diff_eq!(other.intercept(), fit.intercept() + 10., epsilon = 1e-12);

        let constant = ridge.fit(&data.with_targets(array![5., 5., 5.])).unwrap();
        assert_abs_diff_eq!(constant.params(), &array![0.], epsilon = 1e-12);
        assert_abs_diff_eq!(constant.intercept(), 5., epsilon = 1e-12);
    }

    #[test]
    fn zero_weight_ignores_outlier_and_weight_scale_is_irrelevant() {
        let ridge = Ridge::params().alpha(0.5_f64);
        let data = Dataset::new(array![[0.], [1.]], array![2., 6.]);
        let expected = ridge.fit(&data).unwrap();
        let with_outlier = Dataset::new(array![[0.], [1.], [50.]], array![2., 6., -200.]);
        for weight in [1., f32::MAX] {
            let weighted = with_outlier
                .clone()
                .with_weights(array![weight, weight, 0.]);
            let fit = ridge.fit(&weighted).unwrap();
            assert_abs_diff_eq!(fit.params(), expected.params(), epsilon = 1e-12);
            assert_abs_diff_eq!(fit.intercept(), expected.intercept(), epsilon = 1e-12);
        }
    }

    #[test]
    fn rejects_invalid_penalties_and_data() {
        let empty = Dataset::new(Array2::<f64>::zeros((0, 1)), Array1::zeros(0));
        assert!(matches!(
            Ridge::params().fit(&empty),
            Err(LinearError::NotEnoughSamples)
        ));
        let data = Dataset::new(array![[0.], [1.]], array![2., 6.]);
        assert!(matches!(
            Ridge::params().fit(&data.clone().with_targets(array![1.])),
            Err(LinearError::BaseCrate(linfa::Error::MismatchedShapes(2, 1)))
        ));
        for alpha in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(matches!(
                Ridge::params().alpha(alpha).fit(&data),
                Err(LinearError::InvalidPenalty(_))
            ));
        }
        assert!(matches!(
            Ridge::params().fit(&data.with_weights(array![1.])),
            Err(LinearError::BaseCrate(linfa::Error::MismatchedShapes(1, 2)))
        ));
    }

    #[test]
    fn distinguishes_invalid_weights_from_zero_total() {
        let data = Dataset::new(array![[0.], [1.]], array![2., 6.]);
        let ridge = Ridge::<f64>::params();
        for bad in [-1., f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                ridge.fit(&data.clone().with_weights(array![1., bad])),
                Err(LinearError::InvalidWeights(w)) if w == f64::from(bad)
            ));
        }
        assert!(matches!(
            ridge.fit(&data.clone().with_weights(array![f32::NAN, 1.])),
            Err(LinearError::InvalidWeights(w)) if w.is_nan()
        ));
        assert!(matches!(
            ridge.fit(&data.with_weights(array![0., 0.])),
            Err(LinearError::ZeroWeightSum)
        ));
    }
}
