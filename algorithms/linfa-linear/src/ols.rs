//! Ordinary Least Squares
#![allow(non_snake_case)]
use crate::error::{LinearError, Result};
#[cfg(feature = "blas")]
use linfa::dataset::{WithLapack, WithoutLapack};
use linfa::Float;
#[cfg(not(feature = "blas"))]
use linfa_linalg::qr::LeastSquaresQrInto;
use ndarray::{concatenate, s, Array, Array1, Array2, ArrayBase, Axis, Data, Ix1, Ix2};
#[cfg(feature = "blas")]
use ndarray_linalg::LeastSquaresSvdInto;
#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};

use linfa::dataset::{AsSingleTargets, DatasetBase};
use linfa::traits::{Fit, PredictInplace};

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
/// An ordinary and weighted least squares univariate linear regression model.
///
/// Given predictors `x` and responses `y` ordinary least squares linear
/// regression estimates a model of the form
///
/// `y = xW + b`
///
/// by finding a matrix `W` and a vector `b` which minimize the sum of the
/// squared L_2 norms `||y_j - x_jW - b||_2^2` for a dataset
/// `{(x_j, y_j) for j in 1..=n_samples}`. When sample weights `w` are provided,
/// it minimizes the weighted sum of squared residuals `w_j ||y_j - x_jW - b||_2^2`.
///
/// The algorithm is only implemented for _univariate_ regression. This means
/// that `b` and `y` are scalars and `W` is just one column.
///
/// ## Examples
///
/// Here's an example on how to train a linear regression model on the `diabetes` dataset
/// ```rust
/// use linfa::traits::{Fit, Predict};
/// use linfa_linear::LinearRegression;
/// use linfa::prelude::SingleTargetRegression;
///
/// let dataset = linfa_datasets::diabetes();
/// let model = LinearRegression::default().fit(&dataset).unwrap();
/// let pred = model.predict(&dataset);
/// let r2 = pred.r2(&dataset).unwrap();
/// println!("r2 from prediction: {}", r2);
/// ```
pub struct LinearRegression {
    fit_intercept: bool,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
/// A fitted linear regression model which can be used for making predictions.
pub struct FittedLinearRegression<F> {
    pub(crate) intercept: F,
    pub(crate) params: Array1<F>,
}

impl Default for LinearRegression {
    fn default() -> Self {
        LinearRegression::new()
    }
}

/// Configure and fit a linear regression model
impl LinearRegression {
    /// Create a default linear regression model.
    /// By default, an intercept will be fitted.
    pub fn new() -> LinearRegression {
        LinearRegression {
            fit_intercept: true,
        }
    }

    /// Configure the linear regression model to fit an intercept.
    pub fn with_intercept(mut self, intercept: bool) -> Self {
        self.fit_intercept = intercept;
        self
    }
}

impl<F: Float, D: Data<Elem = F>, T: AsSingleTargets<Elem = F>>
    Fit<ArrayBase<D, Ix2>, T, LinearError<F>> for LinearRegression
{
    type Object = FittedLinearRegression<F>;

    /// Fit a linear regression model given a feature matrix `X` and a target
    /// variable `y`. If sample weights are attached to `dataset` via
    /// `.with_weights()`, Weighted Least Squares (WLS) is performed.
    ///
    /// The feature matrix `X` must have shape `(n_samples, n_features)`
    ///
    /// The target variable `y` must have shape `(n_samples)`
    ///
    /// Returns a `FittedLinearRegression` object which contains the fitted
    /// parameters and can be used to `predict` values of the target variable
    /// for new feature values.
    fn fit(&self, dataset: &DatasetBase<ArrayBase<D, Ix2>, T>) -> Result<Self::Object, F> {
        let X = dataset.records();
        let y = dataset.as_single_targets();

        let (n_samples, _) = X.dim();

        // Check that our inputs have compatible shapes
        assert_eq!(y.dim(), n_samples);

        if self.fit_intercept {
            let X = concatenate(Axis(1), &[X.view(), Array2::ones((X.nrows(), 1)).view()]).unwrap();
            let (X, y) = apply_weights(X, y.to_owned(), dataset.weights())?;
            let params: Array1<F> = solve_least_squares(X, y)?;
            let intercept = *params.last().unwrap();
            let params = params.slice(s![..params.len() - 1]).to_owned();
            Ok(FittedLinearRegression { intercept, params })
        } else {
            let (X, y) = apply_weights(X.to_owned(), y.to_owned(), dataset.weights())?;

            Ok(FittedLinearRegression {
                intercept: F::cast(0),
                params: solve_least_squares(X, y)?,
            })
        }
    }
}

fn apply_weights<F: Float>(
    mut X: Array2<F>,
    mut y: Array1<F>,
    weights: Option<&[f32]>,
) -> Result<(Array2<F>, Array1<F>), F> {
    if let Some(weights) = weights {
        let n_samples = X.nrows();
        if weights.len() != n_samples {
            return Err(linfa::Error::MismatchedShapes(weights.len(), n_samples).into());
        }
        for (i, (&w, mut row)) in weights.iter().zip(X.rows_mut()).enumerate() {
            let w_f = F::cast(w);
            if w_f < F::zero() {
                return Err(LinearError::InvalidWeights(w_f));
            }
            let sqrt_w = w_f.sqrt();
            row.mapv_inplace(|v| v * sqrt_w);
            y[i] *= sqrt_w;
        }
    }
    Ok((X, y))
}

/// Find the b that minimizes the 2-norm of X b - y
/// by using the least_squares solver from ndarray-linalg
pub(crate) fn solve_least_squares<F>(
    mut X: Array<F, Ix2>,
    mut y: Array<F, Ix1>,
) -> Result<Array1<F>, F>
where
    F: Float,
{
    // ensure that B = C
    let (X, y) = (X.view_mut(), y.view_mut());

    #[cfg(not(feature = "blas"))]
    let out = X
        .least_squares_into(y.insert_axis(Axis(1)))?
        .remove_axis(Axis(1));
    #[cfg(feature = "blas")]
    let out = X
        .with_lapack()
        .least_squares_into(y.with_lapack())
        .map(|x| x.solution)?
        .without_lapack();
    Ok(out)
}

/// View the fitted parameters and make predictions with a fitted
/// linear regresssion model.
impl<F: Float> FittedLinearRegression<F> {
    /// Get the fitted parameters
    pub fn params(&self) -> &Array1<F> {
        &self.params
    }

    /// Get the fitted intercept, 0. if no intercept was fitted
    pub fn intercept(&self) -> F {
        self.intercept
    }
}

impl<F: Float, D: Data<Elem = F>> PredictInplace<ArrayBase<D, Ix2>, Array1<F>>
    for FittedLinearRegression<F>
{
    /// Given an input matrix `X`, with shape `(n_samples, n_features)`,
    /// `predict` returns the target variable according to linear model
    /// learned from the training data distribution.
    fn predict_inplace(&self, x: &ArrayBase<D, Ix2>, y: &mut Array1<F>) {
        assert_eq!(
            x.nrows(),
            y.len(),
            "The number of data points must match the number of output targets."
        );

        *y = x.dot(&self.params) + self.intercept;
    }

    fn default_target(&self, x: &ArrayBase<D, Ix2>) -> Array1<F> {
        Array1::zeros(x.nrows())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use linfa::{traits::Predict, Dataset};
    use ndarray::array;

    #[test]
    fn fits_weighted_least_squares_with_outlier() {
        let dataset = Dataset::new(array![[0f64], [1.], [2.]], array![1., 3., 1000.])
            .with_weights(array![1.0f32, 1.0f32, 0.0f32]);

        let lin_reg = LinearRegression::new();
        let model = lin_reg.fit(&dataset).unwrap();

        assert_abs_diff_eq!(model.params(), &array![2.0], epsilon = 1e-10);
        assert_abs_diff_eq!(model.intercept(), &1.0, epsilon = 1e-10);
    }

    #[test]
    fn fits_weighted_least_squares_without_intercept() {
        // Without intercept, passing through origin
        // Point (1, 1) and Point (2, 8)
        // If unweighted: min (b - 1)^2 + (2b - 8)^2 => 2(b - 1) + 4(2b - 8) = 0 => 10b - 34 = 0 => b = 3.4
        // If weights are [1.0, 0.0]: b = 1.0
        // If weights are [0.0, 1.0]: b = 4.0
        let data = array![[1f64], [2.]];
        let targets = array![1., 8.];

        let model_unweighted = LinearRegression::new()
            .with_intercept(false)
            .fit(&Dataset::new(data.clone(), targets.clone()))
            .unwrap();
        assert_abs_diff_eq!(model_unweighted.params(), &array![3.4], epsilon = 1e-10);

        let model_w0 = LinearRegression::new()
            .with_intercept(false)
            .fit(&Dataset::new(data.clone(), targets.clone()).with_weights(array![1.0, 0.0]))
            .unwrap();
        assert_abs_diff_eq!(model_w0.params(), &array![1.0], epsilon = 1e-10);

        let model_w1 = LinearRegression::new()
            .with_intercept(false)
            .fit(&Dataset::new(data, targets).with_weights(array![0.0, 1.0]))
            .unwrap();
        assert_abs_diff_eq!(model_w1.params(), &array![4.0], epsilon = 1e-10);
    }

    #[test]
    fn fits_weighted_least_squares_uniform_weights_matches_unweighted() {
        let dataset_unweighted = Dataset::new(array![[0f64], [1.], [2.]], array![1., 2., 4.]);
        let dataset_weighted = dataset_unweighted
            .clone()
            .with_weights(array![5.0f32, 5.0f32, 5.0f32]);

        let model1 = LinearRegression::new().fit(&dataset_unweighted).unwrap();
        let model2 = LinearRegression::new().fit(&dataset_weighted).unwrap();

        assert_abs_diff_eq!(model1.params(), model2.params(), epsilon = 1e-10);
        assert_abs_diff_eq!(model1.intercept(), model2.intercept(), epsilon = 1e-10);
    }

    #[test]
    fn fits_weighted_least_squares_rejects_negative_weights() {
        let dataset = Dataset::new(array![[0f64], [1.]], array![1., 2.])
            .with_weights(array![1.0f32, -0.5f32]);

        let res = LinearRegression::new().fit(&dataset);
        assert!(matches!(res, Err(LinearError::InvalidWeights(w)) if w < 0.0));
    }

    #[test]
    fn fits_weighted_least_squares_rejects_mismatched_weights_len() {
        let dataset =
            Dataset::new(array![[0f64], [1.]], array![1., 2.]).with_weights(array![1.0f32]);

        let res = LinearRegression::new().fit(&dataset);
        assert!(matches!(
            res,
            Err(LinearError::BaseCrate(linfa::Error::MismatchedShapes(1, 2)))
        ));
    }

    #[test]
    fn fits_weighted_least_squares_multivariate() {
        let x = array![
            [1.0f64, 2.0],
            [2.0, 0.0],
            [0.0, 1.0],
            [3.0, 4.0],
            [10.0, 20.0],
            [-5.0, 15.0]
        ];
        let y = array![1.0, 9.0, 2.0, -1.0, 9999.0, -8888.0];
        let weights = array![1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0];

        let dataset = Dataset::new(x, y).with_weights(weights);
        let model = LinearRegression::new().fit(&dataset).unwrap();

        assert_abs_diff_eq!(model.params(), &array![2.0, -3.0], epsilon = 1e-10);
        assert_abs_diff_eq!(model.intercept(), &5.0, epsilon = 1e-10);
    }

    #[test]
    fn fits_weighted_least_squares_f32() {
        let dataset = Dataset::new(array![[0.0f32], [1.0], [2.0]], array![1.0f32, 3.0, 500.0])
            .with_weights(array![1.0f32, 1.0, 0.0]);

        let model = LinearRegression::new().fit(&dataset).unwrap();

        assert_abs_diff_eq!(model.params(), &array![2.0f32], epsilon = 1e-5);
        assert_abs_diff_eq!(model.intercept(), &1.0f32, epsilon = 1e-5);
    }

    #[test]
    fn fits_weighted_least_squares_normal_equations_optimality() {
        let x = array![
            [1.0f64, 2.0],
            [2.0, 1.5],
            [3.0, 0.5],
            [4.0, 3.2],
            [5.0, 2.1]
        ];
        let y = array![2.5f64, 3.1, 4.8, 6.2, 7.9];
        let weights = array![0.5f32, 1.8, 3.2, 0.7, 2.4];

        let dataset = Dataset::new(x.clone(), y.clone()).with_weights(weights.clone());
        let model = LinearRegression::new().fit(&dataset).unwrap();

        let preds = model.predict(&x);
        let residuals = &y - &preds;

        let mut intercept_grad = 0.0;
        for (&w, &r) in weights.iter().zip(residuals.iter()) {
            intercept_grad += (w as f64) * r;
        }
        assert_abs_diff_eq!(intercept_grad, 0.0, epsilon = 1e-10);

        for j in 0..x.ncols() {
            let mut feat_grad = 0.0;
            for (i, (&w, &r)) in weights.iter().zip(residuals.iter()).enumerate() {
                feat_grad += (w as f64) * r * x[[i, j]];
            }
            assert_abs_diff_eq!(feat_grad, 0.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn fits_weighted_least_squares_dataset_view() {
        let dataset = Dataset::new(array![[0.0f64], [1.0], [2.0]], array![1.0, 3.0, 1000.0])
            .with_weights(array![1.0f32, 1.0, 0.0]);

        let dataset_view = dataset.view();
        let model = LinearRegression::new().fit(&dataset_view).unwrap();

        assert_abs_diff_eq!(model.params(), &array![2.0], epsilon = 1e-10);
        assert_abs_diff_eq!(model.intercept(), &1.0, epsilon = 1e-10);
    }

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<FittedLinearRegression<f64>>();
        has_autotraits::<LinearRegression>();
        has_autotraits::<LinearError<f64>>();
    }

    #[test]
    fn fits_a_line_through_two_dots() {
        let lin_reg = LinearRegression::new();
        let dataset = Dataset::new(array![[0f64], [1.]], array![1., 2.]);
        let model = lin_reg.fit(&dataset).unwrap();
        let result = model.predict(dataset.records());

        assert_abs_diff_eq!(result, &array![1., 2.], epsilon = 1e-12);
    }

    /// When `with_intercept` is set to false, the
    /// fitted line runs through the origin. For a perfect
    /// fit we only need to provide one point.
    #[test]
    fn without_intercept_fits_line_through_origin() {
        let lin_reg = LinearRegression::new().with_intercept(false);
        let dataset = Dataset::new(array![[1.]], array![1.]);
        let model = lin_reg.fit(&dataset).unwrap();
        let result = model.predict(&array![[0.], [1.]]);

        assert_abs_diff_eq!(result, &array![0., 1.], epsilon = 1e-12);
    }

    /// We can't fit a line through two points without fitting the
    /// intercept in general. In this case we should find the solution
    /// that minimizes the squares. Fitting a line with intercept through
    /// the points (-1, 1), (1, 1) has the least-squares solution
    /// f(x) = 0
    #[test]
    fn fits_least_squares_line_through_two_dots() {
        let lin_reg = LinearRegression::new().with_intercept(false);
        let dataset = Dataset::new(array![[-1.], [1.]], array![1., 1.]);
        let model = lin_reg.fit(&dataset).unwrap();
        let result = model.predict(dataset.records());

        assert_abs_diff_eq!(result, &array![0., 0.], epsilon = 1e-12);
    }

    /// We can't fit a line through three points in general
    /// - in this case we should find the solution that minimizes
    ///   the squares. Fitting a line with intercept through the
    ///   points (0, 0), (1, 0), (2, 2) has the least-squares solution
    ///   f(x) = -1./3. + x
    #[test]
    fn fits_least_squares_line_through_three_dots() {
        let lin_reg = LinearRegression::new();
        let dataset = Dataset::new(array![[0.], [1.], [2.]], array![0., 0., 2.]);
        let model = lin_reg.fit(&dataset).unwrap();
        let actual = model.predict(dataset.records());

        assert_abs_diff_eq!(actual, array![-1. / 3., 2. / 3., 5. / 3.], epsilon = 1e-12);
    }

    /// Check that the linear regression prefectly fits three datapoints for
    /// the model
    /// f(x) = (x + 1)^2 = x^2 + 2x + 1
    #[test]
    fn fits_three_parameters_through_three_dots() {
        let lin_reg = LinearRegression::new();
        let dataset = Dataset::new(array![[0f64, 0.], [1., 1.], [2., 4.]], array![1., 4., 9.]);
        let model = lin_reg.fit(&dataset).unwrap();

        assert_abs_diff_eq!(model.params(), &array![2., 1.], epsilon = 1e-12);
        assert_abs_diff_eq!(model.intercept(), &1., epsilon = 1e-12);
    }

    /// Check that the linear regression prefectly fits four datapoints for
    /// the model
    /// f(x) = (x + 1)^3 = x^3 + 3x^2 + 3x + 1
    #[test]
    fn fits_four_parameters_through_four_dots() {
        let lin_reg = LinearRegression::new();
        let dataset = Dataset::new(
            array![[0f64, 0., 0.], [1., 1., 1.], [2., 4., 8.], [3., 9., 27.]],
            array![1., 8., 27., 64.],
        );
        let model = lin_reg.fit(&dataset).unwrap();

        assert_abs_diff_eq!(model.params(), &array![3., 3., 1.], epsilon = 1e-12);
        assert_abs_diff_eq!(model.intercept(), &1., epsilon = 1e-12);
    }

    /// Check that the linear regression prefectly fits three datapoints for
    /// the model
    /// f(x) = (x + 1)^2 = x^2 + 2x + 1
    #[test]
    fn fits_three_parameters_through_three_dots_f32() {
        let lin_reg = LinearRegression::new();
        let dataset = Dataset::new(array![[0f64, 0.], [1., 1.], [2., 4.]], array![1., 4., 9.]);
        let model = lin_reg.fit(&dataset).unwrap();

        assert_abs_diff_eq!(model.params(), &array![2., 1.], epsilon = 1e-4);
        assert_abs_diff_eq!(model.intercept(), &1., epsilon = 1e-6);
    }

    ///// Check that the linear regression prefectly fits four datapoints for
    ///// the model
    ///// f(x) = (x + 1)^3 = x^3 + 3x^2 + 3x + 1
    ///// when normalization is enabled
    //#[test]
    //fn fits_four_parameters_through_four_dots_with_normalization() {
    //let lin_reg = LinearRegression::new().with_intercept_and_normalize();
    //let dataset = Dataset::new(
    //array![[0f64, 0., 0.], [1., 1., 1.], [2., 4., 8.], [3., 9., 27.]],
    //array![1., 8., 27., 64.],
    //);
    //let model = lin_reg.fit(&dataset).unwrap();

    //assert_abs_diff_eq!(model.params(), &array![3., 3., 1.], epsilon = 1e-12);
    //assert_abs_diff_eq!(model.intercept(), 1., epsilon = 1e-12);
    //}

    ///// Check that the linear regression model works with both owned and view
    ///// representations of arrays
    //#[test]
    //fn works_with_viewed_and_owned_representations() {
    //let lin_reg = LinearRegression::new().with_intercept_and_normalize();
    //let dataset = Dataset::new(
    //array![[0., 0., 0.], [1., 1., 1.], [2., 4., 8.], [3., 9., 27.]],
    //array![1., 8., 27., 64.],
    //);
    //let dataset_view = dataset.view();

    //let model1 = lin_reg.fit(&dataset).expect("can't fit owned arrays");
    //let model2 = lin_reg
    //.fit(&dataset_view)
    //.expect("can't fit feature view with owned target");

    //assert_eq!(model1.params(), model2.params());
    //assert_abs_diff_eq!(model1.intercept(), model2.intercept());
    //}
}
