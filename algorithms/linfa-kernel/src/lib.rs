//! ## Kernel methods
//!
//! Kernel methods are a class of algorithms for pattern analysis, whose best known member is the
//! [support vector machine](https://en.wikipedia.org/wiki/Support_vector_machine). They owe their name to the kernel functions,
//! which maps the features to some higher-dimensional target space. Common examples for kernel
//! functions are the radial basis function (euclidean distance) or polynomial kernels.
//!
//! ## Current State
//!
//! linfa-kernel currently provides an implementation of kernel methods for RBF and polynomial kernels,
//! with sparse or dense representation. Further a k-neighbour approximation allows to reduce the kernel
//! matrix size.
//!
//! Low-rank kernel approximation are currently missing, but are on the roadmap. Examples for these are the
//! [Nyström approximation](https://www.jmlr.org/papers/volume6/drineas05a/drineas05a.pdf) or [Quasi Random Fourier Features](http://www-personal.umich.edu/~aniketde/processed_md/Stats608_Aniketde.pdf).

pub mod inner;
mod sparse;

use std::any::TypeId;

pub use inner::{Inner, KernelInner};
use linfa_nn::CommonNearestNeighbour;
use linfa_nn::NearestNeighbour;
use ndarray::prelude::*;
use ndarray::Data;
#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};
use sprs::{CsMat, CsMatView};

use linfa::{
    dataset::AsTargets, dataset::DatasetBase, dataset::FromTargetArray, dataset::Records,
    traits::Transformer, Float,
};

/// Kernel representation, can be either dense or sparse
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum KernelType {
    Dense,
    /// A sparse kernel requires to define a number of neighbours
    /// between 1 and the total number of samples in input minus one.
    Sparse(usize),
}

/// A generic kernel
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Debug, Clone, PartialEq)]
pub struct KernelBase<K1: Inner, K2: Inner>
where
    K1::Elem: Float,
    K2::Elem: Float,
{
    #[cfg_attr(
        feature = "serde",
        serde(bound(
            serialize = "KernelInner<K1, K2>: Serialize",
            deserialize = "KernelInner<K1, K2>: Deserialize<'de>"
        ))
    )]
    pub inner: KernelInner<K1, K2>,
    #[cfg_attr(
        feature = "serde",
        serde(bound(
            serialize = "KernelMethod<K1::Elem>: Serialize",
            deserialize = "KernelMethod<K1::Elem>: Deserialize<'de>"
        ))
    )]
    /// The inner product that will be used by the kernel
    pub method: KernelMethod<K1::Elem>,
}

/// Type definition of Kernel that owns its inner matrix
pub type Kernel<F> = KernelBase<Array2<F>, CsMat<F>>;
/// Type definition of Kernel that borrows its inner matrix
pub type KernelView<'a, F> = KernelBase<ArrayView2<'a, F>, CsMatView<'a, F>>;

impl<F: Float, K1: Inner<Elem = F>, K2: Inner<Elem = F>> KernelBase<K1, K2> {
    /// Whether the kernel is a linear kernel
    ///
    /// ## Returns
    ///
    /// - `true`: if the kernel is linear
    /// - `false`: otherwise
    pub fn is_linear(&self) -> bool {
        self.method.is_linear()
    }

    /// Generates the default set of parameters for building a kernel.
    /// Use this to initialize a set of parameters to be customized using `KernelParams`'s methods
    pub fn params() -> KernelParams<F, CommonNearestNeighbour> {
        Self::params_with_nn(CommonNearestNeighbour::KdTree)
    }

    /// Generate parameters with a specific nearest neighbour algorithm
    pub fn params_with_nn<N: NearestNeighbour>(nn_algo: N) -> KernelParams<F, N> {
        KernelParams {
            kind: KernelType::Dense,
            method: KernelMethod::Gaussian(F::cast(0.5)),
            nn_algo,
        }
    }

    /// Performs the matrix product between the kernel matrix
    /// and the input
    ///
    /// ## Parameters
    ///
    /// - `rhs`: The matrix on the right-hand side of the multiplication
    ///
    /// ## Returns
    ///
    /// A new matrix containing the matrix product between the kernel
    /// and `rhs`
    ///
    /// ## Panics
    ///
    /// If the shapes of kernel and `rhs` are not compatible for multiplication
    pub fn dot(&self, rhs: &ArrayView2<F>) -> Array2<F> {
        match &self.inner {
            KernelInner::Dense(inn) => inn.dot(rhs),
            KernelInner::Sparse(inn) => inn.dot(rhs),
        }
    }

    /// Sums all elements in the same row of the kernel matrix
    ///
    /// ## Returns
    ///
    /// A new array with the sum of all the elements in each row
    pub fn sum(&self) -> Array1<F> {
        match &self.inner {
            KernelInner::Dense(inn) => inn.sum(),
            KernelInner::Sparse(inn) => inn.sum(),
        }
    }

    /// Gives the size of the side of the square kernel matrix
    pub fn size(&self) -> usize {
        match &self.inner {
            KernelInner::Dense(inn) => inn.size(),
            KernelInner::Sparse(inn) => inn.size(),
        }
    }

    /// Getter for a column of the kernel matrix
    ///
    /// ## Params
    ///
    /// - `i`: the index of the column
    ///
    /// ## Returns
    ///
    /// The i-th column of the kernel matrix, stored as a `Vec`
    ///
    /// ## Panics
    ///
    /// If `i` is out of bounds
    pub fn column(&self, i: usize) -> Vec<F> {
        match &self.inner {
            KernelInner::Dense(inn) => inn.column(i),
            KernelInner::Sparse(inn) => inn.column(i),
        }
    }

    /// Getter for the data in the upper triangle of the kernel
    /// matrix
    ///
    /// ## Returns
    ///
    /// A copy of all elements in the upper triangle of the kernel
    /// matrix, stored in a `Vec`
    pub fn to_upper_triangle(&self) -> Vec<F> {
        match &self.inner {
            KernelInner::Dense(inn) => inn.to_upper_triangle(),
            KernelInner::Sparse(inn) => inn.to_upper_triangle(),
        }
    }

    /// Getter for the elements in the diagonal of the kernel matrix
    ///
    /// ## Returns
    ///
    /// A new array containing the copy of all elements in the diagonal fo
    /// the kernel matrix
    pub fn diagonal(&self) -> Array1<F> {
        match &self.inner {
            KernelInner::Dense(inn) => inn.diagonal(),
            KernelInner::Sparse(inn) => inn.diagonal(),
        }
    }
}

impl<'a, F: Float> Kernel<F> {
    pub fn new<N: NearestNeighbour>(
        dataset: ArrayView2<'a, F>,
        params: &KernelParams<F, N>,
    ) -> Kernel<F> {
        let inner = match params.kind {
            KernelType::Dense => KernelInner::Dense(dense_from_fn(&dataset, &params.method)),
            KernelType::Sparse(k) => {
                KernelInner::Sparse(sparse_from_fn(&dataset, k, &params.method, &params.nn_algo))
            }
        };

        Kernel {
            inner,
            method: params.method.clone(),
        }
    }

    /// Gives a KernelView which has a view on the original kernel's inner matrix
    pub fn view(&'a self) -> KernelView<'a, F> {
        KernelView {
            inner: match &self.inner {
                KernelInner::Dense(inn) => KernelInner::Dense(inn.view()),
                KernelInner::Sparse(inn) => KernelInner::Sparse(inn.view()),
            },
            method: self.method.clone(),
        }
    }
}

impl<F: Float> KernelView<'_, F> {
    pub fn to_owned(&self) -> Kernel<F> {
        Kernel {
            inner: match &self.inner {
                KernelInner::Dense(inn) => KernelInner::Dense(inn.to_owned()),
                KernelInner::Sparse(inn) => KernelInner::Sparse(inn.to_owned()),
            },
            method: self.method.clone(),
        }
    }
}

impl<F: Float, K1: Inner<Elem = F>, K2: Inner<Elem = F>> Records for KernelBase<K1, K2> {
    type Elem = F;

    fn nsamples(&self) -> usize {
        self.size()
    }

    fn nfeatures(&self) -> usize {
        self.size()
    }
}

/// The inner product definition used by a kernel.
///
/// There are three methods available:
///
/// - Gaussian(eps):  `d(x, x') = exp(-norm(x - x')/eps) `
/// - Linear: `d(x, x') = <x, x'>`
/// - Polynomial(constant, degree):  `d(x, x') = (<x, x'> + costant)^(degree)`
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Debug, Clone, PartialEq)]
pub enum KernelMethod<F> {
    /// Gaussian(eps): exp(-norm(x - x')/eps)
    Gaussian(F),
    /// Euclidean inner product
    Linear,
    /// Polynomial(constant, degree):  ` (<x, x'> + costant)^(degree)`
    Polynomial(F, F),
}

impl<F: Float> KernelMethod<F> {
    pub fn distance(&self, a: ArrayView1<F>, b: ArrayView1<F>) -> F {
        match *self {
            KernelMethod::Gaussian(eps) => gaussian_exp_scalar(gaussian_exponent(a, b, eps)),
            KernelMethod::Linear => a.dot(&b),
            KernelMethod::Polynomial(c, d) => (a.dot(&b) + c).powf(d),
        }
    }

    pub fn is_linear(&self) -> bool {
        matches!(*self, KernelMethod::Linear)
    }
}

/// Defines the set of parameters needed to build a kernel
#[derive(Debug, Clone, PartialEq)]
pub struct KernelParams<F, N = CommonNearestNeighbour> {
    /// Whether to construct a dense or sparse kernel
    kind: KernelType,
    /// The inner product used by the kernel
    method: KernelMethod<F>,
    /// Nearest neighbour algorithm for calculating adjacency matrices
    nn_algo: N,
}

impl<F, N> KernelParams<F, N> {
    /// Setter for `method`, the inner product used by the kernel
    pub fn method(mut self, method: KernelMethod<F>) -> Self {
        self.method = method;
        self
    }

    /// Setter for `kind`, whether to construct a dense or sparse kernel
    pub fn kind(mut self, kind: KernelType) -> Self {
        self.kind = kind;
        self
    }

    /// Setter for `nn_algo`, nearest neighbour algorithm for calculating adjacency matrices
    pub fn nn_algo(mut self, nn_algo: N) -> Self {
        self.nn_algo = nn_algo;
        self
    }
}

impl<F: Float, N: NearestNeighbour> Transformer<&Array2<F>, Kernel<F>> for KernelParams<F, N> {
    /// Builds a kernel from a view of the input data.
    ///
    /// ## Parameters
    ///
    /// - `x`: view of a matrix of records (#records, #features)
    ///
    /// A kernel build from `x` according to the parameters on which
    /// this method is called
    ///
    /// ## Panics
    ///
    /// If the kernel type is `Sparse` and the number of neighbors specified is
    /// not between 1 and #records-1
    fn transform(&self, x: &Array2<F>) -> Kernel<F> {
        Kernel::new(x.view(), self)
    }
}

impl<'a, F: Float, N: NearestNeighbour> Transformer<ArrayView2<'a, F>, Kernel<F>>
    for KernelParams<F, N>
{
    /// Builds a kernel from a view of the input data.
    ///
    /// ## Parameters
    ///
    /// - `x`: view of a matrix of records (#records, #features)
    ///
    /// A kernel build from `x` according to the parameters on which
    /// this method is called
    ///
    /// ## Panics
    ///
    /// If the kernel type is `Sparse` and the number of neighbors specified is
    /// not between 1 and #records-1
    fn transform(&self, x: ArrayView2<'a, F>) -> Kernel<F> {
        Kernel::new(x, self)
    }
}

impl<'a, F: Float, N: NearestNeighbour> Transformer<&ArrayView2<'a, F>, Kernel<F>>
    for KernelParams<F, N>
{
    /// Builds a kernel from a view of the input data.
    ///
    /// ## Parameters
    ///
    /// - `x`: view of a matrix of records (#records, #features)
    ///
    /// A kernel build from `x` according to the parameters on which
    /// this method is called
    ///
    /// ## Panics
    ///
    /// If the kernel type is `Sparse` and the number of neighbors specified is
    /// not between 1 and #records-1
    fn transform(&self, x: &ArrayView2<'a, F>) -> Kernel<F> {
        Kernel::new(*x, self)
    }
}

impl<F: Float, T: AsTargets, N: NearestNeighbour>
    Transformer<DatasetBase<Array2<F>, T>, DatasetBase<Kernel<F>, T>> for KernelParams<F, N>
{
    /// Builds a new Dataset with the kernel as the records and the same targets as the input one.
    ///
    /// It takes ownership of the original dataset.
    ///
    /// ## Parameters
    ///
    /// - `x`: A dataset with a matrix of records (#records, #features) and any targets
    ///
    /// ## Returns
    ///
    /// A new dataset with:
    ///  - records: a kernel build from `x.records()` according to the parameters on which
    ///    this method is called
    ///  - targets: same as `x.targets()`
    ///
    /// ## Panics
    ///
    /// If the kernel type is `Sparse` and the number of neighbors specified is
    /// not between 1 and #records-1
    fn transform(&self, x: DatasetBase<Array2<F>, T>) -> DatasetBase<Kernel<F>, T> {
        let kernel = Kernel::new(x.records.view(), self);
        DatasetBase::new(kernel, x.targets)
    }
}

impl<'a, F: Float, L: 'a, T: AsTargets<Elem = L> + FromTargetArray<'a>, N: NearestNeighbour>
    Transformer<&'a DatasetBase<Array2<F>, T>, DatasetBase<Kernel<F>, T::View>>
    for KernelParams<F, N>
{
    /// Builds a new Dataset with the kernel as the records and the same targets as the input one.
    ///
    /// ## Parameters
    ///
    /// - `x`: A dataset with a matrix of records (#records, #features) and any targets
    ///
    /// ## Returns
    ///
    /// A new dataset with:
    ///  - records: a kernel build from `x.records()` according to the parameters on which
    ///    this method is called
    ///  - targets: same as `x.targets()`
    ///
    /// ## Panics
    ///
    /// If the kernel type is `Sparse` and the number of neighbors specified is
    /// not between 1 and #records-1
    fn transform(&self, x: &'a DatasetBase<Array2<F>, T>) -> DatasetBase<Kernel<F>, T::View> {
        let kernel = Kernel::new(x.records.view(), self);
        DatasetBase::new(kernel, T::new_targets_view(x.as_targets()))
    }
}

// lifetime 'b allows the kernel to borrow the underlying data
// for a possibly shorter time than 'a, useful in fold_fit
impl<
        'a,
        'b,
        F: Float,
        L: 'b,
        T: AsTargets<Elem = L> + FromTargetArray<'b>,
        N: NearestNeighbour,
    > Transformer<&'b DatasetBase<ArrayView2<'a, F>, T>, DatasetBase<Kernel<F>, T::View>>
    for KernelParams<F, N>
{
    /// Builds a new Dataset with the kernel as the records and the same targets as the input one.
    ///
    /// ## Parameters
    ///
    /// - `x`: A dataset with a matrix of records (##records, ##features) and any targets
    ///
    /// ## Returns
    ///
    /// A new dataset with:
    ///  - records: a kernel build from `x.records()` according to the parameters on which
    ///    this method is called
    ///  - targets: a slice of `x.targets()`
    ///
    /// ## Panics
    ///
    /// If the kernel type is `Sparse` and the number of neighbors specified is
    /// not between 1 and ##records-1
    fn transform(
        &self,
        x: &'b DatasetBase<ArrayView2<'a, F>, T>,
    ) -> DatasetBase<Kernel<F>, T::View> {
        let kernel = Kernel::new(x.records.view(), self);

        DatasetBase::new(kernel, T::new_targets_view(x.as_targets()))
    }
}

/// Precomputed `-1.0 / eps` when multiplying by it is safe from spurious overflow or underflow.
///
/// Falls back to `None` (direct `-distance / eps`) for subnormal `eps`, `eps == 0`, `NaN`, or
/// huge finite `eps` whose reciprocal underflows to zero. Shared by `gaussian_exponent` and
/// `dense_gaussian` so both paths stay bit-identical for every `eps`.
#[inline]
fn inv_neg_eps_if_usable<F: Float>(eps: F) -> Option<F> {
    let inv = -F::one() / eps;
    if inv.is_finite() && (inv != F::zero() || eps.is_infinite()) {
        Some(inv)
    } else {
        None
    }
}

/// The exponent of the Gaussian kernel, `-‖a - b‖² / eps`.
#[inline]
fn gaussian_exponent<F: Float>(a: ArrayView1<F>, b: ArrayView1<F>, eps: F) -> F {
    let distance = match (a.as_slice(), b.as_slice()) {
        // Contiguous rows, the usual case: a plain slice loop compiles to a tight body whatever
        // the surrounding code, where ndarray's strided iterators do not reliably. Same order
        // of summation, so the same result.
        (Some(a), Some(b)) => a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x - *y) * (*x - *y))
            .sum::<F>(),
        _ => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (*x - *y) * (*x - *y))
            .sum::<F>(),
    };

    match inv_neg_eps_if_usable(eps) {
        Some(inv) => distance * inv,
        None => -distance / eps,
    }
}

// ============================================================================
// Cody-Waite + degree-13 Estrin FMA binary64 `exp` (scalar and AVX2+FMA batch)
// ============================================================================
//
// Range reduction:
//   x = q * ln(2) + r,  with q = round_to_nearest_even(x / ln(2)) and |r| <= ln(2)/2.
//
// Constants:
//   - EXP64_INV_LN2 = fl(1 / ln(2)) = 0x3ff7_1547_652b_82fe
//   - EXP64_MAGIC   = 1.5 * 2^52    = 0x4338_0000_0000_0000
//       Adding MAGIC to x * INV_LN2 rounds to nearest-even integer q for |q| < 2^51 and places
//       q in the low bits of the IEEE-754 significand (two's-complement offset from MAGIC_I64).
//   - Two-part Cody-Waite split of -ln(2) (~90 bits combined):
//       EXP64_NEG_LN2_HI = 0xbfe6_2e42_fefa_0000 (top 37 bits, 16 trailing zeros so q * HI is
//       exact for all |q| <= 1075),
//       EXP64_NEG_LN2_LO = 0xbd7c_f79a_bc9e_3b3a = fl(-ln(2) - EXP64_NEG_LN2_HI).
//   - Degree-13 Taylor polynomial for exp(r) - 1 = r + r^2 * sum_{k=0}^{11} (r^k / (k + 2)!),
//     evaluated in Estrin FMA form. On |r| <= ln(2)/2 ≈ 0.346574, the truncation remainder is
//     |r|^14 / 14! <= 3.8e-18 < 0.04 ULP of 1.0. Total error is <= 1 ULP across all finite f64
//     inputs and monotonic.
//   - Domain thresholds:
//       EXP64_LO = -746.0 (exp(-746) ≈ 1.13e-324 < 0.5 * f64::MIN_SUBNORMAL -> exact 0.0)
//       EXP64_HI = 0x4086_2e42_fefa_39f0 (709.782712893384, overflow threshold -> +inf)
//       EXP64_FAST_LIM_BITS = 0x4085_e000_0000_0000 (700.0; guarantees |q| <= 1010 < 1022 so
//       2^q fits in a single normal f64 power of two, matching split-scale bit-for-bit).

const EXP64_INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const EXP64_MAGIC: f64 = 6_755_399_441_055_744.0_f64; // 1.5 * 2^52
const EXP64_MAGIC_I64: i64 = 0x4338_0000_0000_0000_i64;
const EXP64_NEG_LN2_HI: f64 = f64::from_bits(0xbfe6_2e42_fefa_0000);
const EXP64_NEG_LN2_LO: f64 = f64::from_bits(0xbd7c_f79a_bc9e_3b3a);
const EXP64_LO: f64 = -746.0_f64;
const EXP64_HI: f64 = f64::from_bits(0x4086_2e42_fefa_39f0);

const EXP64_C0: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 1 / 2!
const EXP64_C1: f64 = f64::from_bits(0x3fc5_5555_5555_5555); // 1 / 3!
const EXP64_C2: f64 = f64::from_bits(0x3fa5_5555_5555_5555); // 1 / 4!
const EXP64_C3: f64 = f64::from_bits(0x3f81_1111_1111_1111); // 1 / 5!
const EXP64_C4: f64 = f64::from_bits(0x3f56_c16c_16c1_6c17); // 1 / 6!
const EXP64_C5: f64 = f64::from_bits(0x3f2a_01a0_1a01_a01a); // 1 / 7!
const EXP64_C6: f64 = f64::from_bits(0x3efa_01a0_1a01_a01a); // 1 / 8!
const EXP64_C7: f64 = f64::from_bits(0x3ec7_1de3_a556_c734); // 1 / 9!
const EXP64_C8: f64 = f64::from_bits(0x3e92_7e4f_b778_9f5c); // 1 / 10!
const EXP64_C9: f64 = f64::from_bits(0x3e5a_e645_67f5_44e4); // 1 / 11!
const EXP64_C10: f64 = f64::from_bits(0x3e21_eed8_eff8_d898); // 1 / 12!
const EXP64_C11: f64 = f64::from_bits(0x3de6_1246_13a8_6d09); // 1 / 13!

const EXP64_FAST_LIM_BITS: u64 = 0x4085_e000_0000_0000; // 700.0_f64

#[inline(always)]
fn exp_f64_poly_eval(r: f64) -> f64 {
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p0 = r.mul_add(EXP64_C1, EXP64_C0);
    let p1 = r.mul_add(EXP64_C3, EXP64_C2);
    let p2 = r.mul_add(EXP64_C5, EXP64_C4);
    let p3 = r.mul_add(EXP64_C7, EXP64_C6);
    let p4 = r.mul_add(EXP64_C9, EXP64_C8);
    let p5 = r.mul_add(EXP64_C11, EXP64_C10);
    let q0 = r2.mul_add(p1, p0);
    let q1 = r2.mul_add(p3, p2);
    let q2 = r2.mul_add(p5, p4);
    let lo = r4.mul_add(q1, q0);
    let p = r8.mul_add(q2, lo);
    1.0 + r2.mul_add(p, r)
}

#[cold]
#[inline(never)]
fn exp_f64_scalar_slow(x: f64) -> f64 {
    // Use `max().min()` instead of `clamp()` to avoid panic checks and keep `xc` finite on NaN
    // (the final `if x.is_nan()` restores NaN cleanly).
    #[allow(clippy::manual_clamp)]
    let xc = x.max(EXP64_LO).min(EXP64_HI);
    let qm = xc.mul_add(EXP64_INV_LN2, EXP64_MAGIC);
    let qf = qm - EXP64_MAGIC;
    let q = (qm.to_bits() as i64).wrapping_sub(EXP64_MAGIC_I64);
    let r = qf.mul_add(EXP64_NEG_LN2_LO, qf.mul_add(EXP64_NEG_LN2_HI, xc));
    let ep = exp_f64_poly_eval(r);
    // Split 2^q into 2^e1 * 2^e2 so subnormal and near-overflow exponents stay in normal range.
    let e1 = q >> 1;
    let e2 = q.wrapping_sub(e1);
    let s1 = f64::from_bits(e1.wrapping_add(1023).wrapping_shl(52) as u64);
    let s2 = f64::from_bits(e2.wrapping_add(1023).wrapping_shl(52) as u64);
    let z0 = (ep * s1) * s2;
    let z1 = if x < EXP64_LO { 0.0 } else { z0 };
    let z2 = if EXP64_HI <= x { f64::INFINITY } else { z1 };
    if x.is_nan() {
        x
    } else {
        z2
    }
}

#[inline(always)]
fn exp_f64_scalar_impl(x: f64) -> f64 {
    // Fast single-scale path for |x| <= 700.0 (bit-identical to split-scale slow path).
    if (x.to_bits() & 0x7fff_ffff_ffff_ffff) <= EXP64_FAST_LIM_BITS {
        let qm = x.mul_add(EXP64_INV_LN2, EXP64_MAGIC);
        let qf = qm - EXP64_MAGIC;
        let r = qf.mul_add(EXP64_NEG_LN2_LO, qf.mul_add(EXP64_NEG_LN2_HI, x));
        let ep = exp_f64_poly_eval(r);
        let s = f64::from_bits(
            qm.to_bits()
                .wrapping_shl(52)
                .wrapping_add(0x3ff0_0000_0000_0000),
        );
        return ep * s;
    }
    exp_f64_scalar_slow(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn exp_f64_scalar_fma(x: f64) -> f64 {
    exp_f64_scalar_impl(x)
}

#[inline]
fn exp_f64_scalar(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: FMA availability was just checked at runtime.
            return unsafe { exp_f64_scalar_fma(x) };
        }
    }
    exp_f64_scalar_impl(x)
}

#[inline]
fn gaussian_exp_scalar<F: Float>(x: F) -> F {
    if TypeId::of::<F>() == TypeId::of::<f64>() {
        let v = x.to_f64().unwrap();
        F::cast(exp_f64_scalar(v))
    } else {
        x.exp()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_f64_core_avx2(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;

    let magic = _mm256_set1_pd(EXP64_MAGIC);
    let qm = _mm256_fmadd_pd(x, _mm256_set1_pd(EXP64_INV_LN2), magic);
    let qf = _mm256_sub_pd(qm, magic);
    let r = _mm256_fmadd_pd(
        qf,
        _mm256_set1_pd(EXP64_NEG_LN2_LO),
        _mm256_fmadd_pd(qf, _mm256_set1_pd(EXP64_NEG_LN2_HI), x),
    );
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let r8 = _mm256_mul_pd(r4, r4);
    let p0 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP64_C1), _mm256_set1_pd(EXP64_C0));
    let p1 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP64_C3), _mm256_set1_pd(EXP64_C2));
    let p2 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP64_C5), _mm256_set1_pd(EXP64_C4));
    let p3 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP64_C7), _mm256_set1_pd(EXP64_C6));
    let p4 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP64_C9), _mm256_set1_pd(EXP64_C8));
    let p5 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP64_C11), _mm256_set1_pd(EXP64_C10));
    let q0 = _mm256_fmadd_pd(r2, p1, p0);
    let q1 = _mm256_fmadd_pd(r2, p3, p2);
    let q2 = _mm256_fmadd_pd(r2, p5, p4);
    let lo = _mm256_fmadd_pd(r4, q1, q0);
    let p = _mm256_fmadd_pd(r8, q2, lo);
    let ep = _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_fmadd_pd(r2, p, r));
    // For |x| <= 700, |q| <= 1010 < 1022, so the low 12 bits of `qm` hold `q` in two's
    // complement and `(qm_bits << 52) + (1023 << 52)` yields exact IEEE-754 `2^q`.
    let bias = _mm256_set1_epi64x(0x3ff0_0000_0000_0000_u64 as i64);
    let s = _mm256_castsi256_pd(_mm256_add_epi64(
        _mm256_slli_epi64(_mm256_castpd_si256(qm), 52),
        bias,
    ));
    _mm256_mul_pd(ep, s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_f64_rbf_row_avx2(row: &mut [f64], inv_neg_eps: f64) {
    use std::arch::x86_64::*;

    let s_v = _mm256_set1_pd(inv_neg_eps);
    let abs_mask = _mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64);
    let lim = _mm256_set1_epi64x(0x4085_e000_0000_0000_u64 as i64); // 700.0_f64

    let (chunks8, rem8) = row.as_chunks_mut::<8>();
    for chunk in chunks8 {
        let ptr = chunk.as_mut_ptr();
        let x0 = _mm256_mul_pd(_mm256_loadu_pd(ptr), s_v);
        let x1 = _mm256_mul_pd(_mm256_loadu_pd(ptr.add(4)), s_v);
        let m0 = _mm256_and_si256(_mm256_castpd_si256(x0), abs_mask);
        let m1 = _mm256_and_si256(_mm256_castpd_si256(x1), abs_mask);
        let gt = _mm256_or_si256(_mm256_cmpgt_epi64(m0, lim), _mm256_cmpgt_epi64(m1, lim));
        if _mm256_testz_si256(gt, gt) != 0 {
            _mm256_storeu_pd(ptr, exp_f64_core_avx2(x0));
            _mm256_storeu_pd(ptr.add(4), exp_f64_core_avx2(x1));
        } else {
            for v in chunk.iter_mut() {
                *v = exp_f64_scalar_fma(*v * inv_neg_eps);
            }
        }
    }

    let (chunks4, rem4) = rem8.as_chunks_mut::<4>();
    for chunk in chunks4 {
        let ptr = chunk.as_mut_ptr();
        let x0 = _mm256_mul_pd(_mm256_loadu_pd(ptr), s_v);
        let m0 = _mm256_and_si256(_mm256_castpd_si256(x0), abs_mask);
        let gt = _mm256_cmpgt_epi64(m0, lim);
        if _mm256_testz_si256(gt, gt) != 0 {
            _mm256_storeu_pd(ptr, exp_f64_core_avx2(x0));
        } else {
            for v in chunk.iter_mut() {
                *v = exp_f64_scalar_fma(*v * inv_neg_eps);
            }
        }
    }

    for v in rem4 {
        *v = exp_f64_scalar_fma(*v * inv_neg_eps);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_sq_diff_f64_avx2(row: &mut [f64], feat: &[f64], x_i: f64) {
    use std::arch::x86_64::*;

    debug_assert_eq!(row.len(), feat.len());
    let xi = _mm256_set1_pd(x_i);
    let (r8, r_rem8) = row.as_chunks_mut::<8>();
    let (f8, f_rem8) = feat.as_chunks::<8>();
    for (rc, fc) in r8.iter_mut().zip(f8) {
        let rp = rc.as_mut_ptr();
        let fp = fc.as_ptr();
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(fp), xi);
        let d1 = _mm256_sub_pd(_mm256_loadu_pd(fp.add(4)), xi);
        // Separate mul + add (no FMA) to stay bit-identical with `gaussian_exponent`.
        let s0 = _mm256_add_pd(_mm256_loadu_pd(rp), _mm256_mul_pd(d0, d0));
        let s1 = _mm256_add_pd(_mm256_loadu_pd(rp.add(4)), _mm256_mul_pd(d1, d1));
        _mm256_storeu_pd(rp, s0);
        _mm256_storeu_pd(rp.add(4), s1);
    }
    let (r4, r_rem4) = r_rem8.as_chunks_mut::<4>();
    let (f4, f_rem4) = f_rem8.as_chunks::<4>();
    for (rc, fc) in r4.iter_mut().zip(f4) {
        let rp = rc.as_mut_ptr();
        let fp = fc.as_ptr();
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(fp), xi);
        let s0 = _mm256_add_pd(_mm256_loadu_pd(rp), _mm256_mul_pd(d0, d0));
        _mm256_storeu_pd(rp, s0);
    }
    for (sum, &xj) in r_rem4.iter_mut().zip(f_rem4) {
        let diff = xj - x_i;
        *sum += diff * diff;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_f64_div_row_avx2(row: &mut [f64], eps: f64) {
    for v in row.iter_mut() {
        *v = exp_f64_scalar_fma(-*v / eps);
    }
}

fn dense_from_fn<F: Float, D: Data<Elem = F>>(
    dataset: &ArrayBase<D, Ix2>,
    method: &KernelMethod<F>,
) -> Array2<F> {
    if let KernelMethod::Gaussian(eps) = *method {
        return dense_gaussian(dataset, eps);
    }

    let n_observations = dataset.len_of(Axis(0));
    let mut similarity = Array2::zeros((n_observations, n_observations));

    // Every `KernelMethod` is symmetric in its two arguments, so only the upper
    // triangle has to be evaluated and the result mirrored into the lower one.
    for i in 0..n_observations {
        let a = dataset.row(i);

        for j in i..n_observations {
            let b = dataset.row(j);

            let similarity_ij = method.distance(a, b);
            similarity[(i, j)] = similarity_ij;
            similarity[(j, i)] = similarity_ij;
        }
    }

    similarity
}

/// Dense Gaussian kernel matrix, built upper-triangle row by row with the distances vectorised
/// across points, then mirrored into the lower triangle.
///
/// Bit-identical to calling [`KernelMethod::distance`] for every pair.
fn dense_gaussian<F: Float, D: Data<Elem = F>>(dataset: &ArrayBase<D, Ix2>, eps: F) -> Array2<F> {
    let n_observations = dataset.len_of(Axis(0));
    // The dataset feature by feature: row `k` holds feature `k` of every point, contiguously.
    let features = dataset.t().as_standard_layout().into_owned();
    let mut similarity = Array2::<F>::zeros((n_observations, n_observations));
    let inv_neg_eps = inv_neg_eps_if_usable(eps);
    let is_f64 = TypeId::of::<F>() == TypeId::of::<f64>();
    #[cfg(target_arch = "x86_64")]
    let has_avx2_fma =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    // The rows of a new standard-layout matrix are contiguous.
    let sim = similarity.as_slice_mut().unwrap();

    for i in 0..n_observations {
        // Squared Euclidean distance is symmetric (`(x_j - x_i)^2 == (x_i - x_j)^2` bit-for-bit),
        // so only the upper triangle `j >= i` needs to be evaluated.
        let row_upper = &mut sim[i * n_observations + i..(i + 1) * n_observations];

        // Upper triangle of row `i` of squared distances, one feature at a time across points,
        // which vectorises across points while preserving exact feature-order summation.
        if is_f64 {
            // SAFETY: `TypeId::of::<F>() == TypeId::of::<f64>()` was verified above.
            let row_f64 = unsafe {
                std::slice::from_raw_parts_mut(
                    row_upper.as_mut_ptr().cast::<f64>(),
                    row_upper.len(),
                )
            };
            for (feature, &x_i) in features.rows().into_iter().zip(dataset.row(i)) {
                let feat_upper = &feature.as_slice().unwrap()[i..];
                // SAFETY: `TypeId::of::<F>() == TypeId::of::<f64>()` was verified above.
                let feat_f64 = unsafe {
                    std::slice::from_raw_parts(feat_upper.as_ptr().cast::<f64>(), feat_upper.len())
                };
                let xi_f64 = x_i.to_f64().unwrap();
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma {
                    // SAFETY: AVX2 availability was checked above.
                    unsafe { accum_sq_diff_f64_avx2(row_f64, feat_f64, xi_f64) };
                    continue;
                }
                for (sum, &x_j) in row_f64.iter_mut().zip(feat_f64) {
                    let diff = x_j - xi_f64;
                    *sum += diff * diff;
                }
            }
            match inv_neg_eps {
                Some(inv) => {
                    let inv_f64 = inv.to_f64().unwrap();
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma {
                        // SAFETY: AVX2 and FMA availability was checked above.
                        unsafe { exp_f64_rbf_row_avx2(row_f64, inv_f64) };
                        continue;
                    }
                    for v in row_f64.iter_mut() {
                        *v = exp_f64_scalar_impl(*v * inv_f64);
                    }
                }
                None => {
                    let eps_f64 = eps.to_f64().unwrap();
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma {
                        // SAFETY: AVX2 and FMA availability was checked above.
                        unsafe { exp_f64_div_row_avx2(row_f64, eps_f64) };
                        continue;
                    }
                    for v in row_f64.iter_mut() {
                        *v = exp_f64_scalar_impl(-*v / eps_f64);
                    }
                }
            }
        } else {
            for (feature, &x_i) in features.rows().into_iter().zip(dataset.row(i)) {
                let feat_upper = &feature.as_slice().unwrap()[i..];
                for (sum, &x_j) in row_upper.iter_mut().zip(feat_upper) {
                    let diff = x_j - x_i;
                    *sum += diff * diff;
                }
            }
            match inv_neg_eps {
                Some(inv) => {
                    for v in row_upper.iter_mut() {
                        *v = (*v * inv).exp();
                    }
                }
                None => {
                    for v in row_upper.iter_mut() {
                        *v = (-*v / eps).exp();
                    }
                }
            }
        }
    }

    // Mirror the upper triangle into the lower triangle in L1-friendly tiles.
    const TILE: usize = 32;
    for bi in (0..n_observations).step_by(TILE) {
        let i_end = (bi + TILE).min(n_observations);
        for bj in (bi..n_observations).step_by(TILE) {
            let j_end = (bj + TILE).min(n_observations);
            for i in bi..i_end {
                let j_start = bj.max(i + 1);
                for j in j_start..j_end {
                    sim[j * n_observations + i] = sim[i * n_observations + j];
                }
            }
        }
    }

    similarity
}

fn sparse_from_fn<F: Float, D: Data<Elem = F>, N: NearestNeighbour>(
    dataset: &ArrayBase<D, Ix2>,
    k: usize,
    method: &KernelMethod<F>,
    nn_algo: &N,
) -> CsMat<F> {
    // compute adjacency matrix between points in the input dataset:
    // one point for each row
    let mut data = sparse::adjacency_matrix(dataset, k, nn_algo);

    // iterate through each row of the adjacency matrix where each
    // row is represented by a vec containing a pair (col_index, value)
    // for each non-zero element in the row
    for (i, mut vec) in data.outer_iterator_mut().enumerate() {
        // If there is a non-zero element in row i at index j
        // then it means that points i and j in the input matrix are
        // k-neighbours and their distance is stored in position (i,j)
        for (j, val) in vec.iter_mut() {
            let a = dataset.row(i);
            let b = dataset.row(j);

            *val = method.distance(a, b);
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use linfa::Dataset;
    use linfa_nn::{BallTree, KdTree};
    use ndarray::{Array1, Array2};
    use std::f64::consts;
    use std::ops::Mul;

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<KernelType>();
        has_autotraits::<KernelBase<ArrayView2<f64>, ArrayView2<f64>>>();
        has_autotraits::<KernelMethod<f64>>();
        has_autotraits::<KernelParams<f64, f64>>();
        has_autotraits::<KernelView<f64>>();
        has_autotraits::<KernelInner<ArrayView2<f64>, ArrayView2<f64>>>();
        has_autotraits::<Kernel<f64>>();
    }

    #[test]
    fn sparse_from_fn_test() {
        // pts 0 & 1    pts 2 & 3    pts 4 & 5     pts 6 & 7
        // |0.| |0.1| _ |1.| |1.1| _ |2.| |2.1| _  |3.| |3.1|
        // |0.| |0.1|   |1.| |1.1|   |2.| |2.1|    |3.| |3.1|
        let input_mat = vec![
            0., 0., 0.1, 0.1, 1., 1., 1.1, 1.1, 2., 2., 2.1, 2.1, 3., 3., 3.1, 3.1,
        ];
        let input_arr = Array2::from_shape_vec((8, 2), input_mat).unwrap();
        let adj_mat = sparse_from_fn(&input_arr, 1, &KernelMethod::Linear, &KdTree);
        assert_eq!(adj_mat.nnz(), 16);

        // 2*0^2
        assert_eq!(*adj_mat.get(0, 0).unwrap() as usize, 0);
        // 2*0.1^2
        assert_eq!((*adj_mat.get(1, 1).unwrap() * 100.) as usize, 2);
        // 2*1^2
        assert_eq!(*adj_mat.get(2, 2).unwrap() as usize, 2);
        // 2*1.1^2
        assert_eq!((*adj_mat.get(3, 3).unwrap() * 100.) as usize, 242);
        // 2 * 2^2
        assert_eq!(*adj_mat.get(4, 4).unwrap() as usize, 8);
        // 2 * 2.1^2
        assert_eq!((*adj_mat.get(5, 5).unwrap() * 100.) as usize, 882);
        // 2 * 3^2
        assert_eq!(*adj_mat.get(6, 6).unwrap() as usize, 18);
        // 2 * 3.1^2
        assert_eq!((*adj_mat.get(7, 7).unwrap() * 100.) as usize, 1922);

        // 2*(0 * 0.1)
        assert_eq!(*adj_mat.get(0, 1).unwrap() as usize, 0);
        assert_eq!(*adj_mat.get(1, 0).unwrap() as usize, 0);

        // 2*(1 * 1.1)
        assert_eq!((*adj_mat.get(2, 3).unwrap() * 10.) as usize, 22);
        assert_eq!((*adj_mat.get(3, 2).unwrap() * 10.) as usize, 22);

        // 2*(2 * 2.1)
        assert_eq!((*adj_mat.get(4, 5).unwrap() * 10.) as usize, 84);
        assert_eq!((*adj_mat.get(5, 4).unwrap() * 10.) as usize, 84);

        // 2*(3 * 3.1)
        assert_eq!((*adj_mat.get(6, 7).unwrap() * 10.) as usize, 186);
        assert_eq!((*adj_mat.get(7, 6).unwrap() * 10.) as usize, 186);
    }

    #[test]
    fn dense_from_fn_test() {
        // pts 0 & 1    pts 2 & 3    pts 4 & 5     pts 6 & 7
        // |0.| |0.1| _ |1.| |1.1| _ |2.| |2.1| _  |3.| |3.1|
        // |0.| |0.1|   |1.| |1.1|   |2.| |2.1|    |3.| |3.1|
        let input_mat = vec![
            0., 0., 0.1, 0.1, 1., 1., 1.1, 1.1, 2., 2., 2.1, 2.1, 3., 3., 3.1, 3.1,
        ];
        let input_arr = Array2::from_shape_vec((8, 2), input_mat).unwrap();
        let method: KernelMethod<f64> = KernelMethod::Linear;

        let similarity_matrix = dense_from_fn(&input_arr, &method);

        for i in 0..8 {
            for j in 0..8 {
                assert!(
                    (similarity_matrix.row(i)[j]
                        - method.distance(input_arr.row(i), input_arr.row(j)))
                    .abs()
                        <= f64::EPSILON
                );
            }
        }
    }

    #[test]
    fn dense_gaussian_matches_distance() {
        fn check<F: Float>() {
            // Deterministic points in [0, 1)^d.
            let mut s = 0x9E37_79B9_7F4A_7C15u64;
            for &d in &[1, 2, 7, 33] {
                let x = Array2::from_shape_simple_fn((61, d), || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    F::cast((s >> 11) as f64 / (1u64 << 53) as f64)
                });
                let method = KernelMethod::Gaussian(F::cast(d as f64 / 3.0));
                let k = dense_from_fn(&x, &method);
                for i in 0..x.nrows() {
                    for j in 0..x.nrows() {
                        let expected = method.distance(x.row(i), x.row(j));
                        // Same exponent, same `exp`: exactly the same value.
                        assert!(
                            k[(i, j)] == expected,
                            "({}, {}), d = {}: {} != {}",
                            i,
                            j,
                            d,
                            k[(i, j)],
                            expected
                        );
                    }
                }
            }
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn dense_from_fn_is_symmetric() {
        // `dense_from_fn` only evaluates the upper triangle and mirrors it, which
        // is valid because every `KernelMethod` is symmetric in its arguments.
        // Guard both halves of that property.
        let input_arr =
            Array2::from_shape_fn((16, 4), |(i, j)| ((i * 31 + j * 17) % 100) as f64 / 100.);

        for method in [
            KernelMethod::Gaussian(0.5),
            KernelMethod::Linear,
            KernelMethod::Polynomial(1., 3.),
        ] {
            // the method itself is symmetric
            for i in 0..16 {
                for j in 0..16 {
                    let forward = method.distance(input_arr.row(i), input_arr.row(j));
                    let backward = method.distance(input_arr.row(j), input_arr.row(i));
                    assert!((forward - backward).abs() <= 1e-12);
                }
            }

            // and so is the matrix built from it
            let similarity_matrix = dense_from_fn(&input_arr, &method);
            for i in 0..16 {
                for j in 0..16 {
                    assert!((similarity_matrix[(i, j)] - similarity_matrix[(j, i)]).abs() <= 1e-12);
                }
            }
        }
    }

    #[test]
    fn gaussian_test() {
        let gauss_1 = KernelMethod::Gaussian(1.);

        let p1 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let distance = gauss_1.distance(p1.view(), p2.view());
        let expected = 1.;

        assert!(f64::abs(distance - expected) <= f64::EPSILON);

        let p1 = Array1::from_shape_vec(2, vec![1., 1.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![5., 5.]).unwrap();
        let distance = gauss_1.distance(p1.view(), p2.view());
        let expected = (consts::E).powf(-32.);
        // this fails with e^-31 or e^-33 so f64::EPSILON still holds
        assert!(f64::abs(distance - expected) <= f64::EPSILON);

        let gauss_01 = KernelMethod::Gaussian(0.1);

        let p1 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let distance = gauss_01.distance(p1.view(), p2.view());
        let expected = 1.;

        assert!(f64::abs(distance - expected) <= f64::EPSILON);

        let p1 = Array1::from_shape_vec(2, vec![1., 1.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![2., 2.]).unwrap();
        let distance = gauss_01.distance(p1.view(), p2.view());
        let expected = (consts::E).powf(-20.);

        assert!(f64::abs(distance - expected) <= f64::EPSILON);
    }

    #[test]
    fn poly2_test() {
        let pol_0 = KernelMethod::Polynomial(0., 2.);

        let p1 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let distance = pol_0.distance(p1.view(), p2.view());
        let expected = 0.;

        assert!(f64::abs(distance - expected) <= f64::EPSILON);

        let p1 = Array1::from_shape_vec(2, vec![1., 1.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![5., 5.]).unwrap();
        let distance = pol_0.distance(p1.view(), p2.view());
        let expected = 100.;
        assert!(f64::abs(distance - expected) <= f64::EPSILON);

        let pol_2 = KernelMethod::Polynomial(2., 2.);

        let p1 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![0., 0.]).unwrap();
        let distance = pol_2.distance(p1.view(), p2.view());
        let expected = 4.;

        assert!(f64::abs(distance - expected) <= f64::EPSILON);

        let p1 = Array1::from_shape_vec(2, vec![1., 1.]).unwrap();
        let p2 = Array1::from_shape_vec(2, vec![2., 2.]).unwrap();
        let distance = pol_2.distance(p1.view(), p2.view());
        let expected = 36.;

        assert!(f64::abs(distance - expected) <= f64::EPSILON);
    }

    #[test]
    fn test_kernel_dot() {
        let input_vec: Vec<f64> = (0..100).map(|v| v as f64 * 0.1).collect();
        let vec_to_multiply: Vec<f64> = (0..100).map(|v| v as f64 * 0.3).collect();
        let input_arr = Array2::from_shape_vec((10, 10), input_vec).unwrap();
        let to_multiply = Array2::from_shape_vec((10, 10), vec_to_multiply).unwrap();

        // dense kernel dot
        let mul_mat = dense_from_fn(&input_arr, &KernelMethod::Linear).dot(&to_multiply);
        let kernel = KernelView::params()
            .kind(KernelType::Dense)
            .method(KernelMethod::Linear)
            .transform(input_arr.view());
        let mul_ker = kernel.dot(&to_multiply.view());
        assert!(matrices_almost_equal(mul_mat.view(), mul_ker.view()));

        // sparse kernel dot
        let mul_mat =
            sparse_from_fn(&input_arr, 3, &KernelMethod::Linear, &KdTree).mul(&to_multiply.view());
        let kernel = KernelView::params()
            .kind(KernelType::Sparse(3))
            .method(KernelMethod::Linear)
            .transform(input_arr.view());
        let mul_ker = kernel.dot(&to_multiply.view());
        assert!(matrices_almost_equal(mul_mat.view(), mul_ker.view()));
    }

    #[test]
    fn test_kernel_upper_triangle() {
        // symmetric vec, kernel matrix is a "cross" of ones
        let input_vec: Vec<f64> = (0..50).map(|v| v as f64 * 0.1).collect();
        let input_arr_1 = Array2::from_shape_vec((5, 10), input_vec.clone()).unwrap();
        let mut input_arr_2 = Array2::from_shape_vec((5, 10), input_vec).unwrap();
        input_arr_2.invert_axis(Axis(0));
        let input_arr =
            ndarray::concatenate(Axis(0), &[input_arr_1.view(), input_arr_2.view()]).unwrap();

        for kind in [KernelType::Dense, KernelType::Sparse(1)] {
            let kernel = KernelView::params()
                .kind(kind)
                // Such a value for eps brings to zero the inner product
                // between any two points that are not equal
                .method(KernelMethod::Gaussian(1e-5))
                .transform(input_arr.view());
            let mut kernel_upper_triang = kernel.to_upper_triangle();
            assert_eq!(kernel_upper_triang.len(), 45);
            //so that i can use pop()
            kernel_upper_triang.reverse();
            for i in 0..9 {
                for j in (i + 1)..10 {
                    if j == (9 - i) {
                        assert_eq!(kernel_upper_triang.pop().unwrap() as usize, 1);
                    } else {
                        assert_eq!(kernel_upper_triang.pop().unwrap() as usize, 0);
                    }
                }
            }
            assert!(kernel_upper_triang.is_empty());
        }
    }

    /* #[test]
    fn test_kernel_weighted_sum() {
        let input_vec: Vec<f64> = (0..100).map(|v| v as f64 * 0.1).collect();
        let input_arr = Array2::from_shape_vec((10, 10), input_vec).unwrap();
        let weights = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.];
        for kind in vec![KernelType::Dense, KernelType::Sparse(1)] {
            let kernel = KernelView::params()
                .kind(kind)
                // Such a value for eps brings to zero the inner product
                // between any two points that are not equal
                .method(KernelMethod::Gaussian(1e-5))
                .transform(input_arr.view());
            for (sample, w) in input_arr.outer_iter().zip(&weights) {
                // with that kernel, only the input samples have non
                // zero inner product with the samples used to generate the matrix.
                // In particular, they have inner product equal to one only for the
                // column corresponding to themselves
                //let w_sum = kernel.weighted_sum(&weights, sample);
                //assert!(values_almost_equal(&w_sum, w));
            }
        }
    }*/

    #[test]
    fn test_kernel_sum() {
        let input_vec: Vec<f64> = (0..100).map(|v| v as f64 * 0.1).collect();
        let input_arr = Array2::from_shape_vec((10, 10), input_vec).unwrap();

        let method = KernelMethod::Linear;

        // dense kernel sum
        let cols_sum = dense_from_fn(&input_arr, &method).sum_axis(Axis(1));
        let kernel = KernelView::params()
            .kind(KernelType::Dense)
            .method(method.clone())
            .transform(input_arr.view());
        let kers_sum = kernel.sum();
        assert!(arrays_almost_equal(cols_sum.view(), kers_sum.view()));

        // sparse kernel sum
        let cols_sum = sparse_from_fn(&input_arr, 3, &method, &BallTree)
            .to_dense()
            .sum_axis(Axis(1));
        let kernel = KernelView::params()
            .kind(KernelType::Sparse(3))
            .method(method)
            .transform(input_arr.view());
        let kers_sum = kernel.sum();
        assert!(arrays_almost_equal(cols_sum.view(), kers_sum.view()));
    }

    #[test]
    fn test_kernel_diag() {
        let input_vec: Vec<f64> = (0..100).map(|v| v as f64 * 0.1).collect();
        let input_arr = Array2::from_shape_vec((10, 10), input_vec).unwrap();

        let method = KernelMethod::Linear;

        // dense kernel diag
        let input_diagonal = dense_from_fn(&input_arr, &method).diag().into_owned();
        let kernel = KernelView::params()
            .kind(KernelType::Dense)
            .method(method.clone())
            .transform(input_arr.view());
        let kers_diagonal = kernel.diagonal();
        assert!(arrays_almost_equal(
            input_diagonal.view(),
            kers_diagonal.view()
        ));

        // sparse kernel diag
        let input_diagonal: Vec<_> = sparse_from_fn(&input_arr, 3, &method, &BallTree)
            .outer_iterator()
            .enumerate()
            .map(|(i, row)| *row.get(i).unwrap())
            .collect();
        let input_diagonal = Array1::from_shape_vec(10, input_diagonal).unwrap();
        let kernel = KernelView::params()
            .kind(KernelType::Sparse(3))
            .method(method)
            .transform(input_arr.view());
        let kers_diagonal = kernel.diagonal();
        assert!(arrays_almost_equal(
            input_diagonal.view(),
            kers_diagonal.view()
        ));
    }

    // inspired from scikit learn's tests
    #[test]
    fn test_kernel_transform_from_array2() {
        let input_vec: Vec<f64> = (0..100).map(|v| v as f64 * 0.1).collect();
        let input = Array2::from_shape_vec((50, 2), input_vec).unwrap();
        // checks that the transform for Array2 builds the right kernel
        // according to its input params.
        check_kernel_from_array2_type(&input, KernelType::Dense);
        check_kernel_from_array2_type(&input, KernelType::Sparse(3));
        // checks that the transform for ArrayView2 builds the right kernel
        // according to its input params.
        check_kernel_from_array_view_2_type(input.view(), KernelType::Dense);
        check_kernel_from_array_view_2_type(input.view(), KernelType::Sparse(3));
    }

    // inspired from scikit learn's tests
    #[test]
    fn test_kernel_transform_from_dataset() {
        let input_vec: Vec<f64> = (0..100).map(|v| v as f64 * 0.1).collect();
        let input_arr = Array2::from_shape_vec((50, 2), input_vec).unwrap();
        let input = Dataset::from(input_arr);
        // checks that the transform for dataset builds the right kernel
        // according to its input params.
        check_kernel_from_dataset_type(&input, KernelType::Dense);
        check_kernel_from_dataset_type(&input, KernelType::Sparse(3));

        // checks that the transform for dataset view builds the right kernel
        // according to its input params.
        check_kernel_from_dataset_view_type(&input.view(), KernelType::Dense);
        check_kernel_from_dataset_view_type(&input.view(), KernelType::Sparse(3));
    }

    fn check_kernel_from_dataset_type<'a, L: 'a, T: AsTargets<Elem = L> + FromTargetArray<'a>>(
        input: &'a DatasetBase<Array2<f64>, T>,
        k_type: KernelType,
    ) {
        let methods = vec![
            KernelMethod::Linear,
            KernelMethod::Gaussian(0.1),
            KernelMethod::Polynomial(1., 2.),
        ];
        for method in methods {
            let kernel_ref = Kernel::new(
                input.records().view(),
                &Kernel::params_with_nn(KdTree)
                    .method(method.clone())
                    .kind(k_type.clone()),
            );
            let kernel_tr = Kernel::params()
                .kind(k_type.clone())
                .method(method.clone())
                .transform(input);
            match (&kernel_ref.inner, &kernel_tr.records().inner) {
                (KernelInner::Dense(m1), KernelInner::Dense(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                (KernelInner::Sparse(m1), KernelInner::Sparse(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                _ => panic!("Kernel inners must match!"),
            };
        }
    }

    fn check_kernel_from_dataset_view_type<
        'a,
        L: 'a,
        T: AsTargets<Elem = L> + FromTargetArray<'a>,
    >(
        input: &'a DatasetBase<ArrayView2<'a, f64>, T>,
        k_type: KernelType,
    ) {
        let methods = vec![
            KernelMethod::Linear,
            KernelMethod::Gaussian(0.1),
            KernelMethod::Polynomial(1., 2.),
        ];
        for method in methods {
            let kernel_ref = Kernel::new(
                *input.records(),
                &Kernel::params_with_nn(KdTree)
                    .method(method.clone())
                    .kind(k_type.clone()),
            );
            let kernel_tr = Kernel::params()
                .kind(k_type.clone())
                .method(method.clone())
                .transform(input);
            match (&kernel_ref.inner, &kernel_tr.records().inner) {
                (KernelInner::Dense(m1), KernelInner::Dense(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                (KernelInner::Sparse(m1), KernelInner::Sparse(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                _ => panic!("Kernel inners must match!"),
            };
        }
    }

    /// Test method for checking each KernelMethod can operate on `&Array2<f64>` using type and `view()`
    fn check_kernel_from_array2_type(input: &Array2<f64>, k_type: KernelType) {
        let methods = vec![
            KernelMethod::Linear,
            KernelMethod::Gaussian(0.1),
            KernelMethod::Polynomial(1., 2.),
        ];
        for method in methods {
            let kernel_ref = Kernel::new(
                input.view(),
                &Kernel::params_with_nn(KdTree)
                    .method(method.clone())
                    .kind(k_type.clone()),
            );
            let kernel_tr = Kernel::params()
                .kind(k_type.clone())
                .method(method.clone())
                .transform(input.view());
            match (&kernel_ref.inner, &kernel_tr.inner) {
                (KernelInner::Dense(m1), KernelInner::Dense(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                (KernelInner::Sparse(m1), KernelInner::Sparse(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                _ => panic!("Kernel inners must match!"),
            };
        }
    }

    /// Test method for checking each KernelMethod can operate on `ArrayView2<f64>` type
    fn check_kernel_from_array_view_2_type(input: ArrayView2<f64>, k_type: KernelType) {
        let methods = vec![
            KernelMethod::Linear,
            KernelMethod::Gaussian(0.1),
            KernelMethod::Polynomial(1., 2.),
        ];
        for method in methods {
            let kernel_ref = Kernel::new(
                input,
                &Kernel::params_with_nn(KdTree)
                    .method(method.clone())
                    .kind(k_type.clone()),
            );
            let kernel_tr = Kernel::params()
                .kind(k_type.clone())
                .method(method.clone())
                .transform(input);
            match (&kernel_ref.inner, &kernel_tr.inner) {
                (KernelInner::Dense(m1), KernelInner::Dense(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                (KernelInner::Sparse(m1), KernelInner::Sparse(m2)) => {
                    assert!(kernels_almost_equal(m1, m2))
                }
                _ => panic!("Kernel inners must match!"),
            };
        }
    }

    /// Determines if two matrices:`ArrayView2<f64>` are equivalent within f64::EPSILON
    fn matrices_almost_equal(reference: ArrayView2<f64>, transformed: ArrayView2<f64>) -> bool {
        for (ref_row, tr_row) in reference
            .axis_iter(Axis(0))
            .zip(transformed.axis_iter(Axis(0)))
        {
            if !arrays_almost_equal(ref_row, tr_row) {
                return false;
            }
        }
        true
    }

    /// Determines if two arrays:`ArrayView1<64>` are equivalent within f64::EPSILON
    fn arrays_almost_equal(reference: ArrayView1<f64>, transformed: ArrayView1<f64>) -> bool {
        for (ref_item, tr_item) in reference.iter().zip(transformed.iter()) {
            if !values_almost_equal(ref_item, tr_item) {
                return false;
            }
        }
        true
    }

    /// Determines if two kernels are equivalent for all matched elements are equivalent within f64::EPSILON
    fn kernels_almost_equal<K: Inner<Elem = f64>>(reference: &K, transformed: &K) -> bool {
        for i in 0..reference.size() {
            if !vecs_almost_equal(reference.column(i), transformed.column(i)) {
                return false;
            }
        }
        true
    }

    /// Determines if all matched elements within a pair of vectors are equivalent within f64::EPSILON
    fn vecs_almost_equal(reference: Vec<f64>, transformed: Vec<f64>) -> bool {
        for (ref_item, tr_item) in reference.iter().zip(transformed.iter()) {
            if !values_almost_equal(ref_item, tr_item) {
                return false;
            }
        }
        true
    }

    /// Determines if two values are equal within an absolute difference of f64::EPSILON
    fn values_almost_equal(v1: &f64, v2: &f64) -> bool {
        (v1 - v2).abs() <= f64::EPSILON
    }

    fn ulp_distance_f64(a: f64, b: f64) -> u64 {
        if a.is_nan() && b.is_nan() {
            return 0;
        }
        if a == 0.0 && b == 0.0 {
            return 0;
        }
        if a.is_sign_positive() != b.is_sign_positive() || a.is_nan() || b.is_nan() {
            return u64::MAX;
        }
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn exp_f64_accuracy_monotonicity_and_edges() {
        // Exact special values and domain boundaries.
        assert_eq!(exp_f64_scalar(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(exp_f64_scalar(-0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            exp_f64_scalar(f64::NEG_INFINITY).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(exp_f64_scalar(-746.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(exp_f64_scalar(-1000.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(exp_f64_scalar(f64::INFINITY), f64::INFINITY);
        assert!(exp_f64_scalar(f64::from_bits(0x4086_2e42_fefa_39ef)).is_finite());
        assert_eq!(exp_f64_scalar(EXP64_HI), f64::INFINITY);
        assert_eq!(exp_f64_scalar(800.0), f64::INFINITY);
        assert!(exp_f64_scalar(f64::NAN).is_nan());

        // Dense grid covering subnormal outputs, normal Gaussian range, and near-overflow:
        // verify <= 1 ULP vs std f64::exp and monotonicity.
        let mut prev = 0.0_f64;
        for step in -7460..=7097 {
            let x = step as f64 * 0.1;
            let got = exp_f64_scalar(x);
            let std_v = x.exp();
            assert!(
                ulp_distance_f64(got, std_v) <= 1,
                "exp_f64_scalar({x}) = {got:e} vs std {std_v:e} (ulp={})",
                ulp_distance_f64(got, std_v)
            );
            assert!(
                got >= prev,
                "monotonicity violation at x={}: {:e} < {:e}",
                x,
                got,
                prev
            );
            prev = got;
        }

        // Fine grid around Cody-Waite reduction boundaries (multiples of ln(2)/2) and fast-path
        // cutoff |x| = 700.0.
        let ln2 = std::f64::consts::LN_2;
        for k in -1075..=1023 {
            for &delta in &[-1e-7, -1e-12, 0.0, 1e-12, 1e-7] {
                let x = k as f64 * ln2 + delta;
                let got = exp_f64_scalar(x);
                let std_v = x.exp();
                assert!(
                    ulp_distance_f64(got, std_v) <= 1,
                    "boundary exp_f64_scalar({x}) ulp={}",
                    ulp_distance_f64(got, std_v)
                );
            }
        }

        // Verify scalar == AVX2+FMA bit-for-bit across all lengths (0..=33) and mixed fast/slow lanes.
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let dists: Vec<f64> = vec![
                0.0,
                1e-12,
                0.25,
                0.5,
                1.0,
                2.5,
                4.0,
                9.0,
                16.0,
                25.0,
                100.0,
                349.9,
                350.0,
                350.1,
                355.0,
                372.5,
                373.0,
                500.0,
                0.1,
                0.2,
                0.3,
                0.4,
                0.6,
                0.7,
                0.8,
                0.9,
                1.1,
                1.2,
                1.3,
                1.4,
                f64::INFINITY,
                f64::NAN,
                700.0,
            ];
            for &inv_s in &[-2.0_f64, -1.0, -0.5, -3.0 / 7.0, 2.0] {
                for len in 0..=dists.len() {
                    let mut simd_row = dists[..len].to_vec();
                    unsafe { exp_f64_rbf_row_avx2(&mut simd_row, inv_s) };
                    for (idx, (&d, &got)) in dists[..len].iter().zip(&simd_row).enumerate() {
                        let expected = exp_f64_scalar_impl(d * inv_s);
                        if expected.is_nan() {
                            assert!(got.is_nan(), "NaN mismatch len={} idx={}", len, idx);
                        } else {
                            assert_eq!(
                                got.to_bits(),
                                expected.to_bits(),
                                "scalar/AVX2 mismatch len={} idx={} d={} inv_s={}",
                                len,
                                idx,
                                d,
                                inv_s
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dense_gaussian_edge_cases_match_distance() {
        fn check_case<F: Float>(n: usize, d: usize, eps: F) {
            let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ ((n as u64) << 16) ^ (d as u64);
            let x = Array2::from_shape_simple_fn((n, d), || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                F::cast((s >> 11) as f64 / (1u64 << 53) as f64)
            });
            let method = KernelMethod::Gaussian(eps);
            let k = dense_from_fn(&x, &method);
            assert_eq!(k.shape(), &[n, n]);
            for i in 0..n {
                for j in 0..n {
                    let expected = method.distance(x.row(i), x.row(j));
                    let got = k[(i, j)];
                    if expected.is_nan() {
                        assert!(got.is_nan(), "NaN mismatch ({},{}) n={} d={}", i, j, n, d);
                    } else {
                        assert_eq!(
                            got, expected,
                            "mismatch ({},{}) n={} d={} eps={:?}",
                            i, j, n, d, eps
                        );
                    }
                    // Exact symmetry across tile boundaries.
                    if got.is_nan() {
                        assert!(k[(j, i)].is_nan());
                    } else {
                        assert_eq!(got, k[(j, i)]);
                    }
                }
            }
        }

        // Cover 0, SIMD 4/8-lane boundaries, and 32x32 mirror tile boundaries.
        for &n in &[0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 65] {
            check_case::<f64>(n, 3, 0.5);
            check_case::<f32>(n, 3, 0.5);
        }
        // Zero features.
        check_case::<f64>(10, 0, 0.5);
        check_case::<f32>(10, 0, 0.5);

        // Extreme eps values exercising both `Some(inv)` and `None` division fallback,
        // as well as |x| > 700 slow-path lanes inside SIMD blocks.
        for &eps in &[
            0.0_f64,
            f64::MIN_POSITIVE * 0.5,
            1e-6,
            0.5,
            f64::MAX,
            f64::INFINITY,
            -2.0,
            f64::NAN,
        ] {
            check_case::<f64>(19, 4, eps);
        }
        for &eps in &[
            0.0_f32,
            f32::MIN_POSITIVE * 0.5,
            1e-6,
            0.5,
            f32::MAX,
            f32::INFINITY,
            -2.0,
            f32::NAN,
        ] {
            check_case::<f32>(19, 4, eps);
        }

        // Subnormal `eps` whose reciprocal `-1.0 / eps` overflows to `-inf` must fall back to
        // direct division rather than collapsing finite ratios `-d / eps` to `-inf`.
        let sub_eps = f64::MIN_POSITIVE * 0.125;
        let tiny_pts = Array2::from_shape_vec((2, 1), vec![0.0_f64, 5e-155]).unwrap();
        let k_sub = dense_from_fn(&tiny_pts, &KernelMethod::Gaussian(sub_eps));
        let expected_sub = (-2.5e-309_f64 / sub_eps).exp();
        assert!((k_sub[(0, 1)] - expected_sub).abs() <= 1e-14);
        assert_eq!(
            k_sub[(0, 1)],
            KernelMethod::Gaussian(sub_eps).distance(tiny_pts.row(0), tiny_pts.row(1))
        );

        let huge_eps = f64::MAX;
        let huge_pts = Array2::from_shape_vec((2, 1), vec![0.0_f64, 1e154]).unwrap();
        let k_huge = dense_from_fn(&huge_pts, &KernelMethod::Gaussian(huge_eps));
        let expected_huge = (-1e308_f64 / huge_eps).exp();
        assert!((k_huge[(0, 1)] - expected_huge).abs() <= 1e-14);
        assert_eq!(
            k_huge[(0, 1)],
            KernelMethod::Gaussian(huge_eps).distance(huge_pts.row(0), huge_pts.row(1))
        );
    }
}
