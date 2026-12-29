use linfa::Float;
use ndarray::prelude::*;
use ndarray::Data;
use sprs::{CsMat, CsMatView};
use std::ops::Mul;

/// Specifies the methods an inner matrix of a kernel must
/// be able to provide
pub trait Inner {
    type Elem: Float;

    fn dot(&self, rhs: &ArrayView2<Self::Elem>) -> Array2<Self::Elem>;
    fn sum(&self) -> Array1<Self::Elem>;
    fn size(&self) -> usize;
    fn column(&self, i: usize) -> Vec<Self::Elem>;
    fn to_upper_triangle(&self) -> Vec<Self::Elem>;
    fn is_dense(&self) -> bool;
    fn diagonal(&self) -> Array1<Self::Elem>;
}

/// Allows a kernel to have either a dense or a sparse inner
/// matrix in a way that is transparent to the user
#[derive(Debug, Clone, PartialEq)]
pub enum KernelInner<K1: Inner, K2: Inner> {
    Dense(K1),
    Sparse(K2),
}

impl<F: Float, D: Data<Elem = F>> Inner for ArrayBase<D, Ix2> {
    type Elem = F;

    fn dot(&self, rhs: &ArrayView2<F>) -> Array2<F> {
        self.dot(rhs)
    }
    fn sum(&self) -> Array1<F> {
        self.sum_axis(Axis(1))
    }
    fn size(&self) -> usize {
        self.ncols()
    }
    fn column(&self, i: usize) -> Vec<F> {
        self.column(i).to_vec()
    }
    fn to_upper_triangle(&self) -> Vec<F> {
        self.indexed_iter()
            .filter(|((row, col), _)| col > row)
            .map(|(_, val)| *val)
            .collect()
    }

    fn diagonal(&self) -> Array1<F> {
        self.diag().to_owned()
    }

    fn is_dense(&self) -> bool {
        true
    }
}

fn sparse_upper_triangle<F: Float>(mat: &CsMatView<'_, F>) -> Vec<F> {
    let rows = mat.rows();
    let cols = mat.cols();
    let active_rows = rows.min(cols.saturating_sub(1));
    let tri_offset = |r: usize| {
        let pair = if r & 1 == 0 {
            (r / 2) * (r + 1)
        } else {
            r * r.div_ceil(2)
        };
        r * cols - pair
    };
    let total = tri_offset(active_rows);
    let mut out = vec![F::zero(); total];
    for (&val, (row, col)) in mat.iter() {
        if col > row {
            out[tri_offset(row) + (col - row - 1)] += val;
        }
    }
    out
}

impl<F: Float> Inner for CsMat<F> {
    type Elem = F;

    fn dot(&self, rhs: &ArrayView2<F>) -> Array2<F> {
        self.mul(rhs)
    }
    fn sum(&self) -> Array1<F> {
        let mut sum = Array1::zeros(self.rows());
        for (val, i) in self.iter() {
            let (row, _) = i;
            sum[row] += *val;
        }

        sum
    }
    fn size(&self) -> usize {
        self.cols()
    }
    fn column(&self, i: usize) -> Vec<F> {
        let zero = F::zero();
        (0..self.size())
            .map(|j| *self.get(j, i).unwrap_or(&zero))
            .collect::<Vec<_>>()
    }
    fn to_upper_triangle(&self) -> Vec<F> {
        sparse_upper_triangle(&self.view())
    }

    fn diagonal(&self) -> Array1<F> {
        let diag_sprs = self.diag();
        let mut diag = Array1::zeros(diag_sprs.dim());
        for (sparse_i, sparse_elem) in diag_sprs.iter() {
            diag[sparse_i] = *sparse_elem;
        }
        diag
    }

    fn is_dense(&self) -> bool {
        false
    }
}

impl<F: Float> Inner for CsMatView<'_, F> {
    type Elem = F;

    fn dot(&self, rhs: &ArrayView2<F>) -> Array2<F> {
        self.mul(rhs)
    }
    fn sum(&self) -> Array1<F> {
        let mut sum = Array1::zeros(self.rows());
        for (val, i) in self.iter() {
            let (row, _) = i;
            sum[row] += *val;
        }

        sum
    }
    fn size(&self) -> usize {
        self.cols()
    }
    fn column(&self, i: usize) -> Vec<F> {
        let zero = F::zero();
        (0..self.size())
            .map(|j| *self.get(j, i).unwrap_or(&zero))
            .collect::<Vec<_>>()
    }
    fn to_upper_triangle(&self) -> Vec<F> {
        sparse_upper_triangle(self)
    }
    fn diagonal(&self) -> Array1<F> {
        let diag_sprs = self.diag();
        let mut diag = Array1::zeros(diag_sprs.dim());
        for (sparse_i, sparse_elem) in diag_sprs.iter() {
            diag[sparse_i] = *sparse_elem;
        }
        diag
    }
    fn is_dense(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::Inner;
    use ndarray::array;
    use sprs::{CsMat, TriMat};

    #[test]
    fn sparse_sum_matches_dense_row_sums() {
        let mut tri = TriMat::new((2, 2));
        tri.add_triplet(0, 1, 5.0_f64);
        let cs = tri.to_csr();
        let dense = cs.to_dense();

        let expected = array![5.0, 0.0];
        assert_eq!(Inner::sum(&dense), expected);
        assert_eq!(Inner::sum(&cs), expected);
        assert_eq!(Inner::sum(&cs.view()), expected);
    }

    #[test]
    fn sparse_column_uses_positive_zero() {
        let mut tri = TriMat::new((2, 2));
        tri.add_triplet(0, 1, 5.0_f64);
        let cs = tri.to_csr();

        for val in Inner::column(&cs, 0) {
            assert_eq!(val, 0.0);
            assert!(!val.is_sign_negative());
        }
        for val in Inner::column(&cs.view(), 0) {
            assert_eq!(val, 0.0);
            assert!(!val.is_sign_negative());
        }
    }

    #[test]
    fn sparse_upper_triangle_matches_dense() {
        let mut tri = TriMat::new((4, 4));
        tri.add_triplet(0, 1, 1.0_f64);
        tri.add_triplet(0, 3, 2.0);
        tri.add_triplet(1, 0, 9.0);
        tri.add_triplet(1, 2, 3.0);
        tri.add_triplet(2, 2, 7.0);
        tri.add_triplet(2, 3, 4.0);
        let csr: CsMat<f64> = tri.to_csr();
        let csc: CsMat<f64> = tri.to_csc();
        let expected = Inner::to_upper_triangle(&csr.to_dense());

        assert_eq!(Inner::to_upper_triangle(&csr), expected);
        assert_eq!(Inner::to_upper_triangle(&csr.view()), expected);
        assert_eq!(Inner::to_upper_triangle(&csc), expected);
        assert_eq!(Inner::to_upper_triangle(&csc.view()), expected);

        // Edge shapes: 0x0, 1x1, 3x5, 5x3
        for (rows, cols) in [(0, 0), (1, 1), (3, 5), (5, 3)] {
            let mut t = TriMat::new((rows, cols));
            if rows > 0 && cols > 1 {
                t.add_triplet(0, cols - 1, 2.5_f64);
            }
            if rows > 1 && cols > 2 {
                t.add_triplet(1, 2, -1.5_f64);
            }
            let mat: CsMat<f64> = t.to_csr();
            let exp = Inner::to_upper_triangle(&mat.to_dense());
            assert_eq!(Inner::to_upper_triangle(&mat), exp);
            assert_eq!(Inner::to_upper_triangle(&mat.view()), exp);
        }
    }
}
