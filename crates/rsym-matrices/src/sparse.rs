//! Compressed Sparse Row (CSR) symbolic matrix with sorted column indices per row.

use std::collections::BTreeMap;

use rsym_core::{Arena, ExprId, num};

use crate::dense::DenseMatrix;
use crate::error::MatrixError;

/// CSR symbolic matrix omitting exact zero entries; `col_idx` is strictly increasing per row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseMatrix {
    pub rows: usize,
    pub cols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<ExprId>,
}

impl SparseMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            row_ptr: vec![0; rows + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    pub fn eye(arena: &mut Arena, n: usize) -> Result<Self, MatrixError> {
        let one = arena.intern_int(1)?;
        Ok(Self {
            rows: n,
            cols: n,
            row_ptr: (0..=n).collect(),
            col_idx: (0..n).collect(),
            values: vec![one; n],
        })
    }

    pub fn from_triplets(
        arena: &mut Arena,
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, ExprId)],
    ) -> Result<Self, MatrixError> {
        let mut by_pos: BTreeMap<(usize, usize), ExprId> = BTreeMap::new();
        for &(r, c, v) in triplets {
            if r >= rows || c >= cols {
                return Err(MatrixError::IndexOutOfBounds {
                    row: r,
                    col: c,
                    rows,
                    cols,
                });
            }
            if num::is_exact_zero(arena, v) {
                continue;
            }
            if let Some(prev) = by_pos.get(&((r, c))).copied() {
                let sum = arena.add(prev, v)?;
                if num::is_exact_zero(arena, sum) {
                    by_pos.remove(&(r, c));
                } else {
                    by_pos.insert((r, c), sum);
                }
            } else {
                by_pos.insert((r, c), v);
            }
        }

        let mut row_ptr = vec![0; rows + 1];
        let mut col_idx = Vec::with_capacity(by_pos.len());
        let mut values = Vec::with_capacity(by_pos.len());
        for ((r, c), v) in by_pos {
            row_ptr[r + 1] += 1;
            col_idx.push(c);
            values.push(v);
        }
        for r in 0..rows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    pub fn from_dense(arena: &Arena, m: &DenseMatrix) -> Self {
        let mut row_ptr = Vec::with_capacity(m.rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for r in 0..m.rows {
            for c in 0..m.cols {
                let v = m.data[r * m.cols + c];
                if !num::is_exact_zero(arena, v) {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Self {
            rows: m.rows,
            cols: m.cols,
            row_ptr,
            col_idx,
            values,
        }
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn get(&self, arena: &mut Arena, r: usize, c: usize) -> Result<ExprId, MatrixError> {
        if r >= self.rows || c >= self.cols {
            return Err(MatrixError::IndexOutOfBounds {
                row: r,
                col: c,
                rows: self.rows,
                cols: self.cols,
            });
        }
        let slice = &self.col_idx[self.row_ptr[r]..self.row_ptr[r + 1]];
        if let Ok(pos) = slice.binary_search(&c) {
            Ok(self.values[self.row_ptr[r] + pos])
        } else {
            Ok(arena.intern_int(0)?)
        }
    }

    pub fn to_dense(&self, arena: &mut Arena) -> Result<DenseMatrix, MatrixError> {
        let zero = arena.intern_int(0)?;
        let mut data = vec![zero; self.rows * self.cols];
        for r in 0..self.rows {
            for p in self.row_ptr[r]..self.row_ptr[r + 1] {
                data[r * self.cols + self.col_idx[p]] = self.values[p];
            }
        }
        Ok(DenseMatrix {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn transpose(&self) -> Self {
        let mut counts = vec![0usize; self.cols];
        for &c in &self.col_idx {
            counts[c] += 1;
        }
        let mut row_ptr = vec![0usize; self.cols + 1];
        for c in 0..self.cols {
            row_ptr[c + 1] = row_ptr[c] + counts[c];
        }
        let mut next = row_ptr[..self.cols].to_vec();
        let mut col_idx = vec![0usize; self.nnz()];
        let mut values = self.values.clone();
        for r in 0..self.rows {
            for p in self.row_ptr[r]..self.row_ptr[r + 1] {
                let c = self.col_idx[p];
                let dst = next[c];
                next[c] += 1;
                col_idx[dst] = r;
                values[dst] = self.values[p];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            row_ptr,
            col_idx,
            values,
        }
    }

    pub fn neg(&self, arena: &mut Arena) -> Result<Self, MatrixError> {
        let mut values = Vec::with_capacity(self.values.len());
        for &v in &self.values {
            values.push(arena.neg(v)?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values,
        })
    }

    pub fn scale(&self, arena: &mut Arena, scalar: ExprId) -> Result<Self, MatrixError> {
        if num::is_exact_zero(arena, scalar) {
            return Ok(Self::zeros(self.rows, self.cols));
        }
        let mut row_ptr = Vec::with_capacity(self.rows + 1);
        let mut col_idx = Vec::with_capacity(self.nnz());
        let mut values = Vec::with_capacity(self.nnz());
        row_ptr.push(0);
        for r in 0..self.rows {
            for p in self.row_ptr[r]..self.row_ptr[r + 1] {
                let prod = arena.mul(scalar, self.values[p])?;
                if !num::is_exact_zero(arena, prod) {
                    col_idx.push(self.col_idx[p]);
                    values.push(prod);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    pub fn add(&self, arena: &mut Arena, other: &Self) -> Result<Self, MatrixError> {
        self.combine(arena, other, false)
    }

    pub fn sub(&self, arena: &mut Arena, other: &Self) -> Result<Self, MatrixError> {
        self.combine(arena, other, true)
    }

    fn combine(&self, arena: &mut Arena, other: &Self, sub: bool) -> Result<Self, MatrixError> {
        if self.shape() != other.shape() {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("{:?}", self.shape()),
                got: format!("{:?}", other.shape()),
            });
        }
        let mut row_ptr = Vec::with_capacity(self.rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);

        for r in 0..self.rows {
            let mut pa = self.row_ptr[r];
            let ea = self.row_ptr[r + 1];
            let mut pb = other.row_ptr[r];
            let eb = other.row_ptr[r + 1];
            while pa < ea || pb < eb {
                if pa < ea && (pb >= eb || self.col_idx[pa] < other.col_idx[pb]) {
                    col_idx.push(self.col_idx[pa]);
                    values.push(self.values[pa]);
                    pa += 1;
                } else if pb < eb && (pa >= ea || other.col_idx[pb] < self.col_idx[pa]) {
                    let v = if sub {
                        arena.neg(other.values[pb])?
                    } else {
                        other.values[pb]
                    };
                    if !num::is_exact_zero(arena, v) {
                        col_idx.push(other.col_idx[pb]);
                        values.push(v);
                    }
                    pb += 1;
                } else {
                    let v = if sub {
                        arena.sub(self.values[pa], other.values[pb])?
                    } else {
                        arena.add(self.values[pa], other.values[pb])?
                    };
                    if !num::is_exact_zero(arena, v) {
                        col_idx.push(self.col_idx[pa]);
                        values.push(v);
                    }
                    pa += 1;
                    pb += 1;
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    pub fn matmul(&self, arena: &mut Arena, other: &Self) -> Result<Self, MatrixError> {
        if self.cols != other.rows {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("({}, _)", self.cols),
                got: format!("{:?}", other.shape()),
            });
        }
        let mut row_ptr = Vec::with_capacity(self.rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);

        for r in 0..self.rows {
            let mut acc: BTreeMap<usize, Vec<ExprId>> = BTreeMap::new();
            for pa in self.row_ptr[r]..self.row_ptr[r + 1] {
                let k = self.col_idx[pa];
                let a = self.values[pa];
                for pb in other.row_ptr[k]..other.row_ptr[k + 1] {
                    let c = other.col_idx[pb];
                    let prod = arena.mul(a, other.values[pb])?;
                    acc.entry(c).or_default().push(prod);
                }
            }
            for (c, terms) in acc {
                let sum = arena.add_many(&terms)?;
                if !num::is_exact_zero(arena, sum) {
                    col_idx.push(c);
                    values.push(sum);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            rows: self.rows,
            cols: other.cols,
            row_ptr,
            col_idx,
            values,
        })
    }
}
