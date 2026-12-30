//! Row-major dense symbolic matrix backed by hash-consed `rsym-core::ExprId` entries.

use rsym_core::{Arena, ExprId, num};

use crate::error::MatrixError;
use crate::sparse::SparseMatrix;

/// Row-major dense matrix of `ExprId` elements.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<ExprId>,
}

impl DenseMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<ExprId>) -> Result<Self, MatrixError> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("{} elements for ({rows}, {cols})", rows.saturating_mul(cols)),
                got: format!("{} elements", data.len()),
            });
        }
        Ok(Self { rows, cols, data })
    }

    pub fn from_rows(rows_data: Vec<Vec<ExprId>>) -> Result<Self, MatrixError> {
        let rows = rows_data.len();
        if rows == 0 {
            return Ok(Self {
                rows: 0,
                cols: 0,
                data: Vec::new(),
            });
        }
        let cols = rows_data[0].len();
        let mut data = Vec::with_capacity(rows * cols);
        for (i, r) in rows_data.into_iter().enumerate() {
            if r.len() != cols {
                return Err(MatrixError::ShapeMismatch {
                    expected: format!("row {i} length {cols}"),
                    got: format!("{}", r.len()),
                });
            }
            data.extend(r);
        }
        Ok(Self { rows, cols, data })
    }

    pub fn zeros(arena: &mut Arena, rows: usize, cols: usize) -> Result<Self, MatrixError> {
        let zero = arena.intern_int(0)?;
        Ok(Self {
            rows,
            cols,
            data: vec![zero; rows * cols],
        })
    }

    pub fn ones(arena: &mut Arena, rows: usize, cols: usize) -> Result<Self, MatrixError> {
        let one = arena.intern_int(1)?;
        Ok(Self {
            rows,
            cols,
            data: vec![one; rows * cols],
        })
    }

    pub fn eye(arena: &mut Arena, n: usize) -> Result<Self, MatrixError> {
        let zero = arena.intern_int(0)?;
        let one = arena.intern_int(1)?;
        let mut data = vec![zero; n * n];
        for i in 0..n {
            data[i * n + i] = one;
        }
        Ok(Self {
            rows: n,
            cols: n,
            data,
        })
    }

    pub fn diag(arena: &mut Arena, entries: &[ExprId]) -> Result<Self, MatrixError> {
        let n = entries.len();
        let zero = arena.intern_int(0)?;
        let mut data = vec![zero; n * n];
        for (i, &v) in entries.iter().enumerate() {
            data[i * n + i] = v;
        }
        Ok(Self {
            rows: n,
            cols: n,
            data,
        })
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Result<ExprId, MatrixError> {
        if r >= self.rows || c >= self.cols {
            return Err(MatrixError::IndexOutOfBounds {
                row: r,
                col: c,
                rows: self.rows,
                cols: self.cols,
            });
        }
        Ok(self.data[r * self.cols + c])
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: ExprId) -> Result<(), MatrixError> {
        if r >= self.rows || c >= self.cols {
            return Err(MatrixError::IndexOutOfBounds {
                row: r,
                col: c,
                rows: self.rows,
                cols: self.cols,
            });
        }
        self.data[r * self.cols + c] = val;
        Ok(())
    }

    pub fn row(&self, r: usize) -> Result<Vec<ExprId>, MatrixError> {
        if r >= self.rows {
            return Err(MatrixError::IndexOutOfBounds {
                row: r,
                col: 0,
                rows: self.rows,
                cols: self.cols,
            });
        }
        Ok(self.data[r * self.cols..(r + 1) * self.cols].to_vec())
    }

    pub fn col(&self, c: usize) -> Result<Vec<ExprId>, MatrixError> {
        if c >= self.cols {
            return Err(MatrixError::IndexOutOfBounds {
                row: 0,
                col: c,
                rows: self.rows,
                cols: self.cols,
            });
        }
        Ok((0..self.rows).map(|r| self.data[r * self.cols + c]).collect())
    }

    pub fn slice(&self, row_indices: &[usize], col_indices: &[usize]) -> Result<Self, MatrixError> {
        let mut data = Vec::with_capacity(row_indices.len() * col_indices.len());
        for &r in row_indices {
            for &c in col_indices {
                data.push(self.get(r, c)?);
            }
        }
        Ok(Self {
            rows: row_indices.len(),
            cols: col_indices.len(),
            data,
        })
    }

    pub fn transpose(&self) -> Self {
        let mut data = Vec::with_capacity(self.data.len());
        for c in 0..self.cols {
            for r in 0..self.rows {
                data.push(self.data[r * self.cols + c]);
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }

    pub fn trace(&self, arena: &mut Arena) -> Result<ExprId, MatrixError> {
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            });
        }
        if self.rows == 0 {
            return Ok(arena.intern_int(0)?);
        }
        let diag: Vec<ExprId> = (0..self.rows).map(|i| self.data[i * self.cols + i]).collect();
        Ok(arena.add_many(&diag)?)
    }

    pub fn hstack(&self, other: &Self) -> Result<Self, MatrixError> {
        if self.rows != other.rows {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("{} rows", self.rows),
                got: format!("{} rows", other.rows),
            });
        }
        let cols = self.cols + other.cols;
        let mut data = Vec::with_capacity(self.rows * cols);
        for r in 0..self.rows {
            data.extend_from_slice(&self.data[r * self.cols..(r + 1) * self.cols]);
            data.extend_from_slice(&other.data[r * other.cols..(r + 1) * other.cols]);
        }
        Ok(Self {
            rows: self.rows,
            cols,
            data,
        })
    }

    pub fn vstack(&self, other: &Self) -> Result<Self, MatrixError> {
        if self.cols != other.cols {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("{} cols", self.cols),
                got: format!("{} cols", other.cols),
            });
        }
        let mut data = Vec::with_capacity(self.data.len() + other.data.len());
        data.extend_from_slice(&self.data);
        data.extend_from_slice(&other.data);
        Ok(Self {
            rows: self.rows + other.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn neg(&self, arena: &mut Arena) -> Result<Self, MatrixError> {
        let mut data = Vec::with_capacity(self.data.len());
        for &v in &self.data {
            data.push(arena.neg(v)?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn add(&self, arena: &mut Arena, other: &Self) -> Result<Self, MatrixError> {
        if self.shape() != other.shape() {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("{:?}", self.shape()),
                got: format!("{:?}", other.shape()),
            });
        }
        let mut data = Vec::with_capacity(self.data.len());
        for (&a, &b) in self.data.iter().zip(other.data.iter()) {
            data.push(arena.add(a, b)?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn sub(&self, arena: &mut Arena, other: &Self) -> Result<Self, MatrixError> {
        if self.shape() != other.shape() {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("{:?}", self.shape()),
                got: format!("{:?}", other.shape()),
            });
        }
        let mut data = Vec::with_capacity(self.data.len());
        for (&a, &b) in self.data.iter().zip(other.data.iter()) {
            data.push(arena.sub(a, b)?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn scale(&self, arena: &mut Arena, scalar: ExprId) -> Result<Self, MatrixError> {
        let mut data = Vec::with_capacity(self.data.len());
        for &v in &self.data {
            data.push(arena.mul(scalar, v)?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn matmul(&self, arena: &mut Arena, other: &Self) -> Result<Self, MatrixError> {
        if self.cols != other.rows {
            return Err(MatrixError::ShapeMismatch {
                expected: format!("({}, _)", self.cols),
                got: format!("{:?}", other.shape()),
            });
        }
        let mut data = Vec::with_capacity(self.rows * other.cols);
        let mut terms = Vec::with_capacity(self.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                terms.clear();
                for k in 0..self.cols {
                    let a = self.data[i * self.cols + k];
                    let b = other.data[k * other.cols + j];
                    if num::is_exact_zero(arena, a) || num::is_exact_zero(arena, b) {
                        continue;
                    }
                    terms.push(arena.mul(a, b)?);
                }
                if terms.is_empty() {
                    data.push(arena.intern_int(0)?);
                } else {
                    data.push(arena.add_many(&terms)?);
                }
            }
        }
        Ok(Self {
            rows: self.rows,
            cols: other.cols,
            data,
        })
    }

    pub fn to_sparse(&self, arena: &Arena) -> SparseMatrix {
        SparseMatrix::from_dense(arena, self)
    }
}
