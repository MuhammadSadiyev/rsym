use std::sync::Arc;

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PySlice, PyTuple};
use rsym_core::{AssumptionBits, ExprId};

use crate::Context;
use crate::ctx_state::*;
use crate::expr::Expr;
pub(crate) fn alloc_matrix_from_dense_and_gc(
    ctx: &Arc<SharedContext>,
    guard: &mut PyContext,
    m: rsym_matrices::DenseMatrix,
) -> Matrix {
    let slots = guard.alloc_roots_and_gc(&m.data, &ctx.pending_frees);
    Matrix {
        ctx: Arc::clone(ctx),
        rows: m.rows,
        cols: m.cols,
        slots,
    }
}

pub(crate) fn alloc_matrix_from_dense(
    ctx: &Arc<SharedContext>,
    guard: &mut PyContext,
    m: rsym_matrices::DenseMatrix,
) -> Matrix {
    let mut slots = Vec::with_capacity(m.data.len());
    for id in m.data {
        slots.push(guard.alloc_root(id, &ctx.pending_frees));
    }
    Matrix {
        ctx: Arc::clone(ctx),
        rows: m.rows,
        cols: m.cols,
        slots,
    }
}

pub(crate) fn alloc_sparse_from_csr(
    ctx: &Arc<SharedContext>,
    guard: &mut PyContext,
    s: rsym_matrices::SparseMatrix,
) -> SparseMatrix {
    let mut value_slots = Vec::with_capacity(s.values.len());
    for id in s.values {
        value_slots.push(guard.alloc_root(id, &ctx.pending_frees));
    }
    SparseMatrix {
        ctx: Arc::clone(ctx),
        rows: s.rows,
        cols: s.cols,
        row_ptr: s.row_ptr,
        col_idx: s.col_idx,
        value_slots,
    }
}

pub(crate) fn extract_matrix_elem(ctx: &Arc<SharedContext>, obj: &Bound<'_, PyAny>) -> PyResult<PyOperand> {
    if let Ok(op) = extract_py_operand(ctx, obj) {
        return Ok(op);
    }
    Err(PyTypeError::new_err(format!(
        "unsupported matrix entry type: {}",
        obj.get_type().name()?
    )))
}

pub(crate) fn infer_ctx_from_matrix_args(args: &Bound<'_, PyTuple>) -> Arc<SharedContext> {
    if args.len() == 1
        && let Ok(first) = args.get_item(0)
        && let Ok(it) = first.try_iter()
    {
        for item in it.flatten() {
            if let Ok(e) = item.cast::<Expr>() {
                return Arc::clone(&e.borrow().ctx);
            }
            if let Ok(sub) = item.try_iter() {
                for cell in sub.flatten() {
                    if let Ok(e) = cell.cast::<Expr>() {
                        return Arc::clone(&e.borrow().ctx);
                    }
                }
            }
        }
    } else if args.len() == 3
        && let Ok(flat) = args.get_item(2)
        && let Ok(it) = flat.try_iter()
    {
        for item in it.flatten() {
            if let Ok(e) = item.cast::<Expr>() {
                return Arc::clone(&e.borrow().ctx);
            }
        }
    }
    default_ctx_arc()
}

pub(crate) fn build_matrix_from_args(ctx: &Arc<SharedContext>, args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
    let (rows, cols, ops): (usize, usize, Vec<PyOperand>) = match args.len() {
        0 => (0, 0, Vec::new()),
        1 => {
            let arg = args.get_item(0)?;
            if let Ok(m) = arg.cast::<Matrix>() {
                let mref = m.borrow();
                ensure_same_ctx(ctx, &mref.ctx)?;
                let mut guard = ctx.lock_state();
                let ids: Vec<ExprId> = mref.slots.iter().map(|&s| guard.get_root(s)).collect();
                let dm = rsym_matrices::DenseMatrix {
                    rows: mref.rows,
                    cols: mref.cols,
                    data: ids,
                };
                return Ok(alloc_matrix_from_dense(ctx, &mut guard, dm));
            }
            // SymPy Matrix interop via `.rows`, `.cols`, `.tolist()`
            if arg.hasattr("rows")? && arg.hasattr("cols")? && arg.hasattr("tolist")? {
                let r = arg.getattr("rows")?.extract::<usize>()?;
                let c = arg.getattr("cols")?.extract::<usize>()?;
                let list = arg.call_method0("tolist")?;
                let mut ops = Vec::with_capacity(r * c);
                for row_obj in list.try_iter()? {
                    for cell in row_obj?.try_iter()? {
                        let cell_b = cell?;
                        let ctx_wrap = Context {
                            inner: Arc::clone(ctx),
                        };
                        let e = ctx_wrap.from_sympy(arg.py(), &cell_b)?;
                        let guard = ctx.lock_state();
                        let eid = guard.get_root(e.slot);
                        drop(guard);
                        let mut guard2 = ctx.lock_state();
                        let slot = guard2.alloc_root(eid, &ctx.pending_frees);
                        drop(guard2);
                        ops.push(PyOperand::Slot(slot));
                    }
                }
                let mut guard = ctx.lock_state();
                let mut ids = Vec::with_capacity(ops.len());
                for op in ops {
                    if let PyOperand::Slot(s) = op {
                        ids.push(guard.get_root(s));
                        ctx.enqueue_free(s);
                    }
                }
                let dm = rsym_matrices::DenseMatrix::new(r, c, ids).map_err(map_matrix_err)?;
                return Ok(alloc_matrix_from_dense(ctx, &mut guard, dm));
            }
            let items: Vec<Bound<'_, PyAny>> = arg.try_iter()?.collect::<PyResult<_>>()?;
            if items.is_empty() {
                (0, 0, Vec::new())
            } else {
                let first_is_row = !items[0].is_instance_of::<Expr>()
                    && !items[0].is_instance_of::<PyInt>()
                    && !items[0].is_instance_of::<PyFloat>()
                    && !items[0].is_instance_of::<PyBool>()
                    && items[0].try_iter().is_ok();
                if first_is_row {
                    let r = items.len();
                    let first_row: Vec<Bound<'_, PyAny>> =
                        items[0].try_iter()?.collect::<PyResult<_>>()?;
                    let c = first_row.len();
                    let mut ops = Vec::with_capacity(r * c);
                    for cell in &first_row {
                        ops.push(extract_matrix_elem(ctx, cell)?);
                    }
                    for (ri, row_obj) in items.iter().enumerate().skip(1) {
                        let row: Vec<Bound<'_, PyAny>> =
                            row_obj.try_iter()?.collect::<PyResult<_>>()?;
                        if row.len() != c {
                            return Err(PyValueError::new_err(format!(
                                "matrix row {ri} has length {}, expected {c}",
                                row.len()
                            )));
                        }
                        for cell in &row {
                            ops.push(extract_matrix_elem(ctx, cell)?);
                        }
                    }
                    (r, c, ops)
                } else {
                    let r = items.len();
                    let mut ops = Vec::with_capacity(r);
                    for cell in &items {
                        ops.push(extract_matrix_elem(ctx, cell)?);
                    }
                    (r, 1, ops)
                }
            }
        }
        3 => {
            let r = args.get_item(0)?.extract::<usize>()?;
            let c = args.get_item(1)?.extract::<usize>()?;
            let flat = args.get_item(2)?;
            let items: Vec<Bound<'_, PyAny>> = flat.try_iter()?.collect::<PyResult<_>>()?;
            if items.len() != r * c {
                return Err(PyValueError::new_err(format!(
                    "expected {} elements for ({r}, {c}), got {}",
                    r * c,
                    items.len()
                )));
            }
            let mut ops = Vec::with_capacity(items.len());
            for cell in &items {
                ops.push(extract_matrix_elem(ctx, cell)?);
            }
            (r, c, ops)
        }
        _ => {
            return Err(PyTypeError::new_err(
                "Matrix() expects (), (rows_or_vec), or (rows, cols, flat_list)",
            ));
        }
    };

    let mut guard = ctx.lock_state();
    let mut ids = Vec::with_capacity(ops.len());
    for op in ops {
        ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
    }
    let dm = rsym_matrices::DenseMatrix::new(rows, cols, ids).map_err(map_matrix_err)?;
    Ok(alloc_matrix_from_dense_and_gc(ctx, &mut guard, dm))
}

pub(crate) fn normalize_index(idx: isize, len: usize) -> PyResult<usize> {
    let i = if idx < 0 { idx + len as isize } else { idx };
    if i < 0 || i >= len as isize {
        Err(PyIndexError::new_err(format!(
            "matrix index {idx} out of range for size {len}"
        )))
    } else {
        Ok(i as usize)
    }
}

pub(crate) fn expand_slice_indices(obj: &Bound<'_, PyAny>, len: usize) -> PyResult<Vec<usize>> {
    if let Ok(sl) = obj.cast::<PySlice>() {
        let ind = sl.indices(len as isize)?;
        let mut out = Vec::new();
        let mut cur = ind.start;
        if ind.step > 0 {
            while cur < ind.stop {
                out.push(cur as usize);
                cur += ind.step;
            }
        } else {
            while cur > ind.stop {
                out.push(cur as usize);
                cur += ind.step;
            }
        }
        Ok(out)
    } else {
        Ok(vec![normalize_index(obj.extract::<isize>()?, len)?])
    }
}


/// Domain-backed dense symbolic matrix (`IBig`/`PolyZZ` Bareiss & Berkowitz).
#[pyclass]
pub struct Matrix {
    pub(crate) ctx: Arc<SharedContext>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) slots: Vec<u32>,
}

impl Drop for Matrix {
    fn drop(&mut self) {
        for &slot in &self.slots {
            self.ctx.enqueue_free(slot);
        }
    }
}

impl Matrix {
    pub(crate) fn dense_locked(&self, guard: &PyContext) -> rsym_matrices::DenseMatrix {
        let data = self.slots.iter().map(|&s| guard.get_root(s)).collect();
        rsym_matrices::DenseMatrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    fn apply_scalar(&self, other: &Bound<'_, PyAny>, reverse: bool) -> PyResult<Matrix> {
        let op = extract_py_operand(&self.ctx, other)?;
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let s = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let _ = reverse;
        let out = dm.scale(&mut guard.arena, s).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }
}

#[pymethods]
impl Matrix {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let ctx = infer_ctx_from_matrix_args(args);
        build_matrix_from_args(&ctx, args)
    }

    #[getter]
    fn rows(&self) -> usize {
        self.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.cols
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[getter]
    #[pyo3(name = "T")]
    fn t(&self) -> Matrix {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let tr = dm.transpose();
        alloc_matrix_from_dense(&self.ctx, &mut guard, tr)
    }

    fn __len__(&self) -> usize {
        self.slots.len()
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(tup) = key.cast::<PyTuple>() {
            if tup.len() != 2 {
                return Err(PyIndexError::new_err("matrix indexing expects 1 or 2 indices"));
            }
            let r_key = tup.get_item(0)?;
            let c_key = tup.get_item(1)?;
            let r_is_int = r_key.is_instance_of::<PyInt>();
            let c_is_int = c_key.is_instance_of::<PyInt>();
            if r_is_int && c_is_int {
                let r = normalize_index(r_key.extract::<isize>()?, self.rows)?;
                let c = normalize_index(c_key.extract::<isize>()?, self.cols)?;
                let mut guard = self.ctx.lock_state();
                let id = guard.get_root(self.slots[r * self.cols + c]);
                let slot = guard.alloc_root(id, &self.ctx.pending_frees);
                drop(guard);
                return Ok(Py::new(
                    py,
                    Expr {
                        ctx: Arc::clone(&self.ctx),
                        slot,
                    },
                )?
                .into_any());
            }
            let r_idxs = expand_slice_indices(&r_key, self.rows)?;
            let c_idxs = expand_slice_indices(&c_key, self.cols)?;
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            let sub = dm.slice(&r_idxs, &c_idxs).map_err(map_matrix_err)?;
            let m = alloc_matrix_from_dense(&self.ctx, &mut guard, sub);
            drop(guard);
            return Ok(Py::new(py, m)?.into_any());
        }
        let idx = normalize_index(key.extract::<isize>()?, self.slots.len())?;
        let mut guard = self.ctx.lock_state();
        let id = guard.get_root(self.slots[idx]);
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Py::new(
            py,
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            },
        )?
        .into_any())
    }

    fn tolist(&self) -> Vec<Vec<Expr>> {
        let mut guard = self.ctx.lock_state();
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut row = Vec::with_capacity(self.cols);
            for c in 0..self.cols {
                let id = guard.get_root(self.slots[r * self.cols + c]);
                let slot = guard.alloc_root(id, &self.ctx.pending_frees);
                row.push(Expr {
                    ctx: Arc::clone(&self.ctx),
                    slot,
                });
            }
            out.push(row);
        }
        out
    }

    #[pyo3(signature = (evaluate = true))]
    fn to_sympy(&self, py: Python<'_>, evaluate: bool) -> PyResult<Py<PyAny>> {
        let mut rows_py = Vec::with_capacity(self.rows);
        for row in self.tolist() {
            let mut r_py = Vec::with_capacity(self.cols);
            for e in row {
                r_py.push(e.to_sympy(py, evaluate)?);
            }
            rows_py.push(r_py);
        }
        let sympy = py.import("sympy")?;
        let mat_cls = sympy.getattr("Matrix")?;
        Ok(mat_cls.call1((rows_py,))?.unbind())
    }

    fn to_sparse(&self) -> SparseMatrix {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let sp = dm.to_sparse(&guard.arena);
        alloc_sparse_from_csr(&self.ctx, &mut guard, sp)
    }

    fn __str__(&self) -> String {
        let guard = self.ctx.lock_state();
        let mut rows_s = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut cells = Vec::with_capacity(self.cols);
            for c in 0..self.cols {
                let id = guard.get_root(self.slots[r * self.cols + c]);
                cells.push(guard.arena.display_expr(id));
            }
            rows_s.push(format!("[{}]", cells.join(", ")));
        }
        format!("Matrix([{}])", rows_s.join(", "))
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(om) = other.cast::<Matrix>() else {
            return Ok(false);
        };
        let oref = om.borrow();
        if !Arc::ptr_eq(&self.ctx, &oref.ctx) || self.rows != oref.rows || self.cols != oref.cols {
            return Ok(false);
        }
        let guard = self.ctx.lock_state();
        Ok(self
            .slots
            .iter()
            .zip(oref.slots.iter())
            .all(|(&a, &b)| guard.get_root(a) == guard.get_root(b)))
    }

    fn __neg__(&self) -> PyResult<Matrix> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let out = dm.neg(&mut guard.arena).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn __add__(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = other.dense_locked(&guard);
        let out = a.add(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn __sub__(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = other.dense_locked(&guard);
        let out = a.sub(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        if let Ok(om) = other.cast::<Matrix>() {
            let oref = om.borrow();
            ensure_same_ctx(&self.ctx, &oref.ctx)?;
            let mut guard = self.ctx.lock_state();
            let a = self.dense_locked(&guard);
            let b = oref.dense_locked(&guard);
            let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
            return Ok(alloc_matrix_from_dense_and_gc(&self.ctx, &mut guard, out));
        }
        self.apply_scalar(other, false)
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        self.apply_scalar(other, true)
    }

    fn __matmul__(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = other.dense_locked(&guard);
        let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense_and_gc(&self.ctx, &mut guard, out))
    }

    fn trace(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let tr = dm.trace(&mut guard.arena).map_err(map_matrix_err)?;
        let slot = guard.alloc_root(tr, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn hstack(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let out = self
            .dense_locked(&guard)
            .hstack(&other.dense_locked(&guard))
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn vstack(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let out = self
            .dense_locked(&guard)
            .vstack(&other.dense_locked(&guard))
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn det(&self) -> PyResult<Expr> {
        if self.rows != self.cols {
            return Err(map_matrix_err(rsym_matrices::MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            }));
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            // Bareiss runs completely lock-free!
            let rq = lm.det().map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let id = rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?;
            let slot = guard.alloc_root_and_gc(id, &self.ctx.pending_frees);
            drop(guard);
            return Ok(Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            });
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let id = rsym_matrices::det(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let slot = guard.alloc_root_and_gc(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn rank(&self) -> PyResult<usize> {
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            return Ok(lm.rank());
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        rsym_matrices::rank(&mut guard.arena, &dm).map_err(map_matrix_err)
    }

    fn rref(&self) -> PyResult<(Matrix, Vec<usize>)> {
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let (rows, cols, rqs, pivots) = lm.rref();
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut data = Vec::with_capacity(rqs.len());
            for rq in rqs {
                data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
            }
            let mat = alloc_matrix_from_dense_and_gc(
                &self.ctx,
                &mut guard,
                rsym_matrices::DenseMatrix { rows, cols, data },
            );
            return Ok((mat, pivots));
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let (out, pivots) = rsym_matrices::rref(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        Ok((alloc_matrix_from_dense_and_gc(&self.ctx, &mut guard, out), pivots))
    }

    fn inv(&self) -> PyResult<Matrix> {
        if self.rows != self.cols {
            return Err(map_matrix_err(rsym_matrices::MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            }));
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let (n, rqs) = lm.inv().map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut data = Vec::with_capacity(rqs.len());
            for rq in rqs {
                data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
            }
            return Ok(alloc_matrix_from_dense_and_gc(
                &self.ctx,
                &mut guard,
                rsym_matrices::DenseMatrix {
                    rows: n,
                    cols: n,
                    data,
                },
            ));
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let out = rsym_matrices::inv(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense_and_gc(&self.ctx, &mut guard, out))
    }

    fn nullspace(&self) -> PyResult<Vec<Matrix>> {
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let vecs = lm.nullspace();
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut id_vecs = Vec::with_capacity(vecs.len());
            for v in vecs {
                let mut data = Vec::with_capacity(v.len());
                for rq in v {
                    data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
                }
                id_vecs.push(data);
            }
            let out = guard.root_batch_and_gc(&self.ctx.pending_frees, |b| {
                id_vecs
                    .into_iter()
                    .map(|data| Matrix {
                        ctx: Arc::clone(&self.ctx),
                        rows: self.cols,
                        cols: 1,
                        slots: b.push_slice(&data),
                    })
                    .collect::<Vec<Matrix>>()
            });
            return Ok(out);
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let vecs = rsym_matrices::nullspace(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let out = guard.root_batch_and_gc(&self.ctx.pending_frees, |b| {
            vecs.into_iter()
                .map(|v| Matrix {
                    ctx: Arc::clone(&self.ctx),
                    rows: v.rows,
                    cols: v.cols,
                    slots: b.push_slice(&v.data),
                })
                .collect()
        });
        Ok(out)
    }

    fn columnspace(&self) -> PyResult<Vec<Matrix>> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let vecs = rsym_matrices::columnspace(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let out = guard.root_batch_and_gc(&self.ctx.pending_frees, |b| {
            vecs.into_iter()
                .map(|v| Matrix {
                    ctx: Arc::clone(&self.ctx),
                    rows: v.rows,
                    cols: v.cols,
                    slots: b.push_slice(&v.data),
                })
                .collect()
        });
        Ok(out)
    }

    fn lu_solve(&self, rhs: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &rhs.ctx)?;
        if self.rows != rhs.rows {
            return Err(map_matrix_err(rsym_matrices::MatrixError::ShapeMismatch {
                expected: format!("{} rows", self.rows),
                got: format!("{} rows", rhs.rows),
            }));
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let aug = self
                .dense_locked(&guard)
                .hstack(&rhs.dense_locked(&guard))
                .map_err(map_matrix_err)?;
            rsym_matrices::try_lift_matrix(&mut guard.arena, aug.rows, aug.cols, &aug.data, &[])
        };
        if let Some(lm) = lifted {
            let (rows, cols, rqs) = lm.solve_augmented(self.cols).map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut data = Vec::with_capacity(rqs.len());
            for rq in rqs {
                data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
            }
            return Ok(alloc_matrix_from_dense_and_gc(
                &self.ctx,
                &mut guard,
                rsym_matrices::DenseMatrix { rows, cols, data },
            ));
        }
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = rhs.dense_locked(&guard);
        let out = rsym_matrices::lu_solve(&mut guard.arena, &a, &b).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense_and_gc(&self.ctx, &mut guard, out))
    }

    fn solve(&self, rhs: &Matrix) -> PyResult<Matrix> {
        self.lu_solve(rhs)
    }

    #[pyo3(signature = (var = None))]
    fn charpoly(&self, var: Option<&Expr>) -> PyResult<Expr> {
        if self.rows != self.cols {
            return Err(map_matrix_err(rsym_matrices::MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            }));
        }
        if let Some(v) = var {
            ensure_same_ctx(&self.ctx, &v.ctx)?;
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let coeffs = lm.charpoly_coeffs().map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let vid = match var {
                Some(v) => guard.get_root(v.slot),
                None => guard
                    .arena
                    .intern_symbol("lambda", AssumptionBits::default_symbol())
                    .map_err(map_arena_err)?,
            };
            let id = rsym_matrices::charpoly_coeffs_to_expr(&mut guard.arena, coeffs, &gens, vid)
                .map_err(map_matrix_err)?;
            let slot = guard.alloc_root_and_gc(id, &self.ctx.pending_frees);
            drop(guard);
            return Ok(Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            });
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let vid = match var {
            Some(v) => guard.get_root(v.slot),
            None => guard
                .arena
                .intern_symbol("lambda", AssumptionBits::default_symbol())
                .map_err(map_arena_err)?,
        };
        let id = rsym_matrices::charpoly(&mut guard.arena, &dm, vid).map_err(map_matrix_err)?;
        let slot = guard.alloc_root_and_gc(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn eigenvals(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let pairs: Vec<(Expr, u32)> = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            let vals = rsym_matrices::eigenvals(&mut guard.arena, &dm).map_err(map_matrix_err)?;
            guard.root_batch_and_gc(&self.ctx.pending_frees, |b| {
                vals.into_iter()
                    .map(|(id, mult)| {
                        (
                            Expr {
                                ctx: Arc::clone(&self.ctx),
                                slot: b.push(id),
                            },
                            mult,
                        )
                    })
                    .collect()
            })
        };
        // Insert into PyDict AFTER releasing `state` mutex (dict.set_item calls Expr::__hash__!).
        let dict = PyDict::new(py);
        for (e, mult) in pairs {
            dict.set_item(e, mult)?;
        }
        Ok(dict.unbind())
    }

    fn eigenvects(&self) -> PyResult<Vec<(Expr, u32, Vec<Matrix>)>> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let res = rsym_matrices::eigenvects(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let out = guard.root_batch_and_gc(&self.ctx.pending_frees, |b| {
            res.into_iter()
                .map(|(val_id, mult, vecs)| {
                    let val_e = Expr {
                        ctx: Arc::clone(&self.ctx),
                        slot: b.push(val_id),
                    };
                    let basis = vecs
                        .into_iter()
                        .map(|v| Matrix {
                            ctx: Arc::clone(&self.ctx),
                            rows: v.rows,
                            cols: v.cols,
                            slots: b.push_slice(&v.data),
                        })
                        .collect();
                    (val_e, mult, basis)
                })
                .collect()
        });
        Ok(out)
    }

    fn jacobian(&self, vars: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        let items: Vec<Bound<'_, PyAny>> = vars.try_iter()?.collect::<PyResult<_>>()?;
        let var_ops: Vec<PyOperand> = items
            .iter()
            .map(|it| extract_py_operand(&self.ctx, it))
            .collect::<PyResult<_>>()?;
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let mut var_ids = Vec::with_capacity(var_ops.len());
        for op in var_ops {
            var_ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let jac =
            rsym_matrices::jacobian(&mut guard.arena, &dm, &var_ids).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense_and_gc(&self.ctx, &mut guard, jac))
    }

    #[pyo3(signature = (ratio = 1.7, max_steps = 256))]
    fn simplify(&self, ratio: f64, max_steps: usize) -> PyResult<Matrix> {
        let cfg = rsym_simplify::SimplifyConfig { ratio, max_steps };
        let mut guard = self.ctx.lock_state();
        let mut data = Vec::with_capacity(self.slots.len());
        for &s in &self.slots {
            let id = guard.get_root(s);
            let simp = rsym_simplify::simplify(&mut guard.arena, id, cfg)
                .map_err(map_simplify_err)?;
            data.push(simp);
        }
        Ok(alloc_matrix_from_dense_and_gc(
            &self.ctx,
            &mut guard,
            rsym_matrices::DenseMatrix {
                rows: self.rows,
                cols: self.cols,
                data,
            },
        ))
    }
}

/// CSR (sorted-row) sparse symbolic matrix with root-tracked entries.
#[pyclass]
pub struct SparseMatrix {
    pub(crate) ctx: Arc<SharedContext>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col_idx: Vec<usize>,
    pub(crate) value_slots: Vec<u32>,
}

impl Drop for SparseMatrix {
    fn drop(&mut self) {
        for &slot in &self.value_slots {
            self.ctx.enqueue_free(slot);
        }
    }
}

impl SparseMatrix {
    fn csr_locked(&self, guard: &PyContext) -> rsym_matrices::SparseMatrix {
        rsym_matrices::SparseMatrix {
            rows: self.rows,
            cols: self.cols,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values: self.value_slots.iter().map(|&s| guard.get_root(s)).collect(),
        }
    }

    pub(crate) fn to_py_dense(&self) -> PyResult<Matrix> {
        let mut guard = self.ctx.lock_state();
        let csr = self.csr_locked(&guard);
        let dm = csr.to_dense(&mut guard.arena).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, dm))
    }
}

#[pymethods]
impl SparseMatrix {
    #[new]
    #[pyo3(signature = (rows, cols, triplets = None))]
    fn new(
        rows: usize,
        cols: usize,
        triplets: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut ctx = default_ctx_arc();
        let mut raw_ops: Vec<(usize, usize, PyOperand)> = Vec::new();
        if let Some(ts) = triplets {
            let items: Vec<Bound<'_, PyAny>> = ts.try_iter()?.collect::<PyResult<_>>()?;
            if let Some(first) = items.first()
                && let Ok(tup) = first.cast::<PyTuple>()
                && tup.len() == 3
                && let Ok(e) = tup.get_item(2)?.cast::<Expr>()
            {
                ctx = Arc::clone(&e.borrow().ctx);
            }
            for item in items {
                let tup = item.cast::<PyTuple>()?;
                if tup.len() != 3 {
                    return Err(PyValueError::new_err("each triplet must be (row, col, value)"));
                }
                let r = tup.get_item(0)?.extract::<usize>()?;
                let c = tup.get_item(1)?.extract::<usize>()?;
                let v = extract_py_operand(&ctx, &tup.get_item(2)?)?;
                raw_ops.push((r, c, v));
            }
        }
        let mut guard = ctx.lock_state();
        let mut ids = Vec::with_capacity(raw_ops.len());
        for (r, c, op) in raw_ops {
            let id = intern_operand(&mut guard, op).map_err(map_arena_err)?;
            ids.push((r, c, id));
        }
        let csr = rsym_matrices::SparseMatrix::from_triplets(&mut guard.arena, rows, cols, &ids)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&ctx, &mut guard, csr))
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[getter]
    fn rows(&self) -> usize {
        self.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.cols
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.value_slots.len()
    }

    #[getter]
    #[pyo3(name = "T")]
    fn t(&self) -> SparseMatrix {
        let mut guard = self.ctx.lock_state();
        let tr = self.csr_locked(&guard).transpose();
        alloc_sparse_from_csr(&self.ctx, &mut guard, tr)
    }

    fn __getitem__(&self, key: (isize, isize)) -> PyResult<Expr> {
        let r = normalize_index(key.0, self.rows)?;
        let c = normalize_index(key.1, self.cols)?;
        let mut guard = self.ctx.lock_state();
        let id = self
            .csr_locked(&guard)
            .get(&mut guard.arena, r, c)
            .map_err(map_matrix_err)?;
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn to_dense(&self) -> PyResult<Matrix> {
        self.to_py_dense()
    }

    fn __add__(&self, other: &SparseMatrix) -> PyResult<SparseMatrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.csr_locked(&guard);
        let b = other.csr_locked(&guard);
        let out = a.add(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __sub__(&self, other: &SparseMatrix) -> PyResult<SparseMatrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.csr_locked(&guard);
        let b = other.csr_locked(&guard);
        let out = a.sub(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __neg__(&self) -> PyResult<SparseMatrix> {
        let mut guard = self.ctx.lock_state();
        let out = self
            .csr_locked(&guard)
            .neg(&mut guard.arena)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<SparseMatrix> {
        if let Ok(os) = other.cast::<SparseMatrix>() {
            let oref = os.borrow();
            ensure_same_ctx(&self.ctx, &oref.ctx)?;
            let mut guard = self.ctx.lock_state();
            let a = self.csr_locked(&guard);
            let b = oref.csr_locked(&guard);
            let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
            return Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out));
        }
        let op = extract_py_operand(&self.ctx, other)?;
        let mut guard = self.ctx.lock_state();
        let s = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let out = self
            .csr_locked(&guard)
            .scale(&mut guard.arena, s)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<SparseMatrix> {
        let op = extract_py_operand(&self.ctx, other)?;
        let mut guard = self.ctx.lock_state();
        let s = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let out = self
            .csr_locked(&guard)
            .scale(&mut guard.arena, s)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __matmul__(&self, other: &SparseMatrix) -> PyResult<SparseMatrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.csr_locked(&guard);
        let b = other.csr_locked(&guard);
        let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn det(&self) -> PyResult<Expr> {
        self.to_py_dense()?.det()
    }

    fn rank(&self) -> PyResult<usize> {
        self.to_py_dense()?.rank()
    }

    fn rref(&self) -> PyResult<(Matrix, Vec<usize>)> {
        self.to_py_dense()?.rref()
    }

    fn inv(&self) -> PyResult<Matrix> {
        self.to_py_dense()?.inv()
    }

    fn nullspace(&self) -> PyResult<Vec<Matrix>> {
        self.to_py_dense()?.nullspace()
    }

    fn columnspace(&self) -> PyResult<Vec<Matrix>> {
        self.to_py_dense()?.columnspace()
    }

    fn lu_solve(&self, rhs: &Matrix) -> PyResult<Matrix> {
        self.to_py_dense()?.lu_solve(rhs)
    }

    #[pyo3(signature = (var = None))]
    fn charpoly(&self, var: Option<&Expr>) -> PyResult<Expr> {
        self.to_py_dense()?.charpoly(var)
    }
}

