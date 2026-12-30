use pyo3::exceptions::{PyTypeError, PyValueError};
use std::sync::Arc;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyTuple};
use rsym_core::{Arena, ExprId};

use crate::Context;
use crate::ctx_state::*;
use crate::expr::Expr;
use crate::functions::default_context;
use crate::interop::*;
/// Symbolic equation `Eq(lhs, rhs)` with root-tracked endpoints.
#[pyclass]
pub struct Eq {
    pub(crate) ctx: Arc<SharedContext>,
    pub(crate) lhs_slot: u32,
    pub(crate) rhs_slot: u32,
}

impl Drop for Eq {
    fn drop(&mut self) {
        self.ctx.enqueue_free(self.lhs_slot);
        self.ctx.enqueue_free(self.rhs_slot);
    }
}

#[pymethods]
impl Eq {
    #[new]
    #[pyo3(signature = (lhs, rhs = None))]
    fn py_new(lhs: &Bound<'_, PyAny>, rhs: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let ctx = if let Ok(e) = lhs.cast::<Expr>() {
            Context {
                inner: Arc::clone(&e.borrow().ctx),
            }
        } else if let Some(r) = rhs
            && let Ok(e) = r.cast::<Expr>()
        {
            Context {
                inner: Arc::clone(&e.borrow().ctx),
            }
        } else {
            default_context()
        };
        ctx.eq_expr(lhs, rhs)
    }

    #[getter]
    fn lhs(&self) -> Expr {
        let mut guard = self.ctx.lock_state();
        let id = guard.get_root(self.lhs_slot);
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        }
    }

    #[getter]
    fn rhs(&self) -> Expr {
        let mut guard = self.ctx.lock_state();
        let id = guard.get_root(self.rhs_slot);
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        }
    }

    fn as_expr(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let l = guard.get_root(self.lhs_slot);
        let r = guard.get_root(self.rhs_slot);
        let diff = guard.arena.sub(l, r).map_err(map_arena_err)?;
        let slot = guard.alloc_root_and_gc(diff, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        let Ok(o) = other.cast::<Eq>() else {
            return false;
        };
        let oref = o.borrow();
        if !Arc::ptr_eq(&self.ctx, &oref.ctx) {
            return false;
        }
        let guard = self.ctx.lock_state();
        guard.get_root(self.lhs_slot) == guard.get_root(oref.lhs_slot)
            && guard.get_root(self.rhs_slot) == guard.get_root(oref.rhs_slot)
    }

    fn to_sympy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (l_snaps, l_root, r_snaps, r_root) = {
            let guard = self.ctx.lock_state();
            let (ls, lr) = snapshot_dag_iter(&guard.arena, guard.get_root(self.lhs_slot));
            let (rs, rr) = snapshot_dag_iter(&guard.arena, guard.get_root(self.rhs_slot));
            (ls, lr, rs, rr)
        };
        let sp = SymPySingletons::load(py)?;
        let l_py = build_sympy_from_snapshot(py, &l_snaps, l_root, &sp, false)?;
        let r_py = build_sympy_from_snapshot(py, &r_snaps, r_root, &sp, false)?;
        Ok(sp.eq_cls.call1((l_py, r_py))?.unbind())
    }

    fn __str__(&self) -> String {
        let guard = self.ctx.lock_state();
        let l = guard.arena.display_expr(guard.get_root(self.lhs_slot));
        let r = guard.arena.display_expr(guard.get_root(self.rhs_slot));
        format!("Eq({l}, {r})")
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }
}

pub(crate) enum PySetRepr {
    EmptySet,
    Reals,
    Complexes,
    FiniteSet(Vec<u32>),
    FiniteTupleSet(Vec<Vec<u32>>),
    Interval {
        start: u32,
        end: u32,
        left_open: bool,
        right_open: bool,
    },
    Union(Vec<PySetRepr>),
    Intersection(Vec<PySetRepr>),
    Complement(Box<PySetRepr>, Box<PySetRepr>),
}

impl PySetRepr {
    fn free_all(&self, ctx: &SharedContext) {
        match self {
            PySetRepr::EmptySet | PySetRepr::Reals | PySetRepr::Complexes => {}
            PySetRepr::FiniteSet(xs) => {
                for &s in xs {
                    ctx.enqueue_free(s);
                }
            }
            PySetRepr::FiniteTupleSet(ts) => {
                for t in ts {
                    for &s in t {
                        ctx.enqueue_free(s);
                    }
                }
            }
            PySetRepr::Interval { start, end, .. } => {
                ctx.enqueue_free(*start);
                ctx.enqueue_free(*end);
            }
            PySetRepr::Union(ps) | PySetRepr::Intersection(ps) => {
                for p in ps {
                    p.free_all(ctx);
                }
            }
            PySetRepr::Complement(a, b) => {
                a.free_all(ctx);
                b.free_all(ctx);
            }
        }
    }

    fn to_symset(&self, guard: &PyContext) -> rsym_solvers::SymSet {
        match self {
            PySetRepr::EmptySet => rsym_solvers::SymSet::EmptySet,
            PySetRepr::Reals => rsym_solvers::SymSet::Reals,
            PySetRepr::Complexes => rsym_solvers::SymSet::Complexes,
            PySetRepr::FiniteSet(xs) => rsym_solvers::SymSet::FiniteSet(
                xs.iter().map(|&s| guard.get_root(s)).collect(),
            ),
            PySetRepr::FiniteTupleSet(ts) => rsym_solvers::SymSet::FiniteTupleSet(
                ts.iter()
                    .map(|t| t.iter().map(|&s| guard.get_root(s)).collect())
                    .collect(),
            ),
            PySetRepr::Interval {
                start,
                end,
                left_open,
                right_open,
            } => rsym_solvers::SymSet::Interval {
                start: guard.get_root(*start),
                end: guard.get_root(*end),
                left_open: *left_open,
                right_open: *right_open,
            },
            PySetRepr::Union(ps) => {
                rsym_solvers::SymSet::Union(ps.iter().map(|p| p.to_symset(guard)).collect())
            }
            PySetRepr::Intersection(ps) => rsym_solvers::SymSet::Intersection(
                ps.iter().map(|p| p.to_symset(guard)).collect(),
            ),
            PySetRepr::Complement(a, b) => rsym_solvers::SymSet::Complement(
                Box::new(a.to_symset(guard)),
                Box::new(b.to_symset(guard)),
            ),
        }
    }
}

pub(crate) fn root_symset_with_batch(batch: &mut RootBatch<'_>, s: rsym_solvers::SymSet) -> PySetRepr {
    match s {
        rsym_solvers::SymSet::EmptySet => PySetRepr::EmptySet,
        rsym_solvers::SymSet::Reals => PySetRepr::Reals,
        rsym_solvers::SymSet::Complexes => PySetRepr::Complexes,
        rsym_solvers::SymSet::FiniteSet(xs) => PySetRepr::FiniteSet(batch.push_slice(&xs)),
        rsym_solvers::SymSet::FiniteTupleSet(ts) => PySetRepr::FiniteTupleSet(
            ts.into_iter().map(|t| batch.push_slice(&t)).collect(),
        ),
        rsym_solvers::SymSet::Interval {
            start,
            end,
            left_open,
            right_open,
        } => PySetRepr::Interval {
            start: batch.push(start),
            end: batch.push(end),
            left_open,
            right_open,
        },
        rsym_solvers::SymSet::Union(ps) => PySetRepr::Union(
            ps.into_iter()
                .map(|p| root_symset_with_batch(batch, p))
                .collect(),
        ),
        rsym_solvers::SymSet::Intersection(ps) => PySetRepr::Intersection(
            ps.into_iter()
                .map(|p| root_symset_with_batch(batch, p))
                .collect(),
        ),
        rsym_solvers::SymSet::Complement(a, b) => PySetRepr::Complement(
            Box::new(root_symset_with_batch(batch, *a)),
            Box::new(root_symset_with_batch(batch, *b)),
        ),
    }
}

pub(crate) fn alloc_set_and_gc(
    ctx: &Arc<SharedContext>,
    guard: &mut PyContext,
    s: rsym_solvers::SymSet,
) -> Set {
    let repr = guard.root_batch_and_gc(&ctx.pending_frees, |b| root_symset_with_batch(b, s));
    Set {
        ctx: Arc::clone(ctx),
        repr,
    }
}

pub(crate) enum SetSnap {
    EmptySet,
    Reals,
    Complexes,
    FiniteSet(Vec<(Vec<SnapNode>, u32)>),
    FiniteTupleSet(Vec<Vec<(Vec<SnapNode>, u32)>>),
    Interval {
        start: (Vec<SnapNode>, u32),
        end: (Vec<SnapNode>, u32),
        left_open: bool,
        right_open: bool,
    },
    Union(Vec<SetSnap>),
    Intersection(Vec<SetSnap>),
    Complement(Box<SetSnap>, Box<SetSnap>),
}

pub(crate) fn snapshot_symset(arena: &Arena, s: &rsym_solvers::SymSet) -> SetSnap {
    match s {
        rsym_solvers::SymSet::EmptySet => SetSnap::EmptySet,
        rsym_solvers::SymSet::Reals => SetSnap::Reals,
        rsym_solvers::SymSet::Complexes => SetSnap::Complexes,
        rsym_solvers::SymSet::FiniteSet(xs) => {
            SetSnap::FiniteSet(xs.iter().map(|&id| snapshot_dag_iter(arena, id)).collect())
        }
        rsym_solvers::SymSet::FiniteTupleSet(ts) => SetSnap::FiniteTupleSet(
            ts.iter()
                .map(|t| t.iter().map(|&id| snapshot_dag_iter(arena, id)).collect())
                .collect(),
        ),
        rsym_solvers::SymSet::Interval {
            start,
            end,
            left_open,
            right_open,
        } => SetSnap::Interval {
            start: snapshot_dag_iter(arena, *start),
            end: snapshot_dag_iter(arena, *end),
            left_open: *left_open,
            right_open: *right_open,
        },
        rsym_solvers::SymSet::Union(ps) => {
            SetSnap::Union(ps.iter().map(|p| snapshot_symset(arena, p)).collect())
        }
        rsym_solvers::SymSet::Intersection(ps) => {
            SetSnap::Intersection(ps.iter().map(|p| snapshot_symset(arena, p)).collect())
        }
        rsym_solvers::SymSet::Complement(a, b) => SetSnap::Complement(
            Box::new(snapshot_symset(arena, a)),
            Box::new(snapshot_symset(arena, b)),
        ),
    }
}

pub(crate) fn build_sympy_set(
    py: Python<'_>,
    sympy: &Bound<'_, PyModule>,
    sp: &SymPySingletons<'_>,
    snap: &SetSnap,
) -> PyResult<Py<PyAny>> {
    let s_mod = sympy.getattr("S")?;
    match snap {
        SetSnap::EmptySet => Ok(s_mod.getattr("EmptySet")?.unbind()),
        SetSnap::Reals => Ok(s_mod.getattr("Reals")?.unbind()),
        SetSnap::Complexes => Ok(s_mod.getattr("Complexes")?.unbind()),
        SetSnap::FiniteSet(xs) => {
            let mut items = Vec::with_capacity(xs.len());
            for (nodes, root) in xs {
                items.push(build_sympy_from_snapshot(py, nodes, *root, sp, true)?);
            }
            let tup = PyTuple::new(py, items)?;
            Ok(sympy.getattr("FiniteSet")?.call1(tup)?.unbind())
        }
        SetSnap::FiniteTupleSet(ts) => {
            let tuple_cls = sympy.getattr("Tuple")?;
            let mut items = Vec::with_capacity(ts.len());
            for t in ts {
                let mut elems = Vec::with_capacity(t.len());
                for (nodes, root) in t {
                    elems.push(build_sympy_from_snapshot(py, nodes, *root, sp, true)?);
                }
                let etup = PyTuple::new(py, elems)?;
                items.push(tuple_cls.call1(etup)?.unbind());
            }
            let tup = PyTuple::new(py, items)?;
            Ok(sympy.getattr("FiniteSet")?.call1(tup)?.unbind())
        }
        SetSnap::Interval {
            start,
            end,
            left_open,
            right_open,
        } => {
            let s_py = build_sympy_from_snapshot(py, &start.0, start.1, sp, true)?;
            let e_py = build_sympy_from_snapshot(py, &end.0, end.1, sp, true)?;
            Ok(sympy
                .getattr("Interval")?
                .call1((s_py, e_py, *left_open, *right_open))?
                .unbind())
        }
        SetSnap::Union(ps) => {
            let mut items = Vec::with_capacity(ps.len());
            for p in ps {
                items.push(build_sympy_set(py, sympy, sp, p)?);
            }
            let tup = PyTuple::new(py, items)?;
            Ok(sympy.getattr("Union")?.call1(tup)?.unbind())
        }
        SetSnap::Intersection(ps) => {
            let mut items = Vec::with_capacity(ps.len());
            for p in ps {
                items.push(build_sympy_set(py, sympy, sp, p)?);
            }
            let tup = PyTuple::new(py, items)?;
            Ok(sympy.getattr("Intersection")?.call1(tup)?.unbind())
        }
        SetSnap::Complement(a, b) => {
            let a_py = build_sympy_set(py, sympy, sp, a)?;
            let b_py = build_sympy_set(py, sympy, sp, b)?;
            Ok(sympy.getattr("Complement")?.call1((a_py, b_py))?.unbind())
        }
    }
}

/// Canonical symbolic set (`EmptySet`, `Reals`, `Complexes`, `FiniteSet`, `Interval`, `Union`, `Intersection`, `Complement`).
#[pyclass]
pub struct Set {
    pub(crate) ctx: Arc<SharedContext>,
    pub(crate) repr: PySetRepr,
}

impl Drop for Set {
    fn drop(&mut self) {
        self.repr.free_all(&self.ctx);
    }
}

impl Set {
    fn unify_ctx(&self, other: &Set) -> PyResult<Arc<SharedContext>> {
        let self_pure = matches!(
            self.repr,
            PySetRepr::EmptySet | PySetRepr::Reals | PySetRepr::Complexes
        );
        let other_pure = matches!(
            other.repr,
            PySetRepr::EmptySet | PySetRepr::Reals | PySetRepr::Complexes
        );
        if Arc::ptr_eq(&self.ctx, &other.ctx) || other_pure {
            Ok(Arc::clone(&self.ctx))
        } else if self_pure {
            Ok(Arc::clone(&other.ctx))
        } else {
            Err(PyValueError::new_err(
                "cannot combine rsym.Set objects from different Context instances",
            ))
        }
    }
}

#[pymethods]
impl Set {
    #[getter]
    fn is_empty(&self) -> bool {
        matches!(self.repr, PySetRepr::EmptySet)
    }

    pub(crate) fn union(&self, other: &Set) -> PyResult<Set> {
        let ctx = self.unify_ctx(other)?;
        let mut guard = ctx.lock_state();
        let a = self.repr.to_symset(&guard);
        let b = other.repr.to_symset(&guard);
        let u = rsym_solvers::SymSet::union(&guard.arena, a, b);
        Ok(alloc_set_and_gc(&ctx, &mut guard, u))
    }

    pub(crate) fn intersect(&self, other: &Set) -> PyResult<Set> {
        let ctx = self.unify_ctx(other)?;
        let mut guard = ctx.lock_state();
        let a = self.repr.to_symset(&guard);
        let b = other.repr.to_symset(&guard);
        let inter = rsym_solvers::SymSet::intersect(&guard.arena, a, b);
        Ok(alloc_set_and_gc(&ctx, &mut guard, inter))
    }

    pub(crate) fn complement(&self, other: &Set) -> PyResult<Set> {
        let ctx = self.unify_ctx(other)?;
        let mut guard = ctx.lock_state();
        let a = self.repr.to_symset(&guard);
        let b = other.repr.to_symset(&guard);
        let comp = rsym_solvers::SymSet::complement(&guard.arena, a, b);
        Ok(alloc_set_and_gc(&ctx, &mut guard, comp))
    }

    fn __or__(&self, other: &Set) -> PyResult<Set> {
        self.union(other)
    }

    fn __and__(&self, other: &Set) -> PyResult<Set> {
        self.intersect(other)
    }

    fn __sub__(&self, other: &Set) -> PyResult<Set> {
        self.complement(other)
    }

    fn __len__(&self) -> PyResult<usize> {
        match &self.repr {
            PySetRepr::EmptySet => Ok(0),
            PySetRepr::FiniteSet(xs) => Ok(xs.len()),
            PySetRepr::FiniteTupleSet(ts) => Ok(ts.len()),
            _ => Err(PyTypeError::new_err("set is infinite or non-finite")),
        }
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = pyo3::types::PyList::empty(py);
        match &self.repr {
            PySetRepr::EmptySet => {}
            PySetRepr::FiniteSet(xs) => {
                let slots = {
                    let mut guard = self.ctx.lock_state();
                    let ids: Vec<ExprId> = xs.iter().map(|&s| guard.get_root(s)).collect();
                    guard.alloc_roots_and_gc(&ids, &self.ctx.pending_frees)
                };
                for slot in slots {
                    list.append(Expr {
                        ctx: Arc::clone(&self.ctx),
                        slot,
                    })?;
                }
            }
            PySetRepr::FiniteTupleSet(ts) => {
                let copied: Vec<Vec<Expr>> = {
                    let mut guard = self.ctx.lock_state();
                    let id_vecs: Vec<Vec<ExprId>> = ts
                        .iter()
                        .map(|t| t.iter().map(|&s| guard.get_root(s)).collect())
                        .collect();
                    guard.root_batch_and_gc(&self.ctx.pending_frees, |b| {
                        id_vecs
                            .into_iter()
                            .map(|v| {
                                v.into_iter()
                                    .map(|id| Expr {
                                        ctx: Arc::clone(&self.ctx),
                                        slot: b.push(id),
                                    })
                                    .collect()
                            })
                            .collect()
                    })
                };
                for tup in copied {
                    list.append(PyTuple::new(py, tup)?)?;
                }
            }
            _ => return Err(PyTypeError::new_err("cannot iterate over infinite or symbolic set")),
        }
        Ok(list.try_iter()?.into_any().unbind())
    }

    fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        let op = extract_py_operand(&self.ctx, item)?;
        let mut guard = self.ctx.lock_state();
        let id = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let set = self.repr.to_symset(&guard);
        match set.contains(&guard.arena, id) {
            Some(v) => Ok(v),
            None => Err(PyTypeError::new_err("membership is undecidable for this set")),
        }
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        let Ok(o) = other.cast::<Set>() else {
            return false;
        };
        let oref = o.borrow();
        let self_pure = matches!(
            self.repr,
            PySetRepr::EmptySet | PySetRepr::Reals | PySetRepr::Complexes
        );
        let other_pure = matches!(
            oref.repr,
            PySetRepr::EmptySet | PySetRepr::Reals | PySetRepr::Complexes
        );
        if self_pure && other_pure {
            return matches!(
                (&self.repr, &oref.repr),
                (PySetRepr::EmptySet, PySetRepr::EmptySet)
                    | (PySetRepr::Reals, PySetRepr::Reals)
                    | (PySetRepr::Complexes, PySetRepr::Complexes)
            );
        }
        if !Arc::ptr_eq(&self.ctx, &oref.ctx) {
            return false;
        }
        let guard = self.ctx.lock_state();
        self.repr.to_symset(&guard) == oref.repr.to_symset(&guard)
    }

    fn to_sympy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let snap = {
            let guard = self.ctx.lock_state();
            let s = self.repr.to_symset(&guard);
            snapshot_symset(&guard.arena, &s)
        };
        let sympy = py.import("sympy")?;
        let sp = SymPySingletons::load(py)?;
        build_sympy_set(py, &sympy, &sp, &snap)
    }

    fn __str__(&self) -> String {
        let guard = self.ctx.lock_state();
        self.repr.to_symset(&guard).display(&guard.arena)
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }
}

