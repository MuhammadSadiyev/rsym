use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use rsym_core::ExprId;

use crate::ctx_state::*;
use crate::expr::Expr;
#[derive(Clone)]
pub(crate) enum PolyInner {
    ZZ(rsym_polys::PolyZZ),
    QQ(rsym_polys::PolyQQ),
}

/// Sparse multivariate polynomial over `ZZ` or `QQ` with bit-packed monomials.
#[pyclass]
pub struct Poly {
    pub(crate) ctx: Arc<SharedContext>,
    pub(crate) gen_slots: Vec<u32>,
    pub(crate) inner: PolyInner,
}

impl Drop for Poly {
    fn drop(&mut self) {
        for &slot in &self.gen_slots {
            self.ctx.enqueue_free(slot);
        }
    }
}

impl Poly {
    pub(crate) fn clone_gen_slots(&self) -> Vec<u32> {
        let mut guard = self.ctx.lock_state();
        let ids: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            out.push(guard.alloc_root(id, &self.ctx.pending_frees));
        }
        out
    }

    fn check_compat(&self, other: &Poly) -> PyResult<()> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let guard = self.ctx.lock_state();
        let g1: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let g2: Vec<ExprId> = other.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        drop(guard);
        if g1 != g2 {
            return Err(PyValueError::new_err(
                "polynomials must share identical generator lists",
            ));
        }
        match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) if a.order == b.order => Ok(()),
            (PolyInner::QQ(a), PolyInner::QQ(b)) if a.order() == b.order() => Ok(()),
            _ => Err(PyValueError::new_err(
                "polynomials must share the same domain and monomial order",
            )),
        }
    }
}

#[pymethods]
impl Poly {
    fn num_terms(&self) -> usize {
        match &self.inner {
            PolyInner::ZZ(p) => p.len(),
            PolyInner::QQ(p) => p.len(),
        }
    }

    fn storage_kind(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(p) => p.storage_kind(),
            PolyInner::QQ(p) => p.storage_kind(),
        }
    }

    fn coeff_kind(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(p) => p.coeff_kind(),
            PolyInner::QQ(p) => p.coeff_kind(),
        }
    }

    fn domain(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(_) => "ZZ",
            PolyInner::QQ(_) => "QQ",
        }
    }

    fn order(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(p) => p.order.as_str(),
            PolyInner::QQ(p) => p.order().as_str(),
        }
    }

    fn as_expr(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let gen_ids: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let id = match &self.inner {
            PolyInner::ZZ(p) => {
                rsym_polys::poly_zz_to_expr(&mut guard.arena, p, &gen_ids).map_err(map_arena_err)?
            }
            PolyInner::QQ(p) => {
                rsym_polys::poly_qq_to_expr(&mut guard.arena, p, &gen_ids).map_err(map_arena_err)?
            }
        };
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(op) = other.cast::<Poly>() else {
            return Ok(false);
        };
        let oref = op.borrow();
        if !Arc::ptr_eq(&self.ctx, &oref.ctx) {
            return Ok(false);
        }
        Ok(match (&self.inner, &oref.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => a == b,
            (PolyInner::QQ(a), PolyInner::QQ(b)) => a == b,
            _ => false,
        })
    }

    fn __add__(&self, other: &Poly) -> PyResult<Poly> {
        self.check_compat(other)?;
        let max_terms = {
            let g = self.ctx.lock_state();
            rsym_polys::arena_max_terms(&g.arena)
        };
        let inner = match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => {
                PolyInner::ZZ(a.add_checked(b, max_terms).map_err(map_poly_err)?)
            }
            (PolyInner::QQ(a), PolyInner::QQ(b)) => {
                PolyInner::QQ(a.add_checked(b, max_terms).map_err(map_poly_err)?)
            }
            _ => unreachable!(),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn __sub__(&self, other: &Poly) -> PyResult<Poly> {
        self.check_compat(other)?;
        let max_terms = {
            let g = self.ctx.lock_state();
            rsym_polys::arena_max_terms(&g.arena)
        };
        let inner = match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => {
                PolyInner::ZZ(a.sub_checked(b, max_terms).map_err(map_poly_err)?)
            }
            (PolyInner::QQ(a), PolyInner::QQ(b)) => {
                PolyInner::QQ(a.add_checked(&b.neg(), max_terms).map_err(map_poly_err)?)
            }
            _ => unreachable!(),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn __mul__(&self, other: &Poly) -> PyResult<Poly> {
        self.check_compat(other)?;
        let max_terms = {
            let g = self.ctx.lock_state();
            rsym_polys::arena_max_terms(&g.arena)
        };
        let inner = match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => {
                PolyInner::ZZ(a.mul_checked(b, max_terms).map_err(map_poly_err)?)
            }
            (PolyInner::QQ(a), PolyInner::QQ(b)) => {
                PolyInner::QQ(a.mul_checked(b, max_terms).map_err(map_poly_err)?)
            }
            _ => unreachable!(),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn __pow__(&self, exp: u32, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Poly> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err("3-arg pow() not supported for Poly"));
        }
        let max_terms = {
            let g = self.ctx.lock_state();
            rsym_polys::arena_max_terms(&g.arena)
        };
        let inner = match &self.inner {
            PolyInner::ZZ(a) => PolyInner::ZZ(a.pow_checked(exp, max_terms).map_err(map_poly_err)?),
            PolyInner::QQ(a) => PolyInner::QQ(a.pow_checked(exp, max_terms).map_err(map_poly_err)?),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn div_rem(&self, divisor: &Poly) -> PyResult<(Poly, Poly)> {
        self.check_compat(divisor)?;
        let max_terms = {
            let g = self.ctx.lock_state();
            rsym_polys::arena_max_terms(&g.arena)
        };
        let (q, r) = match (&self.inner, &divisor.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => {
                let (q, r) = a.div_rem_checked(b, max_terms).map_err(map_poly_err)?;
                (PolyInner::ZZ(q), PolyInner::ZZ(r))
            }
            (PolyInner::QQ(a), PolyInner::QQ(b)) => {
                let (q, r) = a.div_rem_checked(b, max_terms).map_err(map_poly_err)?;
                (PolyInner::QQ(q), PolyInner::QQ(r))
            }
            _ => unreachable!(),
        };
        Ok((
            Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: q,
            },
            Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: r,
            },
        ))
    }

    fn try_div_exact(&self, divisor: &Poly) -> PyResult<Option<Poly>> {
        self.check_compat(divisor)?;
        let max_terms = {
            let g = self.ctx.lock_state();
            rsym_polys::arena_max_terms(&g.arena)
        };
        let res = match (&self.inner, &divisor.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => a
                .try_div_exact_checked(b, max_terms)
                .map_err(map_poly_err)?
                .map(PolyInner::ZZ),
            (PolyInner::QQ(a), PolyInner::QQ(b)) => a
                .try_div_exact_checked(b, max_terms)
                .map_err(map_poly_err)?
                .map(PolyInner::QQ),
            _ => unreachable!(),
        };
        Ok(res.map(|inner| Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        }))
    }

    fn reduced(&self, divisors: &Bound<'_, PyAny>) -> PyResult<(Vec<Poly>, Poly)> {
        let items: Vec<Bound<'_, PyAny>> = divisors.try_iter()?.collect::<PyResult<_>>()?;
        let self_qq = match &self.inner {
            PolyInner::ZZ(p) => rsym_polys::PolyQQ::from_zz(p.clone()),
            PolyInner::QQ(p) => p.clone(),
        };
        let mut div_qq = Vec::with_capacity(items.len());
        for it in &items {
            let d = it.cast::<Poly>()?;
            self.check_compat_gens_order(&d.borrow())?;
            div_qq.push(match &d.borrow().inner {
                PolyInner::ZZ(p) => rsym_polys::PolyQQ::from_zz(p.clone()),
                PolyInner::QQ(p) => p.clone(),
            });
        }
        let (qs, r) = rsym_polys::poly_reduced(&self_qq, &div_qq).map_err(map_poly_err)?;
        let q_polys = qs
            .into_iter()
            .map(|q| Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: PolyInner::QQ(q),
            })
            .collect();
        Ok((
            q_polys,
            Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: PolyInner::QQ(r),
            },
        ))
    }
}

impl Poly {
    fn check_compat_gens_order(&self, other: &Poly) -> PyResult<()> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let guard = self.ctx.lock_state();
        let g1: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let g2: Vec<ExprId> = other.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        drop(guard);
        if g1 != g2 {
            return Err(PyValueError::new_err(
                "polynomials must share identical generator lists",
            ));
        }
        let o1 = match &self.inner {
            PolyInner::ZZ(p) => p.order,
            PolyInner::QQ(p) => p.order(),
        };
        let o2 = match &other.inner {
            PolyInner::ZZ(p) => p.order,
            PolyInner::QQ(p) => p.order(),
        };
        if o1 != o2 {
            return Err(PyValueError::new_err(
                "polynomials must share the same monomial order",
            ));
        }
        Ok(())
    }
}

