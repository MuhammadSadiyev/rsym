//! `Expr <-> PolyZZ / PolyQQ` conversion bridge with zero-double-`Mul` materialization.

use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use rsym_core::{AddTerm, Arena, ArenaError, ExprId, ExprNode, PowTerm, num};
use rustc_hash::FxHashMap;

use crate::error::PolyError;
use crate::monomial::MonomialOrder;
use crate::poly_qq::PolyQQ;
use crate::poly_zz::PolyZZ;

/// Derives a safe polynomial term budget from the enclosing [`Arena`]'s DoS limits.
pub fn arena_max_terms(arena: &Arena) -> Option<usize> {
    match (arena.max_nodes(), arena.max_pool_entries()) {
        (Some(n), Some(p)) => Some(n.min(p).max(1)),
        (Some(n), None) => Some(n.max(1)),
        (None, Some(p)) => Some(p.max(1)),
        (None, None) => None,
    }
}

/// Converts an expression over explicit commutative generators `gens` into `PolyZZ`.
pub fn expr_to_poly_zz(
    arena: &Arena,
    expr: ExprId,
    gens: &[ExprId],
    order: MonomialOrder,
) -> Result<PolyZZ, PolyError> {
    let mut gen_map: FxHashMap<ExprId, usize> = FxHashMap::default();
    for (i, &g) in gens.iter().enumerate() {
        gen_map.insert(g, i);
    }
    let max_terms = arena_max_terms(arena);
    convert_zz(arena, expr, &gen_map, gens.len(), order, max_terms)
}

fn convert_zz(
    arena: &Arena,
    expr: ExprId,
    gen_map: &FxHashMap<ExprId, usize>,
    nvars: usize,
    order: MonomialOrder,
    max_terms: Option<usize>,
) -> Result<PolyZZ, PolyError> {
    if let Some(&idx) = gen_map.get(&expr) {
        return Ok(PolyZZ::from_var(nvars, order, idx));
    }
    match *arena.node(expr) {
        ExprNode::Int(v) => Ok(PolyZZ::from_i64(nvars, order, v)),
        ExprNode::BigInt(bid) => Ok(PolyZZ::from_ibig(nvars, order, arena.big_int(bid).clone())),
        ExprNode::Add { coeff, terms } => {
            let mut acc = convert_zz(arena, coeff, gen_map, nvars, order, max_terms)?;
            for t in arena.add_terms(terms) {
                let c = exact_int_coeff(arena, t.coeff)?;
                let tp = convert_zz(arena, t.term, gen_map, nvars, order, max_terms)?;
                acc = acc.add_checked(&tp.scale_ibig(&c), max_terms)?;
            }
            Ok(acc)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            if !noncomm.is_empty() {
                return Err(PolyError::DomainError(
                    "non-commutative factor in PolyZZ conversion".into(),
                ));
            }
            let c = exact_int_coeff(arena, coeff)?;
            let mut acc = PolyZZ::from_ibig(nvars, order, c);
            for p in arena.pow_terms(comm) {
                let base_p = convert_zz(arena, p.base, gen_map, nvars, order, max_terms)?;
                let Some(e) = num::as_i64(arena, p.exp) else {
                    return Err(PolyError::DomainError("non-integer exponent in PolyZZ".into()));
                };
                if e < 0 {
                    return Err(PolyError::DomainError("negative exponent in PolyZZ".into()));
                }
                let eu = u32::try_from(e)
                    .map_err(|_| PolyError::DomainError("exponent exceeds u32".into()))?;
                acc = acc.mul_checked(&base_p.pow_checked(eu, max_terms)?, max_terms)?;
            }
            Ok(acc)
        }
        ExprNode::Pow { base, exp } => {
            let base_p = convert_zz(arena, base, gen_map, nvars, order, max_terms)?;
            let Some(e) = num::as_i64(arena, exp) else {
                return Err(PolyError::DomainError("non-integer exponent in PolyZZ".into()));
            };
            if e < 0 {
                return Err(PolyError::DomainError("negative exponent in PolyZZ".into()));
            }
            let eu = u32::try_from(e)
                .map_err(|_| PolyError::DomainError("exponent exceeds u32".into()))?;
            base_p.pow_checked(eu, max_terms)
        }
        _ => Err(PolyError::DomainError(format!(
            "expression is not a polynomial over ZZ in given generators: {:?}",
            arena.node(expr)
        ))),
    }
}

fn exact_int_coeff(arena: &Arena, id: ExprId) -> Result<IBig, PolyError> {
    match *arena.node(id) {
        ExprNode::Int(v) => Ok(IBig::from(v)),
        ExprNode::BigInt(bid) => Ok(arena.big_int(bid).clone()),
        _ => Err(PolyError::DomainError("coefficient is not an integer (ZZ)".into())),
    }
}

/// Converts an expression over explicit commutative generators `gens` into `PolyQQ`.
pub fn expr_to_poly_qq(
    arena: &Arena,
    expr: ExprId,
    gens: &[ExprId],
    order: MonomialOrder,
) -> Result<PolyQQ, PolyError> {
    let mut gen_map: FxHashMap<ExprId, usize> = FxHashMap::default();
    for (i, &g) in gens.iter().enumerate() {
        gen_map.insert(g, i);
    }
    let max_terms = arena_max_terms(arena);
    convert_qq(arena, expr, &gen_map, gens.len(), order, max_terms)
}

fn convert_qq(
    arena: &Arena,
    expr: ExprId,
    gen_map: &FxHashMap<ExprId, usize>,
    nvars: usize,
    order: MonomialOrder,
    max_terms: Option<usize>,
) -> Result<PolyQQ, PolyError> {
    if let Some(&idx) = gen_map.get(&expr) {
        return Ok(PolyQQ::from_zz(PolyZZ::from_var(nvars, order, idx)));
    }
    match *arena.node(expr) {
        ExprNode::Int(v) => Ok(PolyQQ::from_zz(PolyZZ::from_i64(nvars, order, v))),
        ExprNode::BigInt(bid) => Ok(PolyQQ::from_zz(PolyZZ::from_ibig(
            nvars,
            order,
            arena.big_int(bid).clone(),
        ))),
        ExprNode::Rat { num: n, den: d } => Ok(PolyQQ::from_rbig(
            nvars,
            order,
            RBig::from_parts(IBig::from(n), UBig::from(d.get())),
        )),
        ExprNode::BigRat(rid) => Ok(PolyQQ::from_rbig(
            nvars,
            order,
            arena.big_rat(rid).clone(),
        )),
        ExprNode::Add { coeff, terms } => {
            let mut acc = convert_qq(arena, coeff, gen_map, nvars, order, max_terms)?;
            for t in arena.add_terms(terms) {
                let c = exact_rat_coeff(arena, t.coeff)?;
                let cp = PolyQQ::from_rbig(nvars, order, c);
                let tp = convert_qq(arena, t.term, gen_map, nvars, order, max_terms)?;
                acc = acc.add_checked(&tp.mul_checked(&cp, max_terms)?, max_terms)?;
            }
            Ok(acc)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            if !noncomm.is_empty() {
                return Err(PolyError::DomainError(
                    "non-commutative factor in PolyQQ conversion".into(),
                ));
            }
            let c = exact_rat_coeff(arena, coeff)?;
            let mut acc = PolyQQ::from_rbig(nvars, order, c);
            for p in arena.pow_terms(comm) {
                let base_p = convert_qq(arena, p.base, gen_map, nvars, order, max_terms)?;
                let Some(e) = num::as_i64(arena, p.exp) else {
                    return Err(PolyError::DomainError("non-integer exponent in PolyQQ".into()));
                };
                if e < 0 {
                    return Err(PolyError::DomainError("negative exponent in PolyQQ".into()));
                }
                let eu = u32::try_from(e)
                    .map_err(|_| PolyError::DomainError("exponent exceeds u32".into()))?;
                acc = acc.mul_checked(&base_p.pow_checked(eu, max_terms)?, max_terms)?;
            }
            Ok(acc)
        }
        ExprNode::Pow { base, exp } => {
            let base_p = convert_qq(arena, base, gen_map, nvars, order, max_terms)?;
            let Some(e) = num::as_i64(arena, exp) else {
                return Err(PolyError::DomainError("non-integer exponent in PolyQQ".into()));
            };
            if e < 0 {
                return Err(PolyError::DomainError("negative exponent in PolyQQ".into()));
            }
            let eu = u32::try_from(e)
                .map_err(|_| PolyError::DomainError("exponent exceeds u32".into()))?;
            base_p.pow_checked(eu, max_terms)
        }
        _ => Err(PolyError::DomainError(format!(
            "expression is not a polynomial over QQ in given generators: {:?}",
            arena.node(expr)
        ))),
    }
}

fn exact_rat_coeff(arena: &Arena, id: ExprId) -> Result<RBig, PolyError> {
    match *arena.node(id) {
        ExprNode::Int(v) => Ok(RBig::from(v)),
        ExprNode::BigInt(bid) => Ok(RBig::from(arena.big_int(bid).clone())),
        ExprNode::Rat { num: n, den: d } => Ok(RBig::from_parts(IBig::from(n), UBig::from(d.get()))),
        ExprNode::BigRat(rid) => Ok(arena.big_rat(rid).clone()),
        _ => Err(PolyError::DomainError("coefficient is not rational (QQ)".into())),
    }
}

fn all_distinct_comm_symbols(arena: &Arena, gens: &[ExprId]) -> bool {
    for (i, &g) in gens.iter().enumerate() {
        if !matches!(arena.node(g), ExprNode::Symbol(_)) || !arena.is_commutative(g) {
            return false;
        }
        if gens[..i].contains(&g) {
            return false;
        }
    }
    true
}

/// Materializes `PolyZZ` back into `Arena` as a canonical `ExprId`.
///
/// Fast path (all generators are distinct commutative `Symbol`s): builds unit monomials
/// directly via `intern_unit_mul_comm` and sums via `intern_add_direct` (**ZERO double-`Mul`!**).
pub fn poly_zz_to_expr(
    arena: &mut Arena,
    poly: &PolyZZ,
    gens: &[ExprId],
) -> Result<ExprId, ArenaError> {
    if poly.is_zero() {
        return arena.intern_int(0);
    }
    let nvars = poly.nvars;
    let order = poly.order;
    let mut exps = vec![0u32; nvars];

    if all_distinct_comm_symbols(arena, gens) {
        let mut const_coeff = arena.intern_int(0)?;
        let mut terms: Vec<AddTerm> = Vec::with_capacity(poly.len());
        let mut factors: Vec<PowTerm> = Vec::with_capacity(nvars);
        let mut exp_cache: [Option<ExprId>; 64] = [None; 64];
        for i in 0..poly.len() {
            poly.monoms.unpack_into(i, nvars, order, &mut exps);
            let c_id = match &poly.coeffs {
                crate::poly_zz::CoeffStorageZZ::Small(v) => arena.intern_int(v[i])?,
                crate::poly_zz::CoeffStorageZZ::Big(v) => arena.intern_big_int(v[i].clone())?,
            };
            factors.clear();
            for (vi, &e) in exps.iter().enumerate() {
                if e > 0 {
                    let e_id = if (e as usize) < exp_cache.len() {
                        if let Some(cached) = exp_cache[e as usize] {
                            cached
                        } else {
                            let id = arena.intern_int(e as i64)?;
                            exp_cache[e as usize] = Some(id);
                            id
                        }
                    } else {
                        arena.intern_int(e as i64)?
                    };
                    factors.push(PowTerm {
                        base: gens[vi],
                        exp: e_id,
                    });
                }
            }
            if factors.is_empty() {
                const_coeff = c_id;
            } else {
                let unit = arena.intern_unit_mul_comm_slice(&mut factors)?;
                terms.push(AddTerm {
                    term: unit,
                    coeff: c_id,
                });
            }
        }
        return arena.intern_add_direct(const_coeff, terms);
    }

    // General path for opaque non-Symbol generators (e.g. I, sqrt(x), sin(x), x**(-1)).
    let mut const_coeff = arena.intern_int(0)?;
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::with_capacity(poly.len());
    for i in 0..poly.len() {
        poly.monoms.unpack_into(i, nvars, order, &mut exps);
        let c_id = match &poly.coeffs {
            crate::poly_zz::CoeffStorageZZ::Small(v) => arena.intern_int(v[i])?,
            crate::poly_zz::CoeffStorageZZ::Big(v) => arena.intern_big_int(v[i].clone())?,
        };
        let mut factors = Vec::new();
        for (vi, &e) in exps.iter().enumerate() {
            if e > 0 {
                let e_id = arena.intern_int(e as i64)?;
                factors.push(arena.pow(gens[vi], e_id)?);
            }
        }
        if factors.is_empty() {
            const_coeff = num::num_add(arena, const_coeff, c_id)?;
        } else {
            let unit = arena.mul_many(&factors)?;
            pairs.push((unit, c_id));
        }
    }
    arena.add_weighted_pairs(const_coeff, &pairs)
}

/// Materializes `PolyQQ` back into `Arena` as a canonical `ExprId`.
pub fn poly_qq_to_expr(
    arena: &mut Arena,
    poly: &PolyQQ,
    gens: &[ExprId],
) -> Result<ExprId, ArenaError> {
    if poly.is_zero() {
        return arena.intern_int(0);
    }
    if poly.den == UBig::ONE {
        return poly_zz_to_expr(arena, &poly.num, gens);
    }
    let nvars = poly.nvars();
    let order = poly.order();
    let mut exps = vec![0u32; nvars];

    if all_distinct_comm_symbols(arena, gens) {
        let mut const_coeff = arena.intern_int(0)?;
        let mut terms: Vec<AddTerm> = Vec::with_capacity(poly.len());
        let mut factors: Vec<PowTerm> = Vec::with_capacity(nvars);
        let mut exp_cache: [Option<ExprId>; 64] = [None; 64];
        for i in 0..poly.len() {
            poly.num.monoms.unpack_into(i, nvars, order, &mut exps);
            let n = poly.num.coeffs.get_ibig(i);
            let c_id = arena.intern_big_rat(RBig::from_parts(n, poly.den.clone()))?;
            factors.clear();
            for (vi, &e) in exps.iter().enumerate() {
                if e > 0 {
                    let e_id = if (e as usize) < exp_cache.len() {
                        if let Some(cached) = exp_cache[e as usize] {
                            cached
                        } else {
                            let id = arena.intern_int(e as i64)?;
                            exp_cache[e as usize] = Some(id);
                            id
                        }
                    } else {
                        arena.intern_int(e as i64)?
                    };
                    factors.push(PowTerm {
                        base: gens[vi],
                        exp: e_id,
                    });
                }
            }
            if factors.is_empty() {
                const_coeff = c_id;
            } else {
                let unit = arena.intern_unit_mul_comm_slice(&mut factors)?;
                terms.push(AddTerm {
                    term: unit,
                    coeff: c_id,
                });
            }
        }
        return arena.intern_add_direct(const_coeff, terms);
    }

    let mut const_coeff = arena.intern_int(0)?;
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::with_capacity(poly.len());
    for i in 0..poly.len() {
        poly.num.monoms.unpack_into(i, nvars, order, &mut exps);
        let n = poly.num.coeffs.get_ibig(i);
        let c_id = arena.intern_big_rat(RBig::from_parts(n, poly.den.clone()))?;
        let mut factors = Vec::new();
        for (vi, &e) in exps.iter().enumerate() {
            if e > 0 {
                let e_id = arena.intern_int(e as i64)?;
                factors.push(arena.pow(gens[vi], e_id)?);
            }
        }
        if factors.is_empty() {
            const_coeff = num::num_add(arena, const_coeff, c_id)?;
        } else {
            let unit = arena.mul_many(&factors)?;
            pairs.push((unit, c_id));
        }
    }
    arena.add_weighted_pairs(const_coeff, &pairs)
}
