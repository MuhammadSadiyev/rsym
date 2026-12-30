//! `Expr <-> DupZZ / DupQQ` conversion bridge for univariate GCD, `sqf_list`, `factor_list`, `factor`.

use dashu_int::ops::UnsignedAbs;
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use rsym_core::{AddTerm, Arena, ExprId, ExprNode, num};
use rustc_hash::FxHashSet;

use crate::dup::zz::{DupQQ, DupZZ, gcd_ubig};
use crate::error::PolyError;

/// Finds the unique commutative polynomial symbol generator across `exprs` (if any).
/// Returns `Ok(None)` for pure exact numeric constants (`ZZ`/`QQ`).
fn detect_single_gen(arena: &Arena, exprs: &[ExprId]) -> Result<Option<ExprId>, PolyError> {
    let mut var: Option<ExprId> = None;
    let mut visited = FxHashSet::default();
    let mut stack: Vec<ExprId> = exprs.to_vec();

    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Int(_)
            | ExprNode::BigInt(_)
            | ExprNode::Rat { .. }
            | ExprNode::BigRat(_) => {}
            ExprNode::Symbol(_) => {
                if !arena.is_commutative(id) {
                    return Err(PolyError::DomainError(
                        "non-commutative symbols are not supported in Phase 2A univariate ops".into(),
                    ));
                }
                match var {
                    None => var = Some(id),
                    Some(g) if g == id => {}
                    Some(_) => {
                        return Err(PolyError::DomainError(
                            "multivariate polynomial ops are scheduled for Phase 2B".into(),
                        ));
                    }
                }
            }
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.coeff);
                    stack.push(t.term);
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                if !noncomm.is_empty() {
                    return Err(PolyError::DomainError(
                        "non-commutative product not supported in univariate ops".into(),
                    ));
                }
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    let Some(e) = num::as_i64(arena, p.exp) else {
                        return Err(PolyError::DomainError(
                            "non-integer exponent in univariate polynomial".into(),
                        ));
                    };
                    if e < 0 {
                        return Err(PolyError::DomainError(
                            "negative exponent in univariate polynomial".into(),
                        ));
                    }
                    stack.push(p.base);
                }
            }
            ExprNode::Pow { base, exp } => {
                let Some(e) = num::as_i64(arena, exp) else {
                    return Err(PolyError::DomainError(
                        "non-integer exponent in univariate polynomial".into(),
                    ));
                };
                if e < 0 {
                    return Err(PolyError::DomainError(
                        "negative exponent in univariate polynomial".into(),
                    ));
                }
                stack.push(base);
            }
            _ => {
                return Err(PolyError::DomainError(
                    "expression is not a univariate polynomial over ZZ/QQ".into(),
                ));
            }
        }
    }
    Ok(var)
}

fn exact_rat(arena: &Arena, id: ExprId) -> Result<RBig, PolyError> {
    match *arena.node(id) {
        ExprNode::Int(v) => Ok(RBig::from(v)),
        ExprNode::BigInt(bid) => Ok(RBig::from(arena.big_int(bid).clone())),
        ExprNode::Rat { num: n, den: d } => Ok(RBig::from_parts(IBig::from(n), UBig::from(d.get()))),
        ExprNode::BigRat(rid) => Ok(arena.big_rat(rid).clone()),
        _ => Err(PolyError::DomainError(
            "coefficient is not an exact rational number (QQ)".into(),
        )),
    }
}

/// Converts a univariate expression over optional `var` into `(DupQQ, is_pure_zz)`.
///
/// Includes an O(d) direct fast path for already-expanded `Add` expressions (no `x.pow(k)` churn).
pub fn expr_to_dup_qq(
    arena: &Arena,
    expr: ExprId,
    var: Option<ExprId>,
) -> Result<(DupQQ, bool), PolyError> {
    if let Some(v) = var
        && let Some(fast) = try_expr_to_dup_qq_flat(arena, expr, v)?
    {
        return Ok(fast);
    }
    let mut is_zz = true;
    let p = convert_qq(arena, expr, var, &mut is_zz)?;
    Ok((p, is_zz))
}

fn extract_var_power(arena: &Arena, term: ExprId, var: ExprId) -> Option<usize> {
    if term == var {
        return Some(1);
    }
    if let ExprNode::Pow { base, exp } = *arena.node(term)
        && base == var
        && let Some(e) = num::as_i64(arena, exp)
        && e >= 0
    {
        return usize::try_from(e).ok();
    }
    None
}

fn try_expr_to_dup_qq_flat(
    arena: &Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<(DupQQ, bool)>, PolyError> {
    if let ExprNode::Add { coeff, terms } = *arena.node(expr) {
        let slice = arena.add_terms(terms);
        let mut max_deg = 0usize;
        let mut is_zz = matches!(arena.node(coeff), ExprNode::Int(_) | ExprNode::BigInt(_));
        if !matches!(
            arena.node(coeff),
            ExprNode::Int(_) | ExprNode::BigInt(_) | ExprNode::Rat { .. } | ExprNode::BigRat(_)
        ) {
            return Ok(None);
        }
        for t in slice {
            let Some(deg) = extract_var_power(arena, t.term, var) else {
                return Ok(None);
            };
            if deg > max_deg {
                max_deg = deg;
            }
            match arena.node(t.coeff) {
                ExprNode::Int(_) | ExprNode::BigInt(_) => {}
                ExprNode::Rat { .. } | ExprNode::BigRat(_) => is_zz = false,
                _ => return Ok(None),
            }
        }
        if max_deg > 100_000 {
            return Ok(None);
        }
        if is_zz {
            let mut cs = vec![IBig::ZERO; max_deg + 1];
            cs[0] = match *arena.node(coeff) {
                ExprNode::Int(v) => IBig::from(v),
                ExprNode::BigInt(bid) => arena.big_int(bid).clone(),
                _ => unreachable!(),
            };
            for t in slice {
                let deg = extract_var_power(arena, t.term, var).unwrap();
                let cv = match *arena.node(t.coeff) {
                    ExprNode::Int(v) => IBig::from(v),
                    ExprNode::BigInt(bid) => arena.big_int(bid).clone(),
                    _ => unreachable!(),
                };
                cs[deg] += cv;
            }
            return Ok(Some((DupQQ::from_zz(DupZZ::from_ibig_vec(cs)), true)));
        }
        // Rational expanded fast path: collect single common denominator.
        let mut rcs = vec![RBig::ZERO; max_deg + 1];
        rcs[0] = exact_rat(arena, coeff)?;
        for t in slice {
            let deg = extract_var_power(arena, t.term, var).unwrap();
            rcs[deg] += exact_rat(arena, t.coeff)?;
        }
        return Ok(Some((crate::dup::zz::dup_qq_from_rbig_vec(rcs), false)));
    }
    Ok(None)
}

fn convert_qq(
    arena: &Arena,
    expr: ExprId,
    var: Option<ExprId>,
    is_zz: &mut bool,
) -> Result<DupQQ, PolyError> {
    if Some(expr) == var {
        return Ok(DupQQ::from_zz(DupZZ::x()));
    }
    match *arena.node(expr) {
        ExprNode::Int(v) => Ok(DupQQ::from_zz(DupZZ::from_i64(v))),
        ExprNode::BigInt(bid) => Ok(DupQQ::from_zz(DupZZ::from_ibig(arena.big_int(bid).clone()))),
        ExprNode::Rat { num: n, den: d } => {
            *is_zz = false;
            DupQQ::from_parts(DupZZ::from_i64(n), UBig::from(d.get()))
        }
        ExprNode::BigRat(rid) => {
            *is_zz = false;
            let r = arena.big_rat(rid);
            DupQQ::from_parts(
                DupZZ::from_ibig(r.numerator().clone()),
                r.denominator().clone(),
            )
        }
        ExprNode::Add { coeff, terms } => {
            let mut acc = convert_qq(arena, coeff, var, is_zz)?;
            for t in arena.add_terms(terms) {
                let c = exact_rat(arena, t.coeff)?;
                if c.denominator() != &UBig::ONE {
                    *is_zz = false;
                }
                let cp = DupQQ::from_parts(
                    DupZZ::from_ibig(c.numerator().clone()),
                    c.denominator().clone(),
                )?;
                let tp = convert_qq(arena, t.term, var, is_zz)?;
                acc = acc.add(&tp.mul(&cp));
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
                    "non-commutative product in univariate conversion".into(),
                ));
            }
            let c = exact_rat(arena, coeff)?;
            if c.denominator() != &UBig::ONE {
                *is_zz = false;
            }
            let mut acc = DupQQ::from_parts(
                DupZZ::from_ibig(c.numerator().clone()),
                c.denominator().clone(),
            )?;
            for p in arena.pow_terms(comm) {
                let bp = convert_qq(arena, p.base, var, is_zz)?;
                let Some(e) = num::as_i64(arena, p.exp) else {
                    return Err(PolyError::DomainError("non-integer exponent".into()));
                };
                if e < 0 {
                    return Err(PolyError::DomainError("negative exponent".into()));
                }
                let eu = u32::try_from(e)
                    .map_err(|_| PolyError::DomainError("exponent exceeds u32".into()))?;
                let pow_num = bp.num.pow(eu);
                let pow_den = ubig_pow_u32(bp.den, eu);
                acc = acc.mul(&DupQQ::from_parts(pow_num, pow_den)?);
            }
            Ok(acc)
        }
        ExprNode::Pow { base, exp } => {
            let bp = convert_qq(arena, base, var, is_zz)?;
            let Some(e) = num::as_i64(arena, exp) else {
                return Err(PolyError::DomainError("non-integer exponent".into()));
            };
            if e < 0 {
                return Err(PolyError::DomainError("negative exponent".into()));
            }
            let eu = u32::try_from(e)
                .map_err(|_| PolyError::DomainError("exponent exceeds u32".into()))?;
            let pow_num = bp.num.pow(eu);
            let pow_den = ubig_pow_u32(bp.den, eu);
            DupQQ::from_parts(pow_num, pow_den)
        }
        _ => Err(PolyError::DomainError(
            "expression is not a univariate polynomial over ZZ/QQ".into(),
        )),
    }
}

fn ubig_pow_u32(mut base: UBig, mut exp: u32) -> UBig {
    let mut acc = UBig::ONE;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc *= &base;
        }
        exp >>= 1;
        if exp > 0 {
            base = &base * &base;
        }
    }
    acc
}

/// Converts a `DupZZ` back into `Arena` as a canonical `ExprId` (zero double-`Mul`).
pub fn dup_zz_to_expr(
    arena: &mut Arena,
    poly: &DupZZ,
    var: Option<ExprId>,
) -> Result<ExprId, PolyError> {
    if poly.is_zero() {
        return Ok(arena.intern_int(0)?);
    }
    let const_coeff = arena.intern_big_int(poly.coeffs[0].clone())?;
    let Some(g) = var else {
        return Ok(const_coeff);
    };
    let mut terms = Vec::new();
    for (deg, c) in poly.coeffs.iter().enumerate().skip(1) {
        if c == &IBig::ZERO {
            continue;
        }
        let c_id = arena.intern_big_int(c.clone())?;
        let unit = if deg == 1 {
            g
        } else {
            let e_id = arena.intern_int(deg as i64)?;
            arena.pow(g, e_id)?
        };
        terms.push(AddTerm {
            term: unit,
            coeff: c_id,
        });
    }
    Ok(arena.intern_add_direct(const_coeff, terms)?)
}

/// Converts a `DupQQ` back into `Arena` as a canonical `ExprId` (zero double-`Mul`).
pub fn dup_qq_to_expr(
    arena: &mut Arena,
    poly: &DupQQ,
    var: Option<ExprId>,
) -> Result<ExprId, PolyError> {
    if poly.is_zero() {
        return Ok(arena.intern_int(0)?);
    }
    if poly.den == UBig::ONE {
        return dup_zz_to_expr(arena, &poly.num, var);
    }
    let const_coeff =
        arena.intern_big_rat(RBig::from_parts(poly.num.coeffs[0].clone(), poly.den.clone()))?;
    let Some(g) = var else {
        return Ok(const_coeff);
    };
    let mut terms = Vec::new();
    for (deg, c) in poly.num.coeffs.iter().enumerate().skip(1) {
        if c == &IBig::ZERO {
            continue;
        }
        let c_id = arena.intern_big_rat(RBig::from_parts(c.clone(), poly.den.clone()))?;
        let unit = if deg == 1 {
            g
        } else {
            let e_id = arena.intern_int(deg as i64)?;
            arena.pow(g, e_id)?
        };
        terms.push(AddTerm {
            term: unit,
            coeff: c_id,
        });
    }
    Ok(arena.intern_add_direct(const_coeff, terms)?)
}

/// Univariate polynomial GCD matching SymPy 1.14 conventions:
/// - `ZZ[x]`: positive leading coefficient with integer content.
/// - `QQ[x]`: monic (`lc = 1`) over `QQ` (returns `0` if both inputs are `0`).
pub fn expr_gcd(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, PolyError> {
    let var = detect_single_gen(arena, &[a, b])?;
    let (pa, a_zz) = expr_to_dup_qq(arena, a, var)?;
    let (pb, b_zz) = expr_to_dup_qq(arena, b, var)?;
    if a_zz && b_zz {
        let g = pa.num.gcd(&pb.num);
        dup_zz_to_expr(arena, &g, var)
    } else if var.is_none() {
        // Pure rational numeric gcd(a/da, b/db) = gcd(|a|, |b|) / lcm(da, db)
        let na = pa.num.lc().unsigned_abs();
        let nb = pb.num.lc().unsigned_abs();
        if na == UBig::ZERO && nb == UBig::ZERO {
            return Ok(arena.intern_int(0)?);
        }
        let gn = gcd_ubig(na, nb);
        let gd = gcd_ubig(pa.den.clone(), pb.den.clone());
        let lcm = (pa.den / gd) * pb.den;
        Ok(arena.intern_big_rat(RBig::from_parts(IBig::from(gn), lcm))?)
    } else {
        let g = pa.gcd(&pb);
        dup_qq_to_expr(arena, &g, var)
    }
}

/// Univariate square-free decomposition matching `sympy.sqf_list`.
pub fn expr_sqf_list(
    arena: &mut Arena,
    expr: ExprId,
) -> Result<(ExprId, Vec<(ExprId, u32)>), PolyError> {
    let var = detect_single_gen(arena, &[expr])?;
    let (p, is_zz) = expr_to_dup_qq(arena, expr, var)?;
    if is_zz {
        let (c, list) = p.num.sqf_list();
        let c_id = arena.intern_big_int(c)?;
        let mut out = Vec::with_capacity(list.len());
        for (fac, mult) in list {
            out.push((dup_zz_to_expr(arena, &fac, var)?, mult));
        }
        Ok((c_id, out))
    } else {
        let (c, list) = p.sqf_list();
        let c_id = arena.intern_big_rat(c)?;
        let mut out = Vec::with_capacity(list.len());
        for (fac, mult) in list {
            out.push((dup_zz_to_expr(arena, &fac, var)?, mult));
        }
        Ok((c_id, out))
    }
}

/// Complete univariate irreducible factorization matching `sympy.factor_list`.
pub fn expr_factor_list(
    arena: &mut Arena,
    expr: ExprId,
) -> Result<(ExprId, Vec<(ExprId, u32)>), PolyError> {
    let var = detect_single_gen(arena, &[expr])?;
    let (p, is_zz) = expr_to_dup_qq(arena, expr, var)?;
    if is_zz {
        let (c, list) = p.num.factor_list()?;
        let c_id = arena.intern_big_int(c)?;
        let mut out = Vec::with_capacity(list.len());
        for (fac, mult) in list {
            out.push((dup_zz_to_expr(arena, &fac, var)?, mult));
        }
        Ok((c_id, out))
    } else {
        let (c, list) = p.factor_list()?;
        let c_id = arena.intern_big_rat(c)?;
        let mut out = Vec::with_capacity(list.len());
        for (fac, mult) in list {
            out.push((dup_zz_to_expr(arena, &fac, var)?, mult));
        }
        Ok((c_id, out))
    }
}

/// Complete univariate factorization returning a canonical factored `ExprId` matching `sympy.factor`.
pub fn expr_factor(arena: &mut Arena, expr: ExprId) -> Result<ExprId, PolyError> {
    let (coeff, factors) = expr_factor_list(arena, expr)?;
    if factors.is_empty() {
        return Ok(coeff);
    }
    let mut parts = Vec::with_capacity(factors.len() + 1);
    if !num::is_exact_one(arena, coeff) {
        parts.push(coeff);
    }
    for (fac, mult) in factors {
        if mult == 1 {
            parts.push(fac);
        } else {
            let e = arena.intern_int(mult as i64)?;
            parts.push(arena.pow(fac, e)?);
        }
    }
    Ok(arena.mul_many(&parts)?)
}
