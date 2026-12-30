//! Unified `Expr`-level Phase 2A/2B symbolic algebra:
//! - Transcendental generator normalization (`exp(2*x) -> exp(x)**2`) and extraction
//! - `expr_gcd`, `expr_lcm`, `expr_sqf_list`, `expr_factor_list`, `expr_factor`
//! - `expr_together`, `expr_cancel`, `expr_apart`

use dashu_int::ops::UnsignedAbs;
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use rsym_core::{Arena, ExprId, ExprNode, UnaryOp, num};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::bridge::{expr_to_poly_qq, poly_qq_to_expr, poly_zz_to_expr};
use crate::dup::zz::{DupQQ, DupZZ, gcd_ubig};
use crate::error::PolyError;
use crate::monomial::MonomialOrder;
use crate::multi::lcm_ubig;

/// Normalizes integer multiples inside `exp(k * arg)` -> `exp(arg)**k` when helpful
/// (e.g. `exp(2*x) - 1 -> exp(x)**2 - 1`).
fn normalize_exp_powers(arena: &mut Arena, root: ExprId) -> Result<ExprId, PolyError> {
    let mut exp_bases: FxHashMap<ExprId, i64> = FxHashMap::default();
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];

    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn {
                op: UnaryOp::Exp,
                arg,
            } => {
                if let Some((k, unit)) = split_int_multiple(arena, arg) {
                    let abs_k = k.abs();
                    exp_bases
                        .entry(unit)
                        .and_modify(|g| *g = gcd_i64(*g, abs_k))
                        .or_insert(abs_k);
                }
            }
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                }
                for &nc in arena.expr_args(noncomm) {
                    stack.push(nc);
                }
            }
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::NaryFn { args, .. } => {
                for &a in arena.expr_args(args) {
                    stack.push(a);
                }
            }
            _ => {}
        }
    }

    if exp_bases.is_empty() {
        return Ok(root);
    }

    let mut subs_map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for &id in &visited {
        if let ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } = *arena.node(id)
            && let Some((k, unit)) = split_int_multiple(arena, arg)
            && k != 1
            && k != 0
        {
            let exp_unit = arena.unary_fn(UnaryOp::Exp, unit)?;
            let power = arena.intern_int(k)?;
            let repl = arena.pow(exp_unit, power)?;
            subs_map.insert(id, repl);
        }
    }

    if subs_map.is_empty() {
        Ok(root)
    } else {
        Ok(arena.xreplace(root, &subs_map)?)
    }
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn split_int_multiple(arena: &mut Arena, id: ExprId) -> Option<(i64, ExprId)> {
    match *arena.node(id) {
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let k = num::as_i64(arena, coeff)?;
            if k == 0 {
                return None;
            }
            let unit = if comm.len == 1 {
                let p = arena.pow_terms(comm)[0];
                if num::is_exact_one(arena, p.exp) {
                    p.base
                } else {
                    arena.pow(p.base, p.exp).ok()?
                }
            } else {
                let factors = arena.pow_terms(comm).to_vec();
                arena.intern_unit_mul_comm(factors).ok()?
            };
            Some((k, unit))
        }
        _ => Some((1, id)),
    }
}

/// Collects opaque polynomial generators (symbols, `I`, transcendental functions like
/// `sin(x)`, `exp(x)`, `log(x)`, etc.) across all `exprs`.
pub(crate) fn collect_poly_gens(arena: &Arena, exprs: &[ExprId]) -> Result<Vec<ExprId>, PolyError> {
    let mut gens = Vec::new();
    let mut seen = FxHashSet::default();
    let mut visited = FxHashSet::default();
    let mut stack = exprs.to_vec();

    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Int(_)
            | ExprNode::BigInt(_)
            | ExprNode::Rat { .. }
            | ExprNode::BigRat(_) => {}
            ExprNode::Float64(_) => {
                return Err(PolyError::DomainError(
                    "floating-point coefficients are not supported in exact polynomial ops".into(),
                ));
            }
            ExprNode::Const(c) => {
                if c.is_nonfinite() {
                    return Err(PolyError::DomainError(
                        "non-finite constants are not supported in polynomial ops".into(),
                    ));
                }
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::Symbol(_) => {
                if !arena.is_commutative(id) {
                    return Err(PolyError::DomainError(
                        "non-commutative symbols are not supported in GCD/factor".into(),
                    ));
                }
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::UnaryFn { .. } | ExprNode::NaryFn { .. } => {
                if seen.insert(id) {
                    gens.push(id);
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
                        "non-commutative product not supported in GCD/factor".into(),
                    ));
                }
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    if let Some(e) = num::as_i64(arena, p.exp)
                        && e >= 0
                    {
                        stack.push(p.base);
                    } else {
                        return Err(PolyError::DomainError(
                            "negative or non-integer exponent in polynomial op".into(),
                        ));
                    }
                }
            }
            ExprNode::Pow { base, exp } => {
                if let Some(e) = num::as_i64(arena, exp)
                    && e >= 0
                {
                    stack.push(base);
                } else {
                    return Err(PolyError::DomainError(
                        "negative or non-integer exponent in polynomial op".into(),
                    ));
                }
            }
        }
    }
    // Sort generators by display name so `MonomialOrder::Lex` LC sign matches SymPy!
    gens.sort_by_key(|&id| arena.display_expr(id));
    Ok(gens)
}

/// Checks if a single opaque generator is a pure univariate polynomial in `var`
/// (`Symbol` only, with no other symbols/transcendentals).
fn is_pure_uni_symbol(arena: &Arena, gens: &[ExprId]) -> bool {
    gens.len() == 1 && matches!(arena.node(gens[0]), ExprNode::Symbol(_))
}

/// Unified Phase 2A/2B `gcd(a, b)` over `ZZ`/`QQ` (supports univariate, multivariate, and transcendental gens).
pub fn expr_gcd(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, PolyError> {
    let na = normalize_exp_powers(arena, a)?;
    let nb = normalize_exp_powers(arena, b)?;
    let gens = collect_poly_gens(arena, &[na, nb])?;

    if gens.is_empty() || is_pure_uni_symbol(arena, &gens) {
        return crate::dup::expr_gcd(arena, na, nb);
    }

    let pa = expr_to_poly_qq(arena, na, &gens, MonomialOrder::Lex)?;
    let pb = expr_to_poly_qq(arena, nb, &gens, MonomialOrder::Lex)?;
    let both_zz = pa.den == UBig::ONE && pb.den == UBig::ONE;
    if both_zz {
        let g = pa.num.gcd(&pb.num);
        Ok(poly_zz_to_expr(arena, &g, &gens)?)
    } else {
        let g = pa.gcd(&pb);
        Ok(poly_qq_to_expr(arena, &g, &gens)?)
    }
}

/// Unified `lcm(a, b)` matching SymPy (`lcm(0, f) = 0`, positive LC over `ZZ`, monic over `QQ`).
pub fn expr_lcm(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, PolyError> {
    let na = normalize_exp_powers(arena, a)?;
    let nb = normalize_exp_powers(arena, b)?;
    let gens = collect_poly_gens(arena, &[na, nb])?;

    if gens.is_empty() {
        let pa = expr_to_poly_qq(arena, na, &gens, MonomialOrder::Lex)?;
        let pb = expr_to_poly_qq(arena, nb, &gens, MonomialOrder::Lex)?;
        if pa.is_zero() || pb.is_zero() {
            return Ok(arena.intern_int(0)?);
        }
        let num_l = lcm_ubig(&pa.num.lc_ibig().unsigned_abs(), &pb.num.lc_ibig().unsigned_abs());
        let den_g = gcd_ubig(pa.den, pb.den);
        return Ok(arena.intern_big_rat(RBig::from_parts(IBig::from(num_l), den_g))?);
    }

    let pa = expr_to_poly_qq(arena, na, &gens, MonomialOrder::Lex)?;
    let pb = expr_to_poly_qq(arena, nb, &gens, MonomialOrder::Lex)?;
    if pa.is_zero() || pb.is_zero() {
        return Ok(arena.intern_int(0)?);
    }

    let both_zz = pa.den == UBig::ONE && pb.den == UBig::ONE;
    if both_zz {
        let g = pa.num.gcd(&pb.num);
        let q = pa
            .num
            .try_div_exact(&g)?
            .expect("gcd divides operand");
        let l = q.mul(&pb.num).make_pos_lc();
        Ok(poly_zz_to_expr(arena, &l, &gens)?)
    } else {
        let g = pa.num.gcd(&pb.num);
        let q = pa.num.try_div_exact(&g)?.expect("gcd divides operand");
        let l = q.mul(&pb.num).content_pos_lc().1;
        let lc_abs = l.lc_ibig().unsigned_abs();
        let l_qq = crate::poly_qq::PolyQQ {
            num: l,
            den: lc_abs,
        }
        .normalize();
        Ok(poly_qq_to_expr(arena, &l_qq, &gens)?)
    }
}

/// Unified `sqf_list` over `ZZ`/`QQ` (supports univariate, multivariate, and transcendental gens).
pub fn expr_sqf_list(
    arena: &mut Arena,
    expr: ExprId,
) -> Result<(ExprId, Vec<(ExprId, u32)>), PolyError> {
    let ne = normalize_exp_powers(arena, expr)?;
    let gens = collect_poly_gens(arena, &[ne])?;
    if gens.is_empty() || is_pure_uni_symbol(arena, &gens) {
        return crate::dup::expr_sqf_list(arena, ne);
    }
    let p = expr_to_poly_qq(arena, ne, &gens, MonomialOrder::Lex)?;
    let (c_zz, list) = p.num.sqf_list();
    let c_id = if p.den == UBig::ONE {
        arena.intern_big_int(c_zz)?
    } else {
        arena.intern_big_rat(RBig::from_parts(c_zz, p.den))?
    };
    let mut out = Vec::with_capacity(list.len());
    for (f, m) in list {
        out.push((poly_zz_to_expr(arena, &f, &gens)?, m));
    }
    Ok((c_id, out))
}

/// Unified `factor_list` over `ZZ`/`QQ` (supports univariate, multivariate, and transcendental gens).
pub fn expr_factor_list(
    arena: &mut Arena,
    expr: ExprId,
) -> Result<(ExprId, Vec<(ExprId, u32)>), PolyError> {
    let ne = normalize_exp_powers(arena, expr)?;
    let gens = collect_poly_gens(arena, &[ne])?;
    if gens.is_empty() || is_pure_uni_symbol(arena, &gens) {
        return crate::dup::expr_factor_list(arena, ne);
    }
    let p = expr_to_poly_qq(arena, ne, &gens, MonomialOrder::Lex)?;
    let (c_zz, list) = p.num.factor_list()?;
    let c_id = if p.den == UBig::ONE {
        arena.intern_big_int(c_zz)?
    } else {
        arena.intern_big_rat(RBig::from_parts(c_zz, p.den))?
    };
    let mut out = Vec::with_capacity(list.len());
    for (f, m) in list {
        out.push((poly_zz_to_expr(arena, &f, &gens)?, m));
    }
    Ok((c_id, out))
}

/// Unified `factor(expr)` returning canonical factored `ExprId`.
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

/// Recursively collects `expr` into an exact rational fraction `(num, den)` over `Arena`.
pub fn split_fraction(arena: &mut Arena, expr: ExprId) -> Result<(ExprId, ExprId), PolyError> {
    let one = arena.intern_int(1)?;
    match *arena.node(expr) {
        ExprNode::Rat { num: n, den: d } => {
            Ok((arena.intern_int(n)?, arena.intern_int(d.get() as i64)?))
        }
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid).clone();
            Ok((
                arena.intern_big_int(r.numerator().clone())?,
                arena.intern_big_int(IBig::from(r.denominator().clone()))?,
            ))
        }
        ExprNode::Pow { base, exp } => {
            if let Some(e) = num::as_i64(arena, exp) {
                if e < 0 {
                    let (bn, bd) = split_fraction(arena, base)?;
                    let pos_e = arena.intern_int(-e)?;
                    return Ok((arena.pow(bd, pos_e)?, arena.pow(bn, pos_e)?));
                }
                if e > 0 {
                    let (bn, bd) = split_fraction(arena, base)?;
                    if !num::is_exact_one(arena, bd) {
                        return Ok((arena.pow(bn, exp)?, arena.pow(bd, exp)?));
                    }
                }
            }
            Ok((expr, one))
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let (mut num_acc, mut den_acc) = split_fraction(arena, coeff)?;
            let factors = arena.pow_terms(comm).to_vec();
            for p in factors {
                let p_id = if num::is_exact_one(arena, p.exp) {
                    p.base
                } else {
                    arena.pow(p.base, p.exp)?
                };
                let (fn_, fd) = split_fraction(arena, p_id)?;
                num_acc = arena.mul(num_acc, fn_)?;
                den_acc = arena.mul(den_acc, fd)?;
            }
            Ok((num_acc, den_acc))
        }
        ExprNode::Add { coeff, terms } => {
            let (mut n_acc, mut d_acc) = split_fraction(arena, coeff)?;
            let slice = arena.add_terms(terms).to_vec();
            for t in slice {
                let term_id = if num::is_exact_one(arena, t.coeff) {
                    t.term
                } else {
                    arena.mul(t.coeff, t.term)?
                };
                let (tn, td) = split_fraction(arena, term_id)?;
                if d_acc == td {
                    n_acc = arena.add(n_acc, tn)?;
                } else {
                    let left = arena.mul(n_acc, td)?;
                    let right = arena.mul(tn, d_acc)?;
                    n_acc = arena.add(left, right)?;
                    d_acc = arena.mul(d_acc, td)?;
                }
            }
            Ok((n_acc, d_acc))
        }
        _ => Ok((expr, one)),
    }
}

/// Combines sums/products/powers of rational expressions over a common denominator.
pub fn expr_together(arena: &mut Arena, expr: ExprId) -> Result<ExprId, PolyError> {
    let (n, d) = split_fraction(arena, expr)?;
    let ne = crate::expand(arena, n)?;
    let de = crate::expand(arena, d)?;
    if num::is_exact_one(arena, de) {
        Ok(ne)
    } else {
        Ok(arena.div(ne, de)?)
    }
}

/// Cancels common polynomial factors between numerator and denominator (`(P/G) / (Q/G)`),
/// normalizing `Q/G` to positive leading coefficient and integer entries.
pub fn expr_cancel(arena: &mut Arena, expr: ExprId) -> Result<ExprId, PolyError> {
    let (raw_n, raw_d) = split_fraction(arena, expr)?;
    let n_norm = normalize_exp_powers(arena, raw_n)?;
    let d_norm = normalize_exp_powers(arena, raw_d)?;
    let gens = collect_poly_gens(arena, &[n_norm, d_norm])?;

    let pn_qq = expr_to_poly_qq(arena, n_norm, &gens, MonomialOrder::Lex)?;
    let pd_qq = expr_to_poly_qq(arena, d_norm, &gens, MonomialOrder::Lex)?;
    if pd_qq.is_zero() {
        return Ok(arena.div(raw_n, raw_d)?);
    }
    if pn_qq.is_zero() {
        return Ok(arena.intern_int(0)?);
    }

    // Clear rational denominators across `pn_qq / pd_qq = (pn * dd) / (pd * dn)`.
    let max_terms = crate::bridge::arena_max_terms(arena);
    let num_zz = pn_qq.num.scale_ibig(&IBig::from(pd_qq.den));
    let den_zz = pd_qq.num.scale_ibig(&IBig::from(pn_qq.den));
    let g = num_zz.gcd(&den_zz);
    let mut num_c = num_zz
        .try_div_exact_checked(&g, max_terms)?
        .expect("gcd divides num");
    let mut den_c = den_zz
        .try_div_exact_checked(&g, max_terms)?
        .expect("gcd divides den");

    // Ensure positive LC on denominator (matches SymPy `cancel((x+1)/(-x^2+1)) = -1/(x-1)`).
    if den_c.lc_ibig() < IBig::ZERO {
        num_c = num_c.neg();
        den_c = den_c.neg();
    }

    // Divide out common integer content of `(num_c, den_c)`.
    let c_common = IBig::from(gcd_ubig(num_c.content(), den_c.content()));
    if c_common > IBig::ONE {
        let (_, np) = num_c.content_pos_lc();
        let (_, dp) = den_c.content_pos_lc();
        let nc = num_c.lc_ibig() / &c_common;
        let dc = den_c.lc_ibig() / &c_common;
        num_c = np.scale_ibig(&(nc / np.lc_ibig()));
        den_c = dp.scale_ibig(&(dc / dp.lc_ibig()));
    }

    let n_expr = poly_zz_to_expr(arena, &num_c, &gens)?;
    let d_expr = poly_zz_to_expr(arena, &den_c, &gens)?;
    if num::is_exact_one(arena, d_expr) {
        Ok(n_expr)
    } else {
        Ok(arena.div(n_expr, d_expr)?)
    }
}

/// Univariate partial fraction decomposition over $\mathbb{Q}[x]$ matching `sympy.apart(expr, var)`.
pub fn expr_apart(
    arena: &mut Arena,
    expr: ExprId,
    var_opt: Option<ExprId>,
) -> Result<ExprId, PolyError> {
    let (raw_n, raw_d) = split_fraction(arena, expr)?;
    let gens = collect_poly_gens(arena, &[raw_n, raw_d])?;
    let var = match var_opt {
        Some(v) => v,
        None => {
            if gens.len() != 1 {
                return Err(PolyError::DomainError(
                    "apart() requires an explicit variable when expression is not univariate".into(),
                ));
            }
            gens[0]
        }
    };
    if gens.iter().any(|&g| g != var) {
        return Err(PolyError::DomainError(
            "apart() currently supports univariate rational functions over QQ".into(),
        ));
    }

    let (pn, _) = crate::dup::bridge::expr_to_dup_qq(arena, raw_n, Some(var))?;
    let (pd, _) = crate::dup::bridge::expr_to_dup_qq(arena, raw_d, Some(var))?;
    if pd.is_zero() {
        return Err(PolyError::DivisionByZero);
    }
    if pn.is_zero() {
        return Ok(arena.intern_int(0)?);
    }

    // Cancel common GCD first.
    let g = pn.gcd(&pd);
    let (mut p_red, _) = pn.div_rem(&g)?;
    let (q_red, _) = pd.div_rem(&g)?;
    if q_red.degree() == 0 {
        let coeff = RBig::from_parts(IBig::ONE, UBig::ONE)
            / RBig::from_parts(q_red.num.lc(), q_red.den);
        let scaled = p_red.mul(&DupQQ::from_rbig(coeff));
        return crate::dup::bridge::dup_qq_to_expr(arena, &scaled, Some(var));
    }

    // Euclidean division: `p_red / q_red = poly_part + rem / q_red` with `deg(rem) < deg(q_red)`.
    let (poly_part, rem) = p_red.div_rem(&q_red)?;
    p_red = rem;

    let mut terms: Vec<ExprId> = Vec::new();
    if !poly_part.is_zero() {
        terms.push(crate::dup::bridge::dup_qq_to_expr(arena, &poly_part, Some(var))?);
    }

    if !p_red.is_zero() {
        // Factor denominator `q_red = c_q * prod F_i^{m_i}`.
        let (c_q, factors) = q_red.factor_list()?;
        let inv_cq = DupQQ::from_rbig(RBig::ONE / c_q);
        let mut cur_num = p_red.mul(&inv_cq);
        let mut cur_den = DupQQ::one();
        for (f, m) in &factors {
            cur_den = cur_den.mul(&DupQQ::from_zz(f.pow(*m)));
        }

        // Split coprime prime-power components via `DupQQ::xgcd`.
        let mut pending: Vec<(DupQQ, DupZZ, u32)> = Vec::new();
        for (idx, (f_i, m_i)) in factors.iter().enumerate() {
            if idx + 1 == factors.len() {
                pending.push((cur_num.clone(), f_i.clone(), *m_i));
                break;
            }
            let f_pow = DupQQ::from_zz(f_i.pow(*m_i));
            let (rest, _) = cur_den.div_rem(&f_pow)?;
            let (g_x, s, t) = f_pow.xgcd(&rest);
            debug_assert_eq!(g_x, DupQQ::one());
            // cur_num / (f_pow * rest) = (cur_num * t) / f_pow + (cur_num * s) / rest
            let (_, n_i) = cur_num.mul(&t).div_rem(&f_pow)?;
            let (_, n_rest) = cur_num.mul(&s).div_rem(&rest)?;
            pending.push((n_i, f_i.clone(), *m_i));
            cur_num = n_rest;
            cur_den = rest;
        }

        // Expand each prime power `N / F^m = sum_{k=1}^m A_k / F^k` via repeated `div_rem`.
        for (mut num_i, f_i, m_i) in pending {
            let f_qq = DupQQ::from_zz(f_i.clone());
            for k in (1..=m_i).rev() {
                let (q_next, r_k) = num_i.div_rem(&f_qq)?;
                if !r_k.is_zero() {
                    let r_expr = crate::dup::bridge::dup_qq_to_expr(arena, &r_k, Some(var))?;
                    let f_expr = crate::dup::bridge::dup_zz_to_expr(arena, &f_i, Some(var))?;
                    let denom = if k == 1 {
                        f_expr
                    } else {
                        let ke = arena.intern_int(k as i64)?;
                        arena.pow(f_expr, ke)?
                    };
                    terms.push(arena.div(r_expr, denom)?);
                }
                num_i = q_next;
            }
        }
    }

    if terms.is_empty() {
        Ok(arena.intern_int(0)?)
    } else if terms.len() == 1 {
        Ok(terms[0])
    } else {
        Ok(arena.add_many(&terms)?)
    }
}
