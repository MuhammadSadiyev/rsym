//! Assumption-safe algebraic simplifiers (`ratsimp`, `powsimp`, `powdenest`,
//! `logcombine`, `radsimp`, `collect`, `exptrigsimp`).

use std::collections::BTreeMap;

use rsym_core::{Arena, ExprId, ExprNode, MathConst, TriBool, UnaryOp, num};
use rsym_polys::multi::rational::split_fraction;
use rsym_polys::{expand, expr_cancel, expr_together};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cost::{contains_i, contains_sqrt};
use crate::error::SimplifyError;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PowCombine {
    All,
    Base,
    Exp,
}

impl PowCombine {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "all" => Some(PowCombine::All),
            "base" => Some(PowCombine::Base),
            "exp" => Some(PowCombine::Exp),
            _ => None,
        }
    }
}

/// Rational simplification (`together` + `cancel`).
pub fn ratsimp(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    let tog = expr_together(arena, root).unwrap_or(root);
    Ok(expr_cancel(arena, tog).unwrap_or(tog))
}

fn rewrite_bottom_up(
    arena: &mut Arena,
    root: ExprId,
    mut rule: impl FnMut(&mut Arena, ExprId) -> Result<ExprId, SimplifyError>,
) -> Result<ExprId, SimplifyError> {
    let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, visited)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !visited {
            match *arena.node(id) {
                ExprNode::Pow { base, exp } => {
                    stack.push((id, true));
                    stack.push((exp, false));
                    stack.push((base, false));
                }
                ExprNode::UnaryFn { arg, .. } => {
                    stack.push((id, true));
                    stack.push((arg, false));
                }
                ExprNode::Add { terms, .. } => {
                    stack.push((id, true));
                    for t in arena.add_terms(terms).to_vec().iter().rev() {
                        stack.push((t.term, false));
                    }
                }
                ExprNode::Mul { comm, noncomm, .. } => {
                    stack.push((id, true));
                    for &nc in arena.expr_args(noncomm).iter().rev() {
                        stack.push((nc, false));
                    }
                    for p in arena.pow_terms(comm).to_vec().iter().rev() {
                        stack.push((p.exp, false));
                        stack.push((p.base, false));
                    }
                }
                _ => {
                    memo.insert(id, id);
                }
            }
            continue;
        }
        let rebuilt = match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                let nb = memo[&base];
                let ne = memo[&exp];
                if nb == base && ne == exp {
                    id
                } else {
                    arena.pow(nb, ne)?
                }
            }
            ExprNode::UnaryFn { op, arg } => {
                let na = memo[&arg];
                if na == arg {
                    id
                } else {
                    arena.unary_fn(op, na)?
                }
            }
            ExprNode::Add { coeff, terms } => {
                let ts = arena.add_terms(terms).to_vec();
                let mut changed = false;
                let mut parts = Vec::with_capacity(ts.len() + 1);
                if !num::is_any_zero(arena, coeff) {
                    parts.push(coeff);
                }
                for t in ts {
                    let nt = memo[&t.term];
                    changed |= nt != t.term;
                    parts.push(arena.mul(t.coeff, nt)?);
                }
                if changed {
                    arena.add_many(&parts)?
                } else {
                    id
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                let pts = arena.pow_terms(comm).to_vec();
                let ncs = arena.expr_args(noncomm).to_vec();
                let mut changed = false;
                let mut parts = Vec::with_capacity(pts.len() + ncs.len() + 1);
                if !num::is_exact_one(arena, coeff) {
                    parts.push(coeff);
                }
                for p in pts {
                    let nb = memo[&p.base];
                    let ne = memo[&p.exp];
                    changed |= nb != p.base || ne != p.exp;
                    parts.push(if num::is_exact_one(arena, ne) {
                        nb
                    } else {
                        arena.pow(nb, ne)?
                    });
                }
                for nc in ncs {
                    let nn = memo[&nc];
                    changed |= nn != nc;
                    parts.push(nn);
                }
                if changed {
                    arena.mul_many(&parts)?
                } else {
                    id
                }
            }
            _ => id,
        };
        let out = rule(arena, rebuilt)?;
        memo.insert(id, out);
    }
    Ok(memo[&root])
}

/// Combines exponents (`x**a * x**b -> x**(a+b)`, `exp(a)*exp(b) -> exp(a+b)`) and/or
/// bases (`x**a * y**a -> (x*y)**a`, strictly assumption-gated when `force == false`).
pub fn powsimp(
    arena: &mut Arena,
    root: ExprId,
    combine: PowCombine,
    force: bool,
) -> Result<ExprId, SimplifyError> {
    rewrite_bottom_up(arena, root, |a, id| {
        let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *a.node(id)
        else {
            return Ok(id);
        };
        if !noncomm.is_empty() {
            return Ok(id);
        }
        let pts = a.pow_terms(comm).to_vec();

        // 1. Combine `exp(a) * exp(b) -> exp(expand(a + b))` (always mathematically safe).
        if matches!(combine, PowCombine::All | PowCombine::Exp) {
            let mut exp_sum = Vec::new();
            let mut exp_idxs = Vec::new();
            for (i, p) in pts.iter().enumerate() {
                if let ExprNode::UnaryFn {
                    op: UnaryOp::Exp,
                    arg,
                } = *a.node(p.base)
                    && num::is_exact_one(a, p.exp)
                {
                    exp_sum.push(arg);
                    exp_idxs.push(i);
                }
            }
            if exp_idxs.len() >= 2 {
                let s = a.add_many(&exp_sum)?;
                let se = expand(a, s)?;
                let e_merged = a.exp(se)?;
                let mut rest = vec![coeff, e_merged];
                for (i, p) in pts.iter().enumerate() {
                    if !exp_idxs.contains(&i) {
                        rest.push(if num::is_exact_one(a, p.exp) {
                            p.base
                        } else {
                            a.pow(p.base, p.exp)?
                        });
                    }
                }
                let rebuilt = a.mul_many(&rest)?;
                if let ExprNode::Mul { noncomm: nc2, .. } = *a.node(rebuilt)
                    && nc2.is_empty()
                {
                    return if matches!(combine, PowCombine::Exp) {
                        Ok(rebuilt)
                    } else {
                        powsimp_bases(a, rebuilt, force)
                    };
                }
                return Ok(rebuilt);
            }
        }

        if matches!(combine, PowCombine::All | PowCombine::Base) {
            return powsimp_bases(a, id, force);
        }
        Ok(id)
    })
}

fn powsimp_bases(arena: &mut Arena, id: ExprId, force: bool) -> Result<ExprId, SimplifyError> {
    let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(id)
    else {
        return Ok(id);
    };
    if !noncomm.is_empty() {
        return Ok(id);
    }
    let pts = arena.pow_terms(comm).to_vec();
    let mut by_exp: Vec<(ExprId, Vec<ExprId>)> = Vec::new();
    let mut used = vec![false; pts.len()];
    let mut changed = false;

    for (i, p) in pts.iter().enumerate() {
        if num::is_exact_one(arena, p.exp) {
            continue;
        }
        let safe_base = force
            || arena.is_integer(p.exp) == TriBool::True
            || arena.is_nonnegative(p.base) == TriBool::True;
        if !safe_base {
            continue;
        }
        if let Some((_, bases)) = by_exp.iter_mut().find(|(e, _)| *e == p.exp) {
            bases.push(p.base);
            used[i] = true;
        } else {
            by_exp.push((p.exp, vec![p.base]));
            used[i] = true;
        }
    }

    let mut out_parts = vec![coeff];
    for (exp, bases) in by_exp {
        if bases.len() >= 2 {
            changed = true;
            let prod = arena.mul_many(&bases)?;
            out_parts.push(arena.pow(prod, exp)?);
        } else {
            out_parts.push(arena.pow(bases[0], exp)?);
        }
    }
    if !changed {
        return Ok(id);
    }
    for (i, p) in pts.iter().enumerate() {
        if !used[i] {
            out_parts.push(if num::is_exact_one(arena, p.exp) {
                p.base
            } else {
                arena.pow(p.base, p.exp)?
            });
        }
    }
    Ok(arena.mul_many(&out_parts)?)
}

/// Denests nested powers `(x**a)**b -> x**(a*b)` strictly guarded by assumptions unless `force`.
pub fn powdenest(arena: &mut Arena, root: ExprId, force: bool) -> Result<ExprId, SimplifyError> {
    rewrite_bottom_up(arena, root, |a, id| {
        let ExprNode::Pow { base, exp: b } = *a.node(id) else {
            return Ok(id);
        };
        let ExprNode::Pow { base: x, exp: ae } = *a.node(base) else {
            return Ok(id);
        };
        let safe = force
            || a.is_integer(b) == TriBool::True
            || (a.is_positive(x) == TriBool::True && a.is_real(ae) == TriBool::True)
            || (a.is_nonnegative(x) == TriBool::True
                && a.is_real(ae) == TriBool::True
                && a.is_real(b) == TriBool::True
                && a.is_positive(ae) == TriBool::True);
        if !safe {
            return Ok(id);
        }
        let ab = a.mul(ae, b)?;
        Ok(a.pow(x, ab)?)
    })
}

/// Combines `c_i * log(a_i)` into `log(prod a_i**c_i)` ONLY when assumptions guarantee
/// principal-branch safety (`a_i > 0` and `c_i` real) unless `force == true`.
pub fn logcombine(arena: &mut Arena, root: ExprId, force: bool) -> Result<ExprId, SimplifyError> {
    rewrite_bottom_up(arena, root, |a, id| {
        let ExprNode::Add { coeff, terms } = *a.node(id) else {
            return Ok(id);
        };
        let ts = a.add_terms(terms).to_vec();
        let mut combine_factors: Vec<ExprId> = Vec::new();
        let mut kept: Vec<ExprId> = Vec::new();
        let mut merged_count = 0usize;

        for t in ts {
            if let ExprNode::UnaryFn {
                op: UnaryOp::Log,
                arg,
            } = *a.node(t.term)
            {
                let safe = force
                    || (a.is_positive(arg) == TriBool::True && a.is_real(t.coeff) == TriBool::True);
                if safe {
                    combine_factors.push(a.pow(arg, t.coeff)?);
                    merged_count += 1;
                    continue;
                }
            } else if let ExprNode::Mul {
                coeff: mc,
                comm,
                noncomm,
            } = *a.node(t.term)
                && noncomm.is_empty()
            {
                let pts = a.pow_terms(comm).to_vec();
                let log_pos = pts.iter().position(|p| {
                    num::is_exact_one(a, p.exp)
                        && matches!(a.node(p.base), ExprNode::UnaryFn { op: UnaryOp::Log, .. })
                });
                if let Some(li) = log_pos
                    && let ExprNode::UnaryFn {
                        op: UnaryOp::Log,
                        arg,
                    } = *a.node(pts[li].base)
                {
                    let mut c_parts = vec![t.coeff, mc];
                    for (j, p) in pts.iter().enumerate() {
                        if j != li {
                            c_parts.push(if num::is_exact_one(a, p.exp) {
                                p.base
                            } else {
                                a.pow(p.base, p.exp)?
                            });
                        }
                    }
                    let full_c = a.mul_many(&c_parts)?;
                    let safe = force
                        || (a.is_positive(arg) == TriBool::True
                            && a.is_real(full_c) == TriBool::True);
                    if safe {
                        combine_factors.push(a.pow(arg, full_c)?);
                        merged_count += 1;
                        continue;
                    }
                }
            }
            kept.push(a.mul(t.coeff, t.term)?);
        }

        if merged_count < 2 {
            return Ok(id);
        }
        let prod = a.mul_many(&combine_factors)?;
        kept.push(a.log(prod)?);
        if !num::is_any_zero(a, coeff) {
            kept.push(coeff);
        }
        Ok(a.add_many(&kept)?)
    })
}

/// Finds the radicand of the first square-root atom `Pow(r, 1/2)` occurring linearly in `expr`.
fn find_sqrt_radicand(arena: &Arena, expr: ExprId) -> Option<ExprId> {
    let mut visited = FxHashSet::default();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if num::as_small_rat(arena, exp) == Some((1, 2)) {
                    return Some(base);
                }
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    if num::as_small_rat(arena, p.exp) == Some((1, 2)) {
                        return Some(p.base);
                    }
                    stack.push(p.base);
                }
            }
            _ => {}
        }
    }
    None
}

/// Splits `expr` into `(A, B)` such that `expr = A + B * sqrt(radicand)`.
fn split_by_sqrt(
    arena: &mut Arena,
    expr: ExprId,
    radicand: ExprId,
) -> Result<Option<(ExprId, ExprId)>, SimplifyError> {
    let half = arena.intern_rat(1, 2)?;
    let rad_node = arena.pow(radicand, half)?;
    let ex = expand(arena, expr)?;
    let mut a_parts = Vec::new();
    let mut b_parts = Vec::new();

    let mut items = Vec::new();
    if let ExprNode::Add { coeff, terms } = *arena.node(ex) {
        if !num::is_any_zero(arena, coeff) {
            items.push(coeff);
        }
        for t in arena.add_terms(terms).to_vec() {
            items.push(arena.mul(t.coeff, t.term)?);
        }
    } else {
        items.push(ex);
    }

    for item in items {
        if item == rad_node {
            b_parts.push(arena.intern_int(1)?);
            continue;
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(item)
            && noncomm.is_empty()
        {
            let pts = arena.pow_terms(comm).to_vec();
            let mut matched = false;
            let mut rest = vec![coeff];
            for p in pts {
                if p.base == radicand && num::as_small_rat(arena, p.exp) == Some((1, 2)) {
                    matched = true;
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            if matched {
                b_parts.push(arena.mul_many(&rest)?);
                continue;
            }
        }
        a_parts.push(item);
    }

    if b_parts.is_empty() {
        return Ok(None);
    }
    let a = if a_parts.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&a_parts)?
    };
    let b = arena.add_many(&b_parts)?;
    Ok(Some((a, b)))
}

/// Splits `expr` into `(A, B)` such that `expr = A + B * I` (returning `None` if `I` absent).
fn split_by_i(arena: &mut Arena, expr: ExprId) -> Result<Option<(ExprId, ExprId)>, SimplifyError> {
    let i_unit = arena.intern_const(MathConst::I)?;
    let ex = expand(arena, expr)?;
    let mut a_parts = Vec::new();
    let mut b_parts = Vec::new();

    let mut items = Vec::new();
    if let ExprNode::Add { coeff, terms } = *arena.node(ex) {
        if !num::is_any_zero(arena, coeff) {
            items.push(coeff);
        }
        for t in arena.add_terms(terms).to_vec() {
            items.push(arena.mul(t.coeff, t.term)?);
        }
    } else {
        items.push(ex);
    }

    for item in items {
        if item == i_unit {
            b_parts.push(arena.intern_int(1)?);
            continue;
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(item)
            && noncomm.is_empty()
        {
            let pts = arena.pow_terms(comm).to_vec();
            let mut matched = false;
            let mut rest = vec![coeff];
            for p in pts {
                if p.base == i_unit && num::is_exact_one(arena, p.exp) {
                    matched = true;
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            if matched {
                b_parts.push(arena.mul_many(&rest)?);
                continue;
            }
        }
        a_parts.push(item);
    }

    if b_parts.is_empty() {
        return Ok(None);
    }
    let a = if a_parts.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&a_parts)?
    };
    let b = arena.add_many(&b_parts)?;
    Ok(Some((a, b)))
}

/// Rationalizes denominators containing up to 3 distinct square-root atoms and/or `I`.
pub fn radsimp(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    if !contains_sqrt(arena, root) && !contains_i(arena, root) {
        return Ok(root);
    }
    let (mut num_e, mut den_e) = split_fraction(arena, root)?;
    if num::is_exact_one(arena, den_e)
        || (!contains_sqrt(arena, den_e) && !contains_i(arena, den_e))
    {
        return Ok(root);
    }
    let two = arena.intern_int(2)?;
    let half = arena.intern_rat(1, 2)?;
    for _ in 0..4 {
        if !contains_sqrt(arena, den_e) {
            break;
        }
        let Some(radicand) = find_sqrt_radicand(arena, den_e) else {
            break;
        };
        let Some((a, b)) = split_by_sqrt(arena, den_e, radicand)? else {
            break;
        };
        let rad = arena.pow(radicand, half)?;
        let nb = arena.neg(b)?;
        let nbr = arena.mul(nb, rad)?;
        let conj = arena.add(a, nbr)?;
        let a2 = arena.pow(a, two)?;
        let b2 = arena.pow(b, two)?;
        let b2r = arena.mul(b2, radicand)?;
        let new_den_raw = arena.sub(a2, b2r)?;
        let new_den = expand(arena, new_den_raw)?;
        if num::is_any_zero(arena, new_den) {
            return Ok(root);
        }
        let new_num_raw = arena.mul(num_e, conj)?;
        let new_num_ex = expand(arena, new_num_raw)?;
        num_e = powsimp(arena, new_num_ex, PowCombine::Base, false)?;
        den_e = new_den;
    }
    // Also rationalize complex denominators `a + b*I` -> `(a - b*I) / (a^2 + b^2)`.
    if contains_i(arena, den_e)
        && let Some((a, b)) = split_by_i(arena, den_e)?
    {
        let i_unit = arena.intern_const(MathConst::I)?;
        let nb = arena.neg(b)?;
        let nbi = arena.mul(nb, i_unit)?;
        let conj = arena.add(a, nbi)?;
        let a2 = arena.pow(a, two)?;
        let b2 = arena.pow(b, two)?;
        let new_den_raw = arena.add(a2, b2)?;
        let new_den = expand(arena, new_den_raw)?;
        if !num::is_any_zero(arena, new_den) {
            let new_num_raw = arena.mul(num_e, conj)?;
            num_e = expand(arena, new_num_raw)?;
            den_e = new_den;
            // Re-run sqrt rationalization if expanding `a^2 + b^2` left a single sqrt.
            if contains_sqrt(arena, den_e)
                && let Some(radicand) = find_sqrt_radicand(arena, den_e)
                && let Some((ra, rb)) = split_by_sqrt(arena, den_e, radicand)?
            {
                let rad = arena.pow(radicand, half)?;
                let nrb = arena.neg(rb)?;
                let nrbr = arena.mul(nrb, rad)?;
                let rconj = arena.add(ra, nrbr)?;
                let ra2 = arena.pow(ra, two)?;
                let rb2 = arena.pow(rb, two)?;
                let rb2r = arena.mul(rb2, radicand)?;
                let rd_raw = arena.sub(ra2, rb2r)?;
                let rd = expand(arena, rd_raw)?;
                if !num::is_any_zero(arena, rd) {
                    let nn_raw = arena.mul(num_e, rconj)?;
                    num_e = expand(arena, nn_raw)?;
                    den_e = rd;
                }
            }
        }
    }
    let q = arena.div(num_e, den_e)?;
    let qc = expr_cancel(arena, q).unwrap_or(q);
    powsimp(arena, qc, PowCombine::Base, false)
}

/// Groups additive terms of `expand(root)` by powers of each symbol/expression in `syms`.
pub fn collect(arena: &mut Arena, root: ExprId, syms: &[ExprId]) -> Result<ExprId, SimplifyError> {
    if syms.is_empty() {
        return Ok(root);
    }
    let ex = expand(arena, root)?;
    let sym = syms[0];
    let rest_syms = &syms[1..];

    let mut items = Vec::new();
    if let ExprNode::Add { coeff, terms } = *arena.node(ex) {
        if !num::is_any_zero(arena, coeff) {
            items.push(coeff);
        }
        for t in arena.add_terms(terms).to_vec() {
            items.push(arena.mul(t.coeff, t.term)?);
        }
    } else {
        items.push(ex);
    }

    let mut buckets: BTreeMap<i64, Vec<ExprId>> = BTreeMap::new();
    let mut others: Vec<ExprId> = Vec::new();
    let one = arena.intern_int(1)?;

    for item in items {
        if item == sym {
            buckets.entry(1).or_default().push(one);
            continue;
        }
        if let ExprNode::Pow { base, exp } = *arena.node(item)
            && base == sym
            && let Some(k) = num::as_i64(arena, exp)
        {
            buckets.entry(k).or_default().push(one);
            continue;
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(item)
            && noncomm.is_empty()
        {
            let pts = arena.pow_terms(comm).to_vec();
            let mut deg: Option<i64> = None;
            let mut rest = vec![coeff];
            for p in pts {
                if p.base == sym
                    && let Some(k) = num::as_i64(arena, p.exp)
                {
                    deg = Some(k);
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            if let Some(k) = deg {
                buckets.entry(k).or_default().push(arena.mul_many(&rest)?);
                continue;
            }
        }
        if rest_syms.is_empty() {
            buckets.entry(0).or_default().push(item);
        } else {
            others.push(item);
        }
    }

    let mut out_parts = Vec::new();
    for (k, cs) in buckets {
        let c_sum = arena.add_many(&cs)?;
        let c_final = if !rest_syms.is_empty() {
            collect(arena, c_sum, rest_syms)?
        } else {
            c_sum
        };
        if k == 0 {
            out_parts.push(c_final);
        } else {
            let ek = arena.intern_int(k)?;
            let pk = arena.pow(sym, ek)?;
            out_parts.push(arena.mul(c_final, pk)?);
        }
    }
    if !others.is_empty() {
        let o_sum = arena.add_many(&others)?;
        out_parts.push(collect(arena, o_sum, rest_syms)?);
    }
    if out_parts.is_empty() {
        Ok(arena.intern_int(0)?)
    } else {
        Ok(arena.add_many(&out_parts)?)
    }
}

/// Simplifies exponential/hyperbolic/complex-exponential pairs:
/// - `c*exp(I*u) + c*exp(-I*u) -> 2*c*cos(u)`
/// - `c*exp(I*u) - c*exp(-I*u) -> 2*I*c*sin(u)`
/// - `c*exp(u) + c*exp(-u) -> 2*c*cosh(u)`
/// - `c*exp(u) - c*exp(-u) -> 2*c*sinh(u)`
/// - `(exp(u) - exp(-u)) / (exp(u) + exp(-u)) -> tanh(u)`
/// - `cosh(u) ± sinh(u) -> exp(±u)`
pub fn exptrigsimp(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    rewrite_bottom_up(arena, root, |a, id| {
        let ExprNode::Add { coeff, terms } = *a.node(id) else {
            return Ok(id);
        };
        let ts = a.add_terms(terms).to_vec();
        if ts.len() < 2 {
            return Ok(id);
        }
        let mut used = vec![false; ts.len()];
        let mut out_parts = Vec::new();
        let mut changed = false;
        let two = a.intern_int(2)?;
        let zero = a.intern_int(0)?;
        let i_unit = a.intern_const(MathConst::I)?;

        for i in 0..ts.len() {
            if used[i] {
                continue;
            }
            for j in (i + 1)..ts.len() {
                if used[j] {
                    continue;
                }
                let (ci, ti) = (ts[i].coeff, ts[i].term);
                let (cj, tj) = (ts[j].coeff, ts[j].term);
                let same_c = ci == cj;
                let neg_c = a.add(ci, cj)? == zero;
                if !same_c && !neg_c {
                    continue;
                }

                // `exp(u) ± exp(-u)` and `exp(I*u) ± exp(-I*u)`
                if let (
                    ExprNode::UnaryFn {
                        op: UnaryOp::Exp,
                        arg: u,
                    },
                    ExprNode::UnaryFn {
                        op: UnaryOp::Exp,
                        arg: v,
                    },
                ) = (*a.node(ti), *a.node(tj))
                    && a.add(u, v)? == zero
                {
                    // Check if pure imaginary exponent `I * w`.
                    if let Some(w) = strip_i_factor(a, u)? {
                        let two_c = a.mul(two, ci)?;
                        if same_c {
                            let cw = a.cos(w)?;
                            out_parts.push(a.mul(two_c, cw)?);
                        } else {
                            let sw = a.sin(w)?;
                            out_parts.push(a.mul_many(&[two_c, i_unit, sw])?);
                        }
                    } else {
                        let two_c = a.mul(two, ci)?;
                        if same_c {
                            let ch = a.cosh(u)?;
                            out_parts.push(a.mul(two_c, ch)?);
                        } else {
                            let sh = a.sinh(u)?;
                            out_parts.push(a.mul(two_c, sh)?);
                        }
                    }
                    used[i] = true;
                    used[j] = true;
                    changed = true;
                    break;
                }

                // `cosh(u) ± sinh(u) -> exp(±u)`
                if same_c || neg_c {
                    match (*a.node(ti), *a.node(tj)) {
                        (
                            ExprNode::UnaryFn {
                                op: UnaryOp::Cosh,
                                arg: u,
                            },
                            ExprNode::UnaryFn {
                                op: UnaryOp::Sinh,
                                arg: v,
                            },
                        ) if u == v => {
                            let eu = if same_c {
                                a.exp(u)?
                            } else {
                                let nu = a.neg(u)?;
                                a.exp(nu)?
                            };
                            out_parts.push(a.mul(ci, eu)?);
                            used[i] = true;
                            used[j] = true;
                            changed = true;
                            break;
                        }
                        (
                            ExprNode::UnaryFn {
                                op: UnaryOp::Sinh,
                                arg: u,
                            },
                            ExprNode::UnaryFn {
                                op: UnaryOp::Cosh,
                                arg: v,
                            },
                        ) if u == v => {
                            let eu = if same_c {
                                a.exp(u)?
                            } else {
                                let nu = a.neg(u)?;
                                a.exp(nu)?
                            };
                            out_parts.push(a.mul(cj, eu)?);
                            used[i] = true;
                            used[j] = true;
                            changed = true;
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }

        if !changed {
            return Ok(id);
        }
        if !num::is_any_zero(a, coeff) {
            out_parts.push(coeff);
        }
        for (i, t) in ts.iter().enumerate() {
            if !used[i] {
                out_parts.push(a.mul(t.coeff, t.term)?);
            }
        }
        Ok(a.add_many(&out_parts)?)
    })
}

fn strip_i_factor(arena: &mut Arena, expr: ExprId) -> Result<Option<ExprId>, SimplifyError> {
    let i_unit = arena.intern_const(MathConst::I)?;
    if expr == i_unit {
        return Ok(Some(arena.intern_int(1)?));
    }
    if let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(expr)
        && noncomm.is_empty()
    {
        let pts = arena.pow_terms(comm).to_vec();
        if let Some(pos) = pts
            .iter()
            .position(|p| p.base == i_unit && num::is_exact_one(arena, p.exp))
        {
            let mut rest = vec![coeff];
            for (j, p) in pts.iter().enumerate() {
                if j != pos {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            return Ok(Some(arena.mul_many(&rest)?));
        }
    }
    Ok(None)
}
