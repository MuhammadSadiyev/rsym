//! Systematic Fu–Zhong–Zeng (2006) trigonometric & hyperbolic simplification (`trigsimp`).
//!
//! Implements `TR1`, `TR2`, `TR2i`, `TR3`, `TR5`, `TR6`, `TR7`, `TR8`, `TR9`, `TR10`, `TR10i`,
//! `TR11`, `TR11i`, `TR12`, `TR12i`, `TR14`, `TR15`, `TR16`, and `TRmorrie` for both circular
//! (`sin`, `cos`, `tan`) and hyperbolic (`sinh`, `cosh`, `tanh`) functions under the
//! cost-guided Fu driver (`trig_measure`).

use rsym_core::{Arena, ExprId, ExprNode, UnaryOp, num};
use rsym_polys::multi::rational::split_fraction;
use rsym_polys::{expand, expr_cancel};
use rustc_hash::FxHashMap;

use crate::cost::{has_trig_or_hyp, trig_measure};
use crate::error::SimplifyError;

/// Bottom-up expression rewrite helper (memoized, stack-safe).
fn bottom_up(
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
                ExprNode::Add { coeff, terms } => {
                    stack.push((id, true));
                    let ts = arena.add_terms(terms).to_vec();
                    for t in ts.iter().rev() {
                        stack.push((t.term, false));
                    }
                    let _ = coeff;
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    stack.push((id, true));
                    for &nc in arena.expr_args(noncomm).iter().rev() {
                        stack.push((nc, false));
                    }
                    for p in arena.pow_terms(comm).iter().rev() {
                        stack.push((p.exp, false));
                        stack.push((p.base, false));
                    }
                    let _ = coeff;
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

/// TR2: `tan(u) -> sin(u)/cos(u)`, `tanh(u) -> sinh(u)/cosh(u)`.
pub fn tr2(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| match *a.node(id) {
        ExprNode::UnaryFn {
            op: UnaryOp::Tan,
            arg,
        } => {
            let s = a.sin(arg)?;
            let c = a.cos(arg)?;
            Ok(a.div(s, c)?)
        }
        ExprNode::UnaryFn {
            op: UnaryOp::Tanh,
            arg,
        } => {
            let s = a.sinh(arg)?;
            let c = a.cosh(arg)?;
            Ok(a.div(s, c)?)
        }
        _ => Ok(id),
    })
}

/// TR2i: `sin(u)^k * cos(u)^(-k) -> tan(u)^k`, `sinh(u)^k * cosh(u)^(-k) -> tanh(u)^k`.
pub fn tr2i(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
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
        let mut sines: FxHashMap<(bool, ExprId), (usize, i64)> = FxHashMap::default();
        let mut cosines: FxHashMap<(bool, ExprId), (usize, i64)> = FxHashMap::default();
        for (i, p) in pts.iter().enumerate() {
            if let Some(k) = num::as_i64(a, p.exp) {
                match *a.node(p.base) {
                    ExprNode::UnaryFn {
                        op: UnaryOp::Sin,
                        arg,
                    } => {
                        sines.insert((false, arg), (i, k));
                    }
                    ExprNode::UnaryFn {
                        op: UnaryOp::Cos,
                        arg,
                    } => {
                        cosines.insert((false, arg), (i, k));
                    }
                    ExprNode::UnaryFn {
                        op: UnaryOp::Sinh,
                        arg,
                    } => {
                        sines.insert((true, arg), (i, k));
                    }
                    ExprNode::UnaryFn {
                        op: UnaryOp::Cosh,
                        arg,
                    } => {
                        cosines.insert((true, arg), (i, k));
                    }
                    _ => {}
                }
            }
        }
        let mut used = vec![false; pts.len()];
        let mut out_parts = vec![coeff];
        let mut changed = false;
        for ((is_hyp, arg), (si, sk)) in &sines {
            if let Some(&(ci, ck)) = cosines.get(&(*is_hyp, *arg)) {
                if *sk > 0 && ck < 0 {
                    let take = (*sk).min(-ck);
                    used[*si] = true;
                    used[ci] = true;
                    changed = true;
                    let t_fn = if *is_hyp {
                        a.tanh(*arg)?
                    } else {
                        a.tan(*arg)?
                    };
                    let tk = a.intern_int(take)?;
                    out_parts.push(a.pow(t_fn, tk)?);
                    if *sk > take {
                        let rem = a.intern_int(*sk - take)?;
                        out_parts.push(a.pow(pts[*si].base, rem)?);
                    }
                    if -ck > take {
                        let rem = a.intern_int(ck + take)?;
                        out_parts.push(a.pow(pts[ci].base, rem)?);
                    }
                }
            }
        }
        if !changed {
            return Ok(id);
        }
        for (i, p) in pts.iter().enumerate() {
            if !used[i] {
                out_parts.push(if num::is_exact_one(a, p.exp) {
                    p.base
                } else {
                    a.pow(p.base, p.exp)?
                });
            }
        }
        Ok(a.mul_many(&out_parts)?)
    })
}

/// TR5: `sin(u)^2 -> 1 - cos(u)^2` and `sinh(u)^2 -> cosh(u)^2 - 1` (for even positive powers `2*k`).
pub fn tr5(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    tr56_inner(arena, root, false)
}

/// TR6: `cos(u)^2 -> 1 - sin(u)^2` and `cosh(u)^2 -> 1 + sinh(u)^2` (for even positive powers `2*k`).
pub fn tr6(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    tr56_inner(arena, root, true)
}

fn tr56_inner(arena: &mut Arena, root: ExprId, replace_cos: bool) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
        let ExprNode::Pow { base, exp } = *a.node(id) else {
            return Ok(id);
        };
        let Some(k) = num::as_i64(a, exp) else {
            return Ok(id);
        };
        if k < 2 {
            return Ok(id);
        }
        let pairs = k / 2;
        let rem = k % 2;
        let two = a.intern_int(2)?;
        let one = a.intern_int(1)?;
        let repl_sq = match *a.node(base) {
            ExprNode::UnaryFn {
                op: UnaryOp::Sin,
                arg,
            } if !replace_cos => {
                let c = a.cos(arg)?;
                let c2 = a.pow(c, two)?;
                a.sub(one, c2)?
            }
            ExprNode::UnaryFn {
                op: UnaryOp::Cos,
                arg,
            } if replace_cos => {
                let s = a.sin(arg)?;
                let s2 = a.pow(s, two)?;
                a.sub(one, s2)?
            }
            ExprNode::UnaryFn {
                op: UnaryOp::Sinh,
                arg,
            } if !replace_cos => {
                let c = a.cosh(arg)?;
                let c2 = a.pow(c, two)?;
                a.sub(c2, one)?
            }
            ExprNode::UnaryFn {
                op: UnaryOp::Cosh,
                arg,
            } if replace_cos => {
                let s = a.sinh(arg)?;
                let s2 = a.pow(s, two)?;
                a.add(one, s2)?
            }
            _ => return Ok(id),
        };
        let p_id = a.intern_int(pairs)?;
        let body = a.pow(repl_sq, p_id)?;
        if rem == 0 {
            Ok(body)
        } else {
            Ok(a.mul(base, body)?)
        }
    })
}

/// TR5/TR6 inside `Mul` factors as well (since `Mul.comm` holds `(sin(u), 2k)` without a `Pow` node).
fn tr56_expanded(
    arena: &mut Arena,
    root: ExprId,
    replace_cos: bool,
) -> Result<ExprId, SimplifyError> {
    let rewritten = bottom_up(arena, root, |a, id| match *a.node(id) {
        ExprNode::Pow { .. } => tr56_inner(a, id, replace_cos),
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            if !noncomm.is_empty() {
                return Ok(id);
            }
            let pts = a.pow_terms(comm).to_vec();
            let mut changed = false;
            let mut parts = vec![coeff];
            for p in pts {
                if let Some(k) = num::as_i64(a, p.exp)
                    && k >= 2
                {
                    let pow_id = a.pow(p.base, p.exp)?;
                    let r = tr56_inner(a, pow_id, replace_cos)?;
                    if r != pow_id {
                        changed = true;
                    }
                    parts.push(r);
                } else {
                    parts.push(if num::is_exact_one(a, p.exp) {
                        p.base
                    } else {
                        a.pow(p.base, p.exp)?
                    });
                }
            }
            if changed {
                Ok(a.mul_many(&parts)?)
            } else {
                Ok(id)
            }
        }
        _ => Ok(id),
    })?;
    Ok(expand(arena, rewritten)?)
}

/// TR7: `cos(u)^2 -> (1 + cos(2*u))/2`, `cosh(u)^2 -> (1 + cosh(2*u))/2`.
pub fn tr7(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
        let ExprNode::Pow { base, exp } = *a.node(id) else {
            return Ok(id);
        };
        if num::as_i64(a, exp) != Some(2) {
            return Ok(id);
        }
        let two = a.intern_int(2)?;
        let half = a.intern_rat(1, 2)?;
        let one = a.intern_int(1)?;
        match *a.node(base) {
            ExprNode::UnaryFn {
                op: UnaryOp::Cos,
                arg,
            } => {
                let u2 = a.mul(two, arg)?;
                let c2 = a.cos(u2)?;
                let s = a.add(one, c2)?;
                Ok(a.mul(half, s)?)
            }
            ExprNode::UnaryFn {
                op: UnaryOp::Sin,
                arg,
            } => {
                let u2 = a.mul(two, arg)?;
                let c2 = a.cos(u2)?;
                let s = a.sub(one, c2)?;
                Ok(a.mul(half, s)?)
            }
            _ => Ok(id),
        }
    })
}

/// Extracts `(coeff, trig_kind, arg)` if `id` is `c * sin/cos/sinh/cosh(arg)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
enum TKind {
    Sin,
    Cos,
    Sinh,
    Cosh,
}

fn as_trig_factor(arena: &Arena, id: ExprId) -> Option<(TKind, ExprId)> {
    match *arena.node(id) {
        ExprNode::UnaryFn {
            op: UnaryOp::Sin,
            arg,
        } => Some((TKind::Sin, arg)),
        ExprNode::UnaryFn {
            op: UnaryOp::Cos,
            arg,
        } => Some((TKind::Cos, arg)),
        ExprNode::UnaryFn {
            op: UnaryOp::Sinh,
            arg,
        } => Some((TKind::Sinh, arg)),
        ExprNode::UnaryFn {
            op: UnaryOp::Cosh,
            arg,
        } => Some((TKind::Cosh, arg)),
        _ => None,
    }
}

/// Extracts `(rest_factors_key, k1, a1, k2, a2)` for a term containing a pair of unit-power trig factors.
fn decompose_trig_pair(
    arena: &mut Arena,
    coeff: ExprId,
    term: ExprId,
) -> Result<Vec<(ExprId, ExprId, TKind, ExprId, TKind, ExprId)>, SimplifyError> {
    let ExprNode::Mul {
        coeff: mc,
        comm,
        noncomm,
    } = *arena.node(term)
    else {
        return Ok(Vec::new());
    };
    if !noncomm.is_empty() {
        return Ok(Vec::new());
    }
    let full_c = arena.mul(coeff, mc)?;
    let pts = arena.pow_terms(comm).to_vec();
    let mut unit_trigs = Vec::new();
    for (i, p) in pts.iter().enumerate() {
        if num::is_exact_one(arena, p.exp)
            && let Some((k, arg)) = as_trig_factor(arena, p.base)
        {
            unit_trigs.push((i, k, arg));
        }
    }
    if unit_trigs.len() < 2 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for p1 in 0..unit_trigs.len() {
        for p2 in (p1 + 1)..unit_trigs.len() {
            let (i1, k1, a1) = unit_trigs[p1];
            let (i2, k2, a2) = unit_trigs[p2];
            let mut rest = Vec::new();
            for (i, p) in pts.iter().enumerate() {
                if i != i1 && i != i2 {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            let rest_id = if rest.is_empty() {
                arena.intern_int(1)?
            } else {
                arena.mul_many(&rest)?
            };
            out.push((rest_id, full_c, k1, a1, k2, a2));
        }
    }
    Ok(out)
}

/// TR10i: contracts angle-addition/subtraction sums:
/// - `c*sin(a)*cos(b) ± c*cos(a)*sin(b) -> c*sin(a ± b)`
/// - `c*cos(a)*cos(b) ∓ c*sin(a)*sin(b) -> c*cos(a ± b)`
/// (and hyperbolic `sinh`/`cosh` analogs).
pub fn tr10i(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
        let ExprNode::Add { coeff, terms } = *a.node(id) else {
            return Ok(id);
        };
        let ts = a.add_terms(terms).to_vec();
        if ts.len() < 2 {
            return Ok(id);
        }
        let mut used = vec![false; ts.len()];
        let mut new_terms: Vec<ExprId> = Vec::new();
        let mut any_changed = false;

        // Precompute trig-pair decompositions for each additive term.
        let mut decomps = Vec::with_capacity(ts.len());
        for t in &ts {
            decomps.push(decompose_trig_pair(a, t.coeff, t.term)?);
        }

        for i in 0..ts.len() {
            if used[i] {
                continue;
            }
            let mut matched = false;
            for &(rest_i, ci, k1i, a1i, k2i, a2i) in &decomps[i] {
                if matched {
                    break;
                }
                for j in (i + 1)..ts.len() {
                    if used[j] || matched {
                        continue;
                    }
                    for &(rest_j, cj, k1j, a1j, k2j, a2j) in &decomps[j] {
                        if rest_i != rest_j {
                            continue;
                        }
                        let same_c = ci == cj;
                        let neg_c = a.add(ci, cj)? == a.intern_int(0)?;
                        if !same_c && !neg_c {
                            continue;
                        }
                        let sgn = if same_c { 1i8 } else { -1i8 };
                        let contracted = try_contract_pair(a, k1i, a1i, k2i, a2i, k1j, a1j, k2j, a2j, sgn)?;
                        if let Some(trig_sum) = contracted {
                            let part = a.mul_many(&[ci, rest_i, trig_sum])?;
                            new_terms.push(part);
                            used[i] = true;
                            used[j] = true;
                            matched = true;
                            any_changed = true;
                            break;
                        }
                    }
                }
            }
        }

        if !any_changed {
            return Ok(id);
        }
        if !num::is_any_zero(a, coeff) {
            new_terms.push(coeff);
        }
        for (i, t) in ts.iter().enumerate() {
            if !used[i] {
                new_terms.push(a.mul(t.coeff, t.term)?);
            }
        }
        Ok(a.add_many(&new_terms)?)
    })
}

#[allow(clippy::too_many_arguments)]
fn try_contract_pair(
    arena: &mut Arena,
    k1i: TKind,
    a1i: ExprId,
    k2i: TKind,
    a2i: ExprId,
    k1j: TKind,
    a1j: ExprId,
    k2j: TKind,
    a2j: ExprId,
    sgn: i8,
) -> Result<Option<ExprId>, SimplifyError> {
    use TKind::*;
    // Normalize `(k1, a1)` and `(k2, a2)` ordering for matching.
    let eq_args = |x1, x2, y1, y2| (x1 == y1 && x2 == y2) || (x1 == y2 && x2 == y1);
    match (k1i, k2i, k1j, k2j) {
        // sin(a)*cos(b) ± cos(a)*sin(b) -> sin(a ± b)
        (Sin, Cos, Sin, Cos) | (Sin, Cos, Cos, Sin) => {
            let (sa, sb) = (a1i, a2i);
            let (sb2, sa2) = if k1j == Sin { (a1j, a2j) } else { (a2j, a1j) };
            if sa == sa2 && sb == sb2 {
                let arg = if sgn > 0 {
                    arena.add(sa, sb)?
                } else {
                    arena.sub(sa, sb)?
                };
                return Ok(Some(arena.sin(arg)?));
            }
        }
        (Cos, Sin, Sin, Cos) | (Cos, Sin, Cos, Sin) => {
            let (sb, sa) = (a1i, a2i);
            let (sa2, sb2) = if k1j == Sin { (a1j, a2j) } else { (a2j, a1j) };
            if sa == sb2 && sb == sa2 {
                let arg = if sgn > 0 {
                    arena.add(sa, sb)?
                } else {
                    arena.sub(sa, sb)?
                };
                return Ok(Some(arena.sin(arg)?));
            }
        }
        // cos(a)*cos(b) ± sin(a)*sin(b) -> cos(a ∓ b)
        (Cos, Cos, Sin, Sin) if eq_args(a1i, a2i, a1j, a2j) => {
            let arg = if sgn > 0 {
                arena.sub(a1i, a2i)?
            } else {
                arena.add(a1i, a2i)?
            };
            return Ok(Some(arena.cos(arg)?));
        }
        (Sin, Sin, Cos, Cos) if eq_args(a1i, a2i, a1j, a2j) => {
            let arg = if sgn > 0 {
                arena.sub(a1i, a2i)?
            } else {
                arena.add(a1i, a2i)?
            };
            let c = arena.cos(arg)?;
            return Ok(Some(if sgn > 0 { c } else { arena.neg(c)? }));
        }
        // Hyperbolic: sinh(a)*cosh(b) ± cosh(a)*sinh(b) -> sinh(a ± b)
        (Sinh, Cosh, Sinh, Cosh) | (Sinh, Cosh, Cosh, Sinh) => {
            let (sa, sb) = (a1i, a2i);
            let (sa2, sb2) = if k1j == Sinh { (a1j, a2j) } else { (a2j, a1j) };
            if sa == sb2 && sb == sa2 {
                let arg = if sgn > 0 {
                    arena.add(sa, sb)?
                } else {
                    arena.sub(sa, sb)?
                };
                return Ok(Some(arena.sinh(arg)?));
            }
        }
        (Cosh, Sinh, Sinh, Cosh) | (Cosh, Sinh, Cosh, Sinh) => {
            let (sb, sa) = (a1i, a2i);
            let (sa2, sb2) = if k1j == Sinh { (a1j, a2j) } else { (a2j, a1j) };
            if sa == sb2 && sb == sa2 {
                let arg = if sgn > 0 {
                    arena.add(sa, sb)?
                } else {
                    arena.sub(sa, sb)?
                };
                return Ok(Some(arena.sinh(arg)?));
            }
        }
        // cosh(a)*cosh(b) ± sinh(a)*sinh(b) -> cosh(a ± b)
        (Cosh, Cosh, Sinh, Sinh) if eq_args(a1i, a2i, a1j, a2j) => {
            let arg = if sgn > 0 {
                arena.add(a1i, a2i)?
            } else {
                arena.sub(a1i, a2i)?
            };
            return Ok(Some(arena.cosh(arg)?));
        }
        (Sinh, Sinh, Cosh, Cosh) if eq_args(a1i, a2i, a1j, a2j) => {
            let arg = if sgn > 0 {
                arena.add(a1i, a2i)?
            } else {
                arena.sub(a1i, a2i)?
            };
            let c = arena.cosh(arg)?;
            return Ok(Some(if sgn > 0 { c } else { arena.neg(c)? }));
        }
        _ => {}
    }
    Ok(None)
}

/// TR11i: double-angle contractions:
/// - `2*sin(u)*cos(u) -> sin(2*u)`
/// - `cos(u)^2 - sin(u)^2 -> cos(2*u)`
/// - `2*cos(u)^2 - 1 -> cos(2*u)`, `1 - 2*sin(u)^2 -> cos(2*u)`
/// - `1 - 2*cos(u)^2 -> -cos(2*u)`, `2*sin(u)^2 - 1 -> -cos(2*u)`
/// - Hyperbolic `sinh`/`cosh` analogs.
pub fn tr11i(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
        let two = a.intern_int(2)?;
        match *a.node(id) {
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } if noncomm.is_empty() => {
                let pts = a.pow_terms(comm).to_vec();
                let mut sin_idx = None;
                let mut cos_idx = None;
                for (i, p) in pts.iter().enumerate() {
                    if num::is_exact_one(a, p.exp) {
                        if let ExprNode::UnaryFn {
                            op: UnaryOp::Sin,
                            arg,
                        } = *a.node(p.base)
                        {
                            for (j, q) in pts.iter().enumerate() {
                                if j != i
                                    && num::is_exact_one(a, q.exp)
                                    && matches!(a.node(q.base), ExprNode::UnaryFn { op: UnaryOp::Cos, arg: a2 } if *a2 == arg)
                                {
                                    sin_idx = Some((i, arg, false));
                                    cos_idx = Some(j);
                                    break;
                                }
                            }
                        }
                        if sin_idx.is_some() {
                            break;
                        }
                    }
                }
                if let (Some((si, arg, _)), Some(ci)) = (sin_idx, cos_idx) {
                    // Only contract when coeff is even integer (e.g. `2*sin(x)*cos(x) -> sin(2*x)`).
                    if let Some(c) = num::as_i64(a, coeff)
                        && c % 2 == 0
                    {
                        let half_c = a.intern_int(c / 2)?;
                        let u2 = a.mul(two, arg)?;
                        let s2 = a.sin(u2)?;
                        let mut parts = vec![half_c, s2];
                        for (i, p) in pts.iter().enumerate() {
                            if i != si && i != ci {
                                parts.push(if num::is_exact_one(a, p.exp) {
                                    p.base
                                } else {
                                    a.pow(p.base, p.exp)?
                                });
                            }
                        }
                        return Ok(a.mul_many(&parts)?);
                    }
                }
                Ok(id)
            }
            ExprNode::Add { coeff, terms } => {
                let ts = a.add_terms(terms).to_vec();
                if ts.len() == 1 {
                    let t = ts[0];
                    if let ExprNode::Pow { base, exp } = *a.node(t.term)
                        && num::as_i64(a, exp) == Some(2)
                    {
                        match *a.node(base) {
                            ExprNode::UnaryFn {
                                op: UnaryOp::Cos,
                                arg,
                            } => {
                                // `2*cos(u)^2 - 1 -> cos(2*u)`, `1 - 2*cos(u)^2 -> -cos(2*u)`
                                if num::as_i64(a, t.coeff) == Some(2)
                                    && num::as_i64(a, coeff) == Some(-1)
                                {
                                    let u2 = a.mul(two, arg)?;
                                    return Ok(a.cos(u2)?);
                                }
                                if num::as_i64(a, t.coeff) == Some(-2)
                                    && num::as_i64(a, coeff) == Some(1)
                                {
                                    let u2 = a.mul(two, arg)?;
                                    let c2 = a.cos(u2)?;
                                    return Ok(a.neg(c2)?);
                                }
                            }
                            ExprNode::UnaryFn {
                                op: UnaryOp::Sin,
                                arg,
                            } => {
                                if num::as_i64(a, t.coeff) == Some(-2)
                                    && num::as_i64(a, coeff) == Some(1)
                                {
                                    let u2 = a.mul(two, arg)?;
                                    return Ok(a.cos(u2)?);
                                }
                                if num::as_i64(a, t.coeff) == Some(2)
                                    && num::as_i64(a, coeff) == Some(-1)
                                {
                                    let u2 = a.mul(two, arg)?;
                                    let c2 = a.cos(u2)?;
                                    return Ok(a.neg(c2)?);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if ts.len() == 2 && num::is_any_zero(a, coeff) {
                    let (t0, t1) = (ts[0], ts[1]);
                    if let (
                        ExprNode::Pow { base: b0, exp: e0 },
                        ExprNode::Pow { base: b1, exp: e1 },
                    ) = (*a.node(t0.term), *a.node(t1.term))
                        && num::as_i64(a, e0) == Some(2)
                        && num::as_i64(a, e1) == Some(2)
                    {
                        let neg_t1 = a.neg(t1.coeff)?;
                        if t0.coeff == neg_t1 {
                            match (*a.node(b0), *a.node(b1)) {
                                (
                                    ExprNode::UnaryFn {
                                        op: UnaryOp::Cos,
                                        arg: u0,
                                    },
                                    ExprNode::UnaryFn {
                                        op: UnaryOp::Sin,
                                        arg: u1,
                                    },
                                ) if u0 == u1 => {
                                    let u2 = a.mul(two, u0)?;
                                    let c2 = a.cos(u2)?;
                                    return Ok(a.mul(t0.coeff, c2)?);
                                }
                                (
                                    ExprNode::UnaryFn {
                                        op: UnaryOp::Sin,
                                        arg: u0,
                                    },
                                    ExprNode::UnaryFn {
                                        op: UnaryOp::Cos,
                                        arg: u1,
                                    },
                                ) if u0 == u1 => {
                                    let u2 = a.mul(two, u0)?;
                                    let c2 = a.cos(u2)?;
                                    let nc = a.neg(c2)?;
                                    return Ok(a.mul(t0.coeff, nc)?);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Ok(id)
            }
            _ => Ok(id),
        }
    })
}

/// TR12i: `(tan(a) ± tan(b)) / (1 ∓ tan(a)*tan(b)) -> tan(a ± b)` (and `tanh` analog).
pub fn tr12i(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
        if !matches!(a.node(id), ExprNode::Mul { .. } | ExprNode::Pow { .. }) {
            return Ok(id);
        }
        let (num_e, den_e) = split_fraction(a, id)?;
        if num::is_exact_one(a, den_e) {
            return Ok(id);
        }
        let ExprNode::Add {
            coeff: nc,
            terms: nterms,
        } = *a.node(num_e)
        else {
            return Ok(id);
        };
        let ExprNode::Add {
            coeff: dc,
            terms: dterms,
        } = *a.node(den_e)
        else {
            return Ok(id);
        };
        if !num::is_any_zero(a, nc) || nterms.len != 2 || dterms.len != 1 {
            return Ok(id);
        }
        let nt = a.add_terms(nterms).to_vec();
        let dt = a.add_terms(dterms)[0];
        let (c0, t0) = (nt[0].coeff, nt[0].term);
        let (c1, t1) = (nt[1].coeff, nt[1].term);

        // Extract `tan`/`tanh` arguments from numerator terms.
        let (is_hyp, a_arg, b_arg, n_sgn) = match (*a.node(t0), *a.node(t1)) {
            (
                ExprNode::UnaryFn {
                    op: UnaryOp::Tan,
                    arg: u,
                },
                ExprNode::UnaryFn {
                    op: UnaryOp::Tan,
                    arg: v,
                },
            ) => (false, u, v, if c0 == c1 { 1i8 } else if a.add(c0, c1)? == a.intern_int(0)? { -1i8 } else { return Ok(id); }),
            (
                ExprNode::UnaryFn {
                    op: UnaryOp::Tanh,
                    arg: u,
                },
                ExprNode::UnaryFn {
                    op: UnaryOp::Tanh,
                    arg: v,
                },
            ) => (true, u, v, if c0 == c1 { 1i8 } else if a.add(c0, c1)? == a.intern_int(0)? { -1i8 } else { return Ok(id); }),
            _ => return Ok(id),
        };

        // Denominator must be `dc * (1 ∓ tan(a)*tan(b))` for circular, `(1 ± tanh(a)*tanh(b))` for hyperbolic.
        let expected_prod = a.mul(t0, t1)?;
        if dt.term != expected_prod {
            return Ok(id);
        }
        let expected_dt_c = if is_hyp {
            if n_sgn > 0 { dc } else { a.neg(dc)? }
        } else if n_sgn > 0 {
            a.neg(dc)?
        } else {
            dc
        };
        if dt.coeff != expected_dt_c {
            return Ok(id);
        }
        let scale = a.div(c0, dc)?;
        let arg_sum = if n_sgn > 0 {
            a.add(a_arg, b_arg)?
        } else {
            a.sub(a_arg, b_arg)?
        };
        let t_out = if is_hyp {
            a.tanh(arg_sum)?
        } else {
            a.tan(arg_sum)?
        };
        Ok(a.mul(scale, t_out)?)
    })
}

/// TRmorrie: collapses chains `cos(u)*cos(2*u)*...*cos(2^(m-1)*u)` (`m >= 2`):
/// - With `sin(u)`: `sin(2^m * u) / 2^m`
/// - Without `sin(u)`: `sin(2^m * u) / (2^m * sin(u))`
pub fn trmorrie(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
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
        let mut cos_items: Vec<(usize, ExprId, ExprId)> = Vec::new(); // (idx, base_arg, scale_mult)
        for (i, p) in pts.iter().enumerate() {
            if num::is_exact_one(a, p.exp)
                && let ExprNode::UnaryFn {
                    op: UnaryOp::Cos,
                    arg,
                } = *a.node(p.base)
            {
                let (mult, base) = split_pos_int_coeff(a, arg)?;
                cos_items.push((i, base, mult));
            }
        }
        if cos_items.len() < 2 {
            return Ok(id);
        }

        // Group cosines by `base` argument and look for power-of-2 consecutive chains.
        let mut by_base: FxHashMap<ExprId, Vec<(usize, i64)>> = FxHashMap::default();
        for (idx, base, mult_id) in cos_items {
            if let Some(m) = num::as_i64(a, mult_id)
                && m >= 1
            {
                by_base.entry(base).or_default().push((idx, m));
            }
        }

        let mut used = vec![false; pts.len()];
        let mut parts = vec![coeff];
        let mut changed = false;

        for (base, mut chain) in by_base {
            chain.sort_by_key(|&(_, m)| m);
            let mut pos = 0usize;
            while pos < chain.len() {
                let start_m = chain[pos].1;
                let mut end = pos + 1;
                let mut expected_m = start_m.checked_mul(2);
                while let Some(em) = expected_m
                    && end < chain.len()
                    && end - pos < 60
                    && chain[end].1 == em
                {
                    end += 1;
                    expected_m = em.checked_mul(2);
                }
                let len = end - pos;
                if len >= 2
                    && let Some(top_m_val) = expected_m
                {
                    for &(idx, _) in &chain[pos..end] {
                        used[idx] = true;
                    }
                    let u_id = a.intern_int(start_m)?;
                    let u = a.mul(u_id, base)?;
                    let top_m = a.intern_int(top_m_val)?;
                    let top_arg = a.mul(top_m, base)?;
                    let sin_top = a.sin(top_arg)?;
                    let denom_pow = a.intern_int(1i64 << len)?;

                    // Check if `sin(u)` is also a factor in `pts`.
                    let mut sin_u_idx = None;
                    let sin_u = a.sin(u)?;
                    for (j, p) in pts.iter().enumerate() {
                        if !used[j] && num::is_exact_one(a, p.exp) && p.base == sin_u {
                            sin_u_idx = Some(j);
                            break;
                        }
                    }
                    if let Some(sj) = sin_u_idx {
                        used[sj] = true;
                        let q = a.div(sin_top, denom_pow)?;
                        parts.push(q);
                    } else {
                        let den = a.mul(denom_pow, sin_u)?;
                        let q = a.div(sin_top, den)?;
                        parts.push(q);
                    }
                    changed = true;
                }
                pos = end;
            }
        }

        if !changed {
            return Ok(id);
        }
        for (i, p) in pts.iter().enumerate() {
            if !used[i] {
                parts.push(if num::is_exact_one(a, p.exp) {
                    p.base
                } else {
                    a.pow(p.base, p.exp)?
                });
            }
        }
        Ok(a.mul_many(&parts)?)
    })
}

fn split_pos_int_coeff(arena: &mut Arena, arg: ExprId) -> Result<(ExprId, ExprId), SimplifyError> {
    if let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(arg)
        && noncomm.is_empty()
        && let Some(k) = num::as_i64(arena, coeff)
        && k > 0
    {
        let mut rest = Vec::with_capacity(comm.len as usize);
        let pts = arena.pow_terms(comm).to_vec();
        for p in pts {
            rest.push(if num::is_exact_one(arena, p.exp) {
                p.base
            } else {
                arena.pow(p.base, p.exp)?
            });
        }
        let base = arena.mul_many(&rest)?;
        return Ok((coeff, base));
    }
    Ok((arena.intern_int(1)?, arg))
}

/// TR10: expands angle-sum trig & hyperbolic functions on 2..=4 additive terms:
/// - `sin(a + b) -> sin(a)*cos(b) + cos(a)*sin(b)`
/// - `cos(a + b) -> cos(a)*cos(b) - sin(a)*sin(b)`
/// - `tan(a + b) -> (tan(a) + tan(b)) / (1 - tan(a)*tan(b))`
/// - `sinh/cosh/tanh` hyperbolic analogs.
pub fn tr10(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
        let ExprNode::UnaryFn { op, arg } = *a.node(id) else {
            return Ok(id);
        };
        if !matches!(
            op,
            UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Tan
                | UnaryOp::Sinh
                | UnaryOp::Cosh
                | UnaryOp::Tanh
        ) {
            return Ok(id);
        }
        let ExprNode::Add { coeff, terms } = *a.node(arg) else {
            return Ok(id);
        };
        let ts = a.add_terms(terms).to_vec();
        let total = ts.len() + usize::from(!num::is_any_zero(a, coeff));
        if !(2..=4).contains(&total) {
            return Ok(id);
        }
        let mut parts = Vec::with_capacity(total);
        if !num::is_any_zero(a, coeff) {
            parts.push(coeff);
        }
        for t in ts {
            parts.push(a.mul(t.coeff, t.term)?);
        }
        expand_trig_sum(a, op, &parts)
    })
}

fn expand_trig_sum(arena: &mut Arena, op: UnaryOp, parts: &[ExprId]) -> Result<ExprId, SimplifyError> {
    if parts.len() == 1 {
        return Ok(arena.unary_fn(op, parts[0])?);
    }
    let a = parts[0];
    let b = if parts.len() == 2 {
        parts[1]
    } else {
        arena.add_many(&parts[1..])?
    };
    let one = arena.intern_int(1)?;
    match op {
        UnaryOp::Sin => {
            let sa = arena.sin(a)?;
            let ca = arena.cos(a)?;
            let sb = expand_trig_sum(arena, UnaryOp::Sin, &parts[1..])?;
            let cb = expand_trig_sum(arena, UnaryOp::Cos, &parts[1..])?;
            let t1 = arena.mul(sa, cb)?;
            let t2 = arena.mul(ca, sb)?;
            Ok(arena.add(t1, t2)?)
        }
        UnaryOp::Cos => {
            let sa = arena.sin(a)?;
            let ca = arena.cos(a)?;
            let sb = expand_trig_sum(arena, UnaryOp::Sin, &parts[1..])?;
            let cb = expand_trig_sum(arena, UnaryOp::Cos, &parts[1..])?;
            let t1 = arena.mul(ca, cb)?;
            let t2 = arena.mul(sa, sb)?;
            Ok(arena.sub(t1, t2)?)
        }
        UnaryOp::Tan => {
            let ta = arena.tan(a)?;
            let tb = expand_trig_sum(arena, UnaryOp::Tan, &parts[1..])?;
            let num = arena.add(ta, tb)?;
            let prod = arena.mul(ta, tb)?;
            let den = arena.sub(one, prod)?;
            Ok(arena.div(num, den)?)
        }
        UnaryOp::Sinh => {
            let sa = arena.sinh(a)?;
            let ca = arena.cosh(a)?;
            let sb = expand_trig_sum(arena, UnaryOp::Sinh, &parts[1..])?;
            let cb = expand_trig_sum(arena, UnaryOp::Cosh, &parts[1..])?;
            let t1 = arena.mul(sa, cb)?;
            let t2 = arena.mul(ca, sb)?;
            Ok(arena.add(t1, t2)?)
        }
        UnaryOp::Cosh => {
            let sa = arena.sinh(a)?;
            let ca = arena.cosh(a)?;
            let sb = expand_trig_sum(arena, UnaryOp::Sinh, &parts[1..])?;
            let cb = expand_trig_sum(arena, UnaryOp::Cosh, &parts[1..])?;
            let t1 = arena.mul(ca, cb)?;
            let t2 = arena.mul(sa, sb)?;
            Ok(arena.add(t1, t2)?)
        }
        UnaryOp::Tanh => {
            let ta = arena.tanh(a)?;
            let tb = expand_trig_sum(arena, UnaryOp::Tanh, &parts[1..])?;
            let num = arena.add(ta, tb)?;
            let prod = arena.mul(ta, tb)?;
            let den = arena.add(one, prod)?;
            let _ = b;
            Ok(arena.div(num, den)?)
        }
        _ => {
            let s = arena.add_many(parts)?;
            Ok(arena.unary_fn(op, s)?)
        }
    }
}

/// If `arg` has a common integer factor `2`, returns `Some(arg / 2)`.
fn extract_half_if_even(arena: &mut Arena, arg: ExprId) -> Result<Option<ExprId>, SimplifyError> {
    let two = arena.intern_int(2)?;
    match *arena.node(arg) {
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            if let Some(k) = num::as_i64(arena, coeff)
                && k != 0
                && k % 2 == 0
            {
                let half_c = arena.intern_int(k / 2)?;
                let mut parts = vec![half_c];
                for p in arena.pow_terms(comm).to_vec() {
                    parts.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
                return Ok(Some(arena.mul_many(&parts)?));
            }
            Ok(None)
        }
        ExprNode::Add { coeff, terms } => {
            if !num::is_any_zero(arena, coeff) {
                let Some(kc) = num::as_i64(arena, coeff) else {
                    return Ok(None);
                };
                if kc % 2 != 0 {
                    return Ok(None);
                }
            }
            let ts = arena.add_terms(terms).to_vec();
            for t in &ts {
                let Some(kt) = num::as_i64(arena, t.coeff) else {
                    return Ok(None);
                };
                if kt % 2 != 0 {
                    return Ok(None);
                }
            }
            Ok(Some(arena.div(arg, two)?))
        }
        _ => Ok(None),
    }
}

/// TR11: double-angle reduction for `sin(2*u)`, `cos(2*u)`, `sinh(2*u)`, `cosh(2*u)`.
pub fn tr11(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    bottom_up(arena, root, |a, id| {
        let ExprNode::UnaryFn { op, arg } = *a.node(id) else {
            return Ok(id);
        };
        if !matches!(
            op,
            UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Sinh | UnaryOp::Cosh
        ) {
            return Ok(id);
        }
        let Some(u) = extract_half_if_even(a, arg)? else {
            return Ok(id);
        };
        let two = a.intern_int(2)?;
        match op {
            UnaryOp::Sin => {
                let s = a.sin(u)?;
                let c = a.cos(u)?;
                Ok(a.mul_many(&[two, s, c])?)
            }
            UnaryOp::Cos => {
                let c = a.cos(u)?;
                let s = a.sin(u)?;
                let c2 = a.pow(c, two)?;
                let s2 = a.pow(s, two)?;
                Ok(a.sub(c2, s2)?)
            }
            UnaryOp::Sinh => {
                let s = a.sinh(u)?;
                let c = a.cosh(u)?;
                Ok(a.mul_many(&[two, s, c])?)
            }
            UnaryOp::Cosh => {
                let c = a.cosh(u)?;
                let s = a.sinh(u)?;
                let c2 = a.pow(c, two)?;
                let s2 = a.pow(s, two)?;
                Ok(a.add(c2, s2)?)
            }
            _ => Ok(id),
        }
    })
}

/// Cost-guided Fu–Zhong–Zeng (2006) trigonometric & hyperbolic simplifier.
pub fn trigsimp(arena: &mut Arena, root: ExprId) -> Result<ExprId, SimplifyError> {
    if !has_trig_or_hyp(arena, root) {
        return Ok(root);
    }
    let mut best = root;
    let mut best_m = trig_measure(arena, best);

    for _round in 0..4 {
        let start = best;

        // Candidate 1: `TRmorrie` (collapses cosine product chains).
        let c_morrie = trmorrie(arena, start)?;
        update_best(arena, c_morrie, &mut best, &mut best_m);

        // Candidate 2: `TR12i` (contracts tan/tanh angle-addition quotients).
        let c_tr12i = tr12i(arena, start)?;
        update_best(arena, c_tr12i, &mut best, &mut best_m);

        // Candidate 3: `TR10i` (contracts sin/cos/sinh/cosh angle-addition sums).
        let c_tr10i = tr10i(arena, start)?;
        update_best(arena, c_tr10i, &mut best, &mut best_m);

        // Candidate 4: `TR11i` (double-angle contraction).
        let c_tr11i = tr11i(arena, start)?;
        update_best(arena, c_tr11i, &mut best, &mut best_m);

        // Candidate 5: `TR5` (sin^2 -> 1 - cos^2) + `expand` + `TR11i`.
        let c_tr5 = tr56_expanded(arena, start, false)?;
        update_best(arena, c_tr5, &mut best, &mut best_m);
        let c_tr5_11 = tr11i(arena, c_tr5)?;
        update_best(arena, c_tr5_11, &mut best, &mut best_m);

        // Candidate 6: `TR6` (cos^2 -> 1 - sin^2) + `expand` + `TR11i`.
        let c_tr6 = tr56_expanded(arena, start, true)?;
        update_best(arena, c_tr6, &mut best, &mut best_m);
        let c_tr6_11 = tr11i(arena, c_tr6)?;
        update_best(arena, c_tr6_11, &mut best, &mut best_m);

        // Candidate 7: Rational pipeline `TR2 -> TR5/TR6 -> cancel -> TR2i`.
        let c_tr2 = tr2(arena, start)?;
        if let Ok(c_rat) = expr_cancel(arena, c_tr2) {
            update_best(arena, c_rat, &mut best, &mut best_m);
            let c_r5 = tr56_expanded(arena, c_rat, false)?;
            if let Ok(c_r5c) = expr_cancel(arena, c_r5) {
                update_best(arena, c_r5c, &mut best, &mut best_m);
                let c_r5i = tr2i(arena, c_r5c)?;
                update_best(arena, c_r5i, &mut best, &mut best_m);
            }
            let c_r6 = tr56_expanded(arena, c_rat, true)?;
            if let Ok(c_r6c) = expr_cancel(arena, c_r6) {
                update_best(arena, c_r6c, &mut best, &mut best_m);
                let c_r6i = tr2i(arena, c_r6c)?;
                update_best(arena, c_r6i, &mut best, &mut best_m);
            }
            let c_r2i = tr2i(arena, c_rat)?;
            update_best(arena, c_r2i, &mut best, &mut best_m);
        }

        // Candidate 8: Cost-gated `TR11` (double-angle) and `TR10` (angle-sum expansion).
        // Only runs `expand`/`cancel`/`TR5`/`TR6` when `TR11`/`TR10` actually rewrote something.
        if best == start {
            let c_tr11 = tr11(arena, start)?;
            if c_tr11 != start {
                update_best(arena, c_tr11, &mut best, &mut best_m);
                if let Ok(c_rat) = expr_cancel(arena, c_tr11) {
                    update_best(arena, c_rat, &mut best, &mut best_m);
                }
                let c_11_5 = tr56_expanded(arena, c_tr11, false)?;
                update_best(arena, c_11_5, &mut best, &mut best_m);
                let c_11_6 = tr56_expanded(arena, c_tr11, true)?;
                update_best(arena, c_11_6, &mut best, &mut best_m);
                let c_11_ex = expand(arena, c_tr11)?;
                update_best(arena, c_11_ex, &mut best, &mut best_m);
            }
            if best == start {
                let c_tr10 = tr10(arena, start)?;
                if c_tr10 != start {
                    update_best(arena, c_tr10, &mut best, &mut best_m);
                    if let Ok(c_rat) = expr_cancel(arena, c_tr10) {
                        update_best(arena, c_rat, &mut best, &mut best_m);
                    }
                    let c_10_ex = expand(arena, c_tr10)?;
                    update_best(arena, c_10_ex, &mut best, &mut best_m);
                    let c_10_5 = tr56_expanded(arena, c_tr10, false)?;
                    update_best(arena, c_10_5, &mut best, &mut best_m);
                    let c_10_6 = tr56_expanded(arena, c_tr10, true)?;
                    update_best(arena, c_10_6, &mut best, &mut best_m);
                }
            }
        }

        // Candidate 9: Direct `TR2i` + `TR10i` + `TR11i` on expanded form.
        if best == start {
            let ex = expand(arena, start)?;
            let c_ex_5 = tr56_expanded(arena, ex, false)?;
            update_best(arena, c_ex_5, &mut best, &mut best_m);
            let c_ex_5_11 = tr11i(arena, c_ex_5)?;
            update_best(arena, c_ex_5_11, &mut best, &mut best_m);
            let c_ex_6 = tr56_expanded(arena, ex, true)?;
            update_best(arena, c_ex_6, &mut best, &mut best_m);
            let c_ex_10 = tr10i(arena, ex)?;
            update_best(arena, c_ex_10, &mut best, &mut best_m);
        }

        if best == start {
            break;
        }
    }

    Ok(best)
}

#[inline]
fn update_best(arena: &Arena, cand: ExprId, best: &mut ExprId, best_m: &mut (usize, usize, usize)) {
    let m = trig_measure(arena, cand);
    if m < *best_m {
        *best = cand;
        *best_m = m;
    }
}
