//! Expression dependency, exact zero/simplification, interval bounds, and sign determination.

use rsym_core::{Arena, ExprId, ExprNode, MathConst, TriBool, UnaryOp, num};
use rsym_polys::{expand, expr_cancel};
use rustc_hash::FxHashSet;

use crate::error::CalculusError;

/// Iterative DAG check: returns `true` iff `var` appears anywhere in `root`.
pub fn depends_on(arena: &Arena, root: ExprId, var: ExprId) -> bool {
    if root == var {
        return true;
    }
    if arena.meta(root).is_atom() {
        return false;
    }
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if id == var {
            return true;
        }
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Int(_)
            | ExprNode::Rat { .. }
            | ExprNode::BigInt(_)
            | ExprNode::BigRat(_)
            | ExprNode::Float64(_)
            | ExprNode::Const(_)
            | ExprNode::Symbol(_) => {}
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::UnaryFn { arg, .. } => {
                stack.push(arg);
            }
            ExprNode::NaryFn { args, .. } => {
                stack.extend_from_slice(arena.expr_args(args));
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
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
        }
    }
    false
}

/// Returns `true` iff `root` contains any negative exponent (division).
pub fn has_negative_exp(arena: &Arena, root: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if num::is_negative_num(arena, exp) {
                    return true;
                }
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    if num::is_negative_num(arena, p.exp) {
                        return true;
                    }
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            _ => {}
        }
    }
    false
}

/// Simplifies a series coefficient (O(1) fast-path for bare numbers and atoms).
pub fn expr_simplify_coeff(arena: &mut Arena, e: ExprId) -> Result<ExprId, CalculusError> {
    if num::is_number(arena, e) || arena.meta(e).is_atom() {
        return Ok(e);
    }
    let ex = expand(arena, e)?;
    if num::is_number(arena, ex) || arena.meta(ex).is_atom() {
        return Ok(ex);
    }
    if has_negative_exp(arena, ex)
        && let Ok(c) = expr_cancel(arena, ex)
    {
        return Ok(c);
    }
    Ok(ex)
}

/// Tests whether `e` is identically zero using `expand` + `rsym-polys::cancel`.
pub fn expr_is_zero_exact(arena: &mut Arena, e: ExprId) -> Result<bool, CalculusError> {
    if num::is_any_zero(arena, e) {
        return Ok(true);
    }
    if num::is_number(arena, e) {
        return Ok(false);
    }
    if matches!(arena.node(e), ExprNode::Const(_) | ExprNode::Symbol(_)) {
        return Ok(false);
    }
    let ex = expand(arena, e)?;
    if num::is_any_zero(arena, ex) {
        return Ok(true);
    }
    if num::is_number(arena, ex) {
        return Ok(false);
    }
    if has_negative_exp(arena, ex)
        && let Ok(c) = expr_cancel(arena, ex)
    {
        return Ok(num::is_any_zero(arena, c));
    }
    Ok(false)
}

/// Conservative real interval evaluation for closed constant expressions (no free symbols).
/// Widens every elementary step by a small outward safety margin so sign proofs never lie.
pub fn eval_closed_interval(arena: &Arena, id: ExprId) -> Option<(f64, f64)> {
    const EPS: f64 = 1e-12;
    let widen = |lo: f64, hi: f64| -> Option<(f64, f64)> {
        if !lo.is_finite() || !hi.is_finite() {
            return None;
        }
        let m = EPS * lo.abs().max(hi.abs()).max(1.0);
        Some((lo - m, hi + m))
    };

    match *arena.node(id) {
        ExprNode::Int(_)
        | ExprNode::Rat { .. }
        | ExprNode::BigInt(_)
        | ExprNode::BigRat(_)
        | ExprNode::Float64(_) => {
            let v = num::to_f64(arena, id);
            widen(v, v)
        }
        ExprNode::Const(MathConst::Pi) => widen(std::f64::consts::PI, std::f64::consts::PI),
        ExprNode::Const(MathConst::E) => widen(std::f64::consts::E, std::f64::consts::E),
        ExprNode::Const(_) | ExprNode::Symbol(_) => None,
        ExprNode::Add { coeff, terms } => {
            let (mut lo, mut hi) = eval_closed_interval(arena, coeff)?;
            for t in arena.add_terms(terms) {
                let (cl, ch) = eval_closed_interval(arena, t.coeff)?;
                let (tl, th) = eval_closed_interval(arena, t.term)?;
                let (pl, ph) = iv_mul(cl, ch, tl, th);
                lo += pl;
                hi += ph;
            }
            widen(lo, hi)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            if !noncomm.is_empty() {
                return None;
            }
            let (mut lo, mut hi) = eval_closed_interval(arena, coeff)?;
            for p in arena.pow_terms(comm) {
                let (bl, bh) = eval_closed_interval(arena, p.base)?;
                let (el, eh) = eval_closed_interval(arena, p.exp)?;
                let (pl, ph) = iv_pow(bl, bh, el, eh)?;
                let (nl, nh) = iv_mul(lo, hi, pl, ph);
                lo = nl;
                hi = nh;
            }
            widen(lo, hi)
        }
        ExprNode::Pow { base, exp } => {
            let (bl, bh) = eval_closed_interval(arena, base)?;
            let (el, eh) = eval_closed_interval(arena, exp)?;
            let (pl, ph) = iv_pow(bl, bh, el, eh)?;
            widen(pl, ph)
        }
        ExprNode::UnaryFn { op, arg } => {
            let (al, ah) = eval_closed_interval(arena, arg)?;
            match op {
                UnaryOp::Exp => widen(al.exp(), ah.exp()),
                UnaryOp::Log => {
                    if al <= 0.0 {
                        return None;
                    }
                    widen(al.ln(), ah.ln())
                }
                UnaryOp::Atan => widen(al.atan(), ah.atan()),
                UnaryOp::Sinh => widen(al.sinh(), ah.sinh()),
                UnaryOp::Tanh => widen(al.tanh(), ah.tanh()),
                UnaryOp::Cosh => {
                    let lo = if al <= 0.0 && ah >= 0.0 {
                        1.0
                    } else {
                        al.cosh().min(ah.cosh())
                    };
                    widen(lo, al.cosh().max(ah.cosh()))
                }
                UnaryOp::Abs => {
                    let lo = if al <= 0.0 && ah >= 0.0 {
                        0.0
                    } else {
                        al.abs().min(ah.abs())
                    };
                    widen(lo, al.abs().max(ah.abs()))
                }
                UnaryOp::Sin => {
                    if ah - al < 1e-6 {
                        let mid = 0.5 * (al + ah);
                        let r = 0.5 * (ah - al);
                        widen(mid.sin() - r, mid.sin() + r)
                    } else {
                        Some((-1.0, 1.0))
                    }
                }
                UnaryOp::Cos => {
                    if ah - al < 1e-6 {
                        let mid = 0.5 * (al + ah);
                        let r = 0.5 * (ah - al);
                        widen(mid.cos() - r, mid.cos() + r)
                    } else {
                        Some((-1.0, 1.0))
                    }
                }
                UnaryOp::Tan => {
                    let k0 = ((al + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI).floor();
                    let k1 = ((ah + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI).floor();
                    if k0 == k1 && ah - al < 1.0 {
                        widen(al.tan(), ah.tan())
                    } else {
                        None
                    }
                }
                UnaryOp::Asin => {
                    if al < -1.0 || ah > 1.0 {
                        return None;
                    }
                    widen(al.asin(), ah.asin())
                }
                UnaryOp::Acos => {
                    if al < -1.0 || ah > 1.0 {
                        return None;
                    }
                    widen(ah.acos(), al.acos())
                }
                UnaryOp::Sign => {
                    if al > 0.0 {
                        Some((1.0, 1.0))
                    } else if ah < 0.0 {
                        Some((-1.0, -1.0))
                    } else {
                        Some((-1.0, 1.0))
                    }
                }
            }
        }
        ExprNode::NaryFn { .. } => None,
    }
}

fn iv_mul(al: f64, ah: f64, bl: f64, bh: f64) -> (f64, f64) {
    let p1 = al * bl;
    let p2 = al * bh;
    let p3 = ah * bl;
    let p4 = ah * bh;
    (p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4))
}

fn iv_pow(bl: f64, bh: f64, el: f64, eh: f64) -> Option<(f64, f64)> {
    if el == eh && el.fract() == 0.0 && el.abs() <= 64.0 {
        let k = el as i32;
        if k == 0 {
            return Some((1.0, 1.0));
        }
        if k < 0 && bl <= 0.0 && bh >= 0.0 {
            return None;
        }
        if k > 0 && k % 2 == 0 {
            let a = bl.powi(k);
            let b = bh.powi(k);
            let lo = if bl <= 0.0 && bh >= 0.0 {
                0.0
            } else {
                a.min(b)
            };
            return Some((lo, a.max(b)));
        }
        let a = bl.powi(k);
        let b = bh.powi(k);
        return Some((a.min(b), a.max(b)));
    }
    if bl <= 0.0 {
        return None;
    }
    let c1 = (el * bl.ln()).exp();
    let c2 = (el * bh.ln()).exp();
    let c3 = (eh * bl.ln()).exp();
    let c4 = (eh * bh.ln()).exp();
    Some((
        c1.min(c2).min(c3).min(c4),
        c1.max(c2).max(c3).max(c4),
    ))
}

/// Determines the exact sign of a constant/parametric real expression: `Some(-1 | 0 | 1)` or `None`.
pub fn determine_sign(arena: &mut Arena, e: ExprId) -> Result<Option<i8>, CalculusError> {
    if num::is_number(arena, e) {
        if num::is_any_zero(arena, e) {
            return Ok(Some(0));
        }
        return Ok(Some(if num::is_negative_num(arena, e) { -1 } else { 1 }));
    }
    match *arena.node(e) {
        ExprNode::Const(MathConst::Pi | MathConst::E | MathConst::Inf) => return Ok(Some(1)),
        ExprNode::Const(MathConst::NegInf) => return Ok(Some(-1)),
        ExprNode::Const(MathConst::I | MathConst::Zoo | MathConst::NaN) => return Ok(None),
        _ => {}
    }
    if arena.is_zero(e) == TriBool::True {
        return Ok(Some(0));
    }
    if arena.is_positive(e) == TriBool::True {
        return Ok(Some(1));
    }
    if arena.is_negative(e) == TriBool::True {
        return Ok(Some(-1));
    }

    match *arena.node(e) {
        ExprNode::UnaryFn { op, arg } => match op {
            UnaryOp::Exp => {
                if arena.is_real(arg) == TriBool::True {
                    return Ok(Some(1));
                }
            }
            UnaryOp::Log => {
                if determine_sign(arena, arg)? == Some(1) {
                    let one = arena.intern_int(1)?;
                    let diff_raw = arena.sub(arg, one)?;
                    let diff = expr_simplify_coeff(arena, diff_raw)?;
                    return determine_sign(arena, diff);
                }
            }
            UnaryOp::Abs => {
                if let Some(s) = determine_sign(arena, arg)? {
                    return Ok(Some(if s == 0 { 0 } else { 1 }));
                }
            }
            UnaryOp::Sign => return determine_sign(arena, arg),
            _ => {}
        },
        ExprNode::Pow { base, exp } => {
            let bs = determine_sign(arena, base)?;
            if bs == Some(1) && arena.is_real(exp) == TriBool::True {
                return Ok(Some(1));
            }
            if bs == Some(-1)
                && let Some(k) = num::as_i64(arena, exp)
            {
                return Ok(Some(if (k & 1) == 0 { 1 } else { -1 }));
            }
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let mut s = match determine_sign(arena, coeff)? {
                Some(v) => v,
                None => return Ok(None),
            };
            let pts = arena.pow_terms(comm).to_vec();
            for p in pts {
                let fac = if num::is_exact_one(arena, p.exp) {
                    p.base
                } else {
                    arena.pow(p.base, p.exp)?
                };
                match determine_sign(arena, fac)? {
                    Some(0) => return Ok(Some(0)),
                    Some(v) => s *= v,
                    None => return Ok(None),
                }
            }
            return Ok(Some(s));
        }
        ExprNode::Add { coeff, terms } => {
            let mut overall: Option<i8> = None;
            let mut unknown = false;
            if !num::is_any_zero(arena, coeff) {
                let cs = if num::is_negative_num(arena, coeff) {
                    -1
                } else {
                    1
                };
                overall = Some(cs);
            }
            let ts = arena.add_terms(terms).to_vec();
            for t in ts {
                let c_s = if num::is_negative_num(arena, t.coeff) {
                    -1
                } else {
                    1
                };
                match determine_sign(arena, t.term)? {
                    Some(0) => {}
                    Some(ts_val) => {
                        let term_s = c_s * ts_val;
                        match overall {
                            None => overall = Some(term_s),
                            Some(prev) if prev == term_s => {}
                            Some(_) => {
                                unknown = true;
                                break;
                            }
                        }
                    }
                    None => {
                        unknown = true;
                        break;
                    }
                }
            }
            if !unknown && let Some(s) = overall {
                return Ok(Some(s));
            }
        }
        _ => {}
    }

    if let Some((lo, hi)) = eval_closed_interval(arena, e) {
        if lo > 0.0 {
            return Ok(Some(1));
        }
        if hi < 0.0 {
            return Ok(Some(-1));
        }
    }
    Ok(None)
}
