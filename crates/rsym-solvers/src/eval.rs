//! Complex/real numeric evaluation, free-symbol helpers, and expression verification.

use std::cmp::Ordering;

use rsym_core::{Arena, ExprId, ExprNode, MathConst, NaryOp, TriBool, UnaryOp, num};
use rsym_polys::dup::bridge::expr_to_dup_qq;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::real_roots::eval_rootof_f64;

#[inline]
pub fn c_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 + b.0, a.1 + b.1)
}

#[inline]
pub fn c_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 - b.0, a.1 - b.1)
}

#[inline]
pub fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
pub fn c_div(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    let denom = b.0 * b.0 + b.1 * b.1;
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    Some(((a.0 * b.0 + a.1 * b.1) / denom, (a.1 * b.0 - a.0 * b.1) / denom))
}

#[inline]
pub fn c_abs(a: (f64, f64)) -> f64 {
    a.0.hypot(a.1)
}

#[inline]
pub fn c_exp(z: (f64, f64)) -> (f64, f64) {
    let r = z.0.exp();
    (r * z.1.cos(), r * z.1.sin())
}

#[inline]
pub fn c_log(z: (f64, f64)) -> Option<(f64, f64)> {
    let r = c_abs(z);
    if r == 0.0 || !r.is_finite() {
        return None;
    }
    Some((r.ln(), z.1.atan2(z.0)))
}

#[inline]
pub fn c_sqrt(z: (f64, f64)) -> (f64, f64) {
    let r = c_abs(z);
    if r == 0.0 {
        return (0.0, 0.0);
    }
    let re = ((r + z.0) * 0.5).max(0.0).sqrt();
    let im = ((r - z.0) * 0.5).max(0.0).sqrt();
    let im = if z.1 < 0.0 { -im } else { im };
    (re, im)
}

pub fn c_pow(base: (f64, f64), exp: (f64, f64)) -> Option<(f64, f64)> {
    // Integer exponent fast path (exact & avoids branch cuts).
    if exp.1 == 0.0 && exp.0.fract() == 0.0 && exp.0.abs() <= 256.0 {
        let mut n = exp.0 as i64;
        if n == 0 {
            return Some((1.0, 0.0));
        }
        let inv = n < 0;
        if inv {
            n = -n;
        }
        let mut acc = (1.0, 0.0);
        let mut b = base;
        while n > 0 {
            if (n & 1) == 1 {
                acc = c_mul(acc, b);
            }
            n >>= 1;
            if n > 0 {
                b = c_mul(b, b);
            }
        }
        return if inv { c_div((1.0, 0.0), acc) } else { Some(acc) };
    }
    if base.0 == 0.0 && base.1 == 0.0 {
        return if exp.0 > 0.0 {
            Some((0.0, 0.0))
        } else {
            None
        };
    }
    if exp.0 == 0.5 && exp.1 == 0.0 {
        return Some(c_sqrt(base));
    }
    let ln_b = c_log(base)?;
    let prod = c_mul(exp, ln_b);
    let out = c_exp(prod);
    if out.0.is_finite() && out.1.is_finite() {
        Some(out)
    } else {
        None
    }
}

pub fn c_sin(z: (f64, f64)) -> (f64, f64) {
    (z.0.sin() * z.1.cosh(), z.0.cos() * z.1.sinh())
}

pub fn c_cos(z: (f64, f64)) -> (f64, f64) {
    (z.0.cos() * z.1.cosh(), -z.0.sin() * z.1.sinh())
}

pub fn c_sinh(z: (f64, f64)) -> (f64, f64) {
    (z.0.sinh() * z.1.cos(), z.0.cosh() * z.1.sin())
}

pub fn c_cosh(z: (f64, f64)) -> (f64, f64) {
    (z.0.cosh() * z.1.cos(), z.0.sinh() * z.1.sin())
}

/// Evaluates `root` to a finite complex `f64` pair `(re, im)` iteratively (stack-safe).
/// Handles `NaryOp::RootOf` automatically via certified VCA isolation.
pub fn eval_complex_f64(
    arena: &Arena,
    root: ExprId,
    env: &FxHashMap<ExprId, (f64, f64)>,
) -> Option<(f64, f64)> {
    let mut memo: FxHashMap<ExprId, (f64, f64)> = FxHashMap::default();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];

    while let Some((id, visited)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if let Some(&val) = env.get(&id) {
            memo.insert(id, val);
            continue;
        }
        if !visited {
            match *arena.node(id) {
                ExprNode::Int(_)
                | ExprNode::Rat { .. }
                | ExprNode::BigInt(_)
                | ExprNode::BigRat(_)
                | ExprNode::Float64(_) => {
                    let v = num::to_f64(arena, id);
                    if !v.is_finite() {
                        return None;
                    }
                    memo.insert(id, (v, 0.0));
                }
                ExprNode::Const(c) => {
                    let z = match c {
                        MathConst::Pi => (std::f64::consts::PI, 0.0),
                        MathConst::E => (std::f64::consts::E, 0.0),
                        MathConst::I => (0.0, 1.0),
                        _ => return None,
                    };
                    memo.insert(id, z);
                }
                ExprNode::Symbol(_) => return None,
                ExprNode::NaryFn {
                    op: NaryOp::RootOf,
                    args,
                } => {
                    let sl = arena.expr_args(args);
                    if sl.len() != 3 {
                        return None;
                    }
                    let idx = num::as_i64(arena, sl[2])? as usize;
                    let (p_qq, _) = expr_to_dup_qq(arena, sl[0], Some(sl[1])).ok()?;
                    let (_, prim) = p_qq.num.primitive_part();
                    let v = eval_rootof_f64(&prim, idx)?;
                    memo.insert(id, (v, 0.0));
                }
                ExprNode::Pow { base, exp } => {
                    stack.push((id, true));
                    stack.push((base, false));
                    stack.push((exp, false));
                }
                ExprNode::UnaryFn { arg, .. } => {
                    stack.push((id, true));
                    stack.push((arg, false));
                }
                ExprNode::NaryFn { op, args } => {
                    match op {
                        NaryOp::Atan2 | NaryOp::Min | NaryOp::Max => {
                            stack.push((id, true));
                            for &a in arena.expr_args(args) {
                                stack.push((a, false));
                            }
                        }
                        _ => return None,
                    }
                }
                ExprNode::Add { coeff, terms } => {
                    stack.push((id, true));
                    stack.push((coeff, false));
                    for t in arena.add_terms(terms) {
                        stack.push((t.coeff, false));
                        stack.push((t.term, false));
                    }
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    if !noncomm.is_empty() {
                        return None;
                    }
                    stack.push((id, true));
                    stack.push((coeff, false));
                    for p in arena.pow_terms(comm) {
                        stack.push((p.base, false));
                        stack.push((p.exp, false));
                    }
                }
            }
            continue;
        }

        let z = match *arena.node(id) {
            ExprNode::Pow { base, exp } => c_pow(memo[&base], memo[&exp])?,
            ExprNode::UnaryFn { op, arg } => {
                let a = memo[&arg];
                match op {
                    UnaryOp::Sin => c_sin(a),
                    UnaryOp::Cos => c_cos(a),
                    UnaryOp::Tan => c_div(c_sin(a), c_cos(a))?,
                    UnaryOp::Exp => c_exp(a),
                    UnaryOp::Log => c_log(a)?,
                    UnaryOp::Abs => (c_abs(a), 0.0),
                    UnaryOp::Sinh => c_sinh(a),
                    UnaryOp::Cosh => c_cosh(a),
                    UnaryOp::Tanh => c_div(c_sinh(a), c_cosh(a))?,
                    UnaryOp::Asin => {
                        // -I * log(I*a + sqrt(1 - a^2))
                        let ia = (-a.1, a.0);
                        let s = c_sqrt(c_sub((1.0, 0.0), c_mul(a, a)));
                        let l = c_log(c_add(ia, s))?;
                        (l.1, -l.0)
                    }
                    UnaryOp::Acos => {
                        let ia = (-a.1, a.0);
                        let s = c_sqrt(c_sub((1.0, 0.0), c_mul(a, a)));
                        let l = c_log(c_add(ia, s))?;
                        (std::f64::consts::FRAC_PI_2 - l.1, l.0)
                    }
                    UnaryOp::Atan => {
                        // (I/2) * log((I + a) / (I - a))
                        let num_z = c_add((0.0, 1.0), a);
                        let den_z = c_sub((0.0, 1.0), a);
                        let q = c_div(num_z, den_z)?;
                        let l = c_log(q)?;
                        (-0.5 * l.1, 0.5 * l.0)
                    }
                    UnaryOp::Sign => {
                        let r = c_abs(a);
                        if r == 0.0 { (0.0, 0.0) } else { (a.0 / r, a.1 / r) }
                    }
                }
            }
            ExprNode::NaryFn { op, args } => {
                let sl = arena.expr_args(args);
                match op {
                    NaryOp::Atan2 if sl.len() == 2 => {
                        let y = memo[&sl[0]];
                        let x = memo[&sl[1]];
                        if y.1.abs() > 1e-12 || x.1.abs() > 1e-12 {
                            return None;
                        }
                        (y.0.atan2(x.0), 0.0)
                    }
                    NaryOp::Min => {
                        let mut m = f64::INFINITY;
                        for &a in sl {
                            let za = memo[&a];
                            if za.1.abs() > 1e-12 {
                                return None;
                            }
                            m = m.min(za.0);
                        }
                        (m, 0.0)
                    }
                    NaryOp::Max => {
                        let mut m = f64::NEG_INFINITY;
                        for &a in sl {
                            let za = memo[&a];
                            if za.1.abs() > 1e-12 {
                                return None;
                            }
                            m = m.max(za.0);
                        }
                        (m, 0.0)
                    }
                    _ => return None,
                }
            }
            ExprNode::Add { coeff, terms } => {
                let mut acc = memo[&coeff];
                for t in arena.add_terms(terms) {
                    acc = c_add(acc, c_mul(memo[&t.coeff], memo[&t.term]));
                }
                acc
            }
            ExprNode::Mul { coeff, comm, .. } => {
                let mut acc = memo[&coeff];
                for p in arena.pow_terms(comm) {
                    acc = c_mul(acc, c_pow(memo[&p.base], memo[&p.exp])?);
                }
                acc
            }
            _ => unreachable!(),
        };
        if !z.0.is_finite() || !z.1.is_finite() {
            return None;
        }
        memo.insert(id, z);
    }
    memo.get(&root).copied()
}

/// Collects all free symbols reachable from `root` (skipping bound variables in `NaryOp::RootOf`).
pub fn free_symbols(arena: &Arena, root: ExprId) -> Vec<ExprId> {
    let mut visited = FxHashSet::default();
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Symbol(_) => {
                if seen.insert(id) {
                    out.push(id);
                }
            }
            ExprNode::NaryFn {
                op: NaryOp::RootOf, ..
            } => {}
            ExprNode::NaryFn {
                op: NaryOp::Subs,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 3 {
                    let (e, v, pt) = (slice[0], slice[1], slice[2]);
                    for sym in free_symbols(arena, e) {
                        if sym != v && seen.insert(sym) {
                            out.push(sym);
                        }
                    }
                    stack.push(pt);
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn {
                op: NaryOp::Integral,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 4 {
                    let (f, u, a, b) = (slice[0], slice[1], slice[2], slice[3]);
                    for sym in free_symbols(arena, f) {
                        if sym != u && seen.insert(sym) {
                            out.push(sym);
                        }
                    }
                    stack.push(a);
                    stack.push(b);
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn { args, .. } => {
                stack.extend_from_slice(arena.expr_args(args));
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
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
            _ => {}
        }
    }
    out
}

/// Returns `true` if `var` occurs free anywhere in `root`.
pub fn contains_var(arena: &Arena, root: ExprId, var: ExprId) -> bool {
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
            ExprNode::NaryFn {
                op: NaryOp::RootOf, ..
            } => {}
            ExprNode::NaryFn {
                op: NaryOp::Subs,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 3 {
                    let (e, v, pt) = (slice[0], slice[1], slice[2]);
                    if var != v && contains_var(arena, e, var) {
                        return true;
                    }
                    stack.push(pt);
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn {
                op: NaryOp::Integral,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 4 {
                    let (f, u, a, b) = (slice[0], slice[1], slice[2], slice[3]);
                    if var != u && contains_var(arena, f, var) {
                        return true;
                    }
                    stack.push(a);
                    stack.push(b);
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn { args, .. } => {
                stack.extend_from_slice(arena.expr_args(args));
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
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
            _ => {}
        }
    }
    false
}

/// Returns `Some(true)` if `expr` is provably real, `Some(false)` if provably non-real,
/// or `None` if unknown (e.g. generic unconstrained symbols).
pub fn is_definitely_real(arena: &Arena, expr: ExprId) -> Option<bool> {
    if matches!(arena.node(expr), ExprNode::NaryFn { op: NaryOp::RootOf, .. }) {
        return Some(true);
    }
    if matches!(arena.node(expr), ExprNode::Const(MathConst::I)) {
        return Some(false);
    }
    if arena.is_real(expr) == TriBool::True {
        return Some(true);
    }
    if free_symbols(arena, expr).is_empty() {
        let empty = FxHashMap::default();
        if let Some(z) = eval_complex_f64(arena, expr, &empty) {
            let tol = 1e-10 * z.0.abs().max(1.0);
            return Some(z.1.abs() <= tol);
        }
    }
    None
}

/// Compares two real expressions (including `-oo`, `+oo`, exact rationals, real constants, `CRootOf`).
pub fn cmp_real_expr(arena: &Arena, a: ExprId, b: ExprId) -> Option<Ordering> {
    if a == b {
        return Some(Ordering::Equal);
    }
    match (*arena.node(a), *arena.node(b)) {
        (ExprNode::Const(MathConst::NegInf), ExprNode::Const(MathConst::NegInf)) => {
            return Some(Ordering::Equal);
        }
        (ExprNode::Const(MathConst::NegInf), _) => return Some(Ordering::Less),
        (_, ExprNode::Const(MathConst::NegInf)) => return Some(Ordering::Greater),
        (ExprNode::Const(MathConst::Inf), ExprNode::Const(MathConst::Inf)) => {
            return Some(Ordering::Equal);
        }
        (ExprNode::Const(MathConst::Inf), _) => return Some(Ordering::Greater),
        (_, ExprNode::Const(MathConst::Inf)) => return Some(Ordering::Less),
        _ => {}
    }
    // Exact rational comparison.
    if let (Some(ra), Some(rb)) = (exact_rat_of(arena, a), exact_rat_of(arena, b)) {
        return Some(ra.cmp(&rb));
    }
    // Constant real comparison via complex evalf.
    if free_symbols(arena, a).is_empty() && free_symbols(arena, b).is_empty() {
        let empty = FxHashMap::default();
        let za = eval_complex_f64(arena, a, &empty)?;
        let zb = eval_complex_f64(arena, b, &empty)?;
        let tol_a = 1e-10 * za.0.abs().max(1.0);
        let tol_b = 1e-10 * zb.0.abs().max(1.0);
        if za.1.abs() <= tol_a && zb.1.abs() <= tol_b {
            let diff = za.0 - zb.0;
            let scale = za.0.abs().max(zb.0.abs()).max(1.0);
            if diff.abs() <= 1e-12 * scale {
                return Some(Ordering::Equal);
            }
            return diff.partial_cmp(&0.0);
        }
    }
    None
}

fn exact_rat_of(arena: &Arena, id: ExprId) -> Option<dashu_ratio::RBig> {
    use dashu_int::{IBig, UBig};
    use dashu_ratio::RBig;
    match *arena.node(id) {
        ExprNode::Int(v) => Some(RBig::from(v)),
        ExprNode::BigInt(bid) => Some(RBig::from(arena.big_int(bid).clone())),
        ExprNode::Rat { num: n, den: d } => Some(RBig::from_parts(IBig::from(n), UBig::from(d.get()))),
        ExprNode::BigRat(rid) => Some(arena.big_rat(rid).clone()),
        _ => None,
    }
}

/// Checks if two constant expressions are numerically equal (real or complex).
pub fn const_expr_approx_eq(arena: &Arena, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    if !free_symbols(arena, a).is_empty() || !free_symbols(arena, b).is_empty() {
        return false;
    }
    let empty = FxHashMap::default();
    let (Some(za), Some(zb)) = (eval_complex_f64(arena, a, &empty), eval_complex_f64(arena, b, &empty))
    else {
        return false;
    };
    let d = c_abs(c_sub(za, zb));
    let scale = c_abs(za).max(c_abs(zb)).max(1.0);
    d <= 1e-10 * scale
}
