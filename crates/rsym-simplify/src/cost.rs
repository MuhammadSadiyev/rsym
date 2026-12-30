//! Expression complexity metrics (`count_ops`, `trig_measure`, `simplify_cost`).

use rsym_core::{Arena, ExprId, ExprNode, UnaryOp, num};
use rustc_hash::{FxHashMap, FxHashSet};

/// Counts total tree operations inside `root` (saturated to prevent overflow on deep DAGs).
pub fn count_ops(arena: &Arena, root: ExprId) -> usize {
    let mut memo: FxHashMap<ExprId, usize> = FxHashMap::default();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, visited)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !visited {
            match *arena.node(id) {
                ExprNode::Int(_)
                | ExprNode::Rat { .. }
                | ExprNode::BigInt(_)
                | ExprNode::BigRat(_)
                | ExprNode::Float64(_)
                | ExprNode::Const(_)
                | ExprNode::Symbol(_) => {
                    memo.insert(id, 0);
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
                ExprNode::NaryFn { args, .. } => {
                    stack.push((id, true));
                    for &a in arena.expr_args(args) {
                        stack.push((a, false));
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
                    stack.push((id, true));
                    stack.push((coeff, false));
                    for p in arena.pow_terms(comm) {
                        stack.push((p.base, false));
                        stack.push((p.exp, false));
                    }
                    for &nc in arena.expr_args(noncomm) {
                        stack.push((nc, false));
                    }
                }
            }
            continue;
        }
        let ops = match *arena.node(id) {
            ExprNode::Pow { base, exp } => 1usize.saturating_add(memo[&base]).saturating_add(memo[&exp]),
            ExprNode::UnaryFn { arg, .. } => 1usize.saturating_add(memo[&arg]),
            ExprNode::NaryFn { args, .. } => {
                let mut acc = 1usize;
                for &a in arena.expr_args(args) {
                    acc = acc.saturating_add(memo[&a]);
                }
                acc
            }
            ExprNode::Add { coeff, terms } => {
                let ts = arena.add_terms(terms);
                let mut acc = if num::is_any_zero(arena, coeff) {
                    ts.len().saturating_sub(1)
                } else {
                    ts.len()
                };
                for t in ts {
                    if !num::is_exact_one(arena, t.coeff) && !num::is_exact_neg_one(arena, t.coeff) {
                        acc = acc.saturating_add(1);
                    }
                    acc = acc.saturating_add(memo[&t.term]);
                }
                acc
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                let pts = arena.pow_terms(comm);
                let ncs = arena.expr_args(noncomm);
                let n_fac = usize::from(!num::is_exact_one(arena, coeff)) + pts.len() + ncs.len();
                let mut acc = n_fac.saturating_sub(1);
                for p in pts {
                    if !num::is_exact_one(arena, p.exp) {
                        acc = acc.saturating_add(1).saturating_add(memo[&p.exp]);
                    }
                    acc = acc.saturating_add(memo[&p.base]);
                }
                for &nc in ncs {
                    acc = acc.saturating_add(memo[&nc]);
                }
                acc
            }
            _ => 0,
        };
        memo.insert(id, ops);
    }
    memo[&root]
}

/// Counts occurrences of circular/hyperbolic trig functions + total `UnaryFn` calls + unique DAG nodes.
pub fn trig_measure(arena: &Arena, root: ExprId) -> (usize, usize, usize) {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    let mut trig_n = 0usize;
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn { op, arg } => {
                if matches!(
                    op,
                    UnaryOp::Sin
                        | UnaryOp::Cos
                        | UnaryOp::Tan
                        | UnaryOp::Sinh
                        | UnaryOp::Cosh
                        | UnaryOp::Tanh
                ) {
                    trig_n += 1;
                }
                stack.push(arg);
            }
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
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
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }
    (trig_n, count_ops(arena, root), visited.len())
}

/// Total cost key for general `simplify`: `(count_ops, fn_count, dag_nodes)`.
pub fn simplify_cost(arena: &Arena, root: ExprId) -> (usize, usize, usize) {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    let mut fn_n = 0usize;
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn { arg, .. } => {
                fn_n += 1;
                stack.push(arg);
            }
            ExprNode::NaryFn { args, .. } => {
                fn_n += 1;
                stack.extend_from_slice(arena.expr_args(args));
            }
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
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
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }
    (count_ops(arena, root), fn_n, visited.len())
}

/// Returns `true` if `root` contains any circular or hyperbolic trig function.
pub fn has_trig_or_hyp(arena: &Arena, root: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn { op, arg } => {
                if matches!(
                    op,
                    UnaryOp::Sin
                        | UnaryOp::Cos
                        | UnaryOp::Tan
                        | UnaryOp::Sinh
                        | UnaryOp::Cosh
                        | UnaryOp::Tanh
                ) {
                    return true;
                }
                stack.push(arg);
            }
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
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
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` if `root` contains any `Pow(base, neg_exp)` where `base` contains a square root.
pub fn has_sqrt_in_denom(arena: &Arena, root: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if num::is_negative_num(arena, exp) && contains_sqrt(arena, base) {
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
                    if num::is_negative_num(arena, p.exp) && contains_sqrt(arena, p.base) {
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

pub fn contains_sqrt(arena: &Arena, root: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if num::as_small_rat(arena, exp) == Some((1, 2)) {
                    return true;
                }
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    if num::as_small_rat(arena, p.exp) == Some((1, 2)) {
                        return true;
                    }
                    stack.push(p.base);
                }
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` if `root` contains `Const(MathConst::I)` inside an additive/multiplicative expression.
pub fn contains_i(arena: &Arena, root: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Const(rsym_core::MathConst::I) => return true,
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                }
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` if `root` contains any `Pow(base, neg_exp)` where `base` contains `I`.
pub fn has_i_in_denom(arena: &Arena, root: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if num::is_negative_num(arena, exp) && contains_i(arena, base) {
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
                    if num::is_negative_num(arena, p.exp) && contains_i(arena, p.base) {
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

/// Returns `true` if `root` contains `exp(...)`, `sinh(...)`, or `cosh(...)`.
pub fn has_exp_or_hyp(arena: &Arena, root: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn { op, arg } => {
                if matches!(
                    op,
                    UnaryOp::Exp | UnaryOp::Sinh | UnaryOp::Cosh | UnaryOp::Tanh
                ) {
                    return true;
                }
                stack.push(arg);
            }
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, noncomm, .. } => {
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
