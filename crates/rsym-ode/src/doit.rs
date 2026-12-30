//! Bottom-up `doit()` evaluating `Derivative`, `Subs`, and `Integral` nodes.

use rsym_core::{Arena, ExprId, ExprNode, NaryOp, num};
use rsym_integrate::{IntegrateBudget, integrate, integrate_definite};
use rustc_hash::FxHashMap;

use crate::error::OdeError;

/// Evaluates all unevaluated `Derivative`, `Subs`, and `Integral` nodes bottom-up.
pub fn doit(arena: &mut Arena, root: ExprId) -> Result<ExprId, OdeError> {
    let budget = IntegrateBudget::default();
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
                ExprNode::NaryFn {
                    op: NaryOp::RootOf, ..
                } => {
                    memo.insert(id, id);
                }
                ExprNode::NaryFn { args, .. } => {
                    stack.push((id, true));
                    for &a in arena.expr_args(args).to_vec().iter().rev() {
                        stack.push((a, false));
                    }
                }
                ExprNode::Add { terms, .. } => {
                    stack.push((id, true));
                    for t in arena.add_terms(terms).to_vec().iter().rev() {
                        stack.push((t.term, false));
                    }
                }
                ExprNode::Mul { comm, noncomm, .. } => {
                    stack.push((id, true));
                    for &nc in arena.expr_args(noncomm).to_vec().iter().rev() {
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
                let mut changed = false;
                let mut args = Vec::with_capacity(terms.len as usize + 1);
                if !num::is_exact_zero(arena, coeff) {
                    args.push(coeff);
                }
                for t in arena.add_terms(terms).to_vec() {
                    let nt = memo[&t.term];
                    changed |= nt != t.term;
                    args.push(arena.mul(t.coeff, nt)?);
                }
                if !changed {
                    id
                } else {
                    arena.add_many(&args)?
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                let mut changed = false;
                let mut args = vec![coeff];
                for p in arena.pow_terms(comm).to_vec() {
                    let nb = memo[&p.base];
                    let ne = memo[&p.exp];
                    changed |= nb != p.base || ne != p.exp;
                    args.push(arena.pow(nb, ne)?);
                }
                for &nc in arena.expr_args(noncomm).to_vec().iter() {
                    let nnc = memo[&nc];
                    changed |= nnc != nc;
                    args.push(nnc);
                }
                if !changed {
                    id
                } else {
                    arena.mul_many(&args)?
                }
            }
            ExprNode::NaryFn { op, args } => {
                let raw = arena.expr_args(args).to_vec();
                let new_args: Vec<ExprId> = raw.iter().map(|a| memo[a]).collect();
                match op {
                    NaryOp::Derivative if new_args.len() >= 2 => {
                        let mut cur = new_args[0];
                        for &v in &new_args[1..] {
                            cur = arena.diff(cur, v)?;
                        }
                        cur
                    }
                    NaryOp::Subs if new_args.len() == 3 => {
                        let (e, v, pt) = (new_args[0], new_args[1], new_args[2]);
                        if matches!(
                            arena.node(e),
                            ExprNode::NaryFn {
                                op: NaryOp::Derivative,
                                ..
                            }
                        ) {
                            arena.subs_node(e, v, pt)?
                        } else {
                            arena.subs(e, &[(v, pt)], false)?
                        }
                    }
                    NaryOp::Integral if new_args.len() == 2 => {
                        integrate(arena, new_args[0], new_args[1], budget)?
                    }
                    NaryOp::Integral if new_args.len() == 4 => integrate_definite(
                        arena,
                        new_args[0],
                        new_args[1],
                        new_args[2],
                        new_args[3],
                        budget,
                    )?,
                    _ if new_args == raw => id,
                    NaryOp::Atan2 => arena.atan2(new_args[0], new_args[1])?,
                    NaryOp::Min => arena.min_many(&new_args)?,
                    NaryOp::Max => arena.max_many(&new_args)?,
                    NaryOp::Order => {
                        let vp = if new_args.len() == 3 {
                            Some((new_args[1], new_args[2]))
                        } else {
                            None
                        };
                        arena.order(new_args[0], vp)?
                    }
                    NaryOp::AccumBounds => arena.accum_bounds(new_args[0], new_args[1])?,
                    NaryOp::User(fid) => arena.apply_user_fn(fid, &new_args)?,
                    _ => id,
                }
            }
            _ => id,
        };
        memo.insert(id, rebuilt);
    }
    Ok(memo[&root])
}
