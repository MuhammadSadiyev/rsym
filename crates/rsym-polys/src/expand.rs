//! Full symbolic `expand`:
//! - Exact commutative polynomial subtrees -> `PolyZZ` / `PolyQQ` -> zero-double-`Mul` `Expr`.
//! - Non-commutative / mixed subtrees -> flat-buffer binary-exp `NcPoly` -> `Expr`.
//! - Arguments inside `UnaryFn`/`NaryFn` are expanded recursively.
//! - Negative integer exponents expand denominator (`(x + 1)**(-2) -> 1/(x**2 + 2*x + 1)`).
//! - Float64 / non-finite subtrees fall back to distributive `Arena` expansion.

use rsym_core::{Arena, ArenaError, ExprId, ExprNode, NaryOp, num};
use rustc_hash::FxHashSet;

use crate::bridge::{expr_to_poly_qq, expr_to_poly_zz, poly_qq_to_expr, poly_zz_to_expr};
use crate::monomial::MonomialOrder;
use crate::noncomm::NcPoly;

/// Expands products and positive/negative integer powers in `root`, returning a canonical `ExprId`.
pub fn expand(arena: &mut Arena, root: ExprId) -> Result<ExprId, ArenaError> {
    if arena.meta(root).is_atom() {
        return Ok(root);
    }

    // Recurse into function arguments first so `sin((x+1)**2) -> sin(x**2 + 2*x + 1)`.
    match *arena.node(root) {
        ExprNode::UnaryFn { op, arg } => {
            let new_arg = expand(arena, arg)?;
            return if new_arg == arg {
                Ok(root)
            } else {
                arena.unary_fn(op, new_arg)
            };
        }
        ExprNode::NaryFn { op, args } => {
            let old_args = arena.expr_args(args).to_vec();
            let mut new_args = Vec::with_capacity(old_args.len());
            let mut changed = false;
            for a in old_args {
                let na = expand(arena, a)?;
                changed |= na != a;
                new_args.push(na);
            }
            if !changed {
                return Ok(root);
            }
            return match op {
                NaryOp::Atan2 => arena.atan2(new_args[0], new_args[1]),
                NaryOp::Min => arena.min_many(&new_args),
                NaryOp::Max => arena.max_many(&new_args),
                NaryOp::Derivative => arena.derivative(new_args[0], &new_args[1..]),
                NaryOp::Order => {
                    let vp = if new_args.len() == 3 {
                        Some((new_args[1], new_args[2]))
                    } else {
                        None
                    };
                    arena.order(new_args[0], vp)
                }
                NaryOp::AccumBounds => arena.accum_bounds(new_args[0], new_args[1]),
                NaryOp::RootOf | NaryOp::Integral | NaryOp::Subs | NaryOp::User(_) => Ok(root),
            };
        }
        ExprNode::Pow { base, exp } => {
            if let Some(e) = num::as_i64(arena, exp)
                && e < 0
            {
                let eb = expand(arena, base)?;
                let pos_e = arena.intern_int(-e)?;
                let expanded_pos = expand_pow(arena, eb, pos_e)?;
                let neg_one = arena.intern_int(-1)?;
                return arena.pow(expanded_pos, neg_one);
            }
        }
        _ => {}
    }

    // Non-commutative fast path via flat-buffer binary-exp NcPoly.
    if !arena.is_commutative(root) {
        let nc = NcPoly::from_expr(arena, root)?;
        // Fast path: if every term already has an atomic/numeric scalar coeff (e.g. `(A+B+C)**8`),
        // skip rebuilding a second NcPoly (which would otherwise be O(N^2)!).
        let needs_coeff_expand = nc.terms.iter().any(|t| !arena.meta(t.coeff).is_atom());
        if !needs_coeff_expand {
            return nc.to_expr(arena);
        }
        let mut expanded_nc = NcPoly::empty();
        for &t in &nc.terms {
            let sc = expand(arena, t.coeff)?;
            if num::is_any_zero(arena, sc) {
                continue;
            }
            let word = nc.word(t).to_vec();
            let one_term = NcPoly {
                terms: vec![crate::noncomm::NcTerm {
                    coeff: sc,
                    word_start: 0,
                    word_len: word.len() as u32,
                }],
                letters: word,
            };
            expanded_nc = NcPoly::add(arena, &expanded_nc, &one_term)?;
        }
        return expanded_nc.to_expr(arena);
    }

    // Exact commutative polynomial fast path via `PolyZZ` / `PolyQQ`.
    let meta = arena.meta(root);
    if !meta.has_float() && !meta.has_nonfinite() {
        let mut gens = Vec::new();
        let mut seen = FxHashSet::default();
        if collect_poly_gens(arena, root, &mut gens, &mut seen) {
            match expr_to_poly_zz(arena, root, &gens, MonomialOrder::Grevlex) {
                Ok(pz) => return poly_zz_to_expr(arena, &pz, &gens),
                Err(crate::error::PolyError::BudgetExceeded { limit }) => {
                    return Err(ArenaError::NodeBudgetExceeded { limit });
                }
                Err(_) => {}
            }
            match expr_to_poly_qq(arena, root, &gens, MonomialOrder::Grevlex) {
                Ok(pq) => return poly_qq_to_expr(arena, &pq, &gens),
                Err(crate::error::PolyError::BudgetExceeded { limit }) => {
                    return Err(ArenaError::NodeBudgetExceeded { limit });
                }
                Err(_) => {}
            }
        }
    }

    // General distributive fallback (handles Float64, non-finite, mixed negative powers, etc.).
    expand_distributive(arena, root)
}

/// Collects opaque polynomial generators (symbols, `I`, `UnaryFn`, `NaryFn`, non-poly `Pow`).
/// Returns `false` if any subtree contains non-integer/negative exponents that cannot be treated
/// as an opaque generator (Wait: negative/fractional `Pow` IS a valid opaque generator!).
fn collect_poly_gens(
    arena: &Arena,
    root: ExprId,
    gens: &mut Vec<ExprId>,
    seen: &mut FxHashSet<ExprId>,
) -> bool {
    let mut stack = vec![root];
    let mut visited = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Int(_)
            | ExprNode::BigInt(_)
            | ExprNode::Rat { .. }
            | ExprNode::BigRat(_) => {}
            ExprNode::Float64(_) => return false,
            ExprNode::Const(c) => {
                if c.is_nonfinite() {
                    return false;
                }
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::Symbol(_) | ExprNode::UnaryFn { .. } | ExprNode::NaryFn { .. } => {
                if seen.insert(id) {
                    gens.push(id);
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
                if !noncomm.is_empty() {
                    return false;
                }
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    if let Some(e) = num::as_i64(arena, p.exp)
                        && (0..=256).contains(&e)
                    {
                        stack.push(p.base);
                    } else if seen.insert(id) {
                        // Treat non-polynomial power factor as an opaque generator.
                        let _ = seen.remove(&id);
                        return false;
                    }
                }
            }
            ExprNode::Pow { base, exp } => {
                if let Some(e) = num::as_i64(arena, exp)
                    && (0..=256).contains(&e)
                {
                    stack.push(base);
                } else if seen.insert(id) {
                    gens.push(id);
                }
            }
        }
    }
    true
}

fn expand_pow(arena: &mut Arena, base: ExprId, exp: ExprId) -> Result<ExprId, ArenaError> {
    if let Some(e) = num::as_i64(arena, exp)
        && e >= 0
        && let Ok(eu) = u32::try_from(e)
    {
        if matches!(arena.node(base), ExprNode::Add { .. }) {
            let p = arena.pow(base, exp)?;
            return expand(arena, p);
        }
        let mut acc = arena.intern_int(1)?;
        let mut b = base;
        let mut n = eu;
        while n > 0 {
            if (n & 1) == 1 {
                acc = expand_mul(arena, acc, b)?;
            }
            n >>= 1;
            if n > 0 {
                b = expand_mul(arena, b, b)?;
            }
        }
        return Ok(acc);
    }
    arena.pow(base, exp)
}

fn expand_mul(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, ArenaError> {
    let a_terms = add_to_vec(arena, a)?;
    let b_terms = add_to_vec(arena, b)?;
    if a_terms.len() == 1 && b_terms.len() == 1 {
        return arena.mul(a_terms[0], b_terms[0]);
    }
    let mut sum = Vec::with_capacity(a_terms.len() * b_terms.len());
    for &ta in &a_terms {
        for &tb in &b_terms {
            sum.push(arena.mul(ta, tb)?);
        }
    }
    arena.add_many(&sum)
}

fn add_to_vec(arena: &mut Arena, id: ExprId) -> Result<Vec<ExprId>, ArenaError> {
    if let ExprNode::Add { coeff, terms } = *arena.node(id) {
        let slice = arena.add_terms(terms).to_vec();
        let mut out = Vec::with_capacity(slice.len() + 1);
        if !num::is_exact_zero(arena, coeff) {
            out.push(coeff);
        }
        for t in slice {
            out.push(arena.mul(t.coeff, t.term)?);
        }
        return Ok(out);
    }
    Ok(vec![id])
}

fn expand_distributive(arena: &mut Arena, root: ExprId) -> Result<ExprId, ArenaError> {
    match *arena.node(root) {
        ExprNode::Add { coeff, terms } => {
            let slice = arena.add_terms(terms).to_vec();
            let mut sum = Vec::with_capacity(slice.len() + 1);
            if !num::is_exact_zero(arena, coeff) {
                sum.push(coeff);
            }
            for t in slice {
                let et = expand(arena, t.term)?;
                let prod = expand_mul(arena, t.coeff, et)?;
                sum.push(prod);
            }
            arena.add_many(&sum)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            let c_terms = arena.pow_terms(comm).to_vec();
            let nc_terms = arena.expr_args(noncomm).to_vec();
            let mut acc = coeff;
            for p in c_terms {
                let eb = expand(arena, p.base)?;
                let ep = if num::is_exact_one(arena, p.exp) {
                    eb
                } else {
                    expand_pow(arena, eb, p.exp)?
                };
                acc = expand_mul(arena, acc, ep)?;
            }
            for nc in nc_terms {
                let enc = expand(arena, nc)?;
                acc = expand_mul(arena, acc, enc)?;
            }
            Ok(acc)
        }
        ExprNode::Pow { base, exp } => {
            let eb = expand(arena, base)?;
            let ee = expand(arena, exp)?;
            if let Some(e) = num::as_i64(arena, ee)
                && e >= 0
                && let Ok(eu) = u32::try_from(e)
            {
                let mut acc = arena.intern_int(1)?;
                let mut b = eb;
                let mut n = eu;
                while n > 0 {
                    if (n & 1) == 1 {
                        acc = expand_mul(arena, acc, b)?;
                    }
                    n >>= 1;
                    if n > 0 {
                        b = expand_mul(arena, b, b)?;
                    }
                }
                return Ok(acc);
            }
            arena.pow(eb, ee)
        }
        _ => Ok(root),
    }
}
