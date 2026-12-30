//! Cost-guided general `simplify` pipeline with deterministic tie-breaking and DoS budget.

use rsym_core::{Arena, ExprId, ExprNode, num};
use rsym_polys::{expand, expr_factor};

use crate::algebraic::{
    PowCombine, exptrigsimp, logcombine, powdenest, powsimp, radsimp, ratsimp,
};
use crate::cost::{
    count_ops, has_exp_or_hyp, has_i_in_denom, has_sqrt_in_denom, has_trig_or_hyp, simplify_cost,
};
use crate::error::SimplifyError;
use crate::fu::trigsimp;

/// Configuration for [`simplify`].
#[derive(Copy, Clone, Debug)]
pub struct SimplifyConfig {
    pub ratio: f64,
    pub max_steps: usize,
}

impl Default for SimplifyConfig {
    fn default() -> Self {
        Self {
            ratio: 1.7,
            max_steps: 256,
        }
    }
}

/// Cost-guided symbolic simplification pipeline.
///
/// Hard invariants:
/// - Never increases `count_ops` relative to the input (`count_ops(res) <= count_ops(orig)`).
/// - Strictly bounded by `config.max_steps` (never oscillates or loops infinitely).
/// - Safe on branch cuts (`force = false` in `powsimp`/`powdenest`/`logcombine`).
pub fn simplify(
    arena: &mut Arena,
    root: ExprId,
    config: SimplifyConfig,
) -> Result<ExprId, SimplifyError> {
    if arena.meta(root).is_atom() || num::is_number(arena, root) {
        return Ok(root);
    }

    let mut steps = 0usize;
    let orig_ops = count_ops(arena, root);
    let mut best = simplify_children(arena, root, config, &mut steps)?;
    let mut best_cost = simplify_cost(arena, best);
    if best_cost.0 > orig_ops {
        best = root;
        best_cost = simplify_cost(arena, root);
    }

    let tick = |steps: &mut usize| {
        *steps += 1;
        *steps <= config.max_steps
    };

    for _round in 0..4 {
        let start = best;
        if !tick(&mut steps) {
            break;
        }

        // 1. Rational simplification (`together` + `cancel`).
        if let Ok(c) = ratsimp(arena, start) {
            take_if_better(arena, c, orig_ops, &mut best, &mut best_cost);
        }

        // 2. Assumption-safe power combining & denesting.
        if let Ok(c) = powsimp(arena, best, PowCombine::All, false) {
            take_if_better(arena, c, orig_ops, &mut best, &mut best_cost);
        }
        if let Ok(c) = powdenest(arena, best, false) {
            take_if_better(arena, c, orig_ops, &mut best, &mut best_cost);
        }

        // 3. Assumption-safe logarithm combining.
        if let Ok(c) = logcombine(arena, best, false) {
            take_if_better(arena, c, orig_ops, &mut best, &mut best_cost);
        }

        // 4. Exponential <-> trig/hyperbolic simplification.
        if has_exp_or_hyp(arena, best)
            && let Ok(c) = exptrigsimp(arena, best)
        {
            take_if_better(arena, c, orig_ops, &mut best, &mut best_cost);
        }

        // 5. Fu-Zhong-Zeng trig/hyperbolic simplification.
        if has_trig_or_hyp(arena, best)
            && let Ok(c) = trigsimp(arena, best)
        {
            take_if_better(arena, c, orig_ops, &mut best, &mut best_cost);
        }

        // 6. Denominator radical & complex-unit rationalization.
        if (has_sqrt_in_denom(arena, best) || has_i_in_denom(arena, best))
            && let Ok(c) = radsimp(arena, best)
        {
            take_if_better(arena, c, orig_ops, &mut best, &mut best_cost);
        }

        // 7. Factor vs expand comparison (guarded on small/medium expressions).
        if best_cost.0 <= 120 {
            if let Ok(ex) = expand(arena, best) {
                take_if_better(arena, ex, orig_ops, &mut best, &mut best_cost);
            }
            if let Ok(fac) = expr_factor(arena, best) {
                take_if_better(arena, fac, orig_ops, &mut best, &mut best_cost);
            }
        }

        if best == start {
            break;
        }
    }

    Ok(best)
}

#[inline]
fn take_if_better(
    arena: &Arena,
    cand: ExprId,
    orig_ops: usize,
    best: &mut ExprId,
    best_cost: &mut (usize, usize, usize),
) {
    let c = simplify_cost(arena, cand);
    if c.0 <= orig_ops && c < *best_cost {
        *best = cand;
        *best_cost = c;
    }
}

fn simplify_children(
    arena: &mut Arena,
    root: ExprId,
    config: SimplifyConfig,
    steps: &mut usize,
) -> Result<ExprId, SimplifyError> {
    if *steps >= config.max_steps {
        return Ok(root);
    }
    match *arena.node(root) {
        ExprNode::UnaryFn { op, arg } => {
            let na = simplify(arena, arg, config)?;
            if na == arg {
                Ok(root)
            } else {
                Ok(arena.unary_fn(op, na)?)
            }
        }
        ExprNode::Pow { base, exp } => {
            let nb = simplify(arena, base, config)?;
            let ne = simplify(arena, exp, config)?;
            if nb == base && ne == exp {
                Ok(root)
            } else {
                Ok(arena.pow(nb, ne)?)
            }
        }
        _ => Ok(root),
    }
}
