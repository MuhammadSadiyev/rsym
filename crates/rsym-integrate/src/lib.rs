//! Symbolic & definite integration engine (`rsym-integrate`, Phase 4B).
//!
//! Strictly acyclic crate dependencies:
//! `rsym-core`, `rsym-polys`, `rsym-matrices`, `rsym-calculus`, `rsym-simplify`, `rsym-solvers`.
//!
//! Architecture:
//! 1. Complete table-free rational integrator (`rational.rs`):
//!    - Euclidean polynomial part
//!    - Hermite reduction (Yun `sqf_list` + `DupQQ::xgcd`, zero factorization!)
//!    - Lazard–Rioboo–Trager subresultant PRS + Rioboo `log_to_atan` (purely real `log`/`atan`!)
//!    - Parametric rational fallback over `ExprId[x]`
//! 2. Basic transcendental Risch ODE & fast Liouville non-elementary rejection (`risch.rs`)
//! 3. Systematic structural rules (`rules.rs`): linearity, power/elementary, `u`-sub,
//!    trig/hyperbolic powers, Weierstrass `t = tan(u/2)`, quadratic radicals, cycle-guarded IBP
//! 4. Risch–Norman `heurisch` (`heurisch.rs`) backed by 3A `DomainMatrix` / 4A `linsolve`
//! 5. Discontinuity- & branch-cut-safe definite integrator (`definite.rs`) via 3B `limit`

pub mod definite;
pub mod error;
pub mod expr_poly;
pub mod heurisch;
pub mod rational;
pub mod risch;
pub mod rules;

pub use definite::integrate_definite;
pub use error::{IntegrateBudget, IntegrateError};

use rsym_core::{Arena, ExprId, ExprNode, NaryOp, num};
use rsym_polys::{expand, expr_cancel, expr_together};
use rustc_hash::FxHashSet;

use crate::expr_poly::{depends_on, is_zero_exact, split_const_factor};
use crate::risch::RischOutcome;

/// Returns `true` if `expr` is an unevaluated `Integral(...)` node.
#[inline]
pub fn is_unevaluated_integral(arena: &Arena, expr: ExprId) -> bool {
    matches!(
        arena.node(expr),
        ExprNode::NaryFn {
            op: NaryOp::Integral,
            ..
        }
    )
}

/// Computes the indefinite integral `∫ expr d(var)`, returning unevaluated
/// `Integral(expr, var)` if no elementary antiderivative is found within `budget`.
pub fn integrate(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    budget: IntegrateBudget,
) -> Result<ExprId, IntegrateError> {
    if !matches!(arena.node(var), ExprNode::Symbol(_)) {
        return Err(IntegrateError::InvalidArgument(
            "integration variable must be a Symbol".into(),
        ));
    }
    match integrate_indefinite_core(arena, expr, var, budget)? {
        Some(res) => Ok(res),
        None => Ok(arena.integral(expr, var, None)?),
    }
}

/// Core indefinite integration returning `Ok(None)` when non-elementary or unsolved.
pub(crate) fn integrate_indefinite_core(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    budget: IntegrateBudget,
) -> Result<Option<ExprId>, IntegrateError> {
    let mut seen = FxHashSet::default();
    let mut steps = 0usize;
    integrate_rec(arena, expr, var, 0, budget, &mut seen, &mut steps)
}

fn integrate_rec(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    depth: usize,
    budget: IntegrateBudget,
    seen: &mut FxHashSet<ExprId>,
    steps: &mut usize,
) -> Result<Option<ExprId>, IntegrateError> {
    *steps += 1;
    if *steps > budget.max_steps || depth > budget.max_depth {
        return Ok(None);
    }
    if is_zero_exact(arena, expr)? {
        return Ok(Some(arena.intern_int(0)?));
    }
    if !depends_on(arena, expr, var) {
        return Ok(Some(arena.mul(expr, var)?));
    }
    if !seen.insert(expr) {
        return Ok(None);
    }

    let out = integrate_single_step(arena, expr, var, depth, budget, seen, steps)?;
    seen.remove(&expr);
    Ok(out)
}

fn integrate_single_step(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    depth: usize,
    budget: IntegrateBudget,
    seen: &mut FxHashSet<ExprId>,
    steps: &mut usize,
) -> Result<Option<ExprId>, IntegrateError> {
    // 1. Direct elementary & linear-arg rules (fastest path).
    if let Some(res) = rules::try_direct_rule(arena, expr, var)? {
        return Ok(Some(res));
    }

    // 2. Complete table-free rational integrator (Hermite + Lazard–Rioboo–Trager).
    if let Some(res) = rational::try_integrate_rational(arena, expr, var)? {
        return Ok(Some(res));
    }

    // 3. Basic transcendental Risch ODE + fast non-elementary Liouville rejection.
    match risch::try_risch(arena, expr, var)? {
        RischOutcome::Solved(res) => return Ok(Some(res)),
        RischOutcome::NonElementary => return Ok(None),
        RischOutcome::Unknown => {}
    }

    // 4. Linearity for sums (if partial residual remains, recombine and run whole-expr pipeline!).
    if let ExprNode::Add { coeff, terms } = *arena.node(expr) {
        let mut items = Vec::with_capacity(terms.len as usize + 1);
        if !num::is_exact_zero(arena, coeff) {
            items.push(coeff);
        }
        for t in arena.add_terms(terms).to_vec() {
            items.push(arena.mul(t.coeff, t.term)?);
        }
        let mut solved_parts = Vec::new();
        let mut failed_parts = Vec::new();
        for it in items {
            let (ci, core_i) = split_const_factor(arena, it, var)?;
            if let Some(sub) = integrate_rec(arena, core_i, var, depth + 1, budget, seen, steps)? {
                solved_parts.push(arena.mul(ci, sub)?);
            } else {
                failed_parts.push(it);
            }
        }
        if failed_parts.is_empty() {
            return Ok(Some(arena.add_many(&solved_parts)?));
        }
        if !solved_parts.is_empty() {
            let res_expr = arena.add_many(&failed_parts)?;
            let res_tog = expr_together(arena, res_expr).unwrap_or(res_expr);
            let res_tog = expr_cancel(arena, res_tog).unwrap_or(res_tog);
            if res_tog != expr
                && let Some(sub) = integrate_non_add(arena, res_tog, var, depth + 1, budget, seen, steps)?
            {
                solved_parts.push(sub);
                return Ok(Some(arena.add_many(&solved_parts)?));
            }
        }
        // Try whole-sum strategies (e.g. `heurisch` on `exp(x^2) + 2*x^2*exp(x^2)`!).
        if let Some(res) = heurisch::try_heurisch(arena, expr, var, budget)? {
            return Ok(Some(res));
        }
        // Also try expanding/canceling `expr` once if it changes structure.
        let exp_e = expand(arena, expr).unwrap_or(expr);
        if exp_e != expr
            && let Some(res) = integrate_rec(arena, exp_e, var, depth + 1, budget, seen, steps)?
        {
            return Ok(Some(res));
        }
        return Ok(None);
    }

    integrate_non_add(arena, expr, var, depth, budget, seen, steps)
}

fn integrate_non_add(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    depth: usize,
    budget: IntegrateBudget,
    seen: &mut FxHashSet<ExprId>,
    steps: &mut usize,
) -> Result<Option<ExprId>, IntegrateError> {
    // 5. Try rational after `cancel` / `together`.
    let (c, core) = split_const_factor(arena, expr, var)?;
    if core != expr {
        if let Some(res) = integrate_non_add(arena, core, var, depth, budget, seen, steps)? {
            return Ok(Some(arena.mul(c, res)?));
        }
        return Ok(None);
    }

    // 6. General `u`-substitution.
    if let Some(res) =
        rules::try_u_sub(arena, core, var, depth, budget, seen, steps, integrate_rec)?
    {
        return Ok(Some(res));
    }

    // 7. Trigonometric / hyperbolic powers, product-to-sum, and Weierstrass `t = tan(u/2)`.
    if let Some(res) =
        rules::try_trig_rules(arena, core, var, depth, budget, seen, steps, integrate_rec)?
    {
        return Ok(Some(res));
    }

    // 8. Quadratic radicals (`sqrt(a*x^2+b*x+c)` and `1/sqrt(...)`).
    if let Some(res) = rules::try_quadratic_radical(arena, core, var)? {
        return Ok(Some(res));
    }

    // 9. Cycle-guarded integration by parts (tabular, cyclic exp*trig, LIATE).
    if let Some(res) =
        rules::try_ibp(arena, core, var, depth, budget, seen, steps, integrate_rec)?
    {
        return Ok(Some(res));
    }

    // 10. Risch–Norman `heurisch` backed by 3A `DomainMatrix` / 4A `linsolve`.
    if let Some(res) = heurisch::try_heurisch(arena, core, var, budget)? {
        return Ok(Some(res));
    }

    // 11. Try expanding products like `(x + 1)**2 * sin(x)` or `(x + 1)*exp(x)`.
    let exp_e = expand(arena, core).unwrap_or(core);
    if exp_e != core
        && let Some(res) = integrate_rec(arena, exp_e, var, depth + 1, budget, seen, steps)?
    {
        return Ok(Some(res));
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_core::{AssumptionBits, MathConst, parser};
    use rsym_simplify::{SimplifyConfig, simplify};

    use crate::expr_poly::{contains_i, verify_derivative_numeric};

    fn check_indef(src: &str, require_no_i: bool) {
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let f = parser::parse_expr(&mut arena, src).unwrap();
        let ant = integrate(&mut arena, f, x, IntegrateBudget::default()).unwrap();
        assert!(
            !is_unevaluated_integral(&arena, ant),
            "expected elementary antiderivative for '{src}', got {}",
            arena.display_expr(ant)
        );
        if require_no_i {
            assert!(
                !contains_i(&arena, ant),
                "unexpected I in antiderivative of '{src}': {}",
                arena.display_expr(ant)
            );
        }
        assert!(
            verify_derivative_numeric(&mut arena, ant, f, x),
            "derivative mismatch for '{src}': F = {}",
            arena.display_expr(ant)
        );
    }

    #[test]
    fn rational_hermite_and_rothstein_trager_real() {
        for src in [
            "1/(x**4 + 1)",
            "(x**2 + 1)/(x**4 + 1)",
            "1/(x**3 + 1)",
            "1/(x**2 + x + 1)",
            "(x**2 + 1)/((x**2 + 1)**2 * (x - 1)**2)",
            "1/(x**4 + x**2 + 1)",
            "(1 + x)/(1 - x - 2*x**3)",
        ] {
            check_indef(src, true);
        }

        // Verify compact CRootOf output (< 2 KB, no 50-74 KB Cardano swell!)
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let f = parser::parse_expr(&mut arena, "(1 + x)/(1 - x - 2*x**3)").unwrap();
        let ant = integrate(&mut arena, f, x, IntegrateBudget::default()).unwrap();
        let s = arena.display_expr(ant);
        assert!(s.len() < 2000, "compact CRootOf expected (< 2 KB), got {} bytes: {s}", s.len());
        assert!(!contains_i(&arena, ant));
        assert!(verify_derivative_numeric(&mut arena, ant, f, x));
    }

    #[test]
    fn elementary_risch_rules_and_nonelementary() {
        for src in [
            "x**5 * exp(2*x)",
            "(2*x + 1) * exp(x**2 + x)",
            "((x - 1)/x**2) * exp(x)",
            "exp(2*x) * sin(3*x)",
            "sin(x)**5 * cos(x)**4",
            "sin(x)**4",
            "sin(2*x)**2 * cos(2*x)**2",
            "tan(x)**4",
            "1/(2 + cos(x))",
            "1/sqrt(1 - x**2)",
            "sqrt(1 - x**2)",
            "x**2 * log(x)",
            "atan(x)",
            "asin(x)",
            "1/(x * log(x))",
            "(x * exp(x))/(x + 1)**2",
            "exp(x**2) + 2*x**2*exp(x**2)",
        ] {
            check_indef(src, false);
        }

        // Fast non-elementary rejection
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        for src in [
            "exp(-x**2)",
            "exp(x)/x",
            "sin(x)/x",
            "1/log(x)",
            "x**x",
            "sqrt(1 + x**3)",
        ] {
            let f = parser::parse_expr(&mut arena, src).unwrap();
            let res = integrate(&mut arena, f, x, IntegrateBudget::default()).unwrap();
            assert!(
                is_unevaluated_integral(&arena, res),
                "non-elementary '{src}' unexpectedly returned {}",
                arena.display_expr(res)
            );
            assert_eq!(arena.diff(res, x).unwrap(), f);
        }
    }

    #[test]
    fn definite_integral_killers() {
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let b = IntegrateBudget::default();

        let cases = [
            ("1/x**2", "-1", "1", "oo"),
            ("1/x", "-1", "1", "nan"),
            ("1/sqrt(x)", "0", "1", "2"),
            ("1/(x**2 + 1)", "-oo", "oo", "pi"),
            ("exp(-x)", "0", "oo", "1"),
            ("x**2 * exp(-x)", "0", "oo", "2"),
            ("1/(2 + cos(x))", "0", "2*pi", "2*pi/sqrt(3)"),
            ("log(x)", "0", "1", "-1"),
            ("1/x", "-2", "-1", "-log(2)"),
        ];
        for (f_s, a_s, b_s, want_s) in cases {
            let f = parser::parse_expr(&mut arena, f_s).unwrap();
            let lo = parser::parse_expr(&mut arena, a_s).unwrap();
            let hi = parser::parse_expr(&mut arena, b_s).unwrap();
            let want = parser::parse_expr(&mut arena, want_s).unwrap();
            let got = integrate_definite(&mut arena, f, x, lo, hi, b)
                .unwrap_or_else(|e| panic!("definite failed for {f_s}: {e}"));
            let diff_eq = if matches!(
                arena.node(want),
                ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::NaN)
            ) {
                got == want
            } else {
                let d = arena.sub(got, want).unwrap();
                let s = simplify(&mut arena, d, SimplifyConfig::default()).unwrap();
                num::is_exact_zero(&arena, s)
            };
            assert!(
                diff_eq,
                "definite mismatch for ∫_{a_s}^{b_s} {f_s} dx: got {}, want {}",
                arena.display_expr(got),
                arena.display_expr(want)
            );
        }
    }
}
