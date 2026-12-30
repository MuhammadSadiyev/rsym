//! Formal Laurent–Puiseux–Logarithmic series and Gruntz (1996) limits for `rsym` (Phase 3B).
//!
//! Architecture (strictly acyclic: `rsym-core` + `rsym-polys` -> `rsym-calculus`):
//! - `FormalSeries`: truncated Laurent–Puiseux–Log series ring with $O(N^2)$ recurrences
//!   for `exp`, `log`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`,
//!   `inv`, `pow` (zero repeated symbolic `diff`!).
//! - Adaptive order bumping on cancellation (`tan(sin(x)) - sin(tan(x))`).
//! - Full Gruntz (1996) algorithm (`mrv`, move-up, `rewrite`, `mrv_leadterm`, `limit_inf`)
//!   with oscillating `AccumBounds` handling, squeeze rules, and DoS budgets.

pub mod error;
pub mod gruntz;
pub mod series;
pub mod sign;

pub use error::CalculusError;
pub use gruntz::{LimitBudget, limit};
pub use series::{FormalSeries, SeriesBudget, leadterm, series};
pub use sign::{depends_on, determine_sign, eval_closed_interval, expr_is_zero_exact};

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_core::{Arena, AssumptionBits, MathConst, TriBool, parser};

    fn parse_with_x(arena: &mut Arena, s: &str) -> (rsym_core::ExprId, rsym_core::ExprId) {
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let e = parser::parse_expr(arena, s).unwrap();
        (e, x)
    }

    #[test]
    fn series_killer_compositions() {
        let mut arena = Arena::new();
        let zero = arena.intern_int(0).unwrap();
        let (e, x) = parse_with_x(&mut arena, "tan(sin(x)) - sin(tan(x))");
        let s = series(&mut arena, e, x, zero, 10, "+", SeriesBudget::default()).unwrap();
        let no_o = arena.remove_o(s).unwrap();
        let expected = parser::parse_expr(&mut arena, "x**7/30 + 29*x**9/756").unwrap();
        let diff = arena.sub(no_o, expected).unwrap();
        assert!(expr_is_zero_exact(&mut arena, diff).unwrap());

        let (e2, x2) = parse_with_x(&mut arena, "exp(sin(x))");
        let s2 = series(&mut arena, e2, x2, zero, 25, "+", SeriesBudget::default()).unwrap();
        assert!(arena.remove_o(s2).unwrap() != zero);
    }

    #[test]
    fn gruntz_1996_killer_limits() {
        let mut arena = Arena::new();
        let zero = arena.intern_int(0).unwrap();
        let oo = arena.intern_const(MathConst::Inf).unwrap();
        let neg_oo = arena.intern_const(MathConst::NegInf).unwrap();
        let b = LimitBudget::default();

        let cases = [
            ("(tan(sin(x)) - sin(tan(x))) / x**7", zero, "+", "1/30"),
            ("exp(x)*(exp(1/x - exp(-x)) - exp(1/x))", oo, "+", "-1"),
            (
                "exp(x)*(exp(1/x + exp(-x) + exp(-x**2)) - exp(1/x - exp(-exp(x))))",
                oo,
                "+",
                "1",
            ),
            (
                "exp(exp(x - exp(-x))/(1 - 1/x)) - exp(exp(x))",
                oo,
                "+",
                "oo",
            ),
            (
                "exp(exp(exp(x)/(1 - 1/x))) - exp(exp(exp(x)/(1 - 1/x - log(x)**(-log(x)))))",
                oo,
                "+",
                "-oo",
            ),
            ("(x**x)**x / x**(x**x)", oo, "+", "0"),
            ("x * log(x)", zero, "+", "0"),
            ("x**x", zero, "+", "1"),
        ];

        for (src, z0, dir, want_s) in cases {
            let (e, x) = parse_with_x(&mut arena, src);
            let got = limit(&mut arena, e, x, z0, dir, b)
                .unwrap_or_else(|err| panic!("limit failed for '{src}': {err}"));
            let want = parser::parse_expr(&mut arena, want_s).unwrap();
            assert_eq!(
                got,
                want,
                "limit mismatch for '{src}': got {}, want {}",
                arena.display_expr(got),
                arena.display_expr(want)
            );
        }

        // Parametric `(1 + a/x)**x -> exp(a)`
        let a_bits = AssumptionBits::default_symbol()
            .with_real(TriBool::True)
            .with_closure();
        let a = arena.intern_symbol("a", a_bits).unwrap();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let one = arena.intern_int(1).unwrap();
        let a_over_x = arena.div(a, x).unwrap();
        let base = arena.add(one, a_over_x).unwrap();
        let e = arena.pow(base, x).unwrap();
        let got = limit(&mut arena, e, x, oo, "+", b).unwrap();
        let want = arena.exp(a).unwrap();
        assert_eq!(got, want);
        let _ = neg_oo;
    }
}
