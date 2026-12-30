//! Symbolic simplification engine for `rsym` (Phase 3C).
//!
//! Strictly acyclic: depends only on `rsym-core` and `rsym-polys`.
//! - Fu–Zhong–Zeng (2006) `trigsimp` (circular & hyperbolic)
//! - Assumption-safe `powsimp`, `powdenest`, `logcombine` (`force = false` default)
//! - `ratsimp`, `radsimp`, `collect`, `exptrigsimp`
//! - Cost-guided `simplify` (never worsens `count_ops`, bounded & idempotent)

pub mod algebraic;
pub mod cost;
pub mod error;
pub mod fu;
pub mod simplify;

pub use algebraic::{
    PowCombine, collect, exptrigsimp, logcombine, powdenest, powsimp, radsimp, ratsimp,
};
pub use cost::{count_ops, simplify_cost, trig_measure};
pub use error::SimplifyError;
pub use fu::{tr2, tr2i, tr5, tr6, tr7, tr10, tr10i, tr11, tr11i, tr12i, trigsimp, trmorrie};
pub use simplify::{SimplifyConfig, simplify};

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_core::{Arena, AssumptionBits, TriBool, parser};

    #[test]
    fn fu_killer_identities() {
        let mut arena = Arena::new();
        let cases = [
            ("sin(x)**6 + cos(x)**6 + 3*sin(x)**2*cos(x)**2", "1"),
            ("sin(x)**4 - cos(x)**4", "-cos(2*x)"),
            ("sin(x)*cos(y) + cos(x)*sin(y)", "sin(x + y)"),
            ("(tan(x) + tan(y)) / (1 - tan(x)*tan(y))", "tan(x + y)"),
            ("cos(x)*cos(2*x)*cos(4*x)", "sin(8*x)/(8*sin(x))"),
            ("sin(x)*cos(x)*cos(2*x)*cos(4*x)", "sin(8*x)/8"),
            ("cosh(x)**2 - sinh(x)**2", "1"),
            ("cos(2*x) + 2*sin(x)**2", "1"),
            ("sin(2*x)/(2*sin(x)*cos(x))", "1"),
            ("sin(x + y) - sin(x)*cos(y) - cos(x)*sin(y)", "0"),
            ("cos(2*x) - 2*cos(x)**2", "-1"),
            ("cosh(2*x) - 2*sinh(x)**2", "1"),
        ];
        for (src, want_s) in cases {
            let e = parser::parse_expr(&mut arena, src).unwrap();
            let got = trigsimp(&mut arena, e).unwrap();
            let want = parser::parse_expr(&mut arena, want_s).unwrap();
            assert_eq!(
                got,
                want,
                "trigsimp('{src}'): got {}, want {}",
                arena.display_expr(got),
                arena.display_expr(want)
            );
        }
    }

    #[test]
    fn branch_cut_safety_and_radsimp() {
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let y = arena
            .intern_symbol("y", AssumptionBits::default_symbol())
            .unwrap();
        let half = arena.intern_rat(1, 2).unwrap();
        let sx = arena.pow(x, half).unwrap();
        let sy = arena.pow(y, half).unwrap();
        let prod = arena.mul(sx, sy).unwrap();

        // Generic symbols: force=false MUST NOT combine sqrt(x)*sqrt(y)
        assert_eq!(powsimp(&mut arena, prod, PowCombine::All, false).unwrap(), prod);
        let forced = powsimp(&mut arena, prod, PowCombine::All, true).unwrap();
        let xy = arena.mul(x, y).unwrap();
        assert_eq!(forced, arena.pow(xy, half).unwrap());

        // Positive symbols: logcombine merges safely with force=false
        let pb = AssumptionBits::default_symbol()
            .with_positive(TriBool::True)
            .with_closure();
        let xp = arena.intern_symbol("xp", pb).unwrap();
        let yp = arena.intern_symbol("yp", pb).unwrap();
        let lxp = arena.log(xp).unwrap();
        let lyp = arena.log(yp).unwrap();
        let lsum = arena.add(lxp, lyp).unwrap();
        let xpyp = arena.mul(xp, yp).unwrap();
        assert_eq!(
            logcombine(&mut arena, lsum, false).unwrap(),
            arena.log(xpyp).unwrap()
        );

        // radsimp: 1/(sqrt(2) + sqrt(3)) -> sqrt(3) - sqrt(2)
        let e_rad = parser::parse_expr(&mut arena, "1/(sqrt(2) + sqrt(3))").unwrap();
        let r_rad = radsimp(&mut arena, e_rad).unwrap();
        let want_rad = parser::parse_expr(&mut arena, "sqrt(3) - sqrt(2)").unwrap();
        assert_eq!(r_rad, want_rad);

        // radsimp: 1/(1 + sqrt(2) + sqrt(3)) -> (2 + sqrt(2) - sqrt(6))/4
        let e_rad3 = parser::parse_expr(&mut arena, "1/(1 + sqrt(2) + sqrt(3))").unwrap();
        let r_rad3 = radsimp(&mut arena, e_rad3).unwrap();
        let want_rad3 = parser::parse_expr(&mut arena, "(2 + sqrt(2) - sqrt(6))/4").unwrap();
        assert_eq!(r_rad3, want_rad3);
    }
}
