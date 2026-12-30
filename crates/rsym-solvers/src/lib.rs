//! Symbolic equation & system solver crate (`rsym-solvers`, Phase 4A).
//!
//! Acyclic dependencies: `rsym-core`, `rsym-polys`, `rsym-matrices`, `rsym-simplify`.
//! - Canonical sets (`EmptySet`, `Reals`, `Complexes`, `FiniteSet`, `Interval`, `Union`, `Intersection`, `Complement`)
//! - Exact linear systems (`linsolve`) over `DomainMatrix`
//! - Exact polynomial roots (linear, quadratic, Cardano cubic, Ferrari quartic)
//! - Vincent–Collins–Akritas (VCA) real root isolation & arbitrary-precision `CRootOf`
//! - Univariate `solve` & `solveset` (rational, radical, transcendental with pole & extraneous filtering)
//! - Nonlinear polynomial systems (`nonlinsolve`) via Phase 2C Lex Reduced Gröbner basis

pub mod error;
pub mod eval;
pub mod linsolve;
pub mod nonlinsolve;
pub mod real_roots;
pub mod roots;
pub mod sets;
pub mod univariate;

pub use error::SolverError;
pub use eval::{cmp_real_expr, eval_complex_f64, free_symbols, is_definitely_real};
pub use linsolve::{equations_to_linear_system, linsolve, linsolve_matrix};
pub use nonlinsolve::nonlinsolve;
pub use real_roots::{
    DyadicInterval, eval_rootof_decimal, eval_rootof_f64, isolate_real_roots_sqf, real_roots,
    rootof_interval_expr,
};
pub use roots::{poly_roots, poly_roots_with_rootof};
pub use sets::SymSet;
pub use univariate::{Domain, satisfies_equation, solve, solve_in_domain, solveset};

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_core::{Arena, AssumptionBits, parser};
    use rsym_polys::dup::zz::DupZZ;
    use rsym_polys::GroebnerConfig;

    #[test]
    fn vca_real_roots_and_30_digit_evalf() {
        // x^5 - x - 1 = 0 -> unique real root ~1.16730397826141868425604589985
        let f = DupZZ::from_i64_slice(&[-1, -1, 0, 0, 0, 1]);
        let ivs = isolate_real_roots_sqf(&f);
        assert_eq!(ivs.len(), 1);
        let s30 = eval_rootof_decimal(&f, 0, 30).unwrap();
        assert!(
            s30.starts_with("1.16730397826141868425604589985"),
            "got: {s30}"
        );

        // Wilkinson deg 10: (x-1)...(x-10)
        let mut w = DupZZ::one();
        for k in 1..=10 {
            w = w.mul(&DupZZ::from_i64_slice(&[-k, 1]));
        }
        let w_ivs = isolate_real_roots_sqf(&w);
        assert_eq!(w_ivs.len(), 10);
        for (i, iv) in w_ivs.iter().enumerate() {
            let v = iv.midpoint_f64();
            assert!((v - (i + 1) as f64).abs() < 0.6, "root {i}: {v}");
        }
    }

    #[test]
    fn cubic_and_quartic_exact_roots() {
        let mut arena = Arena::new();
        let x = arena.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();
        for src in [
            "x**3 - 2",
            "x**3 - 3*x + 1",
            "(x - 2)*(x + 1)**2",
            "x**4 - 10*x**2 + 1",
            "x**4 - x - 1",
        ] {
            let p = parser::parse_expr(&mut arena, src).unwrap();
            let rs = poly_roots(&mut arena, p, x).unwrap();
            let total_mult: u32 = rs.iter().map(|(_, m)| m).sum();
            let expected = if src.contains("**4") { 4 } else { 3 };
            assert_eq!(total_mult, expected, "wrong root count for {src}");
            for (r, _) in rs {
                assert!(
                    satisfies_equation(&mut arena, p, x, r),
                    "root {} failed {src}",
                    arena.display_expr(r)
                );
            }
        }
    }

    #[test]
    fn solve_pole_radical_transcendental() {
        let mut arena = Arena::new();
        let x = arena.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();

        let rat = parser::parse_expr(&mut arena, "(x**2 - 1)/(x - 1)").unwrap();
        assert_eq!(solve(&mut arena, rat, x).unwrap(), vec![arena.intern_int(-1).unwrap()]);

        let rad_none = parser::parse_expr(&mut arena, "sqrt(x) + 1").unwrap();
        assert!(solve(&mut arena, rad_none, x).unwrap().is_empty());

        let rad_one = parser::parse_expr(&mut arena, "sqrt(x + 2) - x").unwrap();
        assert_eq!(solve(&mut arena, rad_one, x).unwrap(), vec![arena.intern_int(2).unwrap()]);

        let e_eq = parser::parse_expr(&mut arena, "exp(2*x) - 3*exp(x) + 2").unwrap();
        let er = solve(&mut arena, e_eq, x).unwrap();
        assert_eq!(er.len(), 2);

        let s_eq = parser::parse_expr(&mut arena, "sin(x)**2 - 1/2").unwrap();
        let sr = solve(&mut arena, s_eq, x).unwrap();
        assert_eq!(sr.len(), 4, "got: {:?}", sr.iter().map(|&r| arena.display_expr(r)).collect::<Vec<_>>());

        // solveset soundness on infinite periodic solution sets
        let sin_half = parser::parse_expr(&mut arena, "sin(x) - 1/2").unwrap();
        assert!(matches!(
            solveset(&mut arena, sin_half, x, Domain::Reals),
            Err(SolverError::NotImplemented(_))
        ));
        let sin_2 = parser::parse_expr(&mut arena, "sin(x) - 2").unwrap();
        assert_eq!(
            solveset(&mut arena, sin_2, x, Domain::Reals).unwrap(),
            SymSet::EmptySet
        );
        let exp_2 = parser::parse_expr(&mut arena, "exp(x) - 2").unwrap();
        assert!(matches!(
            solveset(&mut arena, exp_2, x, Domain::Reals).unwrap(),
            SymSet::FiniteSet(_)
        ));
        assert!(matches!(
            solveset(&mut arena, exp_2, x, Domain::Complexes),
            Err(SolverError::NotImplemented(_))
        ));
    }

    #[test]
    fn nonlinsolve_circle_parabola_and_cyclic3() {
        let mut arena = Arena::new();
        let x = arena.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();
        let y = arena.intern_symbol("y", AssumptionBits::default_symbol()).unwrap();
        let z = arena.intern_symbol("z", AssumptionBits::default_symbol()).unwrap();

        let e1 = parser::parse_expr(&mut arena, "x**2 + y**2 - 5").unwrap();
        let e2 = parser::parse_expr(&mut arena, "y - x**2 + 1").unwrap();
        let cp = nonlinsolve(&mut arena, &[e1, e2], &[x, y], GroebnerConfig::default()).unwrap();
        match cp {
            SymSet::FiniteTupleSet(ts) => assert_eq!(ts.len(), 4),
            other => panic!("expected 4 tuples, got {}", other.display(&arena)),
        }

        let c1 = parser::parse_expr(&mut arena, "x + y + z").unwrap();
        let c2 = parser::parse_expr(&mut arena, "x*y + y*z + z*x").unwrap();
        let c3 = parser::parse_expr(&mut arena, "x*y*z - 1").unwrap();
        let cyc = nonlinsolve(&mut arena, &[c1, c2, c3], &[x, y, z], GroebnerConfig::default()).unwrap();
        match cyc {
            SymSet::FiniteTupleSet(ts) => assert_eq!(ts.len(), 6),
            other => panic!("expected 6 tuples for Cyclic-3, got {}", other.display(&arena)),
        }
    }
}
