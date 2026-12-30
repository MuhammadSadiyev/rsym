//! Sparse multivariate polynomial engine over `ZZ`/`QQ` for `rsym`.
//!
//! Week 3 architecture (ADR-001 Rev 6):
//! - Bit-packed (`u64`/`u128`) + flat-stride (`Vec<u32>`) monomials (`Lex`/`Grlex`/`Grevlex`).
//! - `PolyZZ`: `i64` fast-path with automatic panic-free `IBig` promotion, Johnson-heap `mul`/`pow`.
//! - `PolyQQ`: common-denominator `PolyZZ / UBig` reusing `PolyZZ::mul`/`pow`.
//! - `NcPoly`: flat-buffer non-commutative polynomial ring with binary exponentiation.
//! - `expand`: full symbolic expansion returning canonical `rsym-core::ExprId` (zero double-`Mul`).
//!
//! (`poly_gcd` is intentionally deferred past Week 4.)

pub mod bridge;
pub mod dup;
pub mod error;
pub mod expand;
pub mod groebner;
pub mod monomial;
pub mod multi;
pub mod noncomm;
pub mod poly_qq;
pub mod poly_zz;

pub use bridge::{arena_max_terms, expr_to_poly_qq, expr_to_poly_zz, poly_qq_to_expr, poly_zz_to_expr};
pub use dup::{DupFp, DupQQ, DupZZ};
pub use error::PolyError;
pub use expand::expand;
pub use groebner::{
    DEFAULT_GROEBNER_MAX_BASIS, DEFAULT_GROEBNER_MAX_COEFF_BITS, DEFAULT_GROEBNER_MAX_STEPS,
    GroebnerConfig, expr_groebner, expr_reduced, groebner_basis, poly_reduced,
};
pub use monomial::{MonomialOrder, MonomialStorage, PackingKind};
pub use multi::{
    expr_apart, expr_cancel, expr_factor, expr_factor_list, expr_gcd, expr_lcm, expr_sqf_list,
    expr_together,
};
pub use noncomm::NcPoly;
pub use poly_qq::PolyQQ;
pub use poly_zz::{CoeffStorageZZ, PolyZZ};

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use rsym_core::{Arena, AssumptionBits, ExprNode, TriBool, num, parser};

    #[test]
    fn poly_zz_mul_pow_div_and_overflow_promotion() {
        let mut arena = Arena::new();
        let x = arena.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();
        let y = arena.intern_symbol("y", AssumptionBits::default_symbol()).unwrap();
        let z = arena.intern_symbol("z", AssumptionBits::default_symbol()).unwrap();
        let gens = [x, y, z];

        let e = parser::parse_expr(&mut arena, "x + y + z + 1").unwrap();
        let p = expr_to_poly_zz(&arena, e, &gens, MonomialOrder::Grevlex).unwrap();
        let p20 = p.pow(20);
        assert_eq!(p20.len(), 1771);
        assert_eq!(p20.storage_kind(), "packed_u64_8");
        assert_eq!(p20.coeff_kind(), "i64");

        // Exact division check
        let fe = parser::parse_expr(&mut arena, "1 + x + y + z").unwrap();
        let f = expr_to_poly_zz(&arena, fe, &gens, MonomialOrder::Grevlex)
            .unwrap()
            .pow(3);
        let ge = parser::parse_expr(&mut arena, "1 + 2*x - y + 3*z").unwrap();
        let g = expr_to_poly_zz(&arena, ge, &gens, MonomialOrder::Grevlex)
            .unwrap()
            .pow(3);
        let fg = f.mul(&g);
        assert_eq!(fg.try_div_exact(&f).unwrap().unwrap(), g);
        assert!(f.try_div_exact(&g).unwrap().is_none());

        // Forced i64 -> IBig overflow promotion (panic-free)
        let big_base = PolyZZ::from_terms(
            1,
            MonomialOrder::Grevlex,
            vec![(vec![1], IBig::from(10_000_000_000_i64)), (vec![0], IBig::ONE)],
        );
        let big_cube = big_base.pow(3);
        assert_eq!(big_cube.coeff_kind(), "IBig");
        let back = poly_zz_to_expr(&mut arena, &big_cube, &[x]).unwrap();
        arena.verify_invariants(back).unwrap();
    }

    #[test]
    fn expand_zero_double_mul_and_noncomm() {
        let mut arena = Arena::new();
        let e = parser::parse_expr(&mut arena, "(x + y + z + 1)**5").unwrap();
        let ex = expand(&mut arena, e).unwrap();
        arena.verify_invariants(ex).unwrap();

        // Check zero double-Mul: NO Mul node with coeff != 1 should exist inside expanded poly!
        if let ExprNode::Add { terms, .. } = *arena.node(ex) {
            for t in arena.add_terms(terms) {
                if let ExprNode::Mul { coeff, .. } = *arena.node(t.term) {
                    assert!(num::is_exact_one(&arena, coeff));
                }
            }
        } else {
            panic!("expected Add");
        }

        // Non-commutative (A + B)**2 -> A**2 + A*B + B*A + B**2
        let a = arena
            .intern_symbol(
                "A",
                AssumptionBits::default_symbol().with_commutative(TriBool::False),
            )
            .unwrap();
        let b = arena
            .intern_symbol(
                "B",
                AssumptionBits::default_symbol().with_commutative(TriBool::False),
            )
            .unwrap();
        let ab_sum = arena.add(a, b).unwrap();
        let two = arena.intern_int(2).unwrap();
        let sq = arena.pow(ab_sum, two).unwrap();
        let ex_nc = expand(&mut arena, sq).unwrap();
        arena.verify_invariants(ex_nc).unwrap();
        if let ExprNode::Add { terms, .. } = *arena.node(ex_nc) {
            assert_eq!(terms.len, 4);
        } else {
            panic!("expected 4-term noncomm Add");
        }
    }

    #[test]
    fn packed_8bit_overflow_widens_without_lane_bleed() {
        for order in [MonomialOrder::Lex, MonomialOrder::Grlex, MonomialOrder::Grevlex] {
            // deg=127 fits in packed_u64_8; multiplying by deg=1 MUST widen without lane bleed!
            let x127 = PolyZZ::from_terms(3, order, vec![(vec![127, 0, 0], IBig::ONE)]);
            let y127 = PolyZZ::from_terms(3, order, vec![(vec![0, 127, 0], IBig::ONE)]);
            let z1 = PolyZZ::from_var(3, order, 2);
            let x1 = PolyZZ::from_var(3, order, 0);
            let y1 = PolyZZ::from_var(3, order, 1);
            assert_eq!(x127.storage_kind(), "packed_u64_8");
            assert_eq!(y127.storage_kind(), "packed_u64_8");

            let prod_x = x127.mul(&x1);
            assert_eq!(prod_x.storage_kind(), "packed_u64_16");
            let mut exps = vec![0u32; 3];
            prod_x.monoms.unpack_into(0, 3, order, &mut exps);
            assert_eq!(exps, vec![128, 0, 0]);
            assert_eq!(prod_x.try_div_exact(&x1).unwrap().unwrap(), x127);

            let sum = x127.add(&y127).add(&z1);
            let xy = x1.add(&y1);
            let prod_mix = sum.mul(&xy);
            assert_eq!(prod_mix.storage_kind(), "packed_u64_16");
            assert_eq!(prod_mix.try_div_exact(&xy).unwrap().unwrap(), sum);

            let mut seen = Vec::new();
            for i in 0..prod_mix.len() {
                prod_mix.monoms.unpack_into(i, 3, order, &mut exps);
                seen.push(exps.clone());
            }
            assert!(seen.contains(&vec![128, 0, 0]));
            assert!(seen.contains(&vec![127, 1, 0]));
            assert!(seen.contains(&vec![1, 127, 0]));
            assert!(seen.contains(&vec![0, 128, 0]));
            assert!(seen.contains(&vec![1, 0, 1]));
            assert!(seen.contains(&vec![0, 1, 1]));

            // deg=255 + deg=1 = 256 (must never wrap u8 or bleed into adjacent variable lanes).
            let x255 = PolyZZ::from_terms(3, order, vec![(vec![255, 0, 0], IBig::ONE)]);
            let y255 = PolyZZ::from_terms(3, order, vec![(vec![0, 255, 0], IBig::ONE)]);
            assert_eq!(x255.storage_kind(), "packed_u64_16");
            let px256 = x255.mul(&x1);
            px256.monoms.unpack_into(0, 3, order, &mut exps);
            assert_eq!(exps, vec![256, 0, 0]);
            assert_eq!(px256.try_div_exact(&x1).unwrap().unwrap(), x255);

            let py256 = y255.mul(&y1);
            py256.monoms.unpack_into(0, 3, order, &mut exps);
            assert_eq!(exps, vec![0, 256, 0]);
            assert_eq!(py256.try_div_exact(&y1).unwrap().unwrap(), y255);

            // deg=32767 + deg=1 = 32768 MUST widen to flat_u32 cleanly.
            let x_max16 = PolyZZ::from_terms(3, order, vec![(vec![32_767, 0, 0], IBig::ONE)]);
            assert_eq!(x_max16.storage_kind(), "packed_u64_16");
            let p_flat = x_max16.mul(&x1);
            assert_eq!(p_flat.storage_kind(), "flat_u32");
            p_flat.monoms.unpack_into(0, 3, order, &mut exps);
            assert_eq!(exps, vec![32_768, 0, 0]);
            assert_eq!(p_flat.try_div_exact(&x1).unwrap().unwrap(), x_max16);
        }
    }

    #[test]
    fn small_i64_min_neg_mul_div_promotes_panic_free() {
        let ord = MonomialOrder::Grevlex;
        let p = PolyZZ::from_i64(2, ord, i64::MIN);
        let neg_one = PolyZZ::from_i64(2, ord, -1);
        let zero = PolyZZ::zero(2, ord);
        assert_eq!(p.coeff_kind(), "i64");

        let expected_pos = -IBig::from(i64::MIN); // 9223372036854775808
        let expected_dbl = IBig::from(i64::MIN) + IBig::from(i64::MIN);

        let negated = p.neg();
        assert_eq!(negated.coeff_kind(), "IBig");
        assert_eq!(negated.coeffs.get_ibig(0), expected_pos);

        let mul_neg1 = p.mul(&neg_one);
        assert_eq!(mul_neg1.coeff_kind(), "IBig");
        assert_eq!(mul_neg1.coeffs.get_ibig(0), expected_pos);

        let scaled = p.scale_ibig(&IBig::from(-1));
        assert_eq!(scaled.coeff_kind(), "IBig");
        assert_eq!(scaled.coeffs.get_ibig(0), expected_pos);

        let subbed = zero.sub(&p);
        assert_eq!(subbed.coeff_kind(), "IBig");
        assert_eq!(subbed.coeffs.get_ibig(0), expected_pos);

        let doubled = p.add(&p);
        assert_eq!(doubled.coeff_kind(), "IBig");
        assert_eq!(doubled.coeffs.get_ibig(0), expected_dbl);

        let divided = p.try_div_exact(&neg_one).unwrap().unwrap();
        assert_eq!(divided.coeff_kind(), "IBig");
        assert_eq!(divided.coeffs.get_ibig(0), expected_pos);
    }

    #[test]
    fn poly_max_terms_budget_stops_fast() {
        let mut arena = Arena::with_limits(Some(50_000), Some(200_000));
        let e = parser::parse_expr(&mut arena, "(x + y + z + w + 1)**100").unwrap();
        let t0 = std::time::Instant::now();
        let err = expand(&mut arena, e).unwrap_err();
        let dt = t0.elapsed();
        assert!(matches!(
            err,
            rsym_core::ArenaError::NodeBudgetExceeded { limit: 50_000 }
        ));
        let max_ms = if cfg!(debug_assertions) { 500 } else { 50 };
        assert!(
            dt.as_millis() < max_ms,
            "DoS expand took {} ms (must be < {max_ms} ms)",
            dt.as_millis()
        );
    }
}
