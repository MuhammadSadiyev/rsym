//! Univariate `ZZ[x]` GCD (small-prime modular CRT + Brown–Collins subresultant PRS)
//! and Yun/GCD characteristic-0 square-free decomposition (`sqf_list`).

use dashu_int::ops::{BitTest, UnsignedAbs};
use dashu_int::{IBig, UBig};

use crate::dup::fp::{mod_inv, mod_mul, mod_sub};
use crate::dup::prev_prime_u64;
use crate::dup::zz::{DupZZ, gcd_ubig, ibig_mod_u64};

/// Brown–Collins Subresultant PRS GCD on primitive, positive-LC polynomials.
pub fn gcd_subresultant(a: &DupZZ, b: &DupZZ) -> DupZZ {
    if a.is_zero() {
        return b.make_pos_lc();
    }
    if b.is_zero() {
        return a.make_pos_lc();
    }
    let (_, mut u) = a.primitive_part();
    let (_, mut v) = b.primitive_part();
    if u.degree() < v.degree() {
        std::mem::swap(&mut u, &mut v);
    }
    if v.degree() == 0 {
        return DupZZ::one();
    }

    let mut g = IBig::ONE;
    let mut h = IBig::ONE;
    loop {
        let delta = (u.degree() - v.degree()) as u32;
        let (_, r) = u.pseudo_div_rem(&v);
        if r.is_zero() {
            return v.primitive_part().1;
        }
        if r.degree() == 0 {
            return DupZZ::one();
        }
        let h_pow = ibig_pow_u32(&h, delta);
        let denom = &g * &h_pow;
        u = v;
        let lc_u = u.lc();
        v = r.div_exact_scalar(&denom);
        g = lc_u;
        if delta == 0 {
            // Impossible in Euclidean loop since deg strictly drops, kept for safety.
        } else {
            let g_pow = ibig_pow_u32(&g, delta);
            let h_prev_pow = ibig_pow_u32(&h, delta - 1);
            h = g_pow / h_prev_pow;
        }
    }
}

fn ibig_pow_u32(base: &IBig, mut exp: u32) -> IBig {
    let mut acc = IBig::ONE;
    let mut b = base.clone();
    while exp > 0 {
        if (exp & 1) == 1 {
            acc *= &b;
        }
        exp >>= 1;
        if exp > 0 {
            b = &b * &b;
        }
    }
    acc
}

/// Char–Geddes–Gonnet heuristic univariate GCD over $\mathbb{Z}[x]$ (fast path for
/// small/moderate integer coefficients; proven exact via `try_div_exact` before returning).
fn dup_zz_heu_gcd(fa: &DupZZ, gb: &DupZZ) -> Option<DupZZ> {
    let max_deg = fa.degree().max(gb.degree());
    if max_deg > 256 || max_deg == 0 {
        return None;
    }
    let min_norm = fa.max_norm().min(gb.max_norm());
    let mut xi = IBig::from((min_norm << 1) + UBig::from(29u32));

    for _ in 0..4 {
        let xi_bits = xi.clone().unsigned_abs().bit_len();
        if xi_bits.saturating_mul(max_deg) > 4096 {
            return None;
        }
        let va = fa.eval_ibig(&xi).unsigned_abs();
        let vb = gb.eval_ibig(&xi).unsigned_abs();
        let g_int = gcd_ubig(va, vb);
        if g_int == UBig::ONE {
            return Some(DupZZ::one());
        }
        if g_int == UBig::ZERO {
            xi = &xi * IBig::from(7u32) + IBig::from(3u32);
            continue;
        }
        // Symmetric base-`xi` unpacking.
        let half = IBig::from(xi.clone().unsigned_abs() >> 1);
        let mut cur = IBig::from(g_int);
        let mut coeffs = Vec::new();
        while cur != IBig::ZERO {
            let mut rem = &cur % &xi;
            if rem > half {
                rem -= &xi;
            }
            cur = (&cur - &rem) / &xi;
            coeffs.push(rem);
        }
        let cand = DupZZ::from_ibig_vec(coeffs).primitive_part().1;
        if !cand.is_zero()
            && cand.degree() <= fa.degree().min(gb.degree())
            && fa.try_div_exact(&cand).is_some()
            && gb.try_div_exact(&cand).is_some()
        {
            return Some(cand);
        }
        // Next evaluation point: roughly `xi^(7/6)` / prime-like bump.
        let bump = &xi * IBig::from(73_794u32) / IBig::from(27_011u32);
        xi = if bump > xi {
            bump
        } else {
            &xi * IBig::from(3u32) + IBig::from(1u32)
        };
    }
    None
}

impl DupZZ {
    /// Univariate GCD over $\mathbb{Z}[x]$ with strictly positive leading coefficient
    /// (matches SymPy: `gcd(0, 0) = 0`, `gcd(0, f) = pos_lc(f)`).
    ///
    /// Uses heuristic GCD (`dup_zz_heu_gcd`) fast-path, falling back to 31-bit
    /// Barrett-accelerated modular GCD (Garner CRT + exact trial-division verification).
    pub fn gcd(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.make_pos_lc();
        }
        if other.is_zero() {
            return self.make_pos_lc();
        }
        let (ca, fa) = self.primitive_part();
        let (cb, gb) = other.primitive_part();
        let c = IBig::from(gcd_ubig(ca.unsigned_abs(), cb.unsigned_abs()));

        if fa.degree() == 0 || gb.degree() == 0 {
            return DupZZ::from_ibig(c);
        }
        if fa == gb {
            return fa.scale(&c);
        }
        // Quick divisibility check before heuristic/modular GCD.
        if fa.degree() >= gb.degree() && fa.try_div_exact(&gb).is_some() {
            return gb.scale(&c);
        }
        if gb.degree() >= fa.degree() && gb.try_div_exact(&fa).is_some() {
            return fa.scale(&c);
        }

        // Fast path: heuristic GCD solves typical small/moderate inputs in 1 step!
        if let Some(h) = dup_zz_heu_gcd(&fa, &gb) {
            return h.scale(&c);
        }

        // Fallback: small-prime modular GCD with 31-bit primes (0-divide Barrett `u64` math!).
        let lc_fa = fa.lc();
        let lc_gb = gb.lc();
        let gamma = IBig::from(gcd_ubig(
            lc_fa.clone().unsigned_abs(),
            lc_gb.clone().unsigned_abs(),
        ));
        let max_deg = fa.degree().min(gb.degree());
        let bound_norm = fa.max_norm().min(gb.max_norm());
        let two_bound = (UBig::ONE << (max_deg + 1)) * gamma.clone().unsigned_abs() * bound_norm;

        let mut p_cursor = (1u64 << 31) - 1;
        let mut h_coeffs: Vec<IBig> = Vec::new();
        let mut modulus = UBig::ONE;
        let mut cur_deg: usize = usize::MAX;
        let mut last_cand: Option<DupZZ> = None;

        while let Some(p) = prev_prime_u64(p_cursor) {
            p_cursor = p;
            let lca_p = ibig_mod_u64(&lc_fa, p);
            let lcb_p = ibig_mod_u64(&lc_gb, p);
            if lca_p == 0 || lcb_p == 0 {
                continue;
            }
            let ap = fa.reduce_mod_p(p);
            let bp = gb.reduce_mod_p(p);
            let mut gp = ap.gcd(&bp);
            let deg_p = gp.degree();
            if deg_p == 0 {
                return DupZZ::from_ibig(c);
            }

            let gamma_p = ibig_mod_u64(&gamma, p);
            gp = gp.scale(gamma_p);

            if deg_p < cur_deg {
                cur_deg = deg_p;
                h_coeffs = gp.coeffs.into_iter().map(IBig::from).collect();
                modulus = UBig::from(p);
                last_cand = None;
            } else if deg_p > cur_deg {
                continue;
            } else {
                let m_mod_p = {
                    let r = &modulus % UBig::from(p);
                    u64::try_from(&r).unwrap()
                };
                let inv_m = mod_inv(m_mod_p, p);
                let m_ib = IBig::from(modulus.clone());
                for (i, hc) in h_coeffs.iter_mut().enumerate().take(cur_deg + 1) {
                    let hi_mod_p = ibig_mod_u64(hc, p);
                    let delta = mod_mul(mod_sub(gp.coeffs[i], hi_mod_p, p), inv_m, p);
                    if delta != 0 {
                        *hc += &m_ib * IBig::from(delta);
                    }
                }
                modulus *= UBig::from(p);
            }

            let sym = DupZZ::from_mod_sym(&h_coeffs, &modulus);
            let cand = sym.primitive_part().1;
            let stabilized = last_cand.as_ref().is_some_and(|prev| prev == &cand);
            // Early prime-#1 trial division if coefficients sit well inside the modulus!
            let small_enough = sym.max_norm().bit_len().saturating_add(12) < modulus.bit_len();
            if stabilized || small_enough || modulus > two_bound {
                if fa.try_div_exact(&cand).is_some() && gb.try_div_exact(&cand).is_some() {
                    return cand.scale(&c);
                }
                if modulus > two_bound {
                    return gcd_subresultant(&fa, &gb).scale(&c);
                }
            }
            last_cand = Some(cand);
        }

        gcd_subresultant(&fa, &gb).scale(&c)
    }

    /// Characteristic-0 square-free decomposition (Yun / GCD method).
    ///
    /// Returns `(signed_content, vec![(sqf_prim_pos_lc, multiplicity), ...])`
    /// sorted by ascending multiplicity.
    pub fn sqf_list(&self) -> (IBig, Vec<(DupZZ, u32)>) {
        if self.is_zero() {
            return (IBig::ZERO, Vec::new());
        }
        let (content, f) = self.primitive_part();
        if f.degree() == 0 {
            return (content, Vec::new());
        }
        if f.degree() == 1 {
            return (content, vec![(f, 1)]);
        }

        // Standard exact characteristic-0 Yun algorithm on primitive `ZZ[x]`:
        // g = gcd(f, f')
        // w = f / g  (product of all distinct irreducible factors)
        // loop: y = gcd(w, g), z = w / y -> mult m
        let mut g = f.gcd(&f.deriv());
        let mut w = f.try_div_exact(&g).expect("gcd(f, f') divides f");
        let mut out = Vec::new();
        let mut m: u32 = 1;
        while w.degree() > 0 {
            let y = w.gcd(&g);
            let z = w.try_div_exact(&y).expect("y divides w");
            if z.degree() > 0 {
                out.push((z.primitive_part().1, m));
            }
            w = y;
            g = g.try_div_exact(&w).expect("w divides g");
            m += 1;
        }
        (content, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modular_gcd_matches_subresultant_prs() {
        let a = DupZZ::from_i64_slice(&[-6, 11, -6, 1]); // (x-1)(x-2)(x-3)
        let b = DupZZ::from_i64_slice(&[2, -5, 2]); // (2x-1)(x-2)
        let g_mod = a.gcd(&b);
        let g_prs = gcd_subresultant(&a, &b);
        assert_eq!(g_mod, DupZZ::from_i64_slice(&[-2, 1]));
        assert_eq!(g_mod, g_prs);

        // Non-monic with content and big coefficients
        let common = DupZZ::from_i64_slice(&[3, -5, 7]);
        let p1 = common.mul(&DupZZ::from_i64_slice(&[1, 2, 1]).pow(3)).scale(&IBig::from(6));
        let p2 = common.mul(&DupZZ::from_i64_slice(&[-1, 3, 2]).pow(2)).scale(&IBig::from(-9));
        let gm = p1.gcd(&p2);
        let gp = gcd_subresultant(&p1, &p2).scale(&IBig::from(3));
        assert_eq!(gm, gp);
        assert_eq!(gm, common.scale(&IBig::from(3)));

        // Square-free decomposition
        let f = DupZZ::from_i64_slice(&[-1, 1])
            .pow(3)
            .mul(&DupZZ::from_i64_slice(&[1, 0, 1]).pow(2))
            .mul(&DupZZ::from_i64_slice(&[3, 2]))
            .scale(&IBig::from(-5));
        let (c, list) = f.sqf_list();
        assert_eq!(c, IBig::from(-5));
        assert_eq!(list.len(), 3);
        assert_eq!(list[0], (DupZZ::from_i64_slice(&[3, 2]), 1));
        assert_eq!(list[1], (DupZZ::from_i64_slice(&[1, 0, 1]), 2));
        assert_eq!(list[2], (DupZZ::from_i64_slice(&[-1, 1]), 3));
    }
}
