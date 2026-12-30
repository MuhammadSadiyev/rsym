//! Univariate polynomial factorization over $\mathbb{F}_p[x]$:
//! - Distinct-Degree Factorization (DDF)
//! - Equal-Degree Factorization (Cantor–Zassenhaus) with deterministic `SplitMix64`.

use dashu_int::UBig;

use crate::dup::SplitMix64;
use crate::dup::fp::DupFp;

/// Distinct-Degree Factorization on a monic square-free polynomial `f` in $\mathbb{F}_p[x]$.
/// Returns `[(g_d, d), ...]` where `g_d` is the monic product of all irreducible factors of degree `d`.
pub fn ddf(f: &DupFp) -> Vec<(DupFp, usize)> {
    let p = f.p;
    let mut f_cur = f.monic();
    let mut h = DupFp::x(p);
    let mut out = Vec::new();
    let mut d = 1usize;

    while f_cur.degree() >= 2 * d {
        h = h.pow_mod(p, &f_cur);
        let diff = h.sub(&DupFp::x(p));
        let g = diff.gcd(&f_cur);
        if g.degree() > 0 {
            out.push((g.clone(), d));
            f_cur = f_cur.div_exact(&g).expect("DDF factor divides f_cur").monic();
            h = h.rem(&f_cur);
        }
        d += 1;
    }
    if f_cur.degree() > 0 {
        let deg = f_cur.degree();
        out.push((f_cur, deg));
    }
    out
}

/// Cantor–Zassenhaus Equal-Degree Factorization of a monic square-free product `f` of
/// degree-`d` irreducibles over $\mathbb{F}_p[x]$ (odd prime `p >= 3`).
pub fn edf(f: &DupFp, d: usize, rng: &mut SplitMix64) -> Vec<DupFp> {
    let p = f.p;
    debug_assert!(p >= 3 && p % 2 == 1);
    if f.degree() == d {
        return vec![f.monic()];
    }

    let k = f.degree() / d;
    // Exponent e = (p^d - 1) / 2
    let p_d = ubig_pow_usize(UBig::from(p), d);
    let exp = (p_d - UBig::ONE) >> 1;

    let mut factors = vec![f.monic()];
    let mut done = Vec::with_capacity(k);

    while factors.len() + done.len() < k {
        let u = factors.pop().unwrap();
        if u.degree() == d {
            done.push(u);
            continue;
        }
        // Generate deterministic random non-constant polynomial `a` with deg(a) < deg(u).
        let a_deg = 1 + (rng.next_u64() as usize) % (u.degree() - 1).max(1);
        let mut coeffs = Vec::with_capacity(a_deg + 1);
        for _ in 0..a_deg {
            coeffs.push(rng.next_range(p));
        }
        coeffs.push(1 + rng.next_range(p - 1));
        let a = DupFp::from_vec(p, coeffs);

        let g1 = a.gcd(&u);
        let split = if g1.degree() > 0 && g1.degree() < u.degree() {
            g1
        } else {
            let b = a.pow_mod_ubig(&exp, &u).sub(&DupFp::one(p));
            b.gcd(&u)
        };

        if split.degree() > 0 && split.degree() < u.degree() {
            let q = u.div_exact(&split).expect("EDF split divides u").monic();
            for part in [split.monic(), q] {
                if part.degree() == d {
                    done.push(part);
                } else {
                    factors.push(part);
                }
            }
        } else {
            factors.push(u);
        }
    }
    done.extend(factors);
    done
}

/// Completely factors a square-free polynomial over $\mathbb{F}_p[x]$ (odd prime `p >= 3`)
/// into sorted monic irreducibles using deterministic fixed-seed `SplitMix64`.
pub fn factor_sqf_fp(f: &DupFp) -> Vec<DupFp> {
    let f_monic = f.monic();
    if f_monic.degree() <= 1 {
        return if f_monic.degree() == 1 {
            vec![f_monic]
        } else {
            Vec::new()
        };
    }

    let mut rng = SplitMix64::new(SplitMix64::DEFAULT_SEED);
    let mut out = Vec::new();
    for (g, d) in ddf(&f_monic) {
        if g.degree() == d {
            out.push(g);
        } else {
            out.extend(edf(&g, d, &mut rng));
        }
    }
    out.sort_by(|a, b| a.degree().cmp(&b.degree()).then_with(|| a.coeffs.cmp(&b.coeffs)));

    #[cfg(debug_assertions)]
    {
        let mut prod = DupFp::one(f.p);
        for fac in &out {
            prod = prod.mul(fac);
        }
        debug_assert_eq!(prod, f_monic, "factor_sqf_fp product mismatch");
    }
    out
}

fn ubig_pow_usize(mut base: UBig, mut exp: usize) -> UBig {
    let mut acc = UBig::ONE;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc *= &base;
        }
        exp >>= 1;
        if exp > 0 {
            base = &base * &base;
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_fp_deterministic_and_exact() {
        let p = 101u64;
        // x^12 - 1 mod 101
        let mut coeffs = vec![0u64; 13];
        coeffs[0] = p - 1;
        coeffs[12] = 1;
        let f = DupFp::from_vec(p, coeffs);
        let fac1 = factor_sqf_fp(&f);
        let fac2 = factor_sqf_fp(&f);
        assert_eq!(fac1, fac2);
        let mut prod = DupFp::one(p);
        for fac in &fac1 {
            assert_eq!(fac.lc(), 1);
            prod = prod.mul(fac);
        }
        assert_eq!(prod, f);
    }
}
