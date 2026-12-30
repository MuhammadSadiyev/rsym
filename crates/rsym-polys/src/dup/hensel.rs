//! Balanced-tree quadratic Hensel lifting for monic polynomials modulo $M = p^k$.
//!
//! Includes a pure `u64`/`u128` fast path when $M < 2^{62}$ (zero `IBig` allocations
//! for typical degree 8–60 integer polynomials like `S_3`, `S_4`, `x^60 - 1`, etc.).

use dashu_int::{IBig, UBig};

use crate::dup::fp::DupFp;
use crate::dup::zz::{DupZZ, ibig_mod_u64, mod_inv_ubig, pos_mod};

/// Lifts a coprime monic factorization `f_orig ≡ lc(f_orig) * prod(factors_p) (mod p)`
/// up to modulus `M = p^k > target_bound`.
///
/// Returns `(u_lifted, M)` where each `u_lifted[i]` is monic modulo `M` and
/// `lc(f_orig) * prod(u_lifted) ≡ f_orig (mod M)`.
pub fn hensel_lift_monic(
    f_orig: &DupZZ,
    factors_p: &[DupFp],
    p: u64,
    target_bound: &UBig,
) -> (Vec<DupZZ>, UBig) {
    let p_ub = UBig::from(p);
    let mut modulus = p_ub.clone();
    while &modulus <= target_bound {
        modulus = &modulus * &p_ub;
    }

    let lc = f_orig.lc();
    let lc_inv = mod_inv_ubig(&lc, &modulus).expect("p does not divide lc(f)");

    // Pure `u64`/`u128` fast path when `modulus < 2^62` (zero `IBig` churn!).
    let lifted = if let Ok(m_u64) = u64::try_from(&modulus)
        && m_u64 < (1u64 << 62)
    {
        let lc_inv_u64 = u64::try_from(&lc_inv).unwrap();
        let f_monic_u64: Vec<u64> = f_orig
            .coeffs
            .iter()
            .map(|c| (((ibig_mod_u64(c, m_u64) as u128) * (lc_inv_u64 as u128)) % (m_u64 as u128)) as u64)
            .collect();
        let lifted_u64 = lift_tree_u64(&f_monic_u64, factors_p, p, m_u64);
        lifted_u64
            .into_iter()
            .map(|cs| DupZZ::from_ibig_vec(cs.into_iter().map(IBig::from).collect()))
            .collect()
    } else {
        let f_monic = f_orig.scale(&IBig::from(lc_inv)).pos_mod(&modulus);
        lift_tree(&f_monic, factors_p, p, &modulus)
    };

    #[cfg(debug_assertions)]
    {
        let mut prod = DupZZ::one();
        for u in &lifted {
            prod = prod.mul_mod(u, &modulus);
        }
        let check = prod.scale(&lc).pos_mod(&modulus);
        debug_assert_eq!(
            check,
            f_orig.pos_mod(&modulus),
            "Hensel lift invariant failed mod M"
        );
    }

    (lifted, modulus)
}

// --- Pure `u64`/`u128` balanced-tree quadratic Hensel lifting (`m < 2^62`) ---

#[inline]
fn sub_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    if a >= b { a - b } else { a + m - b }
}

#[inline]
fn add_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    let s = a + b;
    if s >= m { s - m } else { s }
}

fn trim_u64(v: &mut Vec<u64>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

fn mul_mod_u64_poly(a: &[u64], b: &[u64], m: u64) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let m128 = m as u128;
    let mut acc = vec![0u128; a.len() + b.len() - 1];
    let guard = u128::MAX - (m128 - 1) * (m128 - 1);
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0 {
            continue;
        }
        let a128 = ai as u128;
        for (j, &bj) in b.iter().enumerate() {
            let v = acc[i + j] + a128 * (bj as u128);
            acc[i + j] = if v >= guard { v % m128 } else { v };
        }
    }
    let mut out: Vec<u64> = acc.into_iter().map(|v| (v % m128) as u64).collect();
    trim_u64(&mut out);
    out
}

fn add_mod_u64_poly(a: &[u64], b: &[u64], m: u64) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        out.push(add_mod_u64(av, bv, m));
    }
    trim_u64(&mut out);
    out
}

fn sub_mod_u64_poly(a: &[u64], b: &[u64], m: u64) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        out.push(sub_mod_u64(av, bv, m));
    }
    trim_u64(&mut out);
    out
}

fn div_rem_monic_u64_poly(f: &[u64], g: &[u64], m: u64) -> (Vec<u64>, Vec<u64>) {
    let dg = g.len() - 1;
    let m128 = m as u128;
    let mut rem: Vec<u64> = f.iter().map(|&c| c % m).collect();
    trim_u64(&mut rem);
    if rem.len() <= dg {
        return (Vec::new(), rem);
    }
    let q_len = rem.len() - dg;
    let mut q = vec![0u64; q_len];
    for i in (0..q_len).rev() {
        let qi = rem[i + dg];
        rem[i + dg] = 0;
        if qi == 0 {
            continue;
        }
        q[i] = qi;
        let q128 = qi as u128;
        for j in 0..dg {
            if g[j] != 0 {
                let prod = ((q128 * (g[j] as u128)) % m128) as u64;
                rem[i + j] = sub_mod_u64(rem[i + j], prod, m);
            }
        }
    }
    trim_u64(&mut q);
    trim_u64(&mut rem);
    (q, rem)
}

fn lift_tree_u64(f_monic: &[u64], factors_p: &[DupFp], p: u64, target_m: u64) -> Vec<Vec<u64>> {
    if factors_p.len() == 1 {
        let mut v: Vec<u64> = f_monic.iter().map(|&c| c % target_m).collect();
        trim_u64(&mut v);
        return vec![v];
    }
    let mid = factors_p.len() / 2;
    let left_p = &factors_p[..mid];
    let right_p = &factors_p[mid..];

    let mut g0_p = DupFp::one(p);
    for fp in left_p {
        g0_p = g0_p.mul(fp);
    }
    let mut h0_p = DupFp::one(p);
    for fp in right_p {
        h0_p = h0_p.mul(fp);
    }

    let (g_m, h_m) = lift_pair_quadratic_u64(f_monic, &g0_p, &h0_p, target_m);
    let mut out = lift_tree_u64(&g_m, left_p, p, target_m);
    out.extend(lift_tree_u64(&h_m, right_p, p, target_m));
    out
}

fn lift_pair_quadratic_u64(
    f: &[u64],
    g0_p: &DupFp,
    h0_p: &DupFp,
    target_m: u64,
) -> (Vec<u64>, Vec<u64>) {
    let p = g0_p.p;
    let (gcd_p, s0_p, t0_p) = g0_p.xgcd(h0_p);
    debug_assert!(gcd_p.is_one());

    let mut g = g0_p.coeffs.clone();
    let mut h = h0_p.coeffs.clone();
    let mut s = s0_p.coeffs.clone();
    let mut t = t0_p.coeffs.clone();
    let mut cur_m = p;

    while cur_m < target_m {
        let m_next = match cur_m.checked_mul(cur_m) {
            Some(sq) if sq <= target_m => sq,
            _ => target_m,
        };

        let f_mod: Vec<u64> = f.iter().map(|&c| c % m_next).collect();
        let gh = mul_mod_u64_poly(&g, &h, m_next);
        let e = sub_mod_u64_poly(&f_mod, &gh, m_next);
        let se = mul_mod_u64_poly(&s, &e, m_next);
        let (q, r) = div_rem_monic_u64_poly(&se, &h, m_next);
        let te = mul_mod_u64_poly(&t, &e, m_next);
        let qg = mul_mod_u64_poly(&q, &g, m_next);
        let g_next = add_mod_u64_poly(&add_mod_u64_poly(&g, &te, m_next), &qg, m_next);
        let h_next = add_mod_u64_poly(&h, &r, m_next);

        if m_next < target_m {
            let sg = mul_mod_u64_poly(&s, &g_next, m_next);
            let th = mul_mod_u64_poly(&t, &h_next, m_next);
            let e2 = sub_mod_u64_poly(&add_mod_u64_poly(&sg, &th, m_next), &[1], m_next);
            let se2 = mul_mod_u64_poly(&s, &e2, m_next);
            let (q2, r2) = div_rem_monic_u64_poly(&se2, &h_next, m_next);
            let s_next = sub_mod_u64_poly(&s, &r2, m_next);
            let te2 = mul_mod_u64_poly(&t, &e2, m_next);
            let q2g = mul_mod_u64_poly(&q2, &g_next, m_next);
            let t_next = sub_mod_u64_poly(&sub_mod_u64_poly(&t, &te2, m_next), &q2g, m_next);
            s = s_next;
            t = t_next;
        }

        g = g_next;
        h = h_next;
        cur_m = m_next;
    }

    (g, h)
}

// --- Arbitrary-precision `IBig` balanced-tree quadratic Hensel lifting ---

fn lift_tree(f_monic: &DupZZ, factors_p: &[DupFp], p: u64, target_m: &UBig) -> Vec<DupZZ> {
    if factors_p.len() == 1 {
        return vec![f_monic.pos_mod(target_m)];
    }
    let mid = factors_p.len() / 2;
    let left_p = &factors_p[..mid];
    let right_p = &factors_p[mid..];

    let mut g0_p = DupFp::one(p);
    for fp in left_p {
        g0_p = g0_p.mul(fp);
    }
    let mut h0_p = DupFp::one(p);
    for fp in right_p {
        h0_p = h0_p.mul(fp);
    }

    let (g_m, h_m) = lift_pair_quadratic(f_monic, &g0_p, &h0_p, target_m);
    let mut out = lift_tree(&g_m, left_p, p, target_m);
    out.extend(lift_tree(&h_m, right_p, p, target_m));
    out
}

fn lift_pair_quadratic(f: &DupZZ, g0_p: &DupFp, h0_p: &DupFp, target_m: &UBig) -> (DupZZ, DupZZ) {
    let p = g0_p.p;
    let (gcd_p, s0_p, t0_p) = g0_p.xgcd(h0_p);
    debug_assert!(gcd_p.is_one(), "Hensel lift factors must be coprime mod p");

    let mut g = DupZZ::from_ibig_vec(g0_p.coeffs.iter().map(|&c| IBig::from(c)).collect());
    let mut h = DupZZ::from_ibig_vec(h0_p.coeffs.iter().map(|&c| IBig::from(c)).collect());
    let mut s = DupZZ::from_ibig_vec(s0_p.coeffs.iter().map(|&c| IBig::from(c)).collect());
    let mut t = DupZZ::from_ibig_vec(t0_p.coeffs.iter().map(|&c| IBig::from(c)).collect());
    let mut cur_m = UBig::from(p);

    while &cur_m < target_m {
        let m_next = {
            let sq = &cur_m * &cur_m;
            if &sq > target_m { target_m.clone() } else { sq }
        };

        let f_mod = f.pos_mod(&m_next);
        let e = f_mod.sub(&g.mul_mod(&h, &m_next)).pos_mod(&m_next);
        let (q, r) = s.mul_mod(&e, &m_next).div_rem_monic_mod(&h, &m_next);
        let g_next = g
            .add(&t.mul_mod(&e, &m_next))
            .add(&q.mul_mod(&g, &m_next))
            .pos_mod(&m_next);
        let h_next = h.add(&r).pos_mod(&m_next);

        if &m_next < target_m {
            let e2 = s
                .mul_mod(&g_next, &m_next)
                .add(&t.mul_mod(&h_next, &m_next))
                .sub(&DupZZ::one())
                .pos_mod(&m_next);
            let (q2, r2) = s.mul_mod(&e2, &m_next).div_rem_monic_mod(&h_next, &m_next);
            let s_next = s.sub(&r2).pos_mod(&m_next);
            let t_next = t
                .sub(&t.mul_mod(&e2, &m_next))
                .sub(&q2.mul_mod(&g_next, &m_next))
                .pos_mod(&m_next);
            s = s_next;
            t = t_next;
        }

        g = g_next;
        h = h_next;
        cur_m = m_next;
    }

    for poly in [&mut g, &mut h] {
        let deg = poly.degree();
        poly.coeffs[deg] = pos_mod(&poly.coeffs[deg], target_m);
        debug_assert_eq!(poly.coeffs[deg], IBig::ONE);
    }

    (g, h)
}
