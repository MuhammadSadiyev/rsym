//! Multivariate `PolyZZ`/`PolyQQ` GCD (`gcd_heu` + Brown modular GCD + PRS safety net) and `sqf_list`.

use std::collections::BTreeMap;

use dashu_int::ops::{BitTest, UnsignedAbs};
use dashu_int::{IBig, UBig};

use crate::dup::fp::{DupFp, mod_inv, mod_mul, mod_sub};
use crate::dup::prev_prime_u64;
use crate::dup::zz::{ibig_mod_u64, sym_mod};
use crate::multi::poly_zz_to_terms;
use crate::poly_qq::PolyQQ;
use crate::poly_zz::PolyZZ;

/// Maximum number of PRS iterations before aborting coefficient swell.
const MAX_PRS_STEPS: usize = 512;
/// Maximum coefficient bit-length allowed inside `gcd_prs_multi`.
const MAX_PRS_BITS: usize = 2_000_000;
/// Maximum evaluation points tried per recursion level in `mp_fp_gcd`.
const MAX_EVAL_POINTS: u64 = 100_000;
/// Cauchy-bound safety margin added to `2 * min_norm` in `gcd_heu_multi`.
const HEU_MARGIN: u32 = 29;

/// Evaluates `poly` mod `p` at `x_u = alphas[u]` for all `u != main_var`, storing dense
/// coefficients of `x_{main_var}` in `out` (length `deg + 1`).
fn eval_poly_mod_p_into(
    poly: &PolyZZ,
    main_var: usize,
    common: &[usize],
    pows: &[Vec<u64>],
    p: u64,
    exps: &mut [u32],
    out: &mut [u64],
) {
    out.fill(0);
    let p_i64 = p as i64;
    for i in 0..poly.len() {
        poly.monoms.unpack_into(i, poly.nvars, poly.order, exps);
        let mut val = match &poly.coeffs {
            crate::poly_zz::CoeffStorageZZ::Small(v) => v[i].rem_euclid(p_i64) as u64,
            crate::poly_zz::CoeffStorageZZ::Big(v) => ibig_mod_u64(&v[i], p),
        };
        if val == 0 {
            continue;
        }
        for &u in common {
            if u != main_var {
                let e = exps[u] as usize;
                if e != 0 {
                    val = mod_mul(val, pows[u][e], p);
                }
            }
        }
        let d = exps[main_var] as usize;
        let mut sum = out[d] + val;
        if sum >= p {
            sum -= p;
        }
        out[d] = sum;
    }
}

/// Exact modular coprimality certificate for primitive multivariate `PolyZZ` (`active == common`).
///
/// For every `v in common`, checks whether a deterministic evaluation point mod `p = 2^31 - 1`
/// preserves both `deg_v(fa)` and `deg_v(gb)` and yields a univariate GCD of degree `0`.
/// If true for all `v in common`, no non-constant common factor can exist (100% exact).
fn is_coprime_modular_fast(fa: &PolyZZ, gb: &PolyZZ, common: &[usize]) -> bool {
    const P: u64 = 2_147_483_647; // 2^31 - 1
    let nvars = fa.nvars;
    let mut max_degs = vec![0usize; nvars];
    let mut deg_a = vec![0usize; nvars];
    let mut deg_b = vec![0usize; nvars];
    for &v in common {
        let da = fa.degree_in(v) as usize;
        let db = gb.degree_in(v) as usize;
        deg_a[v] = da;
        deg_b[v] = db;
        max_degs[v] = da.max(db);
    }

    let mut exps = vec![0u32; nvars];
    let mut pows: Vec<Vec<u64>> = (0..nvars)
        .map(|u| Vec::with_capacity(max_degs[u] + 1))
        .collect();
    let mut ca = Vec::new();
    let mut cb = Vec::new();

    for &v in common {
        let da = deg_a[v];
        let db = deg_b[v];
        ca.resize(da + 1, 0);
        cb.resize(db + 1, 0);
        let mut proved_v = false;

        for trial in 0..4u64 {
            for &u in common {
                if u == v {
                    continue;
                }
                let raw = ((trial + 1) * 17 + (u as u64 + 1) * 31 + (v as u64) * 13 + 7) % P;
                let alpha = if raw == 0 { 1 } else { raw };
                let tab = &mut pows[u];
                tab.clear();
                let mut cur = 1u64;
                tab.push(cur);
                for _ in 1..=max_degs[u] {
                    cur = mod_mul(cur, alpha, P);
                    tab.push(cur);
                }
            }

            eval_poly_mod_p_into(fa, v, common, &pows, P, &mut exps, &mut ca);
            if ca[da] == 0 {
                continue;
            }
            eval_poly_mod_p_into(gb, v, common, &pows, P, &mut exps, &mut cb);
            if cb[db] == 0 {
                continue;
            }

            let ua = DupFp::from_vec(P, ca.clone());
            let ub = DupFp::from_vec(P, cb.clone());
            if ua.gcd(&ub).degree() > 0 {
                return false;
            }
            proved_v = true;
            break;
        }

        if !proved_v {
            return false;
        }
    }
    true
}

/// Heuristic multivariate GCD fast-path (Char–Geddes–Gonnet recursive substitution).
fn gcd_heu_multi(fa: &PolyZZ, gb: &PolyZZ, active: &[usize]) -> Option<PolyZZ> {
    if active.len() < 2 {
        return None;
    }
    let last_var = *active.last().unwrap();
    let max_deg = fa.degree_in(last_var).max(gb.degree_in(last_var)) as usize;
    if max_deg == 0 || max_deg > 128 {
        return None;
    }
    let min_norm = fa.max_norm().min(gb.max_norm());
    let mut xi = IBig::from((min_norm << 1) + UBig::from(HEU_MARGIN));
    let cauchy_guard = UBig::from(HEU_MARGIN - 1);

    for _ in 0..4 {
        let xi_bits = xi.clone().unsigned_abs().bit_len();
        if xi_bits.saturating_mul(max_deg) > 4096 {
            return None;
        }
        let fa_ev = fa.eval_var_ibig(last_var, &xi);
        let gb_ev = gb.eval_var_ibig(last_var, &xi);
        let g_ev = fa_ev.gcd(&gb_ev);
        if g_ev.is_zero() {
            xi = &xi * IBig::from(7u32) + IBig::from(3u32);
            continue;
        }

        // Unpack each `(x_0, ..., x_{n-2})` coefficient in centered symmetric base `xi`.
        let half = IBig::from(xi.clone().unsigned_abs() >> 1);
        let mut terms = Vec::new();
        for (mut exps, val) in poly_zz_to_terms(&g_ev) {
            let mut cur = val;
            let mut deg_k = 0u32;
            while cur != IBig::ZERO {
                let mut rem = &cur % &xi;
                if rem > half {
                    rem -= &xi;
                }
                if rem < -&half {
                    rem += &xi;
                }
                cur = (&cur - &rem) / &xi;
                if rem != IBig::ZERO {
                    exps[last_var] = deg_k;
                    terms.push((exps.clone(), rem));
                }
                deg_k += 1;
            }
        }
        let (raw_cont, cand) = PolyZZ::from_terms(fa.nvars, fa.order, terms).content_pos_lc();
        let raw_cont_abs = raw_cont.unsigned_abs();
        if cand.is_constant() {
            // By Cauchy's root bound, any non-constant `last_var`-only common divisor `h(y)`
            // satisfies `|h(xi)| > HEU_MARGIN - 1` when `xi >= 2 * min_norm + HEU_MARGIN`.
            if raw_cont_abs < cauchy_guard {
                return Some(PolyZZ::one(fa.nvars, fa.order));
            }
        } else if let (Some(cfa), Some(cgb)) = (
            fa.try_div_exact(&cand).ok().flatten(),
            gb.try_div_exact(&cand).ok().flatten(),
        ) {
            if raw_cont_abs < cauchy_guard {
                return Some(cand);
            }
            let extra = cfa.gcd(&cgb);
            return Some(cand.mul(&extra).content_pos_lc().1);
        }

        let bump = &xi * IBig::from(73_794u32) / IBig::from(27_011u32);
        xi = if bump > xi {
            bump
        } else {
            &xi * IBig::from(3u32) + IBig::from(1u32)
        };
    }
    None
}

// --- Brown Modular GCD over `GF(p)[x_0, ..., x_{k-1}]` (dense recursive representation) ---

#[derive(Clone, Debug, Eq, PartialEq)]
enum MpFp {
    /// Univariate dense polynomial over `GF(p)` in `x_0`.
    Uni(DupFp),
    /// Multivariate polynomial in `x_{level}` whose coeffs are `MpFp` at `level - 1`.
    Multi { p: u64, coeffs: Vec<MpFp> },
}

impl MpFp {
    fn zero(p: u64, level: usize) -> Self {
        if level == 0 {
            MpFp::Uni(DupFp::zero(p))
        } else {
            MpFp::Multi {
                p,
                coeffs: Vec::new(),
            }
        }
    }

    fn one(p: u64, level: usize) -> Self {
        if level == 0 {
            MpFp::Uni(DupFp::one(p))
        } else {
            MpFp::Multi {
                p,
                coeffs: vec![Self::one(p, level - 1)],
            }
        }
    }

    fn is_zero(&self) -> bool {
        match self {
            MpFp::Uni(u) => u.is_zero(),
            MpFp::Multi { coeffs, .. } => coeffs.is_empty(),
        }
    }

    /// Returns `true` iff `self` is a non-zero scalar constant in `GF(p)`.
    fn is_const_scalar(&self) -> bool {
        match self {
            MpFp::Uni(u) => u.coeffs.len() == 1,
            MpFp::Multi { coeffs, .. } => coeffs.len() == 1 && coeffs[0].is_const_scalar(),
        }
    }

    fn trim(&mut self) {
        if let MpFp::Multi { coeffs, .. } = self {
            while coeffs.last().is_some_and(MpFp::is_zero) {
                coeffs.pop();
            }
        }
    }

    fn deg(&self) -> usize {
        match self {
            MpFp::Uni(u) => u.degree(),
            MpFp::Multi { coeffs, .. } => coeffs.len().saturating_sub(1),
        }
    }

    fn deg_main(&self) -> usize {
        match self {
            MpFp::Uni(u) => u.degree(),
            MpFp::Multi { coeffs, .. } => coeffs.iter().map(MpFp::deg_main).max().unwrap_or(0),
        }
    }

    fn modulus(&self) -> u64 {
        match self {
            MpFp::Uni(u) => u.p,
            MpFp::Multi { p, .. } => *p,
        }
    }

    fn scale_scalar(&self, s: u64) -> Self {
        let p = self.modulus();
        let s = s % p;
        if s == 0 {
            return Self::zero(p, self.level());
        }
        if s == 1 {
            return self.clone();
        }
        match self {
            MpFp::Uni(u) => MpFp::Uni(u.scale(s)),
            MpFp::Multi { p, coeffs } => {
                let mut res = MpFp::Multi {
                    p: *p,
                    coeffs: coeffs.iter().map(|c| c.scale_scalar(s)).collect(),
                };
                res.trim();
                res
            }
        }
    }

    fn level(&self) -> usize {
        match self {
            MpFp::Uni(_) => 0,
            MpFp::Multi { coeffs, .. } => coeffs.first().map_or(1, |c| c.level() + 1),
        }
    }

    /// Scalar leading coefficient in recursive lex order `(x_top, ..., x_0)`.
    fn lc_lex_scalar(&self) -> u64 {
        match self {
            MpFp::Uni(u) => u.lc(),
            MpFp::Multi { coeffs, .. } => coeffs.last().map_or(0, MpFp::lc_lex_scalar),
        }
    }

    fn make_monic_lex(&self) -> Self {
        let lc = self.lc_lex_scalar();
        if lc == 0 || lc == 1 {
            return self.clone();
        }
        self.scale_scalar(mod_inv(lc, self.modulus()))
    }

    /// Evaluates a level-0 `MpFp::Uni` at scalar `alpha` mod `p`.
    fn eval_uni_scalar(&self, alpha: u64) -> u64 {
        match self {
            MpFp::Uni(u) => u.eval(alpha),
            MpFp::Multi { .. } => panic!("eval_uni_scalar called on Multi"),
        }
    }

    /// Evaluates `x_{level} = alpha`, returning a level-`(level - 1)` polynomial.
    fn eval_top(&self, alpha: u64, level: usize) -> MpFp {
        debug_assert!(level >= 1);
        match self {
            MpFp::Uni(_) => panic!("cannot eval_top on Uni"),
            MpFp::Multi { p, coeffs } => {
                if coeffs.is_empty() {
                    return Self::zero(*p, level - 1);
                }
                let mut acc = coeffs.last().unwrap().clone();
                for c in coeffs.iter().rev().skip(1) {
                    acc = acc.scale_scalar(alpha).add(c, level - 1);
                }
                acc
            }
        }
    }

    fn add(&self, other: &Self, _level: usize) -> Self {
        match (self, other) {
            (MpFp::Uni(a), MpFp::Uni(b)) => MpFp::Uni(a.add(b)),
            (MpFp::Multi { p, coeffs: a }, MpFp::Multi { coeffs: b, .. }) => {
                let n = a.len().max(b.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    match (a.get(i), b.get(i)) {
                        (Some(x), Some(y)) => out.push(x.add(y, _level - 1)),
                        (Some(x), None) => out.push(x.clone()),
                        (None, Some(y)) => out.push(y.clone()),
                        (None, None) => unreachable!(),
                    }
                }
                let mut res = MpFp::Multi { p: *p, coeffs: out };
                res.trim();
                res
            }
            _ => unreachable!("level mismatch in add"),
        }
    }

    fn sub(&self, other: &Self, level: usize) -> Self {
        match (self, other) {
            (MpFp::Uni(a), MpFp::Uni(b)) => MpFp::Uni(a.sub(b)),
            (MpFp::Multi { p, coeffs: a }, MpFp::Multi { coeffs: b, .. }) => {
                let n = a.len().max(b.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    match (a.get(i), b.get(i)) {
                        (Some(x), Some(y)) => out.push(x.sub(y, level - 1)),
                        (Some(x), None) => out.push(x.clone()),
                        (None, Some(y)) => {
                            out.push(Self::zero(*p, level - 1).sub(y, level - 1))
                        }
                        (None, None) => unreachable!(),
                    }
                }
                let mut res = MpFp::Multi { p: *p, coeffs: out };
                res.trim();
                res
            }
            _ => unreachable!("level mismatch in sub"),
        }
    }

    fn mul(&self, other: &Self, level: usize) -> Self {
        match (self, other) {
            (MpFp::Uni(a), MpFp::Uni(b)) => MpFp::Uni(a.mul(b)),
            (MpFp::Multi { p, coeffs: a }, MpFp::Multi { coeffs: b, .. }) => {
                if a.is_empty() || b.is_empty() {
                    return Self::zero(*p, level);
                }
                let sub_lvl = level - 1;
                let mut acc = vec![Self::zero(*p, sub_lvl); a.len() + b.len() - 1];
                for (i, ai) in a.iter().enumerate() {
                    if ai.is_zero() {
                        continue;
                    }
                    for (j, bj) in b.iter().enumerate() {
                        if !bj.is_zero() {
                            let prod = ai.mul(bj, sub_lvl);
                            acc[i + j] = acc[i + j].add(&prod, sub_lvl);
                        }
                    }
                }
                let mut res = MpFp::Multi { p: *p, coeffs: acc };
                res.trim();
                res
            }
            _ => unreachable!("level mismatch in mul"),
        }
    }

    /// Exact division in `GF(p)[x_0, ..., x_{level}]`. Returns `Some(q)` iff `divisor | self`.
    fn try_div_exact(&self, divisor: &Self, level: usize) -> Option<Self> {
        if divisor.is_zero() {
            return None;
        }
        let p = self.modulus();
        if self.is_zero() {
            return Some(Self::zero(p, level));
        }
        if level == 0 {
            let (MpFp::Uni(a), MpFp::Uni(b)) = (self, divisor) else {
                unreachable!()
            };
            let (q, r) = a.div_rem(b);
            return r.is_zero().then_some(MpFp::Uni(q));
        }
        let (MpFp::Multi { coeffs: a, .. }, MpFp::Multi { coeffs: b, .. }) = (self, divisor)
        else {
            unreachable!()
        };
        if a.len() < b.len() {
            return None;
        }
        let sub_lvl = level - 1;
        let db = b.len() - 1;
        let b_lc = &b[db];
        let mut rem = a.clone();
        let q_len = a.len() - db;
        let mut q = vec![Self::zero(p, sub_lvl); q_len];

        for i in (0..q_len).rev() {
            if rem[i + db].is_zero() {
                continue;
            }
            let qi = rem[i + db].try_div_exact(b_lc, sub_lvl)?;
            rem[i + db] = Self::zero(p, sub_lvl);
            for j in 0..db {
                if !b[j].is_zero() {
                    let prod = qi.mul(&b[j], sub_lvl);
                    rem[i + j] = rem[i + j].sub(&prod, sub_lvl);
                }
            }
            q[i] = qi;
        }

        if rem.iter().all(MpFp::is_zero) {
            let mut res = MpFp::Multi { p, coeffs: q };
            res.trim();
            Some(res)
        } else {
            None
        }
    }

    /// Inverse of `coeffs_in_main` embedding: embeds a polynomial in `x_1..x_{k+1}` into
    /// `x_0..x_{k+1}` with `deg(x_0) == 0`.
    fn lift_main_const(&self) -> MpFp {
        match self {
            MpFp::Uni(u) => {
                let p = u.p;
                let mut res = MpFp::Multi {
                    p,
                    coeffs: u
                        .coeffs
                        .iter()
                        .map(|&c| MpFp::Uni(DupFp::from_u64(p, c)))
                        .collect(),
                };
                res.trim();
                res
            }
            MpFp::Multi { p, coeffs } => {
                let mut res = MpFp::Multi {
                    p: *p,
                    coeffs: coeffs.iter().map(MpFp::lift_main_const).collect(),
                };
                res.trim();
                res
            }
        }
    }

    /// Extracts coefficients of `x_0^0, x_0^1, ..., x_0^{deg_main}` as level-`(level - 1)` polys
    /// in `x_1..x_{level}`.
    fn coeffs_in_main(&self, level: usize) -> Vec<MpFp> {
        debug_assert!(level >= 1);
        let p = self.modulus();
        let MpFp::Multi { coeffs, .. } = self else {
            unreachable!("coeffs_in_main on Uni");
        };
        if coeffs.is_empty() {
            return Vec::new();
        }
        let d_max = self.deg_main();
        if level == 1 {
            let mut out = Vec::with_capacity(d_max + 1);
            for d in 0..=d_max {
                let cs: Vec<u64> = coeffs
                    .iter()
                    .map(|c| match c {
                        MpFp::Uni(u) => u.coeffs.get(d).copied().unwrap_or(0),
                        MpFp::Multi { .. } => unreachable!(),
                    })
                    .collect();
                out.push(MpFp::Uni(DupFp::from_vec(p, cs)));
            }
            out
        } else {
            let sub_rows: Vec<Vec<MpFp>> =
                coeffs.iter().map(|c| c.coeffs_in_main(level - 1)).collect();
            let mut out = Vec::with_capacity(d_max + 1);
            for d in 0..=d_max {
                let mut col = Vec::with_capacity(sub_rows.len());
                for row in &sub_rows {
                    col.push(row.get(d).cloned().unwrap_or_else(|| Self::zero(p, level - 2)));
                }
                let mut mp = MpFp::Multi { p, coeffs: col };
                mp.trim();
                out.push(mp);
            }
            out
        }
    }

    /// Extracts the coefficient of `x_0^{deg_main}` as a level-`(level - 1)` polynomial in `x_1..x_{level}`.
    fn lc_main_dropped(&self, level: usize) -> MpFp {
        debug_assert!(level >= 1);
        if self.is_zero() {
            return Self::zero(self.modulus(), level - 1);
        }
        let d = self.deg_main();
        self.coeff_in_main_at(d, level)
    }

    fn coeff_in_main_at(&self, target_d: usize, level: usize) -> MpFp {
        let p = self.modulus();
        let MpFp::Multi { coeffs, .. } = self else {
            unreachable!()
        };
        if coeffs.is_empty() {
            return Self::zero(p, level - 1);
        }
        if level == 1 {
            let cs: Vec<u64> = coeffs
                .iter()
                .map(|c| match c {
                    MpFp::Uni(u) => u.coeffs.get(target_d).copied().unwrap_or(0),
                    MpFp::Multi { .. } => unreachable!(),
                })
                .collect();
            MpFp::Uni(DupFp::from_vec(p, cs))
        } else {
            let mut res = MpFp::Multi {
                p,
                coeffs: coeffs
                    .iter()
                    .map(|c| c.coeff_in_main_at(target_d, level - 1))
                    .collect(),
            };
            res.trim();
            res
        }
    }

    /// Returns `(content_in_other_vars (level-1), primitive_part (level, monic lex))`
    /// viewing `self` as a polynomial in `x_0`.
    fn content_and_pp_main(&self, level: usize) -> (MpFp, MpFp) {
        let p = self.modulus();
        if self.is_zero() {
            return (Self::zero(p, level - 1), Self::zero(p, level));
        }
        if level == 0 {
            let MpFp::Uni(u) = self else { unreachable!() };
            return (MpFp::Uni(DupFp::from_u64(p, u.lc())), MpFp::Uni(u.monic()));
        }
        let cs = self.coeffs_in_main(level);
        let mut cont = Self::zero(p, level - 1);
        for c in cs {
            if c.is_zero() {
                continue;
            }
            if cont.is_zero() {
                cont = c.make_monic_lex();
            } else {
                cont = mp_fp_gcd(&cont, &c, level - 1);
            }
            if cont.is_const_scalar() {
                return (Self::one(p, level - 1), self.make_monic_lex());
            }
        }
        let cont = cont.make_monic_lex();
        let lifted = cont.lift_main_const();
        let pp = self
            .try_div_exact(&lifted, level)
            .expect("x_0-content divides MpFp")
            .make_monic_lex();
        (cont, pp)
    }

    /// Multiplies `self` by linear polynomial `(x_top - alpha)`.
    fn mul_linear_top(&self, alpha: u64, level: usize) -> Self {
        let p = self.modulus();
        if self.is_zero() {
            return Self::zero(p, level);
        }
        let sub_lvl = level - 1;
        let x_self = match self {
            MpFp::Multi { coeffs, .. } => {
                let mut out = Vec::with_capacity(coeffs.len() + 1);
                out.push(Self::zero(p, sub_lvl));
                out.extend(coeffs.iter().cloned());
                MpFp::Multi { p, coeffs: out }
            }
            MpFp::Uni(_) => unreachable!(),
        };
        let a_self = self.scale_scalar(alpha);
        x_self.sub(&a_self, level)
    }

    fn from_poly_zz(poly: &PolyZZ, vars: &[usize], p: u64) -> Self {
        let level = vars.len() - 1;
        if poly.is_zero() {
            return Self::zero(p, level);
        }
        if level == 0 {
            return MpFp::Uni(poly.to_dup_zz(vars[0]).reduce_mod_p(p));
        }
        let top = vars[level];
        let rest = &vars[..level];
        let buckets = poly.to_univariate(top);
        let coeffs: Vec<MpFp> = buckets
            .into_iter()
            .map(|b| Self::from_poly_zz(&b, rest, p))
            .collect();
        let mut res = MpFp::Multi { p, coeffs };
        res.trim();
        res
    }

    fn to_terms_mod_p(
        &self,
        vars: &[usize],
        cur: &mut Vec<u32>,
        out: &mut Vec<(Vec<u32>, u64)>,
    ) {
        match self {
            MpFp::Uni(u) => {
                let v = vars[0];
                for (d, &c) in u.coeffs.iter().enumerate() {
                    if c != 0 {
                        cur[v] = d as u32;
                        out.push((cur.clone(), c));
                    }
                }
                cur[v] = 0;
            }
            MpFp::Multi { coeffs, .. } => {
                let v = vars[vars.len() - 1];
                let rest = &vars[..vars.len() - 1];
                for (d, sub) in coeffs.iter().enumerate() {
                    if !sub.is_zero() {
                        cur[v] = d as u32;
                        sub.to_terms_mod_p(rest, cur, out);
                    }
                }
                cur[v] = 0;
            }
        }
    }
}

/// Exact recursive Brown modular GCD over `GF(p)[x_0, ..., x_{level}]`, returned monic in lex order.
fn mp_fp_gcd(a: &MpFp, b: &MpFp, level: usize) -> MpFp {
    let p = a.modulus();
    if a.is_zero() {
        return b.make_monic_lex();
    }
    if b.is_zero() {
        return a.make_monic_lex();
    }
    if level == 0 {
        let (MpFp::Uni(ua), MpFp::Uni(ub)) = (a, b) else {
            unreachable!()
        };
        return MpFp::Uni(ua.gcd(ub));
    }

    let (ca, pa) = a.content_and_pp_main(level);
    let (cb, pb) = b.content_and_pp_main(level);
    let cg = mp_fp_gcd(&ca, &cb, level - 1);
    if pa.deg_main() == 0 || pb.deg_main() == 0 {
        return cg.lift_main_const().make_monic_lex();
    }

    let lca = pa.lc_main_dropped(level);
    let lcb = pb.lc_main_dropped(level);
    let gamma = mp_fp_gcd(&lca, &lcb, level - 1);
    let deg_top_bound = pa.deg().min(pb.deg()) + gamma.deg();

    let mut interp_points: Vec<u64> = Vec::new();
    let mut interp_vals: Vec<MpFp> = Vec::new();
    let mut cur_d_main = usize::MAX;
    let alpha_limit = p.min(MAX_EVAL_POINTS);

    for alpha in 0..alpha_limit {
        let lca_zero = if level == 1 {
            lca.eval_uni_scalar(alpha) == 0
        } else {
            lca.eval_top(alpha, level - 1).is_zero()
        };
        let lcb_zero = if level == 1 {
            lcb.eval_uni_scalar(alpha) == 0
        } else {
            lcb.eval_top(alpha, level - 1).is_zero()
        };
        if lca_zero || lcb_zero {
            continue;
        }

        let ea = pa.eval_top(alpha, level);
        let eb = pb.eval_top(alpha, level);
        let g_ev = mp_fp_gcd(&ea, &eb, level - 1);
        let d_ev = g_ev.deg_main();
        if d_ev == 0 {
            return cg.lift_main_const().make_monic_lex();
        }
        if d_ev > cur_d_main {
            continue;
        }
        if d_ev < cur_d_main {
            cur_d_main = d_ev;
            interp_points.clear();
            interp_vals.clear();
        }

        let g_scaled = if level == 1 {
            let gamma_sc = gamma.eval_uni_scalar(alpha);
            if gamma_sc == 0 {
                continue;
            }
            let MpFp::Uni(gu) = &g_ev else {
                unreachable!()
            };
            MpFp::Uni(gu.monic().scale(gamma_sc))
        } else {
            let (_, g_ev_pp) = g_ev.content_and_pp_main(level - 1);
            let gamma_ev = gamma.eval_top(alpha, level - 1);
            if gamma_ev.is_zero() {
                continue;
            }
            let lc_ev = g_ev_pp.lc_main_dropped(level - 1);
            let Some(sc) = gamma_ev.try_div_exact(&lc_ev, level - 2) else {
                continue;
            };
            g_ev_pp.mul(&sc.lift_main_const(), level - 1)
        };

        interp_points.push(alpha);
        interp_vals.push(g_scaled);

        if interp_points.len() > deg_top_bound {
            let h = newton_interpolate(&interp_points, &interp_vals, p, level);
            let (_, pp_cand) = h.content_and_pp_main(level);
            if pa.try_div_exact(&pp_cand, level).is_some()
                && pb.try_div_exact(&pp_cand, level).is_some()
            {
                return pp_cand.mul(&cg.lift_main_const(), level).make_monic_lex();
            }
            // Unlucky evaluation point poisoned the interpolation; retry with fresh points.
            interp_points.clear();
            interp_vals.clear();
        }
    }

    cg.lift_main_const().make_monic_lex()
}

fn newton_interpolate(xs: &[u64], ys: &[MpFp], p: u64, level: usize) -> MpFp {
    let n = xs.len();
    if n == 0 {
        return MpFp::zero(p, level);
    }
    let mut acc = MpFp::Multi {
        p,
        coeffs: vec![ys[0].clone()],
    };
    let mut basis = MpFp::one(p, level);
    for i in 1..n {
        let xi = xs[i];
        let val = acc.eval_top(xi, level);
        let b_val = eval_scalar_basis(&xs[..i], xi, p);
        let inv_b = mod_inv(b_val, p);
        let diff = ys[i].sub(&val, level - 1).scale_scalar(inv_b);
        basis = basis.mul_linear_top(xs[i - 1], level);
        let term = mul_basis_by_lower(&basis, &diff, p);
        acc = acc.add(&term, level);
    }
    acc.trim();
    acc
}

fn eval_scalar_basis(xs: &[u64], xi: u64, p: u64) -> u64 {
    let mut acc = 1u64;
    for &xj in xs {
        acc = mod_mul(acc, mod_sub(xi, xj, p), p);
    }
    acc
}

fn mul_basis_by_lower(basis: &MpFp, lower: &MpFp, p: u64) -> MpFp {
    let MpFp::Multi { coeffs, .. } = basis else {
        unreachable!()
    };
    let mut out = Vec::with_capacity(coeffs.len());
    for c in coeffs {
        let sc = extract_scalar(c);
        out.push(lower.scale_scalar(sc));
    }
    let mut res = MpFp::Multi { p, coeffs: out };
    res.trim();
    res
}

fn extract_scalar(m: &MpFp) -> u64 {
    match m {
        MpFp::Uni(u) => u.coeffs.first().copied().unwrap_or(0),
        MpFp::Multi { coeffs, .. } => coeffs.first().map_or(0, extract_scalar),
    }
}

/// Deterministic primitive polynomial remainder sequence in `main_var` (safety fallback).
fn gcd_prs_multi(fa: &PolyZZ, gb: &PolyZZ, main_var: usize) -> PolyZZ {
    let nvars = fa.nvars;
    let order = fa.order;
    let (mut a, mut b) = if fa.degree_in(main_var) >= gb.degree_in(main_var) {
        (fa.clone(), gb.clone())
    } else {
        (gb.clone(), fa.clone())
    };
    let mut steps = 0usize;
    while !b.is_zero() {
        if b.degree_in(main_var) == 0 {
            return PolyZZ::one(nvars, order);
        }
        steps += 1;
        if steps > MAX_PRS_STEPS || a.max_norm().bit_len() > MAX_PRS_BITS || b.max_norm().bit_len() > MAX_PRS_BITS {
            return PolyZZ::one(nvars, order);
        }
        let r = pseudo_rem_main(&a, &b, main_var);
        if r.is_zero() {
            return b.univariate_content_and_pp(main_var).1.content_pos_lc().1;
        }
        a = b;
        b = r.univariate_content_and_pp(main_var).1;
    }
    a.univariate_content_and_pp(main_var).1.content_pos_lc().1
}

fn pseudo_rem_main(a: &PolyZZ, b: &PolyZZ, main_var: usize) -> PolyZZ {
    let nvars = a.nvars;
    let order = a.order;
    let mut rem = a.to_univariate(main_var);
    let b_uni = b.to_univariate(main_var);
    let da = rem.len().saturating_sub(1);
    let db = b_uni.len().saturating_sub(1);
    if rem.len() < b_uni.len() {
        return a.clone();
    }
    let lc_b = &b_uni[db];
    for i in (db..=da).rev() {
        let r_top = rem[i].clone();
        rem[i] = PolyZZ::zero(nvars, order);
        if r_top.is_zero() {
            continue;
        }
        for slot in rem.iter_mut().take(i) {
            if !slot.is_zero() {
                *slot = slot.mul(lc_b);
            }
        }
        for j in 0..db {
            if !b_uni[j].is_zero() {
                rem[i - db + j] = rem[i - db + j].sub(&r_top.mul(&b_uni[j]));
            }
        }
    }
    PolyZZ::from_univariate(&rem, main_var, nvars, order)
}

fn gcd_modular_multi(fa_in: &PolyZZ, gb_in: &PolyZZ, active: &[usize]) -> PolyZZ {
    debug_assert!(active.len() >= 2);
    let level = active.len() - 1;
    let main_var = active[0];
    let (ca, fa) = fa_in.univariate_content_and_pp(main_var);
    let (cb, gb) = gb_in.univariate_content_and_pp(main_var);
    let c_poly = ca.gcd(&cb);

    if fa.degree_in(main_var) == 0 || gb.degree_in(main_var) == 0 {
        return c_poly.content_pos_lc().1;
    }

    let lca = fa.lc_in(main_var);
    let lcb = gb.lc_in(main_var);
    let gamma_poly = lca.gcd(&lcb);
    let gamma_lc = gamma_poly.lc_ibig();
    let lca_lc = lca.lc_ibig();
    let lcb_lc = lcb.lc_ibig();

    // Landau–Mignotte coefficient bit bound: CRT only resets if modulus surpasses this bound
    // by 32+ bits without exact division (proving an unlucky prime poisoned the accumulator).
    let total_deg_sum: usize = active
        .iter()
        .map(|&v| fa.degree_in(v).min(gb.degree_in(v)) as usize)
        .sum();
    let max_coeff_bits = total_deg_sum
        .saturating_add(gamma_poly.max_norm().bit_len())
        .saturating_add(fa.max_norm().min(gb.max_norm()).bit_len())
        .saturating_add(8);
    let max_mod_primes = (max_coeff_bits / 28 + 32).clamp(128, 2048);

    let mut p_cursor = (1u64 << 31) - 1;
    let mut crt_map: BTreeMap<Vec<u32>, IBig> = BTreeMap::new();
    let mut modulus = UBig::ONE;
    let mut cur_deg_main = usize::MAX;
    let mut last_cand: Option<PolyZZ> = None;
    let mut primes_tried = 0usize;

    while let Some(p) = prev_prime_u64(p_cursor) {
        p_cursor = p;
        if primes_tried >= max_mod_primes {
            break;
        }
        if ibig_mod_u64(&gamma_lc, p) == 0
            || ibig_mod_u64(&lca_lc, p) == 0
            || ibig_mod_u64(&lcb_lc, p) == 0
        {
            continue;
        }
        primes_tried += 1;

        let ap = MpFp::from_poly_zz(&fa, active, p);
        let bp = MpFp::from_poly_zz(&gb, active, p);
        if ap.deg_main() != fa.degree_in(main_var) as usize
            || bp.deg_main() != gb.degree_in(main_var) as usize
        {
            continue;
        }

        let gp_raw = mp_fp_gcd(&ap, &bp, level);
        let deg_p = gp_raw.deg_main();
        if deg_p == 0 {
            return c_poly.content_pos_lc().1;
        }

        let (_, gp_prim) = gp_raw.content_and_pp_main(level);
        let gamma_p = MpFp::from_poly_zz(&gamma_poly, &active[1..], p);
        let gp_lc_p = gp_prim.lc_main_dropped(level);
        let Some(scale_p) = gamma_p.try_div_exact(&gp_lc_p, level - 1) else {
            continue;
        };
        let gp_scaled = gp_prim.mul(&scale_p.lift_main_const(), level);

        let mut terms_p = Vec::new();
        let mut cur_exp = vec![0u32; fa.nvars];
        gp_scaled.to_terms_mod_p(active, &mut cur_exp, &mut terms_p);

        let poisoned_reset = modulus.bit_len() > max_coeff_bits.saturating_add(32);
        if deg_p < cur_deg_main || poisoned_reset {
            cur_deg_main = deg_p;
            crt_map.clear();
            for (e, v) in terms_p {
                crt_map.insert(e, IBig::from(v));
            }
            modulus = UBig::from(p);
            last_cand = None;
        } else if deg_p > cur_deg_main {
            continue;
        } else {
            let m_mod_p = u64::try_from(&(&modulus % UBig::from(p))).unwrap();
            let inv_m = mod_inv(m_mod_p, p);
            let m_ib = IBig::from(modulus.clone());
            let mut gp_map: BTreeMap<Vec<u32>, u64> = BTreeMap::new();
            for (e, v) in terms_p {
                gp_map.insert(e, v);
            }
            for (e, hv) in crt_map.iter_mut() {
                let gv = gp_map.get(e).copied().unwrap_or(0);
                let hi_p = ibig_mod_u64(hv, p);
                let delta = mod_mul(mod_sub(gv, hi_p, p), inv_m, p);
                if delta != 0 {
                    *hv += &m_ib * IBig::from(delta);
                }
            }
            for (e, gv) in gp_map {
                if let std::collections::btree_map::Entry::Vacant(e) = crt_map.entry(e) {
                    let delta = mod_mul(gv, inv_m, p);
                    if delta != 0 {
                        e.insert(&m_ib * IBig::from(delta));
                    }
                }
            }
            modulus *= UBig::from(p);
        }

        let sym_terms: Vec<(Vec<u32>, IBig)> = crt_map
            .iter()
            .filter_map(|(e, v)| {
                let sv = sym_mod(v, &modulus);
                (sv != IBig::ZERO).then_some((e.clone(), sv))
            })
            .collect();
        let sym = PolyZZ::from_terms(fa.nvars, fa.order, sym_terms);
        let cand = sym.univariate_content_and_pp(main_var).1.content_pos_lc().1;
        let stabilized = last_cand.as_ref().is_some_and(|prev| prev == &cand);
        let small_enough = sym.max_norm().bit_len().saturating_add(12) < modulus.bit_len();
        if (stabilized || small_enough)
            && fa.try_div_exact(&cand).ok().flatten().is_some()
            && gb.try_div_exact(&cand).ok().flatten().is_some()
        {
            return c_poly.mul(&cand).content_pos_lc().1;
        }
        last_cand = Some(cand);
    }

    let prs_g = gcd_prs_multi(&fa, &gb, main_var);
    c_poly.mul(&prs_g).content_pos_lc().1
}

impl PolyZZ {
    /// Groups terms of `self` by exponent tuples over `drop_vars`, zeroing those variables
    /// in each resulting coefficient polynomial.
    fn coeffs_grouped_by_vars(&self, drop_vars: &[usize]) -> Vec<PolyZZ> {
        let mut groups: BTreeMap<Vec<u32>, Vec<(Vec<u32>, IBig)>> = BTreeMap::new();
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let key: Vec<u32> = drop_vars.iter().map(|&v| exps[v]).collect();
            let mut rem = exps.clone();
            for &v in drop_vars {
                rem[v] = 0;
            }
            groups
                .entry(key)
                .or_default()
                .push((rem, self.coeffs.get_ibig(i)));
        }
        groups
            .into_values()
            .map(|terms| PolyZZ::from_terms(self.nvars, self.order, terms))
            .filter(|p| !p.is_zero())
            .collect()
    }

    /// Returns `(content_in_other_vars, primitive_part_in_var)` for `self` viewed in `ZZ[rest][var]`.
    pub fn univariate_content_and_pp(&self, var: usize) -> (PolyZZ, PolyZZ) {
        if self.is_zero() {
            return (
                PolyZZ::zero(self.nvars, self.order),
                PolyZZ::zero(self.nvars, self.order),
            );
        }
        let buckets = self.to_univariate(var);
        let mut content = PolyZZ::zero(self.nvars, self.order);
        for b in &buckets {
            if b.is_zero() {
                continue;
            }
            if content.is_zero() {
                content = b.content_pos_lc().1;
            } else {
                content = content.gcd(b);
            }
            if content.is_constant() {
                return (
                    PolyZZ::one(self.nvars, self.order),
                    self.content_pos_lc().1,
                );
            }
        }
        let pp = self
            .try_div_exact(&content)
            .ok()
            .flatten()
            .expect("univariate content divides poly")
            .content_pos_lc()
            .1;
        (content.content_pos_lc().1, pp)
    }

    /// Exact multivariate GCD over $\mathbb{Z}[x_1, \dots, x_n]$ with positive leading coefficient.
    ///
    /// Dispatches:
    /// - Strips non-common variables (GCD of coefficient pieces)
    /// - 1 common variable -> 2A dense `DupZZ::gcd`
    /// - Multivariate -> `gcd_heu_multi` fast-path -> Brown modular GCD -> PRS safety net.
    pub fn gcd(&self, other: &PolyZZ) -> PolyZZ {
        debug_assert_eq!(self.nvars, other.nvars);
        if self.is_zero() {
            return other.make_pos_lc();
        }
        if other.is_zero() {
            return self.make_pos_lc();
        }
        let (ca, fa) = self.content_pos_lc();
        let (cb, gb) = other.content_pos_lc();
        let c_int = IBig::from(crate::dup::zz::gcd_ubig(ca.unsigned_abs(), cb.unsigned_abs()));

        if fa.is_constant() || gb.is_constant() {
            return PolyZZ::from_ibig(self.nvars, self.order, c_int);
        }
        if fa == gb {
            return fa.scale_ibig(&c_int);
        }
        if fa.try_div_exact(&gb).ok().flatten().is_some() {
            return gb.scale_ibig(&c_int);
        }
        if gb.try_div_exact(&fa).ok().flatten().is_some() {
            return fa.scale_ibig(&c_int);
        }

        let active_a = fa.active_vars();
        let active_b = gb.active_vars();
        let common: Vec<usize> = active_a
            .iter()
            .copied()
            .filter(|v| active_b.contains(v))
            .collect();
        if common.is_empty() {
            return PolyZZ::from_ibig(self.nvars, self.order, c_int);
        }

        let extra_a: Vec<usize> = active_a
            .into_iter()
            .filter(|v| !common.contains(v))
            .collect();
        let extra_b: Vec<usize> = active_b
            .into_iter()
            .filter(|v| !common.contains(v))
            .collect();
        if !extra_a.is_empty() || !extra_b.is_empty() {
            let pieces_a = if extra_a.is_empty() {
                vec![fa]
            } else {
                fa.coeffs_grouped_by_vars(&extra_a)
            };
            let pieces_b = if extra_b.is_empty() {
                vec![gb]
            } else {
                gb.coeffs_grouped_by_vars(&extra_b)
            };
            let mut acc: Option<PolyZZ> = None;
            for p in pieces_a.into_iter().chain(pieces_b) {
                if p.is_zero() {
                    continue;
                }
                acc = Some(match acc {
                    None => p.content_pos_lc().1,
                    Some(prev) => prev.gcd(&p),
                });
                if acc.as_ref().is_some_and(PolyZZ::is_constant) {
                    return PolyZZ::from_ibig(self.nvars, self.order, c_int);
                }
            }
            return acc
                .unwrap_or_else(|| PolyZZ::one(self.nvars, self.order))
                .scale_ibig(&c_int);
        }

        // Now `fa.active_vars() == common && gb.active_vars() == common`.
        if common.len() == 1 {
            let v = common[0];
            let g = fa.to_dup_zz(v).gcd(&gb.to_dup_zz(v));
            return PolyZZ::from_dup_zz(&g, self.nvars, v, self.order).scale_ibig(&c_int);
        }

        if is_coprime_modular_fast(&fa, &gb, &common) {
            return PolyZZ::from_ibig(self.nvars, self.order, c_int);
        }
        if let Some(h) = gcd_heu_multi(&fa, &gb, &common) {
            return h.scale_ibig(&c_int);
        }
        gcd_modular_multi(&fa, &gb, &common).scale_ibig(&c_int)
    }

    /// Exact multivariate square-free decomposition over $\mathbb{Z}[x_1, \dots, x_n]$.
    ///
    /// Returns `(signed_content, vec![(sqf_prim_pos_lc, mult), ...])`.
    pub fn sqf_list(&self) -> (IBig, Vec<(PolyZZ, u32)>) {
        if self.is_zero() {
            return (IBig::ZERO, Vec::new());
        }
        let (content, f) = self.content_pos_lc();
        if f.is_constant() {
            return (content, Vec::new());
        }
        let active = f.active_vars();
        if active.len() == 1 {
            let v = active[0];
            let (_, parts) = f.to_dup_zz(v).sqf_list();
            let out = parts
                .into_iter()
                .map(|(d, m)| (PolyZZ::from_dup_zz(&d, self.nvars, v, self.order), m))
                .collect();
            return (content, out);
        }

        // Recursive square-free decomposition stripping content in `main_var`.
        let main_var = active[0];
        let (cont, pp) = f.univariate_content_and_pp(main_var);
        let mut out: Vec<(PolyZZ, u32)> = Vec::new();
        if !cont.is_constant() {
            let (_, c_parts) = cont.sqf_list();
            out.extend(c_parts);
        }

        if pp.degree_in(main_var) > 0 {
            let dpp = pp.deriv_in(main_var);
            let mut g = pp.gcd(&dpp);
            let mut w = pp
                .try_div_exact(&g)
                .ok()
                .flatten()
                .expect("gcd(pp, pp') divides pp");
            let mut m = 1u32;
            while w.degree_in(main_var) > 0 {
                let y = w.gcd(&g);
                let z = w.try_div_exact(&y).ok().flatten().expect("y divides w");
                if z.degree_in(main_var) > 0 {
                    out.push((z.content_pos_lc().1, m));
                }
                w = y;
                g = g.try_div_exact(&w).ok().flatten().expect("w divides g");
                m += 1;
            }
        }

        // Group factors sharing the same multiplicity (matches SymPy `sqf_list` convention!).
        let mut by_mult: BTreeMap<u32, PolyZZ> = BTreeMap::new();
        for (p, m) in out {
            by_mult
                .entry(m)
                .and_modify(|acc| *acc = acc.mul(&p))
                .or_insert(p);
        }
        let grouped = by_mult
            .into_iter()
            .map(|(m, p)| (p.content_pos_lc().1, m))
            .collect();
        (content, grouped)
    }
}

impl PolyQQ {
    /// Monic multivariate GCD over $\mathbb{Q}[x_1, \dots, x_n]$.
    pub fn gcd(&self, other: &PolyQQ) -> PolyQQ {
        if self.is_zero() && other.is_zero() {
            return PolyQQ::zero(self.nvars(), self.order());
        }
        let g = self.num.gcd(&other.num);
        if g.is_zero() {
            return PolyQQ::zero(self.nvars(), self.order());
        }
        let (_, prim) = g.content_pos_lc();
        let lc_abs = prim.lc_ibig().unsigned_abs();
        PolyQQ {
            num: prim,
            den: lc_abs,
        }
        .normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monomial::MonomialOrder;

    #[test]
    fn multivariate_gcd_and_sqf_basic() {
        let ord = MonomialOrder::Grevlex;
        let x = PolyZZ::from_var(3, ord, 0);
        let y = PolyZZ::from_var(3, ord, 1);
        let z = PolyZZ::from_var(3, ord, 2);
        let one = PolyZZ::one(3, ord);

        let common = x.mul(&y).add(&z).add(&one); // x*y + z + 1
        let a = x.add(&y).add(&z);
        let b = x.sub(&y).add(&one);
        let f = common.mul(&a).scale_ibig(&IBig::from(6));
        let g = common.mul(&b).scale_ibig(&IBig::from(-9));
        assert_eq!(f.gcd(&g), common.scale_ibig(&IBig::from(3)));

        let sq = common.pow(2).mul(&a.pow(3));
        let (c, list) = sq.sqf_list();
        assert_eq!(c, IBig::ONE);
        assert_eq!(list.len(), 2);
        assert!(list.iter().any(|(p, m)| p == &common && *m == 2));
        assert!(list.iter().any(|(p, m)| p == &a && *m == 3));
    }

    #[test]
    fn gcd_non_common_vars_no_hang() {
        let ord = MonomialOrder::Lex;
        let x = PolyZZ::from_var(4, ord, 0);
        let y = PolyZZ::from_var(4, ord, 1);
        let z = PolyZZ::from_var(4, ord, 2);
        let w = PolyZZ::from_var(4, ord, 3);
        let one = PolyZZ::one(4, ord);

        // gcd(x*y + 1, x + 1) == 1
        assert_eq!(x.mul(&y).add(&one).gcd(&x.add(&one)), one);

        // gcd((x + 1)*y + x + 1, x^2 - 1) == x + 1
        let xp1 = x.add(&one);
        let xm1 = x.sub(&one);
        assert_eq!(xp1.mul(&y).add(&xp1).gcd(&xp1.mul(&xm1)), xp1);

        // gcd((x*y + 1)*z + (x*y + 1), (x*y + 1)*w + (x*y + 1)*(x + y)) == x*y + 1
        let c = x.mul(&y).add(&one);
        let f = c.mul(&z.add(&one));
        let g = c.mul(&w.add(&x).add(&y));
        assert_eq!(f.gcd(&g), c);
    }

    #[test]
    fn gcd_modular_multi_direct_2var_and_3var() {
        let ord = MonomialOrder::Lex;
        let x = PolyZZ::from_var(3, ord, 0);
        let y = PolyZZ::from_var(3, ord, 1);
        let z = PolyZZ::from_var(3, ord, 2);
        let one = PolyZZ::one(3, ord);
        let two = PolyZZ::from_i64(3, ord, 2);
        let three = PolyZZ::from_i64(3, ord, 3);

        // 2-var non-monic with nontrivial gamma_poly != lc(g)
        let c2 = x.mul(&y).add(&one);
        let f2 = c2.mul(&x.mul(&y).add(&two)).mul(&x.add(&y));
        let g2 = c2.mul(&x.mul(&y).sub(&three)).mul(&y.add(&one));
        assert_eq!(gcd_modular_multi(&f2, &g2, &[0, 1]), c2);

        // 3-var non-monic with nontrivial gamma_poly != lc(g)
        let c3 = x.mul(&y).add(&z);
        let f3 = c3
            .mul(&y.mul(&z).mul(&x).add(&one))
            .mul(&x.mul(&z).add(&y));
        let g3 = c3
            .mul(&y.mul(&z).mul(&x).add(&two))
            .mul(&y.add(&z));
        assert_eq!(gcd_modular_multi(&f3, &g3, &[0, 1, 2]), c3);

        // Coprime 2-var and 3-var
        let cp2_a = x.pow(2).add(&y.pow(2)).add(&one);
        let cp2_b = x.mul(&y).sub(&two);
        assert_eq!(gcd_modular_multi(&cp2_a, &cp2_b, &[0, 1]), one);

        let cp3_a = x.mul(&y).add(&z.pow(2)).add(&one);
        let cp3_b = x.mul(&z).sub(&y.pow(2)).add(&two);
        assert_eq!(gcd_modular_multi(&cp3_a, &cp3_b, &[0, 1, 2]), one);
    }

    #[test]
    fn gcd_modular_multi_large_coeffs_exceeds_32_primes() {
        let ord = MonomialOrder::Lex;
        // True GCD has > 1250-bit integer coefficients (requires ~42 31-bit primes!)
        let big = IBig::from(UBig::ONE << 1250) + IBig::from(12_345_678_901u64);
        let c = PolyZZ::from_terms(
            2,
            ord,
            vec![
                (vec![1, 1], IBig::ONE),
                (vec![1, 0], big.clone()),
                (vec![0, 1], big + IBig::from(7u32)),
                (vec![0, 0], IBig::from(3u32)),
            ],
        )
        .content_pos_lc()
        .1;
        let x = PolyZZ::from_var(2, ord, 0);
        let y = PolyZZ::from_var(2, ord, 1);
        let a = x.add(&y).add(&PolyZZ::from_i64(2, ord, 5));
        let b = x.sub(&y).add(&PolyZZ::from_i64(2, ord, 11));
        let f = c.mul(&a);
        let g = c.mul(&b);
        assert_eq!(gcd_modular_multi(&f, &g, &[0, 1]), c);
    }

    #[test]
    fn coprime_modular_fast_exactness() {
        let ord = MonomialOrder::Grevlex;
        let x = PolyZZ::from_var(3, ord, 0);
        let y = PolyZZ::from_var(3, ord, 1);
        let z = PolyZZ::from_var(3, ord, 2);
        let one = PolyZZ::one(3, ord);

        // Coprime 3-var polynomials -> certificate must return true.
        let p1 = x.pow(2).add(&y.mul(&z)).add(&one);
        let p2 = y.pow(2).sub(&x.mul(&z)).add(&PolyZZ::from_i64(3, ord, 2));
        assert!(is_coprime_modular_fast(&p1, &p2, &[0, 1, 2]));
        assert_eq!(p1.gcd(&p2), one);

        // Common factor depending ONLY on `y` -> certificate must return false, gcd == y + 1.
        let cy = y.add(&one);
        let q1 = cy.mul(&x.add(&z));
        let q2 = cy.mul(&x.sub(&z));
        assert!(!is_coprime_modular_fast(&q1, &q2, &[0, 1, 2]));
        assert_eq!(q1.gcd(&q2), cy);

        // Integer content must be preserved even when primitive parts are coprime.
        let two = PolyZZ::from_i64(3, ord, 2);
        let c_a = x.add(&y).scale_ibig(&IBig::from(2));
        let c_b = x.sub(&y).scale_ibig(&IBig::from(2));
        assert_eq!(c_a.gcd(&c_b), two);

        // Univariate common factor `y` across two variables must never be missed.
        let u1 = y.mul(&x.add(&one));
        let u2 = y.mul(&x.add(&two));
        assert!(!is_coprime_modular_fast(&u1, &u2, &[0, 1]));
        assert_eq!(u1.gcd(&u2), y);
    }
}
