//! Complete univariate factorization over $\mathbb{Z}[x]$ (Zassenhaus algorithm):
//! - Content / primitive part + Yun square-free decomposition
//! - Smart early-stop prime selection (small odd `u32` primes, degree-bitmask intersection)
//! - Balanced-tree quadratic Hensel lifting (`u64` fast-path for `M < 2^62`)
//! - 3-tier Zassenhaus recombination:
//!   (1) intersected degree-bitmask filter,
//!   (2) 1-cycle `u64` fixed-point trace filter (`|k * h_{d-1}| <= a*(d-1) + ||f||_2`),
//!   (3) `IBig` constant-term divisibility filter + exact trial division.
//! - Deterministic DoS `work_budget` (`PolyError::BudgetExceeded`).

use dashu_int::ops::UnsignedAbs;
use dashu_int::{IBig, UBig};

use crate::dup::factor_fp::factor_sqf_fp;
use crate::dup::hensel::hensel_lift_monic;
use crate::dup::next_prime_u64;
use crate::dup::zz::{DupZZ, ibig_mod_u64, pos_mod, sym_mod};
use crate::error::PolyError;

/// Default maximum Zassenhaus DFS subset nodes before returning `PolyError::BudgetExceeded`.
pub const DEFAULT_ZASSENHAUS_BUDGET: usize = 2_000_000;

impl DupZZ {
    /// Completely factors `self` into irreducible primitive factors over $\mathbb{Z}[x]$
    /// with strictly positive leading coefficients (using `DEFAULT_ZASSENHAUS_BUDGET`).
    pub fn factor_list(&self) -> Result<(IBig, Vec<(DupZZ, u32)>), PolyError> {
        self.factor_list_with_budget(DEFAULT_ZASSENHAUS_BUDGET)
    }

    /// Factorizes `self` with an explicit Zassenhaus recombination DFS work budget.
    pub fn factor_list_with_budget(
        &self,
        budget: usize,
    ) -> Result<(IBig, Vec<(DupZZ, u32)>), PolyError> {
        if self.is_zero() {
            return Ok((IBig::ZERO, Vec::new()));
        }
        let (content, sqf_parts) = self.sqf_list();
        if sqf_parts.is_empty() {
            return Ok((content, Vec::new()));
        }

        let mut raw_factors: Vec<(DupZZ, u32)> = Vec::new();
        let mut remaining_budget = budget;
        for (part, mult) in sqf_parts {
            let tz = part.trailing_zeros();
            let rem = if tz > 0 {
                raw_factors.push((DupZZ::x(), mult * (tz as u32)));
                part.shift_right(tz)
            } else {
                part
            };
            if rem.degree() == 0 {
                continue;
            }
            if rem.degree() == 1 {
                raw_factors.push((rem.primitive_part().1, mult));
                continue;
            }
            for irred in factor_sqf_prim_zz(&rem, &mut remaining_budget, budget)? {
                raw_factors.push((irred, mult));
            }
        }

        raw_factors.sort_by(|a, b| {
            a.0.degree()
                .cmp(&b.0.degree())
                .then_with(|| a.0.coeffs.cmp(&b.0.coeffs))
        });

        let mut merged: Vec<(DupZZ, u32)> = Vec::with_capacity(raw_factors.len());
        for (fac, mult) in raw_factors {
            if let Some(last) = merged.last_mut()
                && last.0 == fac
            {
                last.1 += mult;
            } else {
                merged.push((fac, mult));
            }
        }
        Ok((content, merged))
    }
}

fn degree_set_mask(factors: &[crate::dup::fp::DupFp], deg: usize) -> Option<u128> {
    if deg >= 128 {
        return None;
    }
    let mut mask = 1u128;
    for f in factors {
        mask |= mask << f.degree();
    }
    Some(mask)
}

fn to_u64_fixed_frac(val_mod_m: &IBig, m: &UBig) -> u64 {
    let shifted = (pos_mod(val_mod_m, m).unsigned_abs()) << 64;
    let q = shifted / m;
    u64::try_from(&q).unwrap_or(0)
}

fn factor_sqf_prim_zz(
    f_in: &DupZZ,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<Vec<DupZZ>, PolyError> {
    let f = f_in.primitive_part().1;
    let deg = f.degree();
    if deg <= 1 {
        return Ok(vec![f]);
    }

    // 1. Smart early-stop prime search over small odd `u32` primes.
    let max_primes = if deg >= 40 { 3 } else { 4 };
    let lc = f.lc();
    let mut best_p = 0u64;
    let mut best_factors = Vec::new();
    let mut deg_mask: Option<u128> = if deg < 128 { Some(u128::MAX) } else { None };
    let mut good_count = 0usize;
    let mut p_cursor = 2u64;

    while good_count < max_primes {
        let p = next_prime_u64(p_cursor);
        p_cursor = p;
        if ibig_mod_u64(&lc, p) == 0 {
            continue;
        }
        let fp = f.reduce_mod_p(p);
        if !fp.is_sqf() {
            continue;
        }
        let facs = factor_sqf_fp(&fp);
        if facs.len() == 1 {
            return Ok(vec![f]);
        }
        if let (Some(cur_m), Some(new_m)) = (deg_mask, degree_set_mask(&facs, deg)) {
            deg_mask = Some(cur_m & new_m);
        }
        if best_factors.is_empty() || facs.len() < best_factors.len() {
            best_p = p;
            best_factors = facs;
        }
        good_count += 1;

        // Early stop: few modular factors means negligible recombination work!
        if (good_count == 1 && best_factors.len() <= 2)
            || (good_count >= 2 && best_factors.len() <= 4)
        {
            break;
        }
    }

    if let Some(m) = deg_mask {
        let has_possible_split = (1..=deg / 2).any(|d| ((m >> d) & 1) != 0);
        if !has_possible_split {
            return Ok(vec![f]);
        }
    }

    // 2. Landau–Mignotte bound + Hensel lifting (`u64` fast-path when `M < 2^62`).
    let l2 = f.l2_norm_ceil();
    let target_bound = (UBig::ONE << (deg / 2 + 1)) * lc.clone().unsigned_abs() * l2;
    let (u_lifted, modulus) = hensel_lift_monic(&f, &best_factors, best_p, &target_bound);

    // 3. Zassenhaus recombination with 1-cycle `u64` trace filter + DoS budget.
    let u0: Vec<IBig> = u_lifted
        .iter()
        .map(|u| pos_mod(&u.coeffs[0], &modulus))
        .collect();
    let u_degs: Vec<usize> = u_lifted.iter().map(DupZZ::degree).collect();

    let mut active: Vec<usize> = (0..u_lifted.len()).collect();
    let mut f_cur = f;
    let mut out = Vec::new();
    let mut s = 1usize;

    while 2 * s <= active.len() {
        let lc_cur = f_cur.lc();
        let lc_cur_mod = pos_mod(&lc_cur, &modulus);
        let const_target = &lc_cur * &f_cur.coeffs[0];
        let l2_cur = f_cur.l2_norm_ceil();
        let lc_cur_abs = lc_cur.clone().unsigned_abs();

        // Precompute 64-bit fixed-point traces: `tr_frac[i] = floor((lc_cur * tr_i mod M) * 2^64 / M)`.
        let tr_frac: Vec<u64> = u_lifted
            .iter()
            .zip(u_degs.iter())
            .map(|(u, &d)| {
                let tr = &u.coeffs[d - 1];
                let scaled = pos_mod(&(&lc_cur * tr), &modulus);
                to_u64_fixed_frac(&scaled, &modulus)
            })
            .collect();

        // Conservative provable trace tolerance bound for `s`-factor subsets:
        // `|k * h_{d-1}| <= lc_cur * (deg(f_cur) - 1) + ||f_cur||_2`.
        let b_tr = &lc_cur_abs * UBig::from(f_cur.degree().saturating_sub(1)) + &l2_cur;
        let trace_tol: Option<u64> = if (&b_tr << 1) < modulus {
            let num = (&b_tr << 64) + &modulus - UBig::ONE;
            let q = num / &modulus;
            u64::try_from(&q)
                .ok()
                .and_then(|v| v.checked_add(s as u64 + 2))
                .filter(|&v| v < (1u64 << 63))
        } else {
            None
        };

        let found = find_subset_factor(
            &active,
            s,
            &u_lifted,
            &u0,
            &u_degs,
            &tr_frac,
            trace_tol,
            &lc_cur,
            &lc_cur_mod,
            &const_target,
            &modulus,
            deg_mask,
            &f_cur,
            remaining_budget,
            total_budget,
        )?;

        if let Some((subset_positions, cand, quot)) = found {
            out.push(cand);
            f_cur = quot;
            for &pos in subset_positions.iter().rev() {
                active.remove(pos);
            }
        } else {
            s += 1;
        }
    }

    if f_cur.degree() > 0 {
        out.push(f_cur.primitive_part().1);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn find_subset_factor(
    active: &[usize],
    s: usize,
    u_lifted: &[DupZZ],
    u0: &[IBig],
    u_degs: &[usize],
    tr_frac: &[u64],
    trace_tol: Option<u64>,
    lc_cur: &IBig,
    lc_cur_mod: &IBig,
    const_target: &IBig,
    modulus: &UBig,
    deg_mask: Option<u128>,
    f_cur: &DupZZ,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<Option<(Vec<usize>, DupZZ, DupZZ)>, PolyError> {
    let n = active.len();
    let mut chosen = Vec::with_capacity(s);

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        start: usize,
        remaining: usize,
        deg_sum: usize,
        tr_sum: u64,
        active: &[usize],
        n: usize,
        u_lifted: &[DupZZ],
        u0: &[IBig],
        u_degs: &[usize],
        tr_frac: &[u64],
        trace_tol: Option<u64>,
        lc_cur: &IBig,
        lc_cur_mod: &IBig,
        const_target: &IBig,
        modulus: &UBig,
        deg_mask: Option<u128>,
        f_cur: &DupZZ,
        chosen: &mut Vec<usize>,
        remaining_budget: &mut usize,
        total_budget: usize,
    ) -> Result<Option<(Vec<usize>, DupZZ, DupZZ)>, PolyError> {
        if *remaining_budget == 0 {
            return Err(PolyError::BudgetExceeded {
                limit: total_budget,
            });
        }
        *remaining_budget -= 1;

        if remaining == 0 {
            // Filter 1: 1-cycle intersected degree-sum bitmask.
            if let Some(m) = deg_mask
                && (deg_sum >= 128 || ((m >> deg_sum) & 1) == 0)
            {
                return Ok(None);
            }
            // Filter 2: 1-cycle `u64` fixed-point trace bound check!
            if let Some(tol) = trace_tol
                && tr_sum.min(tr_sum.wrapping_neg()) > tol
            {
                return Ok(None);
            }
            // Filter 3: `IBig` constant-term divisibility filter (computed lazily ONLY here!).
            let mut c0_prod = lc_cur_mod.clone();
            for &pos in chosen.iter() {
                c0_prod = pos_mod(&(&c0_prod * &u0[active[pos]]), modulus);
            }
            let t0 = sym_mod(&c0_prod, modulus);
            if t0 == IBig::ZERO || const_target % &t0 != IBig::ZERO {
                return Ok(None);
            }
            // Filter 4: reconstruct candidate polynomial & exact trial divide.
            let mut prod = DupZZ::one();
            for &pos in chosen.iter() {
                prod = prod.mul_mod(&u_lifted[active[pos]], modulus);
            }
            let cand = prod.scale(lc_cur).sym_mod(modulus).primitive_part().1;
            if cand.degree() == 0 || cand.degree() >= f_cur.degree() {
                return Ok(None);
            }
            if let Some(q) = f_cur.try_div_exact(&cand) {
                return Ok(Some((chosen.clone(), cand, q)));
            }
            return Ok(None);
        }

        let max_start = n - remaining;
        for pos in start..=max_start {
            let idx = active[pos];
            chosen.push(pos);
            if let Some(hit) = dfs(
                pos + 1,
                remaining - 1,
                deg_sum + u_degs[idx],
                tr_sum.wrapping_add(tr_frac[idx]),
                active,
                n,
                u_lifted,
                u0,
                u_degs,
                tr_frac,
                trace_tol,
                lc_cur,
                lc_cur_mod,
                const_target,
                modulus,
                deg_mask,
                f_cur,
                chosen,
                remaining_budget,
                total_budget,
            )? {
                return Ok(Some(hit));
            }
            chosen.pop();
        }
        Ok(None)
    }

    dfs(
        0,
        s,
        0,
        0,
        active,
        n,
        u_lifted,
        u0,
        u_degs,
        tr_frac,
        trace_tol,
        lc_cur,
        lc_cur_mod,
        const_target,
        modulus,
        deg_mask,
        f_cur,
        &mut chosen,
        remaining_budget,
        total_budget,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swinnerton_dyer_s3_and_cyclotomic_factor() {
        let s3 = DupZZ::from_i64_slice(&[576, 0, -960, 0, 352, 0, -40, 0, 1]);
        let (c, facs) = s3.factor_list().unwrap();
        assert_eq!(c, IBig::ONE);
        assert_eq!(facs.len(), 1);
        assert_eq!(facs[0], (s3, 1));

        // x^12 - 1
        let mut cyc = vec![0i64; 13];
        cyc[0] = -1;
        cyc[12] = 1;
        let f = DupZZ::from_i64_slice(&cyc);
        // Tiny work budget cleanly returns `BudgetExceeded` (no hang / no panic).
        let budget_err = f.factor_list_with_budget(5);
        assert!(matches!(budget_err, Err(PolyError::BudgetExceeded { limit: 5 })));
        let (c12, facs12) = f.factor_list().unwrap();
        assert_eq!(c12, IBig::ONE);
        assert_eq!(facs12.len(), 6);
        let mut prod = DupZZ::one();
        for (p, m) in &facs12 {
            assert_eq!(*m, 1);
            prod = prod.mul(p);
        }
        assert_eq!(prod, f);

        let g = DupZZ::from_i64_slice(&[1, 2])
            .pow(3)
            .mul(&DupZZ::from_i64_slice(&[-2, 3]).pow(2))
            .mul(&DupZZ::from_i64_slice(&[1, 0, 1]))
            .scale(&IBig::from(-6));
        let (cg, fg) = g.factor_list().unwrap();
        assert_eq!(cg, IBig::from(-6));
        assert_eq!(fg.len(), 3);
    }
}
