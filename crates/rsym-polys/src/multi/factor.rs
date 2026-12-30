//! Wang / Zassenhaus multivariate polynomial factorization over $\mathbb{Z}[x_1, \dots, x_n]$
//! and $\mathbb{Q}[x_1, \dots, x_n]$:
//! - Integer content/primitive part + multivariate `sqf_list`
//! - Variable dropping + monomial stripping + 1-var fast dispatch to 2A `DupZZ::factor_list`
//! - Non-monic LC pre-determination via power-series Newton inversion of `L(y + a)`
//! - Balanced-tree quadratic multivariate Hensel lifting modulo `(M, <y>^{D+1})`
//! - Exact recombination via Monagan–Pearce `PolyZZ::try_div_exact` with DoS work budget.

use dashu_int::{IBig, UBig};

use crate::dup::SplitMix64;
use crate::dup::fp::DupFp;
use crate::dup::next_prime_u64;
use crate::dup::zz::{DupZZ, ibig_mod_u64, mod_inv_ubig};
use crate::error::PolyError;
use crate::poly_qq::PolyQQ;
use crate::poly_zz::PolyZZ;

pub const DEFAULT_MULTI_FACTOR_BUDGET: usize = 2_000_000;

impl PolyZZ {
    /// Completely factors `self` into irreducible primitive polynomials over $\mathbb{Z}[x_1,\dots,x_n]$
    /// with strictly positive leading coefficients.
    pub fn factor_list(&self) -> Result<(IBig, Vec<(PolyZZ, u32)>), PolyError> {
        self.factor_list_with_budget(DEFAULT_MULTI_FACTOR_BUDGET)
    }

    pub fn factor_list_with_budget(
        &self,
        budget: usize,
    ) -> Result<(IBig, Vec<(PolyZZ, u32)>), PolyError> {
        if self.is_zero() {
            return Ok((IBig::ZERO, Vec::new()));
        }
        let (content, sqf_parts) = self.sqf_list();
        if sqf_parts.is_empty() {
            return Ok((content, Vec::new()));
        }
        let mut remaining_budget = budget;
        let mut raw: Vec<(PolyZZ, u32)> = Vec::new();
        for (part, mult) in sqf_parts {
            for irred in factor_sqf_prim_multi(&part, &mut remaining_budget, budget)? {
                raw.push((irred, mult));
            }
        }
        // Merge duplicate factors (if any) and sort deterministically.
        raw.sort_by(|a, b| {
            a.0.total_degree()
                .cmp(&b.0.total_degree())
                .then_with(|| a.0.len().cmp(&b.0.len()))
        });
        let mut merged: Vec<(PolyZZ, u32)> = Vec::with_capacity(raw.len());
        for (f, m) in raw {
            if let Some(existing) = merged.iter_mut().find(|(ef, _)| ef == &f) {
                existing.1 += m;
            } else {
                merged.push((f, m));
            }
        }
        Ok((content, merged))
    }
}

impl PolyQQ {
    /// Completely factors `self` over $\mathbb{Q}[x_1,\dots,x_n]$: `(rat_coeff, [(prim_zz_pos_lc, mult)])`.
    pub fn factor_list(&self) -> Result<(dashu_ratio::RBig, Vec<(PolyZZ, u32)>), PolyError> {
        let (c_zz, parts) = self.num.factor_list()?;
        Ok((dashu_ratio::RBig::from_parts(c_zz, self.den.clone()), parts))
    }
}

fn factor_sqf_prim_multi(
    f_in: &PolyZZ,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<Vec<PolyZZ>, PolyError> {
    let f0 = f_in.content_pos_lc().1;
    if f0.is_constant() {
        return Ok(Vec::new());
    }

    // Strip monomial factors `x_v^{min_v}`.
    let mut out = Vec::new();
    let mins: Vec<u32> = (0..f0.nvars).map(|v| f0.min_degree_in(v)).collect();
    for (v, &m) in mins.iter().enumerate() {
        for _ in 0..m {
            out.push(PolyZZ::from_var(f0.nvars, f0.order, v));
        }
    }
    let f = f0.strip_monomial(&mins).content_pos_lc().1;
    if f.is_constant() {
        return Ok(out);
    }

    let active = f.active_vars();
    if active.len() == 1 {
        let v = active[0];
        let (_, facs) = f.to_dup_zz(v).factor_list_with_budget(*remaining_budget)?;
        for (d, m) in facs {
            let p = PolyZZ::from_dup_zz(&d, f.nvars, v, f.order);
            for _ in 0..m {
                out.push(p.clone());
            }
        }
        return Ok(out);
    }

    // Choose `main_var` minimizing degree (tie-break by fewest terms in leading coeff).
    let mut main_var = active[0];
    let mut best_key = (f.degree_in(main_var), f.lc_in(main_var).len());
    for &v in &active[1..] {
        let key = (f.degree_in(v), f.lc_in(v).len());
        if key < best_key {
            best_key = key;
            main_var = v;
        }
    }
    if best_key.0 == 0 {
        return Ok(vec![f]);
    }

    // Strip content in `main_var` and recursively factor it.
    let (cont, pp) = f.univariate_content_and_pp(main_var);
    if !cont.is_constant() {
        out.extend(factor_sqf_prim_multi(&cont, remaining_budget, total_budget)?);
    }
    let f_pp = pp.content_pos_lc().1;
    if f_pp.is_constant() {
        return Ok(out);
    }
    let active_pp = f_pp.active_vars();
    if active_pp.len() == 1 {
        let v = active_pp[0];
        let (_, facs) = f_pp.to_dup_zz(v).factor_list_with_budget(*remaining_budget)?;
        for (d, m) in facs {
            let p = PolyZZ::from_dup_zz(&d, f.nvars, v, f.order);
            for _ in 0..m {
                out.push(p.clone());
            }
        }
        return Ok(out);
    }

    // Project onto active variables so Hensel lifting stays minimal.
    let main_pos = active_pp.iter().position(|&v| v == main_var).unwrap();
    let f_proj = f_pp.project_vars(&active_pp);
    let projected_factors =
        factor_projected_wang(&f_proj, main_pos, remaining_budget, total_budget)?;
    for pf in projected_factors {
        out.push(pf.embed_vars(&active_pp, f.nvars, f.order).content_pos_lc().1);
    }
    Ok(out)
}

/// Evaluates all variables except `main_var` at `vals[v]`, returning a dense `DupZZ`.
fn eval_except_main(f: &PolyZZ, main_var: usize, vals: &[IBig]) -> DupZZ {
    let mut cur = f.clone();
    for (v, val) in vals.iter().enumerate().take(f.nvars) {
        if v != main_var {
            cur = cur.eval_var_ibig(v, val);
        }
    }
    cur.to_dup_zz(main_var)
}

fn shift_all_except_main(f: &PolyZZ, main_var: usize, vals: &[IBig], negate: bool) -> PolyZZ {
    let mut cur = f.clone();
    for (v, val) in vals.iter().enumerate().take(f.nvars) {
        if v != main_var && *val != IBig::ZERO {
            let delta = if negate { -val.clone() } else { val.clone() };
            cur = cur.shift_var(v, &delta);
        }
    }
    cur
}

/// Wang / monic power-series quadratic Hensel lifting on projected primitive sqf `f`.
fn factor_projected_wang(
    f: &PolyZZ,
    main_var: usize,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<Vec<PolyZZ>, PolyError> {
    let nvars = f.nvars;
    let main_deg = f.degree_in(main_var) as usize;
    if main_deg <= 1 {
        return Ok(vec![f.clone()]);
    }

    let lc_poly = f.lc_in(main_var);
    let other_vars: Vec<usize> = (0..nvars).filter(|&v| v != main_var).collect();

    // 1. Find a deterministic good evaluation point `a` where `L(a) != 0` and `f(x_0, a)` is sqf.
    let mut rng = SplitMix64::new(SplitMix64::DEFAULT_SEED);
    let small_choices: &[i64] = &[0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5];
    let asym_pairs: &[(i64, i64)] = &[(1, 0), (0, 1), (1, -1), (1, 2)];
    let mut eval_pt = vec![IBig::ZERO; nvars];
    let mut f0_dup = DupZZ::zero();
    let mut lc_a = IBig::ZERO;
    let mut found_pt = false;

    for attempt in 0..128usize {
        if attempt == 0 {
            eval_pt.fill(IBig::ZERO);
        } else if attempt <= 2 {
            let c = small_choices[attempt];
            for &v in &other_vars {
                eval_pt[v] = IBig::from(c);
            }
        } else if other_vars.len() >= 2 && attempt <= 2 + asym_pairs.len() {
            let (a0, a1) = asym_pairs[attempt - 3];
            for (idx, &v) in other_vars.iter().enumerate() {
                eval_pt[v] = IBig::from(if idx % 2 == 0 { a0 } else { a1 });
            }
        } else if attempt <= 10 {
            let c = small_choices[(attempt - 4) % small_choices.len()];
            for &v in &other_vars {
                eval_pt[v] = IBig::from(c);
            }
        } else {
            let span = (attempt / 8 + 3) as u64;
            for &v in &other_vars {
                let r = (rng.next_range(2 * span + 1) as i64) - (span as i64);
                eval_pt[v] = IBig::from(r);
            }
        }

        let lc_ev = eval_except_main(&lc_poly, main_var, &eval_pt);
        if lc_ev.is_zero() {
            continue;
        }
        let lc_val = lc_ev.coeffs[0].clone();
        let cand_f0 = eval_except_main(f, main_var, &eval_pt);
        if cand_f0.degree() != main_deg {
            continue;
        }
        // Check square-freeness via 2A `sqf_list`.
        let (_, sqf_parts) = cand_f0.sqf_list();
        if sqf_parts.iter().any(|(_, m)| *m > 1) {
            continue;
        }
        f0_dup = cand_f0;
        lc_a = lc_val;
        found_pt = true;
        break;
    }
    if !found_pt {
        return Ok(vec![f.clone()]);
    }

    // 2. Factor the univariate image `f_0(x_0)` with 2A `DupZZ::factor_list`.
    let (_, uni_factors) = f0_dup.factor_list_with_budget(*remaining_budget)?;
    if uni_factors.len() == 1 {
        // Immediately proven irreducible!
        return Ok(vec![f.clone()]);
    }
    let uni_raw: Vec<DupZZ> = uni_factors.into_iter().map(|(u, _)| u).collect();

    // 3. Shift to origin: `f_s(x_0, y) = f(x_0, y + a)`, `L_s(y) = L(y + a)`.
    let f_s = shift_all_except_main(f, main_var, &eval_pt, false);
    let lc_s = shift_all_except_main(&lc_poly, main_var, &eval_pt, false);

    // Total degree bound in non-main vars MUST cover `L_s * f_S` for any factor `f_S | f_s`!
    let d_total = f_s
        .total_degree_except(main_var)
        .saturating_add(lc_s.total_degree_except(main_var));

    // 4. Pick good odd prime `p ∤ lc_a` where `f_0 mod p` stays square-free.
    let mut p_cursor = 2u64;
    let p = loop {
        let cand_p = next_prime_u64(p_cursor);
        p_cursor = cand_p;
        if ibig_mod_u64(&lc_a, cand_p) == 0 {
            continue;
        }
        let f0_p = f0_dup.reduce_mod_p(cand_p);
        if f0_p.degree() == main_deg && f0_p.is_sqf() {
            break cand_p;
        }
    };

    // Coefficient modulus `M = p^k > 4 * ||L_s||_inf * ||f_s||_inf * 2^(main_deg + d_total)`.
    let shift_exp = (main_deg + d_total as usize + 2).min(256);
    let bound = (UBig::ONE << shift_exp) * lc_s.max_norm() * f_s.max_norm() * UBig::from(4u32);
    let p_ub = UBig::from(p);
    let mut modulus = p_ub.clone();
    while modulus <= bound {
        modulus = &modulus * &p_ub;
    }

    // 5. Monic power-series preparation: `V(y) = L_s(y)^{-1} mod (M, <y>^{d_total+1})`.
    let lc_inv_series =
        invert_series_mod(&lc_s, main_var, &modulus, d_total, remaining_budget, total_budget)?;
    let f_monic = f_s.mul_mod_trunc(&lc_inv_series, main_var, &modulus, d_total);

    // Prepare univariate mod-`p` monic factors for balanced-tree Hensel lifting.
    let factors_p: Vec<DupFp> = uni_raw
        .iter()
        .map(|u| u.reduce_mod_p(p).monic())
        .collect();

    // 6. Balanced-tree quadratic multivariate Hensel lifting mod `(M, <y>^{d_total+1})`.
    let u_lifted = lift_tree_multi(
        &f_monic,
        &factors_p,
        main_var,
        p,
        &modulus,
        d_total,
        remaining_budget,
        total_budget,
    )?;

    // 7. Recombination with `PolyZZ::try_div_exact`.
    let mut active: Vec<usize> = (0..u_lifted.len()).collect();
    let mut f_cur = f.clone();
    let mut out = Vec::new();
    let mut s = 1usize;

    while 2 * s <= active.len() {
        let found = find_multi_subset_factor(
            &active,
            s,
            &u_lifted,
            &lc_s,
            main_var,
            &eval_pt,
            &modulus,
            d_total,
            &f_cur,
            remaining_budget,
            total_budget,
        )?;
        if let Some((positions, cand, quot)) = found {
            out.push(cand);
            f_cur = quot;
            for &pos in positions.iter().rev() {
                active.remove(pos);
            }
        } else {
            s += 1;
        }
    }

    if !f_cur.is_constant() {
        out.push(f_cur.content_pos_lc().1);
    }
    Ok(out)
}

/// Newton power-series inversion of `g(y)` modulo `(modulus, <y>^{max_deg + 1})`
/// (requires `g(0)` coprime to `modulus`).
fn invert_series_mod(
    g: &PolyZZ,
    main_var: usize,
    modulus: &UBig,
    max_deg: u32,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<PolyZZ, PolyError> {
    let g0 = g.eval_at_zero_except_main(main_var);
    let c0_inv = mod_inv_ubig(&g0, modulus).expect("g(0) invertible mod M");
    let mut v = PolyZZ::from_ibig(g.nvars, g.order, IBig::from(c0_inv));
    let two = PolyZZ::from_i64(g.nvars, g.order, 2);

    let mut d = 1u32;
    while d <= max_deg {
        if *remaining_budget == 0 {
            return Err(PolyError::BudgetExceeded {
                limit: total_budget,
            });
        }
        *remaining_budget -= 1;
        let d_next = (2 * d).min(max_deg + 1);
        let trunc_d = d_next - 1;
        let gv = g.mul_mod_trunc(&v, main_var, modulus, trunc_d);
        let factor = two.sub(&gv).pos_mod(modulus);
        v = v.mul_mod_trunc(&factor, main_var, modulus, trunc_d);
        d = d_next;
    }
    Ok(v)
}

impl PolyZZ {
    fn eval_at_zero_except_main(&self, main_var: usize) -> IBig {
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            if exps.iter().enumerate().all(|(v, &e)| v == main_var || e == 0) {
                return self.coeffs.get_ibig(i);
            }
        }
        IBig::ZERO
    }
}

/// Monic polynomial division in `main_var` over `(Z/MZ)[y] / <y>^{trunc_deg + 1}`.
/// Requires `lc_{main_var}(h) == 1`.
fn div_rem_monic_multi(
    a: &PolyZZ,
    h: &PolyZZ,
    main_var: usize,
    modulus: &UBig,
    trunc_deg: u32,
) -> (PolyZZ, PolyZZ) {
    let nvars = a.nvars;
    let order = a.order;
    let dh = h.degree_in(main_var) as usize;
    let mut rem = a.truncate_non_main(main_var, trunc_deg).pos_mod(modulus).to_univariate(main_var);
    if rem.len() <= dh {
        return (
            PolyZZ::zero(nvars, order),
            PolyZZ::from_univariate(&rem, main_var, nvars, order),
        );
    }
    let h_uni = h.to_univariate(main_var);
    let q_len = rem.len() - dh;
    let mut q = vec![PolyZZ::zero(nvars, order); q_len];

    for i in (0..q_len).rev() {
        let qi = rem[i + dh].truncate_non_main(main_var, trunc_deg).pos_mod(modulus);
        rem[i + dh] = PolyZZ::zero(nvars, order);
        if qi.is_zero() {
            continue;
        }
        for j in 0..dh {
            if !h_uni[j].is_zero() {
                let prod = qi.mul_mod_trunc(&h_uni[j], main_var, modulus, trunc_deg);
                rem[i + j] = rem[i + j].sub(&prod).truncate_non_main(main_var, trunc_deg).pos_mod(modulus);
            }
        }
        q[i] = qi;
    }

    (
        PolyZZ::from_univariate(&q, main_var, nvars, order),
        PolyZZ::from_univariate(&rem, main_var, nvars, order),
    )
}

/// Lifts coprime univariate factors `factors_p` mod `p` up to `M` (at `y = 0`),
/// returning `(g_M, h_M, s_M, t_M)` with `s_M * g_M + t_M * h_M ≡ 1 (mod M)`.
fn lift_pair_uni_with_bezout(
    f0_monic: &DupZZ,
    g0_p: &DupFp,
    h0_p: &DupFp,
    target_m: &UBig,
) -> (DupZZ, DupZZ, DupZZ, DupZZ) {
    let p = g0_p.p;
    let (gcd_p, s0_p, t0_p) = g0_p.xgcd(h0_p);
    debug_assert!(gcd_p.is_one());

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
        let f_mod = f0_monic.pos_mod(&m_next);
        let e = f_mod.sub(&g.mul_mod(&h, &m_next)).pos_mod(&m_next);
        let (q, r) = s.mul_mod(&e, &m_next).div_rem_monic_mod(&h, &m_next);
        let g_next = g
            .add(&t.mul_mod(&e, &m_next))
            .add(&q.mul_mod(&g, &m_next))
            .pos_mod(&m_next);
        let h_next = h.add(&r).pos_mod(&m_next);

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

        g = g_next;
        h = h_next;
        s = s_next;
        t = t_next;
        cur_m = m_next;
    }

    (g, h, s, t)
}

#[allow(clippy::too_many_arguments)]
fn lift_pair_multi(
    f_monic: &PolyZZ,
    g0_p: &DupFp,
    h0_p: &DupFp,
    main_var: usize,
    modulus: &UBig,
    max_deg: u32,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<(PolyZZ, PolyZZ), PolyError> {
    let nvars = f_monic.nvars;
    let order = f_monic.order;

    // Step A: lift univariately at `y = 0` to full coefficient modulus `M` (keeping Bézout `(s, t)`).
    let f0 = f_monic.truncate_non_main(main_var, 0).to_dup_zz(main_var);
    let (gu, hu, su, tu) = lift_pair_uni_with_bezout(&f0, g0_p, h0_p, modulus);

    let mut g = PolyZZ::from_dup_zz(&gu, nvars, main_var, order);
    let mut h = PolyZZ::from_dup_zz(&hu, nvars, main_var, order);
    let mut s = PolyZZ::from_dup_zz(&su, nvars, main_var, order);
    let mut t = PolyZZ::from_dup_zz(&tu, nvars, main_var, order);
    let one = PolyZZ::one(nvars, order);

    // Step B: quadratic Hensel lift in total `y`-degree: `1 -> 2 -> 4 -> ... -> max_deg + 1`.
    let mut d = 1u32;
    while d <= max_deg {
        if *remaining_budget == 0 {
            return Err(PolyError::BudgetExceeded {
                limit: total_budget,
            });
        }
        *remaining_budget -= 1;
        let d_next = (2 * d).min(max_deg + 1);
        let trunc = d_next - 1;
        let f_trunc = f_monic.truncate_non_main(main_var, trunc).pos_mod(modulus);

        let gh = g.mul_mod_trunc(&h, main_var, modulus, trunc);
        let e = f_trunc.sub(&gh).truncate_non_main(main_var, trunc).pos_mod(modulus);
        let se = s.mul_mod_trunc(&e, main_var, modulus, trunc);
        let (q, r) = div_rem_monic_multi(&se, &h, main_var, modulus, trunc);
        let te = t.mul_mod_trunc(&e, main_var, modulus, trunc);
        let qg = q.mul_mod_trunc(&g, main_var, modulus, trunc);
        let g_next = g.add(&te).add(&qg).truncate_non_main(main_var, trunc).pos_mod(modulus);
        let h_next = h.add(&r).truncate_non_main(main_var, trunc).pos_mod(modulus);

        if d_next <= max_deg {
            let sg = s.mul_mod_trunc(&g_next, main_var, modulus, trunc);
            let th = t.mul_mod_trunc(&h_next, main_var, modulus, trunc);
            let e2 = sg.add(&th).sub(&one).truncate_non_main(main_var, trunc).pos_mod(modulus);
            let se2 = s.mul_mod_trunc(&e2, main_var, modulus, trunc);
            let (q2, r2) = div_rem_monic_multi(&se2, &h_next, main_var, modulus, trunc);
            let s_next = s.sub(&r2).truncate_non_main(main_var, trunc).pos_mod(modulus);
            let te2 = t.mul_mod_trunc(&e2, main_var, modulus, trunc);
            let q2g = q2.mul_mod_trunc(&g_next, main_var, modulus, trunc);
            let t_next = t.sub(&te2).sub(&q2g).truncate_non_main(main_var, trunc).pos_mod(modulus);
            s = s_next;
            t = t_next;
        }

        g = g_next;
        h = h_next;
        d = d_next;
    }

    Ok((g, h))
}

#[allow(clippy::too_many_arguments)]
fn lift_tree_multi(
    f_monic: &PolyZZ,
    factors_p: &[DupFp],
    main_var: usize,
    p: u64,
    modulus: &UBig,
    max_deg: u32,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<Vec<PolyZZ>, PolyError> {
    if factors_p.len() == 1 {
        return Ok(vec![f_monic.truncate_non_main(main_var, max_deg).pos_mod(modulus)]);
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

    let (g_m, h_m) = lift_pair_multi(
        f_monic,
        &g0_p,
        &h0_p,
        main_var,
        modulus,
        max_deg,
        remaining_budget,
        total_budget,
    )?;
    let mut out = lift_tree_multi(
        &g_m,
        left_p,
        main_var,
        p,
        modulus,
        max_deg,
        remaining_budget,
        total_budget,
    )?;
    out.extend(lift_tree_multi(
        &h_m,
        right_p,
        main_var,
        p,
        modulus,
        max_deg,
        remaining_budget,
        total_budget,
    )?);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn find_multi_subset_factor(
    active: &[usize],
    s: usize,
    u_lifted: &[PolyZZ],
    lc_s: &PolyZZ,
    main_var: usize,
    eval_pt: &[IBig],
    modulus: &UBig,
    d_total: u32,
    f_cur: &PolyZZ,
    remaining_budget: &mut usize,
    total_budget: usize,
) -> Result<Option<(Vec<usize>, PolyZZ, PolyZZ)>, PolyError> {
    let n = active.len();
    let mut chosen = Vec::with_capacity(s);

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        start: usize,
        remaining: usize,
        active: &[usize],
        n: usize,
        u_lifted: &[PolyZZ],
        lc_s: &PolyZZ,
        main_var: usize,
        eval_pt: &[IBig],
        modulus: &UBig,
        d_total: u32,
        f_cur: &PolyZZ,
        chosen: &mut Vec<usize>,
        remaining_budget: &mut usize,
        total_budget: usize,
    ) -> Result<Option<(Vec<usize>, PolyZZ, PolyZZ)>, PolyError> {
        if *remaining_budget == 0 {
            return Err(PolyError::BudgetExceeded {
                limit: total_budget,
            });
        }
        *remaining_budget -= 1;

        if remaining == 0 {
            let mut prod = lc_s.clone();
            for &pos in chosen.iter() {
                prod = prod.mul_mod_trunc(&u_lifted[active[pos]], main_var, modulus, d_total);
            }
            let cand_s = prod
                .sym_mod(modulus)
                .univariate_content_and_pp(main_var)
                .1
                .content_pos_lc()
                .1;
            let cand = shift_all_except_main(&cand_s, main_var, eval_pt, true)
                .content_pos_lc()
                .1;
            if cand.is_constant() {
                return Ok(None);
            }
            if let Some(q) = f_cur.try_div_exact(&cand)? {
                return Ok(Some((chosen.clone(), cand, q.content_pos_lc().1)));
            }
            return Ok(None);
        }

        let max_start = n - remaining;
        for pos in start..=max_start {
            chosen.push(pos);
            if let Some(hit) = dfs(
                pos + 1,
                remaining - 1,
                active,
                n,
                u_lifted,
                lc_s,
                main_var,
                eval_pt,
                modulus,
                d_total,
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
        active,
        n,
        u_lifted,
        lc_s,
        main_var,
        eval_pt,
        modulus,
        d_total,
        f_cur,
        &mut chosen,
        remaining_budget,
        total_budget,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monomial::MonomialOrder;

    #[test]
    fn wang_non_monic_lc_killers() {
        let ord = MonomialOrder::Grevlex;
        let x = PolyZZ::from_var(3, ord, 0);
        let y = PolyZZ::from_var(3, ord, 1);
        let z = PolyZZ::from_var(3, ord, 2);
        let one = PolyZZ::one(3, ord);

        // (x*y + 1) * (x*z + y) * (y*z + x)
        let f1 = x.mul(&y).add(&one);
        let f2 = x.mul(&z).add(&y);
        let f3 = y.mul(&z).add(&x);
        let prod = f1.mul(&f2).mul(&f3);
        let (c, facs) = prod.factor_list().unwrap();
        assert_eq!(c, IBig::ONE);
        assert_eq!(facs.len(), 3);
        for target in [&f1, &f2, &f3] {
            assert!(
                facs.iter().any(|(f, m)| f == target && *m == 1),
                "missing factor {target:?} in {facs:?}"
            );
        }

        // (x^2*y + z) * (y^2*z + x) * (z^2*x + y)
        let g1 = x.pow(2).mul(&y).add(&z);
        let g2 = y.pow(2).mul(&z).add(&x);
        let g3 = z.pow(2).mul(&x).add(&y);
        let prod2 = g1.mul(&g2).mul(&g3);
        let (c2, facs2) = prod2.factor_list().unwrap();
        assert_eq!(c2, IBig::ONE);
        assert_eq!(facs2.len(), 3);
        for target in [&g1, &g2, &g3] {
            assert!(
                facs2.iter().any(|(f, m)| f == target && *m == 1),
                "missing factor {target:?} in {facs2:?}"
            );
        }

        // (x + y + z)^3 - (x^3 + y^3 + z^3) = 3 * (x + y) * (x + z) * (y + z)
        let s = x.add(&y).add(&z).pow(3).sub(&x.pow(3)).sub(&y.pow(3)).sub(&z.pow(3));
        let (cs, fs) = s.factor_list().unwrap();
        assert_eq!(cs, IBig::from(3));
        assert_eq!(fs.len(), 3);
    }

    #[test]
    fn wang_budget_exceeded() {
        let ord = MonomialOrder::Grevlex;
        let x = PolyZZ::from_var(3, ord, 0);
        let y = PolyZZ::from_var(3, ord, 1);
        let z = PolyZZ::from_var(3, ord, 2);
        let one = PolyZZ::one(3, ord);
        let prod = x.mul(&y).add(&one).mul(&x.mul(&z).add(&y)).mul(&y.mul(&z).add(&x));
        let err = prod.factor_list_with_budget(1).unwrap_err();
        assert!(matches!(err, PolyError::BudgetExceeded { limit: 1 }));
    }
}
