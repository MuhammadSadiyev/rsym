//! Complete table-free rational function integrator:
//! 1. Polynomial part via Euclidean `div_rem`
//! 2. Hermite reduction via Yun `sqf_list` + `DupQQ::xgcd` (zero factorization!)
//! 3. Logarithmic part via:
//!    - Exact closed forms for irreducible linear & quadratic factors (real `log`/`atan`)
//!    - Lazard–Rioboo–Trager subresultant PRS in `ZZ[t][x]` + Rioboo `log_to_atan`
//!      for irreducible factors of degree >= 3 (producing purely real `log`/`atan`
//!      with zero spurious `I`, e.g. `1/(x^4 + 1)`, `(x^2 + 1)/(x^4 + 1)`)!
//! 4. Parametric rational fallback over `ExprId[x]` (e.g. `1/(x^2 + a^2)` -> `atan(x/a)/a`).

use dashu_int::ops::UnsignedAbs;
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use rsym_core::{Arena, ExprId, ExprNode, MathConst, UnaryOp, num};
use rsym_polys::dup::bridge::expr_to_dup_qq;
use rsym_polys::dup::zz::{DupQQ, DupZZ, gcd_ubig};
use rsym_polys::{expand, expr_cancel, expr_factor_list};
use rsym_solvers::poly_roots;

use crate::error::IntegrateError;
use crate::expr_poly::{
    as_fraction, contains_i, dup_qq_to_expr, dup_zz_to_expr, dup_zz_to_expr_coeffs, eval_poly_expr,
    is_zero_exact, make_sqrt, poly_div_rem, poly_gcd_expr, poly_mul, poly_scale, poly_sub,
    poly_trim, poly_xgcd, rbig_to_expr, split_by_i, try_expr_poly_in_var,
};

/// Attempts complete rational integration of `expr` w.r.t. `var`.
/// Returns `Ok(None)` if `expr` is not rational in `var` (or if an irreducible resultant
/// has degree >= 5 and cannot be expressed in radicals).
pub fn try_integrate_rational(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let (num_e, den_e) = as_fraction(arena, expr)?;

    // Fast exact QQ path via `DupQQ`.
    if let (Ok((p_qq, _)), Ok((q_qq, _))) = (
        expr_to_dup_qq(arena, num_e, Some(var)),
        expr_to_dup_qq(arena, den_e, Some(var)),
    ) {
        if q_qq.is_zero() {
            return Err(IntegrateError::InvalidArgument(
                "division by zero in rational integration".into(),
            ));
        }
        return integrate_rational_qq(arena, &p_qq, &q_qq, var);
    }

    // Parametric rational path (coefficients free of `var`, e.g. `1/(x^2 + a^2)`).
    if let (Some(p_c), Some(q_c)) = (
        try_expr_poly_in_var(arena, num_e, var)?,
        try_expr_poly_in_var(arena, den_e, var)?,
    ) {
        if q_c.is_empty() {
            return Err(IntegrateError::InvalidArgument(
                "division by zero in parametric rational integration".into(),
            ));
        }
        return integrate_rational_parametric(arena, &p_c, &q_c, var);
    }

    Ok(None)
}

/// Complete exact rational integration over `QQ[x]` (Hermite + Lazard–Rioboo–Trager).
pub fn integrate_rational_qq(
    arena: &mut Arena,
    p: &DupQQ,
    q: &DupQQ,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    if p.is_zero() {
        return Ok(Some(arena.intern_int(0)?));
    }
    let (poly_q, rem_a) = p.div_rem(q)?;
    let mut sum_terms: Vec<ExprId> = Vec::new();

    // 1. Polynomial part.
    if !poly_q.is_zero() {
        for (i, c) in poly_q.num.coeffs.iter().enumerate() {
            if c == &IBig::ZERO {
                continue;
            }
            let coeff = RBig::from_parts(c.clone(), poly_q.den.clone() * UBig::from((i + 1) as u64));
            let c_expr = rbig_to_expr(arena, &coeff)?;
            let exp_expr = arena.intern_int((i + 1) as i64)?;
            let x_pow = arena.pow(var, exp_expr)?;
            sum_terms.push(arena.mul(c_expr, x_pow)?);
        }
    }

    if rem_a.is_zero() {
        return Ok(Some(if sum_terms.is_empty() {
            arena.intern_int(0)?
        } else {
            arena.add_many(&sum_terms)?
        }));
    }

    // 2. Hermite reduction (Yun `sqf_list` + `DupQQ::xgcd`, zero factorization!).
    let (c_q, sqf_parts) = q.sqf_list();
    let mut a = rem_a.mul(&DupQQ::from_rbig(RBig::ONE / c_q));

    let max_m = sqf_parts.iter().map(|(_, m)| *m).max().unwrap_or(1) as usize;
    let mut q_vec = vec![DupQQ::one(); max_m + 1];
    for (fac, m) in sqf_parts {
        let idx = m as usize;
        q_vec[idx] = q_vec[idx].mul(&DupQQ::from_zz(fac));
    }

    for k in (2..=max_m).rev() {
        let v = q_vec[k].clone();
        if v.degree() == 0 {
            continue;
        }
        let mut u = DupQQ::one();
        for (j, qj) in q_vec.iter().enumerate().skip(1) {
            if j != k && qj.degree() > 0 {
                u = u.mul(&dup_qq_pow(qj, j as u32));
            }
        }
        let dv = dup_qq_deriv(&v);
        let u_dv = u.mul(&dv);
        let (g, s, t) = u_dv.xgcd(&v);
        debug_assert_eq!(g.degree(), 0, "Hermite gcd must be 1");

        let (q_b, b) = s.mul(&a).div_rem(&v)?;
        let c = t.mul(&a).add(&q_b.mul(&u_dv));

        if !b.is_zero() {
            let km1 = RBig::from_parts(IBig::from((k - 1) as i64), UBig::ONE);
            let neg_inv_km1 = DupQQ::from_rbig(-RBig::ONE / &km1);
            let rat_num = dup_qq_to_expr(arena, &b.mul(&neg_inv_km1), var)?;
            let v_expr = dup_qq_to_expr(arena, &v, var)?;
            let v_pow = if k - 1 == 1 {
                v_expr
            } else {
                let e = arena.intern_int((k - 1) as i64)?;
                arena.pow(v_expr, e)?
            };
            sum_terms.push(arena.div(rat_num, v_pow)?);

            let db_u = dup_qq_deriv(&b).mul(&u);
            let db_u_scaled = db_u.mul(&DupQQ::from_rbig(RBig::ONE / km1));
            a = c.add(&db_u_scaled);
        } else {
            a = c;
        }

        q_vec[k - 1] = q_vec[k - 1].mul(&v);
        q_vec[k] = DupQQ::one();
    }

    // 3. Logarithmic part: strictly proper `a / d_sf`, `d_sf = q_vec[1]` square-free.
    let d_sf = q_vec[1].clone();
    if !a.is_zero() && d_sf.degree() > 0 {
        let Some(log_part) = integrate_log_part_qq(arena, &a, &d_sf, var)? else {
            return Ok(None);
        };
        if !num::is_exact_zero(arena, log_part) {
            sum_terms.push(log_part);
        }
    }

    Ok(Some(if sum_terms.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&sum_terms)?
    }))
}

/// Integrates strictly proper `a / d_sf` where `d_sf` is square-free over `QQ[x]`.
fn integrate_log_part_qq(
    arena: &mut Arena,
    a: &DupQQ,
    d_sf: &DupQQ,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let (c_d, factors) = d_sf.factor_list()?;
    let mut rem_a = a.mul(&DupQQ::from_rbig(RBig::ONE / c_d));
    let mut rem_d = DupQQ::from_zz(
        factors
            .iter()
            .fold(DupZZ::one(), |acc, (f, _)| acc.mul(f)),
    );

    let mut out_terms: Vec<ExprId> = Vec::new();
    for (idx, (fi_zz, _)) in factors.iter().enumerate() {
        let fi_qq = DupQQ::from_zz(fi_zz.clone());
        let (ai, next_a, next_d) = if idx + 1 == factors.len() {
            (rem_a.clone(), DupQQ::zero(), DupQQ::one())
        } else {
            let (rest_d, r0) = rem_d.div_rem(&fi_qq)?;
            debug_assert!(r0.is_zero());
            // Find `ai, next_a` with `ai / fi + next_a / rest_d = rem_a / (fi * rest_d)`
            // i.e. `s * fi + t * rest_d = 1` => `ai = (t * rem_a) rem fi`.
            let (_, s, t) = fi_qq.xgcd(&rest_d);
            let (_, ai) = t.mul(&rem_a).div_rem(&fi_qq)?;
            let (_, next_a) = s.mul(&rem_a).div_rem(&rest_d)?;
            (ai, next_a, rest_d)
        };
        rem_a = next_a;
        rem_d = next_d;

        if ai.is_zero() {
            continue;
        }
        let Some(term) = integrate_simple_irreducible(arena, &ai, fi_zz, var)? else {
            return Ok(None);
        };
        if !num::is_exact_zero(arena, term) {
            out_terms.push(term);
        }
    }

    Ok(Some(if out_terms.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&out_terms)?
    }))
}

/// Integrates strictly proper `a / f` where `f` is primitive, irreducible in `ZZ[x]`.
fn integrate_simple_irreducible(
    arena: &mut Arena,
    a: &DupQQ,
    f: &DupZZ,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let df = f.degree();
    let f_qq = DupQQ::from_zz(f.clone());
    let (_, a_red) = a.div_rem(&f_qq)?;
    if a_red.is_zero() {
        return Ok(Some(arena.intern_int(0)?));
    }

    // Scale `a_red / f` = `(1 / den_a) * (a_zz / f)`.
    let den_a = a_red.den.clone();
    let a_zz = a_red.num.clone();

    if df == 1 {
        let coeff = RBig::from_parts(a_zz.coeffs[0].clone(), &den_a * f.coeffs[1].clone().unsigned_abs());
        let coeff = if f.coeffs[1] < IBig::ZERO { -coeff } else { coeff };
        let c_expr = rbig_to_expr(arena, &coeff)?;
        let f_expr = dup_zz_to_expr(arena, f, var)?;
        let lg = arena.unary_fn(UnaryOp::Log, f_expr)?;
        return Ok(Some(arena.mul(c_expr, lg)?));
    }

    if df == 2 {
        // Exact closed form for irreducible quadratic `(p*x + q) / (den_a * (ca*x^2 + cb*x + cc))`.
        let p = RBig::from_parts(
            a_zz.coeffs.get(1).cloned().unwrap_or(IBig::ZERO),
            den_a.clone(),
        );
        let q = RBig::from_parts(
            a_zz.coeffs.first().cloned().unwrap_or(IBig::ZERO),
            den_a,
        );
        let ca = RBig::from_parts(f.coeffs[2].clone(), UBig::ONE);
        let cb = RBig::from_parts(f.coeffs[1].clone(), UBig::ONE);
        let cc = RBig::from_parts(f.coeffs[0].clone(), UBig::ONE);
        let two = RBig::from(2i64);
        let four = RBig::from(4i64);
        let delta = &cb * &cb - &four * &ca * &cc; // `!= 0` since `f` is irreducible

        let mut parts = Vec::new();
        if p != RBig::ZERO {
            let log_c = &p / (&two * &ca);
            let c_expr = rbig_to_expr(arena, &log_c)?;
            let f_expr = dup_zz_to_expr(arena, f, var)?;
            let lg = arena.unary_fn(UnaryOp::Log, f_expr)?;
            parts.push(arena.mul(c_expr, lg)?);
        }

        let rem_c = &two * &ca * &q - &cb * &p;
        if rem_c != RBig::ZERO {
            let two_a = rbig_to_expr(arena, &(&two * &ca))?;
            let b_expr = rbig_to_expr(arena, &cb)?;
            let lin = {
                let t = arena.mul(two_a, var)?;
                arena.add(t, b_expr)?
            };
            if delta < RBig::ZERO {
                let neg_d = rbig_to_expr(arena, &(-delta))?;
                let s = make_sqrt(arena, neg_d)?;
                let arg = arena.div(lin, s)?;
                let at = arena.unary_fn(UnaryOp::Atan, arg)?;
                let pref_r = rbig_to_expr(arena, &(&rem_c / &ca))?;
                let pref = arena.div(pref_r, s)?;
                parts.push(arena.mul(pref, at)?);
            } else {
                let d_expr = rbig_to_expr(arena, &delta)?;
                let s = make_sqrt(arena, d_expr)?;
                let num_l = arena.sub(lin, s)?;
                let den_l = arena.add(lin, s)?;
                let ratio = arena.div(num_l, den_l)?;
                let lg = arena.unary_fn(UnaryOp::Log, ratio)?;
                let pref_r = rbig_to_expr(arena, &(&rem_c / (&two * &ca)))?;
                let pref = arena.div(pref_r, s)?;
                parts.push(arena.mul(pref, lg)?);
            }
        }
        return Ok(Some(arena.add_many(&parts)?));
    }

    // Degree >= 3: full Lazard–Rioboo–Trager!
    lazard_rioboo_trager(arena, &a_zz, &den_a, f, var)
}

// ---------------------------------------------------------------------------
// Bivariate polynomial `ZZ[t][x]` for Lazard–Rioboo–Trager subresultant PRS
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
struct BivPoly {
    /// `coeffs[i]` = coefficient of `x^i` (a `DupZZ` in `t`), trailing zeros trimmed.
    coeffs: Vec<DupZZ>,
}

impl BivPoly {
    fn from_vec(mut coeffs: Vec<DupZZ>) -> Self {
        while coeffs.last().is_some_and(|c| c.is_zero()) {
            coeffs.pop();
        }
        Self { coeffs }
    }

    fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    fn lc(&self) -> &DupZZ {
        self.coeffs.last().expect("lc on zero BivPoly")
    }

    fn from_dup_zz(p: &DupZZ) -> Self {
        Self::from_vec(
            p.coeffs
                .iter()
                .map(|c| DupZZ::from_ibig(c.clone()))
                .collect(),
        )
    }

    fn scale_by_t_poly(&self, s: &DupZZ) -> Self {
        if self.is_zero() || s.is_zero() {
            return Self { coeffs: Vec::new() };
        }
        Self::from_vec(self.coeffs.iter().map(|c| c.mul(s)).collect())
    }

    fn div_exact_by_t_poly(&self, d: &DupZZ) -> Option<Self> {
        let mut out = Vec::with_capacity(self.coeffs.len());
        for c in &self.coeffs {
            out.push(c.try_div_exact(d)?);
        }
        Some(Self::from_vec(out))
    }

    fn pseudo_rem(&self, g: &Self) -> Self {
        let dg = g.degree();
        if self.is_zero() || self.degree() < dg {
            return self.clone();
        }
        let df = self.degree();
        let lc_g = g.lc();
        let mut rem = self.coeffs.clone();
        for i in (0..=df - dg).rev() {
            let r_top = rem[i + dg].clone();
            for item in &mut rem[..i + dg] {
                *item = item.mul(lc_g);
            }
            rem[i + dg] = DupZZ::zero();
            if !r_top.is_zero() {
                for j in 0..dg {
                    if !g.coeffs[j].is_zero() {
                        rem[i + j] = rem[i + j].sub(&r_top.mul(&g.coeffs[j]));
                    }
                }
            }
        }
        Self::from_vec(rem)
    }
}

fn dup_zz_pow_u32(base: &DupZZ, mut exp: u32) -> DupZZ {
    let mut acc = DupZZ::one();
    let mut b = base.clone();
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = acc.mul(&b);
        }
        exp >>= 1;
        if exp > 0 {
            b = b.mul(&b);
        }
    }
    acc
}

/// Computes the Brown–Collins subresultant PRS of `(a, b)` in `ZZ[t][x]` where `deg_x(a) >= deg_x(b)`.
/// Returns `(resultant_in_t, subresultants_by_deg)`.
fn biv_subresultant_prs(a: &BivPoly, b: &BivPoly) -> (DupZZ, Vec<Option<BivPoly>>) {
    let n = a.degree();
    let mut table: Vec<Option<BivPoly>> = vec![None; n + 1];
    let mut u = a.clone();
    let mut v = b.clone();
    let mut g = DupZZ::one();
    let mut h = DupZZ::one();

    while !v.is_zero() {
        let dv = v.degree();
        table[dv] = Some(v.clone());
        if dv == 0 {
            let res = v.coeffs[0].clone();
            return (res, table);
        }
        let delta = (u.degree() - dv) as u32;
        let rem = u.pseudo_rem(&v);
        if rem.is_zero() {
            return (DupZZ::zero(), table);
        }
        let denom = g.mul(&dup_zz_pow_u32(&h, delta));
        let next_v = rem
            .div_exact_by_t_poly(&denom)
            .expect("Brown-Collins subresultant division must be exact");
        let lc_v = v.lc().clone();
        u = v;
        v = next_v;
        g = lc_v;
        if delta == 1 {
            h = g.clone();
        } else {
            let g_pow = dup_zz_pow_u32(&g, delta);
            let h_prev = dup_zz_pow_u32(&h, delta - 1);
            h = g_pow
                .try_div_exact(&h_prev)
                .expect("Brown-Collins h update must be exact");
        }
        // Standard sign check for exact resultant correspondence: not needed for roots of R(t).
        let _ = delta;
    }
    (DupZZ::zero(), table)
}

/// Computes `∫ a_zz(x) / (den_a * f(x)) dx` via Lazard–Rioboo–Trager with purely real
/// `log`/`atan` forms (no spurious `I`!).
fn lazard_rioboo_trager(
    arena: &mut Arena,
    a_zz: &DupZZ,
    den_a: &UBig,
    f: &DupZZ,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let df_dx = f.deriv();
    // Build `b(t, x) = a_zz(x) - t * f'(x)`.
    let max_len = a_zz.coeffs.len().max(df_dx.coeffs.len());
    let mut b_coeffs = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let a_i = a_zz.coeffs.get(i).cloned().unwrap_or(IBig::ZERO);
        let d_i = df_dx.coeffs.get(i).cloned().unwrap_or(IBig::ZERO);
        b_coeffs.push(DupZZ::from_ibig_vec(vec![a_i, -d_i]));
    }
    let a_biv = BivPoly::from_dup_zz(f);
    let b_biv = BivPoly::from_vec(b_coeffs);
    let (res_t, subres) = biv_subresultant_prs(&a_biv, &b_biv);
    if res_t.is_zero() {
        return Ok(None);
    }

    let (_, r_factors) = res_t.factor_list()?;
    let t_sym = arena.intern_symbol("_t", rsym_core::AssumptionBits::default_symbol())?;
    let den_scale = rbig_to_expr(arena, &RBig::from_parts(IBig::ONE, den_a.clone()))?;
    let f_expr_coeffs = dup_zz_to_expr_coeffs(arena, f)?;
    let a_expr_coeffs = dup_zz_to_expr_coeffs(arena, a_zz)?;
    let df_expr_coeffs = dup_zz_to_expr_coeffs(arena, &df_dx)?;

    let mut out_terms: Vec<ExprId> = Vec::new();
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;

    for (p_j, mult_j) in r_factors {
        let dj = p_j.degree();
        let mult_idx = mult_j as usize;
        if dj == 0 {
            continue;
        }
        // Rational root case: `p_j(t) = c1*t + c0`.
        if dj == 1 {
            let c_rat = RBig::from_parts(-p_j.coeffs[0].clone(), p_j.coeffs[1].clone().unsigned_abs());
            let c_rat = if p_j.coeffs[1] < IBig::ZERO { -c_rat } else { c_rat };
            let c_expr = rbig_to_expr(arena, &c_rat)?;
            let f_qq = DupQQ::from_zz(f.clone());
            let a_qq = DupQQ::from_zz(a_zz.clone());
            let df_qq = DupQQ::from_zz(df_dx.clone()).mul(&DupQQ::from_rbig(c_rat));
            let g_qq = f_qq.gcd(&a_qq.sub(&df_qq));
            let g_expr = dup_zz_to_expr(arena, &g_qq.num, var)?;
            let lg = arena.unary_fn(UnaryOp::Log, g_expr)?;
            let term = arena.mul(c_expr, lg)?;
            out_terms.push(arena.mul(den_scale, term)?);
            continue;
        }

        if dj > 4 {
            // Irreducible resultant factor of degree >= 5: fall back to unevaluated Integral.
            return Ok(None);
        }

        // Exact roots of `p_j(t)`:
        // - Simple radical polys (deg <= 2, binomials `a*t^d+c`, biquadratics `a*t^4+b*t^2+c`)
        //   keep their clean elementary radical forms (e.g. `1/(x^4+1)`).
        // - Non-trivial irreducible cubics use compact `CRootOf` (avoiding 50-74 KB Cardano swell!).
        let p_j_expr = dup_zz_to_expr(arena, &p_j, t_sym)?;
        let mut real_roots: Vec<ExprId> = Vec::new();
        let mut conj_pairs: Vec<(ExprId, ExprId)> = Vec::new();
        let mut used_rootof = false;

        if dj == 3 && !is_simple_radical_poly(&p_j) {
            let rrs = rsym_solvers::real_roots(arena, p_j_expr, t_sym)?;
            used_rootof = true;
            if rrs.len() == 3 {
                real_roots = rrs;
            } else if rrs.len() == 1 {
                let r0 = rrs[0];
                let a_id = arena.intern_big_int(p_j.coeffs[3].clone())?;
                let b_id = arena.intern_big_int(p_j.coeffs[2].clone())?;
                let c_id = arena.intern_big_int(p_j.coeffs[1].clone())?;
                let a_abs = arena.intern_big_int(p_j.coeffs[3].clone().unsigned_abs().into())?;
                let two_a = arena.mul(two, a_id)?;
                let two_abs_a = arena.mul(two, a_abs)?;
                let ar0 = arena.mul(a_id, r0)?;
                let ar0_b = arena.add(ar0, b_id)?;
                let neg_ar0_b = arena.neg(ar0_b)?;
                let alpha = arena.div(neg_ar0_b, two_a)?;

                // `beta = sqrt(3*a^2*r0^2 + 2*a*b*r0 + 4*a*c - b^2) / (2*|a|)`
                let three = arena.intern_int(3)?;
                let four = arena.intern_int(4)?;
                let a2 = arena.pow(a_id, two)?;
                let r02 = arena.pow(r0, two)?;
                let t1 = arena.mul_many(&[three, a2, r02])?;
                let t2 = arena.mul_many(&[two, a_id, b_id, r0])?;
                let t3 = arena.mul_many(&[four, a_id, c_id])?;
                let b2 = arena.pow(b_id, two)?;
                let neg_b2 = arena.neg(b2)?;
                let rad = arena.add_many(&[t1, t2, t3, neg_b2])?;
                let sq = make_sqrt(arena, rad)?;
                let beta = arena.div(sq, two_abs_a)?;
                real_roots.push(r0);
                conj_pairs.push((alpha, beta));
            } else {
                return Ok(None);
            }
        } else {
            let roots = poly_roots(arena, p_j_expr, t_sym)?;
            if roots.is_empty() {
                return Ok(None);
            }
            let mut split_ok = true;
            for (r, _) in &roots {
                match split_by_i(arena, *r)? {
                    Some((re, im)) => {
                        if is_zero_exact(arena, im)? {
                            real_roots.push(re);
                        } else if is_positive_real_const(arena, im) {
                            conj_pairs.push((re, im));
                        }
                    }
                    None => {
                        split_ok = false;
                        break;
                    }
                }
            }
            if !split_ok {
                real_roots.clear();
                conj_pairs.clear();
                let rrs = rsym_solvers::real_roots(arena, p_j_expr, t_sym)?;
                if rrs.len() == dj {
                    used_rootof = true;
                    real_roots = rrs;
                } else {
                    return Ok(None);
                }
            }
        }

        // Helper: compute `g_c(x) = gcd(f(x), a_zz(x) - c * f'(x))` (try subresultant first).
        // Do NOT invert non-rational complex leading coeffs (keeps result compact — any nonzero
        // constant scaling of `g_c(x)` only shifts `log`/`atan` by a constant!).
        let get_gc = |arena: &mut Arena, c: ExprId| -> Result<Vec<ExprId>, IntegrateError> {
            if mult_idx < subres.len()
                && let Some(ref s_k) = subres[mult_idx]
            {
                let mut cs = Vec::with_capacity(s_k.coeffs.len());
                for poly_t in &s_k.coeffs {
                    let pt_e = dup_zz_to_expr(arena, poly_t, t_sym)?;
                    let val = arena.subs(pt_e, &[(t_sym, c)], false)?;
                    let val = if used_rootof {
                        val
                    } else {
                        expand(arena, val).unwrap_or(val)
                    };
                    cs.push(val);
                }
                poly_trim(arena, &mut cs)?;
                if cs.len() == mult_idx + 1 {
                    let lc = cs[mult_idx];
                    if num::is_number(arena, lc) && !num::is_exact_one(arena, lc) {
                        let inv = arena.div(one, lc)?;
                        return poly_scale(arena, &cs, inv);
                    }
                    return Ok(cs);
                }
            }
            let c_df = poly_scale(arena, &df_expr_coeffs, c)?;
            let rhs = poly_sub(arena, &a_expr_coeffs, &c_df)?;
            poly_gcd_expr(arena, &f_expr_coeffs, &rhs)
        };

        for r in real_roots {
            let g_c = get_gc(arena, r)?;
            let g_expr = eval_poly_expr(arena, &g_c, var)?;
            let lg = arena.unary_fn(UnaryOp::Log, g_expr)?;
            let term = arena.mul(r, lg)?;
            out_terms.push(arena.mul(den_scale, term)?);
        }

        for (alpha, beta) in conj_pairs {
            let i_unit = arena.intern_const(MathConst::I)?;
            let i_beta = arena.mul(i_unit, beta)?;
            let c = arena.add(alpha, i_beta)?;
            let g_c = get_gc(arena, c)?;

            // Split `g_c(x) = u(x) + I * v(x)` into purely real polynomials.
            let mut u_c = Vec::with_capacity(g_c.len());
            let mut v_c = Vec::with_capacity(g_c.len());
            for coef in g_c {
                let Some((re, im)) = split_by_i(arena, coef)? else {
                    return Ok(None);
                };
                if used_rootof {
                    u_c.push(re);
                    v_c.push(im);
                } else {
                    u_c.push(expand(arena, re).unwrap_or(re));
                    v_c.push(expand(arena, im).unwrap_or(im));
                }
            }
            poly_trim(arena, &mut u_c)?;
            poly_trim(arena, &mut v_c)?;

            // Real part: `alpha * log(u(x)^2 + v(x)^2)`
            if !is_zero_exact(arena, alpha)? {
                let u_expr = eval_poly_expr(arena, &u_c, var)?;
                let v_expr = eval_poly_expr(arena, &v_c, var)?;
                let u2 = arena.pow(u_expr, two)?;
                let v2 = arena.pow(v_expr, two)?;
                let u2v2 = arena.add(u2, v2)?;
                let norm2 = if used_rootof {
                    u2v2
                } else {
                    expand(arena, u2v2)?
                };
                let lg = arena.unary_fn(UnaryOp::Log, norm2)?;
                let term = arena.mul(alpha, lg)?;
                out_terms.push(arena.mul(den_scale, term)?);
            }

            // Imaginary pair part: `2 * beta * log_to_atan(u(x), v(x))`.
            if !is_zero_exact(arena, beta)? {
                let atan_part = if used_rootof && u_c.len() == 2 && v_c.len() == 2 {
                    let u_e = eval_poly_expr(arena, &u_c, var)?;
                    let v_e = eval_poly_expr(arena, &v_c, var)?;
                    let q = arena.div(u_e, v_e)?;
                    arena.unary_fn(UnaryOp::Atan, q)?
                } else {
                    log_to_atan(arena, &u_c, &v_c, var, 0)?
                };
                if !num::is_exact_zero(arena, atan_part) {
                    let two_beta = arena.mul(two, beta)?;
                    let term = arena.mul(two_beta, atan_part)?;
                    out_terms.push(arena.mul(den_scale, term)?);
                }
            }
        }
    }

    let _ = BivPoly::scale_by_t_poly;
    Ok(Some(if out_terms.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&out_terms)?
    }))
}

/// Rioboo's `log_to_atan(A, B)` (Bronstein Theorem 2.8.1):
/// returns a sum of real `atan(...)` expressions whose derivative equals `(A'B - AB') / (A^2 + B^2)`.
fn log_to_atan(
    arena: &mut Arena,
    a: &[ExprId],
    b: &[ExprId],
    var: ExprId,
    depth: usize,
) -> Result<ExprId, IntegrateError> {
    if depth > 16 {
        return Err(IntegrateError::BudgetExceeded("log_to_atan recursion limit".into()));
    }
    let mut a_p = a.to_vec();
    let mut b_p = b.to_vec();
    poly_trim(arena, &mut a_p)?;
    poly_trim(arena, &mut b_p)?;
    if a_p.is_empty() || b_p.is_empty() {
        return Ok(arena.intern_int(0)?);
    }
    // Strip common factor `gcd(A, B)` if non-constant.
    if a_p.len() > 1 && b_p.len() > 1 {
        let g = poly_gcd_expr(arena, &a_p, &b_p)?;
        if g.len() > 1 {
            let (qa, _) = poly_div_rem(arena, &a_p, &g)?;
            let (qb, _) = poly_div_rem(arena, &b_p, &g)?;
            a_p = qa;
            b_p = qb;
        }
    }
    if a_p.len() == 1 && b_p.len() == 1 {
        return Ok(arena.intern_int(0)?);
    }
    if b_p.len() == 1 {
        let a_e = eval_poly_expr(arena, &a_p, var)?;
        let arg_raw = arena.div(a_e, b_p[0])?;
        let arg = expand(arena, arg_raw).unwrap_or(arg_raw);
        return Ok(arena.unary_fn(UnaryOp::Atan, arg)?);
    }
    // Compact exact closed form for linear `(u1*x + u0, v1*x + v0)`:
    // `d/dx atan(((u1^2 + v1^2)*x + (u0*u1 + v0*v1)) / (u1*v0 - v1*u0)) == (u'v - uv') / (u^2 + v^2)`
    // (avoids `poly_xgcd` constant inversion blowup on `CRootOf` coefficients!).
    if a_p.len() == 2 && b_p.len() == 2 {
        let (u0, u1) = (a_p[0], a_p[1]);
        let (v0, v1) = (b_p[0], b_p[1]);
        let two = arena.intern_int(2)?;
        let u12 = arena.pow(u1, two)?;
        let v12 = arena.pow(v1, two)?;
        let lead = arena.add(u12, v12)?;
        let u0u1 = arena.mul(u0, u1)?;
        let v0v1 = arena.mul(v0, v1)?;
        let cnst = arena.add(u0u1, v0v1)?;
        let v1u0 = arena.mul(v1, u0)?;
        let u1v0 = arena.mul(u1, v0)?;
        let g = arena.sub(u1v0, v1u0)?;
        if is_zero_exact(arena, g)? {
            return Ok(arena.intern_int(0)?);
        }
        let lx = arena.mul(lead, var)?;
        let num_e = arena.add(lx, cnst)?;
        let arg = arena.div(num_e, g)?;
        return Ok(arena.unary_fn(UnaryOp::Atan, arg)?);
    }
    if a_p.len() < b_p.len() {
        let inner = log_to_atan(arena, &b_p, &a_p, var, depth + 1)?;
        return Ok(arena.neg(inner)?);
    }
    // `deg(a) >= deg(b) >= 1`: solve `s * b + t * a = 1` => `b * s - a * (-t) = 1`,
    // then reduce `s` mod `a` and `t` mod `b` to get `B * D - A * C = G` (`G` constant).
    let (g_vec, s_vec, t_vec) = poly_xgcd(arena, &b_p, &a_p)?;
    let g_const = g_vec.first().copied().unwrap_or(arena.intern_int(1)?);
    let neg_one = arena.intern_int(-1)?;
    let (q_d, d_vec) = poly_div_rem(arena, &s_vec, &a_p)?;
    let neg_t = poly_scale(arena, &t_vec, neg_one)?;
    let q_d_b = poly_mul(arena, &q_d, &b_p)?;
    let c_vec = poly_sub(arena, &neg_t, &q_d_b)?;
    // `a * d + b * c`
    let ad = poly_mul(arena, &a_p, &d_vec)?;
    let bc = poly_mul(arena, &b_p, &c_vec)?;
    let num_v = {
        let mut s = Vec::new();
        let n = ad.len().max(bc.len());
        let zero = arena.intern_int(0)?;
        for i in 0..n {
            let x = ad.get(i).copied().unwrap_or(zero);
            let y = bc.get(i).copied().unwrap_or(zero);
            let z = arena.add(x, y)?;
            s.push(expr_cancel(arena, z).unwrap_or(z));
        }
        poly_trim(arena, &mut s)?;
        s
    };
    let num_e = eval_poly_expr(arena, &num_v, var)?;
    let arg_raw = arena.div(num_e, g_const)?;
    let arg = expand(arena, arg_raw).unwrap_or(arg_raw);
    let first = arena.unary_fn(UnaryOp::Atan, arg)?;
    let rest = log_to_atan(arena, &d_vec, &c_vec, var, depth + 1)?;
    Ok(arena.add(first, rest)?)
}

/// Returns `true` if `p` has tiny elementary radical roots (degree <= 2, binomials `a*t^d+c`,
/// or biquadratics `a*t^4 + b*t^2 + c`). Non-trivial irreducible cubics use compact `CRootOf`
/// to avoid 50-74 KB Cardano swell.
fn is_simple_radical_poly(p: &DupZZ) -> bool {
    let d = p.degree();
    if d <= 2 {
        return true;
    }
    // Binomial `a*t^d + c`
    if (1..d).all(|i| p.coeffs[i] == IBig::ZERO) {
        return true;
    }
    // Biquadratic `a*t^4 + b*t^2 + c`
    if d == 4 && p.coeffs[1] == IBig::ZERO && p.coeffs[3] == IBig::ZERO {
        return true;
    }
    false
}

fn is_positive_real_const(arena: &Arena, expr: ExprId) -> bool {
    if contains_i(arena, expr) {
        return false;
    }
    let empty = rustc_hash::FxHashMap::default();
    if let Some(z) = rsym_solvers::eval::eval_complex_f64(arena, expr, &empty) {
        return z.1.abs() < 1e-10 && z.0 > 1e-12;
    }
    false
}

/// Parametric rational integration over `ExprId[x]` (e.g. `1/(x^2 + a^2) -> atan(x/a)/a`).
fn integrate_rational_parametric(
    arena: &mut Arena,
    p: &[ExprId],
    q: &[ExprId],
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let (poly_q, rem_a) = poly_div_rem(arena, p, q)?;
    let mut sum_terms: Vec<ExprId> = Vec::new();
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;

    for (i, &c) in poly_q.iter().enumerate() {
        if is_zero_exact(arena, c)? {
            continue;
        }
        let ip1 = arena.intern_int((i + 1) as i64)?;
        let c_div = arena.div(c, ip1)?;
        let xp = arena.pow(var, ip1)?;
        sum_terms.push(arena.mul(c_div, xp)?);
    }

    if rem_a.is_empty() {
        return Ok(Some(if sum_terms.is_empty() {
            arena.intern_int(0)?
        } else {
            arena.add_many(&sum_terms)?
        }));
    }

    // Pull out leading coeff of `q` if independent of `var` so we work with monic factors.
    let q_lc = *q.last().unwrap();
    let q_expr = eval_poly_expr(arena, q, var)?;
    let Ok((c_fac, factors)) = expr_factor_list(arena, q_expr) else {
        return Ok(None);
    };

    // Separate constant factors from `var`-dependent factors.
    let mut const_scale = arena.div(one, c_fac)?;
    let mut var_factors: Vec<(Vec<ExprId>, u32)> = Vec::new();
    for (fac_e, mult) in factors {
        let Some(fc) = try_expr_poly_in_var(arena, fac_e, var)? else {
            return Ok(None);
        };
        if fc.len() <= 1 {
            let me = arena.intern_int(mult as i64)?;
            let f_pow = arena.pow(fac_e, me)?;
            const_scale = arena.div(const_scale, f_pow)?;
        } else {
            var_factors.push((fc, mult));
        }
    }
    let _ = q_lc;

    // Handle single linear or quadratic factor directly (common fast path).
    if var_factors.len() == 1 {
        let (ref fc, mult) = var_factors[0];
        let a_scaled = poly_scale(arena, &rem_a, const_scale)?;
        if let Some(t) = integrate_single_param_power(arena, &a_scaled, fc, mult, var)? {
            sum_terms.push(t);
            return Ok(Some(arena.add_many(&sum_terms)?));
        }
        return Ok(None);
    }

    // General parametric partial fraction split via `poly_xgcd`.
    if var_factors.len() <= 6 && var_factors.iter().all(|(fc, _)| fc.len() <= 3) {
        let mut cur_a = poly_scale(arena, &rem_a, const_scale)?;
        let mut full_parts: Vec<Vec<ExprId>> = Vec::with_capacity(var_factors.len());
        for (fc, mult) in &var_factors {
            full_parts.push(poly_pow_expr(arena, fc, *mult)?);
        }
        for (idx, (fc, mult)) in var_factors.iter().enumerate() {
            let part_i = if idx + 1 == var_factors.len() {
                cur_a.clone()
            } else {
                let mut rest = vec![one];
                for fp in full_parts.iter().skip(idx + 1).take(var_factors.len() - idx - 1) {
                    rest = poly_mul(arena, &rest, fp)?;
                }
                let (_, s, t) = poly_xgcd(arena, &full_parts[idx], &rest)?;
                let p1 = poly_mul(arena, &t, &cur_a)?;
                let (_, ai) = poly_div_rem(arena, &p1, &full_parts[idx])?;
                let p2 = poly_mul(arena, &s, &cur_a)?;
                let (_, next_a) = poly_div_rem(arena, &p2, &rest)?;
                cur_a = next_a;
                ai
            };
            if part_i.is_empty() {
                continue;
            }
            let Some(t) = integrate_single_param_power(arena, &part_i, fc, *mult, var)? else {
                return Ok(None);
            };
            if !num::is_exact_zero(arena, t) {
                sum_terms.push(t);
            }
        }
        let _ = two;
        return Ok(Some(if sum_terms.is_empty() {
            arena.intern_int(0)?
        } else {
            arena.add_many(&sum_terms)?
        }));
    }

    Ok(None)
}

fn integrate_single_param_power(
    arena: &mut Arena,
    a: &[ExprId],
    f: &[ExprId],
    mult: u32,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;
    let deg_f = f.len() - 1;
    let f_expr = eval_poly_expr(arena, f, var)?;

    if deg_f == 1 {
        let ca = f[1];
        let mut cur = a.to_vec();
        let mut terms = Vec::new();
        for k in (1..=mult).rev() {
            let (q, r) = poly_div_rem(arena, &cur, f)?;
            if let Some(&rc) = r.first()
                && !is_zero_exact(arena, rc)?
            {
                if k == 1 {
                    let lg = arena.unary_fn(UnaryOp::Log, f_expr)?;
                    let c = arena.div(rc, ca)?;
                    terms.push(arena.mul(c, lg)?);
                } else {
                    let exp = arena.intern_int(-((k - 1) as i64))?;
                    let denom_c = arena.mul(ca, exp)?;
                    let c = arena.div(rc, denom_c)?;
                    let fp = arena.pow(f_expr, exp)?;
                    terms.push(arena.mul(c, fp)?);
                }
            }
            cur = q;
        }
        return Ok(Some(if terms.is_empty() {
            arena.intern_int(0)?
        } else {
            arena.add_many(&terms)?
        }));
    }

    if deg_f == 2 && mult == 1 {
        let ca = f[2];
        let cb = f[1];
        let cc = f[0];
        let cp = a.get(1).copied().unwrap_or(arena.intern_int(0)?);
        let cq = a.first().copied().unwrap_or(arena.intern_int(0)?);
        let mut terms = Vec::new();
        if !is_zero_exact(arena, cp)? {
            let two_a = arena.mul(two, ca)?;
            let pref = arena.div(cp, two_a)?;
            let lg = arena.unary_fn(UnaryOp::Log, f_expr)?;
            terms.push(arena.mul(pref, lg)?);
        }
        let pb = arena.mul(cp, cb)?;
        let ta = arena.mul(two, ca)?;
        let pb_ta = arena.div(pb, ta)?;
        let r_raw = arena.sub(cq, pb_ta)?;
        let r = expr_cancel(arena, r_raw).unwrap_or(r_raw);
        if !is_zero_exact(arena, r)? {
            // Complete square: `ca * ((x + cb/(2*ca))^2 + k)` where `k = cc/ca - (cb/(2*ca))^2`.
            let two_a = arena.mul(two, ca)?;
            let b_over_2a = arena.div(cb, two_a)?;
            let u = arena.add(var, b_over_2a)?;
            let cc_a = arena.div(cc, ca)?;
            let b2 = arena.pow(b_over_2a, two)?;
            let k_raw = arena.sub(cc_a, b2)?;
            let k = expr_cancel(arena, k_raw).unwrap_or(k_raw);
            if is_zero_exact(arena, k)? {
                let neg_one = arena.intern_int(-1)?;
                let u_inv = arena.pow(u, neg_one)?;
                let neg_r = arena.neg(r)?;
                let c = arena.div(neg_r, ca)?;
                terms.push(arena.mul(c, u_inv)?);
            } else {
                // `sqrt(k)` (note: if `k = r^2` simplify `sqrt(r^2)` cleanly via `pos` check if constant).
                let s = if let ExprNode::Pow { base, exp } = *arena.node(k)
                    && num::as_i64(arena, exp) == Some(2)
                {
                    base
                } else {
                    make_sqrt(arena, k)?
                };
                let arg = arena.div(u, s)?;
                let at = arena.unary_fn(UnaryOp::Atan, arg)?;
                let ca_s = arena.mul(ca, s)?;
                let pref = arena.div(r, ca_s)?;
                terms.push(arena.mul(pref, at)?);
            }
        }
        let _ = one;
        return Ok(Some(if terms.is_empty() {
            arena.intern_int(0)?
        } else {
            arena.add_many(&terms)?
        }));
    }

    Ok(None)
}

fn poly_pow_expr(
    arena: &mut Arena,
    base: &[ExprId],
    mut exp: u32,
) -> Result<Vec<ExprId>, IntegrateError> {
    let one = arena.intern_int(1)?;
    let mut acc = vec![one];
    let mut b = base.to_vec();
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = poly_mul(arena, &acc, &b)?;
        }
        exp >>= 1;
        if exp > 0 {
            b = poly_mul(arena, &b, &b)?;
        }
    }
    Ok(acc)
}

fn dup_qq_deriv(p: &DupQQ) -> DupQQ {
    DupQQ {
        num: p.num.deriv(),
        den: p.den.clone(),
    }
    .normalize()
}

fn dup_qq_pow(base: &DupQQ, mut exp: u32) -> DupQQ {
    let mut acc = DupQQ::one();
    let mut b = base.clone();
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = acc.mul(&b);
        }
        exp >>= 1;
        if exp > 0 {
            b = b.mul(&b);
        }
    }
    acc
}

/// Checks if `g` is a `UBig` gcd helper (re-exported for convenience).
#[allow(dead_code)]
fn _unused_gcd_ubig(a: UBig, b: UBig) -> UBig {
    gcd_ubig(a, b)
}
