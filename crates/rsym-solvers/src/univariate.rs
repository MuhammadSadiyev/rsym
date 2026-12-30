//! Univariate `solve` & `solveset` supporting rational, radical, polynomial (including
//! Cardano/Ferrari/`CRootOf`), and elementary transcendental equations with strict
//! pole & extraneous-root filtering.

use rsym_core::{Arena, ExprId, ExprNode, MathConst, UnaryOp, num};
use rsym_polys::multi::rational::split_fraction;
use rsym_polys::{expand, expr_cancel, expr_together};
use rsym_simplify::{simplify, SimplifyConfig};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::SolverError;
use crate::eval::{
    c_abs, const_expr_approx_eq, contains_var, eval_complex_f64, free_symbols, is_definitely_real,
};
use crate::roots::{clean_expr, expr_is_zero, poly_roots_with_rootof, simplify_sqrt};
use crate::sets::SymSet;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Domain {
    Complexes,
    Reals,
}

/// Collects all negative-power denominators occurring anywhere in `expr` BEFORE cancellation.
fn collect_denominators(arena: &mut Arena, expr: ExprId, var: ExprId, out: &mut Vec<ExprId>) {
    let mut visited = FxHashSet::default();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if num::is_negative_num(arena, exp) && contains_var(arena, base, var) {
                    out.push(base);
                }
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Mul {
                comm, noncomm, ..
            } => {
                for p in arena.pow_terms(comm) {
                    if num::is_negative_num(arena, p.exp) && contains_var(arena, p.base, var) {
                        out.push(p.base);
                    }
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            _ => {}
        }
    }
}

/// Checks if `val` violates any denominator (`den.subs(var, val) == 0`).
fn is_pole(arena: &mut Arena, dens: &[ExprId], var: ExprId, val: ExprId) -> bool {
    for &d in dens {
        let Ok(sub) = arena.subs(d, &[(var, val)], false) else {
            continue;
        };
        if expr_is_zero(arena, sub).unwrap_or(false) {
            return true;
        }
        if free_symbols(arena, sub).is_empty()
            && let Some(z) = eval_complex_f64(arena, sub, &FxHashMap::default())
            && c_abs(z) < 1e-10
        {
            return true;
        }
    }
    false
}

/// Strict verification that `orig.subs(var, val) == 0`.
pub fn satisfies_equation(
    arena: &mut Arena,
    orig: ExprId,
    var: ExprId,
    val: ExprId,
) -> bool {
    let Ok(sub) = arena.subs(orig, &[(var, val)], false) else {
        return false;
    };
    if expr_is_zero(arena, sub).unwrap_or(false) {
        return true;
    }
    if let Ok(simp) = simplify(arena, sub, SimplifyConfig::default())
        && (num::is_exact_zero(arena, simp) || expr_is_zero(arena, simp).unwrap_or(false))
    {
        return true;
    }
    if free_symbols(arena, sub).is_empty() {
        if let Some(z) = eval_complex_f64(arena, sub, &FxHashMap::default()) {
            return c_abs(z) < 1e-9;
        }
    }
    false
}

/// Finds a radical `Pow(arg, 1/k)` (with small integer `k >= 2`) containing `var`.
fn find_radical_in_var(arena: &Arena, root: ExprId, var: ExprId) -> Option<(ExprId, ExprId, i64)> {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if let Some((1, k)) = num::as_small_rat(arena, exp)
                    && (2..=4).contains(&k)
                    && contains_var(arena, base, var)
                {
                    return Some((id, base, k as i64));
                }
                stack.push(base);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    if let Some((1, k)) = num::as_small_rat(arena, p.exp)
                        && (2..=4).contains(&k)
                        && contains_var(arena, p.base, var)
                    {
                        let half_node = p.base;
                        let _ = half_node;
                        return Some((id, p.base, k as i64));
                    }
                    stack.push(p.base);
                }
            }
            _ => {}
        }
    }
    None
}

/// Isolates a linear occurrence of `rad_node` (`a * rad + b = 0`) and eliminates it via `a^k * base - (-b)^k = 0`.
fn eliminate_one_radical(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, SolverError> {
    let Some((_, base, k)) = find_radical_in_var(arena, expr, var) else {
        return Ok(None);
    };
    let k_inv = arena.intern_rat(1, k)?;
    let rad = arena.pow(base, k_inv)?;
    let ex = expand(arena, expr)?;

    let mut a_parts = Vec::new();
    let mut b_parts = Vec::new();
    let mut items = Vec::new();
    if let ExprNode::Add { coeff, terms } = *arena.node(ex) {
        if !num::is_any_zero(arena, coeff) {
            items.push(coeff);
        }
        for t in arena.add_terms(terms).to_vec() {
            items.push(arena.mul(t.coeff, t.term)?);
        }
    } else {
        items.push(ex);
    }

    for item in items {
        if item == rad {
            a_parts.push(arena.intern_int(1)?);
            continue;
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(item)
            && noncomm.is_empty()
        {
            let pts = arena.pow_terms(comm).to_vec();
            let mut found = false;
            let mut rest = vec![coeff];
            for p in pts {
                if !found && p.base == base && num::as_small_rat(arena, p.exp) == Some((1, k as u64)) {
                    found = true;
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            if found {
                a_parts.push(arena.mul_many(&rest)?);
                continue;
            }
        }
        b_parts.push(item);
    }
    if a_parts.is_empty() {
        return Ok(None);
    }
    let a = arena.add_many(&a_parts)?;
    let b = if b_parts.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&b_parts)?
    };
    let k_id = arena.intern_int(k)?;
    let ak = arena.pow(a, k_id)?;
    let lhs = arena.mul(ak, base)?;
    let neg_b = arena.neg(b)?;
    let rhs = arena.pow(neg_b, k_id)?;
    let diff = arena.sub(lhs, rhs)?;
    Ok(Some(expand(arena, diff)?))
}

/// Normalizes `exp(k * g)` -> `exp(g)^k` when `exp(g)` is also present (e.g. `exp(2*x) - 3*exp(x) + 2`).
fn normalize_exp_powers(arena: &mut Arena, expr: ExprId, var: ExprId) -> Result<ExprId, SolverError> {
    // Collect all `exp(arg)` arguments depending on `var`.
    let mut exp_args = Vec::new();
    let mut visited = FxHashSet::default();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn {
                op: UnaryOp::Exp,
                arg,
            } if contains_var(arena, arg, var) => {
                if !exp_args.contains(&arg) {
                    exp_args.push(arg);
                }
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
            }
            _ => {}
        }
    }
    if exp_args.len() < 2 {
        return Ok(expr);
    }
    let mut cur = expr;
    for &g in &exp_args {
        let exp_g = arena.exp(g)?;
        for &h in &exp_args {
            if h == g {
                continue;
            }
            let q_raw = arena.div(h, g)?;
            let q = expr_cancel(arena, q_raw).unwrap_or(h);
            if let Some(k) = num::as_i64(arena, q)
                && (2..=6).contains(&k.abs())
            {
                let exp_h = arena.exp(h)?;
                let k_id = arena.intern_int(k)?;
                let repl = arena.pow(exp_g, k_id)?;
                cur = arena.subs(cur, &[(exp_h, repl)], false)?;
            }
        }
    }
    Ok(cur)
}

/// Finds the unique transcendental atom `T(g(var))` in `expr` (if any).
fn find_transcendental_atoms(
    arena: &Arena,
    expr: ExprId,
    var: ExprId,
) -> Vec<(ExprId, UnaryOp, ExprId)> {
    let mut out = Vec::new();
    let mut visited = FxHashSet::default();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn { op, arg }
                if matches!(
                    op,
                    UnaryOp::Exp
                        | UnaryOp::Log
                        | UnaryOp::Sin
                        | UnaryOp::Cos
                        | UnaryOp::Tan
                        | UnaryOp::Sinh
                        | UnaryOp::Cosh
                        | UnaryOp::Tanh
                ) && contains_var(arena, arg, var) =>
            {
                if !out.iter().any(|(eid, _, _)| *eid == id) {
                    out.push((id, op, arg));
                }
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
            }
            _ => {}
        }
    }
    out
}

/// Inverts `op(arg) = val` to candidate sub-equations `arg - rhs = 0`.
fn invert_transcendental(
    arena: &mut Arena,
    op: UnaryOp,
    val: ExprId,
    domain: Domain,
) -> Result<Vec<ExprId>, SolverError> {
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;
    let pi = arena.intern_const(MathConst::Pi)?;
    let i_unit = arena.intern_const(MathConst::I)?;

    let mut rhss = Vec::new();
    match op {
        UnaryOp::Exp => {
            if expr_is_zero(arena, val)? {
                return Ok(Vec::new());
            }
            if domain == Domain::Reals
                && free_symbols(arena, val).is_empty()
                && let Some(z) = eval_complex_f64(arena, val, &FxHashMap::default())
                && (z.1.abs() > 1e-10 || z.0 <= 0.0)
            {
                return Ok(Vec::new());
            }
            let lv = arena.log(val)?;
            rhss.push(clean_expr(arena, lv)?);
        }
        UnaryOp::Log => {
            let ev = arena.exp(val)?;
            rhss.push(clean_expr(arena, ev)?);
        }
        UnaryOp::Sin => {
            if domain == Domain::Reals
                && free_symbols(arena, val).is_empty()
                && let Some(z) = eval_complex_f64(arena, val, &FxHashMap::default())
                && (z.1.abs() > 1e-10 || z.0.abs() > 1.0 + 1e-10)
            {
                return Ok(Vec::new());
            }
            let a = arena.asin(val)?;
            rhss.push(a);
            let b = arena.sub(pi, a)?;
            if b != a && !const_expr_approx_eq(arena, a, b) {
                rhss.push(b);
            }
        }
        UnaryOp::Cos => {
            if domain == Domain::Reals
                && free_symbols(arena, val).is_empty()
                && let Some(z) = eval_complex_f64(arena, val, &FxHashMap::default())
                && (z.1.abs() > 1e-10 || z.0.abs() > 1.0 + 1e-10)
            {
                return Ok(Vec::new());
            }
            let a = arena.acos(val)?;
            rhss.push(a);
            let two_pi = arena.mul(two, pi)?;
            let b = arena.sub(two_pi, a)?;
            if b != a && !const_expr_approx_eq(arena, a, b) {
                rhss.push(b);
            }
        }
        UnaryOp::Tan => {
            let neg_i = arena.neg(i_unit)?;
            if val == i_unit || val == neg_i {
                return Ok(Vec::new());
            }
            rhss.push(arena.atan(val)?);
        }
        UnaryOp::Sinh => {
            let v2 = arena.pow(val, two)?;
            let v2p1 = arena.add(v2, one)?;
            let s = simplify_sqrt(arena, v2p1)?;
            let vs = arena.add(val, s)?;
            let lvs = arena.log(vs)?;
            rhss.push(clean_expr(arena, lvs)?);
            if domain == Domain::Complexes {
                let sv = arena.sub(s, val)?;
                let lsv = arena.log(sv)?;
                let ipi = arena.mul(i_unit, pi)?;
                let alt = arena.add(lsv, ipi)?;
                rhss.push(clean_expr(arena, alt)?);
            }
        }
        UnaryOp::Cosh => {
            if domain == Domain::Reals
                && free_symbols(arena, val).is_empty()
                && let Some(z) = eval_complex_f64(arena, val, &FxHashMap::default())
                && (z.1.abs() > 1e-10 || z.0 < 1.0 - 1e-10)
            {
                return Ok(Vec::new());
            }
            let v2 = arena.pow(val, two)?;
            let v2m1 = arena.sub(v2, one)?;
            let s = simplify_sqrt(arena, v2m1)?;
            let vp = arena.add(val, s)?;
            let lvp = arena.log(vp)?;
            let r1 = clean_expr(arena, lvp)?;
            rhss.push(r1);
            let vm = arena.sub(val, s)?;
            let lvm = arena.log(vm)?;
            let r2 = clean_expr(arena, lvm)?;
            if r2 != r1 {
                rhss.push(r2);
            }
        }
        UnaryOp::Tanh => {
            if num::is_exact_one(arena, val) || num::is_exact_neg_one(arena, val) {
                return Ok(Vec::new());
            }
            if domain == Domain::Reals
                && free_symbols(arena, val).is_empty()
                && let Some(z) = eval_complex_f64(arena, val, &FxHashMap::default())
                && (z.1.abs() > 1e-10 || z.0.abs() >= 1.0 - 1e-12)
            {
                return Ok(Vec::new());
            }
            let half = arena.intern_rat(1, 2)?;
            let opv = arena.add(one, val)?;
            let omv = arena.sub(one, val)?;
            let q = arena.div(opv, omv)?;
            let lq = arena.log(q)?;
            let prod = arena.mul(half, lq)?;
            rhss.push(clean_expr(arena, prod)?);
        }
        _ => {}
    }
    Ok(rhss)
}

fn is_periodic_in_domain(op: UnaryOp, domain: Domain) -> bool {
    match domain {
        Domain::Reals => matches!(op, UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tan),
        Domain::Complexes => matches!(
            op,
            UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Tan
                | UnaryOp::Exp
                | UnaryOp::Sinh
                | UnaryOp::Cosh
                | UnaryOp::Tanh
        ),
    }
}

fn collect_candidates(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    domain: Domain,
    depth: usize,
) -> Result<Vec<(ExprId, bool)>, SolverError> {
    if depth > 6 {
        return Ok(Vec::new());
    }
    if expr_is_zero(arena, expr)? || !contains_var(arena, expr, var) {
        return Ok(Vec::new());
    }

    // Rewrite via `together` and take numerator (poles filtered at top level!).
    let tog = expr_together(arena, expr).unwrap_or(expr);
    let (num_e, _) = split_fraction(arena, tog).unwrap_or((tog, arena.intern_int(1)?));

    // Product factoring: `A * B = 0` -> solve `A = 0` union solve `B = 0`.
    if let ExprNode::Mul { comm, noncomm, .. } = *arena.node(num_e)
        && noncomm.is_empty()
    {
        let pts = arena.pow_terms(comm).to_vec();
        let mut cands = Vec::new();
        for p in pts {
            if contains_var(arena, p.base, var) && !num::is_negative_num(arena, p.exp) {
                cands.extend(collect_candidates(arena, p.base, var, domain, depth + 1)?);
            }
        }
        return Ok(cands);
    }
    if let ExprNode::Pow { base, exp } = *arena.node(num_e)
        && contains_var(arena, base, var)
        && num::is_positive_num(arena, exp)
    {
        return collect_candidates(arena, base, var, domain, depth + 1);
    }

    // Direct polynomial solver (handles ZZ/QQ factorization, deg 1..=4 radicals, deg >= 5 CRootOf).
    if crate::roots::try_poly_coeffs_in_var(arena, num_e, var)?.is_some() {
        return Ok(poly_roots_with_rootof(arena, num_e, var)?
            .into_iter()
            .map(|(r, _)| (r, false))
            .collect());
    }

    // Radical equation elimination (up to 3 nested radicals).
    if let Some(elim) = eliminate_one_radical(arena, num_e, var)? {
        return collect_candidates(arena, elim, var, domain, depth + 1);
    }

    // Transcendental substitution & inversion.
    let norm = normalize_exp_powers(arena, num_e, var)?;
    let atoms = find_transcendental_atoms(arena, norm, var);
    if atoms.len() == 1 {
        let (atom_id, op, arg) = atoms[0];
        let dummy = arena.intern_symbol(
            &format!("__rsym_trans_{depth}__"),
            rsym_core::AssumptionBits::default_symbol(),
        )?;
        let replaced = arena.subs(norm, &[(atom_id, dummy)], false)?;
        if !contains_var(arena, replaced, var) {
            let periodic = is_periodic_in_domain(op, domain);
            let u_cands = collect_candidates(arena, replaced, dummy, domain, depth + 1)?;
            let mut out = Vec::new();
            for (u, u_per) in u_cands {
                for rhs in invert_transcendental(arena, op, u, domain)? {
                    if arg == var {
                        out.push((rhs, periodic || u_per));
                    } else {
                        let sub_eq = arena.sub(arg, rhs)?;
                        for (r, r_per) in
                            collect_candidates(arena, sub_eq, var, domain, depth + 1)?
                        {
                            out.push((r, r_per || periodic || u_per));
                        }
                    }
                }
            }
            return Ok(out);
        }
    }

    // Try expanding `expr` via `simplify` (e.g. `sin^2 + cos^2`).
    if depth == 0 {
        let simp = simplify(arena, norm, SimplifyConfig::default())?;
        if simp != num_e {
            return collect_candidates(arena, simp, var, domain, depth + 1);
        }
    }

    Ok(Vec::new())
}

/// Solves `expr = 0` for `var` over `domain`, returning strictly verified & deduplicated roots.
pub fn solve(arena: &mut Arena, expr: ExprId, var: ExprId) -> Result<Vec<ExprId>, SolverError> {
    solve_in_domain(arena, expr, var, Domain::Complexes)
}

/// Solves `expr = 0` for `var` inside `domain`, returning a canonical [`SymSet`].
pub fn solveset(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    domain: Domain,
) -> Result<SymSet, SolverError> {
    if expr_is_zero(arena, expr)? {
        return Ok(match domain {
            Domain::Reals => SymSet::Reals,
            Domain::Complexes => SymSet::Complexes,
        });
    }
    if !contains_var(arena, expr, var) {
        return Ok(SymSet::EmptySet);
    }
    let roots = solve_in_domain_internal(arena, expr, var, domain, true)?;
    Ok(SymSet::finite(arena, roots))
}

pub fn solve_in_domain(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    domain: Domain,
) -> Result<Vec<ExprId>, SolverError> {
    solve_in_domain_internal(arena, expr, var, domain, false)
}

fn solve_in_domain_internal(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    domain: Domain,
    reject_periodic: bool,
) -> Result<Vec<ExprId>, SolverError> {
    if expr_is_zero(arena, expr)? || !contains_var(arena, expr, var) {
        return Ok(Vec::new());
    }

    let mut dens = Vec::new();
    collect_denominators(arena, expr, var, &mut dens);

    let raw_cands = collect_candidates(arena, expr, var, domain, 0)?;

    let mut verified: Vec<ExprId> = Vec::new();
    for (r, from_per) in raw_cands {
        let r_clean = clean_expr(arena, r)?;
        if domain == Domain::Reals && is_definitely_real(arena, r_clean) == Some(false) {
            continue;
        }
        if is_pole(arena, &dens, var, r_clean) {
            continue;
        }
        if !satisfies_equation(arena, expr, var, r_clean) {
            continue;
        }
        if reject_periodic && from_per {
            return Err(SolverError::NotImplemented(
                "infinite periodic solution set is not yet represented as ImageSet in solveset; use solve() for principal roots".into(),
            ));
        }
        if verified
            .iter()
            .any(|&ex| ex == r_clean || const_expr_approx_eq(arena, ex, r_clean))
        {
            continue;
        }
        verified.push(r_clean);
    }

    verified.sort_by(|&a, &b| {
        crate::eval::cmp_real_expr(arena, a, b).unwrap_or_else(|| a.cmp(&b))
    });
    Ok(verified)
}
