//! Nonlinear polynomial system solver (`nonlinsolve`) via 2C Lex Reduced Gröbner basis
//! and recursive triangular back-substitution.

use rsym_core::{Arena, ExprId, num};
use rsym_polys::multi::rational::split_fraction;
use rsym_polys::{GroebnerConfig, MonomialOrder, expand, expr_cancel, expr_groebner, expr_together};
use rustc_hash::FxHashMap;

use crate::error::SolverError;
use crate::eval::{c_abs, contains_var, eval_complex_f64, free_symbols};
use crate::linsolve::linsolve;
use crate::roots::{clean_expr, expr_is_zero, try_poly_coeffs_in_var};
use crate::sets::SymSet;
use crate::univariate::{Domain, solve_in_domain};

/// Solves a system of polynomial/rational equations `eqs` (`e_i = 0`) in `vars`.
pub fn nonlinsolve(
    arena: &mut Arena,
    eqs: &[ExprId],
    vars: &[ExprId],
    config: GroebnerConfig,
) -> Result<SymSet, SolverError> {
    if vars.is_empty() {
        return Err(SolverError::InvalidArgument(
            "nonlinsolve requires at least one variable".into(),
        ));
    }
    if eqs.is_empty() {
        return Ok(SymSet::FiniteTupleSet(vec![vars.to_vec()]));
    }

    // Fast path for purely linear systems!
    if let Ok(lin) = linsolve(arena, eqs, vars) {
        return Ok(lin);
    }

    // Record raw denominators for strict pole filtering and clear denominators.
    let mut nums = Vec::with_capacity(eqs.len());
    let mut dens = Vec::new();
    for &eq in eqs {
        let tog = expr_together(arena, eq).unwrap_or(eq);
        let (n, d) = split_fraction(arena, tog).unwrap_or((tog, arena.intern_int(1)?));
        if !num::is_exact_one(arena, d) {
            dens.push(d);
        }
        let n_ex = expand(arena, n).unwrap_or(n);
        if !num::is_exact_zero(arena, n_ex) {
            nums.push(n_ex);
        }
    }

    if nums.is_empty() {
        return Ok(SymSet::FiniteTupleSet(vec![vars.to_vec()]));
    }

    // Single variable fast path.
    if vars.len() == 1 && nums.len() == 1 {
        let rs = solve_in_domain(arena, nums[0], vars[0], Domain::Complexes)?;
        let mut tuples = Vec::new();
        for r in rs {
            let mut env = Vec::with_capacity(1);
            env.push((vars[0], r));
            if verify_system(arena, eqs, &dens, &env) {
                tuples.push(vec![r]);
            }
        }
        return Ok(SymSet::finite_tuples(tuples));
    }

    // Collect any extra parameter symbols outside `vars`.
    let mut all_vars = vars.to_vec();
    for &e in &nums {
        for s in free_symbols(arena, e) {
            if !all_vars.contains(&s) {
                all_vars.push(s);
            }
        }
    }

    // Compute Lex Reduced Gröbner Basis via Phase 2C engine.
    let basis = expr_groebner(arena, &nums, &all_vars, MonomialOrder::Lex, config)?;
    if basis.is_empty() || (basis.len() == 1 && num::is_exact_zero(arena, basis[0])) {
        return Ok(SymSet::FiniteTupleSet(vec![vars.to_vec()]));
    }
    if basis.len() == 1 && num::is_exact_one(arena, basis[0]) {
        return Ok(SymSet::EmptySet);
    }

    // Recursive triangular back-substitution from last variable `vars[n-1]` down to `vars[0]`.
    let mut raw_sols: Vec<Vec<ExprId>> = Vec::new();
    let mut cur_sol = vars.to_vec();
    back_substitute(
        arena,
        &basis,
        vars,
        vars.len() - 1,
        &mut cur_sol,
        &mut raw_sols,
        0,
    )?;

    // Strictly verify every completed tuple against original equations & forbidden denominators.
    let mut verified: Vec<Vec<ExprId>> = Vec::new();
    for tup in raw_sols {
        let pairs: Vec<(ExprId, ExprId)> = vars.iter().copied().zip(tup.iter().copied()).collect();
        if !verify_system(arena, eqs, &dens, &pairs) {
            continue;
        }
        let dup = verified.iter().any(|existing| {
            existing.len() == tup.len()
                && existing
                    .iter()
                    .zip(tup.iter())
                    .all(|(&a, &b)| a == b || crate::eval::const_expr_approx_eq(arena, a, b))
        });
        if !dup {
            verified.push(tup);
        }
    }

    Ok(SymSet::finite_tuples(verified))
}

fn back_substitute(
    arena: &mut Arena,
    eqs: &[ExprId],
    vars: &[ExprId],
    idx: usize,
    cur_sol: &mut [ExprId],
    out: &mut Vec<Vec<ExprId>>,
    depth: usize,
) -> Result<(), SolverError> {
    if depth > 64 || out.len() >= 1024 {
        return Ok(());
    }
    let var = vars[idx];

    // Partition equations: univariate in `var` (ignoring `vars[0..idx]`? No: ONLY `var` among `vars`!).
    let mut uni_in_var: Vec<(usize, ExprId)> = Vec::new();
    let mut other_eqs: Vec<ExprId> = Vec::new();

    for &e in eqs {
        let e_clean = clean_sub_expr(arena, e)?;
        if expr_is_zero(arena, e_clean)? {
            continue;
        }
        let has_this = contains_var(arena, e_clean, var);
        let has_other_var = vars
            .iter()
            .enumerate()
            .any(|(j, &ov)| j != idx && contains_var(arena, e_clean, ov));
        if !has_this && !has_other_var {
            // Contradiction: nonzero constant!
            return Ok(());
        }
        if has_this && !has_other_var {
            let deg = try_poly_coeffs_in_var(arena, e_clean, var)?
                .map(|c| c.len().saturating_sub(1))
                .unwrap_or(999);
            uni_in_var.push((deg, e_clean));
        } else {
            other_eqs.push(e_clean);
        }
    }

    if uni_in_var.is_empty() {
        // Free variable at `idx`.
        cur_sol[idx] = var;
        if idx == 0 {
            out.push(cur_sol.to_vec());
        } else {
            back_substitute(arena, &other_eqs, vars, idx - 1, cur_sol, out, depth + 1)?;
        }
        return Ok(());
    }

    // Pick lowest-degree equation in `var`.
    uni_in_var.sort_by_key(|&(d, _)| d);
    let primary = uni_in_var[0].1;
    let cands = solve_in_domain(arena, primary, var, Domain::Complexes)?;

    for val in cands {
        let v_clean = clean_expr(arena, val)?;
        // Check all remaining univariate equations in `var` at `var = v_clean`.
        let mut ok = true;
        for &(_, other_u) in &uni_in_var[1..] {
            let sub = arena.subs(other_u, &[(var, v_clean)], false)?;
            if !approx_or_exact_zero(arena, sub) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }

        cur_sol[idx] = v_clean;
        if idx == 0 {
            if other_eqs
                .iter()
                .all(|&e| arena.subs(e, &[(var, v_clean)], false).is_ok_and(|s| approx_or_exact_zero(arena, s)))
            {
                out.push(cur_sol.to_vec());
            }
        } else {
            let mut next_eqs = Vec::with_capacity(other_eqs.len());
            for &e in &other_eqs {
                let s = arena.subs(e, &[(var, v_clean)], false)?;
                next_eqs.push(clean_sub_expr(arena, s)?);
            }
            back_substitute(arena, &next_eqs, vars, idx - 1, cur_sol, out, depth + 1)?;
        }
    }
    Ok(())
}

fn clean_sub_expr(arena: &mut Arena, expr: ExprId) -> Result<ExprId, SolverError> {
    let ex = expand(arena, expr).unwrap_or(expr);
    if let Ok(c) = expr_cancel(arena, ex) {
        return Ok(c);
    }
    Ok(ex)
}

fn approx_or_exact_zero(arena: &mut Arena, expr: ExprId) -> bool {
    if expr_is_zero(arena, expr).unwrap_or(false) {
        return true;
    }
    if let Ok(c) = clean_expr(arena, expr)
        && expr_is_zero(arena, c).unwrap_or(false)
    {
        return true;
    }
    if free_symbols(arena, expr).is_empty()
        && let Some(z) = eval_complex_f64(arena, expr, &FxHashMap::default())
    {
        return c_abs(z) < 1e-7;
    }
    false
}

fn verify_system(
    arena: &mut Arena,
    eqs: &[ExprId],
    dens: &[ExprId],
    pairs: &[(ExprId, ExprId)],
) -> bool {
    for &d in dens {
        if let Ok(sub) = arena.subs(d, pairs, true)
            && approx_or_exact_zero(arena, sub)
        {
            return false;
        }
    }
    for &eq in eqs {
        let Ok(sub) = arena.subs(eq, pairs, true) else {
            return false;
        };
        if !approx_or_exact_zero(arena, sub) {
            return false;
        }
    }
    true
}
