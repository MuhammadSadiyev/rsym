//! Parametric exact linear system solver (`linsolve`) over `rsym-matrices` `DomainMatrix`.

use rsym_core::{Arena, ExprId, ExprNode, NaryOp, num};
use rsym_matrices::DenseMatrix;
use rsym_polys::{expand, expr_cancel};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::SolverError;
use crate::roots::expr_is_zero;
use crate::sets::SymSet;

/// Returns `true` if any solve variable in `var_col` occurs free inside `root` (skipping `RootOf`).
fn contains_any_var(arena: &Arena, root: ExprId, var_col: &FxHashMap<ExprId, usize>) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if var_col.contains_key(&id) {
            return true;
        }
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::NaryFn {
                op: NaryOp::RootOf, ..
            } => {}
            ExprNode::NaryFn {
                op: NaryOp::Subs,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 3 {
                    let (e, v, pt) = (slice[0], slice[1], slice[2]);
                    if !var_col.contains_key(&v) && contains_any_var(arena, e, var_col) {
                        return true;
                    }
                    if contains_any_var(arena, pt, var_col) {
                        return true;
                    }
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn {
                op: NaryOp::Integral,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 4 {
                    let (f, u, a, b) = (slice[0], slice[1], slice[2], slice[3]);
                    if !var_col.contains_key(&u) && contains_any_var(arena, f, var_col) {
                        return true;
                    }
                    if contains_any_var(arena, a, var_col) || contains_any_var(arena, b, var_col) {
                        return true;
                    }
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn { args, .. } => {
                stack.extend_from_slice(arena.expr_args(args));
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.coeff);
                    stack.push(t.term);
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }
    false
}

/// Single-pass `O(terms)` extraction of `(A, b)` from linear equations `eqs` (`e_i = 0`) in `vars`.
pub fn equations_to_linear_system(
    arena: &mut Arena,
    eqs: &[ExprId],
    vars: &[ExprId],
) -> Result<(DenseMatrix, DenseMatrix), SolverError> {
    let m = eqs.len();
    let n = vars.len();
    if n == 0 {
        return Err(SolverError::InvalidArgument(
            "linsolve requires at least one variable".into(),
        ));
    }
    let mut var_col: FxHashMap<ExprId, usize> = FxHashMap::with_capacity_and_hasher(n, Default::default());
    for (c, &v) in vars.iter().enumerate() {
        if !matches!(arena.node(v), ExprNode::Symbol(_)) {
            return Err(SolverError::InvalidArgument(format!(
                "linsolve variable '{}' must be a Symbol",
                arena.display_expr(v)
            )));
        }
        if var_col.insert(v, c).is_some() {
            return Err(SolverError::InvalidArgument(format!(
                "duplicate variable '{}' in linsolve",
                arena.display_expr(v)
            )));
        }
    }

    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let mut a_data = vec![zero; m * n];
    let mut b_data = vec![zero; m];

    let mut col_terms: Vec<Vec<ExprId>> = (0..n).map(|_| Vec::new()).collect();
    let mut const_terms: Vec<ExprId> = Vec::new();
    let mut items: Vec<ExprId> = Vec::new();

    for (r, &eq) in eqs.iter().enumerate() {
        for ct in &mut col_terms {
            ct.clear();
        }
        const_terms.clear();
        items.clear();

        let ex = expand(arena, eq)?;
        match *arena.node(ex) {
            ExprNode::Add { coeff, terms } => {
                if !num::is_exact_zero(arena, coeff) {
                    items.push(coeff);
                }
                let slice = arena.add_terms(terms).to_vec();
                for t in slice {
                    if num::is_exact_one(arena, t.coeff) {
                        items.push(t.term);
                    } else {
                        items.push(arena.mul(t.coeff, t.term)?);
                    }
                }
            }
            _ => {
                if !num::is_exact_zero(arena, ex) {
                    items.push(ex);
                }
            }
        }

        for &item in &items {
            if !contains_any_var(arena, item, &var_col) {
                const_terms.push(item);
                continue;
            }
            if let Some(&c) = var_col.get(&item) {
                col_terms[c].push(one);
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
                let mut found_col: Option<usize> = None;
                let mut rest = Vec::with_capacity(pts.len() + 1);
                if !num::is_exact_one(arena, coeff) {
                    rest.push(coeff);
                }
                for p in pts {
                    let base_has = contains_any_var(arena, p.base, &var_col);
                    let exp_has = contains_any_var(arena, p.exp, &var_col);
                    if !base_has && !exp_has {
                        rest.push(if num::is_exact_one(arena, p.exp) {
                            p.base
                        } else {
                            arena.pow(p.base, p.exp)?
                        });
                        continue;
                    }
                    if let Some(&c) = var_col.get(&p.base)
                        && num::is_exact_one(arena, p.exp)
                        && !exp_has
                        && found_col.is_none()
                    {
                        found_col = Some(c);
                        continue;
                    }
                    return Err(SolverError::InvalidArgument(format!(
                        "nonlinear term '{}' in linsolve",
                        arena.display_expr(item)
                    )));
                }
                if let Some(c) = found_col {
                    let coef_expr = if rest.is_empty() {
                        one
                    } else if rest.len() == 1 {
                        rest[0]
                    } else {
                        arena.mul_many(&rest)?
                    };
                    col_terms[c].push(coef_expr);
                    continue;
                }
            }
            return Err(SolverError::InvalidArgument(format!(
                "nonlinear term '{}' in linsolve",
                arena.display_expr(item)
            )));
        }

        for c in 0..n {
            if !col_terms[c].is_empty() {
                a_data[r * n + c] = if col_terms[c].len() == 1 {
                    col_terms[c][0]
                } else {
                    arena.add_many(&col_terms[c])?
                };
            }
        }
        if !const_terms.is_empty() {
            let sum_c = if const_terms.len() == 1 {
                const_terms[0]
            } else {
                arena.add_many(&const_terms)?
            };
            b_data[r] = arena.neg(sum_c)?;
        }
    }

    Ok((
        DenseMatrix::new(m, n, a_data)?,
        DenseMatrix::new(m, 1, b_data)?,
    ))
}

/// Solves a linear system given equations `eqs` (`e_i = 0`) in `vars`.
/// Returns `SymSet::EmptySet` if inconsistent, or `SymSet::FiniteTupleSet(vec![sol_tuple])`.
pub fn linsolve(
    arena: &mut Arena,
    eqs: &[ExprId],
    vars: &[ExprId],
) -> Result<SymSet, SolverError> {
    if vars.is_empty() {
        return Err(SolverError::InvalidArgument(
            "linsolve requires at least one variable".into(),
        ));
    }
    if eqs.is_empty() {
        return Ok(SymSet::FiniteTupleSet(vec![vars.to_vec()]));
    }
    let (a, b) = equations_to_linear_system(arena, eqs, vars)?;
    linsolve_matrix(arena, &a, &b, vars)
}

/// Solves `A * x = b` exactly using 3A domain-lifted Bareiss `rref`.
pub fn linsolve_matrix(
    arena: &mut Arena,
    a: &DenseMatrix,
    b: &DenseMatrix,
    vars: &[ExprId],
) -> Result<SymSet, SolverError> {
    if a.rows != b.rows || b.cols != 1 {
        return Err(SolverError::InvalidArgument(
            "linsolve_matrix expects A (m x n) and b (m x 1)".into(),
        ));
    }
    if a.cols != vars.len() {
        return Err(SolverError::InvalidArgument(format!(
            "variable count ({}) does not match matrix column count ({})",
            vars.len(),
            a.cols
        )));
    }
    let n = a.cols;
    let aug = a.hstack(b)?;
    let (rref_m, pivots) = rsym_matrices::rref(arena, &aug)?;

    // Inconsistent iff RHS column `n` is a pivot!
    if pivots.contains(&n) {
        return Ok(SymSet::EmptySet);
    }

    let mut is_pivot = vec![false; n];
    for &p in &pivots {
        if p < n {
            is_pivot[p] = true;
        }
    }

    let mut sol = vars.to_vec();
    for (row, &pcol) in pivots.iter().enumerate() {
        if pcol >= n {
            continue;
        }
        let rhs = rref_m.get(row, n)?;
        let mut expr = rhs;
        for j in 0..n {
            if !is_pivot[j] {
                let c = rref_m.get(row, j)?;
                if !num::is_exact_zero(arena, c) && !expr_is_zero(arena, c)? {
                    let term = arena.mul(c, vars[j])?;
                    expr = arena.sub(expr, term)?;
                }
            }
        }
        sol[pcol] = expr_cancel(arena, expr).unwrap_or(expr);
    }

    Ok(SymSet::FiniteTupleSet(vec![sol]))
}
