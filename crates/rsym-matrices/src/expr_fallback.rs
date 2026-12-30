//! Safe exact `Expr` fallback for matrices containing `Const(I)`, radicals (`sqrt(d)`),
//! or `Float64` entries that cannot be lifted into `IBig`/`PolyZZ`.

use rsym_core::{Arena, ExprId, ExprNode, MathConst, num};
use rsym_polys::{expr_cancel, expand};

use crate::dense::DenseMatrix;
use crate::error::MatrixError;

fn check_commutative(arena: &Arena, data: &[ExprId]) -> Result<(), MatrixError> {
    for &id in data {
        if !arena.is_commutative(id) {
            return Err(MatrixError::NotImplemented(
                "non-commutative matrix algebra is not supported".into(),
            ));
        }
    }
    Ok(())
}

/// Simplifies an expression to canonical form and tests whether it equals exact zero.
pub fn expr_is_zero(arena: &mut Arena, id: ExprId) -> Result<bool, MatrixError> {
    if num::is_exact_zero(arena, id) {
        return Ok(true);
    }
    let ex = expand(arena, id)?;
    if num::is_exact_zero(arena, ex) {
        return Ok(true);
    }
    if let Ok(c) = expr_cancel(arena, ex) {
        return Ok(num::is_exact_zero(arena, c));
    }
    Ok(false)
}

fn expr_clean(arena: &mut Arena, id: ExprId) -> Result<ExprId, MatrixError> {
    let ex = expand(arena, id)?;
    if num::is_exact_zero(arena, ex) {
        return Ok(arena.intern_int(0)?);
    }
    if let Ok(c) = expr_cancel(arena, ex) {
        return Ok(c);
    }
    Ok(ex)
}

/// Splits an expanded `Add`/`Mul`/`Const(I)` expression into `(re, im)` if linear in `I`.
fn split_complex_linear(arena: &mut Arena, expr: ExprId) -> Result<Option<(ExprId, ExprId)>, MatrixError> {
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let i_unit = arena.intern_const(MathConst::I)?;

    let ex = expand(arena, expr)?;
    let mut re_terms = Vec::new();
    let mut im_terms = Vec::new();

    let push_term = |arena: &mut Arena,
                     t: ExprId,
                     re_terms: &mut Vec<ExprId>,
                     im_terms: &mut Vec<ExprId>|
     -> Result<bool, MatrixError> {
        if t == i_unit {
            im_terms.push(one);
            return Ok(true);
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(t)
            && noncomm.is_empty()
        {
            let pts = arena.pow_terms(comm).to_vec();
            let mut found_i = false;
            let mut rest = vec![coeff];
            for p in pts {
                if p.base == i_unit && num::is_exact_one(arena, p.exp) {
                    if found_i {
                        return Ok(false);
                    }
                    found_i = true;
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            if found_i {
                let im_part = arena.mul_many(&rest)?;
                im_terms.push(im_part);
            } else {
                re_terms.push(t);
            }
            return Ok(true);
        }
        re_terms.push(t);
        Ok(true)
    };

    if let ExprNode::Add { coeff, terms } = *arena.node(ex) {
        if !num::is_exact_zero(arena, coeff) && !push_term(arena, coeff, &mut re_terms, &mut im_terms)? {
            return Ok(None);
        }
        let slice = arena.add_terms(terms).to_vec();
        for t in slice {
            let full = arena.mul(t.coeff, t.term)?;
            if !push_term(arena, full, &mut re_terms, &mut im_terms)? {
                return Ok(None);
            }
        }
    } else if !push_term(arena, ex, &mut re_terms, &mut im_terms)? {
        return Ok(None);
    }

    let re = if re_terms.is_empty() {
        zero
    } else {
        arena.add_many(&re_terms)?
    };
    let im = if im_terms.is_empty() {
        zero
    } else {
        arena.add_many(&im_terms)?
    };
    if num::is_exact_zero(arena, im) {
        Ok(None)
    } else {
        Ok(Some((re, im)))
    }
}

/// Computes `1 / x`, rationalizing `a + b*I` and `a + b*sqrt(r)` so eigen/nullspace
/// vectors over `Q(I)` and `Q(sqrt(d))` simplify identically to SymPy.
pub fn expr_inv_exact(arena: &mut Arena, expr: ExprId) -> Result<ExprId, MatrixError> {
    let one = arena.intern_int(1)?;
    let ex = expand(arena, expr)?;
    if num::is_exact_one(arena, ex) {
        return Ok(one);
    }
    let neg_one = arena.intern_int(-1)?;
    if ex == neg_one {
        return Ok(neg_one);
    }

    // Rationalize `a + b*I` -> `(a - b*I) / (a^2 + b^2)`.
    if let Some((re, im)) = split_complex_linear(arena, ex)? {
        let two = arena.intern_int(2)?;
        let i_unit = arena.intern_const(MathConst::I)?;
        let re2 = arena.pow(re, two)?;
        let im2 = arena.pow(im, two)?;
        let norm = arena.add(re2, im2)?;
        let norm = expand(arena, norm)?;
        if !num::is_exact_zero(arena, norm) {
            let neg_im = arena.neg(im)?;
            let neg_im_i = arena.mul(neg_im, i_unit)?;
            let conj = arena.add(re, neg_im_i)?;
            let q = arena.div(conj, norm)?;
            return expr_clean(arena, q);
        }
    }

    // Rationalize `a + b*sqrt(r)` -> `(a - b*sqrt(r)) / (a^2 - b^2 * r)`.
    if let Some((a, b, r, rad)) = split_quadratic_radical(arena, ex)? {
        let two = arena.intern_int(2)?;
        let a2 = arena.pow(a, two)?;
        let b2 = arena.pow(b, two)?;
        let b2r = arena.mul(b2, r)?;
        let denom = arena.sub(a2, b2r)?;
        let denom = expand(arena, denom)?;
        if !num::is_exact_zero(arena, denom) {
            let neg_b = arena.neg(b)?;
            let neg_br = arena.mul(neg_b, rad)?;
            let conj = arena.add(a, neg_br)?;
            let q = arena.div(conj, denom)?;
            return expr_clean(arena, q);
        }
    }

    let q = arena.div(one, ex)?;
    expr_clean(arena, q)
}

fn split_quadratic_radical(
    arena: &mut Arena,
    expr: ExprId,
) -> Result<Option<(ExprId, ExprId, ExprId, ExprId)>, MatrixError> {
    let half = arena.intern_rat(1, 2)?;
    let one = arena.intern_int(1)?;
    let zero = arena.intern_int(0)?;

    let mut rad_atom: Option<(ExprId, ExprId)> = None; // (Pow(r, 1/2), r)
    let mut a_terms = Vec::new();
    let mut b_terms = Vec::new();

    let mut items = Vec::new();
    if let ExprNode::Add { coeff, terms } = *arena.node(expr) {
        if !num::is_exact_zero(arena, coeff) {
            items.push(coeff);
        }
        let slice = arena.add_terms(terms).to_vec();
        for t in slice {
            items.push(arena.mul(t.coeff, t.term)?);
        }
    } else {
        items.push(expr);
    }

    for item in items {
        if let ExprNode::Pow { base, exp } = *arena.node(item)
            && exp == half
        {
            match rad_atom {
                None => rad_atom = Some((item, base)),
                Some((prev, _)) if prev == item => {}
                Some(_) => return Ok(None),
            }
            b_terms.push(one);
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
            let mut found = None;
            let mut rest = vec![coeff];
            for p in pts {
                if p.exp == half {
                    let rad_id = arena.pow(p.base, p.exp)?;
                    if !matches!(arena.node(rad_id), ExprNode::Pow { .. }) {
                        rest.push(rad_id);
                        continue;
                    }
                    if found.is_some() {
                        return Ok(None);
                    }
                    match rad_atom {
                        None => rad_atom = Some((rad_id, p.base)),
                        Some((prev, _)) if prev == rad_id => {}
                        Some(_) => return Ok(None),
                    }
                    found = Some(rad_id);
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            if found.is_some() {
                b_terms.push(arena.mul_many(&rest)?);
                continue;
            }
        }
        a_terms.push(item);
    }

    let Some((rad, r)) = rad_atom else {
        return Ok(None);
    };
    let a = if a_terms.is_empty() {
        zero
    } else {
        arena.add_many(&a_terms)?
    };
    let b = if b_terms.is_empty() {
        zero
    } else {
        arena.add_many(&b_terms)?
    };
    Ok(Some((a, b, r, rad)))
}

/// Fraction-free determinant over `Expr` (safe with `I`, `sqrt(d)`, `Float64`).
pub fn expr_det(arena: &mut Arena, mat: &DenseMatrix) -> Result<ExprId, MatrixError> {
    if mat.rows != mat.cols {
        return Err(MatrixError::NotSquare {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    check_commutative(arena, &mat.data)?;
    let n = mat.rows;
    if n == 0 {
        return Ok(arena.intern_int(1)?);
    }
    if n == 1 {
        return Ok(expand(arena, mat.data[0])?);
    }
    if n == 2 {
        let ad = arena.mul(mat.data[0], mat.data[3])?;
        let bc = arena.mul(mat.data[1], mat.data[2])?;
        let diff = arena.sub(ad, bc)?;
        return Ok(expand(arena, diff)?);
    }

    let mut a = mat.data.clone();
    let mut sign_neg = false;
    let one = arena.intern_int(1)?;
    let zero = arena.intern_int(0)?;
    let mut denom_acc = one;

    for k in 0..n {
        let mut piv_row = None;
        for i in k..n {
            let v = expand(arena, a[i * n + k])?;
            a[i * n + k] = v;
            if !expr_is_zero(arena, v)? {
                piv_row = Some(i);
                break;
            } else {
                a[i * n + k] = zero;
            }
        }
        let Some(pr) = piv_row else {
            return Ok(zero);
        };
        if pr != k {
            for j in k..n {
                a.swap(k * n + j, pr * n + j);
            }
            sign_neg = !sign_neg;
        }
        let piv = a[k * n + k];
        for i in (k + 1)..n {
            let aik = expand(arena, a[i * n + k])?;
            a[i * n + k] = zero;
            if num::is_exact_zero(arena, aik) {
                continue;
            }
            denom_acc = arena.mul(denom_acc, piv)?;
            for j in (k + 1)..n {
                let t1 = arena.mul(piv, a[i * n + j])?;
                let t2 = arena.mul(aik, a[k * n + j])?;
                let diff = arena.sub(t1, t2)?;
                a[i * n + j] = expand(arena, diff)?;
            }
        }
    }

    let mut res = a[(n - 1) * n + (n - 1)];
    if !num::is_exact_one(arena, denom_acc) {
        let inv_d = expr_inv_exact(arena, denom_acc)?;
        res = arena.mul(res, inv_d)?;
    }
    if sign_neg {
        res = arena.neg(res)?;
    }
    expr_clean(arena, res)
}

/// Reduced row echelon form over `Expr` (using `expr_inv_exact` pivot normalization).
pub fn expr_rref(
    arena: &mut Arena,
    mat: &DenseMatrix,
    pivot_col_limit: usize,
) -> Result<(DenseMatrix, Vec<usize>), MatrixError> {
    check_commutative(arena, &mat.data)?;
    let rows = mat.rows;
    let cols = mat.cols;
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let mut a = Vec::with_capacity(mat.data.len());
    for &v in &mat.data {
        a.push(expr_clean(arena, v)?);
    }

    let mut pivots = Vec::new();
    let mut row = 0usize;
    let limit = pivot_col_limit.min(cols);

    for col in 0..limit {
        if row >= rows {
            break;
        }
        let mut piv_row = None;
        for i in row..rows {
            if !expr_is_zero(arena, a[i * cols + col])? {
                piv_row = Some(i);
                break;
            }
            a[i * cols + col] = zero;
        }
        let Some(pr) = piv_row else {
            continue;
        };
        if pr != row {
            for j in col..cols {
                a.swap(row * cols + j, pr * cols + j);
            }
        }
        let piv = a[row * cols + col];
        let inv_piv = expr_inv_exact(arena, piv)?;
        a[row * cols + col] = one;
        for j in (col + 1)..cols {
            if !num::is_exact_zero(arena, a[row * cols + j]) {
                let prod = arena.mul(inv_piv, a[row * cols + j])?;
                a[row * cols + j] = expr_clean(arena, prod)?;
            }
        }
        for i in 0..rows {
            if i == row {
                continue;
            }
            let factor = a[i * cols + col];
            if expr_is_zero(arena, factor)? {
                a[i * cols + col] = zero;
                continue;
            }
            a[i * cols + col] = zero;
            for j in (col + 1)..cols {
                let sub = arena.mul(factor, a[row * cols + j])?;
                let next = arena.sub(a[i * cols + j], sub)?;
                a[i * cols + j] = expr_clean(arena, next)?;
            }
        }
        pivots.push(col);
        row += 1;
    }

    Ok((DenseMatrix { rows, cols, data: a }, pivots))
}

pub fn expr_inv(arena: &mut Arena, mat: &DenseMatrix) -> Result<DenseMatrix, MatrixError> {
    if mat.rows != mat.cols {
        return Err(MatrixError::NotSquare {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    let n = mat.rows;
    let eye = DenseMatrix::eye(arena, n)?;
    let aug = mat.hstack(&eye)?;
    let (red, pivots) = expr_rref(arena, &aug, n)?;
    if pivots.len() < n {
        return Err(MatrixError::SingularMatrix);
    }
    let cols_rhs: Vec<usize> = (n..2 * n).collect();
    let rows_all: Vec<usize> = (0..n).collect();
    red.slice(&rows_all, &cols_rhs)
}

pub fn expr_nullspace(
    arena: &mut Arena,
    mat: &DenseMatrix,
) -> Result<Vec<DenseMatrix>, MatrixError> {
    let (red, pivots) = expr_rref(arena, mat, mat.cols)?;
    let cols = mat.cols;
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let mut is_piv = vec![false; cols];
    for &p in &pivots {
        is_piv[p] = true;
    }
    let mut out = Vec::new();
    for free in 0..cols {
        if is_piv[free] {
            continue;
        }
        let mut v = vec![zero; cols];
        v[free] = one;
        for (r, &pcol) in pivots.iter().enumerate() {
            let entry = red.data[r * cols + free];
            if !num::is_exact_zero(arena, entry) {
                v[pcol] = arena.neg(entry)?;
            }
        }
        out.push(DenseMatrix {
            rows: cols,
            cols: 1,
            data: v,
        });
    }
    Ok(out)
}

pub fn expr_lu_solve(
    arena: &mut Arena,
    mat: &DenseMatrix,
    rhs: &DenseMatrix,
) -> Result<DenseMatrix, MatrixError> {
    if mat.rows != rhs.rows {
        return Err(MatrixError::ShapeMismatch {
            expected: format!("{} rows", mat.rows),
            got: format!("{} rows", rhs.rows),
        });
    }
    let aug = mat.hstack(rhs)?;
    let (red, pivots) = expr_rref(arena, &aug, mat.cols)?;
    if pivots.len() < mat.cols {
        return Err(MatrixError::SingularMatrix);
    }
    for r in mat.cols..mat.rows {
        for c in mat.cols..aug.cols {
            if !expr_is_zero(arena, red.data[r * aug.cols + c])? {
                return Err(MatrixError::IncompatibleSystem);
            }
        }
    }
    let rows_sol: Vec<usize> = (0..mat.cols).collect();
    let cols_sol: Vec<usize> = (mat.cols..aug.cols).collect();
    red.slice(&rows_sol, &cols_sol)
}

/// Division-free Berkowitz characteristic polynomial directly over `Expr`.
pub fn expr_charpoly(
    arena: &mut Arena,
    mat: &DenseMatrix,
    var: ExprId,
) -> Result<ExprId, MatrixError> {
    if mat.rows != mat.cols {
        return Err(MatrixError::NotSquare {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    check_commutative(arena, &mat.data)?;
    let n = mat.rows;
    let one = arena.intern_int(1)?;
    let zero = arena.intern_int(0)?;
    if n == 0 {
        return Ok(one);
    }
    let neg_last = arena.neg(mat.data[(n - 1) * n + (n - 1)])?;
    let mut v = vec![one, expand(arena, neg_last)?];

    if n >= 2 {
        for k in (0..=(n - 2)).rev() {
            let m = n - 1 - k;
            let a_kk = mat.data[k * n + k];
            let r_k: Vec<ExprId> = ((k + 1)..n).map(|j| mat.data[k * n + j]).collect();
            let mut w: Vec<ExprId> = ((k + 1)..n).map(|i| mat.data[i * n + k]).collect();

            let mut t = Vec::with_capacity(m + 2);
            t.push(one);
            let na = arena.neg(a_kk)?;
            t.push(expand(arena, na)?);

            for step in 0..m {
                let mut dot_terms = Vec::with_capacity(m);
                for j in 0..m {
                    let prod = arena.mul(r_k[j], w[j])?;
                    if !num::is_exact_zero(arena, prod) {
                        dot_terms.push(prod);
                    }
                }
                let dot = if dot_terms.is_empty() {
                    zero
                } else {
                    arena.add_many(&dot_terms)?
                };
                let nd = arena.neg(dot)?;
                t.push(expand(arena, nd)?);

                if step + 1 < m {
                    let mut next_w = Vec::with_capacity(m);
                    for i in 0..m {
                        let row_idx = k + 1 + i;
                        let mut acc_terms = Vec::with_capacity(m);
                        for (j, &wj) in w.iter().enumerate() {
                            let prod = arena.mul(mat.data[row_idx * n + (k + 1 + j)], wj)?;
                            if !num::is_exact_zero(arena, prod) {
                                acc_terms.push(prod);
                            }
                        }
                        let acc = if acc_terms.is_empty() {
                            zero
                        } else {
                            arena.add_many(&acc_terms)?
                        };
                        next_w.push(expand(arena, acc)?);
                    }
                    w = next_w;
                }
            }

            let mut v_new = vec![zero; v.len() + 1];
            for (i, slot) in v_new.iter_mut().enumerate() {
                let max_j = i.min(v.len() - 1);
                let mut acc_terms = Vec::with_capacity(max_j + 1);
                for (j, &vj) in v.iter().enumerate().take(max_j + 1) {
                    let prod = arena.mul(t[i - j], vj)?;
                    if !num::is_exact_zero(arena, prod) {
                        acc_terms.push(prod);
                    }
                }
                let acc = if acc_terms.is_empty() {
                    zero
                } else {
                    arena.add_many(&acc_terms)?
                };
                *slot = expand(arena, acc)?;
            }
            v = v_new;
        }
    }

    let mut terms = Vec::with_capacity(v.len());
    for (idx, &c) in v.iter().enumerate() {
        if num::is_exact_zero(arena, c) {
            continue;
        }
        let deg = n - idx;
        if deg == 0 {
            terms.push(c);
        } else if deg == 1 {
            terms.push(arena.mul(c, var)?);
        } else {
            let e = arena.intern_int(deg as i64)?;
            let p = arena.pow(var, e)?;
            terms.push(arena.mul(c, p)?);
        }
    }
    if terms.is_empty() {
        Ok(zero)
    } else {
        Ok(arena.add_many(&terms)?)
    }
}
