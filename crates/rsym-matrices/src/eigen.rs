//! Exact symbolic eigenvalues & eigenvectors via Berkowitz `charpoly` + 2A/2B `factor_list`.
//!
//! Solves all linear and quadratic irreducible factors exactly (including complex `±I` and
//! quadratic radical `sqrt(d)` roots). Any irreducible factor of degree `>= 3` returns
//! `Err(MatrixError::NotImplemented)` rather than an incomplete or approximate result.

use dashu_int::ops::SquareRoot;
use dashu_int::{IBig, UBig};
use rsym_core::{Arena, AssumptionBits, ExprId, ExprNode, MathConst, num};
use rsym_polys::{expr_cancel, expr_factor_list, expand};

use crate::charpoly;
use crate::dense::DenseMatrix;
use crate::error::MatrixError;
use crate::expr_fallback::expr_is_zero;
use crate::nullspace;

/// Pulls out perfect-square integer factors and `-1 -> I` for exact integer/rational discriminants.
fn simplify_sqrt(arena: &mut Arena, disc: ExprId) -> Result<ExprId, MatrixError> {
    let one = arena.intern_int(1)?;
    let extract_int_sqrt = |arena: &mut Arena, u: UBig| -> Result<(ExprId, ExprId), MatrixError> {
        if u == UBig::ZERO {
            return Ok((arena.intern_int(0)?, one));
        }
        if u == UBig::ONE {
            return Ok((one, one));
        }
        let s = u.sqrt();
        if &s * &s == u {
            return Ok((arena.intern_big_int(IBig::from(s))?, one));
        }
        // Trial-extract small square factors `p^2` (fast for typical discriminant sizes).
        let mut out_sq = UBig::ONE;
        let mut rem = u;
        let mut p: u64 = 2;
        while p <= 10_000 {
            let p2 = UBig::from(p * p);
            if p2 > rem {
                break;
            }
            while (&rem % &p2) == UBig::ZERO {
                rem /= &p2;
                out_sq *= UBig::from(p);
            }
            p += if p == 2 { 1 } else { 2 };
        }
        let sq_id = arena.intern_big_int(IBig::from(out_sq))?;
        let rem_id = arena.intern_big_int(IBig::from(rem))?;
        Ok((sq_id, rem_id))
    };

    match *arena.node(disc) {
        ExprNode::Int(v) => {
            let neg = v < 0;
            let abs_u = UBig::from((v as i128).unsigned_abs());
            let (sq, rem) = extract_int_sqrt(arena, abs_u)?;
            let mut parts = vec![sq];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        ExprNode::BigInt(bid) => {
            let b = arena.big_int(bid).clone();
            let neg = b < IBig::ZERO;
            let abs_u = if neg {
                UBig::try_from(-b).unwrap()
            } else {
                UBig::try_from(b).unwrap()
            };
            let (sq, rem) = extract_int_sqrt(arena, abs_u)?;
            let mut parts = vec![sq];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        ExprNode::Rat { num: n, den: d } => {
            let neg = n < 0;
            let nu = UBig::from((n as i128).unsigned_abs());
            let du = UBig::from(d.get());
            // sqrt(n/d) = sqrt(n*d) / d
            let (sq, rem) = extract_int_sqrt(arena, nu * &du)?;
            let d_id = arena.intern_big_int(IBig::from(du))?;
            let coeff = arena.div(sq, d_id)?;
            let mut parts = vec![coeff];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid).clone();
            let (n, d) = r.into_parts();
            let neg = n < IBig::ZERO;
            let nu = if neg {
                UBig::try_from(-n).unwrap()
            } else {
                UBig::try_from(n).unwrap()
            };
            let (sq, rem) = extract_int_sqrt(arena, nu * &d)?;
            let d_id = arena.intern_big_int(IBig::from(d))?;
            let coeff = arena.div(sq, d_id)?;
            let mut parts = vec![coeff];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        _ => Ok(arena.sqrt(disc)?),
    }
}

/// Extracts coefficients `[c_0, c_1, ..., c_d]` of `expr` as a polynomial in `var`.
fn poly_coeffs_in_var(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Vec<ExprId>, MatrixError> {
    let ex = expand(arena, expr)?;
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let mut by_deg: std::collections::BTreeMap<usize, Vec<ExprId>> =
        std::collections::BTreeMap::new();

    let mut items = Vec::new();
    if let ExprNode::Add { coeff, terms } = *arena.node(ex) {
        if !num::is_exact_zero(arena, coeff) {
            items.push(coeff);
        }
        let slice = arena.add_terms(terms).to_vec();
        for t in slice {
            items.push(arena.mul(t.coeff, t.term)?);
        }
    } else if !num::is_exact_zero(arena, ex) {
        items.push(ex);
    }

    for item in items {
        if item == var {
            by_deg.entry(1).or_default().push(one);
            continue;
        }
        if let ExprNode::Pow { base, exp } = *arena.node(item)
            && base == var
            && let Some(e) = num::as_i64(arena, exp)
            && e >= 0
        {
            by_deg.entry(e as usize).or_default().push(one);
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
            let mut deg = 0usize;
            let mut rest = vec![coeff];
            for p in pts {
                if p.base == var {
                    let Some(e) = num::as_i64(arena, p.exp) else {
                        return Err(MatrixError::NotImplemented(
                            "non-integer eigenvalue variable exponent".into(),
                        ));
                    };
                    if e < 0 {
                        return Err(MatrixError::NotImplemented(
                            "negative eigenvalue variable exponent".into(),
                        ));
                    }
                    deg += e as usize;
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            by_deg.entry(deg).or_default().push(arena.mul_many(&rest)?);
            continue;
        }
        by_deg.entry(0).or_default().push(item);
    }

    let Some(&max_d) = by_deg.keys().next_back() else {
        return Ok(Vec::new());
    };
    let mut out = vec![zero; max_d + 1];
    for (d, ts) in by_deg {
        let s = arena.add_many(&ts)?;
        out[d] = expand(arena, s)?;
    }
    while out.last().is_some_and(|&c| num::is_exact_zero(arena, c)) {
        out.pop();
    }
    Ok(out)
}

fn clean_root(arena: &mut Arena, expr: ExprId) -> Result<ExprId, MatrixError> {
    let ex = expand(arena, expr)?;
    if let Ok(c) = expr_cancel(arena, ex) {
        return Ok(c);
    }
    Ok(ex)
}

/// Computes exact eigenvalues and algebraic multiplicities via Berkowitz + `factor_list`.
/// Returns `Err(MatrixError::NotImplemented)` if any irreducible factor has degree `>= 3`.
pub fn eigenvals(
    arena: &mut Arena,
    mat: &DenseMatrix,
) -> Result<Vec<(ExprId, u32)>, MatrixError> {
    if mat.rows != mat.cols {
        return Err(MatrixError::NotSquare {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    if mat.rows == 0 {
        return Ok(Vec::new());
    }
    let lam = arena.intern_symbol("__rsym_eig_lambda__", AssumptionBits::default_symbol())?;
    let cp = charpoly(arena, mat, lam)?;
    let (_, factors) = expr_factor_list(arena, cp)?;

    let mut roots: Vec<(ExprId, u32)> = Vec::new();
    let mut push_root = |r: ExprId, mult: u32| {
        if let Some((_, m)) = roots.iter_mut().find(|(er, _)| *er == r) {
            *m += mult;
        } else {
            roots.push((r, mult));
        }
    };

    let two = arena.intern_int(2)?;
    let four = arena.intern_int(4)?;

    for (fac, mult) in factors {
        let coeffs = poly_coeffs_in_var(arena, fac, lam)?;
        let deg = coeffs.len().saturating_sub(1);
        match deg {
            0 => {}
            1 => {
                // c1 * t + c0 = 0  =>  t = -c0 / c1
                let neg_c0 = arena.neg(coeffs[0])?;
                let q = arena.div(neg_c0, coeffs[1])?;
                push_root(clean_root(arena, q)?, mult);
            }
            2 => {
                // a * t^2 + b * t + c = 0
                let (c, b, a) = (coeffs[0], coeffs[1], coeffs[2]);
                let b2 = arena.pow(b, two)?;
                let ac4 = arena.mul_many(&[four, a, c])?;
                let disc_raw = arena.sub(b2, ac4)?;
                let disc = expand(arena, disc_raw)?;
                let two_a = arena.mul(two, a)?;
                let neg_b = arena.neg(b)?;
                if expr_is_zero(arena, disc)? {
                    let q = arena.div(neg_b, two_a)?;
                    push_root(clean_root(arena, q)?, mult * 2);
                } else {
                    let s = simplify_sqrt(arena, disc)?;
                    let n1 = arena.add(neg_b, s)?;
                    let n2 = arena.sub(neg_b, s)?;
                    let q1 = arena.div(n1, two_a)?;
                    let q2 = arena.div(n2, two_a)?;
                    let r1 = clean_root(arena, q1)?;
                    let r2 = clean_root(arena, q2)?;
                    push_root(r1, mult);
                    push_root(r2, mult);
                }
            }
            _ => {
                return Err(MatrixError::NotImplemented(format!(
                    "irreducible characteristic polynomial factor of degree {deg} (>= 3) is not supported in eigenvals()"
                )));
            }
        }
    }

    Ok(roots)
}

/// Computes exact eigenvectors `Vec<(eigenvalue, alg_mult, basis_vectors)>`.
pub fn eigenvects(
    arena: &mut Arena,
    mat: &DenseMatrix,
) -> Result<Vec<(ExprId, u32, Vec<DenseMatrix>)>, MatrixError> {
    let vals = eigenvals(arena, mat)?;
    let n = mat.rows;
    let eye = DenseMatrix::eye(arena, n)?;
    let mut out = Vec::with_capacity(vals.len());
    for (val, mult) in vals {
        let scaled = eye.scale(arena, val)?;
        let shifted = mat.sub(arena, &scaled)?;
        let basis = nullspace(arena, &shifted)?;
        out.push((val, mult, basis));
    }
    Ok(out)
}
