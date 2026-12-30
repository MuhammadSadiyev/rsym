//! `DomainLift`: lifts symbolic matrices with rational entries and transcendental atoms
//! (`sin(q)`, `cos(q)`, `exp(x)`, ...) into exact `IBig` or `PolyZZ` matrices with per-row
//! common denominators so Bareiss/Berkowitz run completely lock-free without expression swell.

use dashu_int::ops::Gcd;
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use rsym_core::{Arena, ExprId, ExprNode, MathConst, num};
use rsym_polys::multi::rational::split_fraction;
use rsym_polys::{MonomialOrder, PolyZZ, expr_to_poly_qq, poly_zz_to_expr};
use rustc_hash::FxHashSet;

use crate::bareiss::{bareiss_det, bareiss_jordan, bareiss_rank};
use crate::berkowitz::berkowitz_charpoly;
use crate::error::MatrixError;
use crate::ring::ExactRing;

/// Collects polynomial domain generators for `exprs` (after clearing rational fractions).
///
/// Transcendental/trig atoms (`sin(x)`, `cos(x)`, `exp(x)`, ...) are treated as algebraically
/// independent polynomial generators (identities like `sin(x)**2 + cos(x)**2 - 1 == 0` are
/// deferred to Phase 3C `trigsimp`).
///
/// Returns `None` if ANY expression contains:
/// - `Float64`, non-finite constants (`oo`, `-oo`, `zoo`, `nan`),
/// - `Const(I)` (since `I^2 = -1`, not algebraically independent),
/// - non-commutative symbols or products,
/// - non-integer exponents (e.g. `sqrt(5) = 5^(1/2)`).
pub fn collect_domain_gens(arena: &mut Arena, exprs: &[ExprId]) -> Option<Vec<ExprId>> {
    let mut split_roots = Vec::with_capacity(exprs.len() * 2);
    for &e in exprs {
        let (n, d) = split_fraction(arena, e).ok()?;
        split_roots.push(n);
        split_roots.push(d);
    }

    let mut gens = Vec::new();
    let mut seen = FxHashSet::default();
    let mut visited = FxHashSet::default();
    let mut stack = split_roots;

    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Int(_)
            | ExprNode::BigInt(_)
            | ExprNode::Rat { .. }
            | ExprNode::BigRat(_) => {}
            ExprNode::Float64(_) => return None,
            ExprNode::Const(c) => {
                if c.is_nonfinite() || c == MathConst::I {
                    return None;
                }
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::Symbol(_) => {
                if !arena.is_commutative(id) {
                    return None;
                }
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::UnaryFn { .. } | ExprNode::NaryFn { .. } => {
                if seen.insert(id) {
                    gens.push(id);
                }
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
                if !noncomm.is_empty() {
                    return None;
                }
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    let Some(e) = num::as_i64(arena, p.exp) else {
                        return None;
                    };
                    if e < 0 {
                        return None;
                    }
                    stack.push(p.base);
                }
            }
            ExprNode::Pow { base, exp } => {
                let Some(e) = num::as_i64(arena, exp) else {
                    return None;
                };
                if e < 0 {
                    return None;
                }
                stack.push(base);
            }
        }
    }
    gens.sort_by_key(|&id| arena.display_expr(id));
    Some(gens)
}

/// Rational element over `IBig` or `PolyZZ` (materialized back to `ExprId` after lock re-acquire).
#[derive(Clone, Debug)]
pub enum RingQuot {
    Int {
        num: IBig,
        den: IBig,
    },
    Poly {
        num: PolyZZ,
        den: PolyZZ,
    },
}

impl RingQuot {
    pub fn reduced_int(num: IBig, den: IBig) -> Self {
        let mut rq = RingQuot::Int { num, den };
        rq.reduce();
        rq
    }

    pub fn reduced_poly(num: PolyZZ, den: PolyZZ) -> Self {
        let mut rq = RingQuot::Poly { num, den };
        rq.reduce();
        rq
    }

    /// Reduces numerator/denominator lock-free and normalizes denominator sign (`den > 0` / `lc > 0`).
    pub fn reduce(&mut self) {
        match self {
            RingQuot::Int { num, den } => {
                if *num == IBig::ZERO {
                    *den = IBig::ONE;
                    return;
                }
                if *den < IBig::ZERO {
                    *num = -std::mem::take(num);
                    *den = -std::mem::take(den);
                }
                if *den == IBig::ONE {
                    return;
                }
                let g = ExactRing::gcd(num, den);
                if g != IBig::ONE {
                    *num = std::mem::take(num) / &g;
                    *den = std::mem::take(den) / &g;
                }
            }
            RingQuot::Poly { num, den } => {
                if num.is_zero() {
                    *den = num.one();
                    return;
                }
                if den.lc_ibig() < IBig::ZERO {
                    *num = num.neg();
                    *den = den.neg();
                }
                if den.is_one() {
                    return;
                }
                if num == den {
                    let one = num.one();
                    *num = one.clone();
                    *den = one;
                    return;
                }
                let g = num.gcd(den);
                if !g.is_one() {
                    *num = num.div_exact(&g);
                    *den = den.div_exact(&g);
                    if den.lc_ibig() < IBig::ZERO {
                        *num = num.neg();
                        *den = den.neg();
                    }
                }
            }
        }
    }

    /// Materializes an already-reduced `RingQuot` back into the `Arena`.
    pub fn into_expr(self, arena: &mut Arena, gens: &[ExprId]) -> Result<ExprId, MatrixError> {
        match self {
            RingQuot::Int { num, den } => {
                if num == IBig::ZERO {
                    return Ok(arena.intern_int(0)?);
                }
                let (mut n, mut d) = (num, den);
                if d < IBig::ZERO {
                    n = -n;
                    d = -d;
                }
                let du = UBig::try_from(d).expect("den > 0");
                if du == UBig::ONE {
                    Ok(arena.intern_big_int(n)?)
                } else {
                    Ok(arena.intern_big_rat(RBig::from_parts(n, du))?)
                }
            }
            RingQuot::Poly { num, den } => {
                if num.is_zero() {
                    return Ok(arena.intern_int(0)?);
                }
                let n_expr = poly_zz_to_expr(arena, &num, gens)?;
                if den.is_one() {
                    Ok(n_expr)
                } else {
                    let d_expr = poly_zz_to_expr(arena, &den, gens)?;
                    Ok(arena.div(n_expr, d_expr)?)
                }
            }
        }
    }
}

/// Matrix lifted into exact integer (`IBig`) or multivariate polynomial (`PolyZZ`) domain.
/// All Bareiss/Berkowitz methods execute completely lock-free on this owned structure!
#[derive(Clone, Debug)]
pub enum LiftedMatrix {
    Int {
        rows: usize,
        cols: usize,
        data: Vec<IBig>,
        row_dens: Vec<IBig>,
    },
    Poly {
        rows: usize,
        cols: usize,
        gens: Vec<ExprId>,
        order: MonomialOrder,
        data: Vec<PolyZZ>,
        row_dens: Vec<PolyZZ>,
    },
}

fn lcm_ubig(a: &UBig, b: &UBig) -> UBig {
    if a == &UBig::ZERO || b == &UBig::ZERO {
        return UBig::ZERO;
    }
    let g = a.clone().gcd(b.clone());
    (a / g) * b
}

fn lcm_poly_zz(a: &PolyZZ, b: &PolyZZ) -> PolyZZ {
    if a.is_zero() || b.is_zero() {
        return a.zero();
    }
    let g = a.gcd(b);
    a.div_exact(&g).mul(b).make_pos_lc()
}

/// Attempts to lift a dense matrix (or augmented `[A | b]`) into `LiftedMatrix` clearing
/// per-row common denominators (`M = diag(D_0, ..., D_{r-1}) * A`).
pub fn try_lift_matrix(
    arena: &mut Arena,
    rows: usize,
    cols: usize,
    data: &[ExprId],
    extra_exprs: &[ExprId],
) -> Option<LiftedMatrix> {
    let mut all = Vec::with_capacity(data.len() + extra_exprs.len());
    all.extend_from_slice(data);
    all.extend_from_slice(extra_exprs);
    let gens = collect_domain_gens(arena, &all)?;

    let order = MonomialOrder::Grevlex;
    let nvars = gens.len();

    if nvars == 0 {
        let mut pairs: Vec<(IBig, UBig)> = Vec::with_capacity(data.len());
        for &e in data {
            let (n_id, d_id) = split_fraction(arena, e).ok()?;
            let pq_n = expr_to_poly_qq(arena, n_id, &[], order).ok()?;
            let pq_d = expr_to_poly_qq(arena, d_id, &[], order).ok()?;
            if pq_d.is_zero() {
                return None;
            }
            let r_n = RBig::from_parts(pq_n.num.lc_ibig(), pq_n.den);
            let r_d = RBig::from_parts(pq_d.num.lc_ibig(), pq_d.den);
            let r = r_n / r_d;
            let (n, d) = r.into_parts();
            pairs.push((n, d));
        }

        let mut row_dens = Vec::with_capacity(rows);
        let mut lifted = Vec::with_capacity(data.len());
        for r in 0..rows {
            let mut lcm = UBig::ONE;
            for c in 0..cols {
                let d = &pairs[r * cols + c].1;
                if d != &UBig::ONE {
                    lcm = lcm_ubig(&lcm, d);
                }
            }
            for c in 0..cols {
                let (n, d) = &pairs[r * cols + c];
                if &lcm == d {
                    lifted.push(n.clone());
                } else {
                    lifted.push(n * IBig::from(&lcm / d));
                }
            }
            row_dens.push(IBig::from(lcm));
        }
        return Some(LiftedMatrix::Int {
            rows,
            cols,
            data: lifted,
            row_dens,
        });
    }

    // Multivariate `PolyZZ` domain lift.
    let one_p = PolyZZ::one(nvars, order);
    let mut pairs: Vec<(PolyZZ, PolyZZ)> = Vec::with_capacity(data.len());
    for &e in data {
        let (n_id, d_id) = split_fraction(arena, e).ok()?;
        let pq_n = expr_to_poly_qq(arena, n_id, &gens, order).ok()?;
        let pq_d = expr_to_poly_qq(arena, d_id, &gens, order).ok()?;
        if pq_d.is_zero() {
            return None;
        }
        // `(pq_n.num / pq_n.den) / (pq_d.num / pq_d.den) = (pq_n.num * pq_d.den) / (pq_d.num * pq_n.den)`
        let mut num = pq_n.num.scale_ibig(&IBig::from(pq_d.den));
        let mut den = pq_d.num.scale_ibig(&IBig::from(pq_n.den));
        if den.lc_ibig() < IBig::ZERO {
            num = num.neg();
            den = den.neg();
        }
        if !num.is_zero() {
            if !den.is_one() {
                let g = num.gcd(&den);
                if !g.is_one() {
                    num = num.div_exact(&g);
                    den = den.div_exact(&g);
                }
            }
        } else {
            den = one_p.clone();
        }
        pairs.push((num, den));
    }

    let mut row_dens = Vec::with_capacity(rows);
    let mut lifted = Vec::with_capacity(data.len());
    for r in 0..rows {
        let mut lcm = one_p.clone();
        for c in 0..cols {
            let d = &pairs[r * cols + c].1;
            if !d.is_one() {
                lcm = lcm_poly_zz(&lcm, d);
            }
        }
        for c in 0..cols {
            let (n, d) = &pairs[r * cols + c];
            if n.is_zero() {
                lifted.push(n.clone());
            } else if d.is_one() {
                lifted.push(n.mul(&lcm));
            } else {
                let scale = lcm.div_exact(d);
                lifted.push(n.mul(&scale));
            }
        }
        row_dens.push(lcm);
    }

    Some(LiftedMatrix::Poly {
        rows,
        cols,
        gens,
        order,
        data: lifted,
        row_dens,
    })
}

impl LiftedMatrix {
    pub fn gens(&self) -> &[ExprId] {
        match self {
            LiftedMatrix::Int { .. } => &[],
            LiftedMatrix::Poly { gens, .. } => gens,
        }
    }

    pub fn det(&self) -> Result<RingQuot, MatrixError> {
        match self {
            LiftedMatrix::Int {
                rows,
                cols,
                data,
                row_dens,
            } => {
                if rows != cols {
                    return Err(MatrixError::NotSquare {
                        rows: *rows,
                        cols: *cols,
                    });
                }
                let num = bareiss_det(data, *rows, &IBig::ONE);
                let mut den = IBig::ONE;
                for d in row_dens {
                    den *= d;
                }
                Ok(RingQuot::reduced_int(num, den))
            }
            LiftedMatrix::Poly {
                rows,
                cols,
                gens,
                order,
                data,
                row_dens,
            } => {
                if rows != cols {
                    return Err(MatrixError::NotSquare {
                        rows: *rows,
                        cols: *cols,
                    });
                }
                let proto = PolyZZ::one(gens.len(), *order);
                let num = bareiss_det(data, *rows, &proto);
                let mut den = proto;
                for d in row_dens {
                    if !d.is_one() {
                        den = den.mul(d);
                    }
                }
                Ok(RingQuot::reduced_poly(num, den))
            }
        }
    }

    pub fn rank(&self) -> usize {
        match self {
            LiftedMatrix::Int {
                rows, cols, data, ..
            } => bareiss_rank(data, *rows, *cols, &IBig::ONE),
            LiftedMatrix::Poly {
                rows,
                cols,
                gens,
                order,
                data,
                ..
            } => bareiss_rank(data, *rows, *cols, &PolyZZ::one(gens.len(), *order)),
        }
    }

    pub fn rref(&self) -> (usize, usize, Vec<RingQuot>, Vec<usize>) {
        match self {
            LiftedMatrix::Int {
                rows, cols, data, ..
            } => {
                let (red, det_piv, pivots) = bareiss_jordan(data, *rows, *cols, &IBig::ONE, *cols);
                let out = red
                    .into_iter()
                    .map(|v| RingQuot::reduced_int(v, det_piv.clone()))
                    .collect();
                (*rows, *cols, out, pivots)
            }
            LiftedMatrix::Poly {
                rows,
                cols,
                gens,
                order,
                data,
                ..
            } => {
                let proto = PolyZZ::one(gens.len(), *order);
                let (red, det_piv, pivots) = bareiss_jordan(data, *rows, *cols, &proto, *cols);
                let out = red
                    .into_iter()
                    .map(|v| RingQuot::reduced_poly(v, det_piv.clone()))
                    .collect();
                (*rows, *cols, out, pivots)
            }
        }
    }

    /// Computes exact inverse `A^{-1} = M^{-1} * D` (multiplying column `j` by `row_dens[j]`).
    pub fn inv(&self) -> Result<(usize, Vec<RingQuot>), MatrixError> {
        match self {
            LiftedMatrix::Int {
                rows,
                cols,
                data,
                row_dens,
            } => {
                if rows != cols {
                    return Err(MatrixError::NotSquare {
                        rows: *rows,
                        cols: *cols,
                    });
                }
                let n = *rows;
                let w = 2 * n;
                let mut aug = vec![IBig::ZERO; n * w];
                for r in 0..n {
                    for c in 0..n {
                        aug[r * w + c] = data[r * n + c].clone();
                    }
                    aug[r * w + n + r] = IBig::ONE;
                }
                let (red, det_piv, pivots) = bareiss_jordan(&aug, n, w, &IBig::ONE, n);
                if pivots.len() < n || det_piv == IBig::ZERO {
                    return Err(MatrixError::SingularMatrix);
                }
                let mut out = Vec::with_capacity(n * n);
                for r in 0..n {
                    for c in 0..n {
                        let num = &red[r * w + n + c] * &row_dens[c];
                        out.push(RingQuot::reduced_int(num, det_piv.clone()));
                    }
                }
                Ok((n, out))
            }
            LiftedMatrix::Poly {
                rows,
                cols,
                gens,
                order,
                data,
                row_dens,
            } => {
                if rows != cols {
                    return Err(MatrixError::NotSquare {
                        rows: *rows,
                        cols: *cols,
                    });
                }
                let n = *rows;
                let proto = PolyZZ::one(gens.len(), *order);
                let w = 2 * n;
                let mut aug = vec![proto.zero(); n * w];
                for r in 0..n {
                    for c in 0..n {
                        aug[r * w + c] = data[r * n + c].clone();
                    }
                    aug[r * w + n + r] = proto.clone();
                }
                let (red, det_piv, pivots) = bareiss_jordan(&aug, n, w, &proto, n);
                if pivots.len() < n || det_piv.is_zero() {
                    return Err(MatrixError::SingularMatrix);
                }
                let mut out = Vec::with_capacity(n * n);
                for r in 0..n {
                    for c in 0..n {
                        let num = if row_dens[c].is_one() {
                            red[r * w + n + c].clone()
                        } else {
                            red[r * w + n + c].mul(&row_dens[c])
                        };
                        out.push(RingQuot::reduced_poly(num, det_piv.clone()));
                    }
                }
                Ok((n, out))
            }
        }
    }

    pub fn nullspace(&self) -> Vec<Vec<RingQuot>> {
        match self {
            LiftedMatrix::Int {
                rows, cols, data, ..
            } => nullspace_generic(data, *rows, *cols, &IBig::ONE, RingQuot::reduced_int),
            LiftedMatrix::Poly {
                rows,
                cols,
                gens,
                order,
                data,
                ..
            } => {
                let proto = PolyZZ::one(gens.len(), *order);
                nullspace_generic(data, *rows, *cols, &proto, RingQuot::reduced_poly)
            }
        }
    }

    /// Solves `A * X = B` assuming `self` holds the row-cleared augmented matrix `[A | B]`
    /// with `a_cols` columns belonging to `A`.
    pub fn solve_augmented(&self, a_cols: usize) -> Result<(usize, usize, Vec<RingQuot>), MatrixError> {
        match self {
            LiftedMatrix::Int {
                rows, cols, data, ..
            } => {
                let rhs_cols = cols - a_cols;
                let (red, det_piv, pivots) = bareiss_jordan(data, *rows, *cols, &IBig::ONE, a_cols);
                if pivots.len() < a_cols || det_piv == IBig::ZERO {
                    return Err(MatrixError::SingularMatrix);
                }
                for r in a_cols..*rows {
                    for c in a_cols..*cols {
                        if red[r * cols + c] != IBig::ZERO {
                            return Err(MatrixError::IncompatibleSystem);
                        }
                    }
                }
                let mut out = Vec::with_capacity(a_cols * rhs_cols);
                for r in 0..a_cols {
                    for c in a_cols..*cols {
                        out.push(RingQuot::reduced_int(
                            red[r * cols + c].clone(),
                            det_piv.clone(),
                        ));
                    }
                }
                Ok((a_cols, rhs_cols, out))
            }
            LiftedMatrix::Poly {
                rows,
                cols,
                gens,
                order,
                data,
                ..
            } => {
                let proto = PolyZZ::one(gens.len(), *order);
                let rhs_cols = cols - a_cols;
                let (red, det_piv, pivots) = bareiss_jordan(data, *rows, *cols, &proto, a_cols);
                if pivots.len() < a_cols || det_piv.is_zero() {
                    return Err(MatrixError::SingularMatrix);
                }
                for r in a_cols..*rows {
                    for c in a_cols..*cols {
                        if !red[r * cols + c].is_zero() {
                            return Err(MatrixError::IncompatibleSystem);
                        }
                    }
                }
                let mut out = Vec::with_capacity(a_cols * rhs_cols);
                for r in 0..a_cols {
                    for c in a_cols..*cols {
                        out.push(RingQuot::reduced_poly(
                            red[r * cols + c].clone(),
                            det_piv.clone(),
                        ));
                    }
                }
                Ok((a_cols, rhs_cols, out))
            }
        }
    }

    /// Computes descending coefficients `[c_0, c_1, ..., c_n]` of `det(λI - A)` via Berkowitz.
    pub fn charpoly_coeffs(&self) -> Result<Vec<RingQuot>, MatrixError> {
        match self {
            LiftedMatrix::Int {
                rows,
                cols,
                data,
                row_dens,
            } => {
                if rows != cols {
                    return Err(MatrixError::NotSquare {
                        rows: *rows,
                        cols: *cols,
                    });
                }
                let n = *rows;
                let mut global_d = UBig::ONE;
                for d in row_dens {
                    let du = UBig::try_from(d.clone()).expect("row_den > 0");
                    global_d = lcm_ubig(&global_d, &du);
                }
                let gd = IBig::from(global_d);
                let mut scaled = Vec::with_capacity(data.len());
                for r in 0..n {
                    let fac = &gd / &row_dens[r];
                    for c in 0..n {
                        scaled.push(&data[r * n + c] * &fac);
                    }
                }
                let coeffs = berkowitz_charpoly(&scaled, n, &IBig::ONE);
                let mut pow_d = IBig::ONE;
                let mut out = Vec::with_capacity(coeffs.len());
                for c in coeffs {
                    out.push(RingQuot::reduced_int(c, pow_d.clone()));
                    pow_d *= &gd;
                }
                Ok(out)
            }
            LiftedMatrix::Poly {
                rows,
                cols,
                gens,
                order,
                data,
                row_dens,
            } => {
                if rows != cols {
                    return Err(MatrixError::NotSquare {
                        rows: *rows,
                        cols: *cols,
                    });
                }
                let n = *rows;
                let proto = PolyZZ::one(gens.len(), *order);
                let mut global_d = proto.clone();
                for d in row_dens {
                    if !d.is_one() {
                        global_d = lcm_poly_zz(&global_d, d);
                    }
                }
                let mut scaled = Vec::with_capacity(data.len());
                for r in 0..n {
                    let fac = global_d.div_exact(&row_dens[r]);
                    for c in 0..n {
                        scaled.push(data[r * n + c].mul(&fac));
                    }
                }
                let coeffs = berkowitz_charpoly(&scaled, n, &proto);
                let mut pow_d = proto;
                let mut out = Vec::with_capacity(coeffs.len());
                for c in coeffs {
                    out.push(RingQuot::reduced_poly(c, pow_d.clone()));
                    if !global_d.is_one() {
                        pow_d = pow_d.mul(&global_d);
                    }
                }
                Ok(out)
            }
        }
    }
}

fn nullspace_generic<R: ExactRing>(
    data: &[R],
    rows: usize,
    cols: usize,
    proto: &R,
    wrap: impl Fn(R, R) -> RingQuot,
) -> Vec<Vec<RingQuot>> {
    let (red, det_piv, pivots) = bareiss_jordan(data, rows, cols, proto, cols);
    let mut is_piv = vec![false; cols];
    for &p in &pivots {
        is_piv[p] = true;
    }
    let mut basis = Vec::new();
    for free in 0..cols {
        if is_piv[free] {
            continue;
        }
        let mut vec = vec![wrap(proto.zero(), proto.one()); cols];
        vec[free] = wrap(proto.one(), proto.one());
        for (r, &pcol) in pivots.iter().enumerate() {
            let v = red[r * cols + free].clone();
            if !v.is_zero() {
                vec[pcol] = wrap(v.neg(), det_piv.clone());
            }
        }
        basis.push(vec);
    }
    basis
}

/// Converts descending characteristic polynomial coefficients into canonical `ExprId`.
pub fn charpoly_coeffs_to_expr(
    arena: &mut Arena,
    coeffs: Vec<RingQuot>,
    gens: &[ExprId],
    var: ExprId,
) -> Result<ExprId, MatrixError> {
    let n = coeffs.len().saturating_sub(1);
    let mut terms = Vec::with_capacity(coeffs.len());
    for (idx, rq) in coeffs.into_iter().enumerate() {
        let c_expr = rq.into_expr(arena, gens)?;
        if num::is_exact_zero(arena, c_expr) {
            continue;
        }
        let deg = n - idx;
        if deg == 0 {
            terms.push(c_expr);
        } else if deg == 1 {
            terms.push(arena.mul(c_expr, var)?);
        } else {
            let e = arena.intern_int(deg as i64)?;
            let p = arena.pow(var, e)?;
            terms.push(arena.mul(c_expr, p)?);
        }
    }
    if terms.is_empty() {
        Ok(arena.intern_int(0)?)
    } else {
        Ok(arena.add_many(&terms)?)
    }
}
