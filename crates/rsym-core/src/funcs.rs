//! Statically dispatched elementary functions with SymPy 1.14 special values and symmetries.
//!
//! `sqrt(x)` is NOT a `UnaryOp`: [`Arena::sqrt`] strictly returns `Pow(x, Rational(1, 2))`
//! so `sqrt(x) * sqrt(x) == x` and `sqrt(x) == x**(1/2)` always hold canonically.

use rustc_hash::FxHashSet;

use crate::arena::Arena;
use crate::assumptions::TriBool;
use crate::error::ArenaError;
use crate::node::{ExprId, ExprNode, MathConst, NaryOp, UnaryOp};
use crate::num;

/// Deterministic check matching SymPy's `could_extract_minus_sign`.
fn could_extract_minus_sign(arena: &Arena, id: ExprId) -> bool {
    if num::is_number(arena, id) {
        return num::is_negative_num(arena, id);
    }
    match *arena.node(id) {
        ExprNode::Const(MathConst::NegInf) => true,
        ExprNode::Mul { coeff, .. } => num::is_negative_num(arena, coeff),
        ExprNode::Add { coeff, terms } => {
            if num::is_positive_num(arena, coeff) {
                return false;
            }
            let slice = arena.add_terms(terms);
            let mut neg_count = usize::from(num::is_negative_num(arena, coeff));
            for t in slice {
                if num::is_positive_num(arena, t.coeff) {
                    return false;
                }
                if num::is_negative_num(arena, t.coeff) {
                    neg_count += 1;
                }
            }
            neg_count > 0
        }
        _ => false,
    }
}

/// If `id` is a rational multiple `q * pi` (with `q` exact small `Int` or `Rat`), returns `(num, den)`.
fn as_rational_multiple_of_pi(arena: &Arena, id: ExprId) -> Option<(i64, u64)> {
    match *arena.node(id) {
        ExprNode::Const(MathConst::Pi) => Some((1, 1)),
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() && comm.len == 1 => {
            let p = arena.pow_terms(comm)[0];
            if !matches!(arena.node(p.base), ExprNode::Const(MathConst::Pi))
                || !num::is_exact_one(arena, p.exp)
            {
                return None;
            }
            if let Some(n) = num::as_i64(arena, coeff) {
                Some((n, 1))
            } else {
                num::as_small_rat(arena, coeff)
            }
        }
        _ => None,
    }
}

/// If `id` is `q * I * pi` (with `q` exact small `Int` or `Rat`), returns `(num, den)`.
fn as_rational_multiple_of_i_pi(arena: &Arena, id: ExprId) -> Option<(i64, u64)> {
    let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(id)
    else {
        return None;
    };
    if !noncomm.is_empty() || comm.len != 2 {
        return None;
    }
    let slice = arena.pow_terms(comm);
    let (a, b) = (slice[0], slice[1]);
    if !num::is_exact_one(arena, a.exp) || !num::is_exact_one(arena, b.exp) {
        return None;
    }
    let is_i_pi = matches!(
        (arena.node(a.base), arena.node(b.base)),
        (
            ExprNode::Const(MathConst::I),
            ExprNode::Const(MathConst::Pi)
        ) | (
            ExprNode::Const(MathConst::Pi),
            ExprNode::Const(MathConst::I)
        )
    );
    if !is_i_pi {
        return None;
    }
    if let Some(n) = num::as_i64(arena, coeff) {
        Some((n, 1))
    } else {
        num::as_small_rat(arena, coeff)
    }
}

impl Arena {
    /// Square root desugared strictly to `Pow(x, Rational(1, 2))` (never a `UnaryOp`).
    #[inline]
    pub fn sqrt(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        let half = self.intern_rat(1, 2)?;
        self.pow(arg, half)
    }

    pub fn sin(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Sin, arg)
    }
    pub fn cos(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Cos, arg)
    }
    pub fn tan(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Tan, arg)
    }
    pub fn exp(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Exp, arg)
    }
    pub fn log(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Log, arg)
    }
    pub fn abs(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Abs, arg)
    }
    pub fn sinh(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Sinh, arg)
    }
    pub fn cosh(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Cosh, arg)
    }
    pub fn tanh(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Tanh, arg)
    }
    pub fn asin(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Asin, arg)
    }
    pub fn acos(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Acos, arg)
    }
    pub fn atan(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Atan, arg)
    }
    pub fn sign(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        self.unary_fn(UnaryOp::Sign, arg)
    }
    /// Cotangent desugared canonically to `cos(arg) / sin(arg)`.
    pub fn cot(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        let c = self.cos(arg)?;
        let s = self.sin(arg)?;
        self.div(c, s)
    }

    pub fn unary_fn(&mut self, op: UnaryOp, arg: ExprId) -> Result<ExprId, ArenaError> {
        if matches!(self.node(arg), ExprNode::Const(MathConst::NaN)) {
            return self.intern_const(MathConst::NaN);
        }

        match op {
            UnaryOp::Sin => self.eval_sin(arg),
            UnaryOp::Cos => self.eval_cos(arg),
            UnaryOp::Tan => self.eval_tan(arg),
            UnaryOp::Exp => self.eval_exp(arg),
            UnaryOp::Log => self.eval_log(arg),
            UnaryOp::Abs => self.eval_abs(arg),
            UnaryOp::Sinh => self.eval_sinh(arg),
            UnaryOp::Cosh => self.eval_cosh(arg),
            UnaryOp::Tanh => self.eval_tanh(arg),
            UnaryOp::Asin => self.eval_asin(arg),
            UnaryOp::Acos => self.eval_acos(arg),
            UnaryOp::Atan => self.eval_atan(arg),
            UnaryOp::Sign => self.eval_sign(arg),
        }
    }

    fn eval_sin(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return Ok(arg);
        }
        if num::is_float(self, arg) {
            let v = num::to_f64(self, arg);
            return self.intern_float64(v.sin());
        }
        if let Some((n, d)) = as_rational_multiple_of_pi(self, arg) {
            let rem = (n as i128).rem_euclid(2 * d as i128);
            if d == 1 {
                return self.intern_int(0);
            }
            if d == 2 {
                return self.intern_int(if rem == 1 { 1 } else { -1 });
            }
            if d == 6 {
                return match rem {
                    1 | 5 => self.intern_rat(1, 2),
                    7 | 11 => self.intern_rat(-1, 2),
                    _ => unreachable!(),
                };
            }
            if d == 4 {
                let two = self.intern_int(2)?;
                let s2 = self.sqrt(two)?;
                let half = self.intern_rat(if matches!(rem, 1 | 3) { 1 } else { -1 }, 2)?;
                return self.mul(half, s2);
            }
            if d == 3 {
                let three = self.intern_int(3)?;
                let s3 = self.sqrt(three)?;
                let half = self.intern_rat(if matches!(rem, 1 | 2) { 1 } else { -1 }, 2)?;
                return self.mul(half, s3);
            }
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            let inner = self.sin(neg_arg)?;
            return self.neg(inner);
        }
        self.intern_unary_fn_raw(UnaryOp::Sin, arg)
    }

    fn eval_cos(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return self.intern_int(1);
        }
        if num::is_float(self, arg) {
            let v = num::to_f64(self, arg);
            return self.intern_float64(v.cos());
        }
        if let Some((n, d)) = as_rational_multiple_of_pi(self, arg) {
            let rem = (n as i128).rem_euclid(2 * d as i128);
            if d == 1 {
                return self.intern_int(if rem == 0 { 1 } else { -1 });
            }
            if d == 2 {
                return self.intern_int(0);
            }
            if d == 3 {
                return self.intern_rat(if matches!(rem, 1 | 5) { 1 } else { -1 }, 2);
            }
            if d == 4 {
                let two = self.intern_int(2)?;
                let s2 = self.sqrt(two)?;
                let half = self.intern_rat(if matches!(rem, 1 | 7) { 1 } else { -1 }, 2)?;
                return self.mul(half, s2);
            }
            if d == 6 {
                let three = self.intern_int(3)?;
                let s3 = self.sqrt(three)?;
                let half = self.intern_rat(if matches!(rem, 1 | 11) { 1 } else { -1 }, 2)?;
                return self.mul(half, s3);
            }
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            return self.cos(neg_arg);
        }
        self.intern_unary_fn_raw(UnaryOp::Cos, arg)
    }

    fn eval_tan(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return Ok(arg);
        }
        if num::is_float(self, arg) {
            let v = num::to_f64(self, arg);
            return self.intern_float64(v.tan());
        }
        if let Some((n, d)) = as_rational_multiple_of_pi(self, arg) {
            let rem = (n as i128).rem_euclid(d as i128);
            if d == 1 {
                return self.intern_int(0);
            }
            if d == 2 {
                return self.intern_const(MathConst::Zoo);
            }
            if d == 4 {
                return self.intern_int(if rem == 1 { 1 } else { -1 });
            }
            if d == 3 {
                let three = self.intern_int(3)?;
                let s3 = self.sqrt(three)?;
                return if rem == 1 { Ok(s3) } else { self.neg(s3) };
            }
            if d == 6 {
                let three = self.intern_int(3)?;
                let s3 = self.sqrt(three)?;
                let third = self.intern_rat(if rem == 1 { 1 } else { -1 }, 3)?;
                return self.mul(third, s3);
            }
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            let inner = self.tan(neg_arg)?;
            return self.neg(inner);
        }
        self.intern_unary_fn_raw(UnaryOp::Tan, arg)
    }

    fn eval_exp(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return self.intern_int(1);
        }
        if num::is_float(self, arg) {
            let v = num::to_f64(self, arg);
            return self.intern_float64(v.exp());
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::Inf) => return Ok(arg),
            ExprNode::Const(MathConst::NegInf) => return self.intern_int(0),
            ExprNode::Const(MathConst::Zoo) => return self.intern_const(MathConst::NaN),
            ExprNode::UnaryFn {
                op: UnaryOp::Log,
                arg: inner,
            } => return Ok(inner),
            _ => {}
        }
        if let Some((n, d)) = as_rational_multiple_of_i_pi(self, arg) {
            let rem = (n as i128).rem_euclid(2 * d as i128);
            if d == 1 {
                return self.intern_int(if rem == 0 { 1 } else { -1 });
            }
            if d == 2 {
                let i_unit = self.intern_const(MathConst::I)?;
                return if rem == 1 {
                    Ok(i_unit)
                } else {
                    self.neg(i_unit)
                };
            }
        }
        self.intern_unary_fn_raw(UnaryOp::Exp, arg)
    }

    fn eval_log(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_one(self, arg) {
            return self.intern_int(0);
        }
        if num::is_any_zero(self, arg) {
            return self.intern_const(MathConst::Zoo);
        }
        if num::is_exact_neg_one(self, arg) {
            let i_unit = self.intern_const(MathConst::I)?;
            let pi = self.intern_const(MathConst::Pi)?;
            return self.mul(i_unit, pi);
        }
        if num::is_float(self, arg) {
            let v = num::to_f64(self, arg);
            if v > 0.0 {
                return self.intern_float64(v.ln());
            }
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::E) => return self.intern_int(1),
            ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo) => {
                return self.intern_const(MathConst::Inf);
            }
            ExprNode::UnaryFn {
                op: UnaryOp::Exp,
                arg: inner,
            } if self.is_real(inner) == TriBool::True => {
                return Ok(inner);
            }
            _ => {}
        }
        self.intern_unary_fn_raw(UnaryOp::Log, arg)
    }

    fn eval_abs(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_number(self, arg) {
            return if num::is_negative_num(self, arg) {
                num::num_neg(self, arg)
            } else {
                Ok(arg)
            };
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::I) => return self.intern_int(1),
            ExprNode::Const(MathConst::Pi | MathConst::E) => return Ok(arg),
            ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo) => {
                return self.intern_const(MathConst::Inf);
            }
            ExprNode::UnaryFn { op: UnaryOp::Abs, .. } => return Ok(arg),
            _ => {}
        }
        if self.is_nonnegative(arg) == TriBool::True {
            return Ok(arg);
        }
        if self.is_negative(arg) == TriBool::True {
            return self.neg(arg);
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *self.node(arg)
            && !num::is_exact_one(self, coeff)
            && noncomm.is_empty()
        {
            let abs_c = if num::is_negative_num(self, coeff) {
                num::num_neg(self, coeff)?
            } else {
                coeff
            };
            let one = self.intern_int(1)?;
            let pow_mark = self.scratch_pow.len();
            let args_mark = self.scratch_args.len();
            let c_start = comm.start as usize;
            let c_end = c_start + comm.len as usize;
            for i in c_start..c_end {
                let p = self.pow_terms[i];
                self.scratch_pow.push(p);
            }
            let rest = if self.scratch_pow.len() - pow_mark == 1 {
                let p = self.scratch_pow[pow_mark];
                self.scratch_pow.truncate(pow_mark);
                if num::is_exact_one(self, p.exp) {
                    p.base
                } else {
                    self.intern_pow_raw(p.base, p.exp)?
                }
            } else {
                self.intern_mul_from_scratch(one, pow_mark, args_mark)?
            };
            let abs_rest = self.intern_unary_fn_raw(UnaryOp::Abs, rest)?;
            return self.mul(abs_c, abs_rest);
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            return self.intern_unary_fn_raw(UnaryOp::Abs, neg_arg);
        }
        self.intern_unary_fn_raw(UnaryOp::Abs, arg)
    }

    fn eval_sinh(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return Ok(arg);
        }
        if num::is_float(self, arg) {
            return self.intern_float64(num::to_f64(self, arg).sinh());
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::Inf | MathConst::NegInf) => return Ok(arg),
            ExprNode::Const(MathConst::Zoo) => return self.intern_const(MathConst::NaN),
            _ => {}
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            let inner = self.sinh(neg_arg)?;
            return self.neg(inner);
        }
        self.intern_unary_fn_raw(UnaryOp::Sinh, arg)
    }

    fn eval_cosh(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return self.intern_int(1);
        }
        if num::is_float(self, arg) {
            return self.intern_float64(num::to_f64(self, arg).cosh());
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::Inf | MathConst::NegInf) => {
                return self.intern_const(MathConst::Inf);
            }
            ExprNode::Const(MathConst::Zoo) => return self.intern_const(MathConst::NaN),
            _ => {}
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            return self.cosh(neg_arg);
        }
        self.intern_unary_fn_raw(UnaryOp::Cosh, arg)
    }

    fn eval_tanh(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return Ok(arg);
        }
        if num::is_float(self, arg) {
            return self.intern_float64(num::to_f64(self, arg).tanh());
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::Inf) => return self.intern_int(1),
            ExprNode::Const(MathConst::NegInf) => return self.intern_int(-1),
            ExprNode::Const(MathConst::Zoo) => return self.intern_const(MathConst::NaN),
            _ => {}
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            let inner = self.tanh(neg_arg)?;
            return self.neg(inner);
        }
        self.intern_unary_fn_raw(UnaryOp::Tanh, arg)
    }

    /// Matches canonical positive exact special values (`1/2`, `sqrt(2)/2 = 2**(-1/2)`,
    /// `sqrt(3)/2`, `sqrt(3)`, `sqrt(3)/3 = 3**(-1/2)`).
    fn match_pos_special_val(&self, arg: ExprId) -> Option<&'static str> {
        if num::as_small_rat(self, arg) == Some((1, 2)) {
            return Some("1/2");
        }
        match *self.node(arg) {
            ExprNode::Pow { base, exp } => {
                let b = num::as_i64(self, base)?;
                let e = num::as_small_rat(self, exp)?;
                match (b, e) {
                    (2, (-1, 2)) => Some("sqrt2/2"),
                    (3, (1, 2)) => Some("sqrt3"),
                    (3, (-1, 2)) => Some("sqrt3/3"),
                    _ => None,
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } if noncomm.is_empty() && comm.len == 1 => {
                let p = self.pow_terms(comm)[0];
                let b = num::as_i64(self, p.base)?;
                let e = num::as_small_rat(self, p.exp)?;
                let c = num::as_small_rat(self, coeff)?;
                match (c, b, e) {
                    ((1, 2), 2, (1, 2)) => Some("sqrt2/2"),
                    ((1, 2), 3, (1, 2)) => Some("sqrt3/2"),
                    ((1, 3), 3, (1, 2)) => Some("sqrt3/3"),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_asin(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return Ok(arg);
        }
        if num::is_exact_one(self, arg) {
            let half = self.intern_rat(1, 2)?;
            let pi = self.intern_const(MathConst::Pi)?;
            return self.mul(half, pi);
        }
        if num::is_exact_neg_one(self, arg) {
            let neg_half = self.intern_rat(-1, 2)?;
            let pi = self.intern_const(MathConst::Pi)?;
            return self.mul(neg_half, pi);
        }
        if let Some(tag) = self.match_pos_special_val(arg) {
            let pi = self.intern_const(MathConst::Pi)?;
            let d = match tag {
                "1/2" => 6,
                "sqrt2/2" => 4,
                "sqrt3/2" => 3,
                _ => 0,
            };
            if d != 0 {
                let q = self.intern_rat(1, d)?;
                return self.mul(q, pi);
            }
        }
        if num::is_float(self, arg) {
            let v = num::to_f64(self, arg);
            if (-1.0..=1.0).contains(&v) {
                return self.intern_float64(v.asin());
            }
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            let inner = self.asin(neg_arg)?;
            return self.neg(inner);
        }
        self.intern_unary_fn_raw(UnaryOp::Asin, arg)
    }

    fn eval_acos(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            let half = self.intern_rat(1, 2)?;
            let pi = self.intern_const(MathConst::Pi)?;
            return self.mul(half, pi);
        }
        if num::is_exact_one(self, arg) {
            return self.intern_int(0);
        }
        if num::is_exact_neg_one(self, arg) {
            return self.intern_const(MathConst::Pi);
        }
        if let Some(tag) = self.match_pos_special_val(arg) {
            let pi = self.intern_const(MathConst::Pi)?;
            let d = match tag {
                "1/2" => 3,
                "sqrt2/2" => 4,
                "sqrt3/2" => 6,
                _ => 0,
            };
            if d != 0 {
                let q = self.intern_rat(1, d)?;
                return self.mul(q, pi);
            }
        }
        if could_extract_minus_sign(self, arg) {
            let pos_arg = self.neg(arg)?;
            if let Some(tag) = self.match_pos_special_val(pos_arg) {
                let pi = self.intern_const(MathConst::Pi)?;
                let q = match tag {
                    "1/2" => Some((2, 3)),
                    "sqrt2/2" => Some((3, 4)),
                    "sqrt3/2" => Some((5, 6)),
                    _ => None,
                };
                if let Some((n, d)) = q {
                    let frac = self.intern_rat(n, d)?;
                    return self.mul(frac, pi);
                }
            }
        }
        if num::is_float(self, arg) {
            let v = num::to_f64(self, arg);
            if (-1.0..=1.0).contains(&v) {
                return self.intern_float64(v.acos());
            }
        }
        self.intern_unary_fn_raw(UnaryOp::Acos, arg)
    }

    fn eval_atan(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_exact_zero(self, arg) {
            return Ok(arg);
        }
        if num::is_exact_one(self, arg) {
            let q = self.intern_rat(1, 4)?;
            let pi = self.intern_const(MathConst::Pi)?;
            return self.mul(q, pi);
        }
        if num::is_exact_neg_one(self, arg) {
            let q = self.intern_rat(-1, 4)?;
            let pi = self.intern_const(MathConst::Pi)?;
            return self.mul(q, pi);
        }
        if let Some(tag) = self.match_pos_special_val(arg) {
            let pi = self.intern_const(MathConst::Pi)?;
            let d = match tag {
                "sqrt3" => 3,
                "sqrt3/3" => 6,
                _ => 0,
            };
            if d != 0 {
                let q = self.intern_rat(1, d)?;
                return self.mul(q, pi);
            }
        }
        if num::is_float(self, arg) {
            return self.intern_float64(num::to_f64(self, arg).atan());
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::Inf) => {
                let half = self.intern_rat(1, 2)?;
                let pi = self.intern_const(MathConst::Pi)?;
                return self.mul(half, pi);
            }
            ExprNode::Const(MathConst::NegInf) => {
                let neg_half = self.intern_rat(-1, 2)?;
                let pi = self.intern_const(MathConst::Pi)?;
                return self.mul(neg_half, pi);
            }
            _ => {}
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            let inner = self.atan(neg_arg)?;
            return self.neg(inner);
        }
        self.intern_unary_fn_raw(UnaryOp::Atan, arg)
    }

    pub fn atan2(&mut self, y: ExprId, x: ExprId) -> Result<ExprId, ArenaError> {
        if matches!(self.node(y), ExprNode::Const(MathConst::NaN))
            || matches!(self.node(x), ExprNode::Const(MathConst::NaN))
        {
            return self.intern_const(MathConst::NaN);
        }
        if num::is_any_zero(self, y) && num::is_any_zero(self, x) {
            return self.intern_const(MathConst::NaN);
        }
        if num::is_any_zero(self, y) {
            if self.is_positive(x) == TriBool::True {
                return self.intern_int(0);
            }
            if self.is_negative(x) == TriBool::True {
                return self.intern_const(MathConst::Pi);
            }
        }
        if num::is_any_zero(self, x) {
            if self.is_positive(y) == TriBool::True {
                let half = self.intern_rat(1, 2)?;
                let pi = self.intern_const(MathConst::Pi)?;
                return self.mul(half, pi);
            }
            if self.is_negative(y) == TriBool::True {
                let neg_half = self.intern_rat(-1, 2)?;
                let pi = self.intern_const(MathConst::Pi)?;
                return self.mul(neg_half, pi);
            }
        }
        if num::is_float(self, y) && num::is_float(self, x) {
            return self.intern_float64(num::to_f64(self, y).atan2(num::to_f64(self, x)));
        }
        let mark = self.scratch_args.len();
        self.scratch_args.push(y);
        self.scratch_args.push(x);
        self.intern_nary_fn_from_scratch(NaryOp::Atan2, mark)
    }

    pub fn min_many(&mut self, args: &[ExprId]) -> Result<ExprId, ArenaError> {
        self.minmax_many(NaryOp::Min, args)
    }

    pub fn max_many(&mut self, args: &[ExprId]) -> Result<ExprId, ArenaError> {
        self.minmax_many(NaryOp::Max, args)
    }

    fn minmax_many(&mut self, op: NaryOp, args: &[ExprId]) -> Result<ExprId, ArenaError> {
        if args.is_empty() {
            return Err(ArenaError::InvalidArgument(
                "Min/Max requires at least one argument".into(),
            ));
        }
        let is_min = matches!(op, NaryOp::Min);
        let mut flat: Vec<ExprId> = Vec::with_capacity(args.len());
        let mut stack: Vec<ExprId> = args.iter().rev().copied().collect();
        while let Some(a) = stack.pop() {
            if matches!(self.node(a), ExprNode::Const(MathConst::NaN)) {
                return self.intern_const(MathConst::NaN);
            }
            if let ExprNode::NaryFn { op: inner_op, args: span } = *self.node(a)
                && inner_op == op
            {
                let start = span.start as usize;
                let end = start + span.len as usize;
                for i in (start..end).rev() {
                    stack.push(self.expr_args[i]);
                }
            } else {
                flat.push(a);
            }
        }

        let mut best_num: Option<(ExprId, f64)> = None;
        let mut rest: Vec<ExprId> = Vec::new();
        let mut seen: FxHashSet<ExprId> = FxHashSet::default();
        for a in flat {
            if num::is_number(self, a)
                || matches!(self.node(a), ExprNode::Const(MathConst::Inf | MathConst::NegInf))
            {
                let v = num::to_f64(self, a);
                best_num = match best_num {
                    None => Some((a, v)),
                    Some((_, bv)) => {
                        let take = if is_min { v < bv } else { v > bv };
                        if take { Some((a, v)) } else { best_num }
                    }
                };
            } else if seen.insert(a) {
                rest.push(a);
            }
        }
        if let Some((num_id, _)) = best_num {
            if is_min && matches!(self.node(num_id), ExprNode::Const(MathConst::NegInf)) {
                return Ok(num_id);
            }
            if !is_min && matches!(self.node(num_id), ExprNode::Const(MathConst::Inf)) {
                return Ok(num_id);
            }
            if !(is_min && matches!(self.node(num_id), ExprNode::Const(MathConst::Inf))
                || !is_min && matches!(self.node(num_id), ExprNode::Const(MathConst::NegInf)))
                || rest.is_empty()
            {
                rest.push(num_id);
            }
        }
        if rest.len() == 1 {
            return Ok(rest[0]);
        }
        rest.sort_unstable();
        let mark = self.scratch_args.len();
        self.scratch_args.extend_from_slice(&rest);
        self.intern_nary_fn_from_scratch(op, mark)
    }

    /// Constructs a canonical unevaluated `Derivative(expr, v1, v2, ...)` node,
    /// flattening nested `Derivative(Derivative(f, x), x)` -> `Derivative(f, x, x)`.
    pub fn derivative(&mut self, expr: ExprId, vars: &[ExprId]) -> Result<ExprId, ArenaError> {
        if vars.is_empty() {
            return Err(ArenaError::InvalidArgument(
                "Derivative requires at least one variable".into(),
            ));
        }
        for &v in vars {
            if !matches!(self.node(v), ExprNode::Symbol(_)) {
                return Err(ArenaError::InvalidArgument(
                    "Derivative variable must be a Symbol".into(),
                ));
            }
        }
        let mark = self.scratch_args.len();
        if let ExprNode::NaryFn {
            op: NaryOp::Derivative,
            args,
        } = *self.node(expr)
        {
            let start = args.start as usize;
            let end = start + args.len as usize;
            self.scratch_args.extend_from_slice(&self.expr_args[start..end]);
        } else {
            self.scratch_args.push(expr);
        }
        self.scratch_args.extend_from_slice(vars);
        self.intern_nary_fn_from_scratch(NaryOp::Derivative, mark)
    }

    /// Constructs canonical unevaluated substitution node `Subs(expr, var, point)`.
    pub fn subs_node(
        &mut self,
        expr: ExprId,
        var: ExprId,
        point: ExprId,
    ) -> Result<ExprId, ArenaError> {
        if !matches!(self.node(var), ExprNode::Symbol(_)) {
            return Err(ArenaError::InvalidArgument(
                "Subs variable must be a Symbol".into(),
            ));
        }
        let mark = self.scratch_args.len();
        self.scratch_args.push(expr);
        self.scratch_args.push(var);
        self.scratch_args.push(point);
        self.intern_nary_fn_from_scratch(NaryOp::Subs, mark)
    }

    fn eval_sign(&mut self, arg: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_number(self, arg) {
            if num::is_any_zero(self, arg) {
                return self.intern_int(0);
            }
            return self.intern_int(if num::is_negative_num(self, arg) { -1 } else { 1 });
        }
        match *self.node(arg) {
            ExprNode::Const(MathConst::Inf) => return self.intern_int(1),
            ExprNode::Const(MathConst::NegInf) => return self.intern_int(-1),
            ExprNode::Const(MathConst::Pi | MathConst::E) => return self.intern_int(1),
            ExprNode::Const(MathConst::NaN) => return self.intern_const(MathConst::NaN),
            ExprNode::Const(MathConst::Zoo) => return self.intern_const(MathConst::NaN),
            _ => {}
        }
        if self.is_positive(arg) == TriBool::True {
            return self.intern_int(1);
        }
        if self.is_negative(arg) == TriBool::True {
            return self.intern_int(-1);
        }
        if self.is_zero(arg) == TriBool::True {
            return self.intern_int(0);
        }
        if could_extract_minus_sign(self, arg) {
            let neg_arg = self.neg(arg)?;
            let inner = self.sign(neg_arg)?;
            return self.neg(inner);
        }
        self.intern_unary_fn_raw(UnaryOp::Sign, arg)
    }

    /// Constructs a SymPy-compatible Big-O term:
    /// - `var_point = None` -> `O(expr)` (centered at 0)
    /// - `var_point = Some((var, point))` -> `O(expr, (var, point))`
    pub fn order(
        &mut self,
        expr: ExprId,
        var_point: Option<(ExprId, ExprId)>,
    ) -> Result<ExprId, ArenaError> {
        let mark = self.scratch_args.len();
        self.scratch_args.push(expr);
        if let Some((var, point)) = var_point
            && !num::is_exact_zero(self, point)
        {
            self.scratch_args.push(var);
            self.scratch_args.push(point);
        }
        self.intern_nary_fn_from_scratch(NaryOp::Order, mark)
    }

    /// Returns `true` if `id` is an `Order(...)` node or a product containing one.
    pub fn is_order_term(&self, id: ExprId) -> bool {
        match *self.node(id) {
            ExprNode::NaryFn {
                op: NaryOp::Order, ..
            } => true,
            ExprNode::Mul { comm, .. } => self
                .pow_terms(comm)
                .iter()
                .any(|p| matches!(self.node(p.base), ExprNode::NaryFn { op: NaryOp::Order, .. })),
            _ => false,
        }
    }

    /// Removes top-level `O(...)` terms from an expression (matching SymPy `Expr.removeO()`).
    pub fn remove_o(&mut self, id: ExprId) -> Result<ExprId, ArenaError> {
        if self.is_order_term(id) {
            return self.intern_int(0);
        }
        if let ExprNode::Add { coeff, terms } = *self.node(id) {
            let slice = self.add_terms(terms).to_vec();
            if slice.iter().any(|t| self.is_order_term(t.term)) {
                let mut keep = Vec::with_capacity(slice.len() + 1);
                if !num::is_exact_zero(self, coeff) {
                    keep.push(coeff);
                }
                for t in slice {
                    if !self.is_order_term(t.term) {
                        keep.push(self.mul(t.coeff, t.term)?);
                    }
                }
                return if keep.is_empty() {
                    self.intern_int(0)
                } else {
                    self.add_many(&keep)
                };
            }
        }
        Ok(id)
    }

    /// Constructs `AccumBounds(lo, hi)` (collapsing to `lo` when `lo == hi`).
    pub fn accum_bounds(&mut self, lo: ExprId, hi: ExprId) -> Result<ExprId, ArenaError> {
        if lo == hi {
            return Ok(lo);
        }
        let mark = self.scratch_args.len();
        self.scratch_args.push(lo);
        self.scratch_args.push(hi);
        self.intern_nary_fn_from_scratch(NaryOp::AccumBounds, mark)
    }

    /// Constructs canonical indexed polynomial root `CRootOf(poly, index)` with bound variable `var`.
    pub fn root_of(&mut self, poly: ExprId, var: ExprId, index: u32) -> Result<ExprId, ArenaError> {
        if !matches!(self.node(var), ExprNode::Symbol(_)) {
            return Err(ArenaError::InvalidArgument(
                "CRootOf bound variable must be a Symbol".into(),
            ));
        }
        let idx_id = self.intern_int(index as i64)?;
        let mark = self.scratch_args.len();
        self.scratch_args.push(poly);
        self.scratch_args.push(var);
        self.scratch_args.push(idx_id);
        self.intern_nary_fn_from_scratch(NaryOp::RootOf, mark)
    }

    /// Constructs an unevaluated `Integral(expr, var)` or `Integral(expr, (var, lo, hi))`.
    pub fn integral(
        &mut self,
        expr: ExprId,
        var: ExprId,
        limits: Option<(ExprId, ExprId)>,
    ) -> Result<ExprId, ArenaError> {
        if !matches!(self.node(var), ExprNode::Symbol(_)) {
            return Err(ArenaError::InvalidArgument(
                "Integral variable must be a Symbol".into(),
            ));
        }
        let mark = self.scratch_args.len();
        self.scratch_args.push(expr);
        self.scratch_args.push(var);
        if let Some((lo, hi)) = limits {
            self.scratch_args.push(lo);
            self.scratch_args.push(hi);
        }
        self.intern_nary_fn_from_scratch(NaryOp::Integral, mark)
    }
}
