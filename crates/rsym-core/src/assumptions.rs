//! Three-valued logic, packed assumption bitfields, implication closure, and DAG queries.

use crate::arena::Arena;
use crate::node::{ExprId, ExprNode, MathConst, UnaryOp};
use crate::num;

/// Three-valued logic used for symbolic assumptions.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum TriBool {
    #[default]
    Unknown = 0,
    False = 1,
    True = 2,
}

impl TriBool {
    #[inline]
    pub const fn from_bool(v: bool) -> Self {
        if v { TriBool::True } else { TriBool::False }
    }

    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        match bits & 0b11 {
            1 => TriBool::False,
            2 => TriBool::True,
            _ => TriBool::Unknown,
        }
    }

    #[inline]
    pub const fn as_option(self) -> Option<bool> {
        match self {
            TriBool::Unknown => None,
            TriBool::False => Some(false),
            TriBool::True => Some(true),
        }
    }

    #[inline]
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (TriBool::False, _) | (_, TriBool::False) => TriBool::False,
            (TriBool::True, TriBool::True) => TriBool::True,
            _ => TriBool::Unknown,
        }
    }

    #[inline]
    pub const fn not(self) -> Self {
        match self {
            TriBool::True => TriBool::False,
            TriBool::False => TriBool::True,
            TriBool::Unknown => TriBool::Unknown,
        }
    }
}

/// Packed 2-bit-per-assumption bitfield attached to symbols.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct AssumptionBits(pub u64);

macro_rules! assumption_field {
    ($getter:ident, $setter:ident, $shift:expr) => {
        #[inline]
        pub const fn $getter(self) -> TriBool {
            TriBool::from_bits(self.0 >> $shift)
        }

        #[inline]
        pub const fn $setter(self, val: TriBool) -> Self {
            let mask = 0b11_u64 << $shift;
            Self((self.0 & !mask) | ((val as u64) << $shift))
        }
    };
}

macro_rules! set_if_unknown {
    ($bits:expr, $get:ident, $set:ident, $val:expr) => {
        if matches!($bits.$get(), TriBool::Unknown) {
            $bits = $bits.$set($val);
        }
    };
}

impl AssumptionBits {
    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Default assumptions for a mathematical symbol: `commutative = True`, others `Unknown`.
    #[inline]
    pub const fn default_symbol() -> Self {
        Self::empty().with_commutative(TriBool::True)
    }

    #[inline]
    pub const fn is_commutative(self) -> bool {
        !matches!(self.commutative(), TriBool::False)
    }

    /// Computes transitive implication closure so equivalent symbol assumption sets
    /// canonicalize to the same `SymId` (e.g. `positive=True` implies `real=True, finite=True`).
    pub fn with_closure(mut self) -> Self {
        for _ in 0..8 {
            let prev = self.0;

            if self.positive() == TriBool::True {
                set_if_unknown!(self, nonnegative, with_nonnegative, TriBool::True);
                set_if_unknown!(self, real, with_real, TriBool::True);
                set_if_unknown!(self, negative, with_negative, TriBool::False);
                set_if_unknown!(self, zero, with_zero, TriBool::False);
                set_if_unknown!(self, finite, with_finite, TriBool::True);
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
            }
            if self.negative() == TriBool::True {
                set_if_unknown!(self, nonnegative, with_nonnegative, TriBool::False);
                set_if_unknown!(self, real, with_real, TriBool::True);
                set_if_unknown!(self, positive, with_positive, TriBool::False);
                set_if_unknown!(self, zero, with_zero, TriBool::False);
                set_if_unknown!(self, finite, with_finite, TriBool::True);
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
            }
            if self.zero() == TriBool::True {
                set_if_unknown!(self, nonnegative, with_nonnegative, TriBool::True);
                set_if_unknown!(self, positive, with_positive, TriBool::False);
                set_if_unknown!(self, negative, with_negative, TriBool::False);
                set_if_unknown!(self, real, with_real, TriBool::True);
                set_if_unknown!(self, integer, with_integer, TriBool::True);
                set_if_unknown!(self, rational, with_rational, TriBool::True);
                set_if_unknown!(self, even, with_even, TriBool::True);
                set_if_unknown!(self, odd, with_odd, TriBool::False);
                set_if_unknown!(self, finite, with_finite, TriBool::True);
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
            }
            if self.nonnegative() == TriBool::True {
                set_if_unknown!(self, real, with_real, TriBool::True);
                set_if_unknown!(self, negative, with_negative, TriBool::False);
                set_if_unknown!(self, finite, with_finite, TriBool::True);
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
                if self.positive() == TriBool::False {
                    set_if_unknown!(self, zero, with_zero, TriBool::True);
                }
                if self.zero() == TriBool::False {
                    set_if_unknown!(self, positive, with_positive, TriBool::True);
                }
            }
            if self.nonnegative() == TriBool::False && self.real() == TriBool::True {
                set_if_unknown!(self, negative, with_negative, TriBool::True);
            }
            if self.even() == TriBool::True {
                set_if_unknown!(self, integer, with_integer, TriBool::True);
                set_if_unknown!(self, odd, with_odd, TriBool::False);
            }
            if self.odd() == TriBool::True {
                set_if_unknown!(self, integer, with_integer, TriBool::True);
                set_if_unknown!(self, even, with_even, TriBool::False);
                set_if_unknown!(self, zero, with_zero, TriBool::False);
            }
            if self.integer() == TriBool::True {
                set_if_unknown!(self, rational, with_rational, TriBool::True);
                set_if_unknown!(self, real, with_real, TriBool::True);
                set_if_unknown!(self, finite, with_finite, TriBool::True);
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
                if self.even() == TriBool::False {
                    set_if_unknown!(self, odd, with_odd, TriBool::True);
                }
                if self.odd() == TriBool::False {
                    set_if_unknown!(self, even, with_even, TriBool::True);
                }
            }
            if self.rational() == TriBool::True {
                set_if_unknown!(self, real, with_real, TriBool::True);
                set_if_unknown!(self, finite, with_finite, TriBool::True);
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
            }
            if self.real() == TriBool::True {
                set_if_unknown!(self, finite, with_finite, TriBool::True);
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
            }
            if self.finite() == TriBool::True {
                set_if_unknown!(self, infinite, with_infinite, TriBool::False);
            }
            if self.infinite() == TriBool::True {
                set_if_unknown!(self, finite, with_finite, TriBool::False);
            }

            if self.0 == prev {
                break;
            }
        }
        self
    }

    assumption_field!(commutative, with_commutative, 0);
    assumption_field!(real, with_real, 2);
    assumption_field!(positive, with_positive, 4);
    assumption_field!(nonnegative, with_nonnegative, 6);
    assumption_field!(negative, with_negative, 8);
    assumption_field!(zero, with_zero, 10);
    assumption_field!(integer, with_integer, 12);
    assumption_field!(rational, with_rational, 14);
    assumption_field!(even, with_even, 16);
    assumption_field!(odd, with_odd, 18);
    assumption_field!(finite, with_finite, 20);
    assumption_field!(infinite, with_infinite, 22);
}

impl Arena {
    pub fn is_zero(&self, id: ExprId) -> TriBool {
        if num::is_number(self, id) {
            return TriBool::from_bool(num::is_any_zero(self, id));
        }
        match *self.node(id) {
            ExprNode::Const(_) => TriBool::False,
            ExprNode::Symbol(sid) => self.symbol_data(sid).assumptions.zero(),
            _ => TriBool::Unknown,
        }
    }

    pub fn is_real(&self, id: ExprId) -> TriBool {
        if num::is_number(self, id) {
            return TriBool::True;
        }
        match *self.node(id) {
            ExprNode::Const(MathConst::Pi | MathConst::E) => TriBool::True,
            ExprNode::Const(MathConst::I | MathConst::Inf | MathConst::NegInf | MathConst::Zoo | MathConst::NaN) => {
                TriBool::False
            }
            ExprNode::Symbol(sid) => self.symbol_data(sid).assumptions.real(),
            ExprNode::Add { coeff, terms } => {
                let mut acc = self.is_real(coeff);
                for t in self.add_terms(terms) {
                    acc = acc.and(self.is_real(t.term));
                    if acc != TriBool::True {
                        return TriBool::Unknown;
                    }
                }
                acc
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                if !noncomm.is_empty() {
                    return TriBool::Unknown;
                }
                let mut acc = self.is_real(coeff);
                for p in self.pow_terms(comm) {
                    let base_r = self.is_real(p.base);
                    let exp_i = self.is_integer(p.exp);
                    let exp_r = self.is_real(p.exp);
                    let fac_r = if base_r == TriBool::True && exp_i == TriBool::True {
                        TriBool::True
                    } else if self.is_nonnegative(p.base) == TriBool::True
                        && exp_r == TriBool::True
                    {
                        TriBool::True
                    } else {
                        TriBool::Unknown
                    };
                    acc = acc.and(fac_r);
                    if acc != TriBool::True {
                        return TriBool::Unknown;
                    }
                }
                acc
            }
            ExprNode::Pow { base, exp } => {
                if self.is_real(base) == TriBool::True && self.is_integer(exp) == TriBool::True {
                    TriBool::True
                } else if self.is_nonnegative(base) == TriBool::True
                    && self.is_real(exp) == TriBool::True
                {
                    TriBool::True
                } else {
                    TriBool::Unknown
                }
            }
            ExprNode::UnaryFn { op, arg } => match op {
                UnaryOp::Abs => {
                    if self.is_finite(arg) == TriBool::True {
                        TriBool::True
                    } else {
                        TriBool::Unknown
                    }
                }
                UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Exp
                | UnaryOp::Sinh
                | UnaryOp::Cosh
                | UnaryOp::Tanh
                | UnaryOp::Atan
                | UnaryOp::Sign => self.is_real(arg),
                UnaryOp::Log => {
                    if self.is_positive(arg) == TriBool::True {
                        TriBool::True
                    } else {
                        TriBool::Unknown
                    }
                }
                _ => TriBool::Unknown,
            },
            ExprNode::NaryFn {
                op: crate::node::NaryOp::Integral,
                args,
            } => {
                let slice = self.expr_args(args);
                if slice.len() == 4 {
                    self.is_real(slice[0])
                        .and(self.is_real(slice[2]))
                        .and(self.is_real(slice[3]))
                } else {
                    TriBool::Unknown
                }
            }
            ExprNode::NaryFn { .. } => TriBool::Unknown,
            _ => TriBool::True,
        }
    }

    pub fn is_positive(&self, id: ExprId) -> TriBool {
        if num::is_number(self, id) {
            return TriBool::from_bool(num::is_positive_num(self, id));
        }
        match *self.node(id) {
            ExprNode::Const(MathConst::Pi | MathConst::E) => TriBool::True,
            ExprNode::Const(MathConst::I | MathConst::NegInf | MathConst::Zoo | MathConst::NaN) => {
                TriBool::False
            }
            ExprNode::Const(MathConst::Inf) => TriBool::True,
            ExprNode::Symbol(sid) => self.symbol_data(sid).assumptions.positive(),
            ExprNode::Add { coeff, terms } => {
                let mut has_pos = num::is_positive_num(self, coeff);
                if num::is_negative_num(self, coeff) {
                    return TriBool::Unknown;
                }
                for t in self.add_terms(terms) {
                    let tp = self.is_positive(t.term);
                    let tn = self.is_nonnegative(t.term);
                    if num::is_positive_num(self, t.coeff) {
                        if tp == TriBool::True {
                            has_pos = true;
                        } else if tn != TriBool::True {
                            return TriBool::Unknown;
                        }
                    } else if num::is_negative_num(self, t.coeff) {
                        if self.is_negative(t.term) == TriBool::True {
                            has_pos = true;
                        } else if self.is_nonnegative(t.term) == TriBool::True {
                            return TriBool::Unknown;
                        } else {
                            return TriBool::Unknown;
                        }
                    }
                }
                if has_pos {
                    TriBool::True
                } else {
                    TriBool::Unknown
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                if !noncomm.is_empty() {
                    return TriBool::Unknown;
                }
                let mut neg_count = usize::from(num::is_negative_num(self, coeff));
                for p in self.pow_terms(comm) {
                    let base_p = self.is_positive(p.base);
                    let base_n = self.is_negative(p.base);
                    if base_p == TriBool::True && self.is_real(p.exp) == TriBool::True {
                        continue;
                    }
                    if base_n == TriBool::True && self.is_integer(p.exp) == TriBool::True {
                        if let Some(k) = num::as_i64(self, p.exp) {
                            if (k & 1) != 0 {
                                neg_count += 1;
                            }
                            continue;
                        }
                    }
                    return TriBool::Unknown;
                }
                TriBool::from_bool((neg_count & 1) == 0)
            }
            ExprNode::Pow { base, exp } => {
                if self.is_positive(base) == TriBool::True && self.is_real(exp) == TriBool::True {
                    TriBool::True
                } else if self.is_negative(base) == TriBool::True
                    && let Some(k) = num::as_i64(self, exp)
                {
                    TriBool::from_bool((k & 1) == 0)
                } else {
                    TriBool::Unknown
                }
            }
            ExprNode::UnaryFn { op, arg } => match op {
                UnaryOp::Exp | UnaryOp::Cosh => {
                    if self.is_real(arg) == TriBool::True {
                        TriBool::True
                    } else {
                        TriBool::Unknown
                    }
                }
                UnaryOp::Abs => {
                    if self.is_zero(arg) == TriBool::False {
                        TriBool::True
                    } else {
                        TriBool::Unknown
                    }
                }
                UnaryOp::Log => {
                    if num::is_number(self, arg) {
                        let v = num::to_f64(self, arg);
                        TriBool::from_bool(v > 1.0)
                    } else {
                        TriBool::Unknown
                    }
                }
                _ => TriBool::Unknown,
            },
            ExprNode::NaryFn { .. } => TriBool::Unknown,
            _ => TriBool::from_bool(num::is_positive_num(self, id)),
        }
    }

    pub fn is_negative(&self, id: ExprId) -> TriBool {
        if num::is_number(self, id) {
            return TriBool::from_bool(num::is_negative_num(self, id));
        }
        match *self.node(id) {
            ExprNode::Const(MathConst::NegInf) => TriBool::True,
            ExprNode::Const(_) => TriBool::False,
            ExprNode::Symbol(sid) => self.symbol_data(sid).assumptions.negative(),
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                if !noncomm.is_empty() {
                    return TriBool::Unknown;
                }
                let mut neg_count = usize::from(num::is_negative_num(self, coeff));
                for p in self.pow_terms(comm) {
                    if self.is_positive(p.base) == TriBool::True
                        && self.is_real(p.exp) == TriBool::True
                    {
                        continue;
                    }
                    if self.is_negative(p.base) == TriBool::True
                        && let Some(k) = num::as_i64(self, p.exp)
                    {
                        if (k & 1) != 0 {
                            neg_count += 1;
                        }
                        continue;
                    }
                    return TriBool::Unknown;
                }
                TriBool::from_bool((neg_count & 1) == 1)
            }
            _ => TriBool::Unknown,
        }
    }

    pub fn is_nonnegative(&self, id: ExprId) -> TriBool {
        if num::is_number(self, id) {
            return TriBool::from_bool(!num::is_negative_num(self, id));
        }
        if self.is_positive(id) == TriBool::True || self.is_zero(id) == TriBool::True {
            return TriBool::True;
        }
        match *self.node(id) {
            ExprNode::Symbol(sid) => self.symbol_data(sid).assumptions.nonnegative(),
            ExprNode::UnaryFn { op: UnaryOp::Abs, arg } => {
                if self.is_finite(arg) == TriBool::True {
                    TriBool::True
                } else {
                    TriBool::Unknown
                }
            }
            ExprNode::Pow { base, exp } => {
                if self.is_real(base) == TriBool::True
                    && let Some(k) = num::as_i64(self, exp)
                    && (k & 1) == 0
                {
                    TriBool::True
                } else {
                    TriBool::Unknown
                }
            }
            _ => TriBool::Unknown,
        }
    }

    pub fn is_integer(&self, id: ExprId) -> TriBool {
        if num::is_exact_int(self, id) {
            return TriBool::True;
        }
        if num::is_number(self, id) {
            return TriBool::False;
        }
        match *self.node(id) {
            ExprNode::Symbol(sid) => self.symbol_data(sid).assumptions.integer(),
            ExprNode::Const(_) => TriBool::False,
            _ => TriBool::Unknown,
        }
    }

    pub fn is_finite(&self, id: ExprId) -> TriBool {
        if num::is_number(self, id) {
            return TriBool::True;
        }
        match *self.node(id) {
            ExprNode::Const(c) => TriBool::from_bool(!c.is_nonfinite()),
            ExprNode::Symbol(sid) => self.symbol_data(sid).assumptions.finite(),
            ExprNode::NaryFn {
                op: crate::node::NaryOp::RootOf,
                ..
            } => TriBool::True,
            _ => TriBool::from_bool(!self.meta(id).has_nonfinite()),
        }
    }
}
