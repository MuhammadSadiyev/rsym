use std::num::{NonZeroU32, NonZeroU64};

use crate::error::ArenaError;

/// Compact 4-byte handle into [`Arena`](crate::Arena).
///
/// Uses `NonZeroU32` so `Option<ExprId>` is also 4 bytes.
/// Internal ordering (`Ord`) is strictly by handle ID (`O(1)`), NOT `default_sort_key`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct ExprId(NonZeroU32);

impl ExprId {
    #[inline]
    pub(crate) fn try_from_index(index: usize) -> Result<Self, ArenaError> {
        let next = index.checked_add(1).ok_or(ArenaError::PoolOverflow)?;
        let raw = u32::try_from(next).map_err(|_| ArenaError::PoolOverflow)?;
        // Safety: next >= 1 and fits in u32.
        Ok(Self(unsafe { NonZeroU32::new_unchecked(raw) }))
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0.get()
    }

    #[inline]
    pub const fn index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct SymId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct BigIntId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct BigRatId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct FuncId(pub u32);

/// Contiguous slice range into one of the `Arena` flat pools.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn range(self) -> std::ops::Range<usize> {
        let s = self.start as usize;
        s..(s + self.len as usize)
    }
}

/// Element of `Arena::add_terms`: represents `coeff * term`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct AddTerm {
    pub term: ExprId,
    pub coeff: ExprId,
}

/// Element of `Arena::pow_terms`: represents `base ** exp`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct PowTerm {
    pub base: ExprId,
    pub exp: ExprId,
}

/// Built-in mathematical constants.
///
/// Note: Complex numbers have NO dedicated `ExprNode::Complex` variant;
/// `I` is the single canonical imaginary unit so e.g. `3 + 4*I` is an `Add`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MathConst {
    Pi,
    E,
    I,
    Inf,
    NegInf,
    Zoo,
    NaN,
}

impl MathConst {
    #[inline]
    pub const fn is_nonfinite(self) -> bool {
        matches!(self, MathConst::Inf | MathConst::NegInf | MathConst::Zoo | MathConst::NaN)
    }

    #[inline]
    pub const fn sympy_name(self) -> &'static str {
        match self {
            MathConst::Pi => "pi",
            MathConst::E => "E",
            MathConst::I => "I",
            MathConst::Inf => "oo",
            MathConst::NegInf => "-oo",
            MathConst::Zoo => "zoo",
            MathConst::NaN => "nan",
        }
    }
}

/// Statically dispatched unary functions (zero `dyn Function` overhead).
///
/// Note: `sqrt(x)` is intentionally NOT a `UnaryOp` — it always desugars to
/// `Pow(x, Rational(1, 2))` so `sqrt(x) * sqrt(x) == x` and `sqrt(x) == x**(1/2)`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum UnaryOp {
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Abs,
    Sinh,
    Cosh,
    Tanh,
    Asin,
    Acos,
    Atan,
    Sign,
}

/// Statically dispatched N-ary functions (zero `dyn Function` overhead).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum NaryOp {
    Atan2,
    Min,
    Max,
    Derivative,
    Order,
    AccumBounds,
    RootOf,
    Integral,
    Subs,
    User(FuncId),
}

/// Canonical 24-byte hash-consed expression node.
///
/// There is intentionally NO `Complex { re, im }` variant: all complex values
/// are represented canonically through `Const(MathConst::I)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ExprNode {
    Int(i64),
    Rat { num: i64, den: NonZeroU64 },
    BigInt(BigIntId),
    BigRat(BigRatId),
    Float64(u64),
    Const(MathConst),
    Symbol(SymId),
    Add { coeff: ExprId, terms: Span },
    Mul { coeff: ExprId, comm: Span, noncomm: Span },
    Pow { base: ExprId, exp: ExprId },
    UnaryFn { op: UnaryOp, arg: ExprId },
    NaryFn { op: NaryOp, args: Span },
}

pub const FLAG_COMMUTATIVE: u32 = 1 << 0;
pub const FLAG_NUMBER: u32 = 1 << 1;
pub const FLAG_ATOM: u32 = 1 << 2;
pub const FLAG_HAS_FLOAT: u32 = 1 << 3;
pub const FLAG_HAS_NONFINITE: u32 = 1 << 4;

/// Parallel SoA metadata for each node in [`Arena`](crate::Arena).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExprMeta {
    pub hash: u64,
    pub flags: u32,
    pub ops: u32,
}

impl ExprMeta {
    #[inline]
    pub const fn new(hash: u64, flags: u32, ops: u32) -> Self {
        Self { hash, flags, ops }
    }

    #[inline]
    pub const fn is_commutative(self) -> bool {
        (self.flags & FLAG_COMMUTATIVE) != 0
    }

    #[inline]
    pub const fn is_number(self) -> bool {
        (self.flags & FLAG_NUMBER) != 0
    }

    #[inline]
    pub const fn is_atom(self) -> bool {
        (self.flags & FLAG_ATOM) != 0
    }

    #[inline]
    pub const fn has_float(self) -> bool {
        (self.flags & FLAG_HAS_FLOAT) != 0
    }

    #[inline]
    pub const fn has_nonfinite(self) -> bool {
        (self.flags & FLAG_HAS_NONFINITE) != 0
    }
}

// Compile-time memory layout locks per ADR-001.
const _: () = assert!(std::mem::size_of::<ExprId>() == 4);
const _: () = assert!(std::mem::size_of::<Option<ExprId>>() == 4);
const _: () = assert!(std::mem::size_of::<Span>() == 8);
const _: () = assert!(std::mem::size_of::<AddTerm>() == 8);
const _: () = assert!(std::mem::size_of::<PowTerm>() == 8);
const _: () = assert!(std::mem::size_of::<ExprNode>() == 24);
const _: () = assert!(std::mem::size_of::<ExprMeta>() == 16);
