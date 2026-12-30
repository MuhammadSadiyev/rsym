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
