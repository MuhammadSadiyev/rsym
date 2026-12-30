//! Integral domain abstraction used by fraction-free Bareiss and division-free Berkowitz.

use dashu_int::ops::{BitTest, Gcd};
use dashu_int::{IBig, UBig};
use rsym_polys::PolyZZ;

/// Exact integral domain supporting guaranteed-exact division and pivot-cost heuristics.
pub trait ExactRing: Clone + Eq {
    fn zero(&self) -> Self;
    fn one(&self) -> Self;
    fn is_zero(&self) -> bool;
    fn is_one(&self) -> bool;
    fn neg(&self) -> Self;
    fn add(&self, rhs: &Self) -> Self;
    fn sub(&self, rhs: &Self) -> Self;
    fn mul(&self, rhs: &Self) -> Self;
    /// Guaranteed-exact division (`rhs` divides `self`).
    fn div_exact(&self, rhs: &Self) -> Self;
    fn gcd(&self, rhs: &Self) -> Self;
    /// Heuristic pivot cost (smaller is preferred: unit pivots first, then smallest size/degree).
    fn pivot_cost(&self) -> (usize, u32);
}

impl ExactRing for IBig {
    #[inline]
    fn zero(&self) -> Self {
        IBig::ZERO
    }

    #[inline]
    fn one(&self) -> Self {
        IBig::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self == &IBig::ZERO
    }

    #[inline]
    fn is_one(&self) -> bool {
        self == &IBig::ONE
    }

    #[inline]
    fn neg(&self) -> Self {
        -self.clone()
    }

    #[inline]
    fn add(&self, rhs: &Self) -> Self {
        self + rhs
    }

    #[inline]
    fn sub(&self, rhs: &Self) -> Self {
        self - rhs
    }

    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        self * rhs
    }

    #[inline]
    fn div_exact(&self, rhs: &Self) -> Self {
        debug_assert_ne!(rhs, &IBig::ZERO);
        self / rhs
    }

    #[inline]
    fn gcd(&self, rhs: &Self) -> Self {
        let a = if self < &IBig::ZERO {
            UBig::try_from(-self.clone()).unwrap()
        } else {
            UBig::try_from(self.clone()).unwrap()
        };
        let b = if rhs < &IBig::ZERO {
            UBig::try_from(-rhs.clone()).unwrap()
        } else {
            UBig::try_from(rhs.clone()).unwrap()
        };
        IBig::from(a.gcd(b))
    }

    #[inline]
    fn pivot_cost(&self) -> (usize, u32) {
        if self == &IBig::ONE || self == &IBig::NEG_ONE {
            (0, 0)
        } else {
            (self.bit_len(), 0)
        }
    }
}

impl ExactRing for PolyZZ {
    #[inline]
    fn zero(&self) -> Self {
        PolyZZ::zero(self.nvars, self.order)
    }

    #[inline]
    fn one(&self) -> Self {
        PolyZZ::one(self.nvars, self.order)
    }

    #[inline]
    fn is_zero(&self) -> bool {
        PolyZZ::is_zero(self)
    }

    #[inline]
    fn is_one(&self) -> bool {
        self.len() == 1 && self.monoms.is_zero_monom(0, self.nvars, self.order) && self.lc_ibig() == IBig::ONE
    }

    #[inline]
    fn neg(&self) -> Self {
        PolyZZ::neg(self)
    }

    #[inline]
    fn add(&self, rhs: &Self) -> Self {
        PolyZZ::add(self, rhs)
    }

    #[inline]
    fn sub(&self, rhs: &Self) -> Self {
        PolyZZ::sub(self, rhs)
    }

    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        PolyZZ::mul(self, rhs)
    }

    #[inline]
    fn div_exact(&self, rhs: &Self) -> Self {
        self.try_div_exact(rhs)
            .expect("domain division must not fail")
            .expect("Bareiss division is mathematically exact")
    }

    #[inline]
    fn gcd(&self, rhs: &Self) -> Self {
        PolyZZ::gcd(self, rhs)
    }

    #[inline]
    fn pivot_cost(&self) -> (usize, u32) {
        (self.len(), self.total_degree())
    }
}
