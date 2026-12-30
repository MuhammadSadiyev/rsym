//! Dense univariate polynomials over $\mathbb{F}_p = \text{GF}(p)$ (`p < 2^62`).

use dashu_int::UBig;
use dashu_int::ops::BitTest;

#[inline]
pub fn mod_add(a: u64, b: u64, p: u64) -> u64 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

#[inline]
pub fn mod_sub(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { a + p - b }
}

#[inline]
pub fn mod_neg(a: u64, p: u64) -> u64 {
    if a == 0 { 0 } else { p - a }
}

/// Precomputed division-free modular multiplier context (Barrett/Lemire for `p < 2^31`).
#[derive(Copy, Clone, Debug)]
pub struct ModCtx {
    pub p: u64,
    /// For `p < 2^31`: `floor(2^64 / p)` enabling division-free reduction of products `< p^2 < 2^62`.
    pub inv_64: u64,
    pub fast_31: bool,
}

impl ModCtx {
    #[inline]
    pub const fn new(p: u64) -> Self {
        let fast_31 = p > 0 && p < (1u64 << 31);
        let inv_64 = if fast_31 {
            ((1u128 << 64) / (p as u128)) as u64
        } else {
            0
        };
        Self { p, inv_64, fast_31 }
    }

    #[inline]
    pub fn reduce_u64(self, x: u64) -> u64 {
        if self.fast_31 {
            let q = (((x as u128) * (self.inv_64 as u128)) >> 64) as u64;
            let mut r = x - q * self.p;
            if r >= self.p {
                r -= self.p;
            }
            if r >= self.p {
                r -= self.p;
            }
            r
        } else {
            x % self.p
        }
    }

    #[inline]
    pub fn mul(self, a: u64, b: u64) -> u64 {
        if self.fast_31 {
            self.reduce_u64(a * b)
        } else {
            (((a as u128) * (b as u128)) % (self.p as u128)) as u64
        }
    }
}

#[inline]
pub fn mod_mul(a: u64, b: u64, p: u64) -> u64 {
    if p < (1u64 << 31) {
        (a * b) % p
    } else {
        (((a as u128) * (b as u128)) % (p as u128)) as u64
    }
}

#[inline]
pub fn mod_pow(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut acc = 1u64 % p;
    base %= p;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = mod_mul(acc, base, p);
        }
        exp >>= 1;
        if exp > 0 {
            base = mod_mul(base, base, p);
        }
    }
    acc
}

/// Multiplicative inverse of `a` mod `p` (prime `p < 2^62`). Panics if `a % p == 0`.
pub fn mod_inv(a: u64, p: u64) -> u64 {
    let mut t: i128 = 0;
    let mut new_t: i128 = 1;
    let mut r: i128 = p as i128;
    let mut new_r: i128 = (a % p) as i128;
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    assert_eq!(r, 1, "mod_inv called with non-invertible value {a} mod {p}");
    if t < 0 {
        t += p as i128;
    }
    t as u64
}

/// Dense polynomial in $\mathbb{F}_p[x]$ with `coeffs[i]` = coefficient of $x^i$,
/// invariant: `0 <= coeffs[i] < p` and trailing zeros stripped.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct DupFp {
    pub p: u64,
    pub coeffs: Vec<u64>,
}

impl DupFp {
    #[inline]
    pub fn zero(p: u64) -> Self {
        Self {
            p,
            coeffs: Vec::new(),
        }
    }

    #[inline]
    pub fn one(p: u64) -> Self {
        Self { p, coeffs: vec![1] }
    }

    #[inline]
    pub fn x(p: u64) -> Self {
        Self {
            p,
            coeffs: vec![0, 1],
        }
    }

    pub fn from_u64(p: u64, c: u64) -> Self {
        let r = c % p;
        if r == 0 {
            Self::zero(p)
        } else {
            Self { p, coeffs: vec![r] }
        }
    }

    pub fn from_vec(p: u64, mut coeffs: Vec<u64>) -> Self {
        for c in &mut coeffs {
            if *c >= p {
                *c %= p;
            }
        }
        let mut s = Self { p, coeffs };
        s.trim();
        s
    }

    #[inline]
    pub fn trim(&mut self) {
        while self.coeffs.last() == Some(&0) {
            self.coeffs.pop();
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        self.coeffs.len() == 1 && self.coeffs[0] == 1
    }

    /// Returns degree for non-zero polynomial, or `None` for zero polynomial.
    #[inline]
    pub fn deg(&self) -> Option<usize> {
        self.coeffs.len().checked_sub(1)
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    #[inline]
    pub fn lc(&self) -> u64 {
        self.coeffs.last().copied().unwrap_or(0)
    }

    pub fn eval(&self, x: u64) -> u64 {
        let p = self.p;
        let mut acc = 0u64;
        for &c in self.coeffs.iter().rev() {
            acc = mod_add(mod_mul(acc, x, p), c, p);
        }
        acc
    }

    pub fn monic(&self) -> Self {
        if self.is_zero() {
            return self.clone();
        }
        let lc = self.lc();
        if lc == 1 {
            return self.clone();
        }
        self.scale(mod_inv(lc, self.p))
    }

    pub fn neg(&self) -> Self {
        let p = self.p;
        Self {
            p,
            coeffs: self.coeffs.iter().map(|&c| mod_neg(c, p)).collect(),
        }
    }

    pub fn scale(&self, s: u64) -> Self {
        let p = self.p;
        let s = s % p;
        if s == 0 || self.is_zero() {
            return Self::zero(p);
        }
        if s == 1 {
            return self.clone();
        }
        let mut out = Self {
            p,
            coeffs: self.coeffs.iter().map(|&c| mod_mul(c, s, p)).collect(),
        };
        out.trim();
        out
    }

    pub fn add(&self, other: &Self) -> Self {
        debug_assert_eq!(self.p, other.p);
        let p = self.p;
        let n = self.coeffs.len().max(other.coeffs.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = self.coeffs.get(i).copied().unwrap_or(0);
            let b = other.coeffs.get(i).copied().unwrap_or(0);
            out.push(mod_add(a, b, p));
        }
        let mut res = Self { p, coeffs: out };
        res.trim();
        res
    }

    pub fn sub(&self, other: &Self) -> Self {
        debug_assert_eq!(self.p, other.p);
        let p = self.p;
        let n = self.coeffs.len().max(other.coeffs.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = self.coeffs.get(i).copied().unwrap_or(0);
            let b = other.coeffs.get(i).copied().unwrap_or(0);
            out.push(mod_sub(a, b, p));
        }
        let mut res = Self { p, coeffs: out };
        res.trim();
        res
    }

    pub fn shift_left(&self, k: usize) -> Self {
        if self.is_zero() || k == 0 {
            return self.clone();
        }
        let mut out = vec![0u64; k];
        out.extend_from_slice(&self.coeffs);
        Self {
            p: self.p,
            coeffs: out,
        }
    }

    pub fn deriv(&self) -> Self {
        let p = self.p;
        if self.coeffs.len() <= 1 {
            return Self::zero(p);
        }
        let mut out = Vec::with_capacity(self.coeffs.len() - 1);
        for (i, &c) in self.coeffs.iter().enumerate().skip(1) {
            out.push(mod_mul(c, (i as u64) % p, p));
        }
        let mut res = Self { p, coeffs: out };
        res.trim();
        res
    }

    pub fn mul(&self, other: &Self) -> Self {
        debug_assert_eq!(self.p, other.p);
        let p = self.p;
        if self.is_zero() || other.is_zero() {
            return Self::zero(p);
        }
        let na = self.coeffs.len();
        let nb = other.coeffs.len();
        let p128 = p as u128;

        // Fast path for `p < 2^31`: accumulate in `u128` with ZERO inner-loop modulo!
        if p < (1u64 << 31) && na.min(nb) < 1_000_000 {
            let mut acc = vec![0u128; na + nb - 1];
            for i in 0..na {
                let ai = self.coeffs[i] as u64;
                if ai == 0 {
                    continue;
                }
                for j in 0..nb {
                    acc[i + j] += (ai * other.coeffs[j]) as u128;
                }
            }
            let mut res = Self {
                p,
                coeffs: acc.into_iter().map(|v| (v % p128) as u64).collect(),
            };
            res.trim();
            return res;
        }

        let mut acc = vec![0u128; na + nb - 1];
        let reduce_threshold: u128 = u128::MAX - (p128 - 1) * (p128 - 1);
        for i in 0..na {
            let ai = self.coeffs[i] as u128;
            if ai == 0 {
                continue;
            }
            for j in 0..nb {
                let v = acc[i + j] + ai * (other.coeffs[j] as u128);
                acc[i + j] = if v >= reduce_threshold { v % p128 } else { v };
            }
        }
        let mut res = Self {
            p,
            coeffs: acc.into_iter().map(|v| (v % p128) as u64).collect(),
        };
        res.trim();
        res
    }

    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        debug_assert_eq!(self.p, divisor.p);
        assert!(!divisor.is_zero(), "DupFp division by zero");
        let p = self.p;
        let mc = ModCtx::new(p);
        let db = divisor.coeffs.len() - 1;
        if self.coeffs.len() <= db {
            return (Self::zero(p), self.clone());
        }
        let mut rem = self.coeffs.clone();
        let inv_lc = mod_inv(divisor.coeffs[db], p);
        let q_len = rem.len() - db;
        let mut q = vec![0u64; q_len];
        for i in (0..q_len).rev() {
            let r = rem[i + db];
            if r == 0 {
                continue;
            }
            let qi = mc.mul(r, inv_lc);
            q[i] = qi;
            rem[i + db] = 0;
            for j in 0..db {
                let sub = mc.mul(qi, divisor.coeffs[j]);
                rem[i + j] = mod_sub(rem[i + j], sub, p);
            }
        }
        let mut q_poly = Self { p, coeffs: q };
        let mut r_poly = Self { p, coeffs: rem };
        q_poly.trim();
        r_poly.trim();
        (q_poly, r_poly)
    }

    pub fn rem(&self, divisor: &Self) -> Self {
        self.div_rem(divisor).1
    }

    pub fn div_exact(&self, divisor: &Self) -> Option<Self> {
        let (q, r) = self.div_rem(divisor);
        if r.is_zero() { Some(q) } else { None }
    }

    /// Monic GCD over $\mathbb{F}_p[x]$ (`gcd(0, 0) = 0`).
    pub fn gcd(&self, other: &Self) -> Self {
        debug_assert_eq!(self.p, other.p);
        let mut a = self.clone();
        let mut b = other.clone();
        while !b.is_zero() {
            let r = a.rem(&b);
            a = b;
            b = r;
        }
        a.monic()
    }

    /// Extended Euclidean algorithm returning `(g, s, t)` with `g` monic and `s*self + t*other = g`.
    pub fn xgcd(&self, other: &Self) -> (Self, Self, Self) {
        debug_assert_eq!(self.p, other.p);
        let p = self.p;
        if self.is_zero() && other.is_zero() {
            return (Self::zero(p), Self::zero(p), Self::zero(p));
        }
        let (mut old_r, mut r) = (self.clone(), other.clone());
        let (mut old_s, mut s) = (Self::one(p), Self::zero(p));
        let (mut old_t, mut t) = (Self::zero(p), Self::one(p));
        while !r.is_zero() {
            let (q, rem) = old_r.div_rem(&r);
            old_r = r;
            r = rem;
            let ns = old_s.sub(&q.mul(&s));
            old_s = s;
            s = ns;
            let nt = old_t.sub(&q.mul(&t));
            old_t = t;
            t = nt;
        }
        let inv = mod_inv(old_r.lc(), p);
        (old_r.scale(inv), old_s.scale(inv), old_t.scale(inv))
    }

    pub fn pow_mod(&self, mut exp: u64, modulus: &Self) -> Self {
        let p = self.p;
        let mut acc = Self::one(p);
        let mut base = self.rem(modulus);
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = acc.mul(&base).rem(modulus);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base).rem(modulus);
            }
        }
        acc
    }

    pub fn pow_mod_ubig(&self, exp: &UBig, modulus: &Self) -> Self {
        let p = self.p;
        let mut acc = Self::one(p);
        let mut base = self.rem(modulus);
        let bits = exp.bit_len();
        for b in 0..bits {
            if exp.bit(b) {
                acc = acc.mul(&base).rem(modulus);
            }
            if b + 1 < bits {
                base = base.mul(&base).rem(modulus);
            }
        }
        acc
    }

    pub fn is_sqf(&self) -> bool {
        if self.coeffs.len() <= 1 {
            return true;
        }
        let d = self.deriv();
        if d.is_zero() {
            return false;
        }
        self.gcd(&d).is_one()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dup_fp_xgcd_and_pow_mod() {
        let p = 1_000_000_007_u64;
        let a = DupFp::from_vec(p, vec![1, 2, 1]); // (x+1)^2
        let b = DupFp::from_vec(p, vec![p - 1, 0, 1]); // x^2 - 1
        let (g, s, t) = a.xgcd(&b);
        assert_eq!(g, DupFp::from_vec(p, vec![1, 1]));
        assert_eq!(s.mul(&a).add(&t.mul(&b)), g);

        let x = DupFp::x(p);
        let f = DupFp::from_vec(p, vec![1, 1, 1]); // x^2 + x + 1
        assert_eq!(x.pow_mod(3, &f), DupFp::one(p));
        assert_eq!(x.pow_mod_ubig(&UBig::from(3u32), &f), DupFp::one(p));
    }
}
