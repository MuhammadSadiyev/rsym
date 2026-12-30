//! Dense univariate polynomials over $\mathbb{Z}$ (`DupZZ`) and $\mathbb{Q}$ (`DupQQ`).

use dashu_int::ops::{BitTest, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;

use crate::dup::fp::DupFp;
use crate::error::PolyError;

#[inline]
pub fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub fn gcd_ubig(mut a: UBig, mut b: UBig) -> UBig {
    while b != UBig::ZERO {
        let r = a % &b;
        a = b;
        b = r;
    }
    a
}

#[inline]
pub fn ibig_mod_u64(x: &IBig, p: u64) -> u64 {
    let p_ib = IBig::from(p);
    let r = x % p_ib;
    let v = i64::try_from(&r).expect("remainder fits in i64 for p < 2^62");
    if v < 0 {
        (v as i128 + p as i128) as u64
    } else {
        v as u64
    }
}

/// Centered symmetric residue of `x` modulo `m`, strictly in `(-m/2, m/2]`.
pub fn sym_mod(x: &IBig, m: &UBig) -> IBig {
    let m_i = IBig::from(m.clone());
    let half = m >> 1;
    let mut r = x % &m_i;
    if r < IBig::ZERO {
        r += &m_i;
    }
    if r > IBig::from(half) {
        r -= m_i;
    }
    r
}

/// Non-negative canonical residue of `x` modulo `m`, in `[0, m)`.
pub fn pos_mod(x: &IBig, m: &UBig) -> IBig {
    let m_i = IBig::from(m.clone());
    let mut r = x % &m_i;
    if r < IBig::ZERO {
        r += m_i;
    }
    r
}

/// Extended Euclidean modular inverse of `a` mod `m` (`0 < m`).
pub fn mod_inv_ubig(a: &IBig, m: &UBig) -> Option<UBig> {
    let m_i = IBig::from(m.clone());
    let mut t = IBig::ZERO;
    let mut new_t = IBig::ONE;
    let mut r = m_i.clone();
    let mut new_r = pos_mod(a, m);
    while new_r != IBig::ZERO {
        let q = &r / &new_r;
        let nt = &t - &q * &new_t;
        t = new_t;
        new_t = nt;
        let nr = &r - &q * &new_r;
        r = new_r;
        new_r = nr;
    }
    if r != IBig::ONE {
        return None;
    }
    if t < IBig::ZERO {
        t += m_i;
    }
    Some(t.unsigned_abs())
}

/// Integer square root ceiling: smallest `s` with `s^2 >= n`.
pub fn ubig_isqrt_ceil(n: &UBig) -> UBig {
    if n <= &UBig::ONE {
        return n.clone();
    }
    let mut x = UBig::ONE << n.bit_len().div_ceil(2);
    loop {
        let next = (&x + n / &x) >> 1;
        if next >= x {
            break;
        }
        x = next;
    }
    if &x * &x < *n {
        x + UBig::ONE
    } else {
        x
    }
}

/// Dense univariate polynomial over $\mathbb{Z}$, `coeffs[i]` = coeff of $x^i$, trailing zeros stripped.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct DupZZ {
    pub coeffs: Vec<IBig>,
}

impl DupZZ {
    #[inline]
    pub fn zero() -> Self {
        Self { coeffs: Vec::new() }
    }

    #[inline]
    pub fn one() -> Self {
        Self {
            coeffs: vec![IBig::ONE],
        }
    }

    #[inline]
    pub fn x() -> Self {
        Self {
            coeffs: vec![IBig::ZERO, IBig::ONE],
        }
    }

    pub fn from_i64(c: i64) -> Self {
        if c == 0 {
            Self::zero()
        } else {
            Self {
                coeffs: vec![IBig::from(c)],
            }
        }
    }

    pub fn from_ibig(c: IBig) -> Self {
        if c == IBig::ZERO {
            Self::zero()
        } else {
            Self { coeffs: vec![c] }
        }
    }

    pub fn from_i64_slice(slice: &[i64]) -> Self {
        let mut s = Self {
            coeffs: slice.iter().map(|&c| IBig::from(c)).collect(),
        };
        s.trim();
        s
    }

    pub fn from_ibig_vec(coeffs: Vec<IBig>) -> Self {
        let mut s = Self { coeffs };
        s.trim();
        s
    }

    pub fn from_mod_sym(coeffs: &[IBig], m: &UBig) -> Self {
        Self::from_ibig_vec(coeffs.iter().map(|c| sym_mod(c, m)).collect())
    }

    #[inline]
    pub fn trim(&mut self) {
        while self.coeffs.last() == Some(&IBig::ZERO) {
            self.coeffs.pop();
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        self.coeffs.len() == 1 && self.coeffs[0] == IBig::ONE
    }

    #[inline]
    pub fn deg(&self) -> Option<usize> {
        self.coeffs.len().checked_sub(1)
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    #[inline]
    pub fn lc(&self) -> IBig {
        self.coeffs.last().cloned().unwrap_or(IBig::ZERO)
    }

    #[inline]
    pub fn trailing_zeros(&self) -> usize {
        self.coeffs.iter().take_while(|&c| c == &IBig::ZERO).count()
    }

    pub fn content(&self) -> UBig {
        if self.is_zero() {
            return UBig::ZERO;
        }
        let mut g = self.coeffs[0].clone().unsigned_abs();
        for c in &self.coeffs[1..] {
            if g == UBig::ONE {
                return UBig::ONE;
            }
            if c != &IBig::ZERO {
                g = gcd_ubig(g, c.clone().unsigned_abs());
            }
        }
        g
    }

    /// Returns `(signed_content, primitive_part)` with strictly positive LC on `primitive_part`.
    pub fn primitive_part(&self) -> (IBig, Self) {
        if self.is_zero() {
            return (IBig::ZERO, Self::zero());
        }
        let mut c = IBig::from(self.content());
        if self.lc() < IBig::ZERO {
            c = -c;
        }
        if c == IBig::ONE {
            return (c, self.clone());
        }
        let coeffs = self.coeffs.iter().map(|v| v / &c).collect();
        (c, Self { coeffs })
    }

    pub fn make_pos_lc(&self) -> Self {
        if self.is_zero() || self.lc() > IBig::ZERO {
            self.clone()
        } else {
            self.neg()
        }
    }

    pub fn neg(&self) -> Self {
        Self {
            coeffs: self.coeffs.iter().map(|c| -c).collect(),
        }
    }

    pub fn scale(&self, s: &IBig) -> Self {
        if self.is_zero() || s == &IBig::ZERO {
            return Self::zero();
        }
        if s == &IBig::ONE {
            return self.clone();
        }
        Self {
            coeffs: self.coeffs.iter().map(|c| c * s).collect(),
        }
    }

    pub fn div_exact_scalar(&self, s: &IBig) -> Self {
        if self.is_zero() || s == &IBig::ONE {
            return self.clone();
        }
        Self {
            coeffs: self.coeffs.iter().map(|c| c / s).collect(),
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        let n = self.coeffs.len().max(other.coeffs.len());
        let zero = IBig::ZERO;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = self.coeffs.get(i).unwrap_or(&zero);
            let b = other.coeffs.get(i).unwrap_or(&zero);
            out.push(a + b);
        }
        Self::from_ibig_vec(out)
    }

    pub fn sub(&self, other: &Self) -> Self {
        let n = self.coeffs.len().max(other.coeffs.len());
        let zero = IBig::ZERO;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = self.coeffs.get(i).unwrap_or(&zero);
            let b = other.coeffs.get(i).unwrap_or(&zero);
            out.push(a - b);
        }
        Self::from_ibig_vec(out)
    }

    pub fn shift_left(&self, k: usize) -> Self {
        if self.is_zero() || k == 0 {
            return self.clone();
        }
        let mut out = vec![IBig::ZERO; k];
        out.extend(self.coeffs.iter().cloned());
        Self { coeffs: out }
    }

    pub fn shift_right(&self, k: usize) -> Self {
        if k >= self.coeffs.len() {
            Self::zero()
        } else {
            Self {
                coeffs: self.coeffs[k..].to_vec(),
            }
        }
    }

    pub fn deriv(&self) -> Self {
        if self.coeffs.len() <= 1 {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.coeffs.len() - 1);
        for (i, c) in self.coeffs.iter().enumerate().skip(1) {
            out.push(c * IBig::from(i));
        }
        Self::from_ibig_vec(out)
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let na = self.coeffs.len();
        let nb = other.coeffs.len();

        // Fast i64 slice + i128 accumulator path (common in GCD / factor workloads).
        if let (Some(as_), Some(bs_)) = (self.try_as_i64_vec(), other.try_as_i64_vec())
            && let Some(prod) = mul_i64_slices(&as_, &bs_)
        {
            return Self::from_ibig_vec(prod.into_iter().map(IBig::from).collect());
        }

        let mut acc = vec![IBig::ZERO; na + nb - 1];
        for i in 0..na {
            if self.coeffs[i] == IBig::ZERO {
                continue;
            }
            for j in 0..nb {
                if other.coeffs[j] != IBig::ZERO {
                    acc[i + j] += &self.coeffs[i] * &other.coeffs[j];
                }
            }
        }
        Self::from_ibig_vec(acc)
    }

    fn try_as_i64_vec(&self) -> Option<Vec<i64>> {
        let mut out = Vec::with_capacity(self.coeffs.len());
        for c in &self.coeffs {
            out.push(i64::try_from(c).ok()?);
        }
        Some(out)
    }

    pub fn mul_mod(&self, other: &Self, m: &UBig) -> Self {
        let mut p = self.mul(other);
        for c in &mut p.coeffs {
            *c = pos_mod(c, m);
        }
        p.trim();
        p
    }

    pub fn pow(&self, mut exp: u32) -> Self {
        if exp == 0 {
            return Self::one();
        }
        let mut acc = Self::one();
        let mut base = self.clone();
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = acc.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }

    pub fn eval_ibig(&self, x: &IBig) -> IBig {
        let mut acc = IBig::ZERO;
        for c in self.coeffs.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }

    pub fn max_norm(&self) -> UBig {
        let mut best = UBig::ZERO;
        for c in &self.coeffs {
            let a = c.clone().unsigned_abs();
            if a > best {
                best = a;
            }
        }
        best
    }

    pub fn l2_norm_ceil(&self) -> UBig {
        let mut sum = UBig::ZERO;
        for c in &self.coeffs {
            let a = c.clone().unsigned_abs();
            sum += &a * &a;
        }
        ubig_isqrt_ceil(&sum)
    }

    pub fn reduce_mod_p(&self, p: u64) -> DupFp {
        DupFp::from_vec(p, self.coeffs.iter().map(|c| ibig_mod_u64(c, p)).collect())
    }

    /// Pseudo-division over $\mathbb{Z}$: computes `(q, r)` with `lc(g)^(deg(f)-deg(g)+1) * f = q*g + r`.
    pub fn pseudo_div_rem(&self, g: &Self) -> (Self, Self) {
        assert!(!g.is_zero(), "DupZZ pseudo_div_rem by zero");
        let dg = g.degree();
        if self.is_zero() || self.degree() < dg {
            return (Self::zero(), self.clone());
        }
        let df = self.degree();
        let lc_g = g.lc();
        let mut rem = self.coeffs.clone();
        let mut q = vec![IBig::ZERO; df - dg + 1];
        for i in (0..=df - dg).rev() {
            let r_top = rem[i + dg].clone();
            for item in &mut q[i + 1..] {
                *item *= &lc_g;
            }
            for item in &mut rem[..i + dg] {
                *item *= &lc_g;
            }
            q[i] = r_top.clone();
            rem[i + dg] = IBig::ZERO;
            if r_top != IBig::ZERO {
                for j in 0..dg {
                    rem[i + j] -= &r_top * &g.coeffs[j];
                }
            }
        }
        (Self::from_ibig_vec(q), Self::from_ibig_vec(rem))
    }

    /// Fail-fast exact division over $\mathbb{Z}$ with O(1) LC & trailing-term filters.
    pub fn try_div_exact(&self, g: &Self) -> Option<Self> {
        if g.is_zero() {
            return None;
        }
        if self.is_zero() {
            return Some(Self::zero());
        }
        let df = self.degree();
        let dg = g.degree();
        if df < dg {
            return None;
        }
        let lc_g = &g.coeffs[dg];
        if &self.coeffs[df] % lc_g != IBig::ZERO {
            return None;
        }
        // O(1) trailing non-zero term divisibility filter!
        let tz_f = self.trailing_zeros();
        let tz_g = g.trailing_zeros();
        if tz_f < tz_g {
            return None;
        }
        if tz_f == tz_g && &self.coeffs[tz_f] % &g.coeffs[tz_g] != IBig::ZERO {
            return None;
        }
        if dg == 0 {
            return if self.coeffs.iter().all(|c| c % lc_g == IBig::ZERO) {
                Some(self.div_exact_scalar(lc_g))
            } else {
                None
            };
        }

        // Fast i64/i128 exact division path (zero IBig churn on common ZZ polynomials).
        if let (Some(fc), Some(gc)) = (self.try_as_i64_vec(), g.try_as_i64_vec())
            && let Some(q_opt) = try_div_exact_i64(&fc, &gc)
        {
            return q_opt.map(|q| Self::from_ibig_vec(q.into_iter().map(IBig::from).collect()));
        }

        let mut rem = self.coeffs.clone();
        let q_len = df - dg + 1;
        let mut q = vec![IBig::ZERO; q_len];
        for i in (0..q_len).rev() {
            let r_top = rem[i + dg].clone();
            if r_top == IBig::ZERO {
                continue;
            }
            if &r_top % lc_g != IBig::ZERO {
                return None;
            }
            let qi = &r_top / lc_g;
            rem[i + dg] = IBig::ZERO;
            for j in 0..dg {
                rem[i + j] -= &qi * &g.coeffs[j];
            }
            q[i] = qi;
        }
        if rem.iter().all(|c| c == &IBig::ZERO) {
            Some(Self::from_ibig_vec(q))
        } else {
            None
        }
    }

    /// Monic polynomial division modulo `m` (requires `lc(g) == 1 (mod m)`).
    /// Reduces ONLY the pivot inside the loop and normalizes the remainder once at the end.
    pub fn div_rem_monic_mod(&self, g: &Self, m: &UBig) -> (Self, Self) {
        let dg = g.degree();
        let mut rem: Vec<IBig> = self.coeffs.clone();
        while rem.last() == Some(&IBig::ZERO) {
            rem.pop();
        }
        if rem.len() <= dg {
            for c in &mut rem {
                *c = pos_mod(c, m);
            }
            return (Self::zero(), Self::from_ibig_vec(rem));
        }
        let q_len = rem.len() - dg;
        let mut q = vec![IBig::ZERO; q_len];
        for i in (0..q_len).rev() {
            let qi = pos_mod(&rem[i + dg], m);
            rem[i + dg] = IBig::ZERO;
            if qi == IBig::ZERO {
                continue;
            }
            for j in 0..dg {
                if g.coeffs[j] != IBig::ZERO {
                    rem[i + j] -= &qi * &g.coeffs[j];
                }
            }
            q[i] = qi;
        }
        for c in &mut rem[..dg] {
            *c = pos_mod(c, m);
        }
        (Self::from_ibig_vec(q), Self::from_ibig_vec(rem))
    }

    pub fn rem_monic_mod(&self, g: &Self, m: &UBig) -> Self {
        self.div_rem_monic_mod(g, m).1
    }

    /// Computes `self mod m` with all coefficients in `[0, m)`.
    pub fn pos_mod(&self, m: &UBig) -> Self {
        Self::from_ibig_vec(self.coeffs.iter().map(|c| pos_mod(c, m)).collect())
    }

    /// Computes `self mod m` with all coefficients in `(-m/2, m/2]`.
    pub fn sym_mod(&self, m: &UBig) -> Self {
        Self::from_ibig_vec(self.coeffs.iter().map(|c| sym_mod(c, m)).collect())
    }
}

fn try_div_exact_i64(f: &[i64], g: &[i64]) -> Option<Option<Vec<i128>>> {
    let df = f.len() - 1;
    let dg = g.len() - 1;
    let lc_g = g[dg] as i128;
    let mut rem: Vec<i128> = f.iter().map(|&c| c as i128).collect();
    let q_len = df - dg + 1;
    let mut q = vec![0i128; q_len];
    for i in (0..q_len).rev() {
        let r_top = rem[i + dg];
        if r_top == 0 {
            continue;
        }
        if r_top % lc_g != 0 {
            return Some(None);
        }
        let qi = r_top / lc_g;
        rem[i + dg] = 0;
        for j in 0..dg {
            let prod = qi.checked_mul(g[j] as i128)?;
            rem[i + j] = rem[i + j].checked_sub(prod)?;
        }
        q[i] = qi;
    }
    if rem.iter().all(|&c| c == 0) {
        Some(Some(q))
    } else {
        Some(None)
    }
}

fn mul_i64_slices(a: &[i64], b: &[i64]) -> Option<Vec<i128>> {
    let na = a.len();
    let nb = b.len();
    let mut acc = vec![0i128; na + nb - 1];
    for i in 0..na {
        let ai = a[i] as i128;
        if ai == 0 {
            continue;
        }
        for j in 0..nb {
            let prod = ai * (b[j] as i128);
            acc[i + j] = acc[i + j].checked_add(prod)?;
        }
    }
    Some(acc)
}

/// Canonical dense univariate polynomial over $\mathbb{Q}$: `num / den` (`den >= 1`, `gcd(content(num), den) = 1`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DupQQ {
    pub num: DupZZ,
    pub den: UBig,
}

impl DupQQ {
    pub fn zero() -> Self {
        Self {
            num: DupZZ::zero(),
            den: UBig::ONE,
        }
    }

    pub fn one() -> Self {
        Self {
            num: DupZZ::one(),
            den: UBig::ONE,
        }
    }

    pub fn from_zz(num: DupZZ) -> Self {
        Self {
            num,
            den: UBig::ONE,
        }
    }

    pub fn from_parts(num: DupZZ, den: UBig) -> Result<Self, PolyError> {
        if den == UBig::ZERO {
            return Err(PolyError::DivisionByZero);
        }
        Ok(Self { num, den }.normalize())
    }

    pub fn normalize(self) -> Self {
        if self.num.is_zero() {
            return Self::zero();
        }
        if self.den == UBig::ONE {
            return self;
        }
        let g = gcd_ubig(self.num.content(), self.den.clone());
        if g == UBig::ONE {
            return self;
        }
        let gi = IBig::from(g.clone());
        Self {
            num: self.num.div_exact_scalar(&gi),
            den: self.den / g,
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.num.degree()
    }

    pub fn neg(&self) -> Self {
        Self {
            num: self.num.neg(),
            den: self.den.clone(),
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        if self.den == other.den {
            return Self {
                num: self.num.add(&other.num),
                den: self.den.clone(),
            }
            .normalize();
        }
        let g = gcd_ubig(self.den.clone(), other.den.clone());
        let s1 = IBig::from(&other.den / &g);
        let s2 = IBig::from(&self.den / &g);
        Self {
            num: self.num.scale(&s1).add(&other.num.scale(&s2)),
            den: (&self.den / &g) * &other.den,
        }
        .normalize()
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        Self {
            num: self.num.mul(&other.num),
            den: &self.den * &other.den,
        }
        .normalize()
    }

    /// Monic GCD over $\mathbb{Q}[x]$ matching SymPy (`gcd(0, 0) = 0`, nonzero gcd has LC = 1).
    pub fn gcd(&self, other: &Self) -> Self {
        if self.is_zero() && other.is_zero() {
            return Self::zero();
        }
        let g_zz = self.num.gcd(&other.num);
        if g_zz.is_zero() {
            return Self::zero();
        }
        let (_, prim) = g_zz.primitive_part();
        let lc_abs = prim.lc().unsigned_abs();
        Self {
            num: prim,
            den: lc_abs,
        }
        .normalize()
    }

    /// Square-free decomposition over $\mathbb{Q}[x]$: `(rat_coeff, [(prim_zz_pos_lc, mult)])`.
    pub fn sqf_list(&self) -> (RBig, Vec<(DupZZ, u32)>) {
        let (c_zz, parts) = self.num.sqf_list();
        (RBig::from_parts(c_zz, self.den.clone()), parts)
    }

    /// Complete irreducible factorization over $\mathbb{Q}[x]$: `(rat_coeff, [(prim_zz_pos_lc, mult)])`.
    pub fn factor_list(&self) -> Result<(RBig, Vec<(DupZZ, u32)>), PolyError> {
        let (c_zz, parts) = self.num.factor_list()?;
        Ok((RBig::from_parts(c_zz, self.den.clone()), parts))
    }

    /// Exact Euclidean division over $\mathbb{Q}[x]$ returning `(quotient, remainder)`.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), PolyError> {
        if divisor.is_zero() {
            return Err(PolyError::DivisionByZero);
        }
        if self.is_zero() || self.degree() < divisor.degree() {
            return Ok((Self::zero(), self.clone()));
        }
        let df = self.degree();
        let dg = divisor.degree();
        let mut rem: Vec<RBig> = (0..self.num.coeffs.len())
            .map(|i| RBig::from_parts(self.num.coeffs[i].clone(), self.den.clone()))
            .collect();
        let lc_g = RBig::from_parts(divisor.num.coeffs[dg].clone(), divisor.den.clone());
        let g_r: Vec<RBig> = (0..divisor.num.coeffs.len())
            .map(|i| RBig::from_parts(divisor.num.coeffs[i].clone(), divisor.den.clone()))
            .collect();
        let q_len = df - dg + 1;
        let mut q = vec![RBig::ZERO; q_len];
        for i in (0..q_len).rev() {
            let r_top = rem[i + dg].clone();
            if r_top == RBig::ZERO {
                continue;
            }
            let qi = &r_top / &lc_g;
            rem[i + dg] = RBig::ZERO;
            for j in 0..dg {
                if g_r[j] != RBig::ZERO {
                    rem[i + j] -= &qi * &g_r[j];
                }
            }
            q[i] = qi;
        }
        Ok((dup_qq_from_rbig_vec(q), dup_qq_from_rbig_vec(rem)))
    }

    /// Extended Euclidean algorithm over $\mathbb{Q}[x]$: returns `(g, s, t)` with `g` monic
    /// and `s * self + t * other == g`.
    pub fn xgcd(&self, other: &Self) -> (Self, Self, Self) {
        if self.is_zero() && other.is_zero() {
            return (Self::zero(), Self::zero(), Self::zero());
        }
        let (mut old_r, mut r) = (self.clone(), other.clone());
        let (mut old_s, mut s) = (Self::one(), Self::zero());
        let (mut old_t, mut t) = (Self::zero(), Self::one());
        while !r.is_zero() {
            let (q, rem) = old_r.div_rem(&r).expect("r != 0");
            old_r = r;
            r = rem;
            let ns = old_s.sub(&q.mul(&s));
            old_s = s;
            s = ns;
            let nt = old_t.sub(&q.mul(&t));
            old_t = t;
            t = nt;
        }
        let lc = RBig::from_parts(old_r.num.lc(), old_r.den.clone());
        let inv = RBig::ONE / lc;
        let scale_q = |p: Self| p.mul(&Self::from_rbig(inv.clone()));
        (scale_q(old_r), scale_q(old_s), scale_q(old_t))
    }

    pub fn from_rbig(r: RBig) -> Self {
        let (n, d) = r.into_parts();
        if n == IBig::ZERO {
            Self::zero()
        } else {
            Self {
                num: DupZZ::from_ibig(n),
                den: d,
            }
            .normalize()
        }
    }
}

pub fn dup_qq_from_rbig_vec(mut coeffs: Vec<RBig>) -> DupQQ {
    while coeffs.last() == Some(&RBig::ZERO) {
        coeffs.pop();
    }
    if coeffs.is_empty() {
        return DupQQ::zero();
    }
    let mut lcm = UBig::ONE;
    for r in &coeffs {
        let d = r.denominator();
        if d != &UBig::ONE {
            let g = gcd_ubig(lcm.clone(), d.clone());
            lcm = (lcm / g) * d;
        }
    }
    let num_coeffs: Vec<IBig> = coeffs
        .into_iter()
        .map(|r| {
            let (n, d) = r.into_parts();
            n * IBig::from(&lcm / d)
        })
        .collect();
    DupQQ {
        num: DupZZ::from_ibig_vec(num_coeffs),
        den: lcm,
    }
    .normalize()
}
