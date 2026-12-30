//! Common-denominator sparse multivariate polynomials over `QQ`: `num / den` (`num: PolyZZ`).

use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;

use crate::error::PolyError;
use crate::monomial::{MonomialOrder, MonomialStorage, common_packing};
use crate::poly_zz::{CoeffStorageZZ, PolyZZ};

fn gcd_ubig(mut a: UBig, mut b: UBig) -> UBig {
    while b != UBig::ZERO {
        let r = a % &b;
        a = b;
        b = r;
    }
    a
}

/// Canonical sparse multivariate polynomial over $\mathbb{Q}$, normalized as `num / den`
/// with `den >= 1` and `gcd(content(num), den) == 1`. Zero polynomial has `den == 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolyQQ {
    pub num: PolyZZ,
    pub den: UBig,
}

impl PolyQQ {
    pub fn zero(nvars: usize, order: MonomialOrder) -> Self {
        Self {
            num: PolyZZ::zero(nvars, order),
            den: UBig::ONE,
        }
    }

    pub fn one(nvars: usize, order: MonomialOrder) -> Self {
        Self {
            num: PolyZZ::one(nvars, order),
            den: UBig::ONE,
        }
    }

    pub fn from_zz(num: PolyZZ) -> Self {
        Self {
            num,
            den: UBig::ONE,
        }
    }

    pub fn from_rbig(nvars: usize, order: MonomialOrder, value: RBig) -> Self {
        let (n, d) = value.into_parts();
        if n == IBig::ZERO {
            return Self::zero(nvars, order);
        }
        Self {
            num: PolyZZ::from_ibig(nvars, order, n),
            den: d,
        }
        .normalize()
    }

    pub fn from_parts(num: PolyZZ, den: UBig) -> Result<Self, PolyError> {
        if den == UBig::ZERO {
            return Err(PolyError::DivisionByZero);
        }
        Ok(Self { num, den }.normalize())
    }

    pub fn normalize(self) -> Self {
        if self.num.is_zero() {
            return Self {
                num: self.num,
                den: UBig::ONE,
            };
        }
        if self.den == UBig::ONE {
            return self;
        }
        let g = gcd_ubig(self.num.content(), self.den.clone());
        if g == UBig::ONE {
            return self;
        }
        Self {
            num: self.num.div_exact_scalar(&g),
            den: self.den / g,
        }
    }

    #[inline]
    pub fn nvars(&self) -> usize {
        self.num.nvars
    }

    #[inline]
    pub fn order(&self) -> MonomialOrder {
        self.num.order
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.num.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num.is_empty()
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn storage_kind(&self) -> &'static str {
        self.num.storage_kind()
    }

    pub fn coeff_kind(&self) -> &'static str {
        self.num.coeff_kind()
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
        let num = self.num.scale_ibig(&s1).add(&other.num.scale_ibig(&s2));
        let den = (&self.den / &g) * &other.den;
        Self { num, den }.normalize()
    }

    pub fn add_checked(&self, other: &Self, max_terms: Option<usize>) -> Result<Self, PolyError> {
        if self.is_zero() {
            return Ok(other.clone());
        }
        if other.is_zero() {
            return Ok(self.clone());
        }
        if self.den == other.den {
            return Ok(Self {
                num: self.num.add_checked(&other.num, max_terms)?,
                den: self.den.clone(),
            }
            .normalize());
        }
        let g = gcd_ubig(self.den.clone(), other.den.clone());
        let s1 = IBig::from(&other.den / &g);
        let s2 = IBig::from(&self.den / &g);
        let num = self
            .num
            .scale_ibig(&s1)
            .add_checked(&other.num.scale_ibig(&s2), max_terms)?;
        let den = (&self.den / &g) * &other.den;
        Ok(Self { num, den }.normalize())
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    /// Multiplies via `PolyZZ::mul` under common denominator, then reduces content.
    pub fn mul(&self, other: &Self) -> Self {
        self.mul_checked(other, None)
            .expect("unbounded mul cannot exceed budget")
    }

    pub fn mul_checked(&self, other: &Self, max_terms: Option<usize>) -> Result<Self, PolyError> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero(self.nvars(), self.order()));
        }
        let num = self.num.mul_checked(&other.num, max_terms)?;
        let den = &self.den * &other.den;
        Ok(Self { num, den }.normalize())
    }

    pub fn pow(&self, exp: u32) -> Self {
        self.pow_checked(exp, None)
            .expect("unbounded pow cannot exceed budget")
    }

    pub fn pow_checked(&self, exp: u32, max_terms: Option<usize>) -> Result<Self, PolyError> {
        if exp == 0 {
            return Ok(Self::one(self.nvars(), self.order()));
        }
        if exp == 1 || self.is_zero() {
            return Ok(self.clone());
        }
        let num = self.num.pow_checked(exp, max_terms)?;
        let den = ubig_pow_u32(self.den.clone(), exp);
        Ok(Self { num, den }.normalize())
    }

    /// Exact multivariate division over the field $\mathbb{Q}$.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), PolyError> {
        self.div_impl(divisor, false, None)
            .map(|opt| opt.expect("div_rem always succeeds for non-zero divisor"))
    }

    pub fn div_rem_checked(
        &self,
        divisor: &Self,
        max_terms: Option<usize>,
    ) -> Result<(Self, Self), PolyError> {
        self.div_impl(divisor, false, max_terms)
            .map(|opt| opt.expect("div_rem always succeeds for non-zero divisor"))
    }

    /// Fail-fast exact division over $\mathbb{Q}$.
    pub fn try_div_exact(&self, divisor: &Self) -> Result<Option<Self>, PolyError> {
        self.try_div_exact_checked(divisor, None)
    }

    pub fn try_div_exact_checked(
        &self,
        divisor: &Self,
        max_terms: Option<usize>,
    ) -> Result<Option<Self>, PolyError> {
        if divisor.is_zero() {
            return Err(PolyError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Some(Self::zero(self.nvars(), self.order())));
        }
        // Fast path: if `divisor.num` divides `self.num` exactly in `PolyZZ`,
        // reuse the packed `i64` Monagan–Pearce heap division directly!
        if let Some(q_zz) = self.num.try_div_exact_checked(&divisor.num, max_terms)? {
            let num = q_zz.scale_ibig(&IBig::from(divisor.den.clone()));
            return Ok(Some(Self::from_parts(num, self.den.clone())?));
        }
        Ok(self.div_impl(divisor, true, max_terms)?.map(|(q, _)| q))
    }

    fn div_impl(
        &self,
        divisor: &Self,
        exact_only: bool,
        max_terms: Option<usize>,
    ) -> Result<Option<(Self, Self)>, PolyError> {
        let limit = max_terms.unwrap_or(usize::MAX);
        if divisor.is_zero() {
            return Err(PolyError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Some((
                Self::zero(self.nvars(), self.order()),
                Self::zero(self.nvars(), self.order()),
            )));
        }

        let nvars = self.nvars();
        let order = self.order();
        let max_d = self
            .num
            .monoms
            .max_total_deg(nvars, order)
            .max(divisor.num.monoms.max_total_deg(nvars, order));
        let kind = common_packing(
            nvars,
            order,
            max_d,
            self.num.monoms.kind(),
            divisor.num.monoms.kind(),
        );

        let f_m = self.num.monoms.convert_to(kind, nvars, order);
        let g_m = divisor.num.monoms.convert_to(kind, nvars, order);
        let f_c: Vec<RBig> = (0..self.len())
            .map(|i| RBig::from_parts(self.num.coeffs.get_ibig(i), self.den.clone()))
            .collect();
        let g_c: Vec<RBig> = (0..divisor.len())
            .map(|i| RBig::from_parts(divisor.num.coeffs.get_ibig(i), divisor.den.clone()))
            .collect();

        // Dispatch Monagan–Pearce heap division directly over `RBig`.
        let packed_res = match (&f_m, &g_m) {
            (MonomialStorage::PackedU64_8(fm), MonomialStorage::PackedU64_8(gm)) => {
                heap_div_qq_packed(
                    fm,
                    &f_c,
                    gm,
                    &g_c,
                    exact_only,
                    limit,
                    crate::monomial::div_exact_u64_8,
                    |a, b| {
                        let s = a + b;
                        ((s & crate::monomial::GUARD_U64_8) == 0).then_some(s)
                    },
                    |x, y| crate::monomial::cmp_u64_8(x, y, order),
                )
                .map(|(qm, qc, rm, rc)| (MonomialStorage::PackedU64_8(qm), qc, MonomialStorage::PackedU64_8(rm), rc))
            }
            (MonomialStorage::PackedU64_16(fm), MonomialStorage::PackedU64_16(gm)) => {
                heap_div_qq_packed(
                    fm,
                    &f_c,
                    gm,
                    &g_c,
                    exact_only,
                    limit,
                    crate::monomial::div_exact_u64_16,
                    |a, b| {
                        let s = a + b;
                        ((s & crate::monomial::GUARD_U64_16) == 0).then_some(s)
                    },
                    |x, y| crate::monomial::cmp_u64_16(x, y, order),
                )
                .map(|(qm, qc, rm, rc)| (MonomialStorage::PackedU64_16(qm), qc, MonomialStorage::PackedU64_16(rm), rc))
            }
            (MonomialStorage::PackedU128_8(fm), MonomialStorage::PackedU128_8(gm)) => {
                heap_div_qq_packed(
                    fm,
                    &f_c,
                    gm,
                    &g_c,
                    exact_only,
                    limit,
                    crate::monomial::div_exact_u128_8,
                    |a, b| {
                        let s = a + b;
                        ((s & crate::monomial::GUARD_U128_8) == 0).then_some(s)
                    },
                    |x, y| crate::monomial::cmp_u128_8(x, y, order),
                )
                .map(|(qm, qc, rm, rc)| (MonomialStorage::PackedU128_8(qm), qc, MonomialStorage::PackedU128_8(rm), rc))
            }
            (MonomialStorage::PackedU128_16(fm), MonomialStorage::PackedU128_16(gm)) => {
                heap_div_qq_packed(
                    fm,
                    &f_c,
                    gm,
                    &g_c,
                    exact_only,
                    limit,
                    crate::monomial::div_exact_u128_16,
                    |a, b| {
                        let s = a + b;
                        ((s & crate::monomial::GUARD_U128_16) == 0).then_some(s)
                    },
                    |x, y| crate::monomial::cmp_u128_16(x, y, order),
                )
                .map(|(qm, qc, rm, rc)| (MonomialStorage::PackedU128_16(qm), qc, MonomialStorage::PackedU128_16(rm), rc))
            }
            _ => QqDivOutcome::Overflow,
        };

        let (q_m, q_c, r_m, r_c) = match packed_res {
            QqDivOutcome::Exact(v) => v,
            QqDivOutcome::NotDivisible => return Ok(None),
            QqDivOutcome::BudgetExceeded(lim) => return Err(PolyError::BudgetExceeded { limit: lim }),
            QqDivOutcome::Overflow => {
                let ff = self.num.monoms.convert_to(crate::monomial::PackingKind::Flat, nvars, order);
                let gf = divisor.num.monoms.convert_to(crate::monomial::PackingKind::Flat, nvars, order);
                let (MonomialStorage::Flat { data: fd, .. }, MonomialStorage::Flat { data: gd, .. }) =
                    (&ff, &gf)
                else {
                    unreachable!()
                };
                match heap_div_qq_flat(fd, &f_c, gd, &g_c, nvars, order, exact_only, limit) {
                    QqDivOutcome::Exact((qd, qc, rd, rc)) => (
                        MonomialStorage::Flat { stride: nvars, data: qd },
                        qc,
                        MonomialStorage::Flat { stride: nvars, data: rd },
                        rc,
                    ),
                    QqDivOutcome::NotDivisible => return Ok(None),
                    QqDivOutcome::BudgetExceeded(lim) => {
                        return Err(PolyError::BudgetExceeded { limit: lim });
                    }
                    QqDivOutcome::Overflow => unreachable!("flat QQ div cannot overflow"),
                }
            }
        };

        Ok(Some((
            poly_qq_from_packed_r(nvars, order, q_m, q_c),
            poly_qq_from_packed_r(nvars, order, r_m, r_c),
        )))
    }
}

enum QqDivOutcome<T> {
    Exact(T),
    NotDivisible,
    Overflow,
    BudgetExceeded(usize),
}

impl<T> QqDivOutcome<T> {
    fn map<U>(self, f: impl FnOnce(T) -> U) -> QqDivOutcome<U> {
        match self {
            QqDivOutcome::Exact(t) => QqDivOutcome::Exact(f(t)),
            QqDivOutcome::NotDivisible => QqDivOutcome::NotDivisible,
            QqDivOutcome::Overflow => QqDivOutcome::Overflow,
            QqDivOutcome::BudgetExceeded(l) => QqDivOutcome::BudgetExceeded(l),
        }
    }
}

#[derive(Copy, Clone)]
struct QqHeapItem<K: Copy> {
    key: K,
    a_idx: usize,
    b_idx: usize,
}

fn sift_down_qq<K: Copy>(heap: &mut [QqHeapItem<K>], mut i: usize, cmp: &impl Fn(K, K) -> std::cmp::Ordering) {
    let n = heap.len();
    loop {
        let left = 2 * i + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let best = if right < n && cmp(heap[right].key, heap[left].key) == std::cmp::Ordering::Greater {
            right
        } else {
            left
        };
        if cmp(heap[best].key, heap[i].key) == std::cmp::Ordering::Greater {
            heap.swap(i, best);
            i = best;
        } else {
            break;
        }
    }
}

fn sift_up_qq<K: Copy>(heap: &mut [QqHeapItem<K>], mut i: usize, cmp: &impl Fn(K, K) -> std::cmp::Ordering) {
    while i > 0 {
        let parent = (i - 1) / 2;
        if cmp(heap[i].key, heap[parent].key) == std::cmp::Ordering::Greater {
            heap.swap(i, parent);
            i = parent;
        } else {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn heap_div_qq_packed<K: Copy + Eq>(
    f_m: &[K],
    f_c: &[RBig],
    g_m: &[K],
    g_c: &[RBig],
    exact_only: bool,
    limit: usize,
    div_key: impl Fn(K, K) -> Option<K>,
    add_checked: impl Fn(K, K) -> Option<K>,
    cmp: impl Fn(K, K) -> std::cmp::Ordering,
) -> QqDivOutcome<(Vec<K>, Vec<RBig>, Vec<K>, Vec<RBig>)> {
    let nf = f_m.len();
    let ng = g_m.len();
    let g_lt = g_m[0];
    let g_lc = &g_c[0];

    let mut q_m: Vec<K> = Vec::new();
    let mut q_c: Vec<RBig> = Vec::new();
    let mut r_m: Vec<K> = Vec::new();
    let mut r_c: Vec<RBig> = Vec::new();

    if ng == 1 {
        for i in 0..nf {
            if let Some(qm) = div_key(f_m[i], g_lt) {
                q_m.push(qm);
                q_c.push(&f_c[i] / g_lc);
            } else {
                if exact_only {
                    return QqDivOutcome::NotDivisible;
                }
                r_m.push(f_m[i]);
                r_c.push(f_c[i].clone());
            }
        }
        return QqDivOutcome::Exact((q_m, q_c, r_m, r_c));
    }

    let mut heap: Vec<QqHeapItem<K>> = Vec::with_capacity(ng - 1);
    let mut waiting: Vec<usize> = (1..ng).collect();
    let mut f_idx = 0usize;

    loop {
        let cur_m = match (f_idx < nf, heap.first()) {
            (false, None) => break,
            (true, None) => f_m[f_idx],
            (false, Some(h)) => h.key,
            (true, Some(h)) => {
                if cmp(f_m[f_idx], h.key) == std::cmp::Ordering::Less {
                    h.key
                } else {
                    f_m[f_idx]
                }
            }
        };

        let mut acc = if f_idx < nf && f_m[f_idx] == cur_m {
            let v = f_c[f_idx].clone();
            f_idx += 1;
            v
        } else {
            RBig::ZERO
        };

        while !heap.is_empty() && heap[0].key == cur_m {
            let item = heap[0];
            acc -= &q_c[item.a_idx] * &g_c[item.b_idx];

            let next_q = item.a_idx + 1;
            if next_q < q_m.len() {
                let Some(next_k) = add_checked(q_m[next_q], g_m[item.b_idx]) else {
                    return QqDivOutcome::Overflow;
                };
                heap[0] = QqHeapItem {
                    key: next_k,
                    a_idx: next_q,
                    b_idx: item.b_idx,
                };
                sift_down_qq(&mut heap, 0, &cmp);
            } else {
                let last = heap.pop().unwrap();
                if !heap.is_empty() {
                    heap[0] = last;
                    sift_down_qq(&mut heap, 0, &cmp);
                }
                waiting.push(item.b_idx);
            }
        }

        if acc == RBig::ZERO {
            continue;
        }

        if let Some(q_new_m) = div_key(cur_m, g_lt) {
            if q_c.len().saturating_add(r_c.len()) >= limit {
                return QqDivOutcome::BudgetExceeded(limit);
            }
            let k = q_m.len();
            q_m.push(q_new_m);
            q_c.push(&acc / g_lc);
            for j in waiting.drain(..) {
                let Some(prod_k) = add_checked(q_new_m, g_m[j]) else {
                    return QqDivOutcome::Overflow;
                };
                heap.push(QqHeapItem {
                    key: prod_k,
                    a_idx: k,
                    b_idx: j,
                });
                let last_idx = heap.len() - 1;
                sift_up_qq(&mut heap, last_idx, &cmp);
            }
        } else {
            if exact_only {
                return QqDivOutcome::NotDivisible;
            }
            if q_c.len().saturating_add(r_c.len()) >= limit {
                return QqDivOutcome::BudgetExceeded(limit);
            }
            r_m.push(cur_m);
            r_c.push(acc);
        }
    }

    QqDivOutcome::Exact((q_m, q_c, r_m, r_c))
}

#[derive(Clone)]
struct QqFlatHeapItem {
    key: Vec<u32>,
    a_idx: usize,
    b_idx: usize,
}

fn sift_down_qq_flat(heap: &mut [QqFlatHeapItem], mut i: usize, order: MonomialOrder) {
    let n = heap.len();
    loop {
        let left = 2 * i + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let best = if right < n && crate::monomial::cmp_flat(&heap[right].key, &heap[left].key, order) == std::cmp::Ordering::Greater {
            right
        } else {
            left
        };
        if crate::monomial::cmp_flat(&heap[best].key, &heap[i].key, order) == std::cmp::Ordering::Greater {
            heap.swap(i, best);
            i = best;
        } else {
            break;
        }
    }
}

fn sift_up_qq_flat(heap: &mut [QqFlatHeapItem], mut i: usize, order: MonomialOrder) {
    while i > 0 {
        let parent = (i - 1) / 2;
        if crate::monomial::cmp_flat(&heap[i].key, &heap[parent].key, order) == std::cmp::Ordering::Greater {
            heap.swap(i, parent);
            i = parent;
        } else {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn heap_div_qq_flat(
    f_d: &[u32],
    f_c: &[RBig],
    g_d: &[u32],
    g_c: &[RBig],
    nvars: usize,
    order: MonomialOrder,
    exact_only: bool,
    limit: usize,
) -> QqDivOutcome<(Vec<u32>, Vec<RBig>, Vec<u32>, Vec<RBig>)> {
    let nf = f_c.len();
    let ng = g_c.len();
    let g_lt = &g_d[..nvars];
    let g_lc = &g_c[0];

    let mut q_d: Vec<u32> = Vec::new();
    let mut q_c: Vec<RBig> = Vec::new();
    let mut r_d: Vec<u32> = Vec::new();
    let mut r_c: Vec<RBig> = Vec::new();

    let mut heap: Vec<QqFlatHeapItem> = Vec::with_capacity(ng.saturating_sub(1));
    let mut waiting: Vec<usize> = (1..ng).collect();
    let mut f_idx = 0usize;

    loop {
        let cur_m = match (f_idx < nf, heap.first()) {
            (false, None) => break,
            (true, None) => f_d[f_idx * nvars..(f_idx + 1) * nvars].to_vec(),
            (false, Some(h)) => h.key.clone(),
            (true, Some(h)) => {
                let fs = &f_d[f_idx * nvars..(f_idx + 1) * nvars];
                if crate::monomial::cmp_flat(fs, &h.key, order) == std::cmp::Ordering::Less {
                    h.key.clone()
                } else {
                    fs.to_vec()
                }
            }
        };

        let mut acc = if f_idx < nf && &f_d[f_idx * nvars..(f_idx + 1) * nvars] == cur_m.as_slice() {
            let v = f_c[f_idx].clone();
            f_idx += 1;
            v
        } else {
            RBig::ZERO
        };

        while !heap.is_empty() && heap[0].key == cur_m {
            let item_a = heap[0].a_idx;
            let item_b = heap[0].b_idx;
            acc -= &q_c[item_a] * &g_c[item_b];

            let next_q = item_a + 1;
            if next_q < q_c.len() {
                let qs = &q_d[next_q * nvars..(next_q + 1) * nvars];
                let gs = &g_d[item_b * nvars..(item_b + 1) * nvars];
                let key = qs.iter().zip(gs.iter()).map(|(x, y)| x + y).collect();
                heap[0] = QqFlatHeapItem {
                    key,
                    a_idx: next_q,
                    b_idx: item_b,
                };
                sift_down_qq_flat(&mut heap, 0, order);
            } else {
                let last = heap.pop().unwrap();
                if !heap.is_empty() {
                    heap[0] = last;
                    sift_down_qq_flat(&mut heap, 0, order);
                }
                waiting.push(item_b);
            }
        }

        if acc == RBig::ZERO {
            continue;
        }

        if cur_m.iter().zip(g_lt.iter()).all(|(a, b)| a >= b) {
            if q_c.len().saturating_add(r_c.len()) >= limit {
                return QqDivOutcome::BudgetExceeded(limit);
            }
            let q_new_m: Vec<u32> = cur_m.iter().zip(g_lt.iter()).map(|(a, b)| a - b).collect();
            let k = q_c.len();
            q_d.extend_from_slice(&q_new_m);
            q_c.push(&acc / g_lc);
            for j in waiting.drain(..) {
                let gs = &g_d[j * nvars..(j + 1) * nvars];
                let key = q_new_m.iter().zip(gs.iter()).map(|(x, y)| x + y).collect();
                heap.push(QqFlatHeapItem {
                    key,
                    a_idx: k,
                    b_idx: j,
                });
                let last_idx = heap.len() - 1;
                sift_up_qq_flat(&mut heap, last_idx, order);
            }
        } else {
            if exact_only {
                return QqDivOutcome::NotDivisible;
            }
            if q_c.len().saturating_add(r_c.len()) >= limit {
                return QqDivOutcome::BudgetExceeded(limit);
            }
            r_d.extend_from_slice(&cur_m);
            r_c.push(acc);
        }
    }

    QqDivOutcome::Exact((q_d, q_c, r_d, r_c))
}

fn poly_qq_from_packed_r(
    nvars: usize,
    order: MonomialOrder,
    monoms: MonomialStorage,
    terms: Vec<RBig>,
) -> PolyQQ {
    if terms.is_empty() {
        return PolyQQ::zero(nvars, order);
    }
    let mut lcm = UBig::ONE;
    for r in &terms {
        let d = r.denominator();
        let g = gcd_ubig(lcm.clone(), d.clone());
        lcm = (lcm / g) * d;
    }
    let big_c: Vec<IBig> = terms
        .into_iter()
        .map(|r| {
            let (n, d) = r.into_parts();
            n * IBig::from(&lcm / d)
        })
        .collect();
    let coeffs = if big_c.iter().all(|c| i64::try_from(c).is_ok()) {
        CoeffStorageZZ::Small(big_c.iter().map(|c| i64::try_from(c).unwrap()).collect())
    } else {
        CoeffStorageZZ::Big(big_c)
    };
    PolyQQ {
        num: PolyZZ {
            nvars,
            order,
            monoms,
            coeffs,
        },
        den: lcm,
    }
    .normalize()
}

fn ubig_pow_u32(mut base: UBig, mut exp: u32) -> UBig {
    let mut acc = UBig::ONE;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc *= &base;
        }
        exp >>= 1;
        if exp > 0 {
            base = &base * &base;
        }
    }
    acc
}
