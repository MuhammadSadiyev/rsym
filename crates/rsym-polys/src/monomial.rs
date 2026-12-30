//! Bit-packed (`u64`/`u128`) and flat-stride (`Vec<u32>`) monomial storage.
//!
//! Zero per-monomial `Vec` allocation:
//! - `PackedU64_8`:   8 lanes × 8 bits (exp `0..=127` with guard bit `0x80`).
//! - `PackedU64_16`:  4 lanes × 16 bits (exp `0..=32767` with guard bit `0x8000`).
//! - `PackedU128_8`:  16 lanes × 8 bits (exp `0..=127`).
//! - `PackedU128_16`: 8 lanes × 16 bits (exp `0..=32767`).
//! - `Flat`:          single contiguous `Vec<u32>` of stride `nvars` (arbitrary nvars/degree).

use std::cmp::Ordering;

pub const GUARD_U64_8: u64 = 0x8080_8080_8080_8080;
pub const GUARD_U64_16: u64 = 0x8000_8000_8000_8000;
pub const GUARD_U128_8: u128 = 0x8080_8080_8080_8080_8080_8080_8080_8080;
pub const GUARD_U128_16: u128 = 0x8000_8000_8000_8000_8000_8000_8000_8000;

/// Monomial ordering (Gröbner-ready from day 1).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MonomialOrder {
    Lex,
    Grlex,
    Grevlex,
}

impl MonomialOrder {
    pub fn as_str(self) -> &'static str {
        match self {
            MonomialOrder::Lex => "lex",
            MonomialOrder::Grlex => "grlex",
            MonomialOrder::Grevlex => "grevlex",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "lex" => Some(MonomialOrder::Lex),
            "grlex" => Some(MonomialOrder::Grlex),
            "grevlex" => Some(MonomialOrder::Grevlex),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum PackingKind {
    U64_8,
    U64_16,
    U128_8,
    U128_16,
    Flat,
}

impl PackingKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PackingKind::U64_8 => "packed_u64_8",
            PackingKind::U64_16 => "packed_u64_16",
            PackingKind::U128_8 => "packed_u128_8",
            PackingKind::U128_16 => "packed_u128_16",
            PackingKind::Flat => "flat_u32",
        }
    }
}

/// Chooses the tightest bit-packed representation that fits `nvars`, `order`, and `max_total_deg`.
pub fn choose_packing(nvars: usize, order: MonomialOrder, max_total_deg: u64) -> PackingKind {
    let lanes = if order == MonomialOrder::Lex {
        nvars
    } else {
        nvars.saturating_add(1)
    };
    if lanes <= 8 && max_total_deg <= 127 {
        PackingKind::U64_8
    } else if lanes <= 4 && max_total_deg <= 32_767 {
        PackingKind::U64_16
    } else if lanes <= 16 && max_total_deg <= 127 {
        PackingKind::U128_8
    } else if lanes <= 8 && max_total_deg <= 32_767 {
        PackingKind::U128_16
    } else {
        PackingKind::Flat
    }
}

/// Returns the wider common packing able to hold any monomial from either `a` or `b`
/// up to `max_total_deg`.
pub fn common_packing(
    nvars: usize,
    order: MonomialOrder,
    max_total_deg: u64,
    a: PackingKind,
    b: PackingKind,
) -> PackingKind {
    let needed = choose_packing(nvars, order, max_total_deg);
    if a == PackingKind::Flat || b == PackingKind::Flat {
        PackingKind::Flat
    } else {
        needed
    }
}

// --- Branchless XOR-key ordering & guard-bit helpers ---

#[inline]
pub const fn grevlex_xor_u64_8(order: MonomialOrder) -> u64 {
    match order {
        MonomialOrder::Lex | MonomialOrder::Grlex => 0,
        MonomialOrder::Grevlex => 0x00FF_FFFF_FFFF_FFFF,
    }
}

#[inline]
pub const fn grevlex_xor_u64_16(order: MonomialOrder) -> u64 {
    match order {
        MonomialOrder::Lex | MonomialOrder::Grlex => 0,
        MonomialOrder::Grevlex => 0x0000_FFFF_FFFF_FFFF,
    }
}

#[inline]
pub const fn grevlex_xor_u128_8(order: MonomialOrder) -> u128 {
    match order {
        MonomialOrder::Lex | MonomialOrder::Grlex => 0,
        MonomialOrder::Grevlex => (1u128 << 120) - 1,
    }
}

#[inline]
pub const fn grevlex_xor_u128_16(order: MonomialOrder) -> u128 {
    match order {
        MonomialOrder::Lex | MonomialOrder::Grlex => 0,
        MonomialOrder::Grevlex => (1u128 << 112) - 1,
    }
}

#[inline]
pub fn cmp_u64_8(a: u64, b: u64, order: MonomialOrder) -> Ordering {
    let m = grevlex_xor_u64_8(order);
    (a ^ m).cmp(&(b ^ m))
}

#[inline]
pub fn cmp_u64_16(a: u64, b: u64, order: MonomialOrder) -> Ordering {
    let m = grevlex_xor_u64_16(order);
    (a ^ m).cmp(&(b ^ m))
}

#[inline]
pub fn cmp_u128_8(a: u128, b: u128, order: MonomialOrder) -> Ordering {
    let m = grevlex_xor_u128_8(order);
    (a ^ m).cmp(&(b ^ m))
}

#[inline]
pub fn cmp_u128_16(a: u128, b: u128, order: MonomialOrder) -> Ordering {
    let m = grevlex_xor_u128_16(order);
    (a ^ m).cmp(&(b ^ m))
}

#[inline]
pub fn div_exact_u64_8(a: u64, b: u64) -> Option<u64> {
    let diff = (a | GUARD_U64_8).wrapping_sub(b);
    if (diff & GUARD_U64_8) == GUARD_U64_8 {
        Some(diff & !GUARD_U64_8)
    } else {
        None
    }
}

#[inline]
pub fn div_exact_u64_16(a: u64, b: u64) -> Option<u64> {
    let diff = (a | GUARD_U64_16).wrapping_sub(b);
    if (diff & GUARD_U64_16) == GUARD_U64_16 {
        Some(diff & !GUARD_U64_16)
    } else {
        None
    }
}

#[inline]
pub fn div_exact_u128_8(a: u128, b: u128) -> Option<u128> {
    let diff = (a | GUARD_U128_8).wrapping_sub(b);
    if (diff & GUARD_U128_8) == GUARD_U128_8 {
        Some(diff & !GUARD_U128_8)
    } else {
        None
    }
}

#[inline]
pub fn div_exact_u128_16(a: u128, b: u128) -> Option<u128> {
    let diff = (a | GUARD_U128_16).wrapping_sub(b);
    if (diff & GUARD_U128_16) == GUARD_U128_16 {
        Some(diff & !GUARD_U128_16)
    } else {
        None
    }
}

pub fn cmp_flat(a: &[u32], b: &[u32], order: MonomialOrder) -> Ordering {
    debug_assert_eq!(a.len(), b.len());
    match order {
        MonomialOrder::Lex => a.cmp(b),
        MonomialOrder::Grlex => {
            let da: u64 = a.iter().map(|&x| x as u64).sum();
            let db: u64 = b.iter().map(|&x| x as u64).sum();
            da.cmp(&db).then_with(|| a.cmp(b))
        }
        MonomialOrder::Grevlex => {
            let da: u64 = a.iter().map(|&x| x as u64).sum();
            let db: u64 = b.iter().map(|&x| x as u64).sum();
            da.cmp(&db).then_with(|| {
                for i in (0..a.len()).rev() {
                    if a[i] != b[i] {
                        return b[i].cmp(&a[i]);
                    }
                }
                Ordering::Equal
            })
        }
    }
}

pub fn pack_u64_8(exps: &[u32], order: MonomialOrder) -> u64 {
    let mut w = 0u64;
    match order {
        MonomialOrder::Lex => {
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u64) << ((7 - i) * 8);
            }
        }
        MonomialOrder::Grlex => {
            let total: u64 = exps.iter().map(|&e| e as u64).sum();
            w |= total << 56;
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u64) << ((6 - i) * 8);
            }
        }
        MonomialOrder::Grevlex => {
            let total: u64 = exps.iter().map(|&e| e as u64).sum();
            w |= total << 56;
            let n = exps.len();
            for (i, &e) in exps.iter().enumerate() {
                // lane 1..=n stores e_{n-1}, ..., e_0
                w |= (e as u64) << ((6 - (n - 1 - i)) * 8);
            }
        }
    }
    w
}

pub fn unpack_u64_8(w: u64, nvars: usize, order: MonomialOrder, out: &mut [u32]) {
    match order {
        MonomialOrder::Lex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((7 - i) * 8)) & 0x7F) as u32;
            }
        }
        MonomialOrder::Grlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((6 - i) * 8)) & 0x7F) as u32;
            }
        }
        MonomialOrder::Grevlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((6 - (nvars - 1 - i)) * 8)) & 0x7F) as u32;
            }
        }
    }
}

pub fn pack_u64_16(exps: &[u32], order: MonomialOrder) -> u64 {
    let mut w = 0u64;
    match order {
        MonomialOrder::Lex => {
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u64) << ((3 - i) * 16);
            }
        }
        MonomialOrder::Grlex => {
            let total: u64 = exps.iter().map(|&e| e as u64).sum();
            w |= total << 48;
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u64) << ((2 - i) * 16);
            }
        }
        MonomialOrder::Grevlex => {
            let total: u64 = exps.iter().map(|&e| e as u64).sum();
            w |= total << 48;
            let n = exps.len();
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u64) << ((2 - (n - 1 - i)) * 16);
            }
        }
    }
    w
}

pub fn unpack_u64_16(w: u64, nvars: usize, order: MonomialOrder, out: &mut [u32]) {
    match order {
        MonomialOrder::Lex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((3 - i) * 16)) & 0x7FFF) as u32;
            }
        }
        MonomialOrder::Grlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((2 - i) * 16)) & 0x7FFF) as u32;
            }
        }
        MonomialOrder::Grevlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((2 - (nvars - 1 - i)) * 16)) & 0x7FFF) as u32;
            }
        }
    }
}

pub fn pack_u128_8(exps: &[u32], order: MonomialOrder) -> u128 {
    let mut w = 0u128;
    match order {
        MonomialOrder::Lex => {
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u128) << ((15 - i) * 8);
            }
        }
        MonomialOrder::Grlex => {
            let total: u128 = exps.iter().map(|&e| e as u128).sum();
            w |= total << 120;
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u128) << ((14 - i) * 8);
            }
        }
        MonomialOrder::Grevlex => {
            let total: u128 = exps.iter().map(|&e| e as u128).sum();
            w |= total << 120;
            let n = exps.len();
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u128) << ((14 - (n - 1 - i)) * 8);
            }
        }
    }
    w
}

pub fn unpack_u128_8(w: u128, nvars: usize, order: MonomialOrder, out: &mut [u32]) {
    match order {
        MonomialOrder::Lex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((15 - i) * 8)) & 0x7F) as u32;
            }
        }
        MonomialOrder::Grlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((14 - i) * 8)) & 0x7F) as u32;
            }
        }
        MonomialOrder::Grevlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((14 - (nvars - 1 - i)) * 8)) & 0x7F) as u32;
            }
        }
    }
}

pub fn pack_u128_16(exps: &[u32], order: MonomialOrder) -> u128 {
    let mut w = 0u128;
    match order {
        MonomialOrder::Lex => {
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u128) << ((7 - i) * 16);
            }
        }
        MonomialOrder::Grlex => {
            let total: u128 = exps.iter().map(|&e| e as u128).sum();
            w |= total << 112;
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u128) << ((6 - i) * 16);
            }
        }
        MonomialOrder::Grevlex => {
            let total: u128 = exps.iter().map(|&e| e as u128).sum();
            w |= total << 112;
            let n = exps.len();
            for (i, &e) in exps.iter().enumerate() {
                w |= (e as u128) << ((6 - (n - 1 - i)) * 16);
            }
        }
    }
    w
}

pub fn unpack_u128_16(w: u128, nvars: usize, order: MonomialOrder, out: &mut [u32]) {
    match order {
        MonomialOrder::Lex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((7 - i) * 16)) & 0x7FFF) as u32;
            }
        }
        MonomialOrder::Grlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((6 - i) * 16)) & 0x7FFF) as u32;
            }
        }
        MonomialOrder::Grevlex => {
            for (i, slot) in out.iter_mut().enumerate().take(nvars) {
                *slot = ((w >> ((6 - (nvars - 1 - i)) * 16)) & 0x7FFF) as u32;
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MonomialStorage {
    PackedU64_8(Vec<u64>),
    PackedU64_16(Vec<u64>),
    PackedU128_8(Vec<u128>),
    PackedU128_16(Vec<u128>),
    Flat { stride: usize, data: Vec<u32> },
}

impl MonomialStorage {
    pub fn empty(kind: PackingKind, nvars: usize) -> Self {
        match kind {
            PackingKind::U64_8 => MonomialStorage::PackedU64_8(Vec::new()),
            PackingKind::U64_16 => MonomialStorage::PackedU64_16(Vec::new()),
            PackingKind::U128_8 => MonomialStorage::PackedU128_8(Vec::new()),
            PackingKind::U128_16 => MonomialStorage::PackedU128_16(Vec::new()),
            PackingKind::Flat => MonomialStorage::Flat {
                stride: nvars,
                data: Vec::new(),
            },
        }
    }

    pub fn kind(&self) -> PackingKind {
        match self {
            MonomialStorage::PackedU64_8(_) => PackingKind::U64_8,
            MonomialStorage::PackedU64_16(_) => PackingKind::U64_16,
            MonomialStorage::PackedU128_8(_) => PackingKind::U128_8,
            MonomialStorage::PackedU128_16(_) => PackingKind::U128_16,
            MonomialStorage::Flat { .. } => PackingKind::Flat,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            MonomialStorage::PackedU64_8(v) | MonomialStorage::PackedU64_16(v) => v.len(),
            MonomialStorage::PackedU128_8(v) | MonomialStorage::PackedU128_16(v) => v.len(),
            MonomialStorage::Flat { stride, data } => {
                if *stride == 0 {
                    0
                } else {
                    data.len() / stride
                }
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn unpack_into(&self, idx: usize, nvars: usize, order: MonomialOrder, out: &mut [u32]) {
        match self {
            MonomialStorage::PackedU64_8(v) => unpack_u64_8(v[idx], nvars, order, out),
            MonomialStorage::PackedU64_16(v) => unpack_u64_16(v[idx], nvars, order, out),
            MonomialStorage::PackedU128_8(v) => unpack_u128_8(v[idx], nvars, order, out),
            MonomialStorage::PackedU128_16(v) => unpack_u128_16(v[idx], nvars, order, out),
            MonomialStorage::Flat { stride, data } => {
                let s = idx * stride;
                out[..nvars].copy_from_slice(&data[s..s + nvars]);
            }
        }
    }

    pub fn push_exps(&mut self, exps: &[u32], order: MonomialOrder) {
        match self {
            MonomialStorage::PackedU64_8(v) => v.push(pack_u64_8(exps, order)),
            MonomialStorage::PackedU64_16(v) => v.push(pack_u64_16(exps, order)),
            MonomialStorage::PackedU128_8(v) => v.push(pack_u128_8(exps, order)),
            MonomialStorage::PackedU128_16(v) => v.push(pack_u128_16(exps, order)),
            MonomialStorage::Flat { data, .. } => data.extend_from_slice(exps),
        }
    }

    /// Copies the monomial at `idx` from `src` directly without unpacking/repacking.
    #[inline]
    pub fn push_from(&mut self, src: &MonomialStorage, idx: usize) {
        match (self, src) {
            (MonomialStorage::PackedU64_8(dst), MonomialStorage::PackedU64_8(s)) => {
                dst.push(s[idx])
            }
            (MonomialStorage::PackedU64_16(dst), MonomialStorage::PackedU64_16(s)) => {
                dst.push(s[idx])
            }
            (MonomialStorage::PackedU128_8(dst), MonomialStorage::PackedU128_8(s)) => {
                dst.push(s[idx])
            }
            (MonomialStorage::PackedU128_16(dst), MonomialStorage::PackedU128_16(s)) => {
                dst.push(s[idx])
            }
            (
                MonomialStorage::Flat {
                    stride: ds,
                    data: dst,
                },
                MonomialStorage::Flat {
                    stride: ss,
                    data: s,
                },
            ) => {
                debug_assert_eq!(*ds, *ss);
                let start = idx * *ss;
                dst.extend_from_slice(&s[start..start + *ss]);
            }
            _ => unreachable!("MonomialStorage::push_from packing mismatch"),
        }
    }

    pub fn max_total_deg(&self, nvars: usize, order: MonomialOrder) -> u64 {
        // O(1) zero-allocation fast path for degree-leading packed orders!
        if order != MonomialOrder::Lex {
            return match self {
                MonomialStorage::PackedU64_8(v) => v.first().map_or(0, |&w| w >> 56),
                MonomialStorage::PackedU64_16(v) => v.first().map_or(0, |&w| w >> 48),
                MonomialStorage::PackedU128_8(v) => v.first().map_or(0, |&w| (w >> 120) as u64),
                MonomialStorage::PackedU128_16(v) => v.first().map_or(0, |&w| (w >> 112) as u64),
                MonomialStorage::Flat { stride, data } => {
                    let mut max_d = 0u64;
                    for chunk in data.chunks_exact(*stride) {
                        let d: u64 = chunk[..nvars].iter().map(|&e| e as u64).sum();
                        if d > max_d {
                            max_d = d;
                        }
                    }
                    max_d
                }
            };
        }
        // Zero-allocation lane-sum loop for packed Lex orders.
        match self {
            MonomialStorage::PackedU64_8(v) => {
                let mut max_d = 0u64;
                for &w in v {
                    let mut d = 0u64;
                    for i in 0..nvars {
                        d += (w >> ((7 - i) * 8)) & 0x7F;
                    }
                    if d > max_d {
                        max_d = d;
                    }
                }
                max_d
            }
            MonomialStorage::PackedU64_16(v) => {
                let mut max_d = 0u64;
                for &w in v {
                    let mut d = 0u64;
                    for i in 0..nvars {
                        d += (w >> ((3 - i) * 16)) & 0x7FFF;
                    }
                    if d > max_d {
                        max_d = d;
                    }
                }
                max_d
            }
            MonomialStorage::PackedU128_8(v) => {
                let mut max_d = 0u64;
                for &w in v {
                    let mut d = 0u64;
                    for i in 0..nvars {
                        d += ((w >> ((15 - i) * 8)) & 0x7F) as u64;
                    }
                    if d > max_d {
                        max_d = d;
                    }
                }
                max_d
            }
            MonomialStorage::PackedU128_16(v) => {
                let mut max_d = 0u64;
                for &w in v {
                    let mut d = 0u64;
                    for i in 0..nvars {
                        d += ((w >> ((7 - i) * 16)) & 0x7FFF) as u64;
                    }
                    if d > max_d {
                        max_d = d;
                    }
                }
                max_d
            }
            MonomialStorage::Flat { stride, data } => {
                let mut max_d = 0u64;
                for chunk in data.chunks_exact(*stride) {
                    let d: u64 = chunk[..nvars].iter().map(|&e| e as u64).sum();
                    if d > max_d {
                        max_d = d;
                    }
                }
                max_d
            }
        }
    }

    pub fn convert_to(&self, target: PackingKind, nvars: usize, order: MonomialOrder) -> Self {
        if self.kind() == target {
            return self.clone();
        }
        let n = self.len();
        let mut out = Self::empty(target, nvars);
        let mut tmp = vec![0u32; nvars];
        for i in 0..n {
            self.unpack_into(i, nvars, order, &mut tmp);
            out.push_exps(&tmp, order);
        }
        out
    }

    pub fn is_zero_monom(&self, idx: usize, nvars: usize, order: MonomialOrder) -> bool {
        match self {
            MonomialStorage::PackedU64_8(v) | MonomialStorage::PackedU64_16(v) => v[idx] == 0,
            MonomialStorage::PackedU128_8(v) | MonomialStorage::PackedU128_16(v) => v[idx] == 0,
            MonomialStorage::Flat { stride, data } => {
                let _ = order;
                let s = idx * stride;
                data[s..s + nvars].iter().all(|&e| e == 0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_orders_match_flat() {
        let cases: &[Vec<u32>] = &[
            vec![0, 0, 0],
            vec![3, 0, 0],
            vec![2, 1, 0],
            vec![2, 0, 1],
            vec![1, 2, 0],
            vec![1, 1, 1],
            vec![0, 3, 0],
            vec![0, 0, 3],
        ];
        for order in [MonomialOrder::Lex, MonomialOrder::Grlex, MonomialOrder::Grevlex] {
            for a in cases {
                for b in cases {
                    let expected = cmp_flat(a, b, order);
                    assert_eq!(cmp_u64_8(pack_u64_8(a, order), pack_u64_8(b, order), order), expected);
                    assert_eq!(cmp_u64_16(pack_u64_16(a, order), pack_u64_16(b, order), order), expected);
                    assert_eq!(cmp_u128_8(pack_u128_8(a, order), pack_u128_8(b, order), order), expected);
                    assert_eq!(cmp_u128_16(pack_u128_16(a, order), pack_u128_16(b, order), order), expected);

                    // Check exact division guard bits.
                    let can_div = a.iter().zip(b.iter()).all(|(x, y)| x >= y);
                    let d64_8 = div_exact_u64_8(pack_u64_8(a, order), pack_u64_8(b, order));
                    let d64_16 = div_exact_u64_16(pack_u64_16(a, order), pack_u64_16(b, order));
                    let d128_8 = div_exact_u128_8(pack_u128_8(a, order), pack_u128_8(b, order));
                    let d128_16 = div_exact_u128_16(pack_u128_16(a, order), pack_u128_16(b, order));
                    assert_eq!(d64_8.is_some(), can_div);
                    assert_eq!(d64_16.is_some(), can_div);
                    assert_eq!(d128_8.is_some(), can_div);
                    assert_eq!(d128_16.is_some(), can_div);
                    if can_div {
                        let q: Vec<u32> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
                        assert_eq!(d64_8.unwrap(), pack_u64_8(&q, order));
                        assert_eq!(d64_16.unwrap(), pack_u64_16(&q, order));
                        assert_eq!(d128_8.unwrap(), pack_u128_8(&q, order));
                        assert_eq!(d128_16.unwrap(), pack_u128_16(&q, order));
                    }
                }
            }
        }
    }
}
