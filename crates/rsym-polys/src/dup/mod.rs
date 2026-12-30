//! Dense univariate polynomial engine (`GF(p)[x]`, `ZZ[x]`, `QQ[x]`) for Phase 2A:
//! - Small-prime modular GCD (CRT) + Brown–Collins subresultant PRS
//! - Yun square-free decomposition (`sqf_list`)
//! - Cantor–Zassenhaus DDF/EDF over `GF(p)[x]` (deterministic `SplitMix64`)
//! - Balanced-tree quadratic Hensel lifting + Zassenhaus recombination (`factor_list`)

pub mod bridge;
pub mod factor_fp;
pub mod factor_zz;
pub mod fp;
pub mod gcd;
pub mod hensel;
pub mod zz;

pub use bridge::{expr_factor, expr_factor_list, expr_gcd, expr_sqf_list};
pub use fp::DupFp;
pub use zz::{DupQQ, DupZZ};

/// Deterministic fixed-seed PRNG (`SplitMix64`) so Cantor–Zassenhaus never flakes.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_range(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        self.next_u64() % bound
    }
}

#[inline]
fn mul_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    (((a as u128) * (b as u128)) % (m as u128)) as u64
}

#[inline]
fn pow_mod_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = mul_mod_u64(acc, base, m);
        }
        exp >>= 1;
        if exp > 0 {
            base = mul_mod_u64(base, base, m);
        }
    }
    acc
}

/// Deterministic Miller–Rabin primality test exact for all `u64` values.
pub fn is_prime_u64(n: u64) -> bool {
    const SMALL: &[u64] = &[2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for &p in SMALL {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while (d & 1) == 0 {
        d >>= 1;
        s += 1;
    }
    const WITNESSES: &[u64] = &[2, 325, 9375, 28178, 450775, 9780504, 1795265022];
    for &a in WITNESSES {
        if a % n == 0 {
            continue;
        }
        let mut x = pow_mod_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = mul_mod_u64(x, x, n);
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Returns the smallest prime strictly greater than `n` (panics if overflowing `u64`).
pub fn next_prime_u64(n: u64) -> u64 {
    if n < 2 {
        return 2;
    }
    let mut cand = if n.is_multiple_of(2) { n + 1 } else { n + 2 };
    while !is_prime_u64(cand) {
        cand += 2;
    }
    cand
}

/// Returns the largest prime strictly less than `n` (returns `None` for `n <= 2`).
pub fn prev_prime_u64(n: u64) -> Option<u64> {
    if n <= 2 {
        return None;
    }
    if n == 3 {
        return Some(2);
    }
    let mut cand = if n.is_multiple_of(2) { n - 1 } else { n - 2 };
    while cand >= 3 {
        if is_prime_u64(cand) {
            return Some(cand);
        }
        cand -= 2;
    }
    Some(2)
}
