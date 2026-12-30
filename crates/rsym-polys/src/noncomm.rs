//! Flat-buffer non-commutative polynomial ring for fast ordered `expand` (B3: `(A+B+C)^8`).
//!
//! Zero per-term `Vec`: every word is a slice `(word_start, word_len)` inside a single
//! contiguous `letters: Vec<(ExprId, u32)>` buffer.

use std::hash::{Hash, Hasher};

use hashbrown::HashTable;
use rsym_core::{Arena, ArenaError, ExprId, ExprNode, num};
use rustc_hash::FxHasher;

#[derive(Copy, Clone, Debug)]
pub struct NcTerm {
    pub coeff: ExprId,
    pub word_start: u32,
    pub word_len: u32,
}

#[derive(Clone, Debug)]
pub struct NcPoly {
    pub terms: Vec<NcTerm>,
    pub letters: Vec<(ExprId, u32)>,
}

#[inline]
fn hash_word(word: &[(ExprId, u32)]) -> u64 {
    let mut h = FxHasher::default();
    word.len().hash(&mut h);
    for &(id, e) in word {
        id.hash(&mut h);
        e.hash(&mut h);
    }
    h.finish()
}

impl NcPoly {
    pub fn empty() -> Self {
        Self {
            terms: Vec::new(),
            letters: Vec::new(),
        }
    }

    pub fn from_scalar(coeff: ExprId, arena: &Arena) -> Self {
        if num::is_any_zero(arena, coeff) {
            return Self::empty();
        }
        Self {
            terms: vec![NcTerm {
                coeff,
                word_start: 0,
                word_len: 0,
            }],
            letters: Vec::new(),
        }
    }

    pub fn from_single_letter(coeff: ExprId, letter: ExprId, exp: u32) -> Self {
        if exp == 0 {
            return Self {
                terms: vec![NcTerm {
                    coeff,
                    word_start: 0,
                    word_len: 0,
                }],
                letters: Vec::new(),
            };
        }
        Self {
            terms: vec![NcTerm {
                coeff,
                word_start: 0,
                word_len: 1,
            }],
            letters: vec![(letter, exp)],
        }
    }

    #[inline]
    pub fn word(&self, t: NcTerm) -> &[(ExprId, u32)] {
        let s = t.word_start as usize;
        &self.letters[s..s + t.word_len as usize]
    }

    pub fn add(arena: &mut Arena, a: &Self, b: &Self) -> Result<Self, ArenaError> {
        let mut out = Self::empty();
        let mut table: HashTable<usize> = HashTable::new();
        let mut hashes: Vec<u64> = Vec::new();
        let mut scratch: Vec<(ExprId, u32)> = Vec::new();

        for src in [a, b] {
            for &t in &src.terms {
                scratch.clear();
                scratch.extend_from_slice(src.word(t));
                insert_nc_term(arena, &mut out, &mut table, &mut hashes, t.coeff, &scratch)?;
            }
        }
        out.terms.retain(|t| !num::is_any_zero(arena, t.coeff));
        Ok(out)
    }

    pub fn mul(arena: &mut Arena, a: &Self, b: &Self) -> Result<Self, ArenaError> {
        if a.terms.is_empty() || b.terms.is_empty() {
            return Ok(Self::empty());
        }
        let mut out = Self::empty();
        let mut table: HashTable<usize> = HashTable::new();
        let mut hashes: Vec<u64> = Vec::new();
        let mut scratch: Vec<(ExprId, u32)> = Vec::new();

        for &ta in &a.terms {
            let wa = a.word(ta);
            for &tb in &b.terms {
                let wb = b.word(tb);
                let c = arena.mul(ta.coeff, tb.coeff)?;
                if num::is_any_zero(arena, c) {
                    continue;
                }
                scratch.clear();
                scratch.reserve(wa.len() + wb.len());
                scratch.extend_from_slice(wa);
                if let Some(&(first_b, exp_b)) = wb.first() {
                    if let Some((last_a, exp_a)) = scratch.last_mut()
                        && *last_a == first_b
                    {
                        *exp_a += exp_b;
                        scratch.extend_from_slice(&wb[1..]);
                    } else {
                        scratch.extend_from_slice(wb);
                    }
                }
                insert_nc_term(arena, &mut out, &mut table, &mut hashes, c, &scratch)?;
            }
        }
        out.terms.retain(|t| !num::is_any_zero(arena, t.coeff));
        Ok(out)
    }

    /// Binary exponentiation for non-commutative polynomials (preserves exact word order!).
    pub fn pow(arena: &mut Arena, base: &Self, mut exp: u32) -> Result<Self, ArenaError> {
        if exp == 0 {
            let one = arena.intern_int(1)?;
            return Ok(Self::from_scalar(one, arena));
        }
        if exp == 1 || base.terms.is_empty() {
            return Ok(base.clone());
        }
        let one = arena.intern_int(1)?;
        let mut res = Self::from_scalar(one, arena);
        let mut b = base.clone();
        while exp > 0 {
            if (exp & 1) == 1 {
                res = Self::mul(arena, &res, &b)?;
            }
            exp >>= 1;
            if exp > 0 {
                b = Self::mul(arena, &b, &b)?;
            }
        }
        Ok(res)
    }

    /// Materializes back into `Arena` as a canonical `ExprId`.
    pub fn to_expr(&self, arena: &mut Arena) -> Result<ExprId, ArenaError> {
        if self.terms.is_empty() {
            return arena.intern_int(0);
        }
        let mut const_coeff = arena.intern_int(0)?;
        let mut pairs: Vec<(ExprId, ExprId)> = Vec::with_capacity(self.terms.len());

        for &t in &self.terms {
            if num::is_any_zero(arena, t.coeff) {
                continue;
            }
            let w = self.word(t);
            if w.is_empty() {
                if num::is_number(arena, t.coeff) {
                    const_coeff = num::num_add(arena, const_coeff, t.coeff)?;
                } else {
                    let one = arena.intern_int(1)?;
                    pairs.push((t.coeff, one));
                }
                continue;
            }
            let mut factors = Vec::with_capacity(w.len());
            for &(letter, e) in w {
                if e == 1 {
                    factors.push(letter);
                } else {
                    let e_id = arena.intern_int(e as i64)?;
                    factors.push(arena.pow(letter, e_id)?);
                }
            }
            let unit_word = if factors.len() == 1 {
                factors[0]
            } else {
                arena.mul_many(&factors)?
            };
            if num::is_number(arena, t.coeff) {
                pairs.push((unit_word, t.coeff));
            } else {
                let prod = arena.mul(t.coeff, unit_word)?;
                let one = arena.intern_int(1)?;
                pairs.push((prod, one));
            }
        }
        arena.add_weighted_pairs(const_coeff, &pairs)
    }

    /// Decomposes an `Arena` expression into an `NcPoly` (splitting commutative scalars
    /// from non-commutative letter words).
    pub fn from_expr(arena: &mut Arena, expr: ExprId) -> Result<Self, ArenaError> {
        if arena.is_commutative(expr) {
            return Ok(Self::from_scalar(expr, arena));
        }
        match *arena.node(expr) {
            ExprNode::Add { coeff, terms } => {
                let mut acc = Self::from_scalar(coeff, arena);
                let slice = arena.add_terms(terms).to_vec();
                for t in slice {
                    let sub = Self::from_expr(arena, t.term)?;
                    let c_poly = Self::from_scalar(t.coeff, arena);
                    let scaled = Self::mul(arena, &c_poly, &sub)?;
                    acc = Self::add(arena, &acc, &scaled)?;
                }
                Ok(acc)
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                let mut scalar_factors = vec![coeff];
                for p in arena.pow_terms(comm).to_vec() {
                    if num::is_exact_one(arena, p.exp) {
                        scalar_factors.push(p.base);
                    } else {
                        scalar_factors.push(arena.pow(p.base, p.exp)?);
                    }
                }
                let scalar = arena.mul_many(&scalar_factors)?;
                let nc_args = arena.expr_args(noncomm).to_vec();
                let mut acc = Self::from_scalar(scalar, arena);
                for nc in nc_args {
                    let factor = Self::from_expr(arena, nc)?;
                    acc = Self::mul(arena, &acc, &factor)?;
                }
                Ok(acc)
            }
            ExprNode::Pow { base, exp } => {
                if let Some(e) = num::as_i64(arena, exp)
                    && e >= 0
                    && let Ok(eu) = u32::try_from(e)
                {
                    if matches!(arena.node(base), ExprNode::Symbol(_)) {
                        let one = arena.intern_int(1)?;
                        return Ok(Self::from_single_letter(one, base, eu));
                    }
                    let bp = Self::from_expr(arena, base)?;
                    return Self::pow(arena, &bp, eu);
                }
                let one = arena.intern_int(1)?;
                Ok(Self::from_single_letter(one, expr, 1))
            }
            _ => {
                let one = arena.intern_int(1)?;
                Ok(Self::from_single_letter(one, expr, 1))
            }
        }
    }
}

fn insert_nc_term(
    arena: &mut Arena,
    out: &mut NcPoly,
    table: &mut HashTable<usize>,
    hashes: &mut Vec<u64>,
    coeff: ExprId,
    word: &[(ExprId, u32)],
) -> Result<(), ArenaError> {
    let h = hash_word(word);
    let terms = &out.terms;
    let letters = &out.letters;
    if let Some(&idx) = table.find(h, |&i| {
        let t = terms[i];
        let s = t.word_start as usize;
        &letters[s..s + t.word_len as usize] == word
    }) {
        let prev = out.terms[idx].coeff;
        out.terms[idx].coeff = arena.add(prev, coeff)?;
        return Ok(());
    }
    let idx = out.terms.len();
    if let Some(limit) = crate::bridge::arena_max_terms(arena)
        && idx >= limit
    {
        return Err(ArenaError::NodeBudgetExceeded { limit });
    }
    let start = out.letters.len() as u32;
    let len = word.len() as u32;
    out.letters.extend_from_slice(word);
    out.terms.push(NcTerm {
        coeff,
        word_start: start,
        word_len: len,
    });
    hashes.push(h);
    table.insert_unique(h, idx, |&i| hashes[i]);
    Ok(())
}
