use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;

use dashu_int::IBig;
use dashu_ratio::RBig;
use hashbrown::HashTable;
use rustc_hash::{FxHashMap, FxHasher};

use crate::assumptions::AssumptionBits;
use crate::error::ArenaError;
use crate::node::{
    AddTerm, BigIntId, BigRatId, ExprId, ExprMeta, ExprNode, FLAG_ATOM, FLAG_COMMUTATIVE,
    FLAG_HAS_FLOAT, FLAG_HAS_NONFINITE, FLAG_NUMBER, MathConst, PowTerm, SymId,
};

/// Symbol metadata stored in [`Arena::symbols`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymbolData {
    pub name: Box<str>,
    pub assumptions: AssumptionBits,
}

/// Hash-consed arena storing all symbolic expressions in flat pools.
///
/// Design invariants (ADR-001):
/// - No `Arc`, no per-node `Vec`, zero atomic overhead.
/// - Internal ordering of `Add.terms` and `Mul.comm` is strictly ascending `ExprId` (`O(1)`).
/// - `Arena::gc` NEVER runs inside `intern_*()` or internal algorithms; it runs ONLY at
///   top-level safepoints (e.g., PyO3 boundaries) or explicit user calls.
/// - `max_nodes` enforces a deterministic node budget (returning `ArenaError::NodeBudgetExceeded`
///   when inserting a *new* unique node past the limit; cache hits always succeed).
pub struct Arena {
    nodes: Vec<ExprNode>,
    meta: Vec<ExprMeta>,

    // Flat pools for variable-length node payloads (no per-node heap allocation).
    pub(crate) add_terms: Vec<AddTerm>,
    pub(crate) pow_terms: Vec<PowTerm>,
    pub(crate) expr_args: Vec<ExprId>,

    // Deduplicated big-number and symbol tables.
    big_ints: Vec<IBig>,
    big_int_map: FxHashMap<IBig, BigIntId>,
    big_rats: Vec<RBig>,
    big_rat_map: FxHashMap<RBig, BigRatId>,
    symbols: Vec<SymbolData>,
    sym_map: FxHashMap<(Box<str>, AssumptionBits), SymId>,

    // Keyless hash-consing table indexing directly into `nodes`.
    intern_table: HashTable<ExprId>,

    // Optional deterministic node budget for OOM-safe execution.
    max_nodes: Option<usize>,
}

impl Default for Arena {
    fn default() -> Self {
        Self::new()
    }
}

impl Arena {
    pub fn new() -> Self {
        Self::with_max_nodes(None)
    }

    pub fn with_max_nodes(max_nodes: Option<usize>) -> Self {
        Self {
            nodes: Vec::new(),
            meta: Vec::new(),
            add_terms: Vec::new(),
            pow_terms: Vec::new(),
            expr_args: Vec::new(),
            big_ints: Vec::new(),
            big_int_map: FxHashMap::default(),
            big_rats: Vec::new(),
            big_rat_map: FxHashMap::default(),
            symbols: Vec::new(),
            sym_map: FxHashMap::default(),
            intern_table: HashTable::new(),
            max_nodes,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn max_nodes(&self) -> Option<usize> {
        self.max_nodes
    }

    #[inline]
    pub fn set_max_nodes(&mut self, max_nodes: Option<usize>) {
        self.max_nodes = max_nodes;
    }

    #[inline]
    pub fn node(&self, id: ExprId) -> &ExprNode {
        &self.nodes[id.index()]
    }

    #[inline]
    pub fn meta(&self, id: ExprId) -> ExprMeta {
        self.meta[id.index()]
    }

    #[inline]
    pub fn symbol_data(&self, id: SymId) -> &SymbolData {
        &self.symbols[id.0 as usize]
    }

    #[inline]
    pub fn big_int(&self, id: BigIntId) -> &IBig {
        &self.big_ints[id.0 as usize]
    }

    #[inline]
    pub fn big_rat(&self, id: BigRatId) -> &RBig {
        &self.big_rats[id.0 as usize]
    }

    #[inline]
    pub fn is_commutative(&self, id: ExprId) -> bool {
        self.meta[id.index()].is_commutative()
    }

    #[inline]
    fn check_budget(&self) -> Result<(), ArenaError> {
        if let Some(limit) = self.max_nodes
            && self.nodes.len() >= limit
        {
            return Err(ArenaError::NodeBudgetExceeded { limit });
        }
        Ok(())
    }

    #[inline]
    fn hash_node(node: &ExprNode) -> u64 {
        let mut h = FxHasher::default();
        node.hash(&mut h);
        h.finish()
    }

    /// Inserts an atom/fixed-size node if not already interned, checking `max_nodes`
    /// ONLY on cache misses so existing handles remain retrievable at budget.
    fn intern_raw(&mut self, node: ExprNode, flags: u32, ops: u32) -> Result<ExprId, ArenaError> {
        let hash = Self::hash_node(&node);
        let nodes = &self.nodes;
        if let Some(&existing) = self.intern_table.find(hash, |&id| nodes[id.index()] == node) {
            return Ok(existing);
        }

        self.check_budget()?;
        let id = ExprId::from_index(self.nodes.len());
        self.nodes.push(node);
        self.meta.push(ExprMeta::new(hash, flags, ops));
        let nodes_ref = &self.nodes;
        let meta_ref = &self.meta;
        self.intern_table
            .insert_unique(hash, id, |&other| meta_ref[other.index()].hash);
        debug_assert_eq!(nodes_ref[id.index()], node);
        Ok(id)
    }

    #[inline]
    pub fn intern_int(&mut self, value: i64) -> Result<ExprId, ArenaError> {
        let flags = FLAG_COMMUTATIVE | FLAG_NUMBER | FLAG_ATOM;
        self.intern_raw(ExprNode::Int(value), flags, 0)
    }

    pub fn intern_big_int(&mut self, value: IBig) -> Result<ExprId, ArenaError> {
        if let Ok(small) = i64::try_from(&value) {
            return self.intern_int(small);
        }
        let flags = FLAG_COMMUTATIVE | FLAG_NUMBER | FLAG_ATOM;
        if let Some(&sym) = self.big_int_map.get(&value) {
            return self.intern_raw(ExprNode::BigInt(sym), flags, 0);
        }
        self.check_budget()?;
        let id = BigIntId(u32::try_from(self.big_ints.len()).expect("big_int table overflow"));
        self.big_ints.push(value.clone());
        self.big_int_map.insert(value, id);
        self.intern_raw(ExprNode::BigInt(id), flags, 0)
    }

    /// Interns a rational number `num / den` in canonical lowest terms (`den >= 2`, positive).
    ///
    /// Reduces to `Int` when `den` divides `num`, and promotes safely to `BigInt`/`BigRat`
    /// on `i64::MIN` sign negation overflow.
    pub fn intern_rat(&mut self, num: i64, den: i64) -> Result<ExprId, ArenaError> {
        if den == 0 {
            return Err(ArenaError::DivisionByZero);
        }
        if num == 0 {
            return self.intern_int(0);
        }

        let mut n = num as i128;
        let mut d = den as i128;
        if d < 0 {
            n = -n;
            d = -d;
        }
        let g = gcd_u128(n.unsigned_abs(), d as u128) as i128;
        n /= g;
        d /= g;

        if d == 1 {
            return if let Ok(small) = i64::try_from(n) {
                self.intern_int(small)
            } else {
                self.intern_big_int(IBig::from(n))
            };
        }

        if let (Ok(small_n), Ok(small_d)) = (i64::try_from(n), u64::try_from(d)) {
            let nz_d = NonZeroU64::new(small_d).expect("d >= 2");
            let flags = FLAG_COMMUTATIVE | FLAG_NUMBER | FLAG_ATOM;
            return self.intern_raw(
                ExprNode::Rat {
                    num: small_n,
                    den: nz_d,
                },
                flags,
                0,
            );
        }

        self.intern_big_rat(RBig::from_parts(IBig::from(n), (d as u128).into()))
    }

    pub fn intern_big_rat(&mut self, value: RBig) -> Result<ExprId, ArenaError> {
        let num = value.numerator();
        let den = value.denominator();
        if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(den)) {
            return self.intern_rat(n, d);
        }
        if den == &1u8.into() {
            return self.intern_big_int(num.clone());
        }
        let flags = FLAG_COMMUTATIVE | FLAG_NUMBER | FLAG_ATOM;
        if let Some(&id) = self.big_rat_map.get(&value) {
            return self.intern_raw(ExprNode::BigRat(id), flags, 0);
        }
        self.check_budget()?;
        let id = BigRatId(u32::try_from(self.big_rats.len()).expect("big_rat table overflow"));
        self.big_rats.push(value.clone());
        self.big_rat_map.insert(value, id);
        self.intern_raw(ExprNode::BigRat(id), flags, 0)
    }

    /// Interns an IEEE-754 `f64` with strict canonicalization (ADR-001 Rev 5):
    /// - Any `NaN` payload -> `Const(MathConst::NaN)`
    /// - `+inf` -> `Const(MathConst::Inf)`
    /// - `-inf` -> `Const(MathConst::NegInf)`
    /// - `-0.0` and `+0.0` -> `Float64(0.0_f64.to_bits())`
    pub fn intern_float64(&mut self, value: f64) -> Result<ExprId, ArenaError> {
        if value.is_nan() {
            return self.intern_const(MathConst::NaN);
        }
        if value == f64::INFINITY {
            return self.intern_const(MathConst::Inf);
        }
        if value == f64::NEG_INFINITY {
            return self.intern_const(MathConst::NegInf);
        }
        let canonical = if value == 0.0 { 0.0_f64 } else { value };
        let flags = FLAG_COMMUTATIVE | FLAG_NUMBER | FLAG_ATOM | FLAG_HAS_FLOAT;
        self.intern_raw(ExprNode::Float64(canonical.to_bits()), flags, 0)
    }

    pub fn intern_const(&mut self, c: MathConst) -> Result<ExprId, ArenaError> {
        let mut flags = FLAG_COMMUTATIVE | FLAG_ATOM;
        if c.is_nonfinite() {
            flags |= FLAG_HAS_NONFINITE;
        }
        self.intern_raw(ExprNode::Const(c), flags, 0)
    }

    pub fn intern_symbol(
        &mut self,
        name: &str,
        assumptions: AssumptionBits,
    ) -> Result<ExprId, ArenaError> {
        let mut flags = FLAG_ATOM;
        if assumptions.is_commutative() {
            flags |= FLAG_COMMUTATIVE;
        }

        let key = (Box::<str>::from(name), assumptions);
        if let Some(&sym_id) = self.sym_map.get(&key) {
            return self.intern_raw(ExprNode::Symbol(sym_id), flags, 0);
        }

        self.check_budget()?;
        let sym_id = SymId(u32::try_from(self.symbols.len()).expect("symbol table overflow"));
        self.symbols.push(SymbolData {
            name: key.0.clone(),
            assumptions,
        });
        self.sym_map.insert(key, sym_id);
        self.intern_raw(ExprNode::Symbol(sym_id), flags, 0)
    }

    /// Formats an expression in a SymPy-compatible canonical string representation.
    ///
    /// Note: Compound node printing (`Add`/`Mul`/`Pow`/`Fn`) will apply `default_sort_key`
    /// only here, never inside internal arena storage.
    pub fn display_expr(&self, id: ExprId) -> String {
        match *self.node(id) {
            ExprNode::Int(v) => v.to_string(),
            ExprNode::Rat { num, den } => format!("{num}/{den}"),
            ExprNode::BigInt(bid) => self.big_int(bid).to_string(),
            ExprNode::BigRat(rid) => {
                let r = self.big_rat(rid);
                format!("{}/{}", r.numerator(), r.denominator())
            }
            ExprNode::Float64(bits) => {
                let v = f64::from_bits(bits);
                format!("{v:?}")
            }
            ExprNode::Const(c) => c.sympy_name().to_string(),
            ExprNode::Symbol(sid) => self.symbol_data(sid).name.to_string(),
            ExprNode::Add { .. }
            | ExprNode::Mul { .. }
            | ExprNode::Pow { .. }
            | ExprNode::UnaryFn { .. }
            | ExprNode::NaryFn { .. } => {
                unreachable!("compound expression formatting lands in Week 1 Days 3-7")
            }
        }
    }
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_invariants() {
        assert_eq!(std::mem::size_of::<ExprId>(), 4);
        assert_eq!(std::mem::size_of::<Option<ExprId>>(), 4);
        assert_eq!(std::mem::size_of::<ExprNode>(), 24);
        assert_eq!(std::mem::size_of::<ExprMeta>(), 16);
    }

    #[test]
    fn hash_consing_deduplicates() {
        let mut arena = Arena::new();
        let a = arena.intern_int(42).unwrap();
        let b = arena.intern_int(42).unwrap();
        assert_eq!(a, b);
        assert_eq!(arena.len(), 1);

        let x_comm = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let x_comm2 = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let x_noncomm = arena
            .intern_symbol(
                "x",
                AssumptionBits::default_symbol().with_commutative(crate::TriBool::False),
            )
            .unwrap();
        assert_eq!(x_comm, x_comm2);
        assert_ne!(x_comm, x_noncomm);
        assert!(arena.is_commutative(x_comm));
        assert!(!arena.is_commutative(x_noncomm));
    }

    #[test]
    fn float64_canonicalization() {
        let mut arena = Arena::new();
        let pzero = arena.intern_float64(0.0).unwrap();
        let nzero = arena.intern_float64(-0.0).unwrap();
        assert_eq!(pzero, nzero);
        assert_eq!(*arena.node(pzero), ExprNode::Float64(0.0_f64.to_bits()));

        let nan_a = arena.intern_float64(f64::NAN).unwrap();
        let nan_b = arena
            .intern_float64(f64::from_bits(0x7ff8_0000_0000_0042))
            .unwrap();
        let nan_c = arena.intern_const(MathConst::NaN).unwrap();
        assert_eq!(nan_a, nan_b);
        assert_eq!(nan_b, nan_c);

        assert_eq!(
            arena.intern_float64(f64::INFINITY).unwrap(),
            arena.intern_const(MathConst::Inf).unwrap()
        );
        assert_eq!(
            arena.intern_float64(f64::NEG_INFINITY).unwrap(),
            arena.intern_const(MathConst::NegInf).unwrap()
        );
    }

    #[test]
    fn rat_normalization_and_i64_min_edge_case() {
        let mut arena = Arena::new();
        assert_eq!(
            arena.intern_rat(1, 0),
            Err(ArenaError::DivisionByZero)
        );
        assert_eq!(
            arena.intern_rat(6, 3).unwrap(),
            arena.intern_int(2).unwrap()
        );
        assert_eq!(
            arena.intern_rat(-4, -6).unwrap(),
            arena.intern_rat(2, 3).unwrap()
        );
        assert_eq!(
            arena.intern_rat(2, -3).unwrap(),
            arena.intern_rat(-2, 3).unwrap()
        );
        // i64::MIN / -1 overflows i64 -> must promote cleanly to BigInt(2^63).
        let big = arena.intern_rat(i64::MIN, -1).unwrap();
        assert!(matches!(arena.node(big), ExprNode::BigInt(_)));
        assert_eq!(arena.display_expr(big), "9223372036854775808");

        // BigInt fitting in i64 demotes back to Int.
        let small = arena.intern_big_int(IBig::from(12345_i64)).unwrap();
        assert_eq!(small, arena.intern_int(12345).unwrap());
    }

    #[test]
    fn max_nodes_budget_allows_cache_hit() {
        let mut arena = Arena::with_max_nodes(Some(2));
        let a = arena.intern_int(1).unwrap();
        let _b = arena.intern_int(2).unwrap();
        assert_eq!(arena.len(), 2);

        // Cache hit still succeeds when at budget.
        assert_eq!(arena.intern_int(1).unwrap(), a);
        // New unique node fails deterministically.
        assert_eq!(
            arena.intern_int(3),
            Err(ArenaError::NodeBudgetExceeded { limit: 2 })
        );
        assert_eq!(arena.len(), 2);
    }
}
