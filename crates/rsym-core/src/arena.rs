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
    FLAG_HAS_FLOAT, FLAG_HAS_NONFINITE, FLAG_NUMBER, FuncId, MathConst, NaryOp, PowTerm, Span,
    SymId,
};

const TAG_INT: u8 = 1;
const TAG_RAT: u8 = 2;
const TAG_BIGINT: u8 = 3;
const TAG_BIGRAT: u8 = 4;
const TAG_FLOAT64: u8 = 5;
const TAG_CONST: u8 = 6;
const TAG_SYMBOL: u8 = 7;
const TAG_ADD: u8 = 8;
const TAG_MUL: u8 = 9;
const TAG_POW: u8 = 10;
const TAG_UNARY_FN: u8 = 11;
const TAG_NARY_FN: u8 = 12;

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
/// - `scratch_*` buffers are reused across `Add`/`Mul` construction and probed BEFORE
///   pushing to the permanent flat pools so hash-consing cache hits cause ZERO pool growth.
/// - `max_nodes` enforces a deterministic node budget (returning `ArenaError::NodeBudgetExceeded`
///   when inserting a *new* unique node past the limit; cache hits always succeed).
pub struct Arena {
    pub(crate) nodes: Vec<ExprNode>,
    pub(crate) meta: Vec<ExprMeta>,

    // Permanent flat pools for variable-length node payloads (no per-node heap allocation).
    pub(crate) add_terms: Vec<AddTerm>,
    pub(crate) pow_terms: Vec<PowTerm>,
    pub(crate) expr_args: Vec<ExprId>,

    // Reusable stack-framed scratch buffers: probed BEFORE extending permanent pools.
    pub(crate) scratch_add: Vec<AddTerm>,
    pub(crate) scratch_pow: Vec<PowTerm>,
    pub(crate) scratch_args: Vec<ExprId>,

    // Deduplicated big-number and symbol tables.
    pub(crate) big_ints: Vec<IBig>,
    pub(crate) big_int_map: FxHashMap<IBig, BigIntId>,
    pub(crate) big_rats: Vec<RBig>,
    pub(crate) big_rat_map: FxHashMap<RBig, BigRatId>,
    pub(crate) symbols: Vec<SymbolData>,
    pub(crate) sym_map: FxHashMap<(Box<str>, AssumptionBits), SymId>,
    // Pinned table of undefined/user function names (`y(x)`, `f(x, t)`).
    pub(crate) funcs: Vec<Box<str>>,
    pub(crate) func_map: FxHashMap<Box<str>, FuncId>,

    // Keyless hash-consing table indexing directly into `nodes`.
    pub(crate) intern_table: HashTable<ExprId>,

    // Optional deterministic node & pool entry budgets for OOM-safe execution.
    max_nodes: Option<usize>,
    max_pool_entries: Option<usize>,
}

impl Default for Arena {
    fn default() -> Self {
        Self::new()
    }
}

impl Arena {
    pub fn new() -> Self {
        Self::with_limits(None, None)
    }

    pub fn with_max_nodes(max_nodes: Option<usize>) -> Self {
        Self::with_limits(max_nodes, max_nodes.map(|n| n.saturating_mul(8)))
    }

    pub fn with_limits(max_nodes: Option<usize>, max_pool_entries: Option<usize>) -> Self {
        Self {
            nodes: Vec::new(),
            meta: Vec::new(),
            add_terms: Vec::new(),
            pow_terms: Vec::new(),
            expr_args: Vec::new(),
            scratch_add: Vec::new(),
            scratch_pow: Vec::new(),
            scratch_args: Vec::new(),
            big_ints: Vec::new(),
            big_int_map: FxHashMap::default(),
            big_rats: Vec::new(),
            big_rat_map: FxHashMap::default(),
            symbols: Vec::new(),
            sym_map: FxHashMap::default(),
            funcs: Vec::new(),
            func_map: FxHashMap::default(),
            intern_table: HashTable::new(),
            max_nodes,
            max_pool_entries,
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

    /// Returns permanent flat pool lengths: `(add_terms, pow_terms, expr_args)`.
    #[inline]
    pub fn pool_lens(&self) -> (usize, usize, usize) {
        (self.add_terms.len(), self.pow_terms.len(), self.expr_args.len())
    }

    /// Returns deduplicated big-number table lengths: `(big_ints, big_rats)`.
    #[inline]
    pub fn big_pool_lens(&self) -> (usize, usize) {
        (self.big_ints.len(), self.big_rats.len())
    }

    /// Returns total entries across all permanent flat pools.
    #[inline]
    pub fn pool_total(&self) -> usize {
        self.add_terms
            .len()
            .saturating_add(self.pow_terms.len())
            .saturating_add(self.expr_args.len())
    }

    /// Returns current reusable scratch buffer lengths (must be `(0, 0, 0)` at rest).
    #[inline]
    pub fn scratch_lens(&self) -> (usize, usize, usize) {
        (self.scratch_add.len(), self.scratch_pow.len(), self.scratch_args.len())
    }

    #[inline]
    pub fn max_nodes(&self) -> Option<usize> {
        self.max_nodes
    }

    #[inline]
    pub fn max_pool_entries(&self) -> Option<usize> {
        self.max_pool_entries
    }

    #[inline]
    pub fn set_max_nodes(&mut self, max_nodes: Option<usize>) {
        self.max_nodes = max_nodes;
    }

    #[inline]
    pub fn set_max_pool_entries(&mut self, max_pool_entries: Option<usize>) {
        self.max_pool_entries = max_pool_entries;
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
    pub fn add_terms(&self, span: Span) -> &[AddTerm] {
        &self.add_terms[span.range()]
    }

    #[inline]
    pub fn pow_terms(&self, span: Span) -> &[PowTerm] {
        &self.pow_terms[span.range()]
    }

    #[inline]
    pub fn expr_args(&self, span: Span) -> &[ExprId] {
        &self.expr_args[span.range()]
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
    fn check_budget(&self, extra_nodes: usize, extra_pool: usize) -> Result<(), ArenaError> {
        if let Some(limit) = self.max_nodes
            && self.nodes.len().saturating_add(extra_nodes) > limit
        {
            return Err(ArenaError::NodeBudgetExceeded { limit });
        }
        if let Some(limit) = self.max_pool_entries
            && self.pool_total().saturating_add(extra_pool) > limit
        {
            return Err(ArenaError::PoolBudgetExceeded { limit });
        }
        Ok(())
    }

    /// Content-based structural hash for fixed-size nodes (never hashes pool `Span` offsets).
    #[inline]
    pub(crate) fn hash_fixed_node(node: &ExprNode) -> u64 {
        let mut h = FxHasher::default();
        match *node {
            ExprNode::Int(v) => {
                TAG_INT.hash(&mut h);
                v.hash(&mut h);
            }
            ExprNode::Rat { num, den } => {
                TAG_RAT.hash(&mut h);
                num.hash(&mut h);
                den.hash(&mut h);
            }
            ExprNode::BigInt(id) => {
                TAG_BIGINT.hash(&mut h);
                id.hash(&mut h);
            }
            ExprNode::BigRat(id) => {
                TAG_BIGRAT.hash(&mut h);
                id.hash(&mut h);
            }
            ExprNode::Float64(bits) => {
                TAG_FLOAT64.hash(&mut h);
                bits.hash(&mut h);
            }
            ExprNode::Const(c) => {
                TAG_CONST.hash(&mut h);
                c.hash(&mut h);
            }
            ExprNode::Symbol(sid) => {
                TAG_SYMBOL.hash(&mut h);
                sid.hash(&mut h);
            }
            ExprNode::Pow { base, exp } => {
                TAG_POW.hash(&mut h);
                base.hash(&mut h);
                exp.hash(&mut h);
            }
            ExprNode::UnaryFn { op, arg } => {
                TAG_UNARY_FN.hash(&mut h);
                op.hash(&mut h);
                arg.hash(&mut h);
            }
            ExprNode::Add { .. } | ExprNode::Mul { .. } | ExprNode::NaryFn { .. } => {
                unreachable!("variable-length nodes must use content hash helpers")
            }
        }
        h.finish()
    }

    #[inline]
    pub(crate) fn hash_add(coeff: ExprId, terms: &[AddTerm]) -> u64 {
        let mut h = FxHasher::default();
        TAG_ADD.hash(&mut h);
        coeff.hash(&mut h);
        terms.len().hash(&mut h);
        for t in terms {
            t.term.hash(&mut h);
            t.coeff.hash(&mut h);
        }
        h.finish()
    }

    #[inline]
    pub(crate) fn hash_mul(coeff: ExprId, comm: &[PowTerm], noncomm: &[ExprId]) -> u64 {
        let mut h = FxHasher::default();
        TAG_MUL.hash(&mut h);
        coeff.hash(&mut h);
        comm.len().hash(&mut h);
        for p in comm {
            p.base.hash(&mut h);
            p.exp.hash(&mut h);
        }
        noncomm.len().hash(&mut h);
        for nc in noncomm {
            nc.hash(&mut h);
        }
        h.finish()
    }

    #[inline]
    pub(crate) fn hash_nary(op: NaryOp, args: &[ExprId]) -> u64 {
        let mut h = FxHasher::default();
        TAG_NARY_FN.hash(&mut h);
        op.hash(&mut h);
        args.len().hash(&mut h);
        for a in args {
            a.hash(&mut h);
        }
        h.finish()
    }

    /// Inserts a fixed-size node if not already interned, checking `max_nodes`
    /// ONLY on cache misses so existing handles remain retrievable at budget.
    fn intern_fixed(&mut self, node: ExprNode, flags: u32, ops: u32) -> Result<ExprId, ArenaError> {
        let hash = Self::hash_fixed_node(&node);
        let nodes = &self.nodes;
        if let Some(&existing) = self.intern_table.find(hash, |&id| nodes[id.index()] == node) {
            return Ok(existing);
        }

        self.check_budget(1, 0)?;
        let id = ExprId::try_from_index(self.nodes.len())?;
        self.nodes.push(node);
        self.meta.push(ExprMeta::new(hash, flags, ops));
        let meta_ref = &self.meta;
        self.intern_table
            .insert_unique(hash, id, |&other| meta_ref[other.index()].hash);
        Ok(id)
    }

    /// Interns an `Add` node from `self.scratch_add[mark..]`.
    ///
    /// Guarantees:
    /// - `self.scratch_add` is ALWAYS truncated back to `mark` on every exit path.
    /// - `self.add_terms` is extended ONLY on a hash-table cache miss (zero pool leak!).
    pub(crate) fn intern_add_from_scratch(
        &mut self,
        coeff: ExprId,
        mark: usize,
    ) -> Result<ExprId, ArenaError> {
        let hash = Self::hash_add(coeff, &self.scratch_add[mark..]);

        debug_assert!(!self.scratch_add[mark..].is_empty());
        debug_assert!(
            self.check_add_slice_invariants(coeff, &self.scratch_add[mark..])
                .is_ok(),
            "Add invariant violated: {:?}",
            self.check_add_slice_invariants(coeff, &self.scratch_add[mark..])
        );

        let nodes = &self.nodes;
        let add_pool = &self.add_terms;
        let scratch = &self.scratch_add[mark..];
        if let Some(&existing) = self.intern_table.find(hash, |&id| {
            matches!(
                nodes[id.index()],
                ExprNode::Add { coeff: c, terms }
                    if c == coeff && &add_pool[terms.range()] == scratch
            )
        }) {
            self.scratch_add.truncate(mark);
            return Ok(existing);
        }

        let extra_pool = self.scratch_add.len() - mark;
        if let Err(err) = self.check_budget(1, extra_pool) {
            self.scratch_add.truncate(mark);
            return Err(err);
        }

        let start = match u32::try_from(self.add_terms.len()) {
            Ok(v) => v,
            Err(_) => {
                self.scratch_add.truncate(mark);
                return Err(ArenaError::PoolOverflow);
            }
        };
        let len = match u32::try_from(extra_pool) {
            Ok(v) => v,
            Err(_) => {
                self.scratch_add.truncate(mark);
                return Err(ArenaError::PoolOverflow);
            }
        };
        let id = match ExprId::try_from_index(self.nodes.len()) {
            Ok(v) => v,
            Err(err) => {
                self.scratch_add.truncate(mark);
                return Err(err);
            }
        };
        self.add_terms.extend_from_slice(&self.scratch_add[mark..]);
        self.scratch_add.truncate(mark);

        let span = Span { start, len };
        let coeff_meta = self.meta[coeff.index()];
        let mut all_comm = coeff_meta.is_commutative();
        let mut has_float = coeff_meta.has_float();
        let mut has_nonfinite = coeff_meta.has_nonfinite();
        let mut ops = len.saturating_sub(1);
        if !matches!(self.nodes[coeff.index()], ExprNode::Int(0)) {
            ops = ops.saturating_add(1);
        }
        for t in &self.add_terms[span.range()] {
            let tm = self.meta[t.term.index()];
            let cm = self.meta[t.coeff.index()];
            all_comm &= tm.is_commutative();
            has_float |= tm.has_float() | cm.has_float();
            has_nonfinite |= tm.has_nonfinite() | cm.has_nonfinite();
            ops = ops.saturating_add(tm.ops);
            if !matches!(self.nodes[t.coeff.index()], ExprNode::Int(1)) {
                ops = ops.saturating_add(1);
            }
        }
        let mut flags = 0;
        if all_comm {
            flags |= FLAG_COMMUTATIVE;
        }
        if has_float {
            flags |= FLAG_HAS_FLOAT;
        }
        if has_nonfinite {
            flags |= FLAG_HAS_NONFINITE;
        }

        self.nodes.push(ExprNode::Add { coeff, terms: span });
        self.meta.push(ExprMeta::new(hash, flags, ops));
        let meta_ref = &self.meta;
        self.intern_table
            .insert_unique(hash, id, |&other| meta_ref[other.index()].hash);
        Ok(id)
    }

    /// Interns a `Mul` node from `self.scratch_pow[pow_mark..]` and `self.scratch_args[args_mark..]`.
    ///
    /// Guarantees:
    /// - Both scratch buffers are ALWAYS truncated back to their marks on every exit path.
    /// - Permanent pools (`pow_terms`, `expr_args`) are extended ONLY on cache miss!
    pub(crate) fn intern_mul_from_scratch(
        &mut self,
        coeff: ExprId,
        pow_mark: usize,
        args_mark: usize,
    ) -> Result<ExprId, ArenaError> {
        let hash = Self::hash_mul(
            coeff,
            &self.scratch_pow[pow_mark..],
            &self.scratch_args[args_mark..],
        );

        debug_assert!(
            self.check_mul_slice_invariants(
                coeff,
                &self.scratch_pow[pow_mark..],
                &self.scratch_args[args_mark..],
            )
            .is_ok(),
            "Mul invariant violated: {:?}",
            self.check_mul_slice_invariants(
                coeff,
                &self.scratch_pow[pow_mark..],
                &self.scratch_args[args_mark..],
            )
        );

        let nodes = &self.nodes;
        let pow_pool = &self.pow_terms;
        let arg_pool = &self.expr_args;
        let s_pow = &self.scratch_pow[pow_mark..];
        let s_nc = &self.scratch_args[args_mark..];
        if let Some(&existing) = self.intern_table.find(hash, |&id| {
            matches!(
                nodes[id.index()],
                ExprNode::Mul { coeff: c, comm, noncomm }
                    if c == coeff
                        && &pow_pool[comm.range()] == s_pow
                        && &arg_pool[noncomm.range()] == s_nc
            )
        }) {
            self.scratch_pow.truncate(pow_mark);
            self.scratch_args.truncate(args_mark);
            return Ok(existing);
        }

        let comm_len = self.scratch_pow.len() - pow_mark;
        let nc_len = self.scratch_args.len() - args_mark;
        if let Err(err) = self.check_budget(1, comm_len.saturating_add(nc_len)) {
            self.scratch_pow.truncate(pow_mark);
            self.scratch_args.truncate(args_mark);
            return Err(err);
        }

        let id = match ExprId::try_from_index(self.nodes.len()) {
            Ok(v) => v,
            Err(err) => {
                self.scratch_pow.truncate(pow_mark);
                self.scratch_args.truncate(args_mark);
                return Err(err);
            }
        };
        let comm_span = if comm_len == 0 {
            Span::EMPTY
        } else {
            let (Ok(start), Ok(len)) = (
                u32::try_from(self.pow_terms.len()),
                u32::try_from(comm_len),
            ) else {
                self.scratch_pow.truncate(pow_mark);
                self.scratch_args.truncate(args_mark);
                return Err(ArenaError::PoolOverflow);
            };
            Span { start, len }
        };
        let nc_span = if nc_len == 0 {
            Span::EMPTY
        } else {
            let (Ok(start), Ok(len)) = (
                u32::try_from(self.expr_args.len()),
                u32::try_from(nc_len),
            ) else {
                self.scratch_pow.truncate(pow_mark);
                self.scratch_args.truncate(args_mark);
                return Err(ArenaError::PoolOverflow);
            };
            Span { start, len }
        };
        if comm_len > 0 {
            self.pow_terms
                .extend_from_slice(&self.scratch_pow[pow_mark..]);
        }
        if nc_len > 0 {
            self.expr_args
                .extend_from_slice(&self.scratch_args[args_mark..]);
        }
        self.scratch_pow.truncate(pow_mark);
        self.scratch_args.truncate(args_mark);

        let coeff_meta = self.meta[coeff.index()];
        let all_comm = nc_span.is_empty();
        let mut has_float = coeff_meta.has_float();
        let mut has_nonfinite = coeff_meta.has_nonfinite();
        let factor_count = comm_span.len + nc_span.len;
        let mut ops = factor_count.saturating_sub(1);
        if !matches!(self.nodes[coeff.index()], ExprNode::Int(1)) {
            ops = ops.saturating_add(1);
        }
        for p in &self.pow_terms[comm_span.range()] {
            let bm = self.meta[p.base.index()];
            let em = self.meta[p.exp.index()];
            has_float |= bm.has_float() | em.has_float();
            has_nonfinite |= bm.has_nonfinite() | em.has_nonfinite();
            ops = ops.saturating_add(bm.ops);
            if !matches!(self.nodes[p.exp.index()], ExprNode::Int(1)) {
                ops = ops.saturating_add(1).saturating_add(em.ops);
            }
        }
        for &nc in &self.expr_args[nc_span.range()] {
            let nm = self.meta[nc.index()];
            has_float |= nm.has_float();
            has_nonfinite |= nm.has_nonfinite();
            ops = ops.saturating_add(nm.ops);
        }
        let mut flags = 0;
        if all_comm {
            flags |= FLAG_COMMUTATIVE;
        }
        if has_float {
            flags |= FLAG_HAS_FLOAT;
        }
        if has_nonfinite {
            flags |= FLAG_HAS_NONFINITE;
        }

        self.nodes.push(ExprNode::Mul {
            coeff,
            comm: comm_span,
            noncomm: nc_span,
        });
        self.meta.push(ExprMeta::new(hash, flags, ops));
        let meta_ref = &self.meta;
        self.intern_table
            .insert_unique(hash, id, |&other| meta_ref[other.index()].hash);
        Ok(id)
    }

    pub(crate) fn intern_pow_raw(&mut self, base: ExprId, exp: ExprId) -> Result<ExprId, ArenaError> {
        debug_assert!(!matches!(
            self.nodes[exp.index()],
            ExprNode::Int(0) | ExprNode::Int(1)
        ));
        let bm = self.meta[base.index()];
        let em = self.meta[exp.index()];
        let mut flags = 0;
        if bm.is_commutative() && em.is_commutative() {
            flags |= FLAG_COMMUTATIVE;
        }
        if bm.has_float() || em.has_float() {
            flags |= FLAG_HAS_FLOAT;
        }
        if bm.has_nonfinite() || em.has_nonfinite() {
            flags |= FLAG_HAS_NONFINITE;
        }
        let ops = 1u32.saturating_add(bm.ops).saturating_add(em.ops);
        self.intern_fixed(ExprNode::Pow { base, exp }, flags, ops)
    }

    pub(crate) fn intern_unary_fn_raw(
        &mut self,
        op: crate::node::UnaryOp,
        arg: ExprId,
    ) -> Result<ExprId, ArenaError> {
        let am = self.meta[arg.index()];
        let mut flags = 0;
        if am.is_commutative() {
            flags |= FLAG_COMMUTATIVE;
        }
        if am.has_float() {
            flags |= FLAG_HAS_FLOAT;
        }
        if am.has_nonfinite() {
            flags |= FLAG_HAS_NONFINITE;
        }
        let ops = 1u32.saturating_add(am.ops);
        self.intern_fixed(ExprNode::UnaryFn { op, arg }, flags, ops)
    }

    /// Interns an `NaryFn` node from `self.scratch_args[args_mark..]`.
    /// Always truncates `self.scratch_args` back to `args_mark` on every exit path.
    pub(crate) fn intern_nary_fn_from_scratch(
        &mut self,
        op: NaryOp,
        args_mark: usize,
    ) -> Result<ExprId, ArenaError> {
        let hash = Self::hash_nary(op, &self.scratch_args[args_mark..]);
        let nodes = &self.nodes;
        let arg_pool = &self.expr_args;
        let scratch = &self.scratch_args[args_mark..];
        if let Some(&existing) = self.intern_table.find(hash, |&id| {
            matches!(
                nodes[id.index()],
                ExprNode::NaryFn { op: o, args } if o == op && &arg_pool[args.range()] == scratch
            )
        }) {
            self.scratch_args.truncate(args_mark);
            return Ok(existing);
        }

        let extra_pool = self.scratch_args.len() - args_mark;
        if let Err(err) = self.check_budget(1, extra_pool) {
            self.scratch_args.truncate(args_mark);
            return Err(err);
        }
        let id = match ExprId::try_from_index(self.nodes.len()) {
            Ok(v) => v,
            Err(err) => {
                self.scratch_args.truncate(args_mark);
                return Err(err);
            }
        };
        let (Ok(start), Ok(len)) = (
            u32::try_from(self.expr_args.len()),
            u32::try_from(extra_pool),
        ) else {
            self.scratch_args.truncate(args_mark);
            return Err(ArenaError::PoolOverflow);
        };
        self.expr_args
            .extend_from_slice(&self.scratch_args[args_mark..]);
        self.scratch_args.truncate(args_mark);

        let span = Span { start, len };
        let mut all_comm = true;
        let mut has_float = false;
        let mut has_nonfinite = false;
        let mut ops = 1u32;
        for &a in &self.expr_args[span.range()] {
            let am = self.meta[a.index()];
            all_comm &= am.is_commutative();
            has_float |= am.has_float();
            has_nonfinite |= am.has_nonfinite();
            ops = ops.saturating_add(am.ops);
        }
        let mut flags = 0;
        if all_comm {
            flags |= FLAG_COMMUTATIVE;
        }
        if has_float {
            flags |= FLAG_HAS_FLOAT;
        }
        if has_nonfinite {
            flags |= FLAG_HAS_NONFINITE;
        }

        self.nodes.push(ExprNode::NaryFn { op, args: span });
        self.meta.push(ExprMeta::new(hash, flags, ops));
        let meta_ref = &self.meta;
        self.intern_table
            .insert_unique(hash, id, |&other| meta_ref[other.index()].hash);
        Ok(id)
    }

    #[inline]
    pub fn intern_int(&mut self, value: i64) -> Result<ExprId, ArenaError> {
        let flags = FLAG_COMMUTATIVE | FLAG_NUMBER | FLAG_ATOM;
        self.intern_fixed(ExprNode::Int(value), flags, 0)
    }

    pub fn intern_big_int(&mut self, value: IBig) -> Result<ExprId, ArenaError> {
        if let Ok(small) = i64::try_from(&value) {
            return self.intern_int(small);
        }
        let flags = FLAG_COMMUTATIVE | FLAG_NUMBER | FLAG_ATOM;
        if let Some(&id) = self.big_int_map.get(&value) {
            return self.intern_fixed(ExprNode::BigInt(id), flags, 0);
        }
        self.check_budget(1, 0)?;
        let id = BigIntId(u32::try_from(self.big_ints.len()).map_err(|_| ArenaError::PoolOverflow)?);
        self.big_ints.push(value.clone());
        self.big_int_map.insert(value, id);
        self.intern_fixed(ExprNode::BigInt(id), flags, 0)
    }

    /// Interns a rational number `num / den` in canonical lowest terms (`den >= 2`, positive).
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
            return self.intern_fixed(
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
            return self.intern_fixed(ExprNode::BigRat(id), flags, 0);
        }
        self.check_budget(1, 0)?;
        let id = BigRatId(u32::try_from(self.big_rats.len()).map_err(|_| ArenaError::PoolOverflow)?);
        self.big_rats.push(value.clone());
        self.big_rat_map.insert(value, id);
        self.intern_fixed(ExprNode::BigRat(id), flags, 0)
    }

    /// Interns an IEEE-754 `f64` with strict canonicalization (ADR-001 Rev 5).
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
        self.intern_fixed(ExprNode::Float64(canonical.to_bits()), flags, 0)
    }

    pub fn intern_const(&mut self, c: MathConst) -> Result<ExprId, ArenaError> {
        let mut flags = FLAG_COMMUTATIVE | FLAG_ATOM;
        if c.is_nonfinite() {
            flags |= FLAG_HAS_NONFINITE;
        }
        self.intern_fixed(ExprNode::Const(c), flags, 0)
    }

    pub fn intern_symbol(
        &mut self,
        name: &str,
        assumptions: AssumptionBits,
    ) -> Result<ExprId, ArenaError> {
        let assumptions = assumptions.with_closure();
        let mut flags = FLAG_ATOM;
        if assumptions.is_commutative() {
            flags |= FLAG_COMMUTATIVE;
        }

        let key = (Box::<str>::from(name), assumptions);
        if let Some(&sym_id) = self.sym_map.get(&key) {
            return self.intern_fixed(ExprNode::Symbol(sym_id), flags, 0);
        }

        self.check_budget(1, 0)?;
        let sym_id = SymId(u32::try_from(self.symbols.len()).map_err(|_| ArenaError::PoolOverflow)?);
        self.symbols.push(SymbolData {
            name: key.0.clone(),
            assumptions,
        });
        self.sym_map.insert(key, sym_id);
        self.intern_fixed(ExprNode::Symbol(sym_id), flags, 0)
    }

    /// Interns an undefined/user function name (`Function("y")`) pinned across GC.
    pub fn intern_func_name(&mut self, name: &str) -> Result<FuncId, ArenaError> {
        let key: Box<str> = Box::from(name);
        if let Some(&fid) = self.func_map.get(&key) {
            return Ok(fid);
        }
        let fid = FuncId(u32::try_from(self.funcs.len()).map_err(|_| ArenaError::PoolOverflow)?);
        self.funcs.push(key.clone());
        self.func_map.insert(key, fid);
        Ok(fid)
    }

    #[inline]
    pub fn func_name(&self, fid: FuncId) -> &str {
        &self.funcs[fid.0 as usize]
    }

    /// Applies an undefined/user function `fid` to `args` (e.g., `y(x)`).
    pub fn apply_user_fn(&mut self, fid: FuncId, args: &[ExprId]) -> Result<ExprId, ArenaError> {
        if (fid.0 as usize) >= self.funcs.len() {
            return Err(ArenaError::InvalidArgument("invalid FuncId".into()));
        }
        let mark = self.scratch_args.len();
        self.scratch_args.extend_from_slice(args);
        self.intern_nary_fn_from_scratch(NaryOp::User(fid), mark)
    }

    /// Formats an expression in a SymPy-compatible string using `default_sort_key`
    /// ordering (only at print time — internal storage remains `ExprId`-ordered).
    pub fn display_expr(&self, id: ExprId) -> String {
        crate::printer::format_expr(self, id)
    }
}

#[inline]
pub(crate) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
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
        assert_eq!(arena.intern_rat(1, 0), Err(ArenaError::DivisionByZero));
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
        let big = arena.intern_rat(i64::MIN, -1).unwrap();
        assert!(matches!(arena.node(big), ExprNode::BigInt(_)));
        assert_eq!(arena.display_expr(big), "9223372036854775808");

        let small = arena.intern_big_int(IBig::from(12345_i64)).unwrap();
        assert_eq!(small, arena.intern_int(12345).unwrap());
    }

    #[test]
    fn max_nodes_budget_allows_cache_hit() {
        let mut arena = Arena::with_max_nodes(Some(2));
        let a = arena.intern_int(1).unwrap();
        let _b = arena.intern_int(2).unwrap();
        assert_eq!(arena.len(), 2);

        assert_eq!(arena.intern_int(1).unwrap(), a);
        assert_eq!(
            arena.intern_int(3),
            Err(ArenaError::NodeBudgetExceeded { limit: 2 })
        );
        assert_eq!(arena.len(), 2);
    }
}
