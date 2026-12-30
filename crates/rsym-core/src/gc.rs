//! Safepoint-only stop-and-compact garbage collection for [`Arena`].
//!
//! Guarantees (ADR-001 Rev 2 & 3):
//! - NEVER called inside `intern_*()` or internal symbolic algorithms.
//! - Marks live nodes iteratively from caller-supplied `roots`.
//! - Compacts live nodes in **strictly ascending `old_id` order**, preserving the
//!   internal `ExprId` ordering of `Add.terms`, `Mul.comm`, and `Min`/`Max` without re-sorting.
//! - Compacts ALL pools (`nodes`, `meta`, `add_terms`, `pow_terms`, `expr_args`,
//!   `big_ints`, `big_rats`), recomputes content hashes for remapped IDs, and rebuilds
//!   `intern_table` (`symbols` stay pinned).

use hashbrown::HashTable;
use rustc_hash::FxHashMap;

use crate::arena::Arena;
use crate::node::{AddTerm, BigIntId, BigRatId, ExprId, ExprMeta, ExprNode, PowTerm, Span};

/// Before/after statistics returned by [`Arena::gc`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GcStats {
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub add_terms_before: usize,
    pub add_terms_after: usize,
    pub pow_terms_before: usize,
    pub pow_terms_after: usize,
    pub expr_args_before: usize,
    pub expr_args_after: usize,
    pub big_ints_before: usize,
    pub big_ints_after: usize,
    pub big_rats_before: usize,
    pub big_rats_after: usize,
}

impl Arena {
    /// Compacts the arena at a safepoint, rewriting all live `roots` in place.
    ///
    /// Panics if called while internal `scratch_*` buffers are non-empty (which would
    /// indicate an illegal mid-algorithm GC invocation).
    pub fn gc(&mut self, roots: &mut [Option<ExprId>]) -> GcStats {
        assert!(
            self.scratch_add.is_empty()
                && self.scratch_pow.is_empty()
                && self.scratch_args.is_empty(),
            "Arena::gc may only be called at a safepoint with empty scratch buffers"
        );

        let stats_before = (
            self.nodes.len(),
            self.add_terms.len(),
            self.pow_terms.len(),
            self.expr_args.len(),
            self.big_ints.len(),
            self.big_rats.len(),
        );

        // Pass 1: Iterative mark from all live roots.
        let mut live_nodes = vec![false; self.nodes.len()];
        let mut live_big_ints = vec![false; self.big_ints.len()];
        let mut live_big_rats = vec![false; self.big_rats.len()];
        let mut stack: Vec<ExprId> = Vec::with_capacity(roots.len());

        for root in roots.iter().copied().flatten() {
            let idx = root.index();
            if idx < live_nodes.len() && !live_nodes[idx] {
                live_nodes[idx] = true;
                stack.push(root);
            }
        }

        let mut live_node_count = 0usize;
        let mut live_add_count = 0usize;
        let mut live_pow_count = 0usize;
        let mut live_arg_count = 0usize;

        while let Some(id) = stack.pop() {
            live_node_count += 1;
            match self.nodes[id.index()] {
                ExprNode::Int(_)
                | ExprNode::Rat { .. }
                | ExprNode::Float64(_)
                | ExprNode::Const(_)
                | ExprNode::Symbol(_) => {}
                ExprNode::BigInt(bid) => {
                    live_big_ints[bid.0 as usize] = true;
                }
                ExprNode::BigRat(rid) => {
                    live_big_rats[rid.0 as usize] = true;
                }
                ExprNode::Pow { base, exp } => {
                    for child in [base, exp] {
                        let ci = child.index();
                        if !live_nodes[ci] {
                            live_nodes[ci] = true;
                            stack.push(child);
                        }
                    }
                }
                ExprNode::UnaryFn { arg, .. } => {
                    let ci = arg.index();
                    if !live_nodes[ci] {
                        live_nodes[ci] = true;
                        stack.push(arg);
                    }
                }
                ExprNode::Add { coeff, terms } => {
                    live_add_count += terms.len as usize;
                    let ci = coeff.index();
                    if !live_nodes[ci] {
                        live_nodes[ci] = true;
                        stack.push(coeff);
                    }
                    for t in &self.add_terms[terms.range()] {
                        for child in [t.term, t.coeff] {
                            let idx = child.index();
                            if !live_nodes[idx] {
                                live_nodes[idx] = true;
                                stack.push(child);
                            }
                        }
                    }
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    live_pow_count += comm.len as usize;
                    live_arg_count += noncomm.len as usize;
                    let ci = coeff.index();
                    if !live_nodes[ci] {
                        live_nodes[ci] = true;
                        stack.push(coeff);
                    }
                    for p in &self.pow_terms[comm.range()] {
                        for child in [p.base, p.exp] {
                            let idx = child.index();
                            if !live_nodes[idx] {
                                live_nodes[idx] = true;
                                stack.push(child);
                            }
                        }
                    }
                    for &nc in &self.expr_args[noncomm.range()] {
                        let idx = nc.index();
                        if !live_nodes[idx] {
                            live_nodes[idx] = true;
                            stack.push(nc);
                        }
                    }
                }
                ExprNode::NaryFn { args, .. } => {
                    live_arg_count += args.len as usize;
                    for &a in &self.expr_args[args.range()] {
                        let idx = a.index();
                        if !live_nodes[idx] {
                            live_nodes[idx] = true;
                            stack.push(a);
                        }
                    }
                }
            }
        }

        // Pass 2: Build strictly ascending remap tables.
        let mut node_remap: Vec<Option<ExprId>> = vec![None; self.nodes.len()];
        let mut next_node = 0usize;
        for (old_idx, &is_live) in live_nodes.iter().enumerate() {
            if is_live {
                let new_id = ExprId::try_from_index(next_node).expect("GC node index overflow");
                node_remap[old_idx] = Some(new_id);
                next_node += 1;
            }
        }

        let mut big_int_remap: Vec<Option<BigIntId>> = vec![None; self.big_ints.len()];
        let mut new_big_ints = Vec::new();
        let mut new_big_int_map = FxHashMap::default();
        for (old_idx, val) in self.big_ints.drain(..).enumerate() {
            if live_big_ints[old_idx] {
                let new_id = BigIntId(u32::try_from(new_big_ints.len()).expect("BigIntId overflow"));
                new_big_int_map.insert(val.clone(), new_id);
                new_big_ints.push(val);
                big_int_remap[old_idx] = Some(new_id);
            }
        }

        let mut big_rat_remap: Vec<Option<BigRatId>> = vec![None; self.big_rats.len()];
        let mut new_big_rats = Vec::new();
        let mut new_big_rat_map = FxHashMap::default();
        for (old_idx, val) in self.big_rats.drain(..).enumerate() {
            if live_big_rats[old_idx] {
                let new_id = BigRatId(u32::try_from(new_big_rats.len()).expect("BigRatId overflow"));
                new_big_rat_map.insert(val.clone(), new_id);
                new_big_rats.push(val);
                big_rat_remap[old_idx] = Some(new_id);
            }
        }

        // Pass 3: Compact all pools in ascending `old_id` order, recompute hashes,
        // and rebuild `intern_table`.
        let mut new_nodes = Vec::with_capacity(live_node_count);
        let mut new_meta = Vec::with_capacity(live_node_count);
        let mut new_add_terms = Vec::with_capacity(live_add_count);
        let mut new_pow_terms = Vec::with_capacity(live_pow_count);
        let mut new_expr_args = Vec::with_capacity(live_arg_count);
        let mut new_table: HashTable<ExprId> = HashTable::with_capacity(live_node_count);

        for (old_idx, &is_live) in live_nodes.iter().enumerate() {
            if !is_live {
                continue;
            }
            let new_id = node_remap[old_idx].expect("live node must have remap entry");
            let old_meta = self.meta[old_idx];
            let (new_node, new_hash) = match self.nodes[old_idx] {
                ExprNode::Int(v) => {
                    let n = ExprNode::Int(v);
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::Rat { num, den } => {
                    let n = ExprNode::Rat { num, den };
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::BigInt(bid) => {
                    let n = ExprNode::BigInt(big_int_remap[bid.0 as usize].unwrap());
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::BigRat(rid) => {
                    let n = ExprNode::BigRat(big_rat_remap[rid.0 as usize].unwrap());
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::Float64(bits) => {
                    let n = ExprNode::Float64(bits);
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::Const(c) => {
                    let n = ExprNode::Const(c);
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::Symbol(sid) => {
                    let n = ExprNode::Symbol(sid);
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::Pow { base, exp } => {
                    let n = ExprNode::Pow {
                        base: node_remap[base.index()].unwrap(),
                        exp: node_remap[exp.index()].unwrap(),
                    };
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::UnaryFn { op, arg } => {
                    let n = ExprNode::UnaryFn {
                        op,
                        arg: node_remap[arg.index()].unwrap(),
                    };
                    (n, Self::hash_fixed_node(&n))
                }
                ExprNode::Add { coeff, terms } => {
                    let new_coeff = node_remap[coeff.index()].unwrap();
                    let start = new_add_terms.len() as u32;
                    for t in &self.add_terms[terms.range()] {
                        new_add_terms.push(AddTerm {
                            term: node_remap[t.term.index()].unwrap(),
                            coeff: node_remap[t.coeff.index()].unwrap(),
                        });
                    }
                    let span = Span {
                        start,
                        len: terms.len,
                    };
                    let h = Self::hash_add(new_coeff, &new_add_terms[span.range()]);
                    (
                        ExprNode::Add {
                            coeff: new_coeff,
                            terms: span,
                        },
                        h,
                    )
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    let new_coeff = node_remap[coeff.index()].unwrap();
                    let comm_span = if comm.is_empty() {
                        Span::EMPTY
                    } else {
                        let start = new_pow_terms.len() as u32;
                        for p in &self.pow_terms[comm.range()] {
                            new_pow_terms.push(PowTerm {
                                base: node_remap[p.base.index()].unwrap(),
                                exp: node_remap[p.exp.index()].unwrap(),
                            });
                        }
                        Span {
                            start,
                            len: comm.len,
                        }
                    };
                    let nc_span = if noncomm.is_empty() {
                        Span::EMPTY
                    } else {
                        let start = new_expr_args.len() as u32;
                        for &nc in &self.expr_args[noncomm.range()] {
                            new_expr_args.push(node_remap[nc.index()].unwrap());
                        }
                        Span {
                            start,
                            len: noncomm.len,
                        }
                    };
                    let h = Self::hash_mul(
                        new_coeff,
                        &new_pow_terms[comm_span.range()],
                        &new_expr_args[nc_span.range()],
                    );
                    (
                        ExprNode::Mul {
                            coeff: new_coeff,
                            comm: comm_span,
                            noncomm: nc_span,
                        },
                        h,
                    )
                }
                ExprNode::NaryFn { op, args } => {
                    let start = new_expr_args.len() as u32;
                    for &a in &self.expr_args[args.range()] {
                        new_expr_args.push(node_remap[a.index()].unwrap());
                    }
                    let span = Span {
                        start,
                        len: args.len,
                    };
                    let h = Self::hash_nary(op, &new_expr_args[span.range()]);
                    (ExprNode::NaryFn { op, args: span }, h)
                }
            };

            new_nodes.push(new_node);
            new_meta.push(ExprMeta::new(new_hash, old_meta.flags, old_meta.ops));
            let meta_ref = &new_meta;
            new_table.insert_unique(new_hash, new_id, |&other| meta_ref[other.index()].hash);
        }

        self.nodes = new_nodes;
        self.meta = new_meta;
        self.add_terms = new_add_terms;
        self.pow_terms = new_pow_terms;
        self.expr_args = new_expr_args;
        self.big_ints = new_big_ints;
        self.big_int_map = new_big_int_map;
        self.big_rats = new_big_rats;
        self.big_rat_map = new_big_rat_map;
        self.intern_table = new_table;

        // Pass 4: Rewrite live roots in place.
        for root in roots.iter_mut() {
            if let Some(id) = root.as_mut() {
                *id = node_remap[id.index()].expect("root must be marked live");
            }
        }

        GcStats {
            nodes_before: stats_before.0,
            nodes_after: self.nodes.len(),
            add_terms_before: stats_before.1,
            add_terms_after: self.add_terms.len(),
            pow_terms_before: stats_before.2,
            pow_terms_after: self.pow_terms.len(),
            expr_args_before: stats_before.3,
            expr_args_after: self.expr_args.len(),
            big_ints_before: stats_before.4,
            big_ints_after: self.big_ints.len(),
            big_rats_before: stats_before.5,
            big_rats_after: self.big_rats.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assumptions::AssumptionBits;
    use crate::node::UnaryOp;
    use crate::parser;
    use dashu_int::IBig;
    use dashu_ratio::RBig;

    #[test]
    fn gc_compacts_all_pools_preserves_order_and_cache_hits() {
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let y = arena
            .intern_symbol("y", AssumptionBits::default_symbol())
            .unwrap();

        // Create dead garbage including BigInt, BigRat, Add, Mul, Pow, NaryFn.
        let dead_big = IBig::from(10_i64).pow(40);
        let dead_big_id = arena.intern_big_int(dead_big).unwrap();
        let dead_rat = RBig::from_parts(IBig::from(10_i64).pow(40) + IBig::ONE, 7u32.into());
        let dead_rat_id = arena.intern_big_rat(dead_rat).unwrap();
        let _dead_sum = arena
            .add_many(&[x, y, dead_big_id, dead_rat_id])
            .unwrap();
        let _dead_poly = parser::parse_expr(&mut arena, "(x + y + z + 1)**5").unwrap();

        // Create surviving expression with its own BigInt, BigRat, Add, Mul, Pow, sin, Min.
        let live_big: IBig = IBig::from(10_i64).pow(35) + IBig::from(123_i64);
        let live_big_id = arena.intern_big_int(live_big.clone()).unwrap();
        let live_rat = RBig::from_parts(IBig::from(10_i64).pow(35) + IBig::from(7_i64), 13u32.into());
        let live_rat_id = arena.intern_big_rat(live_rat.clone()).unwrap();
        let sin_x = arena.unary_fn(UnaryOp::Sin, x).unwrap();
        let xy = arena.mul(x, y).unwrap();
        let live_big_x = arena.mul(live_big_id, x).unwrap();
        let m = arena.min_many(&[x, y, sin_x]).unwrap();
        let live = arena
            .add_many(&[live_big_x, live_rat_id, xy, sin_x, m])
            .unwrap();
        let live_str_before = arena.display_expr(live);

        let mut roots = vec![Some(live), Some(x), Some(y), None];
        let stats = arena.gc(&mut roots);
        assert!(stats.nodes_after < stats.nodes_before);
        assert_eq!(stats.big_ints_before, 2);
        assert_eq!(stats.big_ints_after, 1);
        assert!(stats.big_rats_before >= 2);
        assert_eq!(stats.big_rats_after, 1);

        let new_live = roots[0].unwrap();
        let new_x = roots[1].unwrap();
        let new_y = roots[2].unwrap();
        arena.verify_invariants(new_live).unwrap();
        assert_eq!(arena.display_expr(new_live), live_str_before);

        // Rebuilding the surviving expression MUST hit O(1) hash-consing cache!
        let nodes_after_gc = arena.len();
        let pools_after_gc = arena.pool_lens();
        let rb_big = arena.intern_big_int(live_big).unwrap();
        let rb_rat = arena.intern_big_rat(live_rat).unwrap();
        let rb_sin = arena.unary_fn(UnaryOp::Sin, new_x).unwrap();
        let rb_xy = arena.mul(new_x, new_y).unwrap();
        let rb_m = arena.min_many(&[new_x, new_y, rb_sin]).unwrap();
        let one = arena.intern_int(1).unwrap();
        let rb_live = arena
            .add_weighted_pairs(rb_rat, &[(new_x, rb_big), (rb_xy, one), (rb_sin, one), (rb_m, one)])
            .unwrap();
        assert_eq!(rb_live, new_live);
        assert_eq!(arena.len(), nodes_after_gc);
        assert_eq!(arena.pool_lens(), pools_after_gc);
    }

    #[test]
    fn gc_empty_roots_collects_everything() {
        let mut arena = Arena::new();
        let _ = parser::parse_expr(&mut arena, "x + y*z + sin(x)").unwrap();
        assert!(!arena.is_empty());
        let mut roots: Vec<Option<ExprId>> = vec![None, None];
        let stats = arena.gc(&mut roots);
        assert_eq!(stats.nodes_after, 0);
        assert_eq!(arena.pool_lens(), (0, 0, 0));
        assert_eq!(arena.big_pool_lens(), (0, 0));
    }
}