//! Iterative DAG `xreplace` and `subs` (stack-overflow-safe on arbitrarily deep DAGs).

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arena::Arena;
use crate::assumptions::AssumptionBits;
use crate::error::ArenaError;
use crate::node::{ExprId, ExprNode, NaryOp};
use crate::num;

impl Arena {
    /// Pure structural DAG substitution (`O(|V|)` iterative post-order, memoized).
    pub fn xreplace(
        &mut self,
        root: ExprId,
        map: &FxHashMap<ExprId, ExprId>,
    ) -> Result<ExprId, ArenaError> {
        if map.is_empty() {
            return Ok(root);
        }
        let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
        let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];

        while let Some((id, visited)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            if let Some(&repl) = map.get(&id) {
                memo.insert(id, repl);
                continue;
            }
            if !visited {
                match *self.node(id) {
                    ExprNode::Int(_)
                    | ExprNode::Rat { .. }
                    | ExprNode::BigInt(_)
                    | ExprNode::BigRat(_)
                    | ExprNode::Float64(_)
                    | ExprNode::Const(_)
                    | ExprNode::Symbol(_) => {
                        memo.insert(id, id);
                    }
                    ExprNode::Pow { base, exp } => {
                        stack.push((id, true));
                        stack.push((exp, false));
                        stack.push((base, false));
                    }
                    ExprNode::UnaryFn { arg, .. } => {
                        stack.push((id, true));
                        stack.push((arg, false));
                    }
                    ExprNode::NaryFn { op: NaryOp::RootOf, .. } => {
                        memo.insert(id, id);
                    }
                    ExprNode::NaryFn { op: NaryOp::Subs, args } => {
                        let slice = self.expr_args(args).to_vec();
                        if slice.len() == 3 {
                            let (e, v, pt) = (slice[0], slice[1], slice[2]);
                            let npt = self.xreplace(pt, map)?;
                            let ne = if map.contains_key(&v) {
                                let mut filtered = map.clone();
                                filtered.remove(&v);
                                self.xreplace(e, &filtered)?
                            } else {
                                self.xreplace(e, map)?
                            };
                            let rebuilt = if ne == e && npt == pt {
                                id
                            } else {
                                self.subs_node(ne, v, npt)?
                            };
                            memo.insert(id, rebuilt);
                        } else {
                            memo.insert(id, id);
                        }
                    }
                    ExprNode::NaryFn { op: NaryOp::Derivative, args } => {
                        let slice = self.expr_args(args).to_vec();
                        if slice.len() >= 2 {
                            let mut wrap: Vec<(ExprId, ExprId)> = Vec::new();
                            let mut inner_map = map.clone();
                            let mut new_vars = Vec::with_capacity(slice.len() - 1);
                            for &v in &slice[1..] {
                                if let Some(&repl) = map.get(&v) {
                                    if matches!(self.node(repl), ExprNode::Symbol(_)) {
                                        new_vars.push(repl);
                                    } else {
                                        new_vars.push(v);
                                        inner_map.remove(&v);
                                        if !wrap.iter().any(|(wv, _)| *wv == v) {
                                            wrap.push((v, repl));
                                        }
                                    }
                                } else {
                                    new_vars.push(v);
                                }
                            }
                            let n_inner = self.xreplace(slice[0], &inner_map)?;
                            let mut cur = if n_inner == slice[0] && new_vars == slice[1..] {
                                id
                            } else {
                                self.derivative(n_inner, &new_vars)?
                            };
                            for (wv, wpt) in wrap {
                                cur = self.subs_node(cur, wv, wpt)?;
                            }
                            memo.insert(id, cur);
                        } else {
                            memo.insert(id, id);
                        }
                    }
                    ExprNode::NaryFn { op: NaryOp::Integral, args } => {
                        let slice = self.expr_args(args).to_vec();
                        if slice.len() == 4 {
                            let (f, u, a, b) = (slice[0], slice[1], slice[2], slice[3]);
                            let na = self.xreplace(a, map)?;
                            let nb = self.xreplace(b, map)?;
                            let nf = if map.contains_key(&u) {
                                let mut filtered = map.clone();
                                filtered.remove(&u);
                                self.xreplace(f, &filtered)?
                            } else {
                                self.xreplace(f, map)?
                            };
                            let rebuilt = if nf == f && na == a && nb == b {
                                id
                            } else {
                                self.integral(nf, u, Some((na, nb)))?
                            };
                            memo.insert(id, rebuilt);
                        } else if slice.len() == 2 {
                            let (f, u) = (slice[0], slice[1]);
                            let nf = self.xreplace(f, map)?;
                            let nu = map.get(&u).copied().unwrap_or(u);
                            let rebuilt = if !matches!(self.node(nu), ExprNode::Symbol(_)) {
                                id
                            } else if nf == f && nu == u {
                                id
                            } else {
                                self.integral(nf, nu, None)?
                            };
                            memo.insert(id, rebuilt);
                        } else {
                            memo.insert(id, id);
                        }
                    }
                    ExprNode::NaryFn { args, .. } => {
                        stack.push((id, true));
                        let start = args.start as usize;
                        let end = start + args.len as usize;
                        for i in (start..end).rev() {
                            stack.push((self.expr_args[i], false));
                        }
                    }
                    ExprNode::Add { coeff, terms } => {
                        stack.push((id, true));
                        let start = terms.start as usize;
                        let end = start + terms.len as usize;
                        for i in (start..end).rev() {
                            let t = self.add_terms[i];
                            stack.push((t.term, false));
                        }
                        if !num::is_exact_zero(self, coeff) {
                            stack.push((coeff, false));
                        }
                    }
                    ExprNode::Mul {
                        coeff,
                        comm,
                        noncomm,
                    } => {
                        stack.push((id, true));
                        let nc_start = noncomm.start as usize;
                        let nc_end = nc_start + noncomm.len as usize;
                        for i in (nc_start..nc_end).rev() {
                            stack.push((self.expr_args[i], false));
                        }
                        let c_start = comm.start as usize;
                        let c_end = c_start + comm.len as usize;
                        for i in (c_start..c_end).rev() {
                            let p = self.pow_terms[i];
                            stack.push((p.exp, false));
                            stack.push((p.base, false));
                        }
                        if !num::is_exact_one(self, coeff) {
                            stack.push((coeff, false));
                        }
                    }
                }
                continue;
            }

            // Post-order rebuild — reuse `id` in O(1) if no child changed.
            let rebuilt = match *self.node(id) {
                ExprNode::Pow { base, exp } => {
                    let nb = memo[&base];
                    let ne = memo[&exp];
                    if nb == base && ne == exp {
                        id
                    } else {
                        self.pow(nb, ne)?
                    }
                }
                ExprNode::UnaryFn { op, arg } => {
                    let na = memo[&arg];
                    if na == arg {
                        id
                    } else {
                        self.unary_fn(op, na)?
                    }
                }
                ExprNode::NaryFn { op, args } => {
                    let start = args.start as usize;
                    let end = start + args.len as usize;
                    let mut changed = false;
                    let mut new_args = Vec::with_capacity(end - start);
                    for i in start..end {
                        let a = self.expr_args[i];
                        let na = memo[&a];
                        changed |= na != a;
                        new_args.push(na);
                    }
                    if !changed {
                        id
                    } else {
                        match op {
                            NaryOp::Atan2 => self.atan2(new_args[0], new_args[1])?,
                            NaryOp::Min => self.min_many(&new_args)?,
                            NaryOp::Max => self.max_many(&new_args)?,
                            NaryOp::Derivative => {
                                self.derivative(new_args[0], &new_args[1..])?
                            }
                            NaryOp::Order => {
                                let vp = if new_args.len() == 3 {
                                    Some((new_args[1], new_args[2]))
                                } else {
                                    None
                                };
                                self.order(new_args[0], vp)?
                            }
                            NaryOp::AccumBounds => {
                                self.accum_bounds(new_args[0], new_args[1])?
                            }
                            NaryOp::RootOf => id,
                            NaryOp::Integral => id,
                            NaryOp::Subs => self.subs_node(new_args[0], new_args[1], new_args[2])?,
                            NaryOp::User(_) => {
                                let mark = self.scratch_args.len();
                                self.scratch_args.extend_from_slice(&new_args);
                                self.intern_nary_fn_from_scratch(op, mark)?
                            }
                        }
                    }
                }
                ExprNode::Add { coeff, terms } => {
                    let mut changed = false;
                    let start = terms.start as usize;
                    let end = start + terms.len as usize;
                    let mut new_args = Vec::with_capacity(end - start + 1);
                    if !num::is_exact_zero(self, coeff) {
                        let nc = memo[&coeff];
                        changed |= nc != coeff;
                        new_args.push(nc);
                    }
                    for i in start..end {
                        let t = self.add_terms[i];
                        let nt = memo[&t.term];
                        changed |= nt != t.term;
                        if num::is_exact_one(self, t.coeff) {
                            new_args.push(nt);
                        } else {
                            let prod = self.mul(t.coeff, nt)?;
                            new_args.push(prod);
                        }
                    }
                    if !changed {
                        id
                    } else {
                        self.add_many(&new_args)?
                    }
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    let mut changed = false;
                    let mut new_args =
                        Vec::with_capacity(1 + comm.len as usize + noncomm.len as usize);
                    if !num::is_exact_one(self, coeff) {
                        let nc = memo[&coeff];
                        changed |= nc != coeff;
                        new_args.push(nc);
                    }
                    let c_start = comm.start as usize;
                    let c_end = c_start + comm.len as usize;
                    for i in c_start..c_end {
                        let p = self.pow_terms[i];
                        let nb = memo[&p.base];
                        let ne = memo[&p.exp];
                        changed |= nb != p.base || ne != p.exp;
                        let fac = if num::is_exact_one(self, ne) {
                            nb
                        } else {
                            self.pow(nb, ne)?
                        };
                        new_args.push(fac);
                    }
                    let nc_start = noncomm.start as usize;
                    let nc_end = nc_start + noncomm.len as usize;
                    for i in nc_start..nc_end {
                        let nc = self.expr_args[i];
                        let nnc = memo[&nc];
                        changed |= nnc != nc;
                        new_args.push(nnc);
                    }
                    if !changed {
                        id
                    } else {
                        self.mul_many(&new_args)?
                    }
                }
                _ => id,
            };
            memo.insert(id, rebuilt);
        }

        Ok(memo[&root])
    }

    /// Collects all symbols reachable from `root` iteratively.
    fn collect_symbols(&self, root: ExprId, out: &mut FxHashSet<ExprId>) {
        let mut stack = vec![root];
        let mut visited: FxHashSet<ExprId> = FxHashSet::default();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            match *self.node(id) {
                ExprNode::Symbol(_) => {
                    out.insert(id);
                }
                ExprNode::Add { coeff, terms } => {
                    stack.push(coeff);
                    for t in self.add_terms(terms) {
                        stack.push(t.term);
                    }
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    stack.push(coeff);
                    for p in self.pow_terms(comm) {
                        stack.push(p.base);
                        stack.push(p.exp);
                    }
                    for &nc in self.expr_args(noncomm) {
                        stack.push(nc);
                    }
                }
                ExprNode::Pow { base, exp } => {
                    stack.push(base);
                    stack.push(exp);
                }
                ExprNode::UnaryFn { arg, .. } => stack.push(arg),
                ExprNode::NaryFn { op: NaryOp::RootOf, .. } => {}
                ExprNode::NaryFn { op: NaryOp::Integral, args } => {
                    let slice = self.expr_args(args);
                    if slice.len() == 4 {
                        stack.push(slice[2]);
                        stack.push(slice[3]);
                        stack.push(slice[0]);
                    } else {
                        for &a in slice {
                            stack.push(a);
                        }
                    }
                }
                ExprNode::NaryFn { args, .. } => {
                    for &a in self.expr_args(args) {
                        stack.push(a);
                    }
                }
                _ => {}
            }
        }
    }

    /// Algebraic substitution matching SymPy's `subs(pairs, simultaneous=...)`.
    ///
    /// Fast path: when all keys are `Symbol`s and either `simultaneous == true` or no
    /// later key appears in any earlier value, executes a single-pass `O(|V|)` `xreplace`.
    pub fn subs(
        &mut self,
        root: ExprId,
        pairs: &[(ExprId, ExprId)],
        simultaneous: bool,
    ) -> Result<ExprId, ArenaError> {
        if pairs.is_empty() {
            return Ok(root);
        }

        let all_symbols = pairs
            .iter()
            .all(|(k, _)| matches!(self.node(*k), ExprNode::Symbol(_)));

        if all_symbols {
            let independent = if simultaneous {
                true
            } else {
                let mut seen_val_syms = FxHashSet::default();
                let mut ok = true;
                for (idx, &(k, v)) in pairs.iter().enumerate() {
                    if idx > 0 && seen_val_syms.contains(&k) {
                        ok = false;
                        break;
                    }
                    self.collect_symbols(v, &mut seen_val_syms);
                }
                ok
            };

            if independent {
                let mut map = FxHashMap::default();
                // SymPy keeps the FIRST mapping for duplicate keys in simultaneous mode.
                for &(k, v) in pairs {
                    map.entry(k).or_insert(v);
                }
                return self.xreplace(root, &map);
            }

            let mut cur = root;
            for &(k, v) in pairs {
                let mut map = FxHashMap::default();
                map.insert(k, v);
                cur = self.xreplace(cur, &map)?;
            }
            return Ok(cur);
        }

        // Compound-key algebraic substitution.
        if simultaneous {
            let mut cur = root;
            let mut placeholders: Vec<(ExprId, ExprId)> = Vec::with_capacity(pairs.len());
            for (idx, &(k, v)) in pairs.iter().enumerate() {
                let dummy_name = format!("__rsym_sub_{idx}_{}", k.raw());
                let dummy = self.intern_symbol(&dummy_name, AssumptionBits::default_symbol())?;
                cur = self.subs_single_compound(cur, k, dummy)?;
                placeholders.push((dummy, v));
            }
            let map: FxHashMap<ExprId, ExprId> = placeholders.into_iter().collect();
            return self.xreplace(cur, &map);
        }

        let mut cur = root;
        for &(k, v) in pairs {
            cur = self.subs_single_compound(cur, k, v)?;
        }
        Ok(cur)
    }

    /// Iterative single-key algebraic substitution handling exact, power-multiple,
    /// `Mul` sub-product, and `Add` sub-sum matches.
    fn subs_single_compound(
        &mut self,
        root: ExprId,
        key: ExprId,
        val: ExprId,
    ) -> Result<ExprId, ArenaError> {
        let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
        let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];

        // Pre-decompose compound key once.
        let key_pow = match *self.node(key) {
            ExprNode::Pow { base, exp } => num::as_i64(self, exp).map(|e| (base, e)),
            _ => None,
        };
        let key_mul: Option<Vec<(ExprId, i64)>> = match *self.node(key) {
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } if num::is_exact_one(self, coeff) && noncomm.is_empty() => {
                let mut v = Vec::with_capacity(comm.len as usize);
                let mut ok = true;
                for p in self.pow_terms(comm) {
                    if let Some(e) = num::as_i64(self, p.exp)
                        && e > 0
                    {
                        v.push((p.base, e));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok { Some(v) } else { None }
            }
            _ => None,
        };
        let key_add: Option<(ExprId, Vec<(ExprId, ExprId)>)> = match *self.node(key) {
            ExprNode::Add { coeff, terms } => Some((
                coeff,
                self.add_terms(terms)
                    .iter()
                    .map(|t| (t.term, t.coeff))
                    .collect(),
            )),
            _ => None,
        };

        while let Some((id, visited)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            if id == key {
                memo.insert(id, val);
                continue;
            }
            if !visited {
                match *self.node(id) {
                    ExprNode::Int(_)
                    | ExprNode::Rat { .. }
                    | ExprNode::BigInt(_)
                    | ExprNode::BigRat(_)
                    | ExprNode::Float64(_)
                    | ExprNode::Const(_)
                    | ExprNode::Symbol(_) => {
                        memo.insert(id, id);
                    }
                    ExprNode::Pow { base, exp } => {
                        stack.push((id, true));
                        stack.push((exp, false));
                        stack.push((base, false));
                    }
                    ExprNode::UnaryFn { arg, .. } => {
                        stack.push((id, true));
                        stack.push((arg, false));
                    }
                    ExprNode::NaryFn { op: NaryOp::RootOf, .. } => {
                        memo.insert(id, id);
                    }
                    ExprNode::NaryFn { op: NaryOp::Subs, args } => {
                        let slice = self.expr_args(args).to_vec();
                        if slice.len() == 3 {
                            let (e, v, pt) = (slice[0], slice[1], slice[2]);
                            let npt = self.subs_single_compound(pt, key, val)?;
                            let ne = if key == v {
                                e
                            } else {
                                self.subs_single_compound(e, key, val)?
                            };
                            let rebuilt = if ne == e && npt == pt {
                                id
                            } else {
                                self.subs_node(ne, v, npt)?
                            };
                            memo.insert(id, rebuilt);
                        } else {
                            memo.insert(id, id);
                        }
                    }
                    ExprNode::NaryFn { op: NaryOp::Derivative, args } => {
                        let slice = self.expr_args(args).to_vec();
                        if slice.len() >= 2
                            && slice[1..].contains(&key)
                            && !matches!(self.node(val), ExprNode::Symbol(_))
                        {
                            memo.insert(id, self.subs_node(id, key, val)?);
                        } else if slice.len() >= 2 {
                            let n_inner = self.subs_single_compound(slice[0], key, val)?;
                            let cur = if n_inner == slice[0] {
                                id
                            } else {
                                self.derivative(n_inner, &slice[1..])?
                            };
                            memo.insert(id, cur);
                        } else {
                            memo.insert(id, id);
                        }
                    }
                    ExprNode::NaryFn { op: NaryOp::Integral, args } => {
                        let slice = self.expr_args(args).to_vec();
                        if slice.len() == 4 {
                            let (f, u, a, b) = (slice[0], slice[1], slice[2], slice[3]);
                            let na = self.subs_single_compound(a, key, val)?;
                            let nb = self.subs_single_compound(b, key, val)?;
                            let nf = if key == u {
                                f
                            } else {
                                self.subs_single_compound(f, key, val)?
                            };
                            let rebuilt = if nf == f && na == a && nb == b {
                                id
                            } else {
                                self.integral(nf, u, Some((na, nb)))?
                            };
                            memo.insert(id, rebuilt);
                        } else if slice.len() == 2 {
                            let (f, u) = (slice[0], slice[1]);
                            if key == u {
                                if matches!(self.node(val), ExprNode::Symbol(_)) {
                                    let nf = self.subs_single_compound(f, key, val)?;
                                    let rebuilt = self.integral(nf, val, None)?;
                                    memo.insert(id, rebuilt);
                                } else {
                                    memo.insert(id, id);
                                }
                            } else {
                                let nf = self.subs_single_compound(f, key, val)?;
                                let rebuilt = if nf == f {
                                    id
                                } else {
                                    self.integral(nf, u, None)?
                                };
                                memo.insert(id, rebuilt);
                            }
                        } else {
                            memo.insert(id, id);
                        }
                    }
                    ExprNode::NaryFn { args, .. } => {
                        stack.push((id, true));
                        let start = args.start as usize;
                        let end = start + args.len as usize;
                        for i in (start..end).rev() {
                            stack.push((self.expr_args[i], false));
                        }
                    }
                    ExprNode::Add { coeff, terms } => {
                        stack.push((id, true));
                        let start = terms.start as usize;
                        let end = start + terms.len as usize;
                        for i in (start..end).rev() {
                            stack.push((self.add_terms[i].term, false));
                        }
                        if !num::is_exact_zero(self, coeff) {
                            stack.push((coeff, false));
                        }
                    }
                    ExprNode::Mul {
                        coeff,
                        comm,
                        noncomm,
                    } => {
                        stack.push((id, true));
                        let nc_start = noncomm.start as usize;
                        let nc_end = nc_start + noncomm.len as usize;
                        for i in (nc_start..nc_end).rev() {
                            stack.push((self.expr_args[i], false));
                        }
                        let c_start = comm.start as usize;
                        let c_end = c_start + comm.len as usize;
                        for i in (c_start..c_end).rev() {
                            let p = self.pow_terms[i];
                            stack.push((p.exp, false));
                            stack.push((p.base, false));
                        }
                        if !num::is_exact_one(self, coeff) {
                            stack.push((coeff, false));
                        }
                    }
                }
                continue;
            }

            // Rebuild with algebraic matching.
            let rebuilt = match *self.node(id) {
                ExprNode::Pow { base, exp } => {
                    if let Some((kb, ke)) = key_pow
                        && base == kb
                        && ke > 0
                        && let Some(e) = num::as_i64(self, exp)
                        && e > 0
                        && e >= ke
                    {
                        let q = e / ke;
                        let r = e % ke;
                        let q_id = self.intern_int(q)?;
                        let vq = self.pow(val, q_id)?;
                        if r == 0 {
                            vq
                        } else {
                            let r_id = self.intern_int(r)?;
                            let br = self.pow(memo[&base], r_id)?;
                            self.mul(vq, br)?
                        }
                    } else {
                        let nb = memo[&base];
                        let ne = memo[&exp];
                        if nb == base && ne == exp {
                            id
                        } else {
                            self.pow(nb, ne)?
                        }
                    }
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    // Check Mul sub-product match (e.g. `2*x*y` with `x*y -> z` => `2*z`).
                    if let Some(ref km) = key_mul
                        && noncomm.is_empty()
                    {
                        let mut avail: FxHashMap<ExprId, i64> = FxHashMap::default();
                        let mut all_int = true;
                        for p in self.pow_terms(comm) {
                            if let Some(e) = num::as_i64(self, p.exp)
                                && e > 0
                            {
                                avail.insert(p.base, e);
                            } else {
                                all_int = false;
                            }
                        }
                        if all_int
                            && km.iter().all(|(b, ke)| avail.get(b).copied().unwrap_or(0) >= *ke)
                        {
                            let mut times = i64::MAX;
                            for (b, ke) in km {
                                times = times.min(avail[b] / ke);
                            }
                            if times >= 1 {
                                for (b, ke) in km {
                                    *avail.get_mut(b).unwrap() -= ke * times;
                                }
                                let mut new_args = Vec::new();
                                if !num::is_exact_one(self, coeff) {
                                    new_args.push(memo[&coeff]);
                                }
                                let t_id = self.intern_int(times)?;
                                new_args.push(self.pow(val, t_id)?);
                                for p in self.pow_terms(comm).to_vec() {
                                    let rem = avail[&p.base];
                                    if rem > 0 {
                                        let r_id = self.intern_int(rem)?;
                                        new_args.push(self.pow(memo[&p.base], r_id)?);
                                    }
                                }
                                let res = self.mul_many(&new_args)?;
                                memo.insert(id, res);
                                continue;
                            }
                        }
                    }

                    // Standard rebuild + power-key matching inside Mul factors (e.g. `3*x**2` with `x**2 -> y`).
                    let mut changed = false;
                    let mut new_args =
                        Vec::with_capacity(1 + comm.len as usize + noncomm.len as usize);
                    if !num::is_exact_one(self, coeff) {
                        let nc = memo[&coeff];
                        changed |= nc != coeff;
                        new_args.push(nc);
                    }
                    let c_start = comm.start as usize;
                    let c_end = c_start + comm.len as usize;
                    for i in c_start..c_end {
                        let p = self.pow_terms[i];
                        if let Some((kb, ke)) = key_pow
                            && p.base == kb
                            && ke > 0
                            && let Some(e) = num::as_i64(self, p.exp)
                            && e >= ke
                        {
                            changed = true;
                            let q_id = self.intern_int(e / ke)?;
                            new_args.push(self.pow(val, q_id)?);
                            let r = e % ke;
                            if r > 0 {
                                let r_id = self.intern_int(r)?;
                                new_args.push(self.pow(memo[&p.base], r_id)?);
                            }
                        } else {
                            let nb = memo[&p.base];
                            let ne = memo[&p.exp];
                            changed |= nb != p.base || ne != p.exp;
                            new_args.push(if num::is_exact_one(self, ne) {
                                nb
                            } else {
                                self.pow(nb, ne)?
                            });
                        }
                    }
                    let nc_start = noncomm.start as usize;
                    let nc_end = nc_start + noncomm.len as usize;
                    for i in nc_start..nc_end {
                        let nc = self.expr_args[i];
                        let nnc = memo[&nc];
                        changed |= nnc != nc;
                        new_args.push(nnc);
                    }
                    if !changed {
                        id
                    } else {
                        self.mul_many(&new_args)?
                    }
                }
                ExprNode::Add { coeff, terms } => {
                    // Check Add sub-sum match (e.g. `x + y + z` with `x + y -> w` => `w + z`).
                    if let Some((kc, ref kterms)) = key_add
                        && (num::is_exact_zero(self, kc) || coeff == kc)
                    {
                        let t_map: FxHashMap<ExprId, ExprId> = self
                            .add_terms(terms)
                            .iter()
                            .map(|t| (t.term, t.coeff))
                            .collect();
                        if kterms.iter().all(|(kt, kcf)| t_map.get(kt) == Some(kcf)) {
                            let kset: FxHashSet<ExprId> = kterms.iter().map(|(kt, _)| *kt).collect();
                            let mut new_args = vec![val];
                            if !num::is_exact_zero(self, coeff) && num::is_exact_zero(self, kc) {
                                new_args.push(memo[&coeff]);
                            }
                            for t in self.add_terms(terms).to_vec() {
                                if !kset.contains(&t.term) {
                                    let nt = memo[&t.term];
                                    new_args.push(self.mul(t.coeff, nt)?);
                                }
                            }
                            let res = self.add_many(&new_args)?;
                            memo.insert(id, res);
                            continue;
                        }
                    }
                    let mut changed = false;
                    let start = terms.start as usize;
                    let end = start + terms.len as usize;
                    let mut new_args = Vec::with_capacity(end - start + 1);
                    if !num::is_exact_zero(self, coeff) {
                        let nc = memo[&coeff];
                        changed |= nc != coeff;
                        new_args.push(nc);
                    }
                    for i in start..end {
                        let t = self.add_terms[i];
                        let nt = memo[&t.term];
                        changed |= nt != t.term;
                        new_args.push(if num::is_exact_one(self, t.coeff) {
                            nt
                        } else {
                            self.mul(t.coeff, nt)?
                        });
                    }
                    if !changed {
                        id
                    } else {
                        self.add_many(&new_args)?
                    }
                }
                ExprNode::UnaryFn { op, arg } => {
                    let na = memo[&arg];
                    if na == arg {
                        id
                    } else {
                        self.unary_fn(op, na)?
                    }
                }
                ExprNode::NaryFn { op, args } => {
                    let start = args.start as usize;
                    let end = start + args.len as usize;
                    let mut changed = false;
                    let mut new_args = Vec::with_capacity(end - start);
                    for i in start..end {
                        let a = self.expr_args[i];
                        let na = memo[&a];
                        changed |= na != a;
                        new_args.push(na);
                    }
                    if !changed {
                        id
                    } else {
                        match op {
                            NaryOp::Atan2 => self.atan2(new_args[0], new_args[1])?,
                            NaryOp::Min => self.min_many(&new_args)?,
                            NaryOp::Max => self.max_many(&new_args)?,
                            NaryOp::Derivative => {
                                self.derivative(new_args[0], &new_args[1..])?
                            }
                            NaryOp::Order => {
                                let vp = if new_args.len() == 3 {
                                    Some((new_args[1], new_args[2]))
                                } else {
                                    None
                                };
                                self.order(new_args[0], vp)?
                            }
                            NaryOp::AccumBounds => {
                                self.accum_bounds(new_args[0], new_args[1])?
                            }
                            NaryOp::RootOf => id,
                            NaryOp::Integral => id,
                            NaryOp::Subs => self.subs_node(new_args[0], new_args[1], new_args[2])?,
                            NaryOp::User(_) => {
                                let mark = self.scratch_args.len();
                                self.scratch_args.extend_from_slice(&new_args);
                                self.intern_nary_fn_from_scratch(op, mark)?
                            }
                        }
                    }
                }
                _ => id,
            };
            memo.insert(id, rebuilt);
        }

        Ok(memo[&root])
    }
}
