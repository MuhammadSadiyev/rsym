//! Canonical `Add`, `Mul`, `Pow` constructors and structural invariant verification.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arena::{Arena, gcd_u128};
use crate::error::ArenaError;
use crate::node::{AddTerm, ExprId, ExprNode, MathConst, PowTerm};
use crate::num;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum InfState {
    None,
    PosInf,
    NegInf,
    Zoo,
}

impl Arena {
    /// Checks canonical invariants of a candidate `Add` slice before interning.
    pub(crate) fn check_add_slice_invariants(
        &self,
        coeff: ExprId,
        terms: &[AddTerm],
    ) -> Result<(), String> {
        if !num::is_number(self, coeff) {
            return Err(format!("Add.coeff is not a finite number: {:?}", self.node(coeff)));
        }
        if num::is_float_zero(self, coeff) {
            return Err("Add.coeff must not be Float64(0.0)".into());
        }
        if terms.is_empty() {
            return Err("Add.terms must not be empty".into());
        }
        if num::is_exact_zero(self, coeff) && terms.len() < 2 {
            return Err("Add with coeff == 0 must have at least 2 terms".into());
        }
        for i in 0..terms.len() {
            let t = terms[i];
            if i > 0 && terms[i - 1].term >= t.term {
                return Err("Add.terms must be strictly ascending by ExprId".into());
            }
            if !num::is_number(self, t.coeff) || num::is_any_zero(self, t.coeff) {
                return Err(format!(
                    "AddTerm.coeff must be non-zero finite number: {:?}",
                    self.node(t.coeff)
                ));
            }
            if num::is_number(self, t.term) {
                return Err(format!(
                    "AddTerm.term must not be a bare number: {:?}",
                    self.node(t.term)
                ));
            }
            match *self.node(t.term) {
                ExprNode::Add { .. } => {
                    return Err("AddTerm.term must not be a nested Add".into());
                }
                ExprNode::Const(MathConst::NaN) => {
                    return Err("AddTerm.term must not be NaN".into());
                }
                ExprNode::Mul { coeff: mc, .. } if !num::is_exact_one(self, mc) => {
                    return Err("AddTerm.term must not be a Mul with coeff != 1".into());
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Checks canonical invariants of a candidate `Mul` slice before interning.
    pub(crate) fn check_mul_slice_invariants(
        &self,
        coeff: ExprId,
        comm: &[PowTerm],
        noncomm: &[ExprId],
    ) -> Result<(), String> {
        if !num::is_number(self, coeff) || num::is_any_zero(self, coeff) {
            return Err(format!(
                "Mul.coeff must be non-zero finite number: {:?}",
                self.node(coeff)
            ));
        }
        if comm.is_empty() && noncomm.is_empty() {
            return Err("Mul must have at least one commutative or noncomm factor".into());
        }
        if num::is_exact_one(self, coeff) && comm.len() == 1 && noncomm.is_empty() {
            return Err("Mul { coeff: 1, comm: [(b, e)], noncomm: [] } is forbidden".into());
        }
        if num::is_exact_one(self, coeff) && comm.is_empty() && noncomm.len() == 1 {
            return Err("Mul { coeff: 1, comm: [], noncomm: [a] } is forbidden".into());
        }
        for i in 0..comm.len() {
            let p = comm[i];
            if i > 0 && comm[i - 1].base >= p.base {
                return Err("Mul.comm must be strictly ascending by base ExprId".into());
            }
            if !self.is_commutative(p.base) {
                return Err("Mul.comm base must be commutative".into());
            }
            if num::is_any_zero(self, p.exp) {
                return Err("Mul.comm exp must not be zero".into());
            }
            if num::is_number(self, p.base) && num::is_exact_one(self, p.exp) {
                return Err("Mul.comm must not contain bare (Number, 1)".into());
            }
            if matches!(self.node(p.base), ExprNode::Pow { .. })
                && num::is_exact_one(self, p.exp)
            {
                return Err("Mul.comm must not contain (Pow(..), 1)".into());
            }
            if matches!(self.node(p.base), ExprNode::Mul { .. })
                && num::is_exact_one(self, p.exp)
            {
                return Err("Mul.comm must not contain a nested (Mul(..), 1)".into());
            }
            if matches!(self.node(p.base), ExprNode::Const(MathConst::NaN)) {
                return Err("Mul.comm must not contain NaN".into());
            }
        }
        for &nc in noncomm {
            if self.is_commutative(nc) {
                return Err("Mul.noncomm element must be non-commutative".into());
            }
            if matches!(self.node(nc), ExprNode::Mul { .. }) {
                return Err("Mul.noncomm must not contain a nested Mul".into());
            }
        }
        Ok(())
    }

    /// Returns `true` if the reachable subgraph contains any symbol or non-finite constant.
    fn has_symbol_or_nonfinite(&self, root: ExprId) -> bool {
        let mut stack = vec![root];
        let mut visited: FxHashSet<ExprId> = FxHashSet::default();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            match *self.node(id) {
                ExprNode::Symbol(_) => return true,
                ExprNode::Const(c) if c.is_nonfinite() => return true,
                ExprNode::Int(_)
                | ExprNode::Rat { .. }
                | ExprNode::BigInt(_)
                | ExprNode::BigRat(_)
                | ExprNode::Float64(_)
                | ExprNode::Const(_) => {}
                ExprNode::Add { coeff, terms } => {
                    stack.push(coeff);
                    for t in self.add_terms(terms) {
                        stack.push(t.term);
                        stack.push(t.coeff);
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
                ExprNode::NaryFn { args, .. } => {
                    for &a in self.expr_args(args) {
                        stack.push(a);
                    }
                }
            }
        }
        false
    }

    /// Conservatively returns `true` only when `id` is a provably non-zero finite constant
    /// (e.g. non-zero numbers, `I`/`pi`/`E`, `a + b*I`, `2**(1/2)`, `I**(-1/2)`).
    fn is_provably_nonzero_finite_const(&self, id: ExprId) -> bool {
        if num::is_number(self, id) {
            return !num::is_any_zero(self, id);
        }
        match *self.node(id) {
            ExprNode::Const(c) => !c.is_nonfinite(),
            ExprNode::Pow { base, exp } => {
                self.is_provably_nonzero_finite_const(base) && !self.has_symbol_or_nonfinite(exp)
            }
            ExprNode::Add { coeff, terms } => {
                let slice = self.add_terms(terms);
                if slice.len() == 1
                    && num::is_number(self, coeff)
                    && matches!(self.node(slice[0].term), ExprNode::Const(MathConst::I))
                    && num::is_number(self, slice[0].coeff)
                {
                    return !num::is_any_zero(self, coeff)
                        || !num::is_any_zero(self, slice[0].coeff);
                }
                false
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                noncomm.is_empty()
                    && !num::is_any_zero(self, coeff)
                    && num::is_number(self, coeff)
                    && self.pow_terms(comm).iter().all(|p| {
                        self.is_provably_nonzero_finite_const(p.base)
                            && !self.has_symbol_or_nonfinite(p.exp)
                    })
            }
            _ => false,
        }
    }

    /// Recursively (iteratively) verifies all canonical invariants of `root` and its subgraph.
    pub fn verify_invariants(&self, root: ExprId) -> Result<(), String> {
        let mut stack = vec![root];
        let mut visited: FxHashSet<ExprId> = FxHashSet::default();

        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            match *self.node(id) {
                ExprNode::Int(_) | ExprNode::BigInt(_) | ExprNode::Const(_) | ExprNode::Symbol(_) => {}
                ExprNode::Rat { num, den } => {
                    let d = den.get();
                    if d < 2 {
                        return Err(format!("Rat den < 2: {num}/{d}"));
                    }
                    if gcd_u128((num as i128).unsigned_abs(), d as u128) != 1 {
                        return Err(format!("Rat not reduced: {num}/{d}"));
                    }
                }
                ExprNode::BigRat(rid) => {
                    let r = self.big_rat(rid);
                    if r.denominator() < &2u8.into() {
                        return Err("BigRat den < 2".into());
                    }
                }
                ExprNode::Float64(bits) => {
                    let v = f64::from_bits(bits);
                    if !v.is_finite() {
                        return Err("Float64 must be finite".into());
                    }
                    if v == 0.0 && bits != 0.0_f64.to_bits() {
                        return Err("Float64 -0.0 must be normalized to +0.0".into());
                    }
                }
                ExprNode::Add { coeff, terms } => {
                    let slice = self.add_terms(terms);
                    self.check_add_slice_invariants(coeff, slice)?;
                    stack.push(coeff);
                    for t in slice {
                        stack.push(t.term);
                        stack.push(t.coeff);
                    }
                }
                ExprNode::Mul { coeff, comm, noncomm } => {
                    let c_slice = self.pow_terms(comm);
                    let nc_slice = self.expr_args(noncomm);
                    self.check_mul_slice_invariants(coeff, c_slice, nc_slice)?;
                    stack.push(coeff);
                    for p in c_slice {
                        stack.push(p.base);
                        stack.push(p.exp);
                    }
                    for &nc in nc_slice {
                        stack.push(nc);
                    }
                }
                ExprNode::Pow { base, exp } => {
                    if matches!(self.node(exp), ExprNode::Int(0) | ExprNode::Int(1)) {
                        return Err("Pow exp must not be exact 0 or 1".into());
                    }
                    if matches!(self.node(base), ExprNode::Const(MathConst::I))
                        && num::is_exact_int(self, exp)
                    {
                        return Err("Pow(I, int) must be reduced".into());
                    }
                    if matches!(
                        self.node(base),
                        ExprNode::Const(MathConst::NaN)
                    ) || matches!(self.node(exp), ExprNode::Const(MathConst::NaN))
                    {
                        return Err("Pow must not contain NaN".into());
                    }
                    stack.push(base);
                    stack.push(exp);
                }
                ExprNode::UnaryFn { arg, .. } => stack.push(arg),
                ExprNode::NaryFn { op, args } => {
                    let slice = self.expr_args(args);
                    match op {
                        crate::node::NaryOp::Atan2 => {
                            if slice.len() != 2 {
                                return Err("Atan2 must have exactly 2 args".into());
                            }
                        }
                        crate::node::NaryOp::Min | crate::node::NaryOp::Max => {
                            if slice.len() < 2 {
                                return Err("Min/Max must have at least 2 args".into());
                            }
                            for i in 1..slice.len() {
                                if slice[i - 1] >= slice[i] {
                                    return Err("Min/Max args must be strictly ascending by ExprId".into());
                                }
                            }
                            for &a in slice {
                                if matches!(self.node(a), ExprNode::NaryFn { op: o, .. } if *o == op) {
                                    return Err("Min/Max must not be nested".into());
                                }
                            }
                        }
                        crate::node::NaryOp::Derivative => {
                            if slice.len() < 2 {
                                return Err("Derivative must have at least 2 args".into());
                            }
                            for &v in &slice[1..] {
                                if !matches!(self.node(v), ExprNode::Symbol(_)) {
                                    return Err("Derivative variables must be symbols".into());
                                }
                            }
                        }
                        crate::node::NaryOp::Order => {
                            if slice.len() != 1 && slice.len() != 3 {
                                return Err("Order must have 1 or 3 args".into());
                            }
                        }
                        crate::node::NaryOp::AccumBounds => {
                            if slice.len() != 2 {
                                return Err("AccumBounds must have exactly 2 args".into());
                            }
                        }
                        crate::node::NaryOp::RootOf => {
                            if slice.len() != 3 {
                                return Err("RootOf must have exactly 3 args".into());
                            }
                            if !matches!(self.node(slice[1]), ExprNode::Symbol(_)) {
                                return Err("RootOf bound variable must be a Symbol".into());
                            }
                            if num::as_i64(self, slice[2]).is_none_or(|k| k < 0) {
                                return Err("RootOf index must be a non-negative integer".into());
                            }
                        }
                        crate::node::NaryOp::Integral => {
                            if slice.len() != 2 && slice.len() != 4 {
                                return Err("Integral must have 2 or 4 args".into());
                            }
                            if !matches!(self.node(slice[1]), ExprNode::Symbol(_)) {
                                return Err("Integral variable must be a Symbol".into());
                            }
                        }
                        crate::node::NaryOp::Subs => {
                            if slice.len() != 3 {
                                return Err("Subs must have exactly 3 args".into());
                            }
                            if !matches!(self.node(slice[1]), ExprNode::Symbol(_)) {
                                return Err("Subs variable must be a Symbol".into());
                            }
                        }
                        crate::node::NaryOp::User(fid) => {
                            if (fid.0 as usize) >= self.funcs.len() {
                                return Err("invalid FuncId in User node".into());
                            }
                        }
                    }
                    for &a in slice {
                        stack.push(a);
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn add(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, ArenaError> {
        self.add_many(&[a, b])
    }

    #[inline]
    pub fn sub(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, ArenaError> {
        let neg_b = self.neg(b)?;
        self.add(a, neg_b)
    }

    pub fn neg(&mut self, a: ExprId) -> Result<ExprId, ArenaError> {
        if num::is_number(self, a) {
            return num::num_neg(self, a);
        }
        match *self.node(a) {
            ExprNode::Const(MathConst::Inf) => return self.intern_const(MathConst::NegInf),
            ExprNode::Const(MathConst::NegInf) => return self.intern_const(MathConst::Inf),
            ExprNode::Const(MathConst::Zoo) => return Ok(a),
            ExprNode::Const(MathConst::NaN) => return Ok(a),
            _ => {}
        }
        let neg_one = self.intern_int(-1)?;
        self.mul(neg_one, a)
    }

    #[inline]
    pub fn mul(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, ArenaError> {
        self.mul_many(&[a, b])
    }

    pub fn div(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, ArenaError> {
        let a_is_inf = matches!(
            self.node(a),
            ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo)
        );
        let b_is_inf = matches!(
            self.node(b),
            ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo)
        );
        if a_is_inf && num::is_any_zero(self, b) {
            return Ok(a);
        }
        if a_is_inf && b_is_inf {
            return self.intern_const(MathConst::NaN);
        }
        let neg_one = self.intern_int(-1)?;
        let inv_b = self.pow(b, neg_one)?;
        self.mul(a, inv_b)
    }

    /// Splits a non-number `Add` operand into `(numeric_coeff, unit_term)`.
    fn split_add_term(&mut self, id: ExprId) -> Result<(ExprId, ExprId), ArenaError> {
        let (coeff, comm, noncomm) = match *self.node(id) {
            ExprNode::Mul { coeff, comm, noncomm } => (coeff, comm, noncomm),
            _ => return Ok((self.intern_int(1)?, id)),
        };
        if num::is_exact_one(self, coeff) {
            return Ok((coeff, id));
        }

        let unit = if comm.len == 1 && noncomm.is_empty() {
            let p = self.pow_terms[comm.start as usize];
            if num::is_exact_one(self, p.exp) {
                p.base
            } else {
                self.intern_pow_raw(p.base, p.exp)?
            }
        } else if comm.is_empty() && noncomm.len == 1 {
            self.expr_args[noncomm.start as usize]
        } else {
            let one = self.intern_int(1)?;
            let pow_mark = self.scratch_pow.len();
            let args_mark = self.scratch_args.len();
            let comm_len = comm.len as usize;
            let comm_start = comm.start as usize;
            self.scratch_pow.reserve(comm_len);
            for i in comm_start..(comm_start + comm_len) {
                let p = self.pow_terms[i];
                self.scratch_pow.push(p);
            }
            let nc_len = noncomm.len as usize;
            let nc_start = noncomm.start as usize;
            self.scratch_args.reserve(nc_len);
            for i in nc_start..(nc_start + nc_len) {
                let nc = self.expr_args[i];
                self.scratch_args.push(nc);
            }
            self.intern_mul_from_scratch(one, pow_mark, args_mark)?
        };
        Ok((coeff, unit))
    }

    pub fn add_many(&mut self, args: &[ExprId]) -> Result<ExprId, ArenaError> {
        if args.is_empty() {
            return self.intern_int(0);
        }
        if args.len() == 1 {
            return Ok(args[0]);
        }

        // Flatten nested Add nodes.
        let mut flat: Vec<ExprId> = Vec::with_capacity(args.len());
        for &arg in args {
            match *self.node(arg) {
                ExprNode::Const(MathConst::NaN) => return self.intern_const(MathConst::NaN),
                ExprNode::Add { coeff, terms } => {
                    if !num::is_exact_zero(self, coeff) {
                        flat.push(coeff);
                    }
                    let start = terms.start as usize;
                    let end = start + terms.len as usize;
                    for i in start..end {
                        let t = self.add_terms[i];
                        if num::is_exact_one(self, t.coeff) {
                            flat.push(t.term);
                        } else {
                            let prod = self.mul(t.coeff, t.term)?;
                            flat.push(prod);
                        }
                    }
                }
                _ => flat.push(arg),
            }
        }

        let mut const_coeff = self.intern_int(0)?;
        let mut inf_state = InfState::None;
        let mut term_map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
        let mut term_order: Vec<ExprId> = Vec::new();

        for arg in flat {
            match *self.node(arg) {
                ExprNode::Const(MathConst::NaN) => return self.intern_const(MathConst::NaN),
                ExprNode::Const(MathConst::Inf) => {
                    inf_state = match inf_state {
                        InfState::None | InfState::PosInf => InfState::PosInf,
                        InfState::NegInf | InfState::Zoo => {
                            return self.intern_const(MathConst::NaN);
                        }
                    };
                    continue;
                }
                ExprNode::Const(MathConst::NegInf) => {
                    inf_state = match inf_state {
                        InfState::None | InfState::NegInf => InfState::NegInf,
                        InfState::PosInf | InfState::Zoo => {
                            return self.intern_const(MathConst::NaN);
                        }
                    };
                    continue;
                }
                ExprNode::Const(MathConst::Zoo) => {
                    inf_state = match inf_state {
                        InfState::None => InfState::Zoo,
                        InfState::PosInf | InfState::NegInf | InfState::Zoo => {
                            return self.intern_const(MathConst::NaN);
                        }
                    };
                    continue;
                }
                _ => {}
            }

            if num::is_number(self, arg) {
                const_coeff = num::num_add(self, const_coeff, arg)?;
                continue;
            }

            let (c, unit) = self.split_add_term(arg)?;
            if let Some(&prev) = term_map.get(&unit) {
                let sum = num::num_add(self, prev, c)?;
                if num::is_any_zero(self, sum) {
                    term_map.remove(&unit);
                } else {
                    term_map.insert(unit, sum);
                }
            } else if !num::is_any_zero(self, c) {
                term_map.insert(unit, c);
            }
        }

        // Fold surviving infinity constant if any.
        if inf_state != InfState::None {
            let inf_const = match inf_state {
                InfState::PosInf => self.intern_const(MathConst::Inf)?,
                InfState::NegInf => self.intern_const(MathConst::NegInf)?,
                InfState::Zoo => self.intern_const(MathConst::Zoo)?,
                InfState::None => unreachable!(),
            };
            // Finite numeric constant is absorbed into oo / -oo / zoo.
            const_coeff = self.intern_int(0)?;
            // `zoo` absorbs any finite constant expression without free symbols or non-finite parts
            // (e.g. `zoo + I`, `zoo + sqrt(2)`, `zoo + I**(-1/2)` -> `zoo`).
            if inf_state == InfState::Zoo {
                let mut to_remove = Vec::new();
                for &u in term_map.keys() {
                    if !self.has_symbol_or_nonfinite(u) {
                        to_remove.push(u);
                    }
                }
                for u in to_remove {
                    term_map.remove(&u);
                }
            }
            if term_map.is_empty() {
                return Ok(inf_const);
            }
            let one = self.intern_int(1)?;
            let opp_inf = match inf_state {
                InfState::PosInf => self.intern_const(MathConst::NegInf)?,
                InfState::NegInf => self.intern_const(MathConst::Inf)?,
                InfState::Zoo => self.intern_const(MathConst::Zoo)?,
                InfState::None => unreachable!(),
            };
            if term_map.contains_key(&opp_inf) {
                return self.intern_const(MathConst::NaN);
            }
            term_map.entry(inf_const).or_insert_with(|| {
                term_order.push(inf_const);
                one
            });
        }

        // Collect live terms directly from `term_map` (avoids duplicate entries if a term
        // canceled to zero and was re-inserted during accumulation).
        let mut live: Vec<AddTerm> = term_map
            .into_iter()
            .map(|(term, coeff)| AddTerm { term, coeff })
            .collect();
        let _ = term_order;

        if live.is_empty() {
            return Ok(const_coeff);
        }

        // Normalize Float64(0.0) away when symbolic terms exist (SymPy: 0.0 + x == x).
        if num::is_float_zero(self, const_coeff) {
            const_coeff = self.intern_int(0)?;
        }

        if num::is_exact_zero(self, const_coeff) && live.len() == 1 {
            let t = live[0];
            if num::is_exact_one(self, t.coeff) {
                return Ok(t.term);
            }
            return self.mul(t.coeff, t.term);
        }

        live.sort_unstable_by_key(|t| t.term);

        // Big-O merging & absorption (skipped on the hot path when no Order terms exist).
        if live.iter().any(|t| self.is_order_term(t.term)) {
            return self.finalize_add_with_order(const_coeff, live);
        }

        let mark = self.scratch_add.len();
        self.scratch_add.extend_from_slice(&live);
        self.intern_add_from_scratch(const_coeff, mark)
    }

    /// Parses a univariate `O(base**n)` or `O(base**n, (var, point))` into `(base, var, point, exp_num, exp_den)`.
    #[allow(clippy::type_complexity)]
    fn parse_order_spec(
        &self,
        id: ExprId,
    ) -> Option<(ExprId, Option<ExprId>, Option<ExprId>, i128, u128)> {
        let ExprNode::NaryFn {
            op: crate::node::NaryOp::Order,
            args,
        } = *self.node(id)
        else {
            return None;
        };
        let slice = self.expr_args(args);
        let (arg0, var, pt) = match slice.len() {
            1 => (slice[0], None, None),
            3 => (slice[0], Some(slice[1]), Some(slice[2])),
            _ => return None,
        };
        let (base, en, ed) = self.extract_base_rat_exp(arg0)?;
        Some((base, var, pt, en, ed))
    }

    fn extract_base_rat_exp(&self, id: ExprId) -> Option<(ExprId, i128, u128)> {
        match *self.node(id) {
            ExprNode::Pow { base, exp } => {
                if let Some(k) = num::as_i64(self, exp) {
                    Some((base, k as i128, 1))
                } else if let Some((p, q)) = num::as_small_rat(self, exp) {
                    Some((base, p as i128, q as u128))
                } else {
                    None
                }
            }
            _ => Some((id, 1, 1)),
        }
    }

    fn cmp_rat_i128(n1: i128, d1: u128, n2: i128, d2: u128) -> std::cmp::Ordering {
        // Safe for typical small series exponents; widen if needed.
        if let (Some(lhs), Some(rhs)) = (n1.checked_mul(d2 as i128), n2.checked_mul(d1 as i128)) {
            lhs.cmp(&rhs)
        } else {
            let f1 = (n1 as f64) / (d1 as f64);
            let f2 = (n2 as f64) / (d2 as f64);
            f1.total_cmp(&f2)
        }
    }

    fn finalize_add_with_order(
        &mut self,
        mut const_coeff: ExprId,
        live: Vec<AddTerm>,
    ) -> Result<ExprId, ArenaError> {
        let one = self.intern_int(1)?;
        let zero = self.intern_int(0)?;
        // Deduplicate & merge `Order` terms by `(base, var, point)` keeping the minimum exponent.
        #[allow(clippy::type_complexity)]
        let mut merged_orders: Vec<(ExprId, Option<ExprId>, Option<ExprId>, i128, u128, ExprId)> =
            Vec::new();
        let mut other_orders: Vec<ExprId> = Vec::new();
        let mut normals: Vec<AddTerm> = Vec::new();

        for t in live {
            if matches!(
                self.node(t.term),
                ExprNode::NaryFn {
                    op: crate::node::NaryOp::Order, ..
                }
            ) {
                if let Some((base, var, pt, en, ed)) = self.parse_order_spec(t.term) {
                    let is_at_inf = pt.is_some_and(|p| {
                        matches!(
                            self.node(p),
                            ExprNode::Const(MathConst::Inf | MathConst::NegInf)
                        )
                    });
                    if let Some(existing) = merged_orders
                        .iter_mut()
                        .find(|(b, v, p, _, _, _)| *b == base && *v == var && *p == pt)
                    {
                        let ord = Self::cmp_rat_i128(en, ed, existing.3, existing.4);
                        let take_new = if is_at_inf { ord.is_gt() } else { ord.is_lt() };
                        if take_new {
                            existing.3 = en;
                            existing.4 = ed;
                            existing.5 = t.term;
                        }
                    } else {
                        merged_orders.push((base, var, pt, en, ed, t.term));
                    }
                } else if !other_orders.contains(&t.term) {
                    other_orders.push(t.term);
                }
            } else {
                normals.push(t);
            }
        }

        // Absorb normal terms dominated by any univariate `O(base**min_n)`.
        let mut kept: Vec<AddTerm> = Vec::with_capacity(normals.len() + merged_orders.len() + other_orders.len());
        for t in normals {
            let mut absorbed = false;
            for &(base, var, pt, min_n, min_d, _) in &merged_orders {
                let is_at_inf = pt.is_some_and(|p| {
                    matches!(
                        self.node(p),
                        ExprNode::Const(MathConst::Inf | MathConst::NegInf)
                    )
                });
                let target_sym = var.unwrap_or(base);
                // Direct `c * base**k` check.
                if let Some((tb, tn, td)) = self.extract_base_rat_exp(t.term)
                    && tb == base
                {
                    let ord = Self::cmp_rat_i128(tn, td, min_n, min_d);
                    if if is_at_inf { ord.is_le() } else { ord.is_ge() } {
                        absorbed = true;
                        break;
                    }
                }
                // Product `c * base**k` where `c` is independent of `target_sym` (for centered-at-0).
                if pt.is_none()
                    && let ExprNode::Mul { comm, noncomm, .. } = *self.node(t.term)
                    && noncomm.is_empty()
                {
                    let pts = self.pow_terms(comm);
                    let mut exp_of_base: Option<(i128, u128)> = None;
                    let mut other_has_sym = false;
                    for p in pts {
                        if p.base == base {
                            if let Some(k) = num::as_i64(self, p.exp) {
                                exp_of_base = Some((k as i128, 1));
                            } else if let Some((pn, pd)) = num::as_small_rat(self, p.exp) {
                                exp_of_base = Some((pn as i128, pd as u128));
                            }
                        } else if p.base == target_sym {
                            other_has_sym = true;
                        }
                    }
                    if !other_has_sym
                        && let Some((tn, td)) = exp_of_base
                        && Self::cmp_rat_i128(tn, td, min_n, min_d).is_ge()
                    {
                        absorbed = true;
                        break;
                    }
                }
            }
            if !absorbed {
                kept.push(t);
            }
        }

        // Absorb constant term if any centered-at-0 order has exponent `<= 0`
        // or any `x -> ±oo` order has exponent `>= 0`.
        if !num::is_exact_zero(self, const_coeff)
            && merged_orders.iter().any(|(_, _, pt, min_n, _, _)| {
                let is_at_inf = pt.is_some_and(|p| {
                    matches!(
                        self.node(p),
                        ExprNode::Const(MathConst::Inf | MathConst::NegInf)
                    )
                });
                (pt.is_none() && *min_n <= 0) || (is_at_inf && *min_n >= 0)
            })
        {
            const_coeff = zero;
        }

        for (_, _, _, _, _, oid) in merged_orders {
            kept.push(AddTerm {
                term: oid,
                coeff: one,
            });
        }
        for oid in other_orders {
            kept.push(AddTerm {
                term: oid,
                coeff: one,
            });
        }

        if kept.is_empty() {
            return Ok(const_coeff);
        }
        if num::is_exact_zero(self, const_coeff) && kept.len() == 1 {
            let t = kept[0];
            return if num::is_exact_one(self, t.coeff) {
                Ok(t.term)
            } else {
                self.mul(t.coeff, t.term)
            };
        }
        kept.sort_unstable_by_key(|t| t.term);
        let mark = self.scratch_add.len();
        self.scratch_add.extend_from_slice(&kept);
        self.intern_add_from_scratch(const_coeff, mark)
    }

    pub fn mul_many(&mut self, args: &[ExprId]) -> Result<ExprId, ArenaError> {
        if args.is_empty() {
            return self.intern_int(1);
        }
        if args.len() == 1 {
            return Ok(args[0]);
        }

        // Flatten nested Mul nodes while preserving exact left-to-right noncomm order.
        let mut flat: Vec<ExprId> = Vec::with_capacity(args.len());
        let mut stack: Vec<ExprId> = args.iter().rev().copied().collect();
        while let Some(arg) = stack.pop() {
            match *self.node(arg) {
                ExprNode::Const(MathConst::NaN) => return self.intern_const(MathConst::NaN),
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    // Push in reverse so pop order is: coeff, comm..., noncomm...
                    let nc_start = noncomm.start as usize;
                    let nc_end = nc_start + noncomm.len as usize;
                    for i in (nc_start..nc_end).rev() {
                        stack.push(self.expr_args[i]);
                    }
                    let c_start = comm.start as usize;
                    let c_end = c_start + comm.len as usize;
                    for i in (c_start..c_end).rev() {
                        let p = self.pow_terms[i];
                        if num::is_exact_one(self, p.exp) {
                            stack.push(p.base);
                        } else {
                            let pow_id = self.intern_pow_raw(p.base, p.exp)?;
                            stack.push(pow_id);
                        }
                    }
                    if !num::is_exact_one(self, coeff) {
                        stack.push(coeff);
                    }
                }
                _ => flat.push(arg),
            }
        }

        // Pre-scan zero & infinity so 0 * oo = nan and 0 * x = 0 regardless of order.
        let mut has_zero = false;
        let mut has_inf = false;
        for &arg in &flat {
            if num::is_any_zero(self, arg) {
                has_zero = true;
            } else if matches!(
                self.node(arg),
                ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo)
            ) {
                has_inf = true;
            }
        }
        if has_zero {
            return if has_inf {
                self.intern_const(MathConst::NaN)
            } else {
                self.intern_int(0)
            };
        }

        let mut coeff = self.intern_int(1)?;
        let mut inf_state = InfState::None;
        let mut comm_map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
        let mut comm_order: Vec<ExprId> = Vec::new();
        let mut nc_stack: Vec<(ExprId, ExprId)> = Vec::new();

        for arg in flat {
            match *self.node(arg) {
                ExprNode::Const(MathConst::Inf) => {
                    inf_state = match inf_state {
                        InfState::None | InfState::PosInf => InfState::PosInf,
                        InfState::NegInf => InfState::NegInf,
                        InfState::Zoo => InfState::Zoo,
                    };
                    continue;
                }
                ExprNode::Const(MathConst::NegInf) => {
                    inf_state = match inf_state {
                        InfState::None => InfState::NegInf,
                        InfState::PosInf => InfState::NegInf,
                        InfState::NegInf => InfState::PosInf,
                        InfState::Zoo => InfState::Zoo,
                    };
                    continue;
                }
                ExprNode::Const(MathConst::Zoo) => {
                    inf_state = InfState::Zoo;
                    continue;
                }
                _ => {}
            }

            if num::is_number(self, arg) {
                coeff = num::num_mul(self, coeff, arg)?;
                continue;
            }

            if self.is_commutative(arg) {
                let (base, exp) = match *self.node(arg) {
                    ExprNode::Pow { base, exp } if self.is_commutative(base) => (base, exp),
                    _ => (arg, self.intern_int(1)?),
                };
                if let Some(prev_exp) = comm_map.get(&base).copied() {
                    let new_exp = self.add(prev_exp, exp)?;
                    if num::is_any_zero(self, new_exp) {
                        comm_map.remove(&base);
                    } else {
                        comm_map.insert(base, new_exp);
                    }
                } else {
                    comm_map.insert(base, exp);
                    comm_order.push(base);
                }
            } else {
                // Non-commutative: unpack Pow(b, e) only if base itself is non-commutative.
                let (base, mut exp) = match *self.node(arg) {
                    ExprNode::Pow { base, exp } if !self.is_commutative(base) => (base, exp),
                    _ => (arg, self.intern_int(1)?),
                };
                let mut cancelled = false;
                while let Some(&(last_base, last_exp)) = nc_stack.last() {
                    if last_base != base {
                        break;
                    }
                    nc_stack.pop();
                    exp = self.add(last_exp, exp)?;
                    if num::is_any_zero(self, exp) {
                        cancelled = true;
                        break;
                    }
                }
                if !cancelled {
                    nc_stack.push((base, exp));
                }
            }
        }

        // Reduce collected commutative powers:
        // - Const(I)**k (k integer) folds mod 4 into coeff and optional I.
        // - Numeric base**exp (e.g. 2**(1/2)*2**(1/2) = 2**1) folds back into coeff.
        let mut comm_factors: Vec<PowTerm> = Vec::with_capacity(comm_order.len());
        let mut seen_comm: FxHashSet<ExprId> = FxHashSet::default();
        for (idx, &base) in comm_order.iter().enumerate() {
            if !seen_comm.insert(base) {
                continue;
            }
            let Some(&exp) = comm_map.get(&base) else {
                continue;
            };
            if matches!(self.node(base), ExprNode::Const(MathConst::I))
                && let Some(k) = num::as_i64(self, exp)
            {
                match k.rem_euclid(4) {
                    0 => {}
                    1 => comm_factors.push(PowTerm {
                        base,
                        exp: self.intern_int(1)?,
                    }),
                    2 => {
                        let neg_one = self.intern_int(-1)?;
                        coeff = num::num_mul(self, coeff, neg_one)?;
                    }
                    3 => {
                        let neg_one = self.intern_int(-1)?;
                        coeff = num::num_mul(self, coeff, neg_one)?;
                        comm_factors.push(PowTerm {
                            base,
                            exp: self.intern_int(1)?,
                        });
                    }
                    _ => unreachable!(),
                }
                continue;
            }

            if num::is_number(self, base) {
                if num::is_exact_one(self, exp) {
                    coeff = num::num_mul(self, coeff, base)?;
                    continue;
                }
                let evaluated = self.pow(base, exp)?;
                if num::is_number(self, evaluated) {
                    coeff = num::num_mul(self, coeff, evaluated)?;
                    continue;
                }
                if let ExprNode::Pow { base: eb, exp: ee } = *self.node(evaluated)
                    && eb == base
                    && ee == exp
                {
                    comm_factors.push(PowTerm { base, exp });
                    continue;
                }
                // Lossless re-merge of simplified factor (e.g. 2**(3/2) -> 2*2**(1/2)):
                // keep ALL remaining unvisited factors from comm_order and inf_state.
                let mut sub_args = vec![coeff, evaluated];
                for p in &comm_factors {
                    sub_args.push(if num::is_exact_one(self, p.exp) {
                        p.base
                    } else {
                        self.intern_pow_raw(p.base, p.exp)?
                    });
                }
                for &rem_base in &comm_order[idx + 1..] {
                    if !seen_comm.insert(rem_base) {
                        continue;
                    }
                    if let Some(&rem_exp) = comm_map.get(&rem_base) {
                        sub_args.push(if num::is_exact_one(self, rem_exp) {
                            rem_base
                        } else {
                            self.intern_pow_raw(rem_base, rem_exp)?
                        });
                    }
                }
                match inf_state {
                    InfState::None => {}
                    InfState::PosInf => sub_args.push(self.intern_const(MathConst::Inf)?),
                    InfState::NegInf => sub_args.push(self.intern_const(MathConst::NegInf)?),
                    InfState::Zoo => sub_args.push(self.intern_const(MathConst::Zoo)?),
                }
                for &(b, e) in &nc_stack {
                    sub_args.push(if num::is_exact_one(self, e) {
                        b
                    } else {
                        self.pow(b, e)?
                    });
                }
                return self.mul_many(&sub_args);
            }

            // Ensure (Pow(..), 1) and (Mul(..), 1) never enter comm_factors.
            if num::is_exact_one(self, exp)
                && matches!(self.node(base), ExprNode::Pow { .. } | ExprNode::Mul { .. })
            {
                let mut sub_args = vec![coeff, base];
                for p in &comm_factors {
                    sub_args.push(if num::is_exact_one(self, p.exp) {
                        p.base
                    } else {
                        self.intern_pow_raw(p.base, p.exp)?
                    });
                }
                for &rem_base in &comm_order[idx + 1..] {
                    if !seen_comm.insert(rem_base) {
                        continue;
                    }
                    if let Some(&rem_exp) = comm_map.get(&rem_base) {
                        sub_args.push(if num::is_exact_one(self, rem_exp) {
                            rem_base
                        } else {
                            self.intern_pow_raw(rem_base, rem_exp)?
                        });
                    }
                }
                match inf_state {
                    InfState::None => {}
                    InfState::PosInf => sub_args.push(self.intern_const(MathConst::Inf)?),
                    InfState::NegInf => sub_args.push(self.intern_const(MathConst::NegInf)?),
                    InfState::Zoo => sub_args.push(self.intern_const(MathConst::Zoo)?),
                }
                for &(b, e) in &nc_stack {
                    sub_args.push(if num::is_exact_one(self, e) {
                        b
                    } else {
                        self.pow(b, e)?
                    });
                }
                return self.mul_many(&sub_args);
            }

            comm_factors.push(PowTerm { base, exp });
        }

        // Absorb real numeric coeff into surviving infinity state.
        if inf_state != InfState::None {
            match inf_state {
                InfState::Zoo => {
                    coeff = self.intern_int(1)?;
                    // Zoo absorbs provably non-zero finite constant factors (e.g. I, sqrt(2), 1 + I).
                    comm_factors.retain(|p| {
                        !(self.is_provably_nonzero_finite_const(p.base)
                            && !self.has_symbol_or_nonfinite(p.exp))
                    });
                    if comm_factors.is_empty() && nc_stack.is_empty() {
                        return self.intern_const(MathConst::Zoo);
                    }
                    let zoo = self.intern_const(MathConst::Zoo)?;
                    let one = self.intern_int(1)?;
                    comm_factors.push(PowTerm { base: zoo, exp: one });
                }
                InfState::PosInf | InfState::NegInf => {
                    if num::is_positive_num(self, coeff) {
                        coeff = self.intern_int(1)?;
                    } else if num::is_negative_num(self, coeff) {
                        inf_state = match inf_state {
                            InfState::PosInf => InfState::NegInf,
                            InfState::NegInf => InfState::PosInf,
                            _ => unreachable!(),
                        };
                        coeff = self.intern_int(1)?;
                    }
                    if comm_factors.is_empty() && nc_stack.is_empty() {
                        return self.intern_const(if inf_state == InfState::PosInf {
                            MathConst::Inf
                        } else {
                            MathConst::NegInf
                        });
                    }
                    let oo = self.intern_const(MathConst::Inf)?;
                    let one = self.intern_int(1)?;
                    comm_factors.push(PowTerm { base: oo, exp: one });
                    if inf_state == InfState::NegInf {
                        coeff = self.intern_int(-1)?;
                    }
                }
                InfState::None => unreachable!(),
            }
        }

        // Materialize non-commutative stack.
        let mut nc_factors: Vec<ExprId> = Vec::with_capacity(nc_stack.len());
        for (b, e) in nc_stack {
            let item = if num::is_exact_one(self, e) {
                b
            } else {
                self.pow(b, e)?
            };
            nc_factors.push(item);
        }

        // Absorb finite non-zero scalar into a lone `Order(...)` node: `2*O(x**3) -> O(x**3)`.
        if !num::is_exact_one(self, coeff)
            && nc_factors.is_empty()
            && comm_factors.len() == 1
            && num::is_exact_one(self, comm_factors[0].exp)
            && matches!(
                self.node(comm_factors[0].base),
                ExprNode::NaryFn {
                    op: crate::node::NaryOp::Order, ..
                }
            )
        {
            return Ok(comm_factors[0].base);
        }

        // Distribute a scalar coeff across a single Add factor (both commutative AND
        // non-commutative Add — scalar multiplication always distributes in any ring!).
        // This guarantees `AddTerm.term` NEVER holds a nested `Add`:
        //   `1 - (1 + A) -> -A`, `(A + B) - A -> B`, `2*(A + B) - (A + B) -> A + B`.
        let single_add_id = if !num::is_exact_one(self, coeff) {
            if nc_factors.is_empty()
                && comm_factors.len() == 1
                && num::is_exact_one(self, comm_factors[0].exp)
            {
                Some(comm_factors[0].base)
            } else if comm_factors.is_empty() && nc_factors.len() == 1 {
                Some(nc_factors[0])
            } else {
                None
            }
        } else {
            None
        };
        if let Some(add_id) = single_add_id
            && let ExprNode::Add {
                coeff: add_c,
                terms: add_span,
            } = *self.node(add_id)
        {
            let mut dist: Vec<ExprId> = Vec::with_capacity(add_span.len as usize + 1);
            if !num::is_exact_zero(self, add_c) {
                dist.push(num::num_mul(self, coeff, add_c)?);
            }
            let start = add_span.start as usize;
            let end = start + add_span.len as usize;
            for i in start..end {
                let t = self.add_terms[i];
                let new_c = num::num_mul(self, coeff, t.coeff)?;
                dist.push(self.mul(new_c, t.term)?);
            }
            return self.add_many(&dist);
        }

        // Collapse degenerate Mul forms so canonical invariants always hold.
        if comm_factors.is_empty() && nc_factors.is_empty() {
            return Ok(coeff);
        }
        if num::is_exact_one(self, coeff) && comm_factors.len() == 1 && nc_factors.is_empty() {
            let p = comm_factors[0];
            return if num::is_exact_one(self, p.exp) {
                Ok(p.base)
            } else {
                self.intern_pow_raw(p.base, p.exp)
            };
        }
        if num::is_exact_one(self, coeff) && comm_factors.is_empty() && nc_factors.len() == 1 {
            return Ok(nc_factors[0]);
        }

        comm_factors.sort_unstable_by_key(|p| p.base);

        let pow_mark = self.scratch_pow.len();
        let args_mark = self.scratch_args.len();
        self.scratch_pow.extend_from_slice(&comm_factors);
        self.scratch_args.extend_from_slice(&nc_factors);
        self.intern_mul_from_scratch(coeff, pow_mark, args_mark)
    }

    /// Canonical power constructor matching SymPy 1.14 edge cases and preserving branch cuts.
    pub fn pow(&mut self, base: ExprId, exp: ExprId) -> Result<ExprId, ArenaError> {
        // x**0 == 1 (including 0**0, oo**0, zoo**0, nan**0, 0.0**0).
        if num::is_exact_zero(self, exp) {
            return self.intern_int(1);
        }
        if matches!(self.node(base), ExprNode::Const(MathConst::NaN))
            || matches!(self.node(exp), ExprNode::Const(MathConst::NaN))
        {
            return self.intern_const(MathConst::NaN);
        }
        if num::is_exact_one(self, exp) {
            return Ok(base);
        }

        // 0**0.0 == 1 in SymPy.
        if num::is_any_zero(self, base) && num::is_float_zero(self, exp) {
            return self.intern_int(1);
        }

        // 1**exp rules.
        if num::is_exact_one(self, base) {
            if matches!(
                self.node(exp),
                ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo)
            ) {
                return self.intern_const(MathConst::NaN);
            }
            if num::is_number(self, exp) {
                return Ok(base);
            }
            return self.intern_int(1);
        }

        // 0**exp rules.
        if num::is_any_zero(self, base) {
            if num::is_positive_num(self, exp) {
                return self.intern_int(0);
            }
            if num::is_negative_num(self, exp) {
                return self.intern_const(MathConst::Zoo);
            }
            return match *self.node(exp) {
                ExprNode::Const(MathConst::Inf) => self.intern_int(0),
                ExprNode::Const(MathConst::NegInf) => self.intern_const(MathConst::Zoo),
                ExprNode::Const(MathConst::Zoo) => self.intern_const(MathConst::NaN),
                _ => self.intern_pow_raw(base, exp),
            };
        }

        // Non-finite base rules.
        match *self.node(base) {
            ExprNode::Const(MathConst::Inf) => {
                if num::is_positive_num(self, exp) {
                    return Ok(base);
                }
                if num::is_negative_num(self, exp) {
                    return self.intern_int(0);
                }
            }
            ExprNode::Const(MathConst::NegInf) => {
                if let Some(k) = num::as_i64(self, exp) {
                    return if k < 0 {
                        self.intern_int(0)
                    } else if (k & 1) == 0 {
                        self.intern_const(MathConst::Inf)
                    } else {
                        self.intern_const(MathConst::NegInf)
                    };
                }
                if num::is_negative_num(self, exp) {
                    return self.intern_int(0);
                }
            }
            ExprNode::Const(MathConst::Zoo) => {
                if num::is_positive_num(self, exp) {
                    return Ok(base);
                }
                if num::is_negative_num(self, exp) {
                    return self.intern_int(0);
                }
            }
            _ => {}
        }

        // Const(I) integer powers.
        if matches!(self.node(base), ExprNode::Const(MathConst::I))
            && let Some(k) = num::as_i64(self, exp)
        {
            return match k.rem_euclid(4) {
                0 => self.intern_int(1),
                1 => Ok(base),
                2 => self.intern_int(-1),
                3 => {
                    let neg_one = self.intern_int(-1)?;
                    self.mul(neg_one, base)
                }
                _ => unreachable!(),
            };
        }

        // Numeric base powers.
        if num::is_number(self, base) {
            if let Some(k) = num::as_i64(self, exp) {
                if let Some(res) = num::num_pow_int(self, base, k)? {
                    return Ok(res);
                }
                return self.intern_pow_raw(base, exp);
            }
            if let Some((p, q)) = num::as_small_rat(self, exp) {
                if let Some(res) = num::num_pow_rat(self, base, p, q)? {
                    return Ok(res);
                }
                return self.intern_pow_raw(base, exp);
            }
            if num::is_float(self, exp) {
                let ef = num::to_f64(self, exp);
                if num::is_exact_neg_one(self, base) && ef == 0.5 {
                    let one_f = self.intern_float64(1.0)?;
                    let i_const = self.intern_const(MathConst::I)?;
                    return self.mul(one_f, i_const);
                }
                if !num::is_negative_num(self, base) {
                    let bf = num::to_f64(self, base);
                    return self.intern_float64(bf.powf(ef));
                }
                if ef == 0.5 {
                    let bf = num::to_f64(self, base);
                    let mag = self.intern_float64((-bf).sqrt())?;
                    let i_const = self.intern_const(MathConst::I)?;
                    return self.mul(mag, i_const);
                }
            }
            return self.intern_pow_raw(base, exp);
        }

        // (b ** e1) ** n  =>  b ** (e1 * n) when n is an exact integer.
        if let ExprNode::Pow {
            base: inner_b,
            exp: inner_e,
        } = *self.node(base)
        {
            if num::is_exact_int(self, exp) {
                let new_e = self.mul(inner_e, exp)?;
                return self.pow(inner_b, new_e);
            }
            // Assumption-gated sqrt(b**2) simplification matching SymPy 1.14:
            // - nonnegative b -> b
            // - negative b    -> -b
            // - real b        -> Abs(b)
            // - unknown b     -> keep sqrt(b**2)
            if matches!(self.node(inner_e), ExprNode::Int(2))
                && num::as_small_rat(self, exp) == Some((1, 2))
            {
                if self.is_nonnegative(inner_b) == crate::assumptions::TriBool::True {
                    return Ok(inner_b);
                }
                if self.is_negative(inner_b) == crate::assumptions::TriBool::True {
                    return self.neg(inner_b);
                }
                if self.is_real(inner_b) == crate::assumptions::TriBool::True {
                    return self.abs(inner_b);
                }
            }
        }

        // Mul ** exp rules.
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *self.node(base)
        {
            // Case A: exact integer exponent -> pull out coeff and commutative factors;
            // keep multi-factor noncomm products wrapped (e.g. (A*B)**2 stays (A*B)**2).
            if num::is_exact_int(self, exp) {
                let mut factors: Vec<ExprId> = Vec::with_capacity(comm.len as usize + 2);
                if !num::is_exact_one(self, coeff) {
                    factors.push(self.pow(coeff, exp)?);
                }
                let c_start = comm.start as usize;
                let c_end = c_start + comm.len as usize;
                for i in c_start..c_end {
                    let p = self.pow_terms[i];
                    let new_e = self.mul(p.exp, exp)?;
                    factors.push(self.pow(p.base, new_e)?);
                }
                if noncomm.len == 1 {
                    let nc = self.expr_args[noncomm.start as usize];
                    factors.push(self.pow(nc, exp)?);
                } else if noncomm.len > 1 {
                    let one = self.intern_int(1)?;
                    let pow_mark = self.scratch_pow.len();
                    let args_mark = self.scratch_args.len();
                    let nc_start = noncomm.start as usize;
                    let nc_end = nc_start + noncomm.len as usize;
                    for i in nc_start..nc_end {
                        let nc = self.expr_args[i];
                        self.scratch_args.push(nc);
                    }
                    let nc_mul = self.intern_mul_from_scratch(one, pow_mark, args_mark)?;
                    factors.push(self.intern_pow_raw(nc_mul, exp)?);
                }
                return self.mul_many(&factors);
            }

            // Case B: exact rational exponent (branch-cut safe!):
            // Extract ONLY the strictly positive numeric magnitude |coeff|.
            // e.g. (-4*x)**(1/2) -> 2*(-x)**(1/2), NEVER 2*I*sqrt(x).
            if let Some((_, _q)) = num::as_small_rat(self, exp)
                && num::is_exact_real_num(self, coeff)
                && !num::is_exact_one(self, coeff)
                && !num::is_exact_neg_one(self, coeff)
            {
                let is_neg = num::is_negative_num(self, coeff);
                let mag = if is_neg {
                    num::num_neg(self, coeff)?
                } else {
                    coeff
                };
                let new_coeff = if is_neg {
                    self.intern_int(-1)?
                } else {
                    self.intern_int(1)?
                };
                let pow_mark = self.scratch_pow.len();
                let args_mark = self.scratch_args.len();
                let c_start = comm.start as usize;
                let c_end = c_start + comm.len as usize;
                for i in c_start..c_end {
                    let p = self.pow_terms[i];
                    self.scratch_pow.push(p);
                }
                let nc_start = noncomm.start as usize;
                let nc_end = nc_start + noncomm.len as usize;
                for i in nc_start..nc_end {
                    let nc = self.expr_args[i];
                    self.scratch_args.push(nc);
                }
                let rest = if num::is_exact_one(self, new_coeff)
                    && self.scratch_pow.len() - pow_mark == 1
                    && self.scratch_args.len() == args_mark
                {
                    let p = self.scratch_pow[pow_mark];
                    self.scratch_pow.truncate(pow_mark);
                    if num::is_exact_one(self, p.exp) {
                        p.base
                    } else {
                        self.intern_pow_raw(p.base, p.exp)?
                    }
                } else {
                    self.intern_mul_from_scratch(new_coeff, pow_mark, args_mark)?
                };
                let mag_pow = self.pow(mag, exp)?;
                let rest_pow = self.intern_pow_raw(rest, exp)?;
                return self.mul(mag_pow, rest_pow);
            }
        }

        self.intern_pow_raw(base, exp)
    }

    /// Direct canonical constructor for a unit commutative monomial `prod(base_i ** exp_i)`.
    ///
    /// Caller guarantees:
    /// - All `base`s are distinct, commutative, non-number atoms (or canonical non-`Mul`/`Pow` bases),
    /// - All `exp`s are non-zero finite integers/expressions (`exp != 0`).
    ///
    /// Zero intermediate `Mul(coeff, ...)` nodes, zero `FxHashMap`.
    pub fn intern_unit_mul_comm(&mut self, mut factors: Vec<PowTerm>) -> Result<ExprId, ArenaError> {
        self.intern_unit_mul_comm_slice(&mut factors)
    }

    /// Slice variant of [`Arena::intern_unit_mul_comm`] allowing callers to reuse a buffer.
    pub fn intern_unit_mul_comm_slice(
        &mut self,
        factors: &mut [PowTerm],
    ) -> Result<ExprId, ArenaError> {
        match factors.len() {
            0 => self.intern_int(1),
            1 => {
                let p = factors[0];
                if num::is_exact_one(self, p.exp) {
                    Ok(p.base)
                } else {
                    self.intern_pow_raw(p.base, p.exp)
                }
            }
            _ => {
                factors.sort_unstable_by_key(|p| p.base);
                let pow_mark = self.scratch_pow.len();
                let args_mark = self.scratch_args.len();
                let one = self.intern_int(1)?;
                self.scratch_pow.extend_from_slice(factors);
                self.intern_mul_from_scratch(one, pow_mark, args_mark)
            }
        }
    }

    /// Direct canonical constructor for an `Add` node from already-distinct
    /// `(unit_term, nonzero_finite_num_coeff)` pairs (e.g. from `Poly` or `NcPoly`).
    ///
    /// Zero intermediate `Mul(coeff, term)` nodes and zero `FxHashMap` overhead!
    pub fn intern_add_direct(
        &mut self,
        mut const_coeff: ExprId,
        mut terms: Vec<AddTerm>,
    ) -> Result<ExprId, ArenaError> {
        if terms.is_empty() {
            return Ok(const_coeff);
        }
        if num::is_float_zero(self, const_coeff) {
            const_coeff = self.intern_int(0)?;
        }
        if num::is_exact_zero(self, const_coeff) && terms.len() == 1 {
            let t = terms[0];
            return if num::is_exact_one(self, t.coeff) {
                Ok(t.term)
            } else {
                self.mul(t.coeff, t.term)
            };
        }
        terms.sort_unstable_by_key(|t| t.term);
        let mark = self.scratch_add.len();
        self.scratch_add.extend_from_slice(&terms);
        self.intern_add_from_scratch(const_coeff, mark)
    }

    /// Combines weighted `(term, num_coeff)` pairs into a canonical `Add` without creating
    /// throwaway `Mul(coeff, term)` nodes or temporary `FxHashMap`/`Vec` allocations in the
    /// fast path (reusing `self.scratch_add` directly).
    pub fn add_weighted_pairs(
        &mut self,
        mut const_coeff: ExprId,
        pairs: &[(ExprId, ExprId)],
    ) -> Result<ExprId, ArenaError> {
        if pairs.is_empty() {
            return Ok(const_coeff);
        }

        let mark = self.scratch_add.len();
        let mut needs_fallback = false;
        self.scratch_add.reserve(pairs.len());

        for &(term, c) in pairs {
            if !num::is_number(self, c) {
                needs_fallback = true;
                break;
            }
            if num::is_any_zero(self, c) {
                continue;
            }
            if num::is_number(self, term)
                || matches!(
                    self.node(term),
                    ExprNode::Add { .. }
                        | ExprNode::Const(
                            MathConst::Inf | MathConst::NegInf | MathConst::Zoo | MathConst::NaN
                        )
                )
                || matches!(
                    self.node(term),
                    ExprNode::Mul { coeff: mc, .. } if !num::is_exact_one(self, *mc)
                )
            {
                needs_fallback = true;
                break;
            }
            self.scratch_add.push(AddTerm { term, coeff: c });
        }

        if needs_fallback {
            self.scratch_add.truncate(mark);
            let mut flat = Vec::with_capacity(pairs.len() + 1);
            if !num::is_exact_zero(self, const_coeff) {
                flat.push(const_coeff);
            }
            for &(term, c) in pairs {
                if num::is_exact_one(self, c) {
                    flat.push(term);
                } else {
                    flat.push(self.mul(c, term)?);
                }
            }
            return self.add_many(&flat);
        }

        if self.scratch_add.len() == mark {
            return Ok(const_coeff);
        }

        // Sort and combine duplicate terms in-place inside `self.scratch_add[mark..]`.
        self.scratch_add[mark..].sort_unstable_by_key(|t| t.term);
        let end = self.scratch_add.len();
        let mut write = mark;
        let mut read = mark;
        while read < end {
            let term = self.scratch_add[read].term;
            let mut coeff = self.scratch_add[read].coeff;
            read += 1;
            while read < end && self.scratch_add[read].term == term {
                let c2 = self.scratch_add[read].coeff;
                coeff = match num::num_add(self, coeff, c2) {
                    Ok(sum) => sum,
                    Err(e) => {
                        self.scratch_add.truncate(mark);
                        return Err(e);
                    }
                };
                read += 1;
            }
            if !num::is_any_zero(self, coeff) {
                self.scratch_add[write] = AddTerm { term, coeff };
                write += 1;
            }
        }
        self.scratch_add.truncate(write);

        let surviving = write - mark;
        if surviving == 0 {
            return Ok(const_coeff);
        }
        if num::is_float_zero(self, const_coeff) {
            const_coeff = match self.intern_int(0) {
                Ok(z) => z,
                Err(e) => {
                    self.scratch_add.truncate(mark);
                    return Err(e);
                }
            };
        }
        if num::is_exact_zero(self, const_coeff) && surviving == 1 {
            let t = self.scratch_add[mark];
            self.scratch_add.truncate(mark);
            return if num::is_exact_one(self, t.coeff) {
                Ok(t.term)
            } else {
                self.mul(t.coeff, t.term)
            };
        }
        self.intern_add_from_scratch(const_coeff, mark)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assumptions::{AssumptionBits, TriBool};

    fn sym(arena: &mut Arena, name: &str, comm: bool) -> ExprId {
        arena
            .intern_symbol(
                name,
                AssumptionBits::default_symbol().with_commutative(TriBool::from_bool(comm)),
            )
            .unwrap()
    }

    #[test]
    fn zero_pool_leak_on_10000_cache_hits() {
        let mut arena = Arena::new();
        let x = sym(&mut arena, "x", true);
        let y = sym(&mut arena, "y", true);
        let a = sym(&mut arena, "A", false);
        let b = sym(&mut arena, "B", false);
        let two = arena.intern_int(2).unwrap();
        let three = arena.intern_int(3).unwrap();
        let one = arena.intern_int(1).unwrap();

        let sum0 = arena.add(x, y).unwrap();
        let prod0 = arena.mul(x, y).unwrap();
        let nc0 = arena.mul(a, b).unwrap();
        let t1 = arena.mul(two, x).unwrap();
        let t2 = arena.mul(three, y).unwrap();
        let lin0 = arena.add_many(&[one, t1, t2]).unwrap();

        let nodes_before = arena.len();
        let pools_before = arena.pool_lens();
        assert_eq!(arena.scratch_lens(), (0, 0, 0));

        for _ in 0..10_000 {
            assert_eq!(arena.add(x, y).unwrap(), sum0);
            assert_eq!(arena.mul(x, y).unwrap(), prod0);
            assert_eq!(arena.mul(a, b).unwrap(), nc0);
            let s1 = arena.mul(two, x).unwrap();
            let s2 = arena.mul(three, y).unwrap();
            assert_eq!(arena.add_many(&[one, s1, s2]).unwrap(), lin0);
        }

        assert_eq!(arena.len(), nodes_before);
        assert_eq!(arena.pool_lens(), pools_before);
        assert_eq!(arena.scratch_lens(), (0, 0, 0));
    }

    #[test]
    fn canonical_edge_cases_and_invariants() {
        let mut arena = Arena::new();
        let i_unit = arena.intern_const(MathConst::I).unwrap();
        let two = arena.intern_int(2).unwrap();
        let three = arena.intern_int(3).unwrap();
        let neg_one = arena.intern_int(-1).unwrap();
        let neg_four = arena.intern_int(-4).unwrap();
        let half = arena.intern_rat(1, 2).unwrap();
        let zero = arena.intern_int(0).unwrap();
        let one = arena.intern_int(1).unwrap();
        let one_f = arena.intern_float64(1.0).unwrap();
        let oo = arena.intern_const(MathConst::Inf).unwrap();
        let nan = arena.intern_const(MathConst::NaN).unwrap();
        let x = sym(&mut arena, "x", true);
        let a = sym(&mut arena, "A", false);
        let b = sym(&mut arena, "B", false);

        // I powers & products
        assert_eq!(arena.pow(i_unit, two).unwrap(), neg_one);
        assert_eq!(arena.pow(i_unit, neg_one).unwrap(), arena.neg(i_unit).unwrap());
        assert_eq!(arena.pow(neg_one, half).unwrap(), i_unit);
        let two_i = arena.mul(two, i_unit).unwrap();
        let three_i = arena.mul(three, i_unit).unwrap();
        assert_eq!(arena.mul(two_i, three_i).unwrap(), arena.intern_int(-6).unwrap());

        // Special values
        assert_eq!(arena.div(one, zero).unwrap(), arena.intern_const(MathConst::Zoo).unwrap());
        assert_eq!(arena.pow(zero, zero).unwrap(), one);
        assert_eq!(arena.sub(oo, oo).unwrap(), nan);
        assert_eq!(arena.mul(zero, oo).unwrap(), nan);

        // Float64 contagion preserved
        let fx = arena.mul(one_f, x).unwrap();
        assert!(matches!(arena.node(fx), ExprNode::Mul { .. }));
        arena.verify_invariants(fx).unwrap();

        // Branch-cut safety: sqrt(-4*x) -> 2*sqrt(-x), NOT 2*I*sqrt(x)
        let n4x = arena.mul(neg_four, x).unwrap();
        let got = arena.pow(n4x, half).unwrap();
        let neg_x = arena.neg(x).unwrap();
        let sqrt_neg_x = arena.pow(neg_x, half).unwrap();
        let expected = arena.mul(two, sqrt_neg_x).unwrap();
        assert_eq!(got, expected);
        arena.verify_invariants(got).unwrap();

        // Non-commutative Mul/Pow
        let ab = arena.mul(a, b).unwrap();
        let ba = arena.mul(b, a).unwrap();
        assert_ne!(ab, ba);
        let inv_b = arena.pow(b, neg_one).unwrap();
        let cancel = arena.mul_many(&[a, b, inv_b, a]).unwrap();
        assert_eq!(cancel, arena.pow(a, two).unwrap());
        arena.verify_invariants(ab).unwrap();
        arena.verify_invariants(cancel).unwrap();
    }

    #[test]
    fn scratch_truncated_on_budget_error() {
        let mut arena = Arena::with_max_nodes(Some(5));
        let x = sym(&mut arena, "x", true);
        let y = sym(&mut arena, "y", true);
        let z = sym(&mut arena, "z", true);
        let _ = arena.add_many(&[x, y, z]);
        assert_eq!(arena.scratch_lens(), (0, 0, 0));
    }

    #[test]
    fn fuzz_regressions_numeric_fold_and_zoo() {
        let mut arena = Arena::new();
        let i_unit = arena.intern_const(MathConst::I).unwrap();
        let two = arena.intern_int(2).unwrap();
        let zero = arena.intern_int(0).unwrap();
        let neg_two = arena.intern_int(-2).unwrap();
        let neg_half = arena.intern_rat(-1, 2).unwrap();
        let half = arena.intern_rat(1, 2).unwrap();
        let zoo = arena.intern_const(MathConst::Zoo).unwrap();
        let x = sym(&mut arena, "x", true);

        // I + 2**(-1/2) * 2**(-1/2) == I + 1/2
        let p = arena.pow(two, neg_half).unwrap();
        let prod = arena.mul(p, p).unwrap();
        let got = arena.add(i_unit, prod).unwrap();
        let expected = arena.add(i_unit, half).unwrap();
        assert_eq!(got, expected);
        arena.verify_invariants(got).unwrap();

        // Tail factor preservation on re-merge: 2**(-1/2) * 2**(-1/2) * x == x / 2
        let px = arena.mul_many(&[p, p, x]).unwrap();
        let half_x = arena.mul(half, x).unwrap();
        assert_eq!(px, half_x);
        arena.verify_invariants(px).unwrap();

        // 2**(3/2) * x preserves x on re-merge
        let three_half = arena.intern_rat(3, 2).unwrap();
        let p32 = arena.pow(two, three_half).unwrap();
        let p32x = arena.mul(p32, x).unwrap();
        let sqrt2 = arena.pow(two, half).unwrap();
        assert_eq!(p32x, arena.mul_many(&[two, sqrt2, x]).unwrap());
        arena.verify_invariants(p32x).unwrap();

        // 0**(-2) + I**(-1/2) == zoo
        let z_term = arena.pow(zero, neg_two).unwrap();
        let i_term = arena.pow(i_unit, neg_half).unwrap();
        assert_eq!(arena.add(z_term, i_term).unwrap(), zoo);

        // Non-commutative Add NEVER nests:
        let a = sym(&mut arena, "A", false);
        let b = sym(&mut arena, "B", false);
        let one = arena.intern_int(1).unwrap();
        let one_plus_a = arena.add(one, a).unwrap();
        assert_eq!(arena.sub(one, one_plus_a).unwrap(), arena.neg(a).unwrap());
        let a_plus_b = arena.add(a, b).unwrap();
        assert_eq!(arena.sub(a_plus_b, a).unwrap(), b);
        let two_ab = arena.mul(two, a_plus_b).unwrap();
        assert_eq!(arena.sub(two_ab, a_plus_b).unwrap(), a_plus_b);
        let diff_1a = arena.sub(one, one_plus_a).unwrap();
        arena.verify_invariants(diff_1a).unwrap();
    }

    #[test]
    fn pool_budget_triggers_before_node_budget() {
        let mut arena = Arena::with_limits(Some(100), Some(3));
        let x = sym(&mut arena, "x", true);
        let y = sym(&mut arena, "y", true);
        let z = sym(&mut arena, "z", true);
        let w = sym(&mut arena, "w", true);
        let err = arena.add_many(&[x, y, z, w]);
        assert_eq!(err, Err(ArenaError::PoolBudgetExceeded { limit: 3 }));
        assert_eq!(arena.scratch_lens(), (0, 0, 0));
    }
}
