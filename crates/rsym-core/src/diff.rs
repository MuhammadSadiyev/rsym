//! Iterative post-order DAG differentiation (`O(|V|)` memoized, comm & non-comm safe).

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arena::Arena;
use crate::error::ArenaError;
use crate::node::{ExprId, ExprNode, NaryOp, UnaryOp};
use crate::num;

impl Arena {
    /// Differentiates `root` `order` times with respect to symbol `var`.
    pub fn diff_n(
        &mut self,
        root: ExprId,
        var: ExprId,
        order: usize,
    ) -> Result<ExprId, ArenaError> {
        if !matches!(self.node(var), ExprNode::Symbol(_)) {
            return Err(ArenaError::InvalidArgument(
                "diff variable must be a Symbol".into(),
            ));
        }
        let mut cur = root;
        for _ in 0..order {
            cur = self.diff(cur, var)?;
            if num::is_exact_zero(self, cur) {
                break;
            }
        }
        Ok(cur)
    }

    /// Differentiates `root` with respect to symbol `var` using shared-DAG memoization.
    pub fn diff(&mut self, root: ExprId, var: ExprId) -> Result<ExprId, ArenaError> {
        Ok(self.diff_many(&[root], var)?[0])
    }

    /// Differentiates multiple `roots` with respect to `var`, sharing both dependency
    /// analysis and differentiation memo tables across the entire DAG (`O(|V|)` total).
    pub fn diff_many(&mut self, roots: &[ExprId], var: ExprId) -> Result<Vec<ExprId>, ArenaError> {
        if !matches!(self.node(var), ExprNode::Symbol(_)) {
            return Err(ArenaError::InvalidArgument(
                "diff variable must be a Symbol".into(),
            ));
        }
        if roots.is_empty() {
            return Ok(Vec::new());
        }

        // Pass 1: iterative dependency analysis across all roots.
        let mut dep_done: FxHashMap<ExprId, bool> = FxHashMap::default();
        let mut stack: Vec<(ExprId, bool)> = roots.iter().map(|&r| (r, false)).collect();
        while let Some((id, visited)) = stack.pop() {
            if dep_done.contains_key(&id) {
                continue;
            }
            if id == var {
                dep_done.insert(id, true);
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
                        dep_done.insert(id, false);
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
                        dep_done.insert(id, false);
                    }
                    ExprNode::NaryFn { op: NaryOp::Subs, args } => {
                        let slice = self.expr_args(args);
                        stack.push((id, true));
                        if slice.len() == 3 {
                            stack.push((slice[2], false));
                            if slice[1] != var {
                                stack.push((slice[0], false));
                            }
                        } else {
                            for &a in slice {
                                stack.push((a, false));
                            }
                        }
                    }
                    ExprNode::NaryFn { op: NaryOp::Integral, args } => {
                        let slice = self.expr_args(args);
                        stack.push((id, true));
                        if slice.len() == 4 {
                            stack.push((slice[3], false));
                            stack.push((slice[2], false));
                            if slice[1] != var {
                                stack.push((slice[0], false));
                            }
                        } else {
                            for &a in slice {
                                stack.push((a, false));
                            }
                        }
                    }
                    ExprNode::NaryFn { args, .. } => {
                        stack.push((id, true));
                        for &a in self.expr_args(args) {
                            stack.push((a, false));
                        }
                    }
                    ExprNode::Add { terms, .. } => {
                        stack.push((id, true));
                        for t in self.add_terms(terms) {
                            stack.push((t.term, false));
                        }
                    }
                    ExprNode::Mul { comm, noncomm, .. } => {
                        stack.push((id, true));
                        for p in self.pow_terms(comm) {
                            stack.push((p.base, false));
                            stack.push((p.exp, false));
                        }
                        for &nc in self.expr_args(noncomm) {
                            stack.push((nc, false));
                        }
                    }
                }
                continue;
            }
            let dep = match *self.node(id) {
                ExprNode::Pow { base, exp } => dep_done[&base] || dep_done[&exp],
                ExprNode::UnaryFn { arg, .. } => dep_done[&arg],
                ExprNode::NaryFn { op: NaryOp::Derivative, args } => {
                    let slice = self.expr_args(args);
                    // Derivative(expr, v1, ...) depends on `var` if `expr` does (conservative).
                    !slice.is_empty() && dep_done[&slice[0]]
                }
                ExprNode::NaryFn { op: NaryOp::Subs, args } => {
                    let slice = self.expr_args(args);
                    if slice.len() == 3 {
                        dep_done[&slice[2]] || (slice[1] != var && dep_done[&slice[0]])
                    } else {
                        slice.iter().any(|a| dep_done[a])
                    }
                }
                ExprNode::NaryFn { op: NaryOp::Integral, args } => {
                    let slice = self.expr_args(args);
                    if slice.len() == 4 {
                        dep_done[&slice[2]]
                            || dep_done[&slice[3]]
                            || (slice[1] != var && dep_done[&slice[0]])
                    } else {
                        slice.iter().any(|a| dep_done[a])
                    }
                }
                ExprNode::NaryFn { args, .. } => self.expr_args(args).iter().any(|a| dep_done[a]),
                ExprNode::Add { terms, .. } => {
                    self.add_terms(terms).iter().any(|t| dep_done[&t.term])
                }
                ExprNode::Mul { comm, noncomm, .. } => {
                    self.pow_terms(comm)
                        .iter()
                        .any(|p| dep_done[&p.base] || dep_done[&p.exp])
                        || self.expr_args(noncomm).iter().any(|nc| dep_done[nc])
                }
                _ => false,
            };
            dep_done.insert(id, dep);
        }

        let zero = self.intern_int(0)?;
        if roots.iter().all(|r| !dep_done[r]) {
            return Ok(vec![zero; roots.len()]);
        }

        let depends: FxHashSet<ExprId> = dep_done
            .into_iter()
            .filter_map(|(k, v)| if v { Some(k) } else { None })
            .collect();

        // Pass 2: iterative post-order DAG differentiation with shared memoization.
        let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
        let mut stack: Vec<(ExprId, bool)> = roots
            .iter()
            .copied()
            .filter(|r| depends.contains(r))
            .map(|r| (r, false))
            .collect();
        let one = self.intern_int(1)?;

        while let Some((id, visited)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            if !depends.contains(&id) {
                memo.insert(id, zero);
                continue;
            }
            if id == var {
                memo.insert(id, one);
                continue;
            }
            if !visited {
                match *self.node(id) {
                    ExprNode::Pow { base, exp } => {
                        stack.push((id, true));
                        if depends.contains(&exp) {
                            stack.push((exp, false));
                        }
                        if depends.contains(&base) {
                            stack.push((base, false));
                        }
                    }
                    ExprNode::UnaryFn { arg, .. } => {
                        stack.push((id, true));
                        stack.push((arg, false));
                    }
                    ExprNode::NaryFn { op: NaryOp::RootOf, .. } => {
                        memo.insert(id, zero);
                    }
                    ExprNode::NaryFn { op: NaryOp::Integral, args } => {
                        let slice = self.expr_args(args);
                        if slice.len() == 2 && slice[1] == var {
                            // FTC: d/dx Integral(f(x), x) == f(x) without needing child derivs.
                            memo.insert(id, slice[0]);
                        } else {
                            stack.push((id, true));
                            if slice.len() == 4 {
                                if depends.contains(&slice[3]) {
                                    stack.push((slice[3], false));
                                }
                                if depends.contains(&slice[2]) {
                                    stack.push((slice[2], false));
                                }
                                if slice[1] != var && depends.contains(&slice[0]) {
                                    stack.push((slice[0], false));
                                }
                            } else if depends.contains(&slice[0]) {
                                stack.push((slice[0], false));
                            }
                        }
                    }
                    ExprNode::NaryFn { args, .. } => {
                        stack.push((id, true));
                        for &a in self.expr_args(args) {
                            if depends.contains(&a) {
                                stack.push((a, false));
                            }
                        }
                    }
                    ExprNode::Add { terms, .. } => {
                        stack.push((id, true));
                        for t in self.add_terms(terms) {
                            if depends.contains(&t.term) {
                                stack.push((t.term, false));
                            }
                        }
                    }
                    ExprNode::Mul { comm, noncomm, .. } => {
                        stack.push((id, true));
                        for p in self.pow_terms(comm) {
                            if depends.contains(&p.base) {
                                stack.push((p.base, false));
                            }
                            if depends.contains(&p.exp) {
                                stack.push((p.exp, false));
                            }
                        }
                        for &nc in self.expr_args(noncomm) {
                            if depends.contains(&nc) {
                                stack.push((nc, false));
                            }
                        }
                    }
                    _ => {
                        memo.insert(id, zero);
                    }
                }
                continue;
            }

            let d_id = match *self.node(id) {
                ExprNode::Add { terms, .. } => {
                    let slice = self.add_terms(terms).to_vec();
                    let mut sum_args = Vec::with_capacity(slice.len());
                    for t in slice {
                        if !depends.contains(&t.term) {
                            continue;
                        }
                        let dt = memo[&t.term];
                        if num::is_exact_zero(self, dt) {
                            continue;
                        }
                        sum_args.push(self.mul(t.coeff, dt)?);
                    }
                    self.add_many(&sum_args)?
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    let c_terms = self.pow_terms(comm).to_vec();
                    let nc_terms = self.expr_args(noncomm).to_vec();

                    // Build materialized factor list for commutative factors.
                    let mut c_factors = Vec::with_capacity(c_terms.len());
                    for &p in &c_terms {
                        let f = if num::is_exact_one(self, p.exp) {
                            p.base
                        } else {
                            self.intern_pow_raw(p.base, p.exp)?
                        };
                        c_factors.push((p, f));
                    }

                    let mut sum_args = Vec::with_capacity(c_terms.len() + nc_terms.len());

                    // Commutative factor derivatives (preserving full noncomm product order!).
                    for i in 0..c_factors.len() {
                        let (p, _) = c_factors[i];
                        let df = self.diff_pow_parts(p.base, p.exp, &depends, &memo, var)?;
                        if num::is_exact_zero(self, df) {
                            continue;
                        }
                        let mut prod = Vec::with_capacity(1 + c_factors.len() + nc_terms.len());
                        if !num::is_exact_one(self, coeff) {
                            prod.push(coeff);
                        }
                        for (j, &(_, fj)) in c_factors.iter().enumerate() {
                            if j != i {
                                prod.push(fj);
                            }
                        }
                        prod.push(df);
                        prod.extend_from_slice(&nc_terms);
                        sum_args.push(self.mul_many(&prod)?);
                    }

                    // Non-commutative factor derivatives (strict left-to-right order!).
                    for i in 0..nc_terms.len() {
                        let nc = nc_terms[i];
                        if !depends.contains(&nc) {
                            continue;
                        }
                        let dnc = memo[&nc];
                        if num::is_exact_zero(self, dnc) {
                            continue;
                        }
                        let mut prod = Vec::with_capacity(1 + c_factors.len() + nc_terms.len());
                        if !num::is_exact_one(self, coeff) {
                            prod.push(coeff);
                        }
                        for &(_, fj) in &c_factors {
                            prod.push(fj);
                        }
                        for (j, &ncj) in nc_terms.iter().enumerate() {
                            if j == i {
                                prod.push(dnc);
                            } else {
                                prod.push(ncj);
                            }
                        }
                        sum_args.push(self.mul_many(&prod)?);
                    }

                    self.add_many(&sum_args)?
                }
                ExprNode::Pow { base, exp } => {
                    self.diff_pow_parts(base, exp, &depends, &memo, var)?
                }
                ExprNode::UnaryFn { op, arg } => {
                    let du = memo[&arg];
                    if num::is_exact_zero(self, du) {
                        zero
                    } else {
                        self.diff_unary(op, arg, du, id, var)?
                    }
                }
                ExprNode::NaryFn { op, args } => {
                    let slice = self.expr_args(args).to_vec();
                    match op {
                        NaryOp::Atan2 if slice.len() == 2 => {
                            let (y, x) = (slice[0], slice[1]);
                            let dy = if depends.contains(&y) { memo[&y] } else { zero };
                            let dx = if depends.contains(&x) { memo[&x] } else { zero };
                            let t1 = self.mul(x, dy)?;
                            let t2 = self.mul(y, dx)?;
                            let num_expr = self.sub(t1, t2)?;
                            let two = self.intern_int(2)?;
                            let x2 = self.pow(x, two)?;
                            let y2 = self.pow(y, two)?;
                            let den_expr = self.add(x2, y2)?;
                            self.div(num_expr, den_expr)?
                        }
                        NaryOp::RootOf => zero,
                        NaryOp::Subs => self.derivative(id, &[var])?,
                        NaryOp::Integral => {
                            if slice.len() == 2 {
                                let (f, u) = (slice[0], slice[1]);
                                if u == var {
                                    f
                                } else if depends.contains(&f) {
                                    self.integral(memo[&f], u, None)?
                                } else {
                                    zero
                                }
                            } else if slice.len() == 4 {
                                let (f, u, a, b) = (slice[0], slice[1], slice[2], slice[3]);
                                let term_hi = if depends.contains(&b) {
                                    let fb = self.subs(f, &[(u, b)], false)?;
                                    self.mul(fb, memo[&b])?
                                } else {
                                    zero
                                };
                                let term_lo = if depends.contains(&a) {
                                    let fa = self.subs(f, &[(u, a)], false)?;
                                    self.mul(fa, memo[&a])?
                                } else {
                                    zero
                                };
                                let term_in = if u != var && depends.contains(&f) {
                                    self.integral(memo[&f], u, Some((a, b)))?
                                } else {
                                    zero
                                };
                                let diff_bounds = self.sub(term_hi, term_lo)?;
                                self.add(diff_bounds, term_in)?
                            } else {
                                self.derivative(id, &[var])?
                            }
                        }
                        _ => self.derivative(id, &[var])?,
                    }
                }
                _ => zero,
            };

            memo.insert(id, d_id);
        }

        Ok(roots
            .iter()
            .map(|r| memo.get(r).copied().unwrap_or(zero))
            .collect())
    }

    /// Evaluates nested `Derivative(...)` and `Subs(...)` nodes bottom-up while leaving
    /// applied undefined functions (`Derivative(y(x), x)`) untouched.
    pub fn doit_derivatives(&mut self, root: ExprId) -> Result<ExprId, ArenaError> {
        let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
        let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
        while let Some((id, visited)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            if !visited {
                match *self.node(id) {
                    ExprNode::Pow { base, exp } => {
                        stack.push((id, true));
                        stack.push((exp, false));
                        stack.push((base, false));
                    }
                    ExprNode::UnaryFn { arg, .. } => {
                        stack.push((id, true));
                        stack.push((arg, false));
                    }
                    ExprNode::NaryFn {
                        op: NaryOp::RootOf, ..
                    } => {
                        memo.insert(id, id);
                    }
                    ExprNode::NaryFn { args, .. } => {
                        stack.push((id, true));
                        for &a in self.expr_args(args).to_vec().iter().rev() {
                            stack.push((a, false));
                        }
                    }
                    ExprNode::Add { terms, .. } => {
                        stack.push((id, true));
                        for t in self.add_terms(terms).to_vec().iter().rev() {
                            stack.push((t.term, false));
                        }
                    }
                    ExprNode::Mul { comm, noncomm, .. } => {
                        stack.push((id, true));
                        for &nc in self.expr_args(noncomm).to_vec().iter().rev() {
                            stack.push((nc, false));
                        }
                        for p in self.pow_terms(comm).to_vec().iter().rev() {
                            stack.push((p.exp, false));
                            stack.push((p.base, false));
                        }
                    }
                    _ => {
                        memo.insert(id, id);
                    }
                }
                continue;
            }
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
                ExprNode::Add { coeff, terms } => {
                    let mut changed = false;
                    let mut args = Vec::with_capacity(terms.len as usize + 1);
                    if !num::is_exact_zero(self, coeff) {
                        args.push(coeff);
                    }
                    for t in self.add_terms(terms).to_vec() {
                        let nt = memo[&t.term];
                        changed |= nt != t.term;
                        args.push(self.mul(t.coeff, nt)?);
                    }
                    if !changed { id } else { self.add_many(&args)? }
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    let mut changed = false;
                    let mut args = vec![coeff];
                    for p in self.pow_terms(comm).to_vec() {
                        let nb = memo[&p.base];
                        let ne = memo[&p.exp];
                        changed |= nb != p.base || ne != p.exp;
                        args.push(self.pow(nb, ne)?);
                    }
                    for &nc in self.expr_args(noncomm).to_vec().iter() {
                        let nnc = memo[&nc];
                        changed |= nnc != nc;
                        args.push(nnc);
                    }
                    if !changed { id } else { self.mul_many(&args)? }
                }
                ExprNode::NaryFn { op, args } => {
                    let raw = self.expr_args(args).to_vec();
                    let new_args: Vec<ExprId> = raw.iter().map(|a| memo[a]).collect();
                    match op {
                        NaryOp::Derivative if new_args.len() >= 2 => {
                            let mut cur = new_args[0];
                            for &v in &new_args[1..] {
                                cur = self.diff(cur, v)?;
                            }
                            cur
                        }
                        NaryOp::Subs if new_args.len() == 3 => {
                            let (e, v, pt) = (new_args[0], new_args[1], new_args[2]);
                            if matches!(
                                self.node(e),
                                ExprNode::NaryFn {
                                    op: NaryOp::Derivative,
                                    ..
                                }
                            ) {
                                self.subs_node(e, v, pt)?
                            } else {
                                self.subs(e, &[(v, pt)], false)?
                            }
                        }
                        _ => {
                            if new_args == raw {
                                id
                            } else {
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

    fn diff_pow_parts(
        &mut self,
        base: ExprId,
        exp: ExprId,
        depends: &FxHashSet<ExprId>,
        memo: &FxHashMap<ExprId, ExprId>,
        var: ExprId,
    ) -> Result<ExprId, ArenaError> {
        let base_dep = depends.contains(&base);
        let exp_dep = depends.contains(&exp);
        if !base_dep && !exp_dep {
            return self.intern_int(0);
        }

        let df = if base_dep { memo[&base] } else { self.intern_int(0)? };
        let dg = if exp_dep { memo[&exp] } else { self.intern_int(0)? };

        // Non-commutative power rule: `d(A**3) = dA*A**2 + A*dA*A + A**2*dA`.
        if !self.is_commutative(base) {
            if !exp_dep
                && let Some(n) = num::as_i64(self, exp)
                && n.unsigned_abs() <= 256
            {
                if n > 0 {
                    let mut terms = Vec::with_capacity(n as usize);
                    for k in 0..n {
                        let left_e = self.intern_int(k)?;
                        let right_e = self.intern_int(n - 1 - k)?;
                        let left = self.pow(base, left_e)?;
                        let right = self.pow(base, right_e)?;
                        terms.push(self.mul_many(&[left, df, right])?);
                    }
                    return self.add_many(&terms);
                } else if n < 0 {
                    let m = -n;
                    let mut terms = Vec::with_capacity(m as usize);
                    for k in 0..m {
                        let left_e = self.intern_int(-(k + 1))?;
                        let right_e = self.intern_int(-(m - k))?;
                        let left = self.pow(base, left_e)?;
                        let right = self.pow(base, right_e)?;
                        terms.push(self.mul_many(&[left, df, right])?);
                    }
                    let sum = self.add_many(&terms)?;
                    return self.neg(sum);
                }
            }
            let pow_id = self.pow(base, exp)?;
            return self.derivative(pow_id, &[var]);
        }

        // Commutative power rule: when `exp` is constant, NEVER emit `log(base)`.
        if !exp_dep {
            let one = self.intern_int(1)?;
            let em1 = self.sub(exp, one)?;
            let p = self.pow(base, em1)?;
            return self.mul_many(&[exp, p, df]);
        }

        let fg = self.pow(base, exp)?;
        let ln_f = self.log(base)?;
        if !base_dep {
            return self.mul_many(&[fg, ln_f, dg]);
        }

        let t1 = self.mul(dg, ln_f)?;
        let df_over_f = self.div(df, base)?;
        let t2 = self.mul(exp, df_over_f)?;
        let sum = self.add(t1, t2)?;
        self.mul(fg, sum)
    }

    fn diff_unary(
        &mut self,
        op: UnaryOp,
        arg: ExprId,
        du: ExprId,
        whole: ExprId,
        var: ExprId,
    ) -> Result<ExprId, ArenaError> {
        let one = self.intern_int(1)?;
        let two = self.intern_int(2)?;
        let neg_half = self.intern_rat(-1, 2)?;
        let d_outer = match op {
            UnaryOp::Sin => self.cos(arg)?,
            UnaryOp::Cos => {
                let s = self.sin(arg)?;
                self.neg(s)?
            }
            UnaryOp::Tan => {
                let t = self.tan(arg)?;
                let t2 = self.pow(t, two)?;
                self.add(one, t2)?
            }
            UnaryOp::Exp => whole,
            UnaryOp::Log => {
                let neg_one = self.intern_int(-1)?;
                self.pow(arg, neg_one)?
            }
            UnaryOp::Abs | UnaryOp::Sign => return self.derivative(whole, &[var]),
            UnaryOp::Sinh => self.cosh(arg)?,
            UnaryOp::Cosh => self.sinh(arg)?,
            UnaryOp::Tanh => {
                let th = self.tanh(arg)?;
                let th2 = self.pow(th, two)?;
                self.sub(one, th2)?
            }
            UnaryOp::Asin => {
                let u2 = self.pow(arg, two)?;
                let inside = self.sub(one, u2)?;
                self.pow(inside, neg_half)?
            }
            UnaryOp::Acos => {
                let u2 = self.pow(arg, two)?;
                let inside = self.sub(one, u2)?;
                let r = self.pow(inside, neg_half)?;
                self.neg(r)?
            }
            UnaryOp::Atan => {
                let u2 = self.pow(arg, two)?;
                let den = self.add(one, u2)?;
                let neg_one = self.intern_int(-1)?;
                self.pow(den, neg_one)?
            }
        };
        self.mul(d_outer, du)
    }
}
