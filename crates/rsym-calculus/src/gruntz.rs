//! Full Gruntz (1996) symbolic limit algorithm (`mrv`, `rewrite`, `mrv_leadterm`, `limit_inf`)
//! with oscillating-function `AccumBounds` handling, squeeze rules, and step/depth DoS budgets.

use std::cmp::Ordering;

use dashu_ratio::RBig;
use rsym_core::{Arena, AssumptionBits, ExprId, ExprNode, MathConst, NaryOp, TriBool, UnaryOp, num};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::CalculusError;
use crate::series::{SeriesBudget, leadterm_series};
use crate::sign::{depends_on, determine_sign, expr_is_zero_exact};

/// Safety limits preventing infinite recursion or expression explosion inside Gruntz.
#[derive(Copy, Clone, Debug)]
pub struct LimitBudget {
    pub max_depth: usize,
    pub max_steps: usize,
    pub max_series_order: usize,
}

impl Default for LimitBudget {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_steps: 4096,
            max_series_order: 128,
        }
    }
}

struct GruntzState {
    budget: LimitBudget,
    steps: usize,
    depth: usize,
    next_id: u32,
    limit_cache: FxHashMap<(ExprId, ExprId), ExprId>,
}

impl GruntzState {
    fn new(budget: LimitBudget) -> Self {
        Self {
            budget,
            steps: 0,
            depth: 0,
            next_id: 0,
            limit_cache: FxHashMap::default(),
        }
    }

    fn tick(&mut self) -> Result<(), CalculusError> {
        self.steps += 1;
        if self.steps > self.budget.max_steps {
            return Err(CalculusError::BudgetExceeded {
                kind: "gruntz_max_steps",
                limit: self.budget.max_steps,
            });
        }
        Ok(())
    }

    fn fresh_pos_sym(&mut self, arena: &mut Arena, prefix: &str) -> Result<ExprId, CalculusError> {
        let id = self.next_id;
        self.next_id += 1;
        let name = format!("__rsym_{prefix}_{id}__");
        let bits = AssumptionBits::default_symbol()
            .with_real(TriBool::True)
            .with_positive(TriBool::True)
            .with_finite(TriBool::True)
            .with_closure();
        Ok(arena.intern_symbol(&name, bits)?)
    }

    fn fresh_real_sym(&mut self, arena: &mut Arena, prefix: &str) -> Result<ExprId, CalculusError> {
        let id = self.next_id;
        self.next_id += 1;
        let name = format!("__rsym_{prefix}_{id}__");
        let bits = AssumptionBits::default_symbol()
            .with_real(TriBool::True)
            .with_finite(TriBool::True)
            .with_closure();
        Ok(arena.intern_symbol(&name, bits)?)
    }
}

/// Real-line `log` helper used ONLY inside Gruntz `x -> +oo` normalization.
fn gruntz_log(arena: &mut Arena, arg: ExprId) -> Result<ExprId, CalculusError> {
    match *arena.node(arg) {
        ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg: inner,
        } => return Ok(inner),
        ExprNode::Pow { base, exp } => {
            if arena.is_positive(base) == TriBool::True {
                let lb = gruntz_log(arena, base)?;
                return Ok(arena.mul(exp, lb)?);
            }
        }
        _ => {}
    }
    Ok(arena.log(arg)?)
}

/// Rewrites `expr` into Gruntz exponential canonical form along `t_pos -> +oo`:
/// - `sinh`/`cosh`/`tanh` -> `exp` forms
/// - `cot(u)` is already `cos(u)/sin(u)`
/// - `a**b` (when `b` depends on `t_pos`) -> `exp(b * log(a))`
/// - `log(exp(g))` -> `g` (real line along `t_pos -> +oo`)
fn preprocess_gruntz(
    arena: &mut Arena,
    expr: ExprId,
    t_pos: ExprId,
) -> Result<ExprId, CalculusError> {
    if !depends_on(arena, expr, t_pos) {
        return Ok(expr);
    }
    let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut stack: Vec<(ExprId, bool)> = vec![(expr, false)];

    while let Some((id, visited)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !depends_on(arena, id, t_pos) {
            memo.insert(id, id);
            continue;
        }
        if !visited {
            match *arena.node(id) {
                ExprNode::Symbol(_) => {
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
                ExprNode::NaryFn { args, .. } => {
                    stack.push((id, true));
                    for &a in arena.expr_args(args).iter().rev() {
                        stack.push((a, false));
                    }
                }
                ExprNode::Add { coeff, terms } => {
                    stack.push((id, true));
                    for t in arena.add_terms(terms).iter().rev() {
                        stack.push((t.term, false));
                    }
                    let _ = coeff;
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    stack.push((id, true));
                    for &nc in arena.expr_args(noncomm).iter().rev() {
                        stack.push((nc, false));
                    }
                    for p in arena.pow_terms(comm).iter().rev() {
                        stack.push((p.exp, false));
                        stack.push((p.base, false));
                    }
                    let _ = coeff;
                }
                _ => {
                    memo.insert(id, id);
                }
            }
            continue;
        }

        let res = match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                let nb = memo[&base];
                let ne = memo[&exp];
                if depends_on(arena, ne, t_pos) {
                    if matches!(arena.node(nb), ExprNode::Const(MathConst::E)) {
                        arena.exp(ne)?
                    } else {
                        let lb = gruntz_log(arena, nb)?;
                        let prod = arena.mul(ne, lb)?;
                        arena.exp(prod)?
                    }
                } else {
                    arena.pow(nb, ne)?
                }
            }
            ExprNode::UnaryFn { op, arg } => {
                let na = memo[&arg];
                match op {
                    UnaryOp::Log => gruntz_log(arena, na)?,
                    UnaryOp::Sinh => {
                        let half = arena.intern_rat(1, 2)?;
                        let ep = arena.exp(na)?;
                        let neg_a = arena.neg(na)?;
                        let em = arena.exp(neg_a)?;
                        let diff = arena.sub(ep, em)?;
                        arena.mul(half, diff)?
                    }
                    UnaryOp::Cosh => {
                        let half = arena.intern_rat(1, 2)?;
                        let ep = arena.exp(na)?;
                        let neg_a = arena.neg(na)?;
                        let em = arena.exp(neg_a)?;
                        let sum = arena.add(ep, em)?;
                        arena.mul(half, sum)?
                    }
                    UnaryOp::Tanh => {
                        let ep = arena.exp(na)?;
                        let neg_a = arena.neg(na)?;
                        let em = arena.exp(neg_a)?;
                        let num = arena.sub(ep, em)?;
                        let den = arena.add(ep, em)?;
                        arena.div(num, den)?
                    }
                    _ => arena.unary_fn(op, na)?,
                }
            }
            ExprNode::Add { coeff, terms } => {
                let ts = arena.add_terms(terms).to_vec();
                let mut parts = Vec::with_capacity(ts.len() + 1);
                if !num::is_any_zero(arena, coeff) {
                    parts.push(coeff);
                }
                for t in ts {
                    let nt = memo[&t.term];
                    parts.push(arena.mul(t.coeff, nt)?);
                }
                arena.add_many(&parts)?
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                let pts = arena.pow_terms(comm).to_vec();
                let ncs = arena.expr_args(noncomm).to_vec();
                let mut parts = Vec::with_capacity(pts.len() + ncs.len() + 1);
                if !num::is_exact_one(arena, coeff) {
                    parts.push(coeff);
                }
                for p in pts {
                    let nb = memo[&p.base];
                    let ne = memo[&p.exp];
                    let fac = if depends_on(arena, ne, t_pos) {
                        if matches!(arena.node(nb), ExprNode::Const(MathConst::E)) {
                            arena.exp(ne)?
                        } else {
                            let lb = gruntz_log(arena, nb)?;
                            let prod = arena.mul(ne, lb)?;
                            arena.exp(prod)?
                        }
                    } else if num::is_exact_one(arena, ne) {
                        nb
                    } else {
                        arena.pow(nb, ne)?
                    };
                    parts.push(fac);
                }
                for nc in ncs {
                    parts.push(memo[&nc]);
                }
                arena.mul_many(&parts)?
            }
            _ => id,
        };
        memo.insert(id, res);
    }
    Ok(memo[&expr])
}

/// Checks if `id` is `AccumBounds(lo, hi)`.
fn as_accum_bounds(arena: &Arena, id: ExprId) -> Option<(ExprId, ExprId)> {
    if let ExprNode::NaryFn {
        op: NaryOp::AccumBounds,
        args,
    } = *arena.node(id)
    {
        let s = arena.expr_args(args);
        if s.len() == 2 {
            return Some((s[0], s[1]));
        }
    }
    None
}

fn is_finite_bounds(arena: &Arena, lo: ExprId, hi: ExprId) -> bool {
    !arena.meta(lo).has_nonfinite() && !arena.meta(hi).has_nonfinite()
}

/// Computes `limit(expr, var, z0, dir)` using full Gruntz (1996) algorithm.
pub fn limit(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    z0: ExprId,
    dir: &str,
    budget: LimitBudget,
) -> Result<ExprId, CalculusError> {
    if !matches!(arena.node(var), ExprNode::Symbol(_)) {
        return Err(CalculusError::InvalidArgument(
            "limit variable must be a Symbol".into(),
        ));
    }
    if !depends_on(arena, expr, var) {
        return Ok(expr);
    }

    match dir {
        "+" | "-" => {}
        "+-" => {
            if matches!(
                arena.node(z0),
                ExprNode::Const(MathConst::Inf | MathConst::NegInf)
            ) {
                return limit_one_sided(arena, expr, var, z0, "+", budget);
            }
            let r = limit_one_sided(arena, expr, var, z0, "+", budget)?;
            let l = limit_one_sided(arena, expr, var, z0, "-", budget)?;
            if r == l {
                return Ok(r);
            }
            let r_inf = matches!(arena.node(r), ExprNode::Const(MathConst::Inf));
            let l_inf = matches!(arena.node(l), ExprNode::Const(MathConst::Inf));
            let r_ninf = matches!(arena.node(r), ExprNode::Const(MathConst::NegInf));
            let l_ninf = matches!(arena.node(l), ExprNode::Const(MathConst::NegInf));
            if (r_inf && l_ninf) || (r_ninf && l_inf) {
                return Ok(arena.intern_const(MathConst::Zoo)?);
            }
            let diff = arena.sub(r, l)?;
            if expr_is_zero_exact(arena, diff)? {
                return Ok(r);
            }
            return Err(CalculusError::LimitDoesNotExist(format!(
                "two-sided limit does not exist: left = {}, right = {}",
                arena.display_expr(l),
                arena.display_expr(r)
            )));
        }
        _ => {
            return Err(CalculusError::InvalidArgument(format!(
                "limit direction must be '+', '-', or '+-', got '{dir}'"
            )));
        }
    }

    limit_one_sided(arena, expr, var, z0, dir, budget)
}

fn limit_one_sided(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    z0: ExprId,
    dir: &str,
    budget: LimitBudget,
) -> Result<ExprId, CalculusError> {
    let mut st = GruntzState::new(budget);
    let t_pos = st.fresh_pos_sym(arena, "lim_t")?;

    let sub_expr = match *arena.node(z0) {
        ExprNode::Const(MathConst::Inf) => t_pos,
        ExprNode::Const(MathConst::NegInf) => arena.neg(t_pos)?,
        _ => {
            let neg_one = arena.intern_int(-1)?;
            let inv_t = arena.pow(t_pos, neg_one)?;
            if dir == "+" {
                arena.add(z0, inv_t)?
            } else {
                arena.sub(z0, inv_t)?
            }
        }
    };

    let mut map = FxHashMap::default();
    map.insert(var, sub_expr);
    let transformed = arena.xreplace(expr, &map)?;
    limit_inf(arena, &mut st, transformed, t_pos)
}

/// Computes `lim_{t_pos -> +oo} expr` where `t_pos` is a positive real symbol.
fn limit_inf(
    arena: &mut Arena,
    st: &mut GruntzState,
    expr: ExprId,
    t_pos: ExprId,
) -> Result<ExprId, CalculusError> {
    st.tick()?;
    if !depends_on(arena, expr, t_pos) {
        return Ok(expr);
    }
    if expr == t_pos {
        return Ok(arena.intern_const(MathConst::Inf)?);
    }
    if let Some(&cached) = st.limit_cache.get(&(expr, t_pos)) {
        return Ok(cached);
    }
    if st.depth >= st.budget.max_depth {
        return Err(CalculusError::BudgetExceeded {
            kind: "gruntz_max_depth",
            limit: st.budget.max_depth,
        });
    }
    st.depth += 1;
    let res = limit_inf_inner(arena, st, expr, t_pos);
    st.depth -= 1;
    if let Ok(val) = res {
        st.limit_cache.insert((expr, t_pos), val);
    }
    res
}

fn limit_inf_inner(
    arena: &mut Arena,
    st: &mut GruntzState,
    expr: ExprId,
    t_pos: ExprId,
) -> Result<ExprId, CalculusError> {
    let e = preprocess_gruntz(arena, expr, t_pos)?;
    if !depends_on(arena, e, t_pos) {
        return Ok(e);
    }
    if e == t_pos {
        return Ok(arena.intern_const(MathConst::Inf)?);
    }

    // Check oscillatory trigonometric limits (`sin(oo)`, `cos(oo)`, `tan(oo)`) & squeeze theorem!
    if let Some(osc_res) = try_oscillating_limit(arena, st, e, t_pos)? {
        return Ok(osc_res);
    }

    // Direct fast paths for single elementary wrappers.
    match *arena.node(e) {
        ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } => {
            let l = limit_inf(arena, st, arg, t_pos)?;
            if matches!(arena.node(l), ExprNode::Const(MathConst::Inf)) {
                return Ok(arena.intern_const(MathConst::Inf)?);
            }
            if matches!(arena.node(l), ExprNode::Const(MathConst::NegInf)) {
                return Ok(arena.intern_int(0)?);
            }
            if !depends_on(arena, l, t_pos) && !arena.meta(l).has_nonfinite() {
                return Ok(arena.exp(l)?);
            }
            // Parametric exponential like `exp(oo * sign(log(a)))`: preserve SymPy form!
            if has_inf_times_sign(arena, l) {
                return Ok(arena.exp(l)?);
            }
        }
        ExprNode::UnaryFn {
            op: UnaryOp::Atan,
            arg,
        } => {
            let l = limit_inf(arena, st, arg, t_pos)?;
            return Ok(arena.atan(l)?);
        }
        ExprNode::UnaryFn {
            op: UnaryOp::Log,
            arg,
        } => {
            let l = limit_inf(arena, st, arg, t_pos)?;
            if matches!(arena.node(l), ExprNode::Const(MathConst::Inf)) {
                return Ok(arena.intern_const(MathConst::Inf)?);
            }
            if num::is_any_zero(arena, l) {
                return Ok(arena.intern_const(MathConst::NegInf)?);
            }
            if !arena.meta(l).has_nonfinite() && !depends_on(arena, l, t_pos) {
                return Ok(arena.log(l)?);
            }
        }
        ExprNode::UnaryFn {
            op: UnaryOp::Abs,
            arg,
        } => {
            let s = gruntz_sign(arena, st, arg, t_pos)?;
            return match s {
                Some(1) => limit_inf(arena, st, arg, t_pos),
                Some(-1) => {
                    let neg = arena.neg(arg)?;
                    limit_inf(arena, st, neg, t_pos)
                }
                Some(0) => Ok(arena.intern_int(0)?),
                None => {
                    let l = limit_inf(arena, st, arg, t_pos)?;
                    Ok(arena.abs(l)?)
                }
                _ => unreachable!(),
            };
        }
        _ => {}
    }

    // Core Gruntz `mrv_leadterm(e, t_pos)`.
    let (c0, e0, t_eff) = mrv_leadterm(arena, st, e, t_pos)?;
    if num::is_any_zero(arena, c0) {
        return Ok(arena.intern_int(0)?);
    }

    match e0.cmp(&RBig::ZERO) {
        Ordering::Greater => Ok(arena.intern_int(0)?),
        Ordering::Equal => limit_inf(arena, st, c0, t_eff),
        Ordering::Less => match gruntz_sign(arena, st, c0, t_eff)? {
            Some(1) => Ok(arena.intern_const(MathConst::Inf)?),
            Some(-1) => Ok(arena.intern_const(MathConst::NegInf)?),
            Some(0) => Err(CalculusError::IndeterminateSign(
                "leading coefficient vanished during Gruntz limit".into(),
            )),
            None => {
                // Unknown parametric real sign -> `oo * sign(c0)` (matches SymPy 1.14).
                if arena.is_real(c0) == TriBool::True
                    || !depends_on(arena, c0, t_eff)
                {
                    let oo = arena.intern_const(MathConst::Inf)?;
                    let sg = arena.sign(c0)?;
                    return Ok(arena.mul(oo, sg)?);
                }
                Err(CalculusError::IndeterminateSign(format!(
                    "cannot determine sign of '{}'",
                    arena.display_expr(c0)
                )))
            }
            _ => unreachable!(),
        },
    }
}

fn has_inf_times_sign(arena: &Arena, id: ExprId) -> bool {
    if let ExprNode::Mul { comm, .. } = *arena.node(id) {
        let pts = arena.pow_terms(comm);
        let has_oo = pts
            .iter()
            .any(|p| matches!(arena.node(p.base), ExprNode::Const(MathConst::Inf | MathConst::NegInf)));
        let has_sg = pts
            .iter()
            .any(|p| matches!(arena.node(p.base), ExprNode::UnaryFn { op: UnaryOp::Sign, .. }));
        return has_oo && has_sg;
    }
    false
}

/// Handles oscillatory trig functions (`sin(g)`, `cos(g)`, `tan(g)` where `g -> ±oo` or `zoo`)
/// via `AccumBounds` and exact squeeze arithmetic (never returns a false scalar).
fn try_oscillating_limit(
    arena: &mut Arena,
    st: &mut GruntzState,
    e: ExprId,
    t_pos: ExprId,
) -> Result<Option<ExprId>, CalculusError> {
    // Direct trig call.
    if let ExprNode::UnaryFn { op, arg } = *arena.node(e)
        && matches!(op, UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tan)
    {
        if let Ok(l) = limit_inf(arena, st, arg, t_pos) {
            if matches!(
                arena.node(l),
                ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo)
            ) {
                return Ok(Some(match op {
                    UnaryOp::Sin | UnaryOp::Cos => {
                        let m1 = arena.intern_int(-1)?;
                        let p1 = arena.intern_int(1)?;
                        arena.accum_bounds(m1, p1)?
                    }
                    UnaryOp::Tan => {
                        let noo = arena.intern_const(MathConst::NegInf)?;
                        let poo = arena.intern_const(MathConst::Inf)?;
                        arena.accum_bounds(noo, poo)?
                    }
                    _ => unreachable!(),
                }));
            }
            if !arena.meta(l).has_nonfinite() && !depends_on(arena, l, t_pos) {
                return Ok(Some(arena.unary_fn(op, l)?));
            }
        }
        return Ok(None);
    }

    // Check if top-level `Mul` or `Add` directly contains an oscillating trig factor.
    match *arena.node(e) {
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let pts = arena.pow_terms(comm).to_vec();
            let mut osc_idx = None;
            for (i, p) in pts.iter().enumerate() {
                if let ExprNode::UnaryFn { op, arg } = *arena.node(p.base)
                    && matches!(op, UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tan)
                    && let Ok(l) = limit_inf(arena, st, arg, t_pos)
                    && matches!(
                        arena.node(l),
                        ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo)
                    )
                {
                    osc_idx = Some((i, op));
                    break;
                }
            }
            let Some((idx, osc_op)) = osc_idx else {
                return Ok(None);
            };
            let mut rest = vec![coeff];
            for (i, p) in pts.iter().enumerate() {
                if i != idx {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            let rest_expr = arena.mul_many(&rest)?;
            let rest_lim = limit_inf(arena, st, rest_expr, t_pos)?;
            let bounds = match osc_op {
                UnaryOp::Sin | UnaryOp::Cos => {
                    let m1 = arena.intern_int(-1)?;
                    let p1 = arena.intern_int(1)?;
                    arena.accum_bounds(m1, p1)?
                }
                UnaryOp::Tan => {
                    let noo = arena.intern_const(MathConst::NegInf)?;
                    let poo = arena.intern_const(MathConst::Inf)?;
                    arena.accum_bounds(noo, poo)?
                }
                _ => unreachable!(),
            };
            if let Some((lo, hi)) = as_accum_bounds(arena, bounds)
                && is_finite_bounds(arena, lo, hi)
                && num::is_any_zero(arena, rest_lim)
            {
                return Ok(Some(arena.intern_int(0)?));
            }
            if matches!(
                arena.node(rest_lim),
                ExprNode::Const(MathConst::Inf | MathConst::NegInf)
            ) {
                let sg = arena.sign(bounds)?;
                return Ok(Some(arena.mul(rest_lim, sg)?));
            }
            if !arena.meta(rest_lim).has_nonfinite() {
                return Ok(Some(arena.mul(rest_lim, bounds)?));
            }
            return Ok(Some(bounds));
        }
        _ => Ok(None),
    }
}

/// Computes `sign(expr)` as `t_pos -> +oo`.
fn gruntz_sign(
    arena: &mut Arena,
    st: &mut GruntzState,
    expr: ExprId,
    t_pos: ExprId,
) -> Result<Option<i8>, CalculusError> {
    if num::is_any_zero(arena, expr) {
        return Ok(Some(0));
    }
    if !depends_on(arena, expr, t_pos) {
        return determine_sign(arena, expr);
    }
    if expr == t_pos {
        return Ok(Some(1));
    }
    if let Some(s) = determine_sign(arena, expr)? {
        return Ok(Some(s));
    }
    let e = preprocess_gruntz(arena, expr, t_pos)?;
    if let ExprNode::UnaryFn {
        op: UnaryOp::Exp,
        arg,
    } = *arena.node(e)
        && arena.is_real(arg) == TriBool::True
    {
        return Ok(Some(1));
    }
    let (c0, _, t_eff) = mrv_leadterm(arena, st, e, t_pos)?;
    if num::is_any_zero(arena, c0) {
        return Ok(Some(0));
    }
    gruntz_sign(arena, st, c0, t_eff)
}

/// Compares two MRV candidates `u, v -> 0 or oo` via `lim log(u) / log(v)`.
fn compare_mrv(
    arena: &mut Arena,
    st: &mut GruntzState,
    u: ExprId,
    v: ExprId,
    t_pos: ExprId,
) -> Result<Ordering, CalculusError> {
    if u == v {
        return Ok(Ordering::Equal);
    }
    let lu = gruntz_log(arena, u)?;
    let lv = gruntz_log(arena, v)?;
    let ratio = arena.div(lu, lv)?;
    let c = limit_inf(arena, st, ratio, t_pos)?;
    if num::is_any_zero(arena, c) {
        return Ok(Ordering::Less);
    }
    if matches!(
        arena.node(c),
        ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo)
    ) {
        return Ok(Ordering::Greater);
    }
    Ok(Ordering::Equal)
}

/// Returns the union of the most rapidly varying subexpressions of `f` and `g`.
fn mrv_max(
    arena: &mut Arena,
    st: &mut GruntzState,
    f: Vec<ExprId>,
    g: Vec<ExprId>,
    t_pos: ExprId,
) -> Result<Vec<ExprId>, CalculusError> {
    if f.is_empty() {
        return Ok(g);
    }
    if g.is_empty() {
        return Ok(f);
    }
    let a = f[0];
    let b = g[0];
    match compare_mrv(arena, st, a, b, t_pos)? {
        Ordering::Greater => Ok(f),
        Ordering::Less => Ok(g),
        Ordering::Equal => {
            let mut out = f;
            for item in g {
                if !out.contains(&item) {
                    out.push(item);
                }
            }
            Ok(out)
        }
    }
}

/// Computes `mrv(expr, t_pos)` (set of most rapidly varying subexpressions as `t_pos -> +oo`).
fn mrv(
    arena: &mut Arena,
    st: &mut GruntzState,
    expr: ExprId,
    t_pos: ExprId,
) -> Result<Vec<ExprId>, CalculusError> {
    st.tick()?;
    if !depends_on(arena, expr, t_pos) {
        return Ok(Vec::new());
    }
    if expr == t_pos {
        return Ok(vec![t_pos]);
    }

    match *arena.node(expr) {
        ExprNode::Add { terms, .. } => {
            let ts = arena.add_terms(terms).to_vec();
            let mut acc = Vec::new();
            for t in ts {
                let s = mrv(arena, st, t.term, t_pos)?;
                acc = mrv_max(arena, st, acc, s, t_pos)?;
            }
            Ok(acc)
        }
        ExprNode::Mul { comm, noncomm, .. } => {
            let pts = arena.pow_terms(comm).to_vec();
            let ncs = arena.expr_args(noncomm).to_vec();
            let mut acc = Vec::new();
            for p in pts {
                let s1 = mrv(arena, st, p.base, t_pos)?;
                acc = mrv_max(arena, st, acc, s1, t_pos)?;
                let s2 = mrv(arena, st, p.exp, t_pos)?;
                acc = mrv_max(arena, st, acc, s2, t_pos)?;
            }
            for nc in ncs {
                let s = mrv(arena, st, nc, t_pos)?;
                acc = mrv_max(arena, st, acc, s, t_pos)?;
            }
            Ok(acc)
        }
        ExprNode::Pow { base, exp } => {
            let s1 = mrv(arena, st, base, t_pos)?;
            if !depends_on(arena, exp, t_pos) {
                Ok(s1)
            } else {
                let s2 = mrv(arena, st, exp, t_pos)?;
                mrv_max(arena, st, s1, s2, t_pos)
            }
        }
        ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } => {
            let s_arg = mrv(arena, st, arg, t_pos)?;
            let lim_arg = limit_inf(arena, st, arg, t_pos)?;
            if matches!(
                arena.node(lim_arg),
                ExprNode::Const(MathConst::Inf | MathConst::NegInf)
            ) || has_inf_times_sign(arena, lim_arg)
            {
                mrv_max(arena, st, vec![expr], s_arg, t_pos)
            } else {
                Ok(s_arg)
            }
        }
        ExprNode::UnaryFn { arg, .. } => mrv(arena, st, arg, t_pos),
        ExprNode::NaryFn { args, .. } => {
            let slice = arena.expr_args(args).to_vec();
            let mut acc = Vec::new();
            for a in slice {
                let s = mrv(arena, st, a, t_pos)?;
                acc = mrv_max(arena, st, acc, s, t_pos)?;
            }
            Ok(acc)
        }
        _ => Ok(Vec::new()),
    }
}

/// Counts node count inside `id` as a simplicity heuristic when picking `exp(h)` in `omega`.
fn expr_size(arena: &Arena, id: ExprId) -> usize {
    let mut visited = FxHashSet::default();
    let mut stack = vec![id];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        match *arena.node(cur) {
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }
    visited.len()
}

/// Rewrites `expr` in terms of `w = exp(h) -> 0+` where `h < 0` and `h -> -oo`.
/// Returns `(rewritten_expr, h_expr)`.
fn rewrite_mrv(
    arena: &mut Arena,
    st: &mut GruntzState,
    expr: ExprId,
    omega: &[ExprId],
    t_pos: ExprId,
    w: ExprId,
) -> Result<(ExprId, ExprId), CalculusError> {
    // Pick the simplest `exp(g)` element in `omega` (prefer negative sign so no negation needed).
    let mut chosen = omega[0];
    let mut chosen_score = (usize::MAX, usize::MAX);
    for &item in omega {
        let is_exp = matches!(
            arena.node(item),
            ExprNode::UnaryFn {
                op: UnaryOp::Exp, ..
            }
        );
        let score = (if is_exp { 0 } else { 1 }, expr_size(arena, item));
        if score < chosen_score {
            chosen = item;
            chosen_score = score;
        }
    }

    let g_raw = gruntz_log(arena, chosen)?;
    let g_sign = gruntz_sign(arena, st, g_raw, t_pos)?;
    let h = match g_sign {
        Some(1) => arena.neg(g_raw)?,
        Some(-1) => g_raw,
        Some(0) => {
            return Err(CalculusError::IndeterminateSign(
                "MRV exponent has zero sign".into(),
            ));
        }
        None => {
            return Err(CalculusError::IndeterminateSign(format!(
                "cannot determine sign of MRV exponent '{}'",
                arena.display_expr(g_raw)
            )));
        }
        _ => unreachable!(),
    };

    // Build replacement map `exp(g_i) -> exp(g_i - c_i * h) * w^{c_i}` for every `g_i` in `omega`.
    let mut repl: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for &item in omega {
        let gi = gruntz_log(arena, item)?;
        let ratio = arena.div(gi, h)?;
        let ci = limit_inf(arena, st, ratio, t_pos)?;
        let cih = arena.mul(ci, h)?;
        let rem = arena.sub(gi, cih)?;
        let exp_rem = arena.exp(rem)?;
        let w_pow = arena.pow(w, ci)?;
        let target = arena.mul(exp_rem, w_pow)?;
        repl.insert(item, target);
    }

    // Substitute carefully so `repl` applies to `exp(...)` nodes without destroying sub-terms inside `exp_rem`.
    let rewritten = xreplace_outermost(arena, expr, &repl)?;
    Ok((rewritten, h))
}

/// Top-down memoized replacement: stops recursing when a node itself matches `map`.
fn xreplace_outermost(
    arena: &mut Arena,
    root: ExprId,
    map: &FxHashMap<ExprId, ExprId>,
) -> Result<ExprId, CalculusError> {
    if let Some(&r) = map.get(&root) {
        return Ok(r);
    }
    Ok(arena.xreplace(root, map)?)
}

/// Core Gruntz `mrv_leadterm(e, t_pos)`: returns `(c0, e0, t_eff)` such that
/// `e ~ c0 * w^{e0}` as `t_eff -> +oo` (`t_eff` differs from `t_pos` if move-up occurred).
fn mrv_leadterm(
    arena: &mut Arena,
    st: &mut GruntzState,
    expr: ExprId,
    t_pos: ExprId,
) -> Result<(ExprId, RBig, ExprId), CalculusError> {
    st.tick()?;
    if !depends_on(arena, expr, t_pos) {
        return Ok((expr, RBig::ZERO, t_pos));
    }

    // Direct fast path for single `exp(c * u)` where `u -> +oo` and `c` has unknown parametric sign
    // (e.g. `a**x = exp(x * log(a))` with `a > 0`): return `(1, 0)` handled at `limit_inf`.
    if let ExprNode::UnaryFn {
        op: UnaryOp::Exp,
        arg,
    } = *arena.node(expr)
    {
        let s_arg = gruntz_sign(arena, st, arg, t_pos)?;
        if s_arg.is_none() {
            let l_arg = limit_inf(arena, st, arg, t_pos)?;
            if has_inf_times_sign(arena, l_arg) {
                return Ok((arena.exp(l_arg)?, RBig::ZERO, t_pos));
            }
        }
    }

    let mut e = expr;
    let mut omega = mrv(arena, st, e, t_pos)?;
    if omega.is_empty() {
        return Ok((e, RBig::ZERO, t_pos));
    }

    // Move-up: if `t_pos` itself is in `omega`, substitute `t_pos -> exp(t_pos)`.
    if omega.contains(&t_pos) {
        let t_new = st.fresh_pos_sym(arena, "lim_up")?;
        let exp_t = arena.exp(t_new)?;
        let mut up_map = FxHashMap::default();
        up_map.insert(t_pos, exp_t);
        e = arena.xreplace(e, &up_map)?;
        e = preprocess_gruntz(arena, e, t_new)?;
        omega = omega
            .into_iter()
            .map(|item| {
                let r = arena.xreplace(item, &up_map)?;
                preprocess_gruntz(arena, r, t_new)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (c0, e0) = mrv_leadterm_with_var(arena, st, e, &omega, t_new)?;
        return Ok((c0, e0, t_new));
    }

    let (c0, e0) = mrv_leadterm_with_var(arena, st, e, &omega, t_pos)?;
    Ok((c0, e0, t_pos))
}

fn mrv_leadterm_with_var(
    arena: &mut Arena,
    st: &mut GruntzState,
    e: ExprId,
    omega: &[ExprId],
    t_pos: ExprId,
) -> Result<(ExprId, RBig), CalculusError> {
    let w = st.fresh_pos_sym(arena, "lim_w")?;
    let log_sym = st.fresh_real_sym(arena, "lim_logw")?;

    let (rewritten, h) = rewrite_mrv(arena, st, e, omega, t_pos, w)?;
    let s_budget = SeriesBudget {
        max_order: st.budget.max_series_order,
    };
    let (c0_raw, e0) = leadterm_series(arena, rewritten, w, log_sym, s_budget)?;

    // Replace internal `log_sym` with `h = log(w)` so `c0` is back in terms of `t_pos`.
    let mut back = FxHashMap::default();
    back.insert(log_sym, h);
    let c0 = arena.xreplace(c0_raw, &back)?;
    let c0 = preprocess_gruntz(arena, c0, t_pos)?;
    Ok((c0, e0))
}
