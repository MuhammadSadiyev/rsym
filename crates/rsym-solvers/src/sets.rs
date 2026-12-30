//! Canonical symbolic set algebra (`EmptySet`, `Reals`, `Complexes`, `FiniteSet`,
//! `FiniteTupleSet`, `Interval`, `Union`, `Intersection`, `Complement`).

use std::cmp::Ordering;

use rsym_core::{Arena, ExprId, ExprNode, MathConst};

use crate::eval::{cmp_real_expr, is_definitely_real};

/// Canonical symbolic mathematical set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SymSet {
    EmptySet,
    Reals,
    Complexes,
    FiniteSet(Vec<ExprId>),
    FiniteTupleSet(Vec<Vec<ExprId>>),
    Interval {
        start: ExprId,
        end: ExprId,
        left_open: bool,
        right_open: bool,
    },
    Union(Vec<SymSet>),
    Intersection(Vec<SymSet>),
    Complement(Box<SymSet>, Box<SymSet>),
}

impl SymSet {
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, SymSet::EmptySet)
    }

    pub fn collect_exprs(&self, out: &mut Vec<ExprId>) {
        match self {
            SymSet::EmptySet | SymSet::Reals | SymSet::Complexes => {}
            SymSet::FiniteSet(xs) => out.extend_from_slice(xs),
            SymSet::FiniteTupleSet(ts) => {
                for t in ts {
                    out.extend_from_slice(t);
                }
            }
            SymSet::Interval { start, end, .. } => {
                out.push(*start);
                out.push(*end);
            }
            SymSet::Union(parts) | SymSet::Intersection(parts) => {
                for p in parts {
                    p.collect_exprs(out);
                }
            }
            SymSet::Complement(a, b) => {
                a.collect_exprs(out);
                b.collect_exprs(out);
            }
        }
    }

    /// Canonical `FiniteSet` constructor (deduplicates, collapses empty to `EmptySet`).
    pub fn finite(arena: &Arena, mut elems: Vec<ExprId>) -> Self {
        if elems.is_empty() {
            return SymSet::EmptySet;
        }
        elems.sort_by(|&a, &b| {
            cmp_real_expr(arena, a, b).unwrap_or_else(|| a.cmp(&b))
        });
        elems.dedup();
        if elems.is_empty() {
            SymSet::EmptySet
        } else {
            SymSet::FiniteSet(elems)
        }
    }

    /// Canonical `FiniteTupleSet` constructor (deduplicates, collapses empty to `EmptySet`).
    pub fn finite_tuples(mut tuples: Vec<Vec<ExprId>>) -> Self {
        if tuples.is_empty() {
            return SymSet::EmptySet;
        }
        tuples.sort();
        tuples.dedup();
        SymSet::FiniteTupleSet(tuples)
    }

    /// Canonical `Interval(start, end, left_open, right_open)` constructor.
    pub fn interval(
        arena: &Arena,
        start: ExprId,
        end: ExprId,
        mut left_open: bool,
        mut right_open: bool,
    ) -> Self {
        if matches!(arena.node(start), ExprNode::Const(MathConst::NegInf)) {
            left_open = true;
        }
        if matches!(arena.node(end), ExprNode::Const(MathConst::Inf)) {
            right_open = true;
        }
        if matches!(arena.node(start), ExprNode::Const(MathConst::Inf))
            || matches!(arena.node(end), ExprNode::Const(MathConst::NegInf))
        {
            return SymSet::EmptySet;
        }
        if matches!(arena.node(start), ExprNode::Const(MathConst::NegInf))
            && matches!(arena.node(end), ExprNode::Const(MathConst::Inf))
        {
            return SymSet::Reals;
        }
        if let Some(ord) = cmp_real_expr(arena, start, end) {
            match ord {
                Ordering::Greater => return SymSet::EmptySet,
                Ordering::Equal => {
                    return if !left_open && !right_open {
                        SymSet::FiniteSet(vec![start])
                    } else {
                        SymSet::EmptySet
                    };
                }
                Ordering::Less => {}
            }
        }
        SymSet::Interval {
            start,
            end,
            left_open,
            right_open,
        }
    }

    /// Checks membership if decidable.
    pub fn contains(&self, arena: &Arena, elem: ExprId) -> Option<bool> {
        match self {
            SymSet::EmptySet => Some(false),
            SymSet::Complexes => Some(true),
            SymSet::Reals => is_definitely_real(arena, elem),
            SymSet::FiniteSet(xs) => {
                if xs.contains(&elem) {
                    return Some(true);
                }
                Some(false)
            }
            SymSet::FiniteTupleSet(_) => Some(false),
            SymSet::Interval {
                start,
                end,
                left_open,
                right_open,
            } => {
                if is_definitely_real(arena, elem) == Some(false) {
                    return Some(false);
                }
                let lo = cmp_real_expr(arena, elem, *start)?;
                let hi = cmp_real_expr(arena, elem, *end)?;
                let ok_lo = if *left_open {
                    lo == Ordering::Greater
                } else {
                    lo != Ordering::Less
                };
                let ok_hi = if *right_open {
                    hi == Ordering::Less
                } else {
                    hi != Ordering::Greater
                };
                Some(ok_lo && ok_hi)
            }
            SymSet::Union(parts) => {
                let mut unknown = false;
                for p in parts {
                    match p.contains(arena, elem) {
                        Some(true) => return Some(true),
                        None => unknown = true,
                        Some(false) => {}
                    }
                }
                if unknown { None } else { Some(false) }
            }
            SymSet::Intersection(parts) => {
                let mut unknown = false;
                for p in parts {
                    match p.contains(arena, elem) {
                        Some(false) => return Some(false),
                        None => unknown = true,
                        Some(true) => {}
                    }
                }
                if unknown { None } else { Some(true) }
            }
            SymSet::Complement(a, b) => match (a.contains(arena, elem), b.contains(arena, elem)) {
                (Some(false), _) | (_, Some(true)) => Some(false),
                (Some(true), Some(false)) => Some(true),
                _ => None,
            },
        }
    }

    /// Canonical union `a ∪ b`.
    pub fn union(arena: &Arena, a: SymSet, b: SymSet) -> SymSet {
        let mut flat = Vec::new();
        for s in [a, b] {
            match s {
                SymSet::EmptySet => {}
                SymSet::Union(ps) => flat.extend(ps),
                other => flat.push(other),
            }
        }
        if flat.is_empty() {
            return SymSet::EmptySet;
        }
        if flat.iter().any(|s| matches!(s, SymSet::Complexes)) {
            return SymSet::Complexes;
        }
        let has_reals = flat.iter().any(|s| matches!(s, SymSet::Reals));

        let mut intervals: Vec<(ExprId, ExprId, bool, bool)> = Vec::new();
        let mut finites: Vec<ExprId> = Vec::new();
        let mut others: Vec<SymSet> = Vec::new();

        for s in flat {
            match s {
                SymSet::Reals => {}
                SymSet::Interval {
                    start,
                    end,
                    left_open,
                    right_open,
                } => {
                    if !has_reals {
                        intervals.push((start, end, left_open, right_open));
                    }
                }
                SymSet::FiniteSet(xs) => {
                    for x in xs {
                        if has_reals && is_definitely_real(arena, x) == Some(true) {
                            continue;
                        }
                        finites.push(x);
                    }
                }
                other => others.push(other),
            }
        }

        // Merge overlapping/adjacent intervals when comparable.
        intervals.sort_by(|x, y| {
            cmp_real_expr(arena, x.0, y.0).unwrap_or(Ordering::Equal)
        });
        let mut merged_iv: Vec<(ExprId, ExprId, bool, bool)> = Vec::new();
        for iv in intervals {
            if let Some(last) = merged_iv.last_mut()
                && let Some(ord) = cmp_real_expr(arena, iv.0, last.1)
            {
                let overlaps = ord == Ordering::Less
                    || (ord == Ordering::Equal && (!last.3 || !iv.2));
                if overlaps {
                    if let Some(eord) = cmp_real_expr(arena, iv.1, last.1) {
                        match eord {
                            Ordering::Greater => {
                                last.1 = iv.1;
                                last.3 = iv.3;
                            }
                            Ordering::Equal => {
                                last.3 = last.3 && iv.3;
                            }
                            Ordering::Less => {}
                        }
                    }
                    continue;
                }
            }
            merged_iv.push(iv);
        }

        let mut result: Vec<SymSet> = Vec::new();
        if has_reals {
            result.push(SymSet::Reals);
        }
        let mut iv_sets: Vec<SymSet> = merged_iv
            .into_iter()
            .map(|(s, e, lo, ro)| SymSet::interval(arena, s, e, lo, ro))
            .collect();

        // Filter finite elements already inside merged intervals.
        finites.retain(|&x| !iv_sets.iter().any(|iv| iv.contains(arena, x) == Some(true)));
        let fin_set = SymSet::finite(arena, finites);
        if !fin_set.is_empty() {
            result.push(fin_set);
        }
        result.append(&mut iv_sets);
        result.append(&mut others);

        match result.len() {
            0 => SymSet::EmptySet,
            1 => result.pop().unwrap(),
            _ => SymSet::Union(result),
        }
    }

    /// Canonical intersection `a ∩ b`.
    pub fn intersect(arena: &Arena, a: SymSet, b: SymSet) -> SymSet {
        match (a, b) {
            (SymSet::EmptySet, _) | (_, SymSet::EmptySet) => SymSet::EmptySet,
            (SymSet::Complexes, other) | (other, SymSet::Complexes) => other,
            (SymSet::Union(ps), other) | (other, SymSet::Union(ps)) => {
                let mut acc = SymSet::EmptySet;
                for p in ps {
                    let inter = SymSet::intersect(arena, p, other.clone());
                    acc = SymSet::union(arena, acc, inter);
                }
                acc
            }
            (SymSet::Reals, SymSet::Reals) => SymSet::Reals,
            (SymSet::Reals, iv @ SymSet::Interval { .. })
            | (iv @ SymSet::Interval { .. }, SymSet::Reals) => iv,
            (SymSet::Reals, SymSet::FiniteSet(xs)) | (SymSet::FiniteSet(xs), SymSet::Reals) => {
                let real_xs: Vec<ExprId> = xs
                    .into_iter()
                    .filter(|&x| is_definitely_real(arena, x) == Some(true))
                    .collect();
                SymSet::finite(arena, real_xs)
            }
            (
                SymSet::Interval {
                    start: s1,
                    end: e1,
                    left_open: lo1,
                    right_open: ro1,
                },
                SymSet::Interval {
                    start: s2,
                    end: e2,
                    left_open: lo2,
                    right_open: ro2,
                },
            ) => {
                if let (Some(so), Some(eo)) =
                    (cmp_real_expr(arena, s1, s2), cmp_real_expr(arena, e1, e2))
                {
                    let (start, lo) = match so {
                        Ordering::Greater => (s1, lo1),
                        Ordering::Less => (s2, lo2),
                        Ordering::Equal => (s1, lo1 || lo2),
                    };
                    let (end, ro) = match eo {
                        Ordering::Less => (e1, ro1),
                        Ordering::Greater => (e2, ro2),
                        Ordering::Equal => (e1, ro1 || ro2),
                    };
                    SymSet::interval(arena, start, end, lo, ro)
                } else {
                    SymSet::Intersection(vec![
                        SymSet::Interval {
                            start: s1,
                            end: e1,
                            left_open: lo1,
                            right_open: ro1,
                        },
                        SymSet::Interval {
                            start: s2,
                            end: e2,
                            left_open: lo2,
                            right_open: ro2,
                        },
                    ])
                }
            }
            (SymSet::FiniteSet(xs), ref other) | (ref other, SymSet::FiniteSet(xs)) => {
                let kept: Vec<ExprId> = xs
                    .into_iter()
                    .filter(|&x| other.contains(arena, x) == Some(true))
                    .collect();
                SymSet::finite(arena, kept)
            }
            (left, right) => {
                if left == right {
                    left
                } else {
                    SymSet::Intersection(vec![left, right])
                }
            }
        }
    }

    /// Canonical set complement `a \ b`.
    pub fn complement(arena: &Arena, a: SymSet, b: SymSet) -> SymSet {
        match (a, b) {
            (SymSet::EmptySet, _) => SymSet::EmptySet,
            (x, SymSet::EmptySet) => x,
            (_, SymSet::Complexes) => SymSet::EmptySet,
            (SymSet::Reals, SymSet::Reals) => SymSet::EmptySet,
            (x, SymSet::Union(ps)) => {
                let mut cur = x;
                for p in ps {
                    cur = SymSet::complement(arena, cur, p);
                }
                cur
            }
            (SymSet::Union(ps), sub) => {
                let mut acc = SymSet::EmptySet;
                for p in ps {
                    let c = SymSet::complement(arena, p, sub.clone());
                    acc = SymSet::union(arena, acc, c);
                }
                acc
            }
            (SymSet::FiniteSet(xs), sub) => {
                let kept: Vec<ExprId> = xs
                    .into_iter()
                    .filter(|&x| sub.contains(arena, x) == Some(false))
                    .collect();
                SymSet::finite(arena, kept)
            }
            (SymSet::Interval { .. }, SymSet::Reals) => SymSet::EmptySet,
            (
                SymSet::Interval {
                    start: s1,
                    end: e1,
                    left_open: lo1,
                    right_open: ro1,
                },
                SymSet::Interval {
                    start: s2,
                    end: e2,
                    left_open: lo2,
                    right_open: ro2,
                },
            ) => {
                let iv1 = SymSet::Interval {
                    start: s1,
                    end: e1,
                    left_open: lo1,
                    right_open: ro1,
                };
                if let (Some(s2_e1), Some(s1_e2)) =
                    (cmp_real_expr(arena, s2, e1), cmp_real_expr(arena, s1, e2))
                {
                    if s2_e1 == Ordering::Greater
                        || (s2_e1 == Ordering::Equal && (ro1 || lo2))
                        || s1_e2 == Ordering::Greater
                        || (s1_e2 == Ordering::Equal && (lo1 || ro2))
                    {
                        return iv1;
                    }
                    let left = SymSet::interval(arena, s1, s2, lo1, !lo2);
                    let right = SymSet::interval(arena, e2, e1, !ro2, ro1);
                    return SymSet::union(arena, left, right);
                }
                SymSet::Complement(
                    Box::new(iv1),
                    Box::new(SymSet::Interval {
                        start: s2,
                        end: e2,
                        left_open: lo2,
                        right_open: ro2,
                    }),
                )
            }
            (
                iv @ SymSet::Interval { .. },
                SymSet::FiniteSet(xs),
            ) => {
                let mut cur = iv;
                for x in xs {
                    let pt = SymSet::Interval {
                        start: x,
                        end: x,
                        left_open: false,
                        right_open: false,
                    };
                    cur = SymSet::complement(arena, cur, pt);
                }
                cur
            }
            (left, right) => {
                if left == right {
                    SymSet::EmptySet
                } else {
                    SymSet::Complement(Box::new(left), Box::new(right))
                }
            }
        }
    }

    pub fn display(&self, arena: &Arena) -> String {
        match self {
            SymSet::EmptySet => "EmptySet".to_string(),
            SymSet::Reals => "Reals".to_string(),
            SymSet::Complexes => "Complexes".to_string(),
            SymSet::FiniteSet(xs) => {
                let inner: Vec<String> = xs.iter().map(|&x| arena.display_expr(x)).collect();
                format!("{{{}}}", inner.join(", "))
            }
            SymSet::FiniteTupleSet(ts) => {
                let inner: Vec<String> = ts
                    .iter()
                    .map(|t| {
                        let elems: Vec<String> =
                            t.iter().map(|&x| arena.display_expr(x)).collect();
                        format!("({})", elems.join(", "))
                    })
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
            SymSet::Interval {
                start,
                end,
                left_open,
                right_open,
            } => {
                let s = arena.display_expr(*start);
                let e = arena.display_expr(*end);
                match (left_open, right_open) {
                    (false, false) => format!("Interval({s}, {e})"),
                    (true, true) => format!("Interval.open({s}, {e})"),
                    (true, false) => format!("Interval.Lopen({s}, {e})"),
                    (false, true) => format!("Interval.Ropen({s}, {e})"),
                }
            }
            SymSet::Union(ps) => {
                let inner: Vec<String> = ps.iter().map(|p| p.display(arena)).collect();
                format!("Union({})", inner.join(", "))
            }
            SymSet::Intersection(ps) => {
                let inner: Vec<String> = ps.iter().map(|p| p.display(arena)).collect();
                format!("Intersection({})", inner.join(", "))
            }
            SymSet::Complement(a, b) => {
                format!("Complement({}, {})", a.display(arena), b.display(arena))
            }
        }
    }
}
