//! SymPy-compatible expression printer.
//!
//! `default_sort_key`-style ordering is applied **ONLY** here during formatting —
//! internal `Arena` storage stays strictly sorted by `ExprId` (ADR-001 Rev 3).

use std::cmp::Ordering;

use dashu_int::ops::UnsignedAbs;

use crate::arena::Arena;
use crate::node::{AddTerm, ExprId, ExprNode, MathConst, NaryOp, PowTerm, UnaryOp};
use crate::num;

const PREC_ADD: u8 = 1;
const PREC_MUL: u8 = 2;
const PREC_POW: u8 = 3;

pub fn unary_op_name(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Sin => "sin",
        UnaryOp::Cos => "cos",
        UnaryOp::Tan => "tan",
        UnaryOp::Exp => "exp",
        UnaryOp::Log => "log",
        UnaryOp::Abs => "Abs",
        UnaryOp::Sinh => "sinh",
        UnaryOp::Cosh => "cosh",
        UnaryOp::Tanh => "tanh",
        UnaryOp::Asin => "asin",
        UnaryOp::Acos => "acos",
        UnaryOp::Atan => "atan",
        UnaryOp::Sign => "sign",
    }
}

pub fn format_expr(arena: &Arena, id: ExprId) -> String {
    let mut out = String::new();
    write_expr(arena, id, 0, &mut out);
    out
}

fn cmp_display_order(arena: &Arena, a: ExprId, b: ExprId) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    let ra = display_rank(arena, a);
    let rb = display_rank(arena, b);
    ra.cmp(&rb).then_with(|| match (*arena.node(a), *arena.node(b)) {
        (ExprNode::Symbol(sa), ExprNode::Symbol(sb)) => {
            arena.symbol_data(sa).name.cmp(&arena.symbol_data(sb).name)
        }
        (ExprNode::Const(ca), ExprNode::Const(cb)) => ca.sympy_name().cmp(cb.sympy_name()),
        (ExprNode::Pow { base: ba, exp: ea }, ExprNode::Pow { base: bb, exp: eb }) => {
            cmp_display_order(arena, ba, bb).then_with(|| cmp_display_order(arena, ea, eb))
        }
        _ => format_expr(arena, a).cmp(&format_expr(arena, b)),
    })
}

fn display_rank(arena: &Arena, id: ExprId) -> u8 {
    match *arena.node(id) {
        ExprNode::Int(_)
        | ExprNode::Rat { .. }
        | ExprNode::BigInt(_)
        | ExprNode::BigRat(_)
        | ExprNode::Float64(_) => 0,
        ExprNode::Symbol(_) => 1,
        ExprNode::Pow { .. } => 2,
        ExprNode::Mul { .. } => 3,
        ExprNode::Add { .. } => 4,
        ExprNode::Const(_) => 5,
        ExprNode::UnaryFn { .. } | ExprNode::NaryFn { .. } => 6,
    }
}

fn write_expr(arena: &Arena, id: ExprId, parent_prec: u8, out: &mut String) {
    match *arena.node(id) {
        ExprNode::Int(v) => {
            if v < 0 && parent_prec >= PREC_POW {
                out.push('(');
                out.push_str(&v.to_string());
                out.push(')');
            } else {
                out.push_str(&v.to_string());
            }
        }
        ExprNode::Rat { num, den } => {
            if parent_prec >= PREC_MUL {
                out.push('(');
                out.push_str(&format!("{num}/{den}"));
                out.push(')');
            } else {
                out.push_str(&format!("{num}/{den}"));
            }
        }
        ExprNode::BigInt(bid) => {
            let s = arena.big_int(bid).to_string();
            if s.starts_with('-') && parent_prec >= PREC_POW {
                out.push('(');
                out.push_str(&s);
                out.push(')');
            } else {
                out.push_str(&s);
            }
        }
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid);
            if parent_prec >= PREC_MUL {
                out.push('(');
                out.push_str(&format!("{}/{}", r.numerator(), r.denominator()));
                out.push(')');
            } else {
                out.push_str(&format!("{}/{}", r.numerator(), r.denominator()));
            }
        }
        ExprNode::Float64(bits) => {
            let v = f64::from_bits(bits);
            let s = format!("{v:?}");
            if v < 0.0 && parent_prec >= PREC_POW {
                out.push('(');
                out.push_str(&s);
                out.push(')');
            } else {
                out.push_str(&s);
            }
        }
        ExprNode::Const(c) => {
            if c == MathConst::NegInf && parent_prec >= PREC_POW {
                out.push_str("(-oo)");
            } else {
                out.push_str(c.sympy_name());
            }
        }
        ExprNode::Symbol(sid) => {
            out.push_str(&arena.symbol_data(sid).name);
        }
        ExprNode::Pow { base, exp } => {
            let need_paren = parent_prec > PREC_POW;
            if need_paren {
                out.push('(');
            }
            write_expr(arena, base, PREC_POW, out);
            out.push_str("**");
            write_expr(arena, exp, PREC_POW, out);
            if need_paren {
                out.push(')');
            }
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            let need_paren = parent_prec >= PREC_POW;
            if need_paren {
                out.push('(');
            }
            let mut c_terms: Vec<PowTerm> = arena.pow_terms(comm).to_vec();
            c_terms.sort_by(|a, b| cmp_display_order(arena, a.base, b.base));
            let nc_terms = arena.expr_args(noncomm);

            let mut first = true;
            if num::is_exact_neg_one(arena, coeff) {
                out.push('-');
            } else if !num::is_exact_one(arena, coeff) {
                write_expr(arena, coeff, PREC_MUL, out);
                first = false;
            }

            for p in c_terms {
                if !first {
                    out.push('*');
                }
                first = false;
                if num::is_exact_one(arena, p.exp) {
                    write_expr(arena, p.base, PREC_MUL, out);
                } else {
                    write_expr(arena, p.base, PREC_POW, out);
                    out.push_str("**");
                    write_expr(arena, p.exp, PREC_POW, out);
                }
            }
            for &nc in nc_terms {
                if !first {
                    out.push('*');
                }
                first = false;
                write_expr(arena, nc, PREC_MUL, out);
            }
            if need_paren {
                out.push(')');
            }
        }
        ExprNode::Add { coeff, terms } => {
            let need_paren = parent_prec > PREC_ADD;
            if need_paren {
                out.push('(');
            }
            let mut normal_terms: Vec<AddTerm> = Vec::with_capacity(terms.len as usize);
            let mut order_terms: Vec<AddTerm> = Vec::new();
            for &t in arena.add_terms(terms) {
                if arena.is_order_term(t.term) {
                    order_terms.push(t);
                } else {
                    normal_terms.push(t);
                }
            }
            normal_terms.sort_by(|a, b| cmp_display_order(arena, a.term, b.term));
            order_terms.sort_by(|a, b| cmp_display_order(arena, a.term, b.term));

            let mut first = true;
            for t in normal_terms {
                let is_neg = num::is_negative_num(arena, t.coeff);
                if first {
                    first = false;
                    if num::is_exact_neg_one(arena, t.coeff) {
                        out.push('-');
                        write_expr(arena, t.term, PREC_MUL, out);
                    } else if num::is_exact_one(arena, t.coeff) {
                        write_expr(arena, t.term, PREC_ADD, out);
                    } else {
                        write_expr(arena, t.coeff, PREC_MUL, out);
                        out.push('*');
                        write_expr(arena, t.term, PREC_MUL, out);
                    }
                } else if is_neg {
                    out.push_str(" - ");
                    let abs_s = abs_number_str(arena, t.coeff);
                    if abs_s == "1" {
                        write_expr(arena, t.term, PREC_MUL, out);
                    } else {
                        out.push_str(&abs_s);
                        out.push('*');
                        write_expr(arena, t.term, PREC_MUL, out);
                    }
                } else {
                    out.push_str(" + ");
                    if num::is_exact_one(arena, t.coeff) {
                        write_expr(arena, t.term, PREC_ADD, out);
                    } else {
                        write_expr(arena, t.coeff, PREC_MUL, out);
                        out.push('*');
                        write_expr(arena, t.term, PREC_MUL, out);
                    }
                }
            }
            if !num::is_exact_zero(arena, coeff) {
                if first {
                    first = false;
                    write_expr(arena, coeff, PREC_ADD, out);
                } else if num::is_negative_num(arena, coeff) {
                    out.push_str(" - ");
                    out.push_str(&abs_number_str(arena, coeff));
                } else {
                    out.push_str(" + ");
                    write_expr(arena, coeff, PREC_ADD, out);
                }
            }
            // Big-O terms are ALWAYS printed last (matching SymPy convention).
            for t in order_terms {
                if first {
                    first = false;
                    write_expr(arena, t.term, PREC_ADD, out);
                } else {
                    out.push_str(" + ");
                    write_expr(arena, t.term, PREC_ADD, out);
                }
            }
            if need_paren {
                out.push(')');
            }
        }
        ExprNode::UnaryFn { op, arg } => {
            out.push_str(unary_op_name(op));
            out.push('(');
            write_expr(arena, arg, 0, out);
            out.push(')');
        }
        ExprNode::NaryFn { op, args } => {
            let slice = arena.expr_args(args);
            if matches!(op, NaryOp::Order) {
                out.push_str("O(");
                if slice.len() == 3 {
                    write_expr(arena, slice[0], 0, out);
                    out.push_str(", (");
                    write_expr(arena, slice[1], 0, out);
                    out.push_str(", ");
                    write_expr(arena, slice[2], 0, out);
                    out.push_str("))");
                } else if let Some(&e) = slice.first() {
                    write_expr(arena, e, 0, out);
                    out.push(')');
                } else {
                    out.push(')');
                }
                return;
            }
            if matches!(op, NaryOp::RootOf) && slice.len() == 3 {
                out.push_str("CRootOf(");
                write_expr(arena, slice[0], 0, out);
                out.push_str(", ");
                write_expr(arena, slice[2], 0, out);
                out.push(')');
                return;
            }
            if matches!(op, NaryOp::Integral) && (slice.len() == 2 || slice.len() == 4) {
                out.push_str("Integral(");
                write_expr(arena, slice[0], 0, out);
                if slice.len() == 2 {
                    out.push_str(", ");
                    write_expr(arena, slice[1], 0, out);
                } else {
                    out.push_str(", (");
                    write_expr(arena, slice[1], 0, out);
                    out.push_str(", ");
                    write_expr(arena, slice[2], 0, out);
                    out.push_str(", ");
                    write_expr(arena, slice[3], 0, out);
                    out.push(')');
                }
                out.push(')');
                return;
            }
            if let NaryOp::User(fid) = op {
                out.push_str(arena.func_name(fid));
                out.push('(');
                for (i, &a) in slice.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_expr(arena, a, 0, out);
                }
                out.push(')');
                return;
            }
            let name = match op {
                NaryOp::Atan2 => "atan2",
                NaryOp::Min => "Min",
                NaryOp::Max => "Max",
                NaryOp::Derivative => "Derivative",
                NaryOp::AccumBounds => "AccumBounds",
                NaryOp::Subs => "Subs",
                NaryOp::Order | NaryOp::RootOf | NaryOp::Integral | NaryOp::User(_) => {
                    unreachable!()
                }
            };
            out.push_str(name);
            out.push('(');
            for (i, &a) in slice.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_expr(arena, a, 0, out);
            }
            out.push(')');
        }
    }
}

fn abs_number_str(arena: &Arena, id: ExprId) -> String {
    match *arena.node(id) {
        ExprNode::Int(v) => (v as i128).unsigned_abs().to_string(),
        ExprNode::Rat { num, den } => format!("({}/{})", (num as i128).unsigned_abs(), den.get()),
        ExprNode::BigInt(bid) => arena.big_int(bid).unsigned_abs().to_string(),
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid);
            format!("({}/{})", r.numerator().unsigned_abs(), r.denominator())
        }
        ExprNode::Float64(bits) => format!("{:?}", f64::from_bits(bits).abs()),
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assumptions::AssumptionBits;

    #[test]
    fn order_prints_last_in_add() {
        let mut arena = Arena::new();
        let x = arena.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();
        let one = arena.intern_int(1).unwrap();
        let five = arena.intern_int(5).unwrap();
        let x5 = arena.pow(x, five).unwrap();
        let o = arena.order(x5, None).unwrap();
        let s = arena.add_many(&[one, x, o]).unwrap();
        assert!(format_expr(&arena, s).ends_with(" + O(x**5)"), "got: {}", format_expr(&arena, s));
    }
}
