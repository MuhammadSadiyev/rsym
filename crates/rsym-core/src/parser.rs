//! Lexer and Pratt parser for SymPy-compatible mathematical expressions.
//!
//! Precedence (matching Python / SymPy):
//! - `+`, `-` (binary): left-assoc, bp = (10, 11)
//! - `*`, `/`: left-assoc, bp = (20, 21)
//! - unary `+`, `-`: prefix bp = 25 (so `-x**2` parses as `-(x**2)`, `2**-3` as `2**(-3)`)
//! - `**`: right-assoc, bp = (31, 30)

use std::str::FromStr;

use dashu_int::IBig;
use rustc_hash::FxHashMap;

use crate::arena::Arena;
use crate::assumptions::AssumptionBits;
use crate::error::ArenaError;
use crate::node::{ExprId, MathConst, PowTerm, UnaryOp};

const MAX_DEPTH: usize = 512;

#[inline]
fn parse_ascii_i64(s: &str) -> Option<i64> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 18 {
        return None;
    }
    let mut val: i64 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val * 10 + (b - b'0') as i64;
    }
    Some(val)
}

#[inline]
fn is_math_const_name(name: &str) -> bool {
    matches!(name, "I" | "pi" | "E" | "oo" | "zoo" | "nan")
}

#[derive(Clone, Debug, PartialEq)]
enum Token<'a> {
    Int(&'a str),
    Float(&'a str),
    Ident(&'a str),
    Plus,
    Minus,
    Star,
    Slash,
    Power,
    LParen,
    RParen,
    Comma,
    Eof,
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn next_token(&mut self) -> Result<(usize, Token<'a>), ArenaError> {
        self.skip_ws();
        let start = self.pos;
        if self.pos >= self.bytes.len() {
            return Ok((start, Token::Eof));
        }

        let b = self.bytes[self.pos];
        match b {
            b'+' => {
                self.pos += 1;
                Ok((start, Token::Plus))
            }
            b'-' => {
                self.pos += 1;
                Ok((start, Token::Minus))
            }
            b'/' => {
                self.pos += 1;
                Ok((start, Token::Slash))
            }
            b'(' => {
                self.pos += 1;
                Ok((start, Token::LParen))
            }
            b')' => {
                self.pos += 1;
                Ok((start, Token::RParen))
            }
            b',' => {
                self.pos += 1;
                Ok((start, Token::Comma))
            }
            b'*' => {
                self.pos += 1;
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'*' {
                    self.pos += 1;
                    Ok((start, Token::Power))
                } else {
                    Ok((start, Token::Star))
                }
            }
            b'0'..=b'9' | b'.' => self.lex_number(start),
            c if c.is_ascii_alphabetic() || c == b'_' => {
                self.pos += 1;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                Ok((start, Token::Ident(&self.src[start..self.pos])))
            }
            _ => Err(ArenaError::ParseError {
                message: format!(
                    "unexpected character '{}'",
                    self.src[start..].chars().next().unwrap()
                ),
                position: start,
            }),
        }
    }

    fn lex_number(&mut self, start: usize) -> Result<(usize, Token<'a>), ArenaError> {
        let mut is_float = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            is_float = true;
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            is_float = true;
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(ArenaError::ParseError {
                    message: "expected exponent digits".into(),
                    position: self.pos,
                });
            }
        }
        let slice = &self.src[start..self.pos];
        if slice == "." {
            return Err(ArenaError::ParseError {
                message: "unexpected '.'".into(),
                position: start,
            });
        }
        Ok((
            start,
            if is_float {
                Token::Float(slice)
            } else {
                Token::Int(slice)
            },
        ))
    }
}

struct Parser<'a, 'b> {
    arena: &'b mut Arena,
    lexer: Lexer<'a>,
    cur: (usize, Token<'a>),
    symbols: Option<&'b FxHashMap<String, AssumptionBits>>,
    sym_cache: FxHashMap<&'a str, ExprId>,
    small_int_cache: [Option<ExprId>; 64],
    id_neg_one: Option<ExprId>,
    pow_raw_buf: Vec<(ExprId, i64)>,
    pow_buf: Vec<PowTerm>,
    depth: usize,
}

impl<'a, 'b> Parser<'a, 'b> {
    fn new(
        arena: &'b mut Arena,
        src: &'a str,
        symbols: Option<&'b FxHashMap<String, AssumptionBits>>,
    ) -> Result<Self, ArenaError> {
        let mut lexer = Lexer::new(src);
        let cur = lexer.next_token()?;
        Ok(Self {
            arena,
            lexer,
            cur,
            symbols,
            sym_cache: FxHashMap::default(),
            small_int_cache: [None; 64],
            id_neg_one: None,
            pow_raw_buf: Vec::with_capacity(8),
            pow_buf: Vec::with_capacity(8),
            depth: 0,
        })
    }

    #[inline]
    fn intern_small_int(&mut self, v: i64) -> Result<ExprId, ArenaError> {
        if (0..64).contains(&v) {
            let idx = v as usize;
            if let Some(id) = self.small_int_cache[idx] {
                return Ok(id);
            }
            let id = self.arena.intern_int(v)?;
            self.small_int_cache[idx] = Some(id);
            Ok(id)
        } else if v == -1 {
            if let Some(id) = self.id_neg_one {
                return Ok(id);
            }
            let id = self.arena.intern_int(-1)?;
            self.id_neg_one = Some(id);
            Ok(id)
        } else {
            self.arena.intern_int(v)
        }
    }

    #[inline]
    fn intern_cached_symbol(&mut self, name: &'a str) -> Result<ExprId, ArenaError> {
        if let Some(&id) = self.sym_cache.get(name) {
            return Ok(id);
        }
        let assumptions = self
            .symbols
            .and_then(|m| m.get(name).copied())
            .unwrap_or_else(AssumptionBits::default_symbol);
        let id = self.arena.intern_symbol(name, assumptions)?;
        self.sym_cache.insert(name, id);
        Ok(id)
    }

    fn flush_pow_buf(&mut self) -> Result<ExprId, ArenaError> {
        self.pow_buf.clear();
        let len = self.pow_raw_buf.len();
        for i in 0..len {
            let (base, exp) = self.pow_raw_buf[i];
            let exp_id = self.intern_small_int(exp)?;
            self.pow_buf.push(PowTerm { base, exp: exp_id });
        }
        self.pow_raw_buf.clear();
        self.arena.intern_unit_mul_comm_slice(&mut self.pow_buf)
    }

    #[inline]
    fn push_pow_raw(&mut self, sym_id: ExprId, exp: i64) -> bool {
        for entry in &mut self.pow_raw_buf {
            if entry.0 == sym_id {
                if let Some(sum) = entry.1.checked_add(exp) {
                    entry.1 = sum;
                    return true;
                }
                return false;
            }
        }
        self.pow_raw_buf.push((sym_id, exp));
        true
    }

    fn bump(&mut self) -> Result<(usize, Token<'a>), ArenaError> {
        let next = self.lexer.next_token()?;
        Ok(std::mem::replace(&mut self.cur, next))
    }

    fn expect(&mut self, expected: Token<'a>) -> Result<(), ArenaError> {
        if self.cur.1 == expected {
            self.bump()?;
            Ok(())
        } else {
            Err(ArenaError::ParseError {
                message: format!("expected {expected:?}, got {:?}", self.cur.1),
                position: self.cur.0,
            })
        }
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<ExprId, ArenaError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(ArenaError::ParseError {
                message: "maximum expression nesting depth exceeded".into(),
                position: self.cur.0,
            });
        }

        let mut lhs = self.parse_prefix()?;

        loop {
            let (l_bp, r_bp) = match self.cur.1 {
                Token::Plus | Token::Minus => (10, 11),
                Token::Star | Token::Slash => (20, 21),
                Token::Power => (31, 30),
                _ => break,
            };
            if l_bp < min_bp {
                break;
            }
            if l_bp == 10 {
                // Batch consecutive `+` / `-` chains using weighted `(term, coeff)` pairs
                // so `2*x*y + 3*y*z` never allocates throwaway `Mul(c, x*y)` nodes!
                let mut const_coeff = self.intern_small_int(0)?;
                let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
                if crate::num::is_number(self.arena, lhs) {
                    const_coeff = lhs;
                } else {
                    let one = self.intern_small_int(1)?;
                    pairs.push((lhs, one));
                }
                while matches!(self.cur.1, Token::Plus | Token::Minus) {
                    let (_, op) = self.bump()?;
                    let negate = op == Token::Minus;
                    let (term, coeff) = self.parse_additive_term(negate)?;
                    if crate::num::is_number(self.arena, term)
                        && crate::num::is_exact_one(self.arena, coeff)
                    {
                        const_coeff = crate::num::num_add(self.arena, const_coeff, term)?;
                    } else if crate::num::is_number(self.arena, term) {
                        let prod = crate::num::num_mul(self.arena, coeff, term)?;
                        const_coeff = crate::num::num_add(self.arena, const_coeff, prod)?;
                    } else if !crate::num::is_any_zero(self.arena, coeff) {
                        pairs.push((term, coeff));
                    }
                }
                lhs = self.arena.add_weighted_pairs(const_coeff, &pairs)?;
            } else if l_bp == 20 {
                // Batch consecutive `*` factors into a single `mul_many` call; flush on `/`
                // so non-finite semantics (`oo / 0 == oo`, `oo / oo == nan`) remain exact.
                let mut factors = vec![lhs];
                while matches!(self.cur.1, Token::Star | Token::Slash) {
                    let (_, op) = self.bump()?;
                    let rhs = self.parse_expr(r_bp)?;
                    if op == Token::Star {
                        factors.push(rhs);
                    } else {
                        let cur_lhs = if factors.len() == 1 {
                            factors.pop().unwrap()
                        } else {
                            let m = self.arena.mul_many(&factors)?;
                            factors.clear();
                            m
                        };
                        factors.push(self.arena.div(cur_lhs, rhs)?);
                    }
                }
                lhs = if factors.len() == 1 {
                    factors.pop().unwrap()
                } else {
                    self.arena.mul_many(&factors)?
                };
            } else {
                let (_, _op) = self.bump()?;
                let rhs = self.parse_expr(r_bp)?;
                lhs = self.arena.pow(lhs, rhs)?;
            }
        }

        self.depth -= 1;
        Ok(lhs)
    }

    /// Parses a pure commutative monomial chain (`sym[**pos_int] * ...`) directly into
    /// `self.pow_raw_buf` with zero heap allocations, falling back seamlessly to `mul_many`
    /// if any factor is non-polynomial, non-commutative, a function call, or uses `/`.
    fn parse_monomial_or_mul(&mut self) -> Result<ExprId, ArenaError> {
        self.pow_raw_buf.clear();
        loop {
            let (pos, tok) = match self.cur.1 {
                Token::Ident(name) if !is_math_const_name(name) => self.bump()?,
                _ => {
                    let has_prefix = !self.pow_raw_buf.is_empty();
                    let next = self.parse_expr(21)?;
                    if !has_prefix {
                        return self.finish_multiplicative_after_factor(next);
                    }
                    let prefix = self.flush_pow_buf()?;
                    return self.finish_multiplicative_pair(prefix, next);
                }
            };
            let Token::Ident(name) = tok else {
                unreachable!()
            };
            if self.cur.1 == Token::LParen {
                self.bump()?; // consume '('
                let call_expr = self.parse_ident_call(pos, name)?;
                let has_prefix = !self.pow_raw_buf.is_empty();
                let next = self.finish_power(call_expr)?;
                if !has_prefix {
                    return self.finish_multiplicative_after_factor(next);
                }
                let prefix = self.flush_pow_buf()?;
                return self.finish_multiplicative_pair(prefix, next);
            }
            let sym_id = self.intern_cached_symbol(name)?;
            if !self.arena.is_commutative(sym_id) {
                let has_prefix = !self.pow_raw_buf.is_empty();
                let next = self.finish_power(sym_id)?;
                if !has_prefix {
                    return self.finish_multiplicative_after_factor(next);
                }
                let prefix = self.flush_pow_buf()?;
                return self.finish_multiplicative_pair(prefix, next);
            }
            if self.cur.1 == Token::Power {
                self.bump()?; // consume '**'
                if let Token::Int(exp_s) = self.cur.1
                    && let Some(e) = parse_ascii_i64(exp_s)
                    && e > 0
                {
                    self.bump()?; // consume exponent int
                    if self.cur.1 != Token::Power && self.push_pow_raw(sym_id, e) {
                        if self.cur.1 == Token::Star {
                            self.bump()?;
                            continue;
                        }
                        if self.cur.1 == Token::Slash {
                            let prefix = self.flush_pow_buf()?;
                            return self.finish_multiplicative(prefix);
                        }
                        return self.flush_pow_buf();
                    }
                    let exp_id = self.intern_small_int(e)?;
                    let pow_rhs = if self.cur.1 == Token::Power {
                        self.bump()?;
                        let tail = self.parse_expr(30)?;
                        self.arena.pow(exp_id, tail)?
                    } else {
                        exp_id
                    };
                    let has_prefix = !self.pow_raw_buf.is_empty();
                    let next = self.arena.pow(sym_id, pow_rhs)?;
                    if !has_prefix {
                        return self.finish_multiplicative_after_factor(next);
                    }
                    let prefix = self.flush_pow_buf()?;
                    return self.finish_multiplicative_pair(prefix, next);
                }
                let rhs = self.parse_expr(30)?;
                let has_prefix = !self.pow_raw_buf.is_empty();
                let next = self.arena.pow(sym_id, rhs)?;
                if !has_prefix {
                    return self.finish_multiplicative_after_factor(next);
                }
                let prefix = self.flush_pow_buf()?;
                return self.finish_multiplicative_pair(prefix, next);
            }
            if !self.push_pow_raw(sym_id, 1) {
                let has_prefix = !self.pow_raw_buf.is_empty();
                if !has_prefix {
                    return self.finish_multiplicative_after_factor(sym_id);
                }
                let prefix = self.flush_pow_buf()?;
                return self.finish_multiplicative_pair(prefix, sym_id);
            }
            if self.cur.1 == Token::Star {
                self.bump()?;
                continue;
            }
            if self.cur.1 == Token::Slash {
                let prefix = self.flush_pow_buf()?;
                return self.finish_multiplicative(prefix);
            }
            return self.flush_pow_buf();
        }
    }

    fn finish_power(&mut self, mut lhs: ExprId) -> Result<ExprId, ArenaError> {
        if self.cur.1 == Token::Power {
            self.bump()?;
            let rhs = self.parse_expr(30)?;
            lhs = self.arena.pow(lhs, rhs)?;
        }
        Ok(lhs)
    }

    fn finish_multiplicative_after_factor(&mut self, lhs: ExprId) -> Result<ExprId, ArenaError> {
        if matches!(self.cur.1, Token::Star | Token::Slash) {
            let mut factors = vec![lhs];
            self.drain_multiplicative_into(&mut factors)
        } else {
            Ok(lhs)
        }
    }

    fn finish_multiplicative_pair(
        &mut self,
        prefix: ExprId,
        next: ExprId,
    ) -> Result<ExprId, ArenaError> {
        let mut factors = vec![prefix, next];
        self.drain_multiplicative_into(&mut factors)
    }

    fn drain_multiplicative_into(
        &mut self,
        factors: &mut Vec<ExprId>,
    ) -> Result<ExprId, ArenaError> {
        while matches!(self.cur.1, Token::Star | Token::Slash) {
            let (_, op) = self.bump()?;
            let rhs = self.parse_expr(21)?;
            if op == Token::Star {
                factors.push(rhs);
            } else {
                let cur_lhs = if factors.len() == 1 {
                    factors.pop().unwrap()
                } else {
                    let m = self.arena.mul_many(factors)?;
                    factors.clear();
                    m
                };
                factors.push(self.arena.div(cur_lhs, rhs)?);
            }
        }
        if factors.len() == 1 {
            Ok(factors.pop().unwrap())
        } else {
            self.arena.mul_many(factors)
        }
    }

    /// Parses a single term inside an additive chain, keeping a leading numeric literal
    /// coefficient separate from its unit monomial to eliminate double-`Mul` allocations.
    fn parse_additive_term(&mut self, negate: bool) -> Result<(ExprId, ExprId), ArenaError> {
        let mut lead_neg = negate;
        while matches!(self.cur.1, Token::Plus | Token::Minus) {
            let (_, op) = self.bump()?;
            if op == Token::Minus {
                lead_neg = !lead_neg;
            }
        }

        // Fast path: leading numeric literal `Int`/`Float` followed by `*` factors.
        if matches!(self.cur.1, Token::Int(_) | Token::Float(_)) {
            let num_id = self.parse_prefix()?;
            // If immediately followed by `**` or `/`, parse as normal term.
            if matches!(self.cur.1, Token::Power | Token::Slash) {
                let full = self.finish_multiplicative(num_id)?;
                let coeff = self.intern_small_int(if lead_neg { -1 } else { 1 })?;
                return Ok((full, coeff));
            }
            let signed_num = if lead_neg {
                crate::num::num_neg(self.arena, num_id)?
            } else {
                num_id
            };
            if self.cur.1 != Token::Star {
                let one = self.intern_small_int(1)?;
                return Ok((signed_num, one));
            }
            // Parse the rest of the `*` chain without multiplying in `signed_num`!
            self.bump()?; // consume '*'
            let unit = self.parse_monomial_or_mul()?;
            return Ok((unit, signed_num));
        }

        // Fast path: bare commutative monomial term like `x**20` or `x*y**2`.
        if let Token::Ident(name) = self.cur.1
            && !is_math_const_name(name)
        {
            let unit = self.parse_monomial_or_mul()?;
            let coeff = self.intern_small_int(if lead_neg { -1 } else { 1 })?;
            return Ok((unit, coeff));
        }

        let term = self.parse_expr(11)?;
        let coeff = self.intern_small_int(if lead_neg { -1 } else { 1 })?;
        Ok((term, coeff))
    }

    fn finish_multiplicative(&mut self, mut lhs: ExprId) -> Result<ExprId, ArenaError> {
        lhs = self.finish_power(lhs)?;
        self.finish_multiplicative_after_factor(lhs)
    }

    fn parse_arg_list(&mut self) -> Result<Vec<ExprId>, ArenaError> {
        let mut args = Vec::new();
        if self.cur.1 == Token::RParen {
            self.bump()?;
            return Ok(args);
        }
        loop {
            args.push(self.parse_expr(0)?);
            if self.cur.1 == Token::Comma {
                self.bump()?;
                continue;
            }
            self.expect(Token::RParen)?;
            return Ok(args);
        }
    }

    fn parse_ident_call(&mut self, pos: usize, name: &'a str) -> Result<ExprId, ArenaError> {
        match name {
            "sqrt" => {
                let arg = self.parse_expr(0)?;
                self.expect(Token::RParen)?;
                self.arena.sqrt(arg)
            }
            "Rational" => {
                let n = self.parse_signed_i64()?;
                self.expect(Token::Comma)?;
                let d = self.parse_signed_i64()?;
                self.expect(Token::RParen)?;
                self.arena.intern_rat(n, d)
            }
            "Integer" => {
                let arg = self.parse_expr(0)?;
                self.expect(Token::RParen)?;
                Ok(arg)
            }
            "sin" => self.parse_unary(UnaryOp::Sin),
            "cos" => self.parse_unary(UnaryOp::Cos),
            "tan" => self.parse_unary(UnaryOp::Tan),
            "cot" => {
                let arg = self.parse_expr(0)?;
                self.expect(Token::RParen)?;
                self.arena.cot(arg)
            }
            "exp" => self.parse_unary(UnaryOp::Exp),
            "log" => self.parse_unary(UnaryOp::Log),
            "Abs" | "abs" => self.parse_unary(UnaryOp::Abs),
            "sinh" => self.parse_unary(UnaryOp::Sinh),
            "cosh" => self.parse_unary(UnaryOp::Cosh),
            "tanh" => self.parse_unary(UnaryOp::Tanh),
            "asin" => self.parse_unary(UnaryOp::Asin),
            "acos" => self.parse_unary(UnaryOp::Acos),
            "atan" => self.parse_unary(UnaryOp::Atan),
            "sign" => self.parse_unary(UnaryOp::Sign),
            "AccumBounds" => {
                let args = self.parse_arg_list()?;
                if args.len() != 2 {
                    return Err(ArenaError::ParseError {
                        message: "AccumBounds expects exactly 2 arguments".into(),
                        position: pos,
                    });
                }
                self.arena.accum_bounds(args[0], args[1])
            }
            "O" | "Order" => {
                let args = self.parse_arg_list()?;
                match args.len() {
                    1 => self.arena.order(args[0], None),
                    3 => self.arena.order(args[0], Some((args[1], args[2]))),
                    _ => Err(ArenaError::ParseError {
                        message: "Order expects 1 or 3 arguments".into(),
                        position: pos,
                    }),
                }
            }
            "atan2" => {
                let args = self.parse_arg_list()?;
                if args.len() != 2 {
                    return Err(ArenaError::ParseError {
                        message: "atan2 expects exactly 2 arguments".into(),
                        position: pos,
                    });
                }
                self.arena.atan2(args[0], args[1])
            }
            "Min" => {
                let args = self.parse_arg_list()?;
                self.arena.min_many(&args)
            }
            "Max" => {
                let args = self.parse_arg_list()?;
                self.arena.max_many(&args)
            }
            "Derivative" => {
                let args = self.parse_arg_list()?;
                if args.len() < 2 {
                    return Err(ArenaError::ParseError {
                        message: "Derivative expects at least 2 arguments".into(),
                        position: pos,
                    });
                }
                self.arena.derivative(args[0], &args[1..])
            }
            _ => Err(ArenaError::ParseError {
                message: format!("unknown function '{name}'"),
                position: pos,
            }),
        }
    }

    fn parse_prefix(&mut self) -> Result<ExprId, ArenaError> {
        let (pos, tok) = self.bump()?;
        match tok {
            Token::Int(s) => {
                if let Some(v) = parse_ascii_i64(s) {
                    self.intern_small_int(v)
                } else if let Ok(v) = s.parse::<i64>() {
                    self.arena.intern_int(v)
                } else {
                    let big = IBig::from_str(s).map_err(|e| ArenaError::ParseError {
                        message: format!("invalid integer literal: {e}"),
                        position: pos,
                    })?;
                    self.arena.intern_big_int(big)
                }
            }
            Token::Float(s) => {
                let v = s.parse::<f64>().map_err(|e| ArenaError::ParseError {
                    message: format!("invalid float literal: {e}"),
                    position: pos,
                })?;
                self.arena.intern_float64(v)
            }
            Token::Plus => self.parse_expr(25),
            Token::Minus => {
                let rhs = self.parse_expr(25)?;
                self.arena.neg(rhs)
            }
            Token::LParen => {
                let inner = self.parse_expr(0)?;
                self.expect(Token::RParen)?;
                Ok(inner)
            }
            Token::Ident(name) => {
                if self.cur.1 == Token::LParen {
                    self.bump()?; // consume '('
                    self.parse_ident_call(pos, name)
                } else {
                    match name {
                        "I" => self.arena.intern_const(MathConst::I),
                        "pi" => self.arena.intern_const(MathConst::Pi),
                        "E" => self.arena.intern_const(MathConst::E),
                        "oo" => self.arena.intern_const(MathConst::Inf),
                        "zoo" => self.arena.intern_const(MathConst::Zoo),
                        "nan" => self.arena.intern_const(MathConst::NaN),
                        _ => self.intern_cached_symbol(name),
                    }
                }
            }
            _ => Err(ArenaError::ParseError {
                message: format!("unexpected token {tok:?}"),
                position: pos,
            }),
        }
    }

    fn parse_unary(&mut self, op: UnaryOp) -> Result<ExprId, ArenaError> {
        let arg = self.parse_expr(0)?;
        self.expect(Token::RParen)?;
        self.arena.unary_fn(op, arg)
    }

    fn parse_signed_i64(&mut self) -> Result<i64, ArenaError> {
        let neg = if self.cur.1 == Token::Minus {
            self.bump()?;
            true
        } else {
            if self.cur.1 == Token::Plus {
                self.bump()?;
            }
            false
        };
        let (pos, tok) = self.bump()?;
        match tok {
            Token::Int(s) => {
                let text = if neg { format!("-{s}") } else { s.to_string() };
                text.parse::<i64>().map_err(|e| ArenaError::ParseError {
                    message: format!("invalid integer in Rational(): {e}"),
                    position: pos,
                })
            }
            _ => Err(ArenaError::ParseError {
                message: "expected integer literal in Rational()".into(),
                position: pos,
            }),
        }
    }
}

pub fn parse_expr(arena: &mut Arena, src: &str) -> Result<ExprId, ArenaError> {
    parse_expr_with_symbols(arena, src, None)
}

pub fn parse_expr_with_symbols(
    arena: &mut Arena,
    src: &str,
    symbols: Option<&FxHashMap<String, AssumptionBits>>,
) -> Result<ExprId, ArenaError> {
    let mut parser = Parser::new(arena, src, symbols)?;
    let expr = parser.parse_expr(0)?;
    if parser.cur.1 != Token::Eof {
        return Err(ArenaError::ParseError {
            message: format!("unexpected trailing token {:?}", parser.cur.1),
            position: parser.cur.0,
        });
    }
    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precedence_and_round_trip() {
        let mut arena = Arena::new();
        let e1 = parse_expr(&mut arena, "-x**2").unwrap();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let two = arena.intern_int(2).unwrap();
        let x2 = arena.pow(x, two).unwrap();
        assert_eq!(e1, arena.neg(x2).unwrap());

        let e2 = parse_expr(&mut arena, "2**3**2").unwrap();
        assert_eq!(e2, arena.intern_int(512).unwrap());

        let e3 = parse_expr(&mut arena, "2**-3").unwrap();
        assert_eq!(e3, arena.intern_rat(1, 8).unwrap());

        let e4 = parse_expr(&mut arena, "sqrt(-4*x) + sin(x) + atan2(x, 2)").unwrap();
        let printed = arena.display_expr(e4);
        assert_eq!(parse_expr(&mut arena, &printed).unwrap(), e4);

        // Verify O(N) flat pool usage on a 200-term sum (not O(N^2)).
        let mut a2 = Arena::new();
        let big_sum = (0..200)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join(" + ");
        let parsed = parse_expr(&mut a2, &big_sum).unwrap();
        a2.verify_invariants(parsed).unwrap();
        assert_eq!(a2.pool_lens().0, 200);

        // Verify zero double-Mul: `1 + 2*x*y + 3*y*z + 5*x*z` creates NO `Mul` with coeff != 1!
        let mut a3 = Arena::new();
        let e = parse_expr(&mut a3, "1 + 2*x*y + 3*y*z + 5*x*z").unwrap();
        a3.verify_invariants(e).unwrap();
        for idx in 0..a3.len() {
            let id = ExprId::try_from_index(idx).unwrap();
            if let crate::node::ExprNode::Mul { coeff, .. } = *a3.node(id) {
                assert!(
                    crate::num::is_exact_one(&a3, coeff),
                    "double-Mul detected: {:?}",
                    a3.node(id)
                );
            }
        }
    }
}
