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
use crate::node::{ExprId, MathConst};

const MAX_DEPTH: usize = 512;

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
                message: format!("unexpected character '{}'", self.src[start..].chars().next().unwrap()),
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
        Ok((start, if is_float { Token::Float(slice) } else { Token::Int(slice) }))
    }
}

struct Parser<'a, 'b> {
    arena: &'b mut Arena,
    lexer: Lexer<'a>,
    cur: (usize, Token<'a>),
    symbols: Option<&'b FxHashMap<String, AssumptionBits>>,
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
            depth: 0,
        })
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
            let (_, op) = self.bump()?;
            let rhs = self.parse_expr(r_bp)?;
            lhs = match op {
                Token::Plus => self.arena.add(lhs, rhs)?,
                Token::Minus => self.arena.sub(lhs, rhs)?,
                Token::Star => self.arena.mul(lhs, rhs)?,
                Token::Slash => self.arena.div(lhs, rhs)?,
                Token::Power => self.arena.pow(lhs, rhs)?,
                _ => unreachable!(),
            };
        }

        self.depth -= 1;
        Ok(lhs)
    }

    fn parse_prefix(&mut self) -> Result<ExprId, ArenaError> {
        let (pos, tok) = self.bump()?;
        match tok {
            Token::Int(s) => {
                if let Ok(v) = s.parse::<i64>() {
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
                    match name {
                        "sqrt" => {
                            let arg = self.parse_expr(0)?;
                            self.expect(Token::RParen)?;
                            let half = self.arena.intern_rat(1, 2)?;
                            self.arena.pow(arg, half)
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
                        _ => Err(ArenaError::ParseError {
                            message: format!("unknown function '{name}'"),
                            position: pos,
                        }),
                    }
                } else {
                    match name {
                        "I" => self.arena.intern_const(MathConst::I),
                        "pi" => self.arena.intern_const(MathConst::Pi),
                        "E" => self.arena.intern_const(MathConst::E),
                        "oo" => self.arena.intern_const(MathConst::Inf),
                        "zoo" => self.arena.intern_const(MathConst::Zoo),
                        "nan" => self.arena.intern_const(MathConst::NaN),
                        _ => {
                            let assumptions = self
                                .symbols
                                .and_then(|m| m.get(name).copied())
                                .unwrap_or_else(AssumptionBits::default_symbol);
                            self.arena.intern_symbol(name, assumptions)
                        }
                    }
                }
            }
            _ => Err(ArenaError::ParseError {
                message: format!("unexpected token {tok:?}"),
                position: pos,
            }),
        }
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
        let x = arena.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();
        let two = arena.intern_int(2).unwrap();
        let x2 = arena.pow(x, two).unwrap();
        assert_eq!(e1, arena.neg(x2).unwrap());

        let e2 = parse_expr(&mut arena, "2**3**2").unwrap();
        assert_eq!(e2, arena.intern_int(512).unwrap());

        let e3 = parse_expr(&mut arena, "2**-3").unwrap();
        assert_eq!(e3, arena.intern_rat(1, 8).unwrap());

        let e4 = parse_expr(&mut arena, "sqrt(-4*x)").unwrap();
        let printed = arena.display_expr(e4);
        assert_eq!(parse_expr(&mut arena, &printed).unwrap(), e4);
    }
}
