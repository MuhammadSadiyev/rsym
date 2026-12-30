//! L1-Tiled Chunked Bytecode VM with liveness-based register reuse and `rayon` parallelism.
//!
//! Design (ADR-001 Rev 4):
//! - Lowered iteratively in topological post-order from the hash-consed DAG (sharing preserved).
//! - Liveness-based register allocator recycles dead virtual registers so a 200-op DAG stays
//!   in ~6–16 live `[f64; 64]` tile registers (8 KB — 100% inside L1d cache).
//! - Integer powers (`|k| <= 64`) lower to binary square-and-multiply chains; `x**(1/2)` -> `sqrt`;
//!   `x**(-1)` -> `1/x` (`powf` only for true non-integer powers).
//! - Safe `regs.get_disjoint_mut` gives LLVM unconditional `noalias` for AVX2/SSE SIMD.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::arena::Arena;
use crate::error::ArenaError;
use crate::node::{ExprId, ExprNode, MathConst, NaryOp, UnaryOp};
use crate::num;

/// Number of `f64` points per L1-tiled register (`64 * 8 = 512 B` per register).
pub const VM_TILE: usize = 64;

const PARALLEL_THRESHOLD: usize = 4096;
const PAR_CHUNK_POINTS: usize = 4096;

#[derive(Copy, Clone, Debug)]
enum Inst {
    LoadVar { dst: u16, var: u16 },
    LoadConst { dst: u16, idx: u16 },
    Add { dst: u16, a: u16, b: u16 },
    Sub { dst: u16, a: u16, b: u16 },
    Mul { dst: u16, a: u16, b: u16 },
    Min { dst: u16, a: u16, b: u16 },
    Max { dst: u16, a: u16, b: u16 },
    Atan2 { dst: u16, a: u16, b: u16 },
    PowF { dst: u16, a: u16, b: u16 },
    AddConst { dst: u16, a: u16, c: u16 },
    MulConst { dst: u16, a: u16, c: u16 },
    PowConst { dst: u16, a: u16, c: u16 },
    Neg { dst: u16, a: u16 },
    Recip { dst: u16, a: u16 },
    Square { dst: u16, a: u16 },
    Sqrt { dst: u16, a: u16 },
    Sin { dst: u16, a: u16 },
    Cos { dst: u16, a: u16 },
    Tan { dst: u16, a: u16 },
    Exp { dst: u16, a: u16 },
    Log { dst: u16, a: u16 },
    Abs { dst: u16, a: u16 },
    Sinh { dst: u16, a: u16 },
    Cosh { dst: u16, a: u16 },
    Tanh { dst: u16, a: u16 },
    Asin { dst: u16, a: u16 },
    Acos { dst: u16, a: u16 },
    Atan { dst: u16, a: u16 },
    Sign { dst: u16, a: u16 },
}

#[derive(Copy, Clone, Debug)]
enum VInst {
    LoadVar(u16),
    LoadConst(u16),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Min(u32, u32),
    Max(u32, u32),
    Atan2(u32, u32),
    PowF(u32, u32),
    AddConst(u32, u16),
    MulConst(u32, u16),
    PowConst(u32, u16),
    Neg(u32),
    Recip(u32),
    Square(u32),
    Sqrt(u32),
    Sin(u32),
    Cos(u32),
    Tan(u32),
    Exp(u32),
    Log(u32),
    Abs(u32),
    Sinh(u32),
    Cosh(u32),
    Tanh(u32),
    Asin(u32),
    Acos(u32),
    Atan(u32),
    Sign(u32),
}

impl VInst {
    #[inline]
    fn inputs(self) -> [Option<u32>; 2] {
        match self {
            VInst::LoadVar(_) | VInst::LoadConst(_) => [None, None],
            VInst::Add(a, b)
            | VInst::Sub(a, b)
            | VInst::Mul(a, b)
            | VInst::Min(a, b)
            | VInst::Max(a, b)
            | VInst::Atan2(a, b)
            | VInst::PowF(a, b) => [Some(a), Some(b)],
            VInst::AddConst(a, _)
            | VInst::MulConst(a, _)
            | VInst::PowConst(a, _)
            | VInst::Neg(a)
            | VInst::Recip(a)
            | VInst::Square(a)
            | VInst::Sqrt(a)
            | VInst::Sin(a)
            | VInst::Cos(a)
            | VInst::Tan(a)
            | VInst::Exp(a)
            | VInst::Log(a)
            | VInst::Abs(a)
            | VInst::Sinh(a)
            | VInst::Cosh(a)
            | VInst::Tanh(a)
            | VInst::Asin(a)
            | VInst::Acos(a)
            | VInst::Atan(a)
            | VInst::Sign(a) => [Some(a), None],
        }
    }

    fn materialize(self, dst: u16, phys: &[u16]) -> Inst {
        match self {
            VInst::LoadVar(var) => Inst::LoadVar { dst, var },
            VInst::LoadConst(idx) => Inst::LoadConst { dst, idx },
            VInst::Add(a, b) => Inst::Add { dst, a: phys[a as usize], b: phys[b as usize] },
            VInst::Sub(a, b) => Inst::Sub { dst, a: phys[a as usize], b: phys[b as usize] },
            VInst::Mul(a, b) => Inst::Mul { dst, a: phys[a as usize], b: phys[b as usize] },
            VInst::Min(a, b) => Inst::Min { dst, a: phys[a as usize], b: phys[b as usize] },
            VInst::Max(a, b) => Inst::Max { dst, a: phys[a as usize], b: phys[b as usize] },
            VInst::Atan2(a, b) => Inst::Atan2 { dst, a: phys[a as usize], b: phys[b as usize] },
            VInst::PowF(a, b) => Inst::PowF { dst, a: phys[a as usize], b: phys[b as usize] },
            VInst::AddConst(a, c) => Inst::AddConst { dst, a: phys[a as usize], c },
            VInst::MulConst(a, c) => Inst::MulConst { dst, a: phys[a as usize], c },
            VInst::PowConst(a, c) => Inst::PowConst { dst, a: phys[a as usize], c },
            VInst::Neg(a) => Inst::Neg { dst, a: phys[a as usize] },
            VInst::Recip(a) => Inst::Recip { dst, a: phys[a as usize] },
            VInst::Square(a) => Inst::Square { dst, a: phys[a as usize] },
            VInst::Sqrt(a) => Inst::Sqrt { dst, a: phys[a as usize] },
            VInst::Sin(a) => Inst::Sin { dst, a: phys[a as usize] },
            VInst::Cos(a) => Inst::Cos { dst, a: phys[a as usize] },
            VInst::Tan(a) => Inst::Tan { dst, a: phys[a as usize] },
            VInst::Exp(a) => Inst::Exp { dst, a: phys[a as usize] },
            VInst::Log(a) => Inst::Log { dst, a: phys[a as usize] },
            VInst::Abs(a) => Inst::Abs { dst, a: phys[a as usize] },
            VInst::Sinh(a) => Inst::Sinh { dst, a: phys[a as usize] },
            VInst::Cosh(a) => Inst::Cosh { dst, a: phys[a as usize] },
            VInst::Tanh(a) => Inst::Tanh { dst, a: phys[a as usize] },
            VInst::Asin(a) => Inst::Asin { dst, a: phys[a as usize] },
            VInst::Acos(a) => Inst::Acos { dst, a: phys[a as usize] },
            VInst::Atan(a) => Inst::Atan { dst, a: phys[a as usize] },
            VInst::Sign(a) => Inst::Sign { dst, a: phys[a as usize] },
        }
    }
}

/// Compiled L1-tiled bytecode program derived from a hash-consed [`Arena`] DAG.
#[derive(Clone, Debug)]
pub struct CompiledExpr {
    num_vars: usize,
    num_regs: usize,
    out_reg: u16,
    consts: Vec<f64>,
    code: Vec<Inst>,
}

impl CompiledExpr {
    #[inline]
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    #[inline]
    pub fn num_regs(&self) -> usize {
        self.num_regs
    }

    #[inline]
    pub fn num_insts(&self) -> usize {
        self.code.len()
    }

    /// Evaluates the compiled program at a single point.
    pub fn eval_scalar(&self, vars: &[f64]) -> Result<f64, ArenaError> {
        if vars.len() != self.num_vars {
            return Err(ArenaError::InvalidArgument(format!(
                "expected {} variable values, got {}",
                self.num_vars,
                vars.len()
            )));
        }
        let mut regs = vec![0.0f64; self.num_regs];
        Ok(self.eval_scalar_with_buf(vars, &mut regs))
    }

    fn eval_scalar_with_buf(&self, vars: &[f64], regs: &mut [f64]) -> f64 {
        for &inst in &self.code {
            match inst {
                Inst::LoadVar { dst, var } => regs[dst as usize] = vars[var as usize],
                Inst::LoadConst { dst, idx } => regs[dst as usize] = self.consts[idx as usize],
                Inst::Add { dst, a, b } => regs[dst as usize] = regs[a as usize] + regs[b as usize],
                Inst::Sub { dst, a, b } => regs[dst as usize] = regs[a as usize] - regs[b as usize],
                Inst::Mul { dst, a, b } => regs[dst as usize] = regs[a as usize] * regs[b as usize],
                Inst::Min { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].min(regs[b as usize])
                }
                Inst::Max { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].max(regs[b as usize])
                }
                Inst::Atan2 { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].atan2(regs[b as usize])
                }
                Inst::PowF { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].powf(regs[b as usize])
                }
                Inst::AddConst { dst, a, c } => {
                    regs[dst as usize] = regs[a as usize] + self.consts[c as usize]
                }
                Inst::MulConst { dst, a, c } => {
                    regs[dst as usize] = regs[a as usize] * self.consts[c as usize]
                }
                Inst::PowConst { dst, a, c } => {
                    regs[dst as usize] = regs[a as usize].powf(self.consts[c as usize])
                }
                Inst::Neg { dst, a } => regs[dst as usize] = -regs[a as usize],
                Inst::Recip { dst, a } => regs[dst as usize] = 1.0 / regs[a as usize],
                Inst::Square { dst, a } => {
                    let v = regs[a as usize];
                    regs[dst as usize] = v * v;
                }
                Inst::Sqrt { dst, a } => regs[dst as usize] = regs[a as usize].sqrt(),
                Inst::Sin { dst, a } => regs[dst as usize] = regs[a as usize].sin(),
                Inst::Cos { dst, a } => regs[dst as usize] = regs[a as usize].cos(),
                Inst::Tan { dst, a } => regs[dst as usize] = regs[a as usize].tan(),
                Inst::Exp { dst, a } => regs[dst as usize] = regs[a as usize].exp(),
                Inst::Log { dst, a } => regs[dst as usize] = regs[a as usize].ln(),
                Inst::Abs { dst, a } => regs[dst as usize] = regs[a as usize].abs(),
                Inst::Sinh { dst, a } => regs[dst as usize] = regs[a as usize].sinh(),
                Inst::Cosh { dst, a } => regs[dst as usize] = regs[a as usize].cosh(),
                Inst::Tanh { dst, a } => regs[dst as usize] = regs[a as usize].tanh(),
                Inst::Asin { dst, a } => regs[dst as usize] = regs[a as usize].asin(),
                Inst::Acos { dst, a } => regs[dst as usize] = regs[a as usize].acos(),
                Inst::Atan { dst, a } => regs[dst as usize] = regs[a as usize].atan(),
                Inst::Sign { dst, a } => {
                    let v = regs[a as usize];
                    regs[dst as usize] = if v == 0.0 { 0.0 } else { v.signum() };
                }
            }
        }
        regs[self.out_reg as usize]
    }

    #[inline(never)]
    fn eval_tile(&self, inputs: &[&[f64]], offset: usize, regs: &mut [[f64; VM_TILE]]) {
        for &inst in &self.code {
            match inst {
                Inst::LoadVar { dst, var } => {
                    let src = &inputs[var as usize][offset..offset + VM_TILE];
                    regs[dst as usize].copy_from_slice(src);
                }
                Inst::LoadConst { dst, idx } => {
                    regs[dst as usize].fill(self.consts[idx as usize]);
                }
                Inst::Add { dst, a, b } => {
                    if a == b {
                        let [d, x] = regs
                            .get_disjoint_mut([dst as usize, a as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i] + x[i];
                        }
                    } else {
                        let [d, x, y] = regs
                            .get_disjoint_mut([dst as usize, a as usize, b as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i] + y[i];
                        }
                    }
                }
                Inst::Sub { dst, a, b } => {
                    if a == b {
                        regs[dst as usize].fill(0.0);
                    } else {
                        let [d, x, y] = regs
                            .get_disjoint_mut([dst as usize, a as usize, b as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i] - y[i];
                        }
                    }
                }
                Inst::Mul { dst, a, b } => {
                    if a == b {
                        let [d, x] = regs
                            .get_disjoint_mut([dst as usize, a as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i] * x[i];
                        }
                    } else {
                        let [d, x, y] = regs
                            .get_disjoint_mut([dst as usize, a as usize, b as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i] * y[i];
                        }
                    }
                }
                Inst::Min { dst, a, b } => {
                    if a == b {
                        let [d, x] = regs
                            .get_disjoint_mut([dst as usize, a as usize])
                            .expect("dst != src");
                        d.copy_from_slice(x);
                    } else {
                        let [d, x, y] = regs
                            .get_disjoint_mut([dst as usize, a as usize, b as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i].min(y[i]);
                        }
                    }
                }
                Inst::Max { dst, a, b } => {
                    if a == b {
                        let [d, x] = regs
                            .get_disjoint_mut([dst as usize, a as usize])
                            .expect("dst != src");
                        d.copy_from_slice(x);
                    } else {
                        let [d, x, y] = regs
                            .get_disjoint_mut([dst as usize, a as usize, b as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i].max(y[i]);
                        }
                    }
                }
                Inst::Atan2 { dst, a, b } => {
                    if a == b {
                        let [d, x] = regs
                            .get_disjoint_mut([dst as usize, a as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i].atan2(x[i]);
                        }
                    } else {
                        let [d, x, y] = regs
                            .get_disjoint_mut([dst as usize, a as usize, b as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i].atan2(y[i]);
                        }
                    }
                }
                Inst::PowF { dst, a, b } => {
                    if a == b {
                        let [d, x] = regs
                            .get_disjoint_mut([dst as usize, a as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i].powf(x[i]);
                        }
                    } else {
                        let [d, x, y] = regs
                            .get_disjoint_mut([dst as usize, a as usize, b as usize])
                            .expect("dst != src");
                        for i in 0..VM_TILE {
                            d[i] = x[i].powf(y[i]);
                        }
                    }
                }
                Inst::AddConst { dst, a, c } => {
                    let cv = self.consts[c as usize];
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i] + cv;
                    }
                }
                Inst::MulConst { dst, a, c } => {
                    let cv = self.consts[c as usize];
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i] * cv;
                    }
                }
                Inst::PowConst { dst, a, c } => {
                    let cv = self.consts[c as usize];
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].powf(cv);
                    }
                }
                Inst::Neg { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = -x[i];
                    }
                }
                Inst::Recip { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = 1.0 / x[i];
                    }
                }
                Inst::Square { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i] * x[i];
                    }
                }
                Inst::Sqrt { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].sqrt();
                    }
                }
                Inst::Sin { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].sin();
                    }
                }
                Inst::Cos { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].cos();
                    }
                }
                Inst::Tan { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].tan();
                    }
                }
                Inst::Exp { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].exp();
                    }
                }
                Inst::Log { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].ln();
                    }
                }
                Inst::Abs { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].abs();
                    }
                }
                Inst::Sinh { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].sinh();
                    }
                }
                Inst::Cosh { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].cosh();
                    }
                }
                Inst::Tanh { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].tanh();
                    }
                }
                Inst::Asin { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].asin();
                    }
                }
                Inst::Acos { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].acos();
                    }
                }
                Inst::Atan { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        d[i] = x[i].atan();
                    }
                }
                Inst::Sign { dst, a } => {
                    let [d, x] = regs
                        .get_disjoint_mut([dst as usize, a as usize])
                        .expect("dst != src");
                    for i in 0..VM_TILE {
                        let v = x[i];
                        d[i] = if v == 0.0 { 0.0 } else { v.signum() };
                    }
                }
            }
        }
    }

    /// Evaluates the compiled program over equal-length contiguous `f64` arrays.
    ///
    /// Uses L1-tiled chunks (`VM_TILE = 64`). When `parallel` is `true` and
    /// `out.len() >= 4096`, distributes chunks across `rayon` worker threads.
    pub fn eval_batch(
        &self,
        inputs: &[&[f64]],
        out: &mut [f64],
        parallel: bool,
    ) -> Result<(), ArenaError> {
        if inputs.len() != self.num_vars {
            return Err(ArenaError::InvalidArgument(format!(
                "expected {} input arrays, got {}",
                self.num_vars,
                inputs.len()
            )));
        }
        let n = out.len();
        for (i, inp) in inputs.iter().enumerate() {
            if inp.len() != n {
                return Err(ArenaError::InvalidArgument(format!(
                    "input array {i} length {} does not match output length {n}",
                    inp.len()
                )));
            }
        }
        if n == 0 {
            return Ok(());
        }

        let full = (n / VM_TILE) * VM_TILE;
        if parallel && full >= PARALLEL_THRESHOLD {
            out[..full]
                .par_chunks_mut(PAR_CHUNK_POINTS)
                .enumerate()
                .for_each_init(
                    || vec![[0.0f64; VM_TILE]; self.num_regs],
                    |regs, (chunk_idx, chunk)| {
                        let base = chunk_idx * PAR_CHUNK_POINTS;
                        let mut local = 0usize;
                        while local < chunk.len() {
                            self.eval_tile(inputs, base + local, regs);
                            chunk[local..local + VM_TILE]
                                .copy_from_slice(&regs[self.out_reg as usize]);
                            local += VM_TILE;
                        }
                    },
                );
        } else if full > 0 {
            let mut regs = vec![[0.0f64; VM_TILE]; self.num_regs];
            let mut offset = 0usize;
            while offset < full {
                self.eval_tile(inputs, offset, &mut regs);
                out[offset..offset + VM_TILE].copy_from_slice(&regs[self.out_reg as usize]);
                offset += VM_TILE;
            }
        }

        if full < n {
            let mut scalar_regs = vec![0.0f64; self.num_regs];
            let mut pt = vec![0.0f64; self.num_vars];
            for idx in full..n {
                for (vi, inp) in inputs.iter().enumerate() {
                    pt[vi] = inp[idx];
                }
                out[idx] = self.eval_scalar_with_buf(&pt, &mut scalar_regs);
            }
        }
        Ok(())
    }
}

struct IrBuilder {
    ir: Vec<VInst>,
    consts: Vec<f64>,
    const_map: FxHashMap<u64, u16>,
}

impl IrBuilder {
    fn new() -> Self {
        Self {
            ir: Vec::new(),
            consts: Vec::new(),
            const_map: FxHashMap::default(),
        }
    }

    fn emit(&mut self, inst: VInst) -> u32 {
        let v = u32::try_from(self.ir.len()).expect("VM IR overflow");
        self.ir.push(inst);
        v
    }

    fn intern_const(&mut self, val: f64) -> Result<u16, ArenaError> {
        let norm = if val == 0.0 { 0.0f64 } else { val };
        let bits = norm.to_bits();
        if let Some(&idx) = self.const_map.get(&bits) {
            return Ok(idx);
        }
        let idx = u16::try_from(self.consts.len())
            .map_err(|_| ArenaError::InvalidArgument("too many VM constants (>65535)".into()))?;
        self.consts.push(norm);
        self.const_map.insert(bits, idx);
        Ok(idx)
    }

    fn lower_pow(
        &mut self,
        arena: &Arena,
        base_v: u32,
        exp_id: ExprId,
        exp_v: Option<u32>,
    ) -> Result<u32, ArenaError> {
        if let Some(k) = num::as_i64(arena, exp_id)
            && k.unsigned_abs() <= 64
        {
            return match k {
                0 => {
                    let c = self.intern_const(1.0)?;
                    Ok(self.emit(VInst::LoadConst(c)))
                }
                1 => Ok(base_v),
                -1 => Ok(self.emit(VInst::Recip(base_v))),
                2 => Ok(self.emit(VInst::Square(base_v))),
                -2 => {
                    let sq = self.emit(VInst::Square(base_v));
                    Ok(self.emit(VInst::Recip(sq)))
                }
                _ => {
                    let mut n = k.unsigned_abs();
                    let mut acc: Option<u32> = None;
                    let mut cur = base_v;
                    while n > 0 {
                        if (n & 1) == 1 {
                            acc = Some(match acc {
                                None => cur,
                                Some(prev) => self.emit(VInst::Mul(prev, cur)),
                            });
                        }
                        n >>= 1;
                        if n > 0 {
                            cur = self.emit(VInst::Square(cur));
                        }
                    }
                    let pos = acc.unwrap();
                    if k < 0 {
                        Ok(self.emit(VInst::Recip(pos)))
                    } else {
                        Ok(pos)
                    }
                }
            };
        }

        if let Some((p, q)) = num::as_small_rat(arena, exp_id) {
            if p == 1 && q == 2 {
                return Ok(self.emit(VInst::Sqrt(base_v)));
            }
            if p == -1 && q == 2 {
                let s = self.emit(VInst::Sqrt(base_v));
                return Ok(self.emit(VInst::Recip(s)));
            }
        }

        if let Some(val) = eval_numeric_const(arena, exp_id) {
            let c = self.intern_const(val)?;
            return Ok(self.emit(VInst::PowConst(base_v, c)));
        }

        let ev = exp_v.expect("non-const exponent must be lowered");
        Ok(self.emit(VInst::PowF(base_v, ev)))
    }
}

fn eval_numeric_const(arena: &Arena, id: ExprId) -> Option<f64> {
    match *arena.node(id) {
        ExprNode::Int(v) => Some(v as f64),
        ExprNode::Rat { num: n, den: d } => Some((n as f64) / (d.get() as f64)),
        ExprNode::BigInt(bid) => {
            let s = arena.big_int(bid).to_string();
            s.parse::<f64>().ok()
        }
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid);
            let n = r.numerator().to_string().parse::<f64>().ok()?;
            let d = r.denominator().to_string().parse::<f64>().ok()?;
            Some(n / d)
        }
        ExprNode::Float64(bits) => Some(f64::from_bits(bits)),
        ExprNode::Const(MathConst::Pi) => Some(std::f64::consts::PI),
        ExprNode::Const(MathConst::E) => Some(std::f64::consts::E),
        ExprNode::Const(MathConst::Inf) => Some(f64::INFINITY),
        ExprNode::Const(MathConst::NegInf) => Some(f64::NEG_INFINITY),
        ExprNode::Const(MathConst::NaN) => Some(f64::NAN),
        _ => None,
    }
}

impl Arena {
    /// Compiles a real-valued hash-consed DAG rooted at `root` into an L1-tiled bytecode
    /// program over `vars`, applying liveness-based register reuse.
    pub fn compile(&self, root: ExprId, vars: &[ExprId]) -> Result<CompiledExpr, ArenaError> {
        let mut var_map: FxHashMap<ExprId, u16> = FxHashMap::default();
        for (i, &v) in vars.iter().enumerate() {
            if !matches!(self.node(v), ExprNode::Symbol(_)) {
                return Err(ArenaError::InvalidArgument(
                    "compile variables must be Symbol nodes".into(),
                ));
            }
            let idx = u16::try_from(i)
                .map_err(|_| ArenaError::InvalidArgument("too many variables (>65535)".into()))?;
            if var_map.insert(v, idx).is_some() {
                return Err(ArenaError::InvalidArgument(
                    "duplicate variable in compile()".into(),
                ));
            }
        }

        // Pass 1: Iterative post-order lowering into SSA virtual IR preserving DAG sharing.
        let mut builder = IrBuilder::new();
        let mut memo: FxHashMap<ExprId, u32> = FxHashMap::default();
        let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];

        while let Some((id, visited)) = stack.pop() {
            if memo.contains_key(&id) {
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
                        stack.push((id, true));
                    }
                    ExprNode::Pow { base, exp } => {
                        stack.push((id, true));
                        if eval_numeric_const(self, exp).is_none() {
                            stack.push((exp, false));
                        }
                        stack.push((base, false));
                    }
                    ExprNode::UnaryFn { arg, .. } => {
                        stack.push((id, true));
                        stack.push((arg, false));
                    }
                    ExprNode::NaryFn { op, args } => match op {
                        NaryOp::Atan2 | NaryOp::Min | NaryOp::Max => {
                            stack.push((id, true));
                            for &a in self.expr_args(args).iter().rev() {
                                stack.push((a, false));
                            }
                        }
                        NaryOp::Derivative
                        | NaryOp::Order
                        | NaryOp::AccumBounds
                        | NaryOp::RootOf
                        | NaryOp::Integral
                        | NaryOp::Subs
                        | NaryOp::User(_) => {
                            return Err(ArenaError::InvalidArgument(
                                "cannot compile unevaluated Derivative, Order, AccumBounds, RootOf, Integral, or user function".into(),
                            ));
                        }
                    },
                    ExprNode::Add { coeff, terms } => {
                        stack.push((id, true));
                        for t in self.add_terms(terms).iter().rev() {
                            stack.push((t.term, false));
                        }
                        let _ = coeff;
                    }
                    ExprNode::Mul {
                        coeff,
                        comm,
                        noncomm,
                    } => {
                        if !noncomm.is_empty() {
                            return Err(ArenaError::InvalidArgument(
                                "cannot compile non-commutative product into f64 VM".into(),
                            ));
                        }
                        stack.push((id, true));
                        for p in self.pow_terms(comm).iter().rev() {
                            if eval_numeric_const(self, p.exp).is_none() {
                                stack.push((p.exp, false));
                            }
                            stack.push((p.base, false));
                        }
                        let _ = coeff;
                    }
                }
                continue;
            }

            let vreg = if let Some(&var_idx) = var_map.get(&id) {
                builder.emit(VInst::LoadVar(var_idx))
            } else if let Some(cval) = eval_numeric_const(self, id) {
                let ci = builder.intern_const(cval)?;
                builder.emit(VInst::LoadConst(ci))
            } else {
                match *self.node(id) {
                    ExprNode::Symbol(_) => {
                        return Err(ArenaError::InvalidArgument(format!(
                            "unbound symbol '{}' in compile()",
                            self.display_expr(id)
                        )));
                    }
                    ExprNode::Const(MathConst::I) => {
                        return Err(ArenaError::InvalidArgument(
                            "cannot compile imaginary unit I into real f64 VM".into(),
                        ));
                    }
                    ExprNode::Const(MathConst::Zoo) => {
                        return Err(ArenaError::InvalidArgument(
                            "cannot compile complex infinity zoo into real f64 VM".into(),
                        ));
                    }
                    ExprNode::Pow { base, exp } => {
                        let bv = memo[&base];
                        let ev = if eval_numeric_const(self, exp).is_none() {
                            Some(memo[&exp])
                        } else {
                            None
                        };
                        builder.lower_pow(self, bv, exp, ev)?
                    }
                    ExprNode::UnaryFn { op, arg } => {
                        let av = memo[&arg];
                        let inst = match op {
                            UnaryOp::Sin => VInst::Sin(av),
                            UnaryOp::Cos => VInst::Cos(av),
                            UnaryOp::Tan => VInst::Tan(av),
                            UnaryOp::Exp => VInst::Exp(av),
                            UnaryOp::Log => VInst::Log(av),
                            UnaryOp::Abs => VInst::Abs(av),
                            UnaryOp::Sinh => VInst::Sinh(av),
                            UnaryOp::Cosh => VInst::Cosh(av),
                            UnaryOp::Tanh => VInst::Tanh(av),
                            UnaryOp::Asin => VInst::Asin(av),
                            UnaryOp::Acos => VInst::Acos(av),
                            UnaryOp::Atan => VInst::Atan(av),
                            UnaryOp::Sign => VInst::Sign(av),
                        };
                        builder.emit(inst)
                    }
                    ExprNode::NaryFn { op, args } => {
                        let slice = self.expr_args(args);
                        match op {
                            NaryOp::Atan2 => {
                                builder.emit(VInst::Atan2(memo[&slice[0]], memo[&slice[1]]))
                            }
                            NaryOp::Min => {
                                let mut acc = memo[&slice[0]];
                                for &a in &slice[1..] {
                                    acc = builder.emit(VInst::Min(acc, memo[&a]));
                                }
                                acc
                            }
                            NaryOp::Max => {
                                let mut acc = memo[&slice[0]];
                                for &a in &slice[1..] {
                                    acc = builder.emit(VInst::Max(acc, memo[&a]));
                                }
                                acc
                            }
                            NaryOp::Derivative
                            | NaryOp::Order
                            | NaryOp::AccumBounds
                            | NaryOp::RootOf
                            | NaryOp::Integral
                            | NaryOp::Subs
                            | NaryOp::User(_) => unreachable!(),
                        }
                    }
                    ExprNode::Add { coeff, terms } => {
                        let cval = eval_numeric_const(self, coeff).unwrap_or(0.0);
                        let mut acc: Option<u32> = None;
                        for t in self.add_terms(terms) {
                            let tv = memo[&t.term];
                            let tc = eval_numeric_const(self, t.coeff).ok_or_else(|| {
                                ArenaError::InvalidArgument("non-real coefficient in Add".into())
                            })?;
                            if tc == 1.0 {
                                acc = Some(match acc {
                                    None => tv,
                                    Some(prev) => builder.emit(VInst::Add(prev, tv)),
                                });
                            } else if tc == -1.0 {
                                acc = Some(match acc {
                                    None => builder.emit(VInst::Neg(tv)),
                                    Some(prev) => builder.emit(VInst::Sub(prev, tv)),
                                });
                            } else {
                                let ci = builder.intern_const(tc)?;
                                let scaled = builder.emit(VInst::MulConst(tv, ci));
                                acc = Some(match acc {
                                    None => scaled,
                                    Some(prev) => builder.emit(VInst::Add(prev, scaled)),
                                });
                            }
                        }
                        match acc {
                            None => {
                                let ci = builder.intern_const(cval)?;
                                builder.emit(VInst::LoadConst(ci))
                            }
                            Some(a) if cval == 0.0 => a,
                            Some(a) => {
                                let ci = builder.intern_const(cval)?;
                                builder.emit(VInst::AddConst(a, ci))
                            }
                        }
                    }
                    ExprNode::Mul { coeff, comm, .. } => {
                        let cval = eval_numeric_const(self, coeff).unwrap_or(1.0);
                        let mut acc: Option<u32> = None;
                        for p in self.pow_terms(comm) {
                            let bv = memo[&p.base];
                            let ev = if eval_numeric_const(self, p.exp).is_none() {
                                Some(memo[&p.exp])
                            } else {
                                None
                            };
                            let fv = builder.lower_pow(self, bv, p.exp, ev)?;
                            acc = Some(match acc {
                                None => fv,
                                Some(prev) => builder.emit(VInst::Mul(prev, fv)),
                            });
                        }
                        match acc {
                            None => {
                                let ci = builder.intern_const(cval)?;
                                builder.emit(VInst::LoadConst(ci))
                            }
                            Some(a) if cval == 1.0 => a,
                            Some(a) if cval == -1.0 => builder.emit(VInst::Neg(a)),
                            Some(a) => {
                                let ci = builder.intern_const(cval)?;
                                builder.emit(VInst::MulConst(a, ci))
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            };
            memo.insert(id, vreg);
        }

        let out_vreg = memo[&root];
        let nir = builder.ir.len();

        // Pass 2: Liveness-based physical register allocation & reuse.
        let mut last_use = vec![0usize; nir];
        for (i, inst) in builder.ir.iter().enumerate() {
            for src in inst.inputs().into_iter().flatten() {
                last_use[src as usize] = i;
            }
        }
        last_use[out_vreg as usize] = nir;

        let mut phys = vec![0u16; nir];
        let mut free_regs: Vec<u16> = Vec::new();
        let mut next_reg: u16 = 0;
        let mut code = Vec::with_capacity(nir);

        for (i, inst) in builder.ir.into_iter().enumerate() {
            // Allocate dst BEFORE freeing dead inputs so `dst != any src` always holds!
            let dst = if let Some(r) = free_regs.pop() {
                r
            } else {
                let r = next_reg;
                next_reg = next_reg
                    .checked_add(1)
                    .ok_or_else(|| ArenaError::InvalidArgument("VM register limit exceeded".into()))?;
                r
            };
            phys[i] = dst;
            code.push(inst.materialize(dst, &phys));

            let [in0, in1] = inst.inputs();
            if let Some(a) = in0
                && last_use[a as usize] == i
            {
                free_regs.push(phys[a as usize]);
            }
            if let Some(b) = in1
                && in1 != in0
                && last_use[b as usize] == i
            {
                free_regs.push(phys[b as usize]);
            }
        }

        Ok(CompiledExpr {
            num_vars: vars.len(),
            num_regs: (next_reg as usize).max(1),
            out_reg: phys[out_vreg as usize],
            consts: builder.consts,
            code,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assumptions::AssumptionBits;
    use crate::parser;

    #[test]
    fn compiled_dag_reuses_registers_and_matches_scalar() {
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let y = arena
            .intern_symbol("y", AssumptionBits::default_symbol())
            .unwrap();

        // Build a 200+ op bounded DAG: f_0 = x + 0.1*y, f_k = sin(f_{k-1}) + 0.1*f_{k-1}**2
        let pt1 = arena.intern_float64(0.1).unwrap();
        let pt1y = arena.mul(pt1, y).unwrap();
        let mut f = arena.add(x, pt1y).unwrap();
        let two = arena.intern_int(2).unwrap();
        for _ in 0..70 {
            let s = arena.unary_fn(UnaryOp::Sin, f).unwrap();
            let sq = arena.pow(f, two).unwrap();
            let term = arena.mul(pt1, sq).unwrap();
            f = arena.add(s, term).unwrap();
        }

        let compiled = arena.compile(f, &[x, y]).unwrap();
        assert!(
            compiled.num_regs() <= 16,
            "expected <= 16 live tile regs, got {}",
            compiled.num_regs()
        );
        // Zero PowF/PowConst for exact integer power 2!
        assert!(
            compiled
                .code
                .iter()
                .all(|inst| !matches!(inst, Inst::PowF { .. } | Inst::PowConst { .. }))
        );

        for n in [0usize, 1, 63, 64, 65, 5000] {
            let xs: Vec<f64> = (0..n).map(|i| -0.2 + 0.00005 * i as f64).collect();
            let ys: Vec<f64> = (0..n).map(|i| 0.3 - 0.00003 * i as f64).collect();
            let mut out_1t = vec![0.0; n];
            let mut out_par = vec![0.0; n];
            compiled.eval_batch(&[&xs, &ys], &mut out_1t, false).unwrap();
            compiled.eval_batch(&[&xs, &ys], &mut out_par, true).unwrap();
            for i in 0..n {
                let s = compiled.eval_scalar(&[xs[i], ys[i]]).unwrap();
                assert!((out_1t[i] - s).abs() <= 1e-13);
                assert!((out_par[i] - s).abs() <= 1e-13);
            }
        }
    }

    #[test]
    fn compiled_int_pow_and_sqrt_lowering_and_same_arg_ops() {
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let e = parser::parse_expr(&mut arena, "x**7 + x**(-3) + sqrt(x) + atan2(x, x) + x**x").unwrap();
        let c = arena.compile(e, &[x]).unwrap();
        let has_sqrt = c.code.iter().any(|i| matches!(i, Inst::Sqrt { .. }));
        let has_recip = c.code.iter().any(|i| matches!(i, Inst::Recip { .. }));
        assert!(has_sqrt);
        assert!(has_recip);

        let xs: Vec<f64> = (0..130).map(|i| 0.5 + 0.01 * i as f64).collect();
        let mut out = vec![0.0; xs.len()];
        c.eval_batch(&[&xs], &mut out, false).unwrap();
        for (i, &xv) in xs.iter().enumerate() {
            let ref_v = xv.powi(7) + xv.powi(-3) + xv.sqrt() + xv.atan2(xv) + xv.powf(xv);
            assert!((out[i] - ref_v).abs() <= 1e-11 * ref_v.abs().max(1.0));
        }
    }
}