use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use rsym_core::{Arena, AssumptionBits, UnaryOp, parser};

fn bench_parse_large(c: &mut Criterion) {
    // Build canonical string for (x+y+z+1)^12 (455 terms) purely inside Rust.
    let mut a0 = Arena::new();
    let x = a0.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();
    let y = a0.intern_symbol("y", AssumptionBits::default_symbol()).unwrap();
    let z = a0.intern_symbol("z", AssumptionBits::default_symbol()).unwrap();
    let one = a0.intern_int(1).unwrap();
    let mut poly_str = String::new();
    let mut first = true;
    for i in 0..=15 {
        for j in 0..=(15 - i) {
            for k in 0..=(15 - i - j) {
                if !first {
                    poly_str.push_str(" + ");
                }
                first = false;
                poly_str.push_str(&format!("{}", (i + j + k + 1) * 3));
                if i > 0 {
                    poly_str.push_str(&format!("*x**{i}"));
                }
                if j > 0 {
                    poly_str.push_str(&format!("*y**{j}"));
                }
                if k > 0 {
                    poly_str.push_str(&format!("*z**{k}"));
                }
            }
        }
    }
    let _ = (x, y, z, one);

    c.bench_function("parse_poly_816_terms", |b| {
        b.iter(|| {
            let mut arena = Arena::new();
            let id = parser::parse_expr(&mut arena, black_box(&poly_str)).unwrap();
            black_box(id)
        })
    });
}

fn bench_diff_dag(c: &mut Criterion) {
    for n in [50usize, 200usize] {
        c.bench_function(&format!("diff_dag_n{n}"), |b| {
            b.iter(|| {
                let mut arena = Arena::new();
                let x = arena
                    .intern_symbol("x", AssumptionBits::default_symbol())
                    .unwrap();
                let two = arena.intern_int(2).unwrap();
                let mut f = x;
                for _ in 0..n {
                    let s = arena.unary_fn(UnaryOp::Sin, f).unwrap();
                    let sq = arena.pow(f, two).unwrap();
                    f = arena.add(s, sq).unwrap();
                }
                black_box(arena.diff(f, x).unwrap())
            })
        });
    }
}

fn bench_vm_batch_1m(c: &mut Criterion) {
    let mut arena = Arena::new();
    let x = arena
        .intern_symbol("x", AssumptionBits::default_symbol())
        .unwrap();
    let y = arena
        .intern_symbol("y", AssumptionBits::default_symbol())
        .unwrap();
    let pt1 = arena.intern_float64(0.1).unwrap();
    let pt1y = arena.mul(pt1, y).unwrap();
    let mut f = arena.add(x, pt1y).unwrap();
    let two = arena.intern_int(2).unwrap();
    for _ in 0..67 {
        let s = arena.unary_fn(UnaryOp::Sin, f).unwrap();
        let sq = arena.pow(f, two).unwrap();
        let term = arena.mul(pt1, sq).unwrap();
        f = arena.add(s, term).unwrap();
    }
    let compiled = arena.compile(f, &[x, y]).unwrap();
    let n = 1_000_000usize;
    let xs: Vec<f64> = (0..n).map(|i| -0.2 + 0.4 * (i as f64 / n as f64)).collect();
    let ys: Vec<f64> = (0..n).map(|i| 0.3 - 0.5 * (i as f64 / n as f64)).collect();
    let mut out = vec![0.0f64; n];

    c.bench_function("vm_eval_batch_1m_1t", |b| {
        b.iter(|| {
            compiled
                .eval_batch(&[&xs, &ys], &mut out, false)
                .unwrap();
            black_box(out[0])
        })
    });
    c.bench_function("vm_eval_batch_1m_rayon", |b| {
        b.iter(|| {
            compiled
                .eval_batch(&[&xs, &ys], &mut out, true)
                .unwrap();
            black_box(out[0])
        })
    });
}

fn bench_arena_gc(c: &mut Criterion) {
    c.bench_function("arena_gc_compact_dead_dag", |b| {
        b.iter_batched(
            || {
                let mut arena = Arena::new();
                let x = arena
                    .intern_symbol("x", AssumptionBits::default_symbol())
                    .unwrap();
                let y = arena
                    .intern_symbol("y", AssumptionBits::default_symbol())
                    .unwrap();
                let live = arena.add(x, y).unwrap();
                for k in 0..2000_i64 {
                    let c = arena.intern_int(k + 100).unwrap();
                    let t = arena.mul(c, x).unwrap();
                    let _ = arena.add(t, y).unwrap();
                }
                (arena, vec![Some(live)])
            },
            |(mut arena, mut roots)| black_box(arena.gc(&mut roots)),
            criterion::BatchSize::SmallInput,
        )
    });
}

criterion_group!(
    benches,
    bench_parse_large,
    bench_diff_dag,
    bench_vm_batch_1m,
    bench_arena_gc
);
criterion_main!(benches);
