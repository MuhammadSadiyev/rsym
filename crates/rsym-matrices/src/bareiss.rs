//! Fraction-free Bareiss determinant, rank, and Bareiss–Jordan elimination over `ExactRing`.

use crate::ring::ExactRing;

/// Computes exact determinant of an `n × n` matrix over an integral domain `R`.
pub fn bareiss_det<R: ExactRing>(data: &[R], n: usize, proto: &R) -> R {
    match n {
        0 => proto.one(),
        1 => data[0].clone(),
        2 => data[0].mul(&data[3]).sub(&data[1].mul(&data[2])),
        3 => {
            let a00 = &data[0];
            let a01 = &data[1];
            let a02 = &data[2];
            let m0 = data[4].mul(&data[8]).sub(&data[5].mul(&data[7]));
            let m1 = data[3].mul(&data[8]).sub(&data[5].mul(&data[6]));
            let m2 = data[3].mul(&data[7]).sub(&data[4].mul(&data[6]));
            a00.mul(&m0).sub(&a01.mul(&m1)).add(&a02.mul(&m2))
        }
        _ => {
            let mut a = data.to_vec();
            let mut sign_neg = false;
            let mut prev_piv = proto.one();

            for k in 0..n {
                // Choose non-zero pivot minimizing `(len, total_deg)` to avoid swell.
                let mut best: Option<(usize, (usize, u32))> = None;
                for i in k..n {
                    let elem = &a[i * n + k];
                    if !elem.is_zero() {
                        let cost = elem.pivot_cost();
                        if best.is_none_or(|(_, bc)| cost < bc) {
                            best = Some((i, cost));
                        }
                    }
                }
                let Some((piv_row, _)) = best else {
                    return proto.zero();
                };
                if piv_row != k {
                    for j in k..n {
                        a.swap(k * n + j, piv_row * n + j);
                    }
                    sign_neg = !sign_neg;
                }

                let piv = a[k * n + k].clone();
                let is_first = k == 0 || prev_piv.is_one();

                for i in (k + 1)..n {
                    let aik = a[i * n + k].clone();
                    a[i * n + k] = proto.zero();
                    if aik.is_zero() {
                        if !is_first {
                            for j in (k + 1)..n {
                                if a[i * n + j].is_zero() {
                                    continue;
                                }
                                let num = piv.mul(&a[i * n + j]);
                                a[i * n + j] = num.div_exact(&prev_piv);
                            }
                        } else {
                            for j in (k + 1)..n {
                                if a[i * n + j].is_zero() {
                                    continue;
                                }
                                a[i * n + j] = piv.mul(&a[i * n + j]);
                            }
                        }
                    } else {
                        for j in (k + 1)..n {
                            let akj = &a[k * n + j];
                            let aij = &a[i * n + j];
                            let num = match (aij.is_zero(), akj.is_zero()) {
                                (true, true) => continue,
                                (true, false) => aik.mul(akj).neg(),
                                (false, true) => piv.mul(aij),
                                (false, false) => piv.mul(aij).sub(&aik.mul(akj)),
                            };
                            a[i * n + j] = if is_first {
                                num
                            } else {
                                num.div_exact(&prev_piv)
                            };
                        }
                    }
                }
                prev_piv = piv;
            }

            let d = a[(n - 1) * n + (n - 1)].clone();
            if sign_neg { d.neg() } else { d }
        }
    }
}

/// Computes exact matrix rank over the fraction field of `R` via forward-only Bareiss.
pub fn bareiss_rank<R: ExactRing>(data: &[R], rows: usize, cols: usize, proto: &R) -> usize {
    if rows == 0 || cols == 0 {
        return 0;
    }
    let mut a = data.to_vec();
    let mut prev_piv = proto.one();
    let mut row = 0usize;

    for col in 0..cols {
        if row >= rows {
            break;
        }
        let mut best: Option<(usize, (usize, u32))> = None;
        for i in row..rows {
            let elem = &a[i * cols + col];
            if !elem.is_zero() {
                let cost = elem.pivot_cost();
                if best.is_none_or(|(_, bc)| cost < bc) {
                    best = Some((i, cost));
                }
            }
        }
        let Some((piv_row, _)) = best else {
            continue;
        };
        if piv_row != row {
            for j in col..cols {
                a.swap(row * cols + j, piv_row * cols + j);
            }
        }
        let piv = a[row * cols + col].clone();
        let unit_prev = prev_piv.is_one();

        for i in (row + 1)..rows {
            let aik = a[i * cols + col].clone();
            a[i * cols + col] = proto.zero();
            if aik.is_zero() {
                for j in (col + 1)..cols {
                    if a[i * cols + j].is_zero() {
                        continue;
                    }
                    let num = piv.mul(&a[i * cols + j]);
                    a[i * cols + j] = if unit_prev {
                        num
                    } else {
                        num.div_exact(&prev_piv)
                    };
                }
            } else {
                for j in (col + 1)..cols {
                    let akj = &a[row * cols + j];
                    let aij = &a[i * cols + j];
                    let num = match (aij.is_zero(), akj.is_zero()) {
                        (true, true) => continue,
                        (true, false) => aik.mul(akj).neg(),
                        (false, true) => piv.mul(aij),
                        (false, false) => piv.mul(aij).sub(&aik.mul(akj)),
                    };
                    a[i * cols + j] = if unit_prev {
                        num
                    } else {
                        num.div_exact(&prev_piv)
                    };
                }
            }
        }
        prev_piv = piv;
        row += 1;
    }

    row
}

/// Full fraction-free Bareiss–Jordan elimination over `R`.
///
/// Returns `(reduced, det_piv, pivot_cols)` where for every `r < pivot_cols.len()`:
/// - `reduced[r * cols + pivot_cols[r]] == det_piv`
/// - All other entries in column `pivot_cols[r]` are `0`.
///
/// Pivots are only searched in columns `0..pivot_col_limit` (enabling augmented `[A | I]` / `[A | b]`).
pub fn bareiss_jordan<R: ExactRing>(
    data: &[R],
    rows: usize,
    cols: usize,
    proto: &R,
    pivot_col_limit: usize,
) -> (Vec<R>, R, Vec<usize>) {
    let mut a = data.to_vec();
    let mut prev_piv = proto.one();
    let mut pivots: Vec<usize> = Vec::new();
    let mut is_piv_col = vec![false; cols];
    let mut row = 0usize;
    let limit = pivot_col_limit.min(cols);

    for col in 0..limit {
        if row >= rows {
            break;
        }
        let mut best: Option<(usize, (usize, u32))> = None;
        for i in row..rows {
            let elem = &a[i * cols + col];
            if !elem.is_zero() {
                let cost = elem.pivot_cost();
                if best.is_none_or(|(_, bc)| cost < bc) {
                    best = Some((i, cost));
                }
            }
        }
        let Some((piv_row, _)) = best else {
            continue;
        };
        if piv_row != row {
            for j in 0..cols {
                a.swap(row * cols + j, piv_row * cols + j);
            }
        }

        let piv = a[row * cols + col].clone();
        let unit_prev = prev_piv.is_one();

        for i in 0..rows {
            if i == row {
                continue;
            }
            let aik = a[i * cols + col].clone();
            a[i * cols + col] = proto.zero();
            if aik.is_zero() {
                for j in 0..cols {
                    if j == col || is_piv_col[j] || a[i * cols + j].is_zero() {
                        continue;
                    }
                    let num = piv.mul(&a[i * cols + j]);
                    a[i * cols + j] = if unit_prev {
                        num
                    } else {
                        num.div_exact(&prev_piv)
                    };
                }
            } else {
                for j in 0..cols {
                    if j == col || is_piv_col[j] {
                        continue;
                    }
                    let akj = &a[row * cols + j];
                    let aij = &a[i * cols + j];
                    let num = match (aij.is_zero(), akj.is_zero()) {
                        (true, true) => continue,
                        (true, false) => aik.mul(akj).neg(),
                        (false, true) => piv.mul(aij),
                        (false, false) => piv.mul(aij).sub(&aik.mul(akj)),
                    };
                    a[i * cols + j] = if unit_prev {
                        num
                    } else {
                        num.div_exact(&prev_piv)
                    };
                }
            }
        }

        for (r, &pcol) in pivots.iter().enumerate() {
            a[r * cols + pcol] = piv.clone();
        }
        is_piv_col[col] = true;
        prev_piv = piv;
        pivots.push(col);
        row += 1;
    }

    (a, prev_piv, pivots)
}
