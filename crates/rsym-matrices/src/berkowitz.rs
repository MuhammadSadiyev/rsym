//! Division-free Berkowitz characteristic polynomial algorithm over any `ExactRing`.

use crate::ring::ExactRing;

/// Computes `det(λI - A) = c_0 λ^n + c_1 λ^{n-1} + ... + c_n` with `c_0 = 1`.
/// Uses strictly zero divisions (safe over any commutative ring, including `PolyZZ`).
pub fn berkowitz_charpoly<R: ExactRing>(data: &[R], n: usize, proto: &R) -> Vec<R> {
    let one = proto.one();
    let zero = proto.zero();
    if n == 0 {
        return vec![one];
    }
    if n == 1 {
        return vec![one, data[0].neg()];
    }

    // Initialize with 1x1 bottom-right submatrix [a_{n-1, n-1}].
    let mut v = vec![one.clone(), data[(n - 1) * n + (n - 1)].neg()];

    for k in (0..=(n - 2)).rev() {
        let m = n - 1 - k; // size of trailing submatrix M_k
        let a_kk = data[k * n + k].clone();

        // Extract row vector R_k = A[k, k+1..n] (len m) and column vector C_k = A[k+1..n, k] (len m).
        let r_k: Vec<R> = ((k + 1)..n).map(|j| data[k * n + j].clone()).collect();
        let mut w: Vec<R> = ((k + 1)..n).map(|i| data[i * n + k].clone()).collect();

        // First column of Toeplitz matrix T_k: [1, -a_kk, -(R_k * w), -(R_k * M_k * w), ...]
        let mut t = Vec::with_capacity(m + 2);
        t.push(one.clone());
        t.push(a_kk.neg());

        for step in 0..m {
            // dot = R_k * w
            let mut dot = zero.clone();
            for j in 0..m {
                if !r_k[j].is_zero() && !w[j].is_zero() {
                    dot = dot.add(&r_k[j].mul(&w[j]));
                }
            }
            t.push(dot.neg());

            // Advance w <- M_k * w if another entry is needed.
            if step + 1 < m {
                let mut next_w = Vec::with_capacity(m);
                for i in 0..m {
                    let row_idx = k + 1 + i;
                    let mut acc = zero.clone();
                    for j in 0..m {
                        let aij = &data[row_idx * n + (k + 1 + j)];
                        if !aij.is_zero() && !w[j].is_zero() {
                            acc = acc.add(&aij.mul(&w[j]));
                        }
                    }
                    next_w.push(acc);
                }
                w = next_w;
            }
        }

        // Toeplitz multiply: v_new[i] = sum_{j=0}^{min(i, len(v)-1)} t[i - j] * v[j].
        let new_len = v.len() + 1;
        let mut v_new = vec![zero.clone(); new_len];
        for (i, slot) in v_new.iter_mut().enumerate() {
            let max_j = i.min(v.len() - 1);
            let mut acc = zero.clone();
            for (j, vj) in v.iter().enumerate().take(max_j + 1) {
                let ti = &t[i - j];
                if !ti.is_zero() && !vj.is_zero() {
                    acc = acc.add(&ti.mul(vj));
                }
            }
            *slot = acc;
        }
        v = v_new;
    }

    v
}
