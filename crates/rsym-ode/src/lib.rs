//! Ordinary differential equation (ODE) solver crate (`rsym-ode`, Phase 4C).
//!
//! Strictly acyclic dependencies:
//! `rsym-core`, `rsym-polys`, `rsym-matrices`, `rsym-simplify`, `rsym-solvers`, `rsym-integrate`.
//!
//! Supported ODE classes:
//! - 1st-order: linear, separable, Bernoulli, homogeneous (`y' = F(y/x)`),
//!   exact (`M + N*y' = 0`) + integrating factors `mu(x)` / `mu(y)`.
//! - Higher-order constant-coefficient linear ($n = 1, 2, 3, 4, \dots$):
//!   real, repeated, and complex conjugate roots + undetermined coefficients (with
//!   exact resonance `x^s`) + variation of parameters (Phase 3A Wronskian + Phase 4B `integrate`).
//! - Cauchy–Euler equations ($x = e^t$ reduction).
//! - Initial & boundary value conditions (`ics`) via Phase 4A `linsolve`/`solve`/`nonlinsolve`.
//! - Built-in `doit()` and `checkodesol()`.

pub mod classify;
pub mod doit;
pub mod error;
pub mod first_order;
pub mod ics;
pub mod nth_linear;
pub mod verify;

pub use doit::doit;
pub use error::OdeError;
pub use ics::collect_const_syms;
pub use verify::checkodesol;

use rsym_core::{Arena, ExprId};

/// Solves `ode_expr == 0` for unknown function `func_opt` (auto-detected if `None`)
/// with optional initial/boundary conditions `ics_opt`.
/// Returns `(sol_lhs, sol_rhs)` representing `Eq(sol_lhs, sol_rhs)`.
pub fn dsolve(
    arena: &mut Arena,
    ode_expr: ExprId,
    func_opt: Option<ExprId>,
    ics_opt: Option<&[(ExprId, ExprId)]>,
) -> Result<(ExprId, ExprId), OdeError> {
    let (func, fid, var) = match func_opt {
        Some(f) => classify::unpack_func(arena, f)?,
        None => classify::detect_func(arena, ode_expr)?,
    };
    let (alg_ode, order, deriv_syms) = classify::lower_ode_derivs(arena, ode_expr, func, var)?;
    if order == 0 {
        return Err(OdeError::InvalidArgument(
            "expression contains no derivatives of the unknown function".into(),
        ));
    }

    let (sol_lhs, sol_rhs) = if order == 1 {
        first_order::solve_first_order(arena, alg_ode, func, var, deriv_syms[0], deriv_syms[1])?
    } else {
        nth_linear::solve_nth_linear(arena, alg_ode, func, var, &deriv_syms)?
    };

    if let Some(ics) = ics_opt
        && !ics.is_empty()
    {
        let consts = ics::collect_const_syms(arena, sol_lhs, sol_rhs);
        return ics::apply_ics(arena, sol_lhs, sol_rhs, func, fid, var, &consts, ics);
    }

    Ok((sol_lhs, sol_rhs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_core::{AssumptionBits, UnaryOp};

    fn make_yx(arena: &mut Arena) -> (ExprId, ExprId, ExprId) {
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let fid = arena.intern_func_name("y").unwrap();
        let yx = arena.apply_user_fn(fid, &[x]).unwrap();
        (x, yx, arena.derivative(yx, &[x]).unwrap())
    }

    #[test]
    fn first_order_all_five_classes() {
        let mut arena = Arena::new();
        let (x, yx, yp) = make_yx(&mut arena);
        let one = arena.intern_int(1).unwrap();
        let two = arena.intern_int(2).unwrap();

        // 1. Separable: y' - x*y = 0
        let xy = arena.mul(x, yx).unwrap();
        let ode_sep = arena.sub(yp, xy).unwrap();
        let (l, r) = dsolve(&mut arena, ode_sep, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ode_sep, l, r, yx, x).unwrap());

        // 2. Linear: y' + 2*x*y - x = 0
        let two_xy = arena.mul(two, xy).unwrap();
        let lin_l = arena.add(yp, two_xy).unwrap();
        let ode_lin = arena.sub(lin_l, x).unwrap();
        let (l, r) = dsolve(&mut arena, ode_lin, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ode_lin, l, r, yx, x).unwrap());

        // 3. Bernoulli: y' + y/x - y^2 = 0
        let y_ov_x = arena.div(yx, x).unwrap();
        let y2 = arena.pow(yx, two).unwrap();
        let b_l = arena.add(yp, y_ov_x).unwrap();
        let ode_b = arena.sub(b_l, y2).unwrap();
        let (l, r) = dsolve(&mut arena, ode_b, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ode_b, l, r, yx, x).unwrap());

        // 4. Exact: (2*x*y + 1) + (x^2 + 2*y)*y' = 0
        let m = arena.add(two_xy, one).unwrap();
        let x2 = arena.pow(x, two).unwrap();
        let two_y = arena.mul(two, yx).unwrap();
        let n = arena.add(x2, two_y).unwrap();
        let n_yp = arena.mul(n, yp).unwrap();
        let ode_ex = arena.add(m, n_yp).unwrap();
        let (l, r) = dsolve(&mut arena, ode_ex, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ode_ex, l, r, yx, x).unwrap());

        // 5. Homogeneous: x*y' - (x + y) = 0
        let x_yp = arena.mul(x, yp).unwrap();
        let xpy = arena.add(x, yx).unwrap();
        let ode_hom = arena.sub(x_yp, xpy).unwrap();
        let (l, r) = dsolve(&mut arena, ode_hom, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ode_hom, l, r, yx, x).unwrap());
    }

    #[test]
    fn nth_order_resonance_vop_cauchy_euler_and_ics() {
        let mut arena = Arena::new();
        let (x, yx, yp) = make_yx(&mut arena);
        let ypp = arena.diff_n(yx, x, 2).unwrap();
        let yppp = arena.diff_n(yx, x, 3).unwrap();
        let zero = arena.intern_int(0).unwrap();
        let one = arena.intern_int(1).unwrap();
        let two = arena.intern_int(2).unwrap();
        let three = arena.intern_int(3).unwrap();

        // Resonant harmonic oscillator: y'' + y - cos(x) = 0, y(0)=1, y'(0)=0
        let cos_x = arena.unary_fn(UnaryOp::Cos, x).unwrap();
        let ypp_y = arena.add(ypp, yx).unwrap();
        let ode_res = arena.sub(ypp_y, cos_x).unwrap();
        let y0 = arena.subs(yx, &[(x, zero)], false).unwrap();
        let yp0 = arena.subs(yp, &[(x, zero)], false).unwrap();
        let (l, r) = dsolve(&mut arena, ode_res, Some(yx), Some(&[(y0, one), (yp0, zero)])).unwrap();
        assert!(checkodesol(&mut arena, ode_res, l, r, yx, x).unwrap());

        // Variation of parameters: y'' + y - tan(x) = 0
        let tan_x = arena.unary_fn(UnaryOp::Tan, x).unwrap();
        let ode_vop = arena.sub(ypp_y, tan_x).unwrap();
        let (l, r) = dsolve(&mut arena, ode_vop, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ode_vop, l, r, yx, x).unwrap());

        // 3rd-order triple resonance: y''' - 3*y'' + 3*y' - y - exp(x) = 0
        let ex = arena.unary_fn(UnaryOp::Exp, x).unwrap();
        let t1 = arena.mul(three, ypp).unwrap();
        let t2 = arena.mul(three, yp).unwrap();
        let s1 = arena.sub(yppp, t1).unwrap();
        let s2 = arena.add(s1, t2).unwrap();
        let s3 = arena.sub(s2, yx).unwrap();
        let ode_3 = arena.sub(s3, ex).unwrap();
        let (l, r) = dsolve(&mut arena, ode_3, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ode_3, l, r, yx, x).unwrap());

        // Cauchy-Euler: x^2*y'' - 2*x*y' + 2*y - x^3 = 0
        let x2 = arena.pow(x, two).unwrap();
        let x3 = arena.pow(x, three).unwrap();
        let c1 = arena.mul(x2, ypp).unwrap();
        let c2 = arena.mul_many(&[two, x, yp]).unwrap();
        let c3 = arena.mul(two, yx).unwrap();
        let ce1 = arena.sub(c1, c2).unwrap();
        let ce2 = arena.add(ce1, c3).unwrap();
        let ce = arena.sub(ce2, x3).unwrap();
        let (l, r) = dsolve(&mut arena, ce, Some(yx), None).unwrap();
        assert!(checkodesol(&mut arena, ce, l, r, yx, x).unwrap());
    }

    #[test]
    fn ics_nonlinear_implicit_and_singular_points() {
        let mut arena = Arena::new();
        let x = arena
            .intern_symbol("x", AssumptionBits::default_symbol())
            .unwrap();
        let fid = arena.intern_func_name("y").unwrap();
        let yx = arena.apply_user_fn(fid, &[x]).unwrap();
        let yp = arena.derivative(yx, &[x]).unwrap();
        let ypp = arena.derivative(yx, &[x, x]).unwrap();
        let zero = arena.intern_int(0).unwrap();
        let one = arena.intern_int(1).unwrap();
        let two = arena.intern_int(2).unwrap();
        let y0 = arena.apply_user_fn(fid, &[zero]).unwrap();
        let y1 = arena.apply_user_fn(fid, &[one]).unwrap();
        let yp0 = arena.subs_node(yp, x, zero).unwrap();

        // 1. Nonlinear separable + IC: y' = x*y^2, y(0) = 1
        let y2 = arena.pow(yx, two).unwrap();
        let xy2 = arena.mul(x, y2).unwrap();
        let ode_sep = arena.sub(yp, xy2).unwrap();
        let (l, r) = dsolve(&mut arena, ode_sep, Some(yx), Some(&[(y0, one)])).unwrap();
        assert!(checkodesol(&mut arena, ode_sep, l, r, yx, x).unwrap());
        let val0 = arena.subs(r, &[(x, zero)], false).unwrap();
        assert_eq!(val0, one);

        // 2. Implicit exact ODE + IC: (2xy + 1) + (x^2 + 2y)y' = 0, y(1) = 2
        let two_xy = arena.mul_many(&[two, x, yx]).unwrap();
        let m = arena.add(two_xy, one).unwrap();
        let x2 = arena.pow(x, two).unwrap();
        let two_y = arena.mul(two, yx).unwrap();
        let n = arena.add(x2, two_y).unwrap();
        let n_yp = arena.mul(n, yp).unwrap();
        let ode_ex = arena.add(m, n_yp).unwrap();
        let (l, r) = dsolve(&mut arena, ode_ex, Some(yx), Some(&[(y1, two)])).unwrap();
        assert!(checkodesol(&mut arena, ode_ex, l, r, yx, x).unwrap());
        assert_eq!(r, arena.intern_int(7).unwrap());

        // 3. Singular pole IC: x*y' + y = 0, y(0) = 1 -> MUST error (never y=0!)
        let x_yp = arena.mul(x, yp).unwrap();
        let ode_sing = arena.add(x_yp, yx).unwrap();
        assert!(dsolve(&mut arena, ode_sing, Some(yx), Some(&[(y0, one)])).is_err());

        // 4. Cauchy-Euler at singular x=0: compatible succeeds, incompatible/log fail
        let t1 = arena.mul(x2, ypp).unwrap();
        let t2 = arena.mul_many(&[two, x, yp]).unwrap();
        let t3 = arena.mul(two, yx).unwrap();
        let ce_hom = arena.sub(t1, t2).unwrap();
        let ce_hom = arena.add(ce_hom, t3).unwrap();
        let (l, r) = dsolve(&mut arena, ce_hom, Some(yx), Some(&[(y0, zero), (yp0, one)])).unwrap();
        assert!(checkodesol(&mut arena, ce_hom, l, r, yx, x).unwrap());
        assert!(dsolve(&mut arena, ce_hom, Some(yx), Some(&[(y0, one), (yp0, zero)])).is_err());

        let x_yp_log = arena.mul(x, yp).unwrap();
        let ce_log = arena.sub(t1, x_yp_log).unwrap();
        let ce_log = arena.add(ce_log, yx).unwrap();
        assert!(dsolve(&mut arena, ce_log, Some(yx), Some(&[(y0, one), (yp0, zero)])).is_err());
    }
}
