//! L-BFGS direction in the dimer rotation tangent space.
//!
//! Kästner and Sherwood, J. Chem. Phys. 128, 014106 (2008),
//! doi:10.1063/1.2815812, pick the rotation plane with limited-memory
//! BFGS on the orientation. The angle inside that plane is unchanged.
//! The first direction is steepest descent. A pair whose curvature
//! `y · s` is not positive is left out, and the step is steepest
//! descent (Nocedal, Math. Comput. 35, 773 (1980),
//! doi:10.1090/S0025-5718-1980-0572855-7).
//!
//! The pair memory and the two-loop recursion are [`rgmin::LbfgsPairs`].

use ndarray::Array1;
use rgmin::{LbfgsH0, LbfgsPairs};

/// Pairs kept from earlier rotations of one estimate.
const MEMORY: usize = 8;

/// L-BFGS memory for one dimer rotation. Restarted with the estimate.
#[derive(Debug)]
pub(crate) struct RotationLbfgs {
    pairs: Option<LbfgsPairs>,
    prev_x: Option<Array1<f64>>,
    prev_g: Option<Array1<f64>>,
}

impl RotationLbfgs {
    pub(crate) fn new() -> Self {
        Self {
            pairs: None,
            prev_x: None,
            prev_g: None,
        }
    }

    /// Descent direction for `gradient` at orientation `x`.
    ///
    /// `x` is the unit dimer axis and `gradient` is the curvature
    /// gradient in that tangent plane. The returned vector descends
    /// `gradient`. The caller projects it orthogonal to `x`.
    pub(crate) fn direction(&mut self, x: &Array1<f64>, gradient: &Array1<f64>) -> Array1<f64> {
        let quasi_newton = match (&self.prev_x, &self.prev_g) {
            (Some(prev_x), Some(prev_g)) => {
                let s = x - prev_x;
                let y = gradient - prev_g;
                self.quasi_newton(&s, &y, gradient)
            }
            _ => None,
        };
        self.prev_x = Some(x.clone());
        self.prev_g = Some(gradient.clone());
        quasi_newton.unwrap_or_else(|| -gradient)
    }

    /// Store `(s, y)` and return `-H gradient` with the initial scaling
    /// `(y · s) / (y · y)` of that pair.
    ///
    /// `None` when the curvature `y · s` is not above `1e-16` times the
    /// larger of `|s| |y|` and one, when rgmin declines the pair (its gate
    /// is `y · s > 1e-8 |s| |y|`), or when the direction is not finite.
    /// The memory keeps its earlier pairs in each case.
    fn quasi_newton(
        &mut self,
        s: &Array1<f64>,
        y: &Array1<f64>,
        gradient: &Array1<f64>,
    ) -> Option<Array1<f64>> {
        let ys = y.dot(s);
        let yy = y.dot(y);
        let scale = s.dot(s).sqrt() * yy.sqrt();
        if !(ys.is_finite() && yy.is_finite() && yy > 0.0 && ys > 1e-16 * scale.max(1.0)) {
            return None;
        }
        if self.pairs.is_none() {
            self.pairs = LbfgsPairs::new(s.len(), MEMORY).ok();
        }
        let pairs = self.pairs.as_mut()?;
        if !pairs.push(s.view(), y.view()).ok()? {
            return None;
        }
        let mut dir = pairs
            .direction(gradient.view(), LbfgsH0::Scale(ys / yy))
            .ok()?;
        if !dir.iter().all(|value| value.is_finite()) {
            return None;
        }
        if dir.dot(gradient) > 0.0 {
            dir.mapv_inplace(|value| -value);
        }
        Some(dir)
    }
}
