//! Minimum-image convention via [linkcell](https://github.com/d-SEAMS/linkcell).
//!
//! IDPP uses [`wrap_difference`]; the other periodic algorithms consume
//! the re-exported [`Cell`] directly. Neighbour lists remain the surface's
//! responsibility.

use ndarray::Array1;

/// Periodic cell implementation used by the algorithms in this crate.
pub use linkcell::Cell;

/// Wrap each complete Cartesian 3-vector in `diff` to its minimum image.
///
/// Any trailing one or two entries are left unchanged.
pub fn wrap_difference(cell: &Cell, diff: &mut Array1<f64>) {
    for a in 0..diff.len() / 3 {
        let d = [diff[3 * a], diff[3 * a + 1], diff[3 * a + 2]];
        let wrapped = cell.displacement([0.0; 3], d);
        diff[3 * a] = wrapped[0];
        diff[3 * a + 1] = wrapped[1];
        diff[3 * a + 2] = wrapped[2];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_wraps_across_the_box() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let mut d = Array1::from(vec![9.0, 0.0, 0.0]);
        wrap_difference(&cell, &mut d);
        assert!((d[0] + 1.0).abs() < 1e-12, "{}", d[0]);
    }
}
