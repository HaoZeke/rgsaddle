//! Rotational force and trial angle of one dimer.
//!
//! Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999),
//! doi:10.1063/1.480097, define the dimer. Heyden, Bell, and Keil,
//! J. Chem. Phys. 123, 224101 (2005), doi:10.1063/1.2104507, extrapolate
//! the far image from one gradient and pair the rotational force with
//! a trial angle. [`dimer_rotational_force`] is that force.
//! [`dimer_trial_angle`] is `0.5 * atan2(0.5 * ||F||, |C|)`. A zero
//! norm returns zero for every finite curvature.
//!
//! [`crate::minmode::MinModeSession`] is a different loop. Its trial
//! angle is `0.5 * (|b1| / (|C| + 1e-300)).atan()`.
//! [`crate::rotation_force_error`] is `atan2(|F|, |C|) / 2`.
//! It does not call these functions.

use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::error::SaddleError;
use crate::vec3::dot_slice;

/// Rotational force from the midpoint gradient `G0` and the image gradient `G1`.
///
/// `F1 = -G1` and `F2 = -2 G0 + G1`. Henkelman and Jónsson, J. Chem.
/// Phys. 111, 7010 (1999), doi:10.1063/1.480097. The second force is the
/// one-image extrapolation of Heyden, Bell, and Keil, J. Chem. Phys.
/// 123, 224101 (2005), doi:10.1063/1.2104507.
///
/// With `variance` omitted, each force loses its raw dot with `orient`.
/// The product is not divided by `orient · orient`. With a variance of
/// the same length and at least one positive entry, non-positive entries
/// are replaced by the mean of the positive ones, `w_i = orient_i / v_i`,
/// and the removed term is `orient * (w · F) / (orient · w)`. No positive
/// entry, a denominator that is not finite and positive, or a non-finite
/// weighted vector uses `F - orient (orient · F) / (orient · orient)`.
/// The returned force is `(F1_perp - F2_perp) / separation`.
///
/// `basis`, when set, replaces that force by `Q Q^T` times it. Columns
/// of `Q` are summed as `q (q · f)`. The columns are not assumed
/// orthonormal. Zero columns produce a zero force.
///
/// `separation` must be finite and positive. A length mismatch is
/// [`SaddleError::Shape`]. An empty vector, a non-finite input, or a
/// separation outside that domain is [`SaddleError::Invalid`]. A computed
/// non-finite force is [`SaddleError::NonFinite`].
///
/// ```
/// use ndarray::array;
/// use rgsaddle::dimer_rotational_force;
///
/// let force = dimer_rotational_force(
///     array![1.0, 0.0].view(),
///     array![0.0, 2.0].view(),
///     array![1.0, 0.0].view(),
///     2.0,
///     None,
///     None,
/// )
/// .unwrap();
/// assert_eq!(force, array![0.0, -2.0]);
/// ```
pub fn dimer_rotational_force(
    gradient_mid: ArrayView1<f64>,
    gradient_image: ArrayView1<f64>,
    orient: ArrayView1<f64>,
    separation: f64,
    variance: Option<ArrayView1<f64>>,
    basis: Option<ArrayView2<f64>>,
) -> Result<Array1<f64>, SaddleError> {
    let g0 = owned(gradient_mid);
    let g1 = owned(gradient_image);
    let axis = owned(orient);
    let n = g0.len();
    if n == 0 {
        return Err(SaddleError::Invalid("dimer dimension".into()));
    }
    if g1.len() != n || axis.len() != n {
        return Err(SaddleError::Shape("dimer gradients".into()));
    }
    if !all_finite(&g0) || !all_finite(&g1) {
        return Err(SaddleError::Invalid("non-finite dimer gradient".into()));
    }
    if !all_finite(&axis) {
        return Err(SaddleError::Invalid("non-finite dimer axis".into()));
    }
    if !(separation.is_finite() && separation > 0.0) {
        return Err(SaddleError::Invalid("dimer separation".into()));
    }
    let variance = match variance {
        None => None,
        Some(values) => {
            if values.len() != n {
                return Err(SaddleError::Shape("dimer variance".into()));
            }
            let stored = owned(values);
            if !all_finite(&stored) {
                return Err(SaddleError::Invalid("non-finite dimer variance".into()));
            }
            Some(stored)
        }
    };
    if let Some(columns) = basis {
        if columns.nrows() != n {
            return Err(SaddleError::Shape("dimer basis".into()));
        }
        if columns.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::Invalid("non-finite dimer basis".into()));
        }
    }
    let (f1, f2) = endpoint_forces(&g0, &g1)?;
    let f1p = project(&f1, &axis, variance.as_deref())?;
    let f2p = project(&f2, &axis, variance.as_deref())?;
    let mut force = Vec::with_capacity(n);
    for (left, right) in f1p.iter().zip(&f2p) {
        let value = (left - right) / separation;
        if !value.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotational force"));
        }
        force.push(value);
    }
    if let Some(columns) = basis {
        force = apply_basis(&force, columns)?;
    }
    Ok(Array1::from_vec(force))
}

/// Trial angle `0.5 * atan2(0.5 * ||F||, |C|)`.
///
/// The arguments are `0.5 * rotational_force_norm` and `|curvature|`,
/// then half of `atan2`. A zero norm returns zero for every finite
/// curvature, including a zero curvature. The sign of that zero follows
/// the force norm. A negative norm returns a negative angle. Every
/// finite input returns a finite angle. A non-finite input is
/// [`SaddleError::Invalid`].
///
/// Compared with `0.5 * atan` of the quotient `(0.5 * norm) / |C|`, a
/// zero norm with a zero curvature returns zero. A force norm of least
/// subnormal magnitude with a zero curvature also returns zero, because
/// `0.5 * norm` underflows to zero. On both inputs the quotient is not
/// finite, and `atan` of it is not finite. Every other finite pair
/// matches `0.5 * atan` of that quotient or differs by one unit in the
/// last place. A zero curvature with a norm of any larger finite
/// magnitude returns `π/4`, an eighth of a turn, with the sign of the
/// norm.
///
/// This is the Kästner and Sherwood guess from a harmonic model,
/// J. Chem. Phys. 128, 014106 (2008), doi:10.1063/1.2815812.
/// [`crate::rotation_force_error`] uses `atan2(|F|, |C|) / 2` and
/// is a different angle.
///
/// ```
/// use rgsaddle::dimer_trial_angle;
///
/// let angle = dimer_trial_angle(2.0, -3.0).unwrap();
/// assert_eq!(angle, 0.5 * (0.5 * 2.0_f64).atan2(3.0));
/// ```
pub fn dimer_trial_angle(rotational_force_norm: f64, curvature: f64) -> Result<f64, SaddleError> {
    if !rotational_force_norm.is_finite() || !curvature.is_finite() {
        return Err(SaddleError::Invalid("dimer trial angle".into()));
    }
    Ok(0.5 * (0.5 * rotational_force_norm).atan2(curvature.abs()))
}

fn owned(values: ArrayView1<f64>) -> Vec<f64> {
    values.iter().copied().collect()
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn endpoint_forces(g0: &[f64], g1: &[f64]) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
    let mut f1 = Vec::with_capacity(g0.len());
    let mut f2 = Vec::with_capacity(g0.len());
    for (&mid, &image) in g0.iter().zip(g1) {
        let first = -image;
        let second = (-2.0) * mid + image;
        if !first.is_finite() || !second.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotational force"));
        }
        f1.push(first);
        f2.push(second);
    }
    Ok((f1, f2))
}

fn project(
    force: &[f64],
    orient: &[f64],
    variance: Option<&[f64]>,
) -> Result<Vec<f64>, SaddleError> {
    let projected = if let Some(variance) = variance {
        perpendicular_diagonal(force, orient, variance)
            .ok_or(SaddleError::NonFinite("dimer rotational force"))?
    } else {
        perpendicular_classical(force, orient)
    };
    if !all_finite(&projected) {
        return Err(SaddleError::NonFinite("dimer rotational force"));
    }
    Ok(projected)
}

fn perpendicular_classical(force: &[f64], orient: &[f64]) -> Vec<f64> {
    let along = dot_slice(force, orient);
    force
        .iter()
        .zip(orient)
        .map(|(component, axis)| component - axis * along)
        .collect()
}

fn perpendicular_isotropic(force: &[f64], orient: &[f64]) -> Option<Vec<f64>> {
    let denominator = dot_slice(orient, orient);
    if !(denominator.is_finite() && denominator > 0.0) {
        return None;
    }
    let scale = dot_slice(orient, force) / denominator;
    if !scale.is_finite() {
        return None;
    }
    let mut out = Vec::with_capacity(force.len());
    for (&component, &axis) in force.iter().zip(orient) {
        let value = component - axis * scale;
        if !value.is_finite() {
            return None;
        }
        out.push(value);
    }
    Some(out)
}

fn perpendicular_diagonal(force: &[f64], orient: &[f64], variance: &[f64]) -> Option<Vec<f64>> {
    let mut count = 0usize;
    let mut sum = 0.0;
    for &value in variance {
        if value > 0.0 {
            count += 1;
            sum += value;
        }
    }
    if count == 0 {
        return perpendicular_isotropic(force, orient);
    }
    let mean = sum / count as f64;
    if !(mean.is_finite() && mean > 0.0) {
        return perpendicular_isotropic(force, orient);
    }
    let mut weight = Vec::with_capacity(variance.len());
    for (&axis, &value) in orient.iter().zip(variance) {
        let filled = if value > 0.0 { value } else { mean };
        let component = axis / filled;
        if !component.is_finite() {
            return perpendicular_isotropic(force, orient);
        }
        weight.push(component);
    }
    let denominator = dot_slice(orient, &weight);
    if !(denominator.is_finite() && denominator > 0.0) {
        return perpendicular_isotropic(force, orient);
    }
    let scale = dot_slice(&weight, force) / denominator;
    if !scale.is_finite() {
        return perpendicular_isotropic(force, orient);
    }
    let mut out = Vec::with_capacity(force.len());
    for (&component, &axis) in force.iter().zip(orient) {
        let value = component - axis * scale;
        if !value.is_finite() {
            return perpendicular_isotropic(force, orient);
        }
        out.push(value);
    }
    Some(out)
}

fn apply_basis(force: &[f64], basis: ArrayView2<f64>) -> Result<Vec<f64>, SaddleError> {
    if basis.ncols() == 0 {
        return Ok(vec![0.0; force.len()]);
    }
    let mut out = vec![0.0; force.len()];
    for column in basis.columns() {
        let column: Vec<f64> = column.iter().copied().collect();
        let component = dot_slice(&column, force);
        if !component.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotational force"));
        }
        for (row, value) in column.iter().enumerate() {
            out[row] += value * component;
        }
    }
    if !all_finite(&out) {
        return Err(SaddleError::NonFinite("dimer rotational force"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, array};

    use super::*;

    fn classical(g0: [f64; 2], g1: [f64; 2], orient: [f64; 2], separation: f64) -> Array1<f64> {
        dimer_rotational_force(
            array![g0[0], g0[1]].view(),
            array![g1[0], g1[1]].view(),
            array![orient[0], orient[1]].view(),
            separation,
            None,
            None,
        )
        .unwrap()
    }

    #[test]
    fn classical_force_matches_the_two_gradient_hand_value() {
        let force = classical([1.0, 0.0], [0.0, 2.0], [1.0, 0.0], 2.0);
        assert_eq!(force[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(force[1].to_bits(), (-2.0_f64).to_bits());
    }

    #[test]
    fn raw_axis_is_not_divided_by_its_square() {
        let force = classical([1.0, 0.0], [0.0, 2.0], [2.0, 0.0], 2.0);
        assert_eq!(force, array![-3.0, -2.0]);
    }

    #[test]
    fn zero_axis_leaves_the_classical_difference() {
        let force = classical([-1.5, -2.0], [-3.0, -4.0], [0.0, 0.0], 1.0);
        assert_eq!(force, array![3.0, 4.0]);
    }

    #[test]
    fn zero_axis_with_variance_is_non_finite() {
        let variance = array![1.0, 1.0];
        let err = dimer_rotational_force(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            Some(variance.view()),
            None,
        );
        assert!(matches!(err, Err(SaddleError::NonFinite(_))));
    }

    #[test]
    fn diagonal_variance_uses_the_positive_weights() {
        let variance = array![1.0, 2.0];
        let force = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        assert_eq!(force, array![-1.0, 2.0]);
        let isotropic = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            None,
            None,
        )
        .unwrap();
        assert_ne!(force, isotropic);
    }

    #[test]
    fn non_positive_variance_is_filled_from_the_positive_mean() {
        let variance = array![1.0, -4.0];
        let force = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        assert_eq!(force, array![-1.5, 1.5]);
    }

    #[test]
    fn all_non_positive_variance_uses_the_isotropic_projection() {
        let variance = array![-1.0, 0.0];
        let weighted = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        let isotropic = perpendicular_isotropic(&[3.0, 6.0], &[1.0, 1.0]).unwrap();
        assert_eq!(weighted, Array1::from_vec(isotropic));
    }

    #[test]
    fn overflowing_weight_falls_back_to_the_isotropic_projection() {
        let variance = array![1e-320, 1.0];
        let force = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![1.0, 0.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        assert_eq!(force, array![0.0, 4.0]);
    }

    #[test]
    fn basis_repeats_add_and_zero_columns_clear_the_force() {
        let basis = array![[0.0, 1.0], [0.0, 1.0]];
        let force = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            None,
            Some(basis.t()),
        )
        .unwrap();
        assert_eq!(force, array![0.0, 8.0]);
        let repeated = array![[1.0, 0.0], [1.0, 0.0]];
        let doubled = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            None,
            Some(repeated.t()),
        )
        .unwrap();
        assert_eq!(doubled, array![6.0, 0.0]);
        let empty = Array2::<f64>::zeros((2, 0));
        let cleared = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            None,
            Some(empty.view()),
        )
        .unwrap();
        assert_eq!(cleared, array![0.0, 0.0]);
    }

    #[test]
    fn bad_separation_non_finite_input_and_shape_are_refused() {
        let g0 = array![1.0, 0.0];
        let g1 = array![0.0, 2.0];
        let axis = array![1.0, 0.0];
        for separation in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err =
                dimer_rotational_force(g0.view(), g1.view(), axis.view(), separation, None, None);
            assert!(matches!(err, Err(SaddleError::Invalid(_))), "{separation}");
        }
        let nan = array![f64::NAN, 0.0];
        let inf = array![f64::INFINITY, 0.0];
        assert!(matches!(
            dimer_rotational_force(nan.view(), g1.view(), axis.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            dimer_rotational_force(g0.view(), inf.view(), axis.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            dimer_rotational_force(g0.view(), g1.view(), nan.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        let short = array![1.0];
        assert!(matches!(
            dimer_rotational_force(g0.view(), short.view(), axis.view(), 1.0, None, None),
            Err(SaddleError::Shape(_))
        ));
        let one = dimer_rotational_force(short.view(), short.view(), short.view(), 1.0, None, None)
            .unwrap();
        assert_eq!(one, array![0.0]);
        let empty = Array1::<f64>::zeros(0);
        assert!(matches!(
            dimer_rotational_force(empty.view(), empty.view(), empty.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        let variance = array![1.0];
        assert!(matches!(
            dimer_rotational_force(
                g0.view(),
                g1.view(),
                axis.view(),
                1.0,
                Some(variance.view()),
                None
            ),
            Err(SaddleError::Shape(_))
        ));
        let bad_variance = array![1.0, f64::NAN];
        assert!(matches!(
            dimer_rotational_force(
                g0.view(),
                g1.view(),
                axis.view(),
                1.0,
                Some(bad_variance.view()),
                None
            ),
            Err(SaddleError::Invalid(_))
        ));
        let basis = array![[1.0, 0.0], [f64::INFINITY, 0.0]];
        assert!(matches!(
            dimer_rotational_force(
                g0.view(),
                g1.view(),
                axis.view(),
                1.0,
                None,
                Some(basis.view())
            ),
            Err(SaddleError::Invalid(_))
        ));
    }

    #[test]
    fn computed_overflow_leaves_no_force() {
        let err = dimer_rotational_force(
            array![0.0, 0.0].view(),
            array![f64::MAX, 0.0].view(),
            array![0.0, 1.0].view(),
            f64::MIN_POSITIVE,
            None,
            None,
        );
        assert!(matches!(
            err,
            Err(SaddleError::NonFinite("dimer rotational force"))
        ));
    }

    #[test]
    fn trial_angle_follows_half_the_arctangent() {
        let angle = dimer_trial_angle(2.0, -3.0).unwrap();
        let reference = |norm: f64, curvature: f64| 0.5 * (0.5 * norm).atan2(curvature.abs());
        assert_eq!(angle.to_bits(), reference(2.0, -3.0).to_bits());
        assert_eq!(angle, dimer_trial_angle(2.0, 3.0).unwrap());
        assert_eq!(
            dimer_trial_angle(-2.0, 3.0).unwrap().to_bits(),
            reference(-2.0, 3.0).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(0.0, 1.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            dimer_trial_angle(1.0, 0.0).unwrap().to_bits(),
            reference(1.0, 0.0).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(-1.0, 0.0).unwrap().to_bits(),
            reference(-1.0, 0.0).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(0.0, 0.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            dimer_trial_angle(-0.0, 0.0).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(0.0, -0.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        let least = f64::from_bits(1);
        assert_eq!(
            dimer_trial_angle(least, 0.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            dimer_trial_angle(-least, 0.0).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(1e308, 1e-308).unwrap().to_bits(),
            reference(1e308, 1e-308).to_bits()
        );
        let shifted_norm = f64::from_bits(0x5725c47ec12d175d);
        let shifted_curvature = f64::from_bits(0x58dcfda488a53e5a);
        let shifted = dimer_trial_angle(shifted_norm, shifted_curvature).unwrap();
        assert_eq!(
            shifted.to_bits(),
            reference(shifted_norm, shifted_curvature).to_bits()
        );
        let quotient = 0.5 * (0.5 * shifted_norm / shifted_curvature.abs()).atan();
        assert_eq!(shifted.to_bits().abs_diff(quotient.to_bits()), 1);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                dimer_trial_angle(value, 1.0),
                Err(SaddleError::Invalid(_))
            ));
            assert!(matches!(
                dimer_trial_angle(1.0, value),
                Err(SaddleError::Invalid(_))
            ));
        }
    }

    #[test]
    fn session_trial_angle_is_a_different_expression() {
        let force = 2.0;
        let curvature = -3.0;
        let here = dimer_trial_angle(force, curvature).unwrap();
        let session = 0.5 * force.abs().atan2(curvature.abs());
        assert_ne!(here.to_bits(), session.to_bits());
    }
}
