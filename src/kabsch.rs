//! Kabsch superposition of two point clouds.
//!
//! One rotation serves every caller in the crate: the neighbour fit of a
//! free band, the mass-weighted alignment of the line-integral band, and
//! the structure distance of the ART search. The rotation is the
//! quaternion of the largest eigenvalue of the 4x4 matrix of Horn,
//! J. Opt. Soc. Am. A 4, 629 (1987), doi:10.1364/JOSAA.4.000629, which is
//! the proper rotation of Kabsch, Acta Cryst. A 32, 922 (1976),
//! doi:10.1107/S0567739476001873. A reflection is never returned.
//!
//! The functions take centered clouds and leave the choice of centre to
//! the caller, so the same code fits plain and mass-weighted coordinates.
//!
//! # Examples
//!
//! A quarter turn about `z` is undone exactly, so the distance is zero.
//!
//! ```
//! use rgsaddle::kabsch::{kabsch_rmsd, kabsch_rotation};
//!
//! let reference = [1.0, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0, -0.5, 0.0];
//! let turned: Vec<f64> = reference
//!     .chunks(3)
//!     .flat_map(|p| [-p[1], p[0], p[2]])
//!     .collect();
//! let rotation = kabsch_rotation(&turned, &reference, 3)?;
//! assert!((rotation[0][1] - 1.0).abs() < 1e-12);
//! assert!((rotation[1][0] + 1.0).abs() < 1e-12);
//! assert!(kabsch_rmsd(&reference, &turned, 3)? < 1e-12);
//! # Ok::<(), rgsaddle::SaddleError>(())
//! ```

use ndarray::Array2;

#[cfg(test)]
use std::cell::Cell;

use crate::cell_log::m3_eye as identity;
use crate::error::SaddleError;
use crate::internal::jacobi4;

// Hits of the all-zero spectrum return on this thread. Jacobi keeps the
// identity basis for that matrix, so a placement check does not show the
// branch was taken. Other tests meet the same spectrum, so a process-wide
// counter would count their hits as well.
#[cfg(test)]
thread_local! {
    pub(crate) static ZERO_SPECTRUM_HITS: Cell<usize> = const { Cell::new(0) };
}

/// Relative gap for a tied quaternion eigenvalue.
///
/// The Kabsch matrix scales with the square of the coordinates, so an
/// absolute gap treats every eigenvalue of a small cloud as tied. This
/// is the same fraction the internal-coordinate chart uses for its
/// rotation coordinates.
pub const QUATERNION_TIE: f64 = 1e-10;

/// The 4x4 quaternion matrix of two centered `(atoms, 3)` clouds.
///
/// With `R = pos.T @ refpos` (Sella's convention), the eigenvector of the
/// largest eigenvalue is the quaternion of the rotation that best takes
/// `pos` onto `refpos`. Read as a rotation of the body, it is the inverse
/// Kabsch rotation: a turn of `pos` about `+axis` reads negative.
/// [`kabsch_rotation`] and the rotation coordinates of
/// [`crate::internal`] both start from this matrix.
pub fn kabsch_f(pos: &Array2<f64>, refpos: &Array2<f64>) -> [[f64; 4]; 4] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..pos.nrows() {
        for a in 0..3 {
            for b in 0..3 {
                r[a][b] += pos[(i, a)] * refpos[(i, b)];
            }
        }
    }
    let rtr = r[0][0] + r[1][1] + r[2][2];
    let ftop = [r[1][2] - r[2][1], r[2][0] - r[0][2], r[0][1] - r[1][0]];
    let mut f = [[0.0; 4]; 4];
    f[0][0] = rtr;
    for k in 0..3 {
        f[0][k + 1] = ftop[k];
        f[k + 1][0] = ftop[k];
        f[k + 1][k + 1] = -rtr;
        for j in 0..3 {
            f[k + 1][j + 1] += r[k][j] + r[j][k];
        }
    }
    f
}

/// Proper rotation taking the centered `source` cloud onto `target`.
///
/// `source` and `target` hold `atoms` Cartesian triples each, already
/// centered by the caller (on the centroid, or on the centre of mass for
/// mass-weighted coordinates). The result is `R[row][col]`, and
/// `R source` is the least-squares placement on `target`.
///
/// The quaternion is an eigenvector of the Kabsch matrix. The tie window
/// is [`QUATERNION_TIE`] times the largest absolute eigenvalue. Inside
/// that window the fit keeps the rotation of least residual, and, when
/// those residuals tie, the quaternion in that subspace closest to the
/// identity. An all-zero spectrum has no orientation and returns the
/// identity. A collinear cloud leaves rotation about its axis
/// undetermined, and that choice does not twist a pure translation.
pub fn kabsch_rotation(
    source: &[f64],
    target: &[f64],
    atoms: usize,
) -> Result<[[f64; 3]; 3], SaddleError> {
    if source.len() != 3 * atoms || target.len() != 3 * atoms {
        return Err(SaddleError::Shape(
            "a Kabsch fit needs one Cartesian triple per atom in each cloud".into(),
        ));
    }
    let rows =
        |flat: &[f64]| Array2::from_shape_fn((atoms, 3), |(atom, axis)| flat[3 * atom + axis]);
    let (values, vectors) = jacobi4(kabsch_f(&rows(source), &rows(target)));
    if !values.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("quaternion spectrum"));
    }
    let spectrum = values
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if spectrum == 0.0 {
        #[cfg(test)]
        ZERO_SPECTRUM_HITS.with(|hits| hits.set(hits.get() + 1));
        return Ok(identity());
    }
    let max_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gap = QUATERNION_TIE * spectrum;
    let tied: Vec<usize> = values
        .iter()
        .enumerate()
        .filter_map(|(index, value)| (*value + gap >= max_value).then_some(index))
        .collect();
    let moment = source
        .iter()
        .chain(target.iter())
        .map(|value| value * value)
        .sum::<f64>();
    // Narrower than the squared miss of a half turn whose out-of-line
    // height still sits in the eigenvalue window, and wider than the
    // roundoff of a collinear degeneracy.
    let slack = 1.0e-20 * moment;
    let mut best_residual = f64::INFINITY;
    let mut scored = Vec::with_capacity(tied.len());
    for index in tied {
        let quaternion = unit_quaternion(&vectors, index)?;
        let rotation = rotation_from_quaternion(quaternion)?;
        let residual = squared_residual(&rotation, source, target, atoms);
        if !residual.is_finite() {
            return Err(SaddleError::NonFinite("rigid rotation"));
        }
        best_residual = best_residual.min(residual);
        scored.push((index, residual, rotation, quaternion));
    }
    let minimizers: Vec<_> = scored
        .iter()
        .filter(|item| item.1 <= best_residual + slack)
        .collect();
    if minimizers.is_empty() {
        return Err(SaddleError::NonFinite("rigid rotation"));
    }
    if minimizers.len() == 1 {
        return Ok(minimizers[0].2);
    }
    let mut mixed = [0.0; 4];
    for item in &minimizers {
        let weight = vectors[0][item.0];
        for row in 0..4 {
            mixed[row] += weight * vectors[row][item.0];
        }
    }
    let norm = mixed
        .iter()
        .map(|component| component * component)
        .sum::<f64>()
        .sqrt();
    if norm.is_finite() && norm > 1.0e-12 {
        if mixed[0] < 0.0 {
            for component in &mut mixed {
                *component = -*component;
            }
        }
        for component in &mut mixed {
            *component /= norm;
        }
        let rotation = rotation_from_quaternion(mixed)?;
        let residual = squared_residual(&rotation, source, target, atoms);
        if residual <= best_residual + slack {
            return Ok(rotation);
        }
    }
    let mut best_index = 0;
    for (offset, item) in minimizers.iter().enumerate().skip(1) {
        if item.3[0] > minimizers[best_index].3[0] {
            best_index = offset;
        }
    }
    Ok(minimizers[best_index].2)
}

fn unit_quaternion(vectors: &[[f64; 4]; 4], index: usize) -> Result<[f64; 4], SaddleError> {
    let mut quaternion = [
        vectors[0][index],
        vectors[1][index],
        vectors[2][index],
        vectors[3][index],
    ];
    if quaternion[0] < 0.0 {
        for component in &mut quaternion {
            *component = -*component;
        }
    }
    let norm = quaternion
        .iter()
        .map(|component| component * component)
        .sum::<f64>()
        .sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(SaddleError::NonFinite("rigid rotation"));
    }
    for component in &mut quaternion {
        *component /= norm;
    }
    Ok(quaternion)
}

fn rotation_from_quaternion(quaternion: [f64; 4]) -> Result<[[f64; 3]; 3], SaddleError> {
    let (q0, q1, q2, q3) = (quaternion[0], quaternion[1], quaternion[2], quaternion[3]);
    let rotation = [
        [
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
        ],
    ];
    if !rotation.iter().flatten().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("rigid rotation"));
    }
    Ok(rotation)
}

fn squared_residual(rotation: &[[f64; 3]; 3], source: &[f64], target: &[f64], atoms: usize) -> f64 {
    let mut acc = 0.0;
    for atom in 0..atoms {
        let point = [source[3 * atom], source[3 * atom + 1], source[3 * atom + 2]];
        for row in 0..3 {
            let mut mapped = 0.0;
            for (col, component) in point.iter().enumerate() {
                mapped += rotation[row][col] * component;
            }
            let delta = mapped - target[3 * atom + row];
            acc += delta * delta;
        }
    }
    acc
}

/// Root-mean-square distance of two centered clouds after the best
/// proper rotation of `moving` onto `reference`.
///
/// Both clouds hold `atoms` Cartesian triples and are centered by the
/// caller. The rotation is [`kabsch_rotation`], and the distance is the
/// residual of that placement, `sqrt(sum |R m_i - r_i|^2 / atoms)`. An
/// empty pair of clouds has distance zero.
pub fn kabsch_rmsd(reference: &[f64], moving: &[f64], atoms: usize) -> Result<f64, SaddleError> {
    let rotation = kabsch_rotation(moving, reference, atoms)?;
    if atoms == 0 {
        return Ok(0.0);
    }
    let residual = squared_residual(&rotation, moving, reference, atoms);
    if !residual.is_finite() {
        return Err(SaddleError::NonFinite("Kabsch distance"));
    }
    Ok((residual / atoms as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cloud(atoms: usize) -> Vec<f64> {
        let raw: Vec<f64> = (0..atoms)
            .flat_map(|i| {
                let t = i as f64 + 0.4;
                [0.3 * t, -0.17 * t * t, 0.11 * (t + 0.5) * (t - 1.0)]
            })
            .collect();
        centered(&raw, atoms)
    }

    fn centered(raw: &[f64], atoms: usize) -> Vec<f64> {
        let mut centre = [0.0; 3];
        for point in raw.chunks(3) {
            for axis in 0..3 {
                centre[axis] += point[axis] / atoms as f64;
            }
        }
        raw.chunks(3)
            .flat_map(|p| [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]])
            .collect()
    }

    /// Rodrigues rotation of every point about a unit `axis`.
    fn turn(points: &[f64], axis: [f64; 3], angle: f64) -> Vec<f64> {
        let (sin, cos) = angle.sin_cos();
        points
            .chunks(3)
            .flat_map(|p| {
                let dot = axis[0] * p[0] + axis[1] * p[1] + axis[2] * p[2];
                let cross = [
                    axis[1] * p[2] - axis[2] * p[1],
                    axis[2] * p[0] - axis[0] * p[2],
                    axis[0] * p[1] - axis[1] * p[0],
                ];
                [
                    p[0] * cos + cross[0] * sin + axis[0] * dot * (1.0 - cos),
                    p[1] * cos + cross[1] * sin + axis[1] * dot * (1.0 - cos),
                    p[2] * cos + cross[2] * sin + axis[2] * dot * (1.0 - cos),
                ]
            })
            .collect()
    }

    #[test]
    fn a_rotated_copy_has_zero_distance_and_a_proper_rotation() {
        let reference = cloud(5);
        let norm = (0.3_f64 * 0.3 + 0.5 * 0.5 + 0.8 * 0.8).sqrt();
        let axis = [0.3 / norm, -0.5 / norm, 0.8 / norm];
        for angle in [0.0, 0.4, 1.3, 2.9, 3.1] {
            let moving = turn(&reference, axis, angle);
            let rotation = kabsch_rotation(&moving, &reference, 5).unwrap();
            let det = rotation[0][0]
                * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
                - rotation[0][1]
                    * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
                + rotation[0][2]
                    * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
            assert!((det - 1.0).abs() < 1e-12, "angle {angle}: det {det}");
            let distance = kabsch_rmsd(&reference, &moving, 5).unwrap();
            assert!(distance < 1e-12, "angle {angle}: distance {distance}");
        }
    }

    /// Two atoms on `x` at `±1` against two atoms on `x` at `±2`: no
    /// rotation helps, each atom misses by 1, and the distance is 1.
    #[test]
    fn a_stretched_pair_keeps_its_stretch_as_the_distance() {
        let reference = [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let moving = [0.0, -2.0, 0.0, 0.0, 2.0, 0.0];
        let distance = kabsch_rmsd(&reference, &moving, 2).unwrap();
        assert!((distance - 1.0).abs() < 1e-12, "{distance}");
    }

    /// A mirror image is not reachable by a proper rotation, so a chiral
    /// cloud and its reflection stay a finite distance apart.
    #[test]
    fn a_mirror_image_is_not_superposed() {
        // `cloud` is planar (each coordinate is quadratic in one parameter),
        // and a planar set is its own mirror image up to a rotation. A cubic
        // term takes the points out of the plane, so this cloud is chiral.
        let raw: Vec<f64> = (0..5)
            .flat_map(|i| {
                let t = i as f64 + 0.4;
                [0.3 * t, -0.17 * t * t, 0.05 * t * t * t]
            })
            .collect();
        let reference = centered(&raw, 5);
        let mirrored: Vec<f64> = reference
            .chunks(3)
            .flat_map(|p| [p[0], p[1], -p[2]])
            .collect();
        let distance = kabsch_rmsd(&reference, &mirrored, 5).unwrap();
        assert!(distance > 1e-3, "{distance}");
        let rotation = kabsch_rotation(&mirrored, &reference, 5).unwrap();
        let det = rotation[0][0]
            * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
            - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
            + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
        assert!((det - 1.0).abs() < 1e-12, "det {det}");
    }

    #[test]
    fn the_distance_does_not_depend_on_the_length_scale() {
        let reference = cloud(4);
        let moving: Vec<f64> = turn(&reference, [0.0, 0.0, 1.0], 0.7)
            .iter()
            .enumerate()
            .map(|(i, value)| value + 0.05 * ((i * 7 % 5) as f64 - 2.0))
            .collect();
        let moving = centered(&moving, 4);
        let unit = kabsch_rmsd(&reference, &moving, 4).unwrap();
        assert!(unit > 1e-3);
        for scale in [1e-8, 1e-3, 1e3, 1e8] {
            let a: Vec<f64> = reference.iter().map(|v| v * scale).collect();
            let b: Vec<f64> = moving.iter().map(|v| v * scale).collect();
            let scaled = kabsch_rmsd(&a, &b, 4).unwrap();
            assert!(
                (scaled / scale - unit).abs() < 1e-9 * unit,
                "scale {scale}: {scaled}"
            );
        }
    }

    #[test]
    fn mismatched_clouds_are_refused() {
        assert!(matches!(
            kabsch_rotation(&[0.0; 6], &[0.0; 9], 2),
            Err(SaddleError::Shape(_))
        ));
        assert!(matches!(
            kabsch_rmsd(&[0.0; 6], &[0.0; 6], 3),
            Err(SaddleError::Shape(_))
        ));
        assert_eq!(kabsch_rmsd(&[], &[], 0).unwrap(), 0.0);
    }
}
