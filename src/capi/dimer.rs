//! Dimer rotational force and trial angle (ABI minor 75).
//!
//! Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999),
//! doi:10.1063/1.480097. Heyden, Bell, and Keil, J. Chem. Phys. 123,
//! 224101 (2005), doi:10.1063/1.2104507.

use std::slice;

use ndarray::{Array2, ArrayView1, ArrayView2, ShapeBuilder};

use super::{RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, f64_len, status_of};
use crate::dimer::{dimer_rotational_force, dimer_trial_angle};

fn dimension(n: i64) -> Result<usize, i32> {
    if n < 1 {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    f64_len(&[n]).ok_or(RGSADDLE_INVALID_PARAMETER)
}

fn view<'a>(ptr: *const f64, n: usize) -> ArrayView1<'a, f64> {
    ArrayView1::from(unsafe { slice::from_raw_parts(ptr, n) })
}

fn load_basis(ptr: *const f64, n: usize, cols: i64) -> Result<Option<Array2<f64>>, i32> {
    if ptr.is_null() {
        return Ok(None);
    }
    if cols < 0 {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    let cols_us = usize::try_from(cols).map_err(|_| RGSADDLE_INVALID_PARAMETER)?;
    if cols_us == 0 {
        return Ok(Some(Array2::zeros((n, 0))));
    }
    let n_i64 = i64::try_from(n).map_err(|_| RGSADDLE_INVALID_PARAMETER)?;
    let len = f64_len(&[n_i64, cols]).ok_or(RGSADDLE_INVALID_PARAMETER)?;
    let raw = unsafe { slice::from_raw_parts(ptr, len) };
    let owned = ArrayView2::from_shape((n, cols_us).f(), raw)
        .map_err(|_| RGSADDLE_INVALID_PARAMETER)?
        .to_owned();
    Ok(Some(owned))
}

/// # Safety
/// `gradient_mid`, `gradient_image`, and `orient` each point at `n`
/// doubles. `variance` is null or `n` doubles. `basis` is null, or
/// `n * basis_cols` doubles in column-major order when `basis_cols` is
/// positive. `force_out` points at `n` doubles. A null required pointer
/// or a non-positive `n` is rejected before any read.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsaddle_dimer_rotational_force(
    n: i64,
    gradient_mid: *const f64,
    gradient_image: *const f64,
    orient: *const f64,
    separation: f64,
    variance: *const f64,
    basis: *const f64,
    basis_cols: i64,
    force_out: *mut f64,
) -> i32 {
    let Ok(n_us) = dimension(n) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    if gradient_mid.is_null() || gradient_image.is_null() || orient.is_null() || force_out.is_null()
    {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let basis = match load_basis(basis, n_us, basis_cols) {
        Ok(basis) => basis,
        Err(status) => return status,
    };
    let variance = if variance.is_null() {
        None
    } else {
        Some(view(variance, n_us))
    };
    match dimer_rotational_force(
        view(gradient_mid, n_us),
        view(gradient_image, n_us),
        view(orient, n_us),
        separation,
        variance,
        basis.as_ref().map(|columns| columns.view()),
    ) {
        Ok(force) => {
            unsafe {
                slice::from_raw_parts_mut(force_out, n_us)
                    .copy_from_slice(force.as_slice().unwrap());
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// Trial angle `0.5 * atan2(0.5 * norm, |C|)`.
///
/// A zero norm writes zero for every finite curvature, including a
/// zero curvature. A non-finite input is rejected and `angle_out` is
/// left untouched.
///
/// # Safety
/// `angle_out` is a live double or null. A null pointer is rejected
/// before a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_dimer_trial_angle(
    rotational_force_norm: f64,
    curvature: f64,
    angle_out: *mut f64,
) -> i32 {
    if angle_out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    match dimer_trial_angle(rotational_force_norm, curvature) {
        Ok(angle) => {
            unsafe { *angle_out = angle };
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}
