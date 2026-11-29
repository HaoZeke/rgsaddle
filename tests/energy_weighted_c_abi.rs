//! `rgsaddle_energy_weighted_spring_ks` returns the constants of
//! `spring::energy_weighted_constants_from` and refuses bad arguments.
#![cfg(feature = "capi")]

use rgsaddle::capi::rgsaddle_energy_weighted_spring_ks;
use rgsaddle::capi::{RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, RGSADDLE_SHAPE};
use rgsaddle::spring::{EnergyReference, energy_weighted_constants_from};

#[test]
fn the_c_entry_matches_the_rust_rule_for_both_references() {
    let e = [0.0, 1.0, 3.0, 2.0];
    for (code, reference) in [
        (0, EnergyReference::HigherEndpoint),
        (1, EnergyReference::LowerEndpoint),
    ] {
        let mut ks = [0.0; 3];
        let rc = unsafe {
            rgsaddle_energy_weighted_spring_ks(e.as_ptr(), 4, 1.0, 10.0, code, ks.as_mut_ptr())
        };
        assert_eq!(rc, RGSADDLE_OK);
        let want =
            energy_weighted_constants_from(ndarray::ArrayView1::from(&e[..]), 1.0, 10.0, reference);
        assert_eq!(ks.to_vec(), want);
    }
}

#[test]
fn the_c_entry_refuses_bad_arguments() {
    let e = [0.0, 1.0, 0.0];
    let mut ks = [0.0; 2];
    let call = |n, kmin, kmax, r, ks: &mut [f64]| unsafe {
        rgsaddle_energy_weighted_spring_ks(e.as_ptr(), n, kmin, kmax, r, ks.as_mut_ptr())
    };
    assert_eq!(call(1, 1.0, 2.0, 0, &mut ks), RGSADDLE_SHAPE);
    assert_eq!(call(3, 2.0, 1.0, 0, &mut ks), RGSADDLE_INVALID_PARAMETER);
    assert_eq!(call(3, 0.0, 1.0, 0, &mut ks), RGSADDLE_INVALID_PARAMETER);
    assert_eq!(call(3, 1.0, 2.0, 2, &mut ks), RGSADDLE_INVALID_PARAMETER);
}
