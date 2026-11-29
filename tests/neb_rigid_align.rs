//! Neighbour Kabsch fit on a free cluster.
//!
//! The reactant and product are minima of an analytic pair potential.
//! The saddle on the bond is known exactly. A rotated and translated
//! copy of the linear path is fitted back onto the first image before
//! the band steps.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsaddle::{
    AutoNeb, AutoNebTuning, BandConfig, BandSession, BandStatus, BandSurface, Cell, CiConfig,
    DynamicNeb, FreeEndConfig, SaddleError, SolidState, SpringKind, StringConfig, TangentKind,
    band_forces,
};

const K_SIDE: f64 = 8.0;
const R0: f64 = 1.2;
/// `W(1.5)` for `W(r) = ((r - 1) * (r - 2))^2`, with both side bonds at rest.
const BARRIER: f64 = 0.0625;

struct Cluster {
    rows: AtomicUsize,
}

impl BandSurface for Cluster {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.rows.fetch_add(positions.nrows(), Ordering::Relaxed);
        for (i, row) in positions.outer_iter().enumerate() {
            let (energy, gradient) = image_energy(row.as_slice().expect("image"));
            energies[i] = energy;
            for (k, g) in gradient.iter().enumerate() {
                gradients[(i, k)] = *g;
            }
        }
        Ok(())
    }
}

fn image_energy(row: &[f64]) -> (f64, [f64; 9]) {
    let mut grad = [0.0; 9];
    let (r01, d01) = pair(row, 0, 1);
    let well = (r01 - 1.0) * (r01 - 2.0);
    let energy_bond = well * well;
    add_pair(&mut grad, 0, 1, d01, r01, 2.0 * well * (2.0 * r01 - 3.0));
    let (r02, d02) = pair(row, 0, 2);
    let (r12, d12) = pair(row, 1, 2);
    let energy_side = 0.5 * K_SIDE * ((r02 - R0).powi(2) + (r12 - R0).powi(2));
    add_pair(&mut grad, 0, 2, d02, r02, K_SIDE * (r02 - R0));
    add_pair(&mut grad, 1, 2, d12, r12, K_SIDE * (r12 - R0));
    (energy_bond + energy_side, grad)
}

fn pair(row: &[f64], i: usize, j: usize) -> (f64, [f64; 3]) {
    let mut d = [0.0; 3];
    for k in 0..3 {
        d[k] = row[3 * j + k] - row[3 * i + k];
    }
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    (r, d)
}

fn add_pair(grad: &mut [f64; 9], i: usize, j: usize, d: [f64; 3], r: f64, dv_dr: f64) {
    let scale = dv_dr / r;
    for k in 0..3 {
        grad[3 * i + k] -= scale * d[k];
        grad[3 * j + k] += scale * d[k];
    }
}

fn triangle(rab: f64) -> [f64; 9] {
    let x = rab / 2.0;
    let h = (R0 * R0 - x * x).sqrt();
    [0.0, 0.0, 0.0, rab, 0.0, 0.0, x, h, 0.0]
}

fn interpolate(n: usize) -> Array2<f64> {
    let start = triangle(1.0);
    let end = triangle(2.0);
    Array2::from_shape_fn((n, 9), |(image, col)| {
        let t = image as f64 / (n - 1) as f64;
        (1.0 - t) * start[col] + t * end[col]
    })
}

fn axis() -> [f64; 3] {
    let v = [0.2_f64, -0.5, 0.8];
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

fn twist(band: &Array2<f64>) -> Array2<f64> {
    let mut out = band.clone();
    let k = axis();
    for image in 1..band.nrows() {
        let angle = 0.7 * image as f64;
        let shift = [0.3 * image as f64, -0.2 * image as f64, 0.4 * image as f64];
        let (c, s) = (angle.cos(), angle.sin());
        for atom in 0..3 {
            let base = 3 * atom;
            let p = [
                band[(image, base)],
                band[(image, base + 1)],
                band[(image, base + 2)],
            ];
            let dot = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
            let cross = [
                k[1] * p[2] - k[2] * p[1],
                k[2] * p[0] - k[0] * p[2],
                k[0] * p[1] - k[1] * p[0],
            ];
            for axis_i in 0..3 {
                out[(image, base + axis_i)] =
                    p[axis_i] * c + cross[axis_i] * s + k[axis_i] * dot * (1.0 - c) + shift[axis_i];
            }
        }
    }
    out
}

fn plain() -> BandConfig {
    BandConfig::default()
        .with_min_mode(None)
        .with_saddle_check(None)
        .with_climbing(CiConfig::always())
        .with_force_tol(1e-5)
        .with_max_move(0.1)
        .with_method(rgmin::Method::lbfgs_with_memory(10))
}

fn aligned() -> BandConfig {
    plain().with_remove_rotation_and_translation(true)
}

fn bonds(row: ArrayView1<f64>) -> [f64; 3] {
    let row: Vec<f64> = row.iter().copied().collect();
    [pair(&row, 0, 1).0, pair(&row, 0, 2).0, pair(&row, 1, 2).0]
}

fn centroid(row: ArrayView1<f64>) -> [f64; 3] {
    let mut c = [0.0; 3];
    for atom in 0..3 {
        for k in 0..3 {
            c[k] += row[3 * atom + k] / 3.0;
        }
    }
    c
}

struct Drive {
    status: BandStatus,
    barrier: f64,
    surface_rows: usize,
    steps: usize,
    counted_rows: usize,
}

fn drive(
    config: BandConfig,
    positions: Array2<f64>,
    max_steps: usize,
) -> Result<Drive, SaddleError> {
    let surface = Cluster {
        rows: AtomicUsize::new(0),
    };
    let mut session = BandSession::new(config, positions)?;
    let mut surface_rows = 0;
    let mut steps = 0;
    let mut report = session.step(&surface)?;
    surface_rows += report.surface_rows;
    steps += 1;
    while report.status == BandStatus::Running && steps < max_steps {
        report = session.step(&surface)?;
        surface_rows += report.surface_rows;
        steps += 1;
    }
    let mut energies = Array1::zeros(session.positions().nrows());
    let mut gradients = Array2::zeros(session.positions().dim());
    Cluster {
        rows: AtomicUsize::new(0),
    }
    .eval(session.positions(), &mut energies, &mut gradients)?;
    Ok(Drive {
        status: report.status,
        barrier: energies.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        surface_rows,
        steps,
        counted_rows: surface.rows.load(Ordering::Relaxed),
    })
}

#[test]
fn the_pair_gradient_matches_a_central_difference() {
    let mut x = triangle(1.4);
    x[8] += 0.05;
    x[3] -= 0.02;
    let (_, grad) = image_energy(&x);
    let h = 1e-6;
    for k in 0..9 {
        let mut plus = x;
        let mut minus = x;
        plus[k] += h;
        minus[k] -= h;
        let numerical = (image_energy(&plus).0 - image_energy(&minus).0) / (2.0 * h);
        assert!(
            (numerical - grad[k]).abs() < 1e-7,
            "component {k}: numerical {numerical} analytic {}",
            grad[k]
        );
    }
    assert!(image_energy(&triangle(1.0)).0.abs() < 1e-12);
    assert!(image_energy(&triangle(2.0)).0.abs() < 1e-12);
    assert!((image_energy(&triangle(1.5)).0 - BARRIER).abs() < 1e-12);
    let reference = interpolate(3);
    let rotated = twist(&reference);
    let session = BandSession::new(aligned(), rotated).unwrap();
    let fitted = session.positions();
    for (got, want) in centroid(fitted.row(1)).iter().zip(centroid(fitted.row(0))) {
        assert!(
            (got - want).abs() < 1e-8,
            "the fit must share the reactant centroid"
        );
    }
    for (got, want) in bonds(fitted.row(1)).iter().zip(bonds(reference.row(1))) {
        assert!(
            (got - want).abs() < 1e-8,
            "the fit must recover the reference bond"
        );
    }
    assert_fitted_window_is_stored();
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_fit_recovers_internal_geometry_and_the_caller_frame_force() {
    assert!(!BandConfig::default().remove_rotation_and_translation);
    let reference = interpolate(7);
    let rotated = twist(&reference);
    let session = BandSession::new(aligned(), rotated.clone()).unwrap();
    let fitted = session.positions();
    let origin = centroid(fitted.row(0));
    for image in 0..fitted.nrows() {
        if image == 0 {
            for k in 0..9 {
                assert_eq!(fitted[(0, k)], rotated[(0, k)]);
            }
        }
        let centre = centroid(fitted.row(image));
        for (got, want) in centre.iter().zip(origin) {
            assert!((got - want).abs() < 1e-8, "image {image} centroid");
        }
        let got = bonds(fitted.row(image));
        let want = bonds(reference.row(image));
        for k in 0..3 {
            assert!((got[k] - want[k]).abs() < 1e-8, "image {image} bond {k}");
        }
        let reference_centre = centroid(reference.row(image));
        for atom in 0..3 {
            for k in 0..3 {
                let got = fitted[(image, 3 * atom + k)] - centre[k];
                let want = reference[(image, 3 * atom + k)] - reference_centre[k];
                assert!(
                    (got - want).abs() < 1e-8,
                    "image {image} atom {atom} axis {k}"
                );
            }
        }
    }
    let surface = Cluster {
        rows: AtomicUsize::new(0),
    };
    let fitted_force = band_forces(&plain(), &surface, fitted, None).unwrap();
    let returned = band_forces(&aligned(), &surface, rotated.view(), None).unwrap();
    for (a, b) in returned.energies.iter().zip(fitted_force.energies.iter()) {
        assert!((a - b).abs() < 1e-9);
    }
    let source = [1.0, 0.2, -0.3, -0.4, 1.1, 0.5, 0.2, -0.6, 0.8];
    let turned: Vec<f64> = source.chunks(3).flat_map(|p| [-p[1], p[0], p[2]]).collect();
    let recovered = proper_rotation(&turned, &source);
    let quarter = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    for (row, (got_row, want_row)) in recovered.iter().zip(quarter).enumerate() {
        for (col, (got, want)) in got_row.iter().zip(want_row).enumerate() {
            assert!(
                (got - want).abs() < 1e-9,
                "reference rotation [{row}][{col}] {got} vs {want}"
            );
        }
    }
    let dof = 9;
    let mut component_gap = 0.0_f64;
    for image in 0..returned.tangents.nrows() {
        let band_row = image + 1;
        let moving: Vec<f64> = rotated.row(band_row).iter().copied().collect();
        let reference_row: Vec<f64> = fitted.row(band_row).iter().copied().collect();
        let rotation = proper_rotation(&moving, &reference_row);
        for atom in 0..3 {
            let mut fitted_atom = [0.0; 3];
            let mut got = [0.0; 3];
            for axis in 0..3 {
                let index = image * dof + 3 * atom + axis;
                fitted_atom[axis] = fitted_force.force[index];
                got[axis] = returned.force[index];
            }
            for row in 0..3 {
                let mut expect = 0.0;
                for col in 0..3 {
                    expect += rotation[col][row] * fitted_atom[col];
                }
                let delta = (got[row] - expect).abs();
                component_gap = component_gap.max(delta);
                assert!(
                    delta < 1e-8,
                    "image {image} atom {atom} axis {row}: got {} expect {expect}",
                    got[row]
                );
            }
        }
    }
    println!("caller_force_component_gap {component_gap:.6e}");
    let straight_force = band_forces(&plain(), &surface, reference.view(), None).unwrap();
    for (a, b) in returned.energies.iter().zip(straight_force.energies.iter()) {
        assert!((a - b).abs() < 1e-9);
    }
    let raw = band_forces(&plain(), &surface, rotated.view(), None).unwrap();
    let gap = (&raw.force - &returned.force).dot(&(&raw.force - &returned.force));
    assert!(
        gap > 1.0,
        "the rigid motion must change the band force, gap {gap}"
    );

    let untouched = BandSession::new(plain(), rotated).unwrap();
    let spread = centroid(untouched.positions().row(untouched.positions().nrows() - 1));
    assert!((spread[0] - origin[0]).abs() > 0.5);
}

/// The raw surface force, rotated back by the transpose of the fit,
/// matches a central difference of the caller-frame energy. The
/// projected NEB force is a different vector.
#[test]
fn the_rotated_surface_force_matches_the_caller_energy_derivative() {
    let mut band = interpolate(5);
    band[(2, 1)] += 0.15;
    band[(2, 4)] -= 0.08;
    band[(2, 8)] += 0.05;
    let rotated = twist(&band);
    let config = aligned()
        .with_climbing(None)
        .with_remove_translation(false)
        .with_string(StringConfig::default())
        .with_spring(SpringKind::Uniform { k: 0.0 });
    let surface = Cluster {
        rows: AtomicUsize::new(0),
    };
    let forces = band_forces(&config, &surface, rotated.view(), None).unwrap();
    let image = 2;
    let row: Vec<f64> = rotated.row(image).iter().copied().collect();
    let h = 1.0e-6;
    let mut gap = 0.0_f64;
    for k in 0..9 {
        let mut plus = row.clone();
        let mut minus = row.clone();
        plus[k] += h;
        minus[k] -= h;
        let deriv = (image_energy(&plus).0 - image_energy(&minus).0) / (2.0 * h);
        let force = forces.force[(image - 1) * 9 + k];
        gap = gap.max((force + deriv).abs());
    }
    println!("caller_energy_derivative_gap {gap:.6e}");
    assert!(gap < 1.0e-7, "caller energy derivative gap {gap}");
    assert!(
        forces.force.iter().any(|value| value.abs() > 1.0e-3),
        "the interior force should not vanish"
    );
}

#[test]
fn a_rotated_cluster_converges_to_the_analytic_barrier() {
    let reference = interpolate(7);
    let rotated = twist(&reference);
    let straight = drive(plain(), reference, 250).expect("straight band");
    let aligned_run = drive(aligned(), rotated.clone(), 250).expect("aligned band");
    let unaligned = drive(plain(), rotated, 500);
    println!(
        "force_calls_tip={} steps_tip={} barrier_tip={:.12e} status_tip={:?}",
        aligned_run.surface_rows, aligned_run.steps, aligned_run.barrier, aligned_run.status
    );
    println!(
        "force_calls_straight={} barrier_straight={:.12e} status_straight={:?}",
        straight.surface_rows, straight.barrier, straight.status
    );
    match &unaligned {
        Ok(run) => println!(
            "force_calls_base={} steps_base={} barrier_base={:.12e} status_base={:?}",
            run.surface_rows, run.steps, run.barrier, run.status
        ),
        Err(err) => println!("force_calls_base=error {err}"),
    }
    assert_eq!(straight.counted_rows, straight.surface_rows);
    assert_eq!(aligned_run.counted_rows, aligned_run.surface_rows);
    assert_eq!(straight.status, BandStatus::Converged);
    assert_eq!(aligned_run.status, BandStatus::Converged);
    assert!((straight.barrier - BARRIER).abs() < 1e-6);
    assert!((aligned_run.barrier - BARRIER).abs() < 1e-6);
}

#[test]
fn the_fit_is_refused_for_a_cell_a_solid_a_fixed_atom_a_free_end_and_two_atoms() {
    let images = interpolate(3);
    let needle = "remove_rotation_and_translation";
    let cell = Cell([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]);
    for (config, positions) in [
        (aligned().with_cell(cell), images.clone()),
        (
            aligned().with_solid(SolidState::new(vec![cell, cell, cell])),
            images.clone(),
        ),
        (
            aligned().with_fixed_atoms(vec![true, false, false]),
            images.clone(),
        ),
        (
            aligned().with_free_end(FreeEndConfig::default()),
            images.clone(),
        ),
        (aligned(), Array2::zeros((3, 6))),
        (aligned(), Array2::zeros((3, 3))),
    ] {
        match BandSession::new(config, positions) {
            Err(err) => {
                let text = err.to_string();
                assert!(text.contains(needle), "{text}");
            }
            Ok(_) => panic!("the rigid fit should have been refused"),
        }
    }
    let mut session = BandSession::new(aligned(), images.clone()).unwrap();
    let fixed = session
        .set_fixed_atoms(vec![false, true, false])
        .unwrap_err();
    assert!(fixed.to_string().contains(needle));
    let free = session
        .set_free_end(Some(FreeEndConfig::default()))
        .unwrap_err();
    assert!(free.to_string().contains(needle));
    session.set_free_end(None).unwrap();
}

#[test]
fn string_spline_and_dynamic_still_construct_with_the_fit() {
    let reference = interpolate(5);
    let positions = twist(&reference);
    let config = aligned();
    for session in [
        BandSession::new(
            config.clone().with_string(StringConfig::default()),
            positions.clone(),
        )
        .unwrap(),
        BandSession::new(
            config.clone().with_tangent(TangentKind::Spline),
            positions.clone(),
        )
        .unwrap(),
        BandSession::new(
            config.with_dynamic(DynamicNeb::default()),
            positions.clone(),
        )
        .unwrap(),
    ] {
        let fitted = session.positions();
        for (got, want) in centroid(fitted.row(2)).iter().zip(centroid(fitted.row(0))) {
            assert!(
                (got - want).abs() < 1e-8,
                "the fit must place image 2 on image 0"
            );
        }
        for (got, want) in bonds(fitted.row(2)).iter().zip(bonds(reference.row(2))) {
            assert!((got - want).abs() < 1e-8, "the fit must keep the bonds");
        }
    }
    assert_fitted_window_is_stored();
}

/// Gradient is zero. The energy is the first coordinate, which a rigid
/// motion changes, so a fitted image and its unfitted input disagree.
struct CoordinateSum;

impl BandSurface for CoordinateSum {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        gradients.fill(0.0);
        for (image, row) in positions.outer_iter().enumerate() {
            energies[image] = row[0];
        }
        Ok(())
    }
}

fn window_band(base: &BandConfig, n_images: usize, force_tol: f64) -> BandConfig {
    let k = match &base.spring {
        SpringKind::Uniform { k } => *k,
        _ => panic!("the fixture uses a uniform spring"),
    };
    base.clone()
        .with_force_tol(force_tol)
        .with_climbing(None)
        .with_autoneb(None)
        .with_min_mode(None)
        .with_zoom(None)
        .with_saddle_check(None)
        .with_spring(SpringKind::Weighted {
            ks: vec![k; n_images - 1],
        })
}

fn max_abs(left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
}

fn energies_match_the_stored_images(search: &AutoNeb, surface: &impl BandSurface) {
    let positions = search.positions();
    let mut energies = Array1::zeros(positions.nrows());
    let mut gradients = Array2::zeros(positions.dim());
    surface
        .eval(positions, &mut energies, &mut gradients)
        .unwrap();
    for (index, (stored, fresh)) in search.energies().iter().zip(energies.iter()).enumerate() {
        let stored = stored.expect("stored energy");
        assert!(
            (stored - fresh).abs() < 1e-9,
            "image {index}: stored {stored} fresh {fresh}"
        );
    }
}

#[test]
fn autoneb_stores_the_fitted_band_the_session_optimized() {
    let input = twist(&interpolate(5));
    let tuning = AutoNebTuning::default()
        .with_n_simul(3)
        .with_n_max(5)
        .with_climb(false);
    let config = aligned()
        .with_spring(SpringKind::Uniform { k: 0.0 })
        .with_autoneb(tuning);
    let mut search = AutoNeb::new(config.clone(), input.clone()).unwrap();
    let report = search.run(&CoordinateSum).unwrap();
    assert_eq!(report.status, BandStatus::Converged);
    assert_eq!(report.iteration, 1);
    assert_eq!(report.surface_rows, 5);
    assert_eq!(report.n_images, 5);

    let mut session =
        BandSession::new(window_band(&config, 5, tuning_force()), input.clone()).unwrap();
    let step = session.step(&CoordinateSum).unwrap();
    assert_eq!(step.status, BandStatus::Converged);

    let stored = search.positions();
    let optimized = session.positions();
    let mut session_gap = 0.0_f64;
    for image in 0..stored.nrows() {
        let gap = max_abs(stored.row(image), optimized.row(image));
        session_gap = session_gap.max(gap);
        assert!(
            gap < 1e-12,
            "image {image} differs from the session by {gap}"
        );
    }
    let product_gap = max_abs(stored.row(4), input.row(4));
    println!(
        "flat_rows={} flat_steps={} product_gap_vs_input={:.6} session_gap={:.3e}",
        report.surface_rows, report.iteration, product_gap, session_gap
    );
    assert!(product_gap > 1.0, "product gap {product_gap}");
    assert_eq!(max_abs(stored.row(0), input.row(0)), 0.0);
    energies_match_the_stored_images(&search, &CoordinateSum);
}

fn tuning_force() -> f64 {
    AutoNebTuning::default().local_force_tol
}

#[test]
fn autoneb_without_the_fit_keeps_both_endpoints() {
    let input = twist(&interpolate(5));
    let tuning = AutoNebTuning::default()
        .with_n_simul(3)
        .with_n_max(5)
        .with_climb(false);
    let config = plain()
        .with_spring(SpringKind::Uniform { k: 0.0 })
        .with_autoneb(tuning);
    let mut search = AutoNeb::new(config, input.clone()).unwrap();
    let report = search.run(&CoordinateSum).unwrap();
    assert_eq!(report.status, BandStatus::Converged);
    assert_eq!(max_abs(search.positions().row(0), input.row(0)), 0.0);
    assert_eq!(max_abs(search.positions().row(4), input.row(4)), 0.0);
    energies_match_the_stored_images(&search, &CoordinateSum);
}

#[test]
fn autoneb_cluster_path_matches_the_fitted_session() {
    let input = twist(&interpolate(5));
    let force_tol = tuning_force();
    let max_steps = AutoNebTuning::default().local_max_steps;
    let tuning = AutoNebTuning::default()
        .with_n_simul(3)
        .with_n_max(5)
        .with_climb(false)
        .with_local_force_tol(force_tol)
        .with_local_max_steps(max_steps);
    let config = aligned().with_autoneb(tuning);
    let surface = Cluster {
        rows: AtomicUsize::new(0),
    };
    let mut search = AutoNeb::new(config.clone(), input.clone()).unwrap();
    let report = search.run(&surface).unwrap();
    assert_eq!(report.status, BandStatus::Converged);

    let session_surface = Cluster {
        rows: AtomicUsize::new(0),
    };
    let mut session = BandSession::new(window_band(&config, 5, force_tol), input.clone()).unwrap();
    let mut steps = 0usize;
    let mut step = session.step(&session_surface).unwrap();
    steps += 1;
    while step.status == BandStatus::Running && steps < max_steps {
        step = session.step(&session_surface).unwrap();
        steps += 1;
    }
    assert_eq!(step.status, BandStatus::Converged);
    let mut session_gap = 0.0_f64;
    let mut worst_image = 0usize;
    for image in 0..search.positions().nrows() {
        let gap = max_abs(
            search.positions().row(image),
            session.positions().row(image),
        );
        if gap > session_gap {
            session_gap = gap;
            worst_image = image;
        }
    }
    let product_gap = max_abs(search.positions().row(4), input.row(4));
    println!(
        "cluster_rows={} cluster_steps={} session_steps={} session_gap={:.6e} worst_image={} product_gap={:.6e}",
        report.surface_rows, report.iteration, steps, session_gap, worst_image, product_gap
    );
    assert!(
        session_gap < 1e-8,
        "image {worst_image} differs from the session by {session_gap}"
    );
    assert!(product_gap > 1.0, "product gap {product_gap}");
    energies_match_the_stored_images(&search, &surface);
    assert_fitted_window_is_stored();
}

#[test]
fn set_positions_leaves_the_band_unchanged_when_the_fit_fails() {
    let mut session = BandSession::new(aligned(), interpolate(4)).unwrap();
    let surface = Cluster {
        rows: AtomicUsize::new(0),
    };
    session.step(&surface).unwrap();
    let before = session.positions().to_owned();
    let iteration = session.iteration();
    let stored = session.evaluation().expect("the step stored an evaluation");
    let scaled = before.mapv(|value| value * 1e200);
    let err = session.set_positions(scaled).unwrap_err();
    assert!(
        err.to_string().contains("quaternion"),
        "unexpected error: {err}"
    );
    let mut worst = 0.0_f64;
    for (got, want) in session.positions().iter().zip(before.iter()) {
        worst = worst.max((got - want).abs());
    }
    println!("set_positions_err_gap {worst:.6e} err {err}");
    for (got, want) in session.positions().iter().zip(before.iter()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    assert_eq!(session.iteration(), iteration);
    let kept = session
        .evaluation()
        .expect("the failed replacement must keep the evaluation");
    for (got, want) in kept.energies.iter().zip(stored.energies.iter()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    for (got, want) in kept.gradients.iter().zip(stored.gradients.iter()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    for (got, want) in kept.projected.iter().zip(stored.projected.iter()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

/// The first LBFGS step evaluates the surface twice. The following
/// call is the first evaluation of the next step, after that step's
/// neighbour fit. Failing the literal second call stays inside the
/// first step, whose fit wrote nothing.
struct FailOnNextStep {
    calls: AtomicUsize,
}

impl BandSurface for FailOnNextStep {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        if call == 2 {
            return Err(SaddleError::Surface("probe surface failed".into()));
        }
        gradients.fill(0.0);
        for (image, row) in positions.outer_iter().enumerate() {
            energies[image] = row[0];
            gradients[(image, 0)] = 1.0;
        }
        Ok(())
    }
}

#[test]
fn a_surface_error_leaves_the_positions_from_before_that_step() {
    let mut session = BandSession::new(aligned(), twist(&interpolate(5))).unwrap();
    let surface = FailOnNextStep {
        calls: AtomicUsize::new(0),
    };
    let first = session
        .step(&surface)
        .expect("the first step evaluates twice");
    assert_eq!(surface.calls.load(Ordering::Relaxed), 2);
    println!("surface_error_first_rows {}", first.surface_rows);
    let before = session.positions().to_owned();
    let err = session.step(&surface).unwrap_err();
    assert!(
        err.to_string().contains("probe surface failed"),
        "unexpected error: {err}"
    );
    assert_eq!(surface.calls.load(Ordering::Relaxed), 3);
    let mut worst = 0.0_f64;
    for (got, want) in session.positions().iter().zip(before.iter()) {
        worst = worst.max((got - want).abs());
    }
    println!("surface_error_position_gap {worst:.6e}");
    for (got, want) in session.positions().iter().zip(before.iter()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[test]
fn a_short_band_still_refuses_a_cell_a_solid_and_a_fixed_atom() {
    let images = interpolate(2);
    let cell = Cell([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]);
    let surface = Cluster {
        rows: AtomicUsize::new(0),
    };
    let needle = "remove_rotation_and_translation";
    for config in [
        aligned().with_cell(cell),
        aligned().with_solid(SolidState::new(vec![cell, cell])),
        aligned().with_fixed_atoms(vec![true, false, false]),
    ] {
        let err = band_forces(&config, &surface, images.view(), None).unwrap_err();
        let text = err.to_string();
        assert!(text.contains(needle), "{text}");
    }
}

fn assert_fitted_window_is_stored() {
    let input = twist(&interpolate(5));
    let tuning = AutoNebTuning::default()
        .with_n_simul(3)
        .with_n_max(5)
        .with_climb(false);
    let config = aligned()
        .with_spring(SpringKind::Uniform { k: 0.0 })
        .with_autoneb(tuning);
    let mut search = AutoNeb::new(config.clone(), input.clone()).unwrap();
    let report = search.run(&CoordinateSum).unwrap();
    assert_eq!(report.status, BandStatus::Converged);
    let mut session =
        BandSession::new(window_band(&config, 5, tuning_force()), input.clone()).unwrap();
    let step = session.step(&CoordinateSum).unwrap();
    assert_eq!(step.status, BandStatus::Converged);
    let product_gap = max_abs(search.positions().row(4), input.row(4));
    assert!(product_gap > 1.0, "product gap {product_gap}");
    let session_gap = max_abs(search.positions().row(4), session.positions().row(4));
    assert!(
        session_gap < 1e-12,
        "stored product differs from the session by {session_gap}"
    );
}

/// Proper rotation taking centered `moving` onto centered `reference`.
#[allow(clippy::needless_range_loop)]
fn proper_rotation(moving: &[f64], reference: &[f64]) -> [[f64; 3]; 3] {
    let atoms = moving.len() / 3;
    let mut moving_centre = [0.0; 3];
    let mut reference_centre = [0.0; 3];
    for atom in 0..atoms {
        for axis in 0..3 {
            moving_centre[axis] += moving[3 * atom + axis];
            reference_centre[axis] += reference[3 * atom + axis];
        }
    }
    let scale = 1.0 / atoms as f64;
    for axis in 0..3 {
        moving_centre[axis] *= scale;
        reference_centre[axis] *= scale;
    }
    let mut covariance = [[0.0; 3]; 3];
    for atom in 0..atoms {
        let mut source = [0.0; 3];
        let mut target = [0.0; 3];
        for axis in 0..3 {
            source[axis] = moving[3 * atom + axis] - moving_centre[axis];
            target[axis] = reference[3 * atom + axis] - reference_centre[axis];
        }
        for row in 0..3 {
            for col in 0..3 {
                covariance[row][col] += target[row] * source[col];
            }
        }
    }
    let mut gram = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            for k in 0..3 {
                gram[row][col] += covariance[k][row] * covariance[k][col];
            }
        }
    }
    let (vectors, values) = sym_eig3(gram);
    let mut order = [0_usize, 1, 2];
    order.sort_by(|&left, &right| values[right].total_cmp(&values[left]));
    let mut right = [[0.0; 3]; 3];
    let mut singular = [0.0; 3];
    for (column, &index) in order.iter().enumerate() {
        singular[column] = values[index].max(0.0).sqrt();
        for row in 0..3 {
            right[row][column] = vectors[row][index];
        }
    }
    if singular[0] == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let mut left = [[0.0; 3]; 3];
    for column in 0..2 {
        if singular[column] <= 1e-14 * singular[0] {
            continue;
        }
        for row in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += covariance[row][k] * right[k][column];
            }
            left[row][column] = acc / singular[column];
        }
    }
    let left_cross = cross(
        [left[0][0], left[1][0], left[2][0]],
        [left[0][1], left[1][1], left[2][1]],
    );
    let right_cross = cross(
        [right[0][0], right[1][0], right[2][0]],
        [right[0][1], right[1][1], right[2][1]],
    );
    for row in 0..3 {
        left[row][2] = left_cross[row];
        right[row][2] = right_cross[row];
    }
    let mut rotation = matmul_transpose(left, right);
    if det3(rotation) < 0.0 {
        for row in 0..3 {
            left[row][2] = -left[row][2];
        }
        rotation = matmul_transpose(left, right);
    }
    rotation
}

#[allow(clippy::needless_range_loop)]
fn matmul_transpose(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            for k in 0..3 {
                out[row][col] += left[row][k] * right[col][k];
            }
        }
    }
    out
}

fn det3(matrix: [[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn sym_eig3(mut matrix: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3]) {
    let mut vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        for p in 0..3 {
            for q in (p + 1)..3 {
                let off = matrix[p][q];
                if off.abs() <= 1e-300 {
                    continue;
                }
                let theta = (matrix[q][q] - matrix[p][p]) / (2.0 * off);
                let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut matrix {
                    let left = row[p];
                    let right = row[q];
                    row[p] = c * left - s * right;
                    row[q] = s * left + c * right;
                }
                let mut row_p = matrix[p];
                let mut row_q = matrix[q];
                for index in 0..3 {
                    let left = row_p[index];
                    let right = row_q[index];
                    row_p[index] = c * left - s * right;
                    row_q[index] = s * left + c * right;
                }
                matrix[p] = row_p;
                matrix[q] = row_q;
                for row in &mut vectors {
                    let left = row[p];
                    let right = row[q];
                    row[p] = c * left - s * right;
                    row[q] = s * left + c * right;
                }
            }
        }
    }
    (vectors, [matrix[0][0], matrix[1][1], matrix[2][2]])
}
