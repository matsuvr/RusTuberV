//! Shoulder-relative position response. Estimate planar velocity once per
//! accepted camera sample; integrate both position poles on the render clock.

use nalgebra::{Vector2, Vector3};
use vtuber_core::MonoTimeNs;
use vtuber_core::arm_tracking::{ArmImageLandmarks, ArmLandmarks};

const FAST_TAU_SEC: f32 = 0.020;
const VELOCITY_TAU_SEC: f32 = 0.080;
/// Seconds squared per squared calibrated arm length.
const SPEED_GAIN: f32 = 10.0;
/// Calibrated arm lengths per second below which planar response stays quiet.
const SPEED_DEAD_ZONE: f32 = 0.12;

/// Crossover time constant for fusing low-latency 2D deltas with Pose world XY.
/// High-frequency motion onset follows 2D; low-frequency absolute position and
/// scale converge strictly to Pose world.
const COMPLEMENTARY_TAU_SEC: f32 = 0.18;
/// Maximum capture-time gap (seconds) over which a 2D delta is integrated.
const COMPLEMENTARY_MAX_GAP_SEC: f32 = 0.25;
/// Calibration sample count for image-height-to-meters scale estimation.
const IMAGE_SCALE_CAPACITY: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Image2dSource {
    Hand,
    Pose,
}

/// Fixed median meters-per-image-height calibration, matching arm length calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ImageScaleCalibration {
    samples: [f32; IMAGE_SCALE_CAPACITY],
    count: usize,
    confirmed: Option<f32>,
}

impl ImageScaleCalibration {
    pub(super) const fn new() -> Self {
        Self {
            samples: [0.0; IMAGE_SCALE_CAPACITY],
            count: 0,
            confirmed: None,
        }
    }

    pub(super) const fn confirmed(self) -> Option<f32> {
        self.confirmed
    }

    pub(super) fn observe(&mut self, sample: Option<f32>) {
        if self.confirmed.is_some() || self.count >= IMAGE_SCALE_CAPACITY {
            return;
        }
        let Some(scale) = sample.filter(|s| s.is_finite() && (0.05..=5.0).contains(s)) else {
            return;
        };
        if let Some(slot) = self.samples.get_mut(self.count) {
            *slot = scale;
        }
        self.count += 1;
        if self.count == IMAGE_SCALE_CAPACITY {
            let mut sorted = self.samples;
            sorted.sort_by(f32::total_cmp);
            if let Some(median) = sorted.get(IMAGE_SCALE_CAPACITY / 2)
                && median.is_finite()
                && *median > 0.0
            {
                self.confirmed = Some(*median);
            }
        }
    }
}

/// Converts normalized image coordinates (top-left origin, +X right, +Y down)
/// into isotropic image-height units with canonical +Y up.
pub(super) fn isotropic_image_xy(point: [f32; 2], image_size: [u32; 2]) -> Option<Vector2<f32>> {
    let [width, height] = image_size;
    if width == 0 || height == 0 || !point.iter().all(|v| v.is_finite()) {
        return None;
    }
    let aspect = width as f32 / height as f32;
    Some(Vector2::new(point[0] * aspect, -point[1]))
}

/// Estimates meters per image height from matching Pose world and image arm links.
pub(super) fn measure_image_scale(
    arm: ArmLandmarks,
    image: ArmImageLandmarks,
    image_size: [u32; 2],
) -> Option<f32> {
    let q_shoulder = isotropic_image_xy(image.shoulder, image_size)?;
    let q_elbow = isotropic_image_xy(image.elbow, image_size)?;
    let q_wrist = isotropic_image_xy(image.wrist, image_size)?;
    let dq1 = q_elbow - q_shoulder;
    let dq2 = q_wrist - q_elbow;
    let denom = dq1.norm_squared() + dq2.norm_squared();
    if !denom.is_finite() || denom <= 1.0e-5 {
        return None;
    }
    let p_shoulder = Vector2::new(arm.shoulder.meters[0], -arm.shoulder.meters[1]);
    let p_elbow = Vector2::new(arm.elbow.meters[0], -arm.elbow.meters[1]);
    let p_wrist = Vector2::new(arm.wrist.meters[0], -arm.wrist.meters[1]);
    let num = dq1.dot(&(p_elbow - p_shoulder)) + dq2.dot(&(p_wrist - p_elbow));
    let scale = num / denom;
    (scale.is_finite() && (0.05..=5.0).contains(&scale)).then_some(scale)
}

/// Complementary filter fusing high-frequency 2D deltas with low-frequency Pose world XY.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct ComplementaryPlanarFusion {
    fused_xy: Option<Vector2<f32>>,
    previous_world_xy: Option<Vector2<f32>>,
    previous_2d: Option<(Image2dSource, Vector2<f32>)>,
    previous_time: Option<MonoTimeNs>,
}

impl ComplementaryPlanarFusion {
    pub(super) const fn new() -> Self {
        Self {
            fused_xy: None,
            previous_world_xy: None,
            previous_2d: None,
            previous_time: None,
        }
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(super) fn fuse(
        &mut self,
        world_xy: Vector2<f32>,
        image_rel: Option<(Image2dSource, Vector2<f32>)>,
        arm_units_per_height: Option<f32>,
        captured_at: MonoTimeNs,
        max_step: f32,
    ) -> Vector2<f32> {
        let Some(scale) = arm_units_per_height.filter(|s| s.is_finite() && *s > 0.0) else {
            self.reset();
            return world_xy;
        };
        let Some(prev_fused) = self.fused_xy else {
            self.fused_xy = Some(world_xy);
            self.previous_world_xy = Some(world_xy);
            self.previous_2d = image_rel;
            self.previous_time = Some(captured_at);
            return world_xy;
        };
        let dt = self
            .previous_time
            .filter(|&prev| captured_at > prev)
            .map(|prev| (captured_at.0 - prev.0) as f32 * 1e-9);
        let Some(dt) =
            dt.filter(|&dt| dt.is_finite() && dt > 0.0 && dt <= COMPLEMENTARY_MAX_GAP_SEC)
        else {
            self.fused_xy = Some(world_xy);
            self.previous_world_xy = Some(world_xy);
            self.previous_2d = image_rel;
            self.previous_time = Some(captured_at);
            return world_xy;
        };

        let delta = match (self.previous_2d, image_rel) {
            (Some((prev_src, prev_q)), Some((src, q))) if prev_src == src => {
                let candidate = (q - prev_q) * scale;
                (candidate.iter().all(|v| v.is_finite()) && candidate.norm() <= max_step)
                    .then_some(candidate)
            }
            _ => None,
        }
        .unwrap_or_else(|| {
            self.previous_world_xy
                .map_or_else(Vector2::zeros, |prev_world| world_xy - prev_world)
        });
        let alpha = (-dt / COMPLEMENTARY_TAU_SEC).exp();
        let fused = alpha * (prev_fused + delta) + (1.0 - alpha) * world_xy;
        let fused = if fused.iter().all(|v| v.is_finite()) {
            fused
        } else {
            world_xy
        };
        self.fused_xy = Some(fused);
        self.previous_world_xy = Some(world_xy);
        self.previous_2d = image_rel;
        self.previous_time = Some(captured_at);
        fused
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PlanarMotion {
    previous: Option<(Vector2<f32>, MonoTimeNs)>,
    velocity: Vector2<f32>,
}

impl PlanarMotion {
    fn observed(self, xy: Vector2<f32>, time: MonoTimeNs) -> Self {
        let velocity = match self.previous {
            Some((previous, captured)) if time > captured => {
                let dt = (time.0 - captured.0) as f32 * 1e-9;
                let alpha = -(-dt / VELOCITY_TAU_SEC).exp_m1();
                self.velocity + alpha * ((xy - previous) / dt - self.velocity)
            }
            Some(_) => return self,
            None => Vector2::zeros(),
        };
        Self {
            previous: Some((xy, time)),
            velocity,
        }
    }

    fn time_constant(self, quiet_tau: f32) -> f32 {
        let speed = (self.velocity.norm() - SPEED_DEAD_ZONE).max(0.0);
        (quiet_tau / (1.0 + SPEED_GAIN * speed * speed)).max(FAST_TAU_SEC)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ArmPositionSmoother {
    pub(super) position: Vector3<f32>,
    first_stage: Vector3<f32>,
    motion: PlanarMotion,
}

impl ArmPositionSmoother {
    pub(super) fn new(position: Vector3<f32>) -> Self {
        Self {
            position,
            first_stage: position,
            motion: PlanarMotion::default(),
        }
    }

    pub(super) fn observe(&mut self, target: Option<[f32; 3]>, time: MonoTimeNs) {
        self.motion = target.map_or_else(PlanarMotion::default, |[x, y, _]| {
            self.motion.observed(Vector2::new(x, y), time)
        });
    }

    pub(super) fn step(&mut self, target: Vector3<f32>, dt_sec: f32, quiet_tau: f32) {
        if dt_sec == 0.0 {
            return;
        }
        let planar_tau = self.motion.time_constant(quiet_tau);
        let time_constants = Vector3::new(planar_tau, planar_tau, quiet_tau);
        for (((position, first), target), tau) in self
            .position
            .iter_mut()
            .zip(self.first_stage.iter_mut())
            .zip(target.iter())
            .zip(time_constants.iter())
        {
            (*position, *first) = cascade_step(*position, *first, *target, dt_sec, *tau);
        }
    }
}

/// Exact held-target step of two equal first-order poles in series.
///
/// At fixed tau this is the existing critically damped response. Keeping the
/// two pole positions instead of a velocity lets tau change without inheriting
/// momentum from another bandwidth. The new output is a convex combination of
/// the old output, first pole and target: a held step cannot overshoot even
/// while its response returns to the quiet setting.
fn cascade_step(position: f32, first: f32, target: f32, dt: f32, tau: f32) -> (f32, f32) {
    let elapsed = dt / tau;
    let decay = (-elapsed).exp();
    let first_error = first - target;
    (
        target + (position - target + first_error * elapsed) * decay,
        target + first_error * decay,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::damped::VectorSpring;

    #[test]
    fn onset_stop_and_reversal_follow_camera_samples_at_each_render_rate() {
        for fps in [30, 60, 120] {
            for amplitude in [0.04, 0.4] {
                let mut actual = ArmPositionSmoother::new(Vector3::zeros());
                let mut quiet = VectorSpring::new(Vector3::zeros());
                for tick in 0..fps * 3 {
                    let sample = tick / (fps / 30);
                    let x = match sample {
                        0..=2 => 0.0,
                        3..=29 => amplitude,
                        _ => -amplitude,
                    };
                    let target = Vector3::new(x, 0.0, 0.02 * (sample as f32).sin());
                    if tick % (fps / 30) == 0 {
                        actual.observe(
                            Some(target.into()),
                            MonoTimeNs(sample as u64 * 1_000_000_000 / 30),
                        );
                    }
                    actual.step(target, 1.0 / fps as f32, 0.125);
                    quiet.step(target, 1.0 / fps as f32, 0.125);
                    if sample == 3 {
                        assert!(actual.position.x > 1.25 * quiet.position.x);
                    }
                    assert!(actual.position.x.abs() <= amplitude + 1e-6);
                    assert!((actual.position.z - quiet.position.z).abs() < 2e-6);
                }
                assert!((actual.position.x + amplitude).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn loss_breaks_velocity_but_retaining_a_sample_preserves_it() {
        let mut smoother = ArmPositionSmoother::new(Vector3::zeros());
        smoother.observe(Some([0.0; 3]), MonoTimeNs(0));
        smoother.observe(Some([0.1; 3]), MonoTimeNs(33_333_333));
        let moving = smoother.motion;
        assert!(moving.time_constant(0.125) < 0.125);
        smoother.step(Vector3::repeat(0.1), 1.0 / 60.0, 0.125);
        assert_eq!(smoother.motion, moving);
        smoother.observe(None, MonoTimeNs(66_666_667));
        smoother.observe(Some([-0.4; 3]), MonoTimeNs(99_999_999));
        assert_eq!(smoother.motion.time_constant(0.125), 0.125);
        smoother.observe(Some([-0.3; 3]), MonoTimeNs(133_333_333));
        assert!(smoother.motion.time_constant(0.125) < 0.125);
    }

    #[test]
    fn noise_during_sustained_motion_is_attenuated() {
        for fps in [30, 60, 120] {
            let mut clean = ArmPositionSmoother::new(Vector3::zeros());
            let mut noisy = clean;
            let mut input_energy = 0.0;
            let mut output_energy = 0.0;
            for tick in 0..fps * 2 {
                let sample = tick / (fps / 30);
                let t = sample as f32 / 30.0;
                let target = Vector3::new(0.6 * t, 0.0, 0.0);
                let noise = 0.008 * (std::f32::consts::TAU * 6.0 * t).sin()
                    + 0.004 * (std::f32::consts::TAU * 3.0 * t).cos();
                let measured = target + Vector3::new(noise, noise, 0.0);
                if tick % (fps / 30) == 0 {
                    let captured = MonoTimeNs(sample as u64 * 1_000_000_000 / 30);
                    clean.observe(Some(target.into()), captured);
                    noisy.observe(Some(measured.into()), captured);
                }
                clean.step(target, 1.0 / fps as f32, 0.125);
                noisy.step(measured, 1.0 / fps as f32, 0.125);
                if tick >= fps {
                    input_energy += (measured - target).norm_squared();
                    output_energy += (noisy.position - clean.position).norm_squared();
                }
            }
            assert!(
                output_energy < input_energy,
                "{fps} Hz: {output_energy} / {input_energy}"
            );
        }
    }

    #[test]
    fn zero_elapsed_time_keeps_both_poles_unchanged() {
        let mut actual = ArmPositionSmoother::new(Vector3::new(0.3, -0.2, 0.4));
        let before = actual;
        actual.step(Vector3::new(-0.2, 0.3, 0.4), 0.0, 0.125);
        assert_eq!(actual, before);
    }

    #[test]
    fn complementary_fusion_leads_lagged_world_and_eliminates_scale_bias() {
        let mut fusion = ComplementaryPlanarFusion::default();
        // True ramp from 0 to 0.5 over 0.3s, Pose world lagged by 80ms (2-3 frames),
        // 2D scale overestimated by +22%.
        let dt_ns = 33_333_333_u64;
        let truth = |t: f32| {
            if t < 0.2 {
                0.0
            } else if t < 0.5 {
                0.5 * (t - 0.2) / 0.3
            } else {
                0.5
            }
        };
        let mut fused_at_035 = 0.0;
        let mut world_at_035 = 0.0;
        let mut final_fused = 0.0;
        for step in 0..90 {
            let t = step as f32 / 30.0;
            let world_y = truth((t - 0.08).max(0.0));
            let image_y = truth(t) * 1.22; // +22% scale mismatch
            let out = fusion.fuse(
                Vector2::new(0.0, world_y),
                Some((Image2dSource::Hand, Vector2::new(0.0, image_y))),
                Some(1.0),
                MonoTimeNs(step as u64 * dt_ns),
                0.75,
            );
            if step == 11 {
                fused_at_035 = out.y;
                world_at_035 = world_y;
            }
            final_fused = out.y;
        }
        assert!(
            fused_at_035 > world_at_035 + 0.08,
            "2D delta must lead lagged world onset: fused={fused_at_035}, world={world_at_035}"
        );
        assert!(
            (final_fused - 0.5).abs() < 1.0e-3,
            "steady state must converge to Pose world despite +22% 2D scale bias: {final_fused}"
        );
    }

    #[test]
    fn complementary_fusion_ignores_source_switch_offset_and_large_2d_jumps() {
        let mut fusion = ComplementaryPlanarFusion::default();
        let world = Vector2::new(0.2, 0.3);
        let _ = fusion.fuse(
            world,
            Some((Image2dSource::Hand, Vector2::new(0.1, 0.1))),
            Some(1.0),
            MonoTimeNs(0),
            0.75,
        );
        // Switching from Hand 2D to Pose 2D with a large coordinate offset must not inject a spike.
        let switched = fusion.fuse(
            world,
            Some((Image2dSource::Pose, Vector2::new(0.4, -0.2))),
            Some(1.0),
            MonoTimeNs(33_333_333),
            0.75,
        );
        assert!((switched - world).norm() < 1.0e-6);

        // Same-source 2D teleport exceeding max_step is rejected.
        let jumped = fusion.fuse(
            world,
            Some((Image2dSource::Pose, Vector2::new(2.0, -0.2))),
            Some(1.0),
            MonoTimeNs(66_666_666),
            0.75,
        );
        assert!((jumped - world).norm() < 1.0e-6);

        // When 2D drops out, Pose world motion still passes through without adding lag.
        let moved_world = Vector2::new(0.25, 0.45);
        let dropped = fusion.fuse(moved_world, None, Some(1.0), MonoTimeNs(100_000_000), 0.75);
        assert!((dropped - moved_world).norm() < 1.0e-6);
    }
}
