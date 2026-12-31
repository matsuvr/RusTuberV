//! Shoulder-relative motion. Only real camera samples update the velocity.
//! Sample the endpoint of the display segment without feeding it back.

use nalgebra::{UnitQuaternion, Vector2, Vector3};
use vtuber_core::MonoTimeNs;
use vtuber_core::arm_tracking::{ArmImageLandmarks, ArmTrackingTarget};

// During a sweep the solver already interpolates a camera interval. Let
// the position reach most of a deliberate step in that same interval.
const FAST_TAU_SEC: f32 = 0.008;
// A projected wrist includes a forecast. Give the two poles time to
// absorb changes in that forecast even during fast screen motion.
const IMAGE_TAU_SEC: f32 = 0.024;
// Monocular depth is less certain than motion in the image plane.
const FAST_DEPTH_TAU_SEC: f32 = 0.018;
const VELOCITY_TAU_SEC: f32 = 0.080;
const MAX_SAMPLE_GAP_SEC: f32 = 2.0 / 30.0;
/// Seconds squared per squared calibrated arm length.
const SPEED_GAIN: f32 = 10.0;
/// Calibrated arm lengths per second below which planar response stays quiet.
const SPEED_DEAD_ZONE: f32 = 0.12;
/// Velocity uncertainty tolerated when extrapolating a camera sample.
const QUIET_RATE: f32 = 0.32;

/// Same-frame projections relative to the shoulder. Only the pose model
/// locates joints, so detecting or losing fingers cannot shift the wrist.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProjectedArm {
    upper: Vector2<f32>,
    lower: Vector2<f32>,
    pub(super) distinct_wrist: bool,
}

impl ProjectedArm {
    pub(super) fn from_image(
        pose: ArmImageLandmarks,
        opposite: Option<ArmImageLandmarks>,
        size: [u32; 2],
    ) -> Option<Self> {
        let [width, height] = size;
        if width == 0 || height == 0 {
            return None;
        }
        let project = |[x, y]: [f32; 2]| Vector2::new(x * width as f32, -y * height as f32);
        let wrist = project(pose.wrist);
        let elbow = project(pose.elbow);
        let upper = elbow - project(pose.shoulder);
        let lower = wrist - elbow;
        let longest = upper.norm_squared().max(lower.norm_squared());
        if !(upper.norm_squared() + lower.norm_squared()).is_finite() || longest <= 0.0 {
            return None;
        }
        // Hidden arms can duplicate the visible wrist. Require a quarter of
        // the longer projected link between wrists, including in side views.
        let distinct_wrist = pose.wrist.iter().all(|v| (0.0..=1.0).contains(v))
            && opposite.is_some_and(|other| {
                let distance = (project(other.wrist) - wrist).norm_squared();
                distance.is_finite() && distance > longest / 16.0
            });
        Some(Self {
            upper,
            lower,
            distinct_wrist,
        })
    }

    /// Fit one camera scale to both links. The image gives the directions
    /// immediately, the world observation gives foreshortening and signed
    /// depth. Reproject each link onto its measured length before IK.
    pub(super) fn align(self, target: &mut ArmTrackingTarget) {
        let upper = Vector3::from(target.elbow_pole);
        let lower = Vector3::from(target.wrist) - upper;
        let scale = ((upper.xy().norm_squared() + lower.xy().norm_squared())
            / (self.upper.norm_squared() + self.lower.norm_squared()))
        .sqrt();
        let fit = |image: Vector2<f32>, world: Vector3<f32>| {
            let ray = (image * scale).push(world.z);
            ray.try_normalize(f32::EPSILON)
                .map_or(world, |v| v * world.norm())
        };
        let elbow = fit(self.upper, upper);
        let mut forearm = fit(self.lower, lower);
        // Foreshortening can fold two valid 3D links back onto one another
        // in the image. Transport the measured bend with the upper arm in
        // that case. The caller still checks both the raw and fitted chain.
        if !super::coherent_links(elbow, forearm)
            && let Some(turn) = UnitQuaternion::rotation_between(&upper, &elbow)
        {
            forearm = turn * lower;
        }
        target.elbow_pole = elbow.into();
        target.wrist = (elbow + forearm).into();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PlanarMotion {
    previous: Option<(Vector2<f32>, MonoTimeNs)>,
    velocity: Vector2<f32>,
    last_rate: Vector2<f32>,
    bias: Vector2<f32>,
    power: Vector2<f32>,
    trend: Vector2<f32>,
}

impl PlanarMotion {
    fn observed(self, xy: Vector2<f32>, time: MonoTimeNs) -> Self {
        let mut next = Self {
            previous: Some((xy, time)),
            ..Self::default()
        };
        match self.previous {
            Some((previous, captured)) if time > captured => {
                let dt = (time.0 - captured.0) as f32 * 1e-9;
                if dt > MAX_SAMPLE_GAP_SEC {
                    return next;
                }
                let alpha = -(-dt / VELOCITY_TAU_SEC).exp_m1();
                let sample = (xy - previous) / dt;
                // (measurement - constant-velocity forecast) / elapsed time.
                // Work in arm lengths per second even when a frame is skipped.
                let error = sample - self.velocity;
                next.velocity = self.velocity + alpha * error;
                next.last_rate = sample;

                // The signed mean survives repeated underprediction. Opposite
                // errors cancel there but still contribute to the second moment.
                next.bias = self.bias + alpha * (error - self.bias);
                next.power = self.power + alpha * (error.component_mul(&error) - self.power);

                let mean = (sample + self.last_rate) * 0.5;
                let sweep = next.velocity * 0.35 + mean * 0.65;
                let speed = sweep.norm();
                if speed > 0.4 && self.last_rate.norm_squared() > 0.0 {
                    // Discount the noisy axis without rotating a resolved
                    // sweep. Only the sustained speed can add lead; the
                    // latest sample can still brake it on the first turn.
                    let v2 = next.velocity.component_mul(&next.velocity);
                    let bias2 = next.bias.component_mul(&next.bias);
                    let coherent = v2 + bias2;
                    let noise = (next.power - bias2).map(|v| v.clamp(0.0, 1.0));
                    let confidence = coherent
                        .component_div(&(coherent + noise + Vector2::repeat(QUIET_RATE.powi(2))))
                        .map(|v| (1.75 * v).min(1.0));
                    let direction = sweep / speed;
                    let continuing = direction.dot(&sample).min(direction.dot(&mean));
                    let sustained =
                        direction.dot(&next.velocity.component_mul(&confidence)) - QUIET_RATE;
                    let rate = speed.min(1.8 * sustained).min(1.5 * continuing);
                    next.trend = direction * rate.max(0.0);
                }
            }
            Some(_) => return self,
            None => {}
        }
        next
    }

    fn time_constant(self, quiet_tau: f32) -> f32 {
        // Persistent errors open the position filter on acceleration.
        // Limit the noise discount to the quiet band: a large reversal
        // also has high variance and must reach the fast response.
        let bias2 = self.bias.norm_squared();
        let variance = (self.power.sum() - bias2).max(0.0);
        let adjustment = (0.4 * (bias2 - variance)).clamp(-QUIET_RATE.powi(2), QUIET_RATE.powi(2));
        let speed = ((self.velocity.norm_squared() + adjustment).max(0.0).sqrt() - SPEED_DEAD_ZONE)
            .max(0.0);
        (quiet_tau / (1.0 + SPEED_GAIN * speed * speed)).max(FAST_TAU_SEC)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ArmPositionSmoother {
    position: Vector3<f32>,
    first_stage: Vector3<f32>,
    motion: PlanarMotion,
    remaining_sec: f32,
    segment_tau: Option<f32>,
    lead: Vector2<f32>,
    image: Option<(Vector2<f32>, Vector2<f32>)>,
    before_gap: Option<(Vector2<f32>, MonoTimeNs, Vector2<f32>)>,
}

impl ArmPositionSmoother {
    pub(super) fn new(position: Vector3<f32>) -> Self {
        Self {
            position,
            first_stage: position,
            motion: PlanarMotion::default(),
            remaining_sec: 0.0,
            segment_tau: None,
            lead: Vector2::zeros(),
            before_gap: None,
            image: None,
        }
    }

    pub(super) fn observe(&mut self, target: Option<[f32; 3]>, time: MonoTimeNs) {
        self.before_gap = None;
        self.image = None;
        self.lead = Vector2::zeros();
        self.remaining_sec = if target.is_some() { 1.0 / 30.0 } else { 0.0 };
        self.segment_tau = None;
        self.motion = target.map_or_else(PlanarMotion::default, |[x, y, _]| {
            self.motion.observed(Vector2::new(x, y), time)
        });
    }

    /// Track displacement in the camera plane. Changing monocular depth
    /// changes the scale of a projected link, even with a stationary wrist.
    /// Use one scale for the pixel difference and let the measured 3D
    /// position correct drift over the next few samples.
    pub(super) fn observe_wrist(
        &mut self,
        target: Option<ArmTrackingTarget>,
        projection: Option<ProjectedArm>,
        time: MonoTimeNs,
    ) {
        let Some((arm, view)) = target.zip(projection) else {
            // Clear the active velocity. Only a new camera measurement can
            // use the incoming direction to confirm a short continuation.
            let history = self.before_gap.or_else(|| {
                self.image?;
                let (xy, captured) = self.motion.previous?;
                Some((xy, captured, self.motion.last_rate))
            });
            self.observe(target.map(|a| a.wrist), time);
            if target.is_none() {
                self.before_gap = history;
                // The measured upper arm carried the last forearm. Sample
                // both filters at the same camera deadline, without giving
                // the missing wrist any image velocity of its own.
                if projection.is_some() {
                    self.remaining_sec = 1.0 / 30.0;
                }
            }
            return;
        };
        let pixel = view.upper + view.lower;
        let wrist = Vector3::from(arm.wrist);
        if let Some((previous, captured, incoming)) = self.before_gap {
            self.observe(Some(arm.wrist), time);
            let xy = wrist.xy();
            self.image = Some((pixel, xy));
            if time > captured && time.0 - captured.0 <= 150_000_000 {
                // A gap is not one camera tick. Use the mean speed to open
                // the filter, but predict only the confirmed forward part.
                let dt = (time.0 - captured.0) as f32 * 1e-9;
                let chord = (xy - previous) / dt;
                let agreement = (incoming.dot(&chord)
                    / (chord.norm_squared() + QUIET_RATE.powi(2)))
                .clamp(0.0, 1.0);
                self.motion.velocity = chord.cap_magnitude(4.0) * 0.5;
                self.motion.last_rate = chord.cap_magnitude(3.0) * agreement;
                // Restart only the part of the trajectory that both sides
                // of the gap confirm. A turn keeps zero forward velocity.
                // Discount the extra lead by the squared interval since
                // the last sighting: acceleration error grows with dt².
                let coherence = (2.0 * incoming.dot(&chord)
                    / (incoming.norm_squared() + chord.norm_squared() + QUIET_RATE.powi(2)))
                .clamp(0.0, 1.0);
                let extra = 0.65 * coherence.powi(4) / (30.0 * dt).max(1.0).powi(2);
                self.motion.trend = self.motion.last_rate.cap_magnitude(0.55 + extra);
            }
            return;
        }
        let elbow = Vector3::from(arm.elbow_pole);
        let estimate = if let Some(((last_pixel, last_xy), (_, captured))) =
            self.image.zip(self.motion.previous)
            && time > captured
            && (time.0 - captured.0) as f32 * 1e-9 <= MAX_SAMPLE_GAP_SEC
        {
            let dt = (time.0 - captured.0) as f32 * 1e-9;
            let scale = ((elbow.xy().norm_squared() + (wrist - elbow).xy().norm_squared())
                / (view.upper.norm_squared() + view.lower.norm_squared()))
            .sqrt();
            let travel = (pixel - last_pixel) * scale;
            let projected = last_xy + travel;
            let correction = projected - wrist.xy();
            let confidence = (-dt / VELOCITY_TAU_SEC).exp();
            let fitted =
                wrist.xy() + correction * (confidence * 0.14 / correction.norm().hypot(0.14));
            // A depth refit can move the wrist against a continuing sweep.
            // Bound that opposing component by the observed displacement.
            let drift = fitted - projected;
            let opposing = -travel.dot(&drift);
            if opposing > travel.norm_squared() && self.motion.velocity.dot(&travel) > 0.0 {
                projected + drift * (0.5 * travel.norm_squared() / opposing)
            } else {
                fitted
            }
        } else {
            wrist.xy()
        };
        let incoming = self.motion.last_rate;
        self.observe(Some([estimate.x, estimate.y, wrist.z]), time);
        // Estimate speed across both strides. Alternating long and short
        // measurements of a steady reach must not switch the forecast on
        // and off. A stop or reversal has no forward support.
        let rate = self.motion.last_rate;
        let speed2 = incoming.norm_squared();
        if speed2 > QUIET_RATE.powi(2) {
            let agreement = incoming.dot(&rate);
            if agreement > 0.0
                && agreement.powi(2) > 0.75 * speed2 * rate.norm_squared()
                && let Some(direction) = (incoming + rate).try_normalize(QUIET_RATE)
            {
                let confirmed = direction.dot(&incoming).min(direction.dot(&rate));
                let mean = ((incoming + rate) * 0.5).cap_magnitude(3.0 * confirmed);
                // Two small fluctuations can agree by chance. Keep the
                // sustained estimate until the pair resolves a real reach.
                let trust = ((mean.norm() - 0.55) / 0.60).clamp(0.0, 1.0);
                self.motion.trend = self.motion.trend.lerp(&mean, trust);
            }
        }
        self.image = Some((pixel, estimate));
    }

    /// Only coherent travel of the wrist, in arm lengths per second.
    pub(super) fn sweep_speed(&self) -> f32 {
        self.motion.trend.norm()
    }

    pub(super) fn aim_at(&mut self, seconds: f32, max_travel: f32) {
        // A rapid image-space turn becomes visible in the latest
        // displacement before the filtered velocity has rotated. Replace
        // up to one camera interval of the forecast, never add two leads.
        let mut shift = self.motion.trend * seconds;
        if self.image.is_some() {
            let rate = self.motion.last_rate;
            // Fade the forecast continuously at rest. The correction of
            // the measured position remains active even with zero lead.
            let power = self.motion.trend.norm_squared();
            let cruise = self.motion.trend * (power / (power + 0.55_f32.powi(2)));
            shift = cruise * seconds;
            let fast = ((rate.norm() - 1.25) / 1.75).clamp(0.0, 1.0);
            let steering = (rate - cruise).cap_magnitude(3.0);
            shift += steering * (fast * seconds.min(1.0 / 30.0));
            // A fast turn can still leave a sideways component in the
            // forecast. Keep the lead along the new sweep, not across it.
            let along =
                rate * (shift.dot(&rate) / (rate.norm_squared() + QUIET_RATE.powi(2))).max(0.0);
            shift += (along - shift) * fast;
        }
        // Soft saturation with unit gain for a short, resolved reach.
        let squared = shift.norm_squared() / (max_travel * max_travel);
        self.lead = shift / (1.0 + squared * squared).sqrt().sqrt();
    }

    /// Aim at one shared camera deadline on all render ticks. Replanning
    /// must not integrate a second camera step or extrapolate depth.
    pub(super) fn step_for_ik(
        &mut self,
        target: Vector3<f32>,
        dt_sec: f32,
        quiet_tau: f32,
    ) -> Vector3<f32> {
        // Filter the complete projected goal. Injecting the forecast after
        // the poles turned any change of lead into a full joint correction.
        let (target, offset) = match self.image {
            Some((_, xy)) => {
                let aim = if self.remaining_sec > 0.0 {
                    xy + self.lead
                } else {
                    xy
                };
                (aim.push(target.z), Vector2::zeros())
            }
            None => (target, self.lead),
        };
        let tau = self.step(target, dt_sec, quiet_tau);
        if self.remaining_sec <= 0.0 {
            return self.position;
        }
        // All render ticks for this observation share a single deadline.
        self.remaining_sec = (self.remaining_sec - dt_sec).max(0.0);
        let sample = |position, first, target| {
            cascade_step(position, first, target, self.remaining_sec, tau).0
        };
        let endpoint = Vector3::new(
            sample(self.position.x, self.first_stage.x, target.x),
            sample(self.position.y, self.first_stage.y, target.y),
            self.position.z,
        );
        endpoint + offset.push(0.0)
    }

    fn step(&mut self, target: Vector3<f32>, dt_sec: f32, quiet_tau: f32) -> f32 {
        // At a reversal the filtered velocity can be zero during a fast move.
        // Use the remaining distance as a second cue, independently for depth.
        // Small excursions retain the full stationary noise rejection.
        let residual = target - self.position;
        let response = |distance: f32| {
            let excess = ((distance - 0.05) / 0.08).max(0.0);
            quiet_tau / (1.0 + excess * excess)
        };
        // Use the same bandwidth for the rendered sample and the IK
        // endpoint. Otherwise the first returning segment still sees
        // the quiet time constant even with a large positional error.
        let distance = residual.xy().norm();
        let position_tau = if self.image.is_some() {
            let advance = self.motion.trend.dot(&residual.xy()).clamp(0.0, 0.05);
            let excess = ((distance + advance - 0.015) / 0.032).max(0.0);
            quiet_tau / (1.0 + excess * excess)
        } else {
            response(distance)
        };
        let mut planar_tau = self
            .motion
            .time_constant(quiet_tau)
            .min(position_tau.max(FAST_TAU_SEC));
        if self.image.is_some() {
            planar_tau = planar_tau.max(IMAGE_TAU_SEC);
            // Keep the same two poles until this sample's deadline. A new
            // bandwidth halfway through would move the shared IK endpoint.
            if self.remaining_sec > 0.0 {
                planar_tau = *self.segment_tau.get_or_insert(planar_tau);
            }
        }
        if dt_sec == 0.0 {
            return planar_tau;
        }
        let depth_tau = response(residual.z.abs()).max(FAST_DEPTH_TAU_SEC);
        let time_constants = Vector3::new(planar_tau, planar_tau, depth_tau);
        for (((position, first), target), tau) in self
            .position
            .iter_mut()
            .zip(self.first_stage.iter_mut())
            .zip(target.iter())
            .zip(time_constants.iter())
        {
            (*position, *first) = cascade_step(*position, *first, *target, dt_sec, *tau);
        }
        planar_tau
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
    let (value, first) =
        crate::filter::damped::cascade_errors(position - target, first - target, dt, tau);
    (target + value, target + first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::damped::VectorSpring;

    #[test]
    fn a_sweep_leads_once_and_stops_at_a_turn_or_gap() {
        let mut hand = ArmPositionSmoother::new(Vector3::zeros());
        for (i, x) in [0.0, 0.12, 0.24, 0.36, 0.28, 0.28].into_iter().enumerate() {
            hand.observe(Some([x, 0.0, 0.0]), MonoTimeNs(i as u64 * 33_333_333));
            hand.aim_at(0.05, 0.24);
            if i == 2 || i == 3 {
                assert!(hand.lead.x > 0.10 && hand.lead.x <= 0.24);
            } else {
                assert_eq!(hand.lead, Vector2::zeros());
            }
            let target = Vector3::new(x, 0.0, 0.0);
            let goal = hand.step_for_ik(target, 1.0 / 30.0, 0.14);
            if i == 3 {
                assert!(goal.x > x);
                assert!(hand.step_for_ik(target, 1.0 / 30.0, 0.14).x <= x);
            }
        }
        hand.observe(None, MonoTimeNs(200_000_000));
        hand.aim_at(0.05, 0.24);
        assert_eq!(hand.lead, Vector2::zeros());
    }

    #[test]
    fn a_missing_wrist_drops_image_velocity_before_joint_prediction() {
        let mut wrist = ArmPositionSmoother::new(Vector3::zeros());
        let view = ProjectedArm {
            upper: Vector2::new(10.0, 0.0),
            lower: Vector2::new(8.0, 0.0),
            distinct_wrist: false,
        };
        wrist.image = Some((view.upper + view.lower, Vector2::zeros()));
        wrist.motion.trend = Vector2::new(3.0, 0.0);
        wrist.lead = Vector2::new(0.15, 0.0);
        wrist.observe_wrist(None, Some(view), MonoTimeNs(33_333_333));
        assert_eq!(wrist.sweep_speed(), 0.0);
        assert_eq!(wrist.remaining_sec, 1.0 / 30.0);
        assert_eq!(
            wrist.step_for_ik(Vector3::zeros(), 1.0 / 60.0, 0.14),
            Vector3::zeros()
        );
    }

    #[test]
    fn an_unsteady_image_wrist_gets_less_lead_as_it_slows_to_rest() {
        let mut wrist = ArmPositionSmoother::new(Vector3::zeros());
        wrist.image = Some((Vector2::zeros(), Vector2::zeros()));
        let mut lead = |speed| {
            wrist.motion.trend = Vector2::new(speed, 0.0);
            wrist.motion.last_rate = wrist.motion.trend;
            wrist.aim_at(0.08, 0.36);
            wrist.lead.x
        };
        assert!(lead(1.5) > 0.1);
        assert!(lead(0.2) < 0.004);
        assert_eq!(lead(0.0), 0.0);
    }

    #[test]
    fn a_fast_image_turn_redirects_the_forecast_without_extrapolating_depth() {
        let mut wrist = ArmPositionSmoother::new(Vector3::zeros());
        for (frame, x) in [0.0, 0.11, 0.22, 0.33, 0.18, 0.18].into_iter().enumerate() {
            wrist.observe(Some([x, 0.0, 0.0]), MonoTimeNs(frame as u64 * 33_333_333));
            wrist.image = Some((Vector2::new(x, 0.0), Vector2::new(x, 0.0)));
            wrist.aim_at(0.08, 0.38);
            if frame == 3 {
                assert!(wrist.lead.x > 0.0);
            } else if frame == 4 {
                assert!(wrist.lead.x < 0.0 && wrist.lead.x.abs() <= 0.15);
            } else if frame == 5 {
                assert_eq!(wrist.lead, Vector2::zeros());
            }
        }
    }

    #[test]
    fn alternating_prediction_errors_cancel_without_delaying_a_sweep() {
        let mut moving = PlanarMotion::default();
        let mut noisy = PlanarMotion::default();
        for frame in 0..10 {
            let t = MonoTimeNs(frame * 33_333_333);
            let advance = 0.024 * frame as f32;
            let jitter = if frame % 2 == 0 { 0.012 } else { -0.012 };
            moving = moving.observed(Vector2::new(advance, jitter), t);
            noisy = noisy.observed(Vector2::new(jitter, 0.0), t);
            if frame >= 3 {
                assert!(moving.trend.x > 0.32);
                assert!(moving.trend.y.abs() < 0.08);
                assert_eq!(noisy.trend, Vector2::zeros());
            }
        }
        let held = moving.observed(Vector2::zeros(), MonoTimeNs(9 * 33_333_333));
        assert_eq!(held, moving);
        let acquired = held.observed(Vector2::new(-0.3, 0.4), MonoTimeNs(500_000_000));
        assert_eq!(acquired.bias, Vector2::zeros());
        assert_eq!(acquired.power, Vector2::zeros());
        assert_eq!(acquired.trend, Vector2::zeros());
    }

    #[test]
    fn equal_final_steps_retain_the_evidence_from_earlier_forecast_errors() {
        let run = |oscillating: bool| {
            let mut motion = PlanarMotion::default();
            for frame in 0..=10 {
                // Two opposite position errors cancel in the velocity EMA
                // before the final secant, but leave a different variance.
                let offset = match (oscillating, frame) {
                    (true, 6) => 0.05,
                    (true, 7) => -0.05 * (-1.0 / (30.0 * VELOCITY_TAU_SEC)).exp(),
                    _ => 0.0,
                };
                let x = 0.02 * (frame as f32 - 8.0) + offset;
                motion = motion.observed(Vector2::new(x, 0.0), MonoTimeNs(frame * 33_333_333));
            }
            motion
        };
        let steady = run(false);
        let erratic = run(true);
        assert_eq!(steady.last_rate, erratic.last_rate);
        assert!((steady.velocity - erratic.velocity).norm() < 1.0e-6);
        assert!(steady.time_constant(0.14) < erratic.time_constant(0.14));
        assert!(steady.trend.x > 0.25);
        assert!(erratic.trend.x < 0.5 * steady.trend.x);
    }

    #[test]
    fn lateral_jitter_does_not_interrupt_a_reach() {
        let mut hand = ArmPositionSmoother::new(Vector3::zeros());
        for sample in 0..12 {
            let x = sample as f32 * 0.036;
            let y = if sample % 2 == 0 { -0.020 } else { 0.020 };
            hand.observe(Some([x, y, 0.0]), MonoTimeNs(sample * 33_333_333));
            hand.aim_at(0.05, 0.25);
            if sample > 4 {
                assert!(hand.lead.x > 0.025);
                assert!(hand.lead.y.abs() < 0.009);
            }
        }
    }

    #[test]
    fn depth_noise_does_not_drive_the_screen_velocity() {
        let mut hand = ArmPositionSmoother::new(Vector3::new(0.4, -0.2, 0.5));
        let projection = ProjectedArm {
            upper: Vector2::new(50.0, -40.0),
            lower: Vector2::new(30.0, 0.0),
            distinct_wrist: true,
        };
        for (i, x) in [0.4, 0.46, 0.52].into_iter().enumerate() {
            let arm = ArmTrackingTarget {
                wrist: [x, -0.2, 0.9 - x],
                elbow_pole: [0.25, -0.2, 0.2],
                palm_normal: None,
                palm_forward: None,
                fingers: None,
            };
            hand.observe_wrist(Some(arm), Some(projection), MonoTimeNs(i as u64 * 33_333_333));
        }
        assert!(hand.motion.velocity.x < 0.65);
        hand.observe_wrist(None, None, MonoTimeNs(100_000_000));
        assert!(hand.image.is_none());
        assert_eq!(hand.motion, PlanarMotion::default());
    }

    fn observe_image(wrist: &mut ArmPositionSmoother, x: f32, frame: u64) {
        let arm = ArmTrackingTarget {
            wrist: [x, -0.2, 0.4],
            elbow_pole: [0.25, -0.2, 0.2],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        let view = ProjectedArm {
            upper: Vector2::new(25.0, -20.0),
            lower: Vector2::new(100.0 * x - 25.0, 0.0),
            distinct_wrist: true,
        };
        wrist.observe_wrist(Some(arm), Some(view), MonoTimeNs(frame * 33_333_333));
        wrist.aim_at(0.08, 0.36);
    }

    #[test]
    fn image_turn_keeps_its_first_sample_response() {
        let mut wrist = ArmPositionSmoother::new(Vector3::new(0.0, -0.2, 0.4));
        let mut last = 0.0;
        let sweep = [0.0, 0.08, 0.16, 0.24, 0.32, 0.40, 0.32, 0.24, 0.16, 0.16];
        for (frame, x) in sweep.into_iter().enumerate() {
            observe_image(&mut wrist, x, frame as u64);
            let target = Vector3::new(x, -0.2, 0.4);
            let goal = wrist.step_for_ik(target, 1.0 / 60.0, 0.14);
            let held = wrist.step_for_ik(target, 1.0 / 60.0, 0.14);
            assert!((goal.x - held.x).abs() < 1e-6);
            if frame == 1 {
                assert!(goal.x > 0.05);
            } else if frame == 6 {
                assert!(goal.x < last - 0.06);
            }
            last = goal.x;
        }
    }

    #[test]
    fn uneven_image_strides_remain_smooth_through_the_ik_forecast() {
        for ticks in [1, 2, 4] {
            let mut wrist = ArmPositionSmoother::new(Vector3::new(0.0, -0.2, 0.4));
            let mut last = 0.0;
            // Same travel as a steady 0.04 arm lengths per camera interval,
            // delivered in pairs of different sized steps.
            for frame in 0..=14 {
                let x = 0.04 * frame as f32 + 0.025 * (frame % 2) as f32;
                observe_image(&mut wrist, x, frame);
                let target = Vector3::new(x, -0.2, 0.4);
                let dt = 1.0 / (30 * ticks) as f32;
                let goal = wrist.step_for_ik(target, dt, 0.14);
                for _ in 1..ticks {
                    let held = wrist.step_for_ik(target, dt, 0.14);
                    assert!((goal.x - held.x).abs() < 1e-6);
                }
                if frame > 0 {
                    assert!(goal.x > last);
                }
                if frame >= 5 {
                    assert!((0.03..0.05).contains(&(goal.x - last)));
                }
                last = goal.x;
            }
        }
    }

    #[test]
    fn the_second_matching_stride_releases_the_wrist_but_a_stop_brakes_it() {
        let mut wrist = ArmPositionSmoother::new(Vector3::zeros());
        for (i, x) in [0.0, 0.04, 0.08, 0.08, 0.04, 0.08].into_iter().enumerate() {
            observe_image(&mut wrist, x, i as u64);
            if i == 2 {
                assert!(wrist.lead.x > 0.06);
            } else {
                assert!(wrist.lead.norm() < 1.0e-5);
            }
        }
    }

    #[test]
    fn only_a_confirmed_return_can_restore_camera_lead() {
        let mut hand = ArmPositionSmoother::new(Vector3::zeros());
        observe_image(&mut hand, 0.30, 0);
        observe_image(&mut hand, 0.40, 1);
        assert!(hand.lead.x > 0.0);
        let mut brief = hand;
        for frame in 2..=3 {
            hand.observe_wrist(None, None, MonoTimeNs(frame * 33_333_333));
            if frame == 2 {
                brief = hand;
            }
            assert_eq!(hand.motion, PlanarMotion::default());
            assert_eq!(hand.lead, Vector2::zeros());
        }
        observe_image(&mut brief, 0.56, 3);
        let mut forward = hand;
        observe_image(&mut forward, 0.64, 4);
        assert!(brief.lead.x > forward.lead.x);
        assert!((1.19..1.21).contains(&forward.motion.velocity.x));
        assert!(forward.lead.x > 0.0 && forward.lead.x < 0.08);
        let mut gentle = hand;
        observe_image(&mut gentle, 0.48, 4);
        assert!(gentle.lead.x > 0.0 && gentle.lead.x < forward.lead.x);
        let mut reverse = hand;
        observe_image(&mut reverse, 0.16, 4);
        assert!(reverse.motion.velocity.x < 0.0);
        assert_eq!(reverse.lead, Vector2::zeros());
        observe_image(&mut hand, 0.64, 7);
        assert_eq!(hand.lead, Vector2::zeros());
        assert_eq!(hand.motion.velocity, Vector2::zeros());
    }

    #[test]
    fn a_depth_jump_cannot_reverse_a_screen_sweep() {
        let mut hand = ArmPositionSmoother::new(Vector3::zeros());
        for (n, x) in [0.5, 0.54, 0.58, 0.35].into_iter().enumerate() {
            let arm = ArmTrackingTarget {
                wrist: [x, -0.2, 0.8 - x],
                elbow_pole: [0.25, -0.2, 0.2],
                palm_normal: None,
                palm_forward: None,
                fingers: None,
            };
            let projection = ProjectedArm {
                upper: Vector2::new(50.0, -40.0),
                lower: Vector2::new(50.0 + 16.0 * n as f32, 0.0),
                distinct_wrist: true,
            };
            hand.observe_wrist(
                Some(arm),
                Some(projection),
                MonoTimeNs(n as u64 * 33_333_333),
            );
        }
        assert!(hand.motion.last_rate.x > 0.0);
    }

    #[test]
    fn fast_rendering_samples_the_same_sweep_without_advancing_the_filter_twice() {
        let mut initial = ArmPositionSmoother::new(Vector3::zeros());
        let target = Vector3::new(0.24, -0.18, 0.08);
        initial.observe(Some([0.0; 3]), MonoTimeNs(0));
        initial.observe(Some(target.into()), MonoTimeNs(33_333_333));
        let mut endpoint = initial;
        endpoint.step(target, 1.0 / 30.0, 0.14);
        for fps in [30, 60, 120, 300] {
            let mut actual = initial;
            let mut elapsed = initial;
            let dt = 1.0 / fps as f32;
            let goal = actual.step_for_ik(target, dt, 0.14);
            elapsed.step(target, dt, 0.14);
            assert_eq!(actual.position, elapsed.position);
            assert_eq!(actual.first_stage, elapsed.first_stage);
            assert_eq!(goal.z, elapsed.position.z);
            assert!((goal.xy() - endpoint.position.xy()).norm() < 1.0e-6);
            assert!((goal.xy() - target.xy()).norm() < 0.03);
            for _ in 1..fps / 30 {
                let held = actual.step_for_ik(target, dt, 0.14);
                assert!((held.xy() - goal.xy()).norm() < 1.0e-6);
            }
            assert!((actual.position.xy() - endpoint.position.xy()).norm() < 1.0e-6);
        }
    }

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
    fn a_fast_reversal_reaches_the_new_side_in_one_camera_interval() {
        for fps in [30, 60, 120] {
            let mut wrist = ArmPositionSmoother::new(Vector3::zeros());
            wrist.observe(Some([0.0; 3]), MonoTimeNs(0));
            for (frame, x) in [(1, 0.4_f32), (2, -0.4), (3, 0.4)] {
                let target = Vector3::new(x, 0.0, 0.0);
                wrist.observe(Some(target.into()), MonoTimeNs(frame * 33_333_333));
                for _ in 0..fps / 30 {
                    wrist.step(
                        target,
                        1.0 / fps as f32,
                        super::super::ARM_POSITION_TIME_CONSTANT_SEC,
                    );
                    assert!(wrist.position.x.abs() <= x.abs());
                }
                assert!(
                    (wrist.position.x - x).abs() < 0.12,
                    "{fps} Hz: {:?}",
                    wrist.position
                );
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
    fn projection_follows_the_image_at_any_zoom_without_stretching_links() {
        for zoom in [0.15, 0.30] {
            let pose = ArmImageLandmarks {
                shoulder: [0.4, 0.5],
                elbow: [0.4, 0.5 - zoom],
                wrist: [0.4 + zoom * 0.5, 0.5 - zoom],
            };
            let mut target = ArmTrackingTarget {
                wrist: [0.3, -0.3, 0.0],
                elbow_pole: [0.3, 0.0, 0.4],
                palm_normal: None,
                palm_forward: None,
                fingers: None,
            };
            ProjectedArm::from_image(pose, None, [1280, 640])
                .unwrap()
                .align(&mut target);
            let elbow = Vector3::from(target.elbow_pole);
            let wrist = Vector3::from(target.wrist);
            assert!((elbow - Vector3::new(0.0, 0.3, 0.4)).norm() < 1e-6);
            assert!((wrist - elbow - Vector3::new(0.3, 0.0, -0.4)).norm() < 1e-6);
        }
    }

    #[test]
    fn an_apparent_fold_rotates_the_measured_bend_with_the_upper_arm() {
        let pose = ArmImageLandmarks {
            shoulder: [0.50, 0.50],
            elbow: [0.50, 0.20],
            wrist: [0.52, 0.48],
        };
        let mut target = ArmTrackingTarget {
            elbow_pole: [0.5, 0.0, 0.0],
            wrist: [0.2, 0.4, 0.0],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        ProjectedArm::from_image(pose, None, [640, 480])
            .unwrap()
            .align(&mut target);
        let elbow = Vector3::from(target.elbow_pole);
        let forearm = Vector3::from(target.wrist) - elbow;
        assert!((elbow - Vector3::new(0.0, 0.5, 0.0)).norm() < 1e-6);
        assert!((forearm - Vector3::new(-0.4, -0.3, 0.0)).norm() < 1e-6);
    }

    #[test]
    fn deliberate_depth_reversals_settle_without_accelerating_stationary_axes() {
        for fps in [30, 60, 120] {
            let mut smoother = ArmPositionSmoother::new(Vector3::zeros());
            for depth in [0.4, -0.4, 0.4] {
                for _ in 0..fps / 10 {
                    smoother.step(Vector3::new(0.0, 0.0, depth), 1.0 / fps as f32, 0.14);
                    assert!(smoother.position.z.abs() <= 0.400001);
                }
                assert!((smoother.position.z - depth).abs() < 0.15);
                assert_eq!(smoother.position.xy(), Vector2::zeros());
            }
        }
    }
}
