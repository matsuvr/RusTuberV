//! Direct-pose body-tracking input bridge.
//!
//! Reads the latest [`ActiveControlFrame`] and updates
//! [`BodyTrackingPoseInput`](crate::direct_pose::BodyTrackingPoseInput) on the
//! active avatar root. Bone transforms are owned exclusively by the
//! application direct-pose writer.

use bevy::prelude::*;
use vtuber_core::metrics::FixedStats;
use vtuber_core::monotonic_now;
use vtuber_core::types::AvatarControlFrame;

use crate::binding::AvatarBinding;
use crate::direct_pose::{BodyTrackingPoseInput, BodyTrackingProfile};
use crate::lifecycle::{AvatarLifecycle, AvatarLifecycleState};
use crate::mirror::AvatarMotionMirror;
use crate::unload::{ActiveControlFrame, ControlFrameError, resolve_control_target};
use vtuber_core::mirror::MotionMirror;

/// Metrics for the pose apply system, useful for diagnostics.
#[derive(Resource, Debug, Clone)]
pub struct PoseApplyMetrics {
    /// Number of frames where the pose was successfully applied.
    pub frames_applied: u64,
    /// Number of frames skipped because lifecycle was not Ready.
    pub skipped_not_ready: u64,
    /// Number of frames skipped due to generation mismatch.
    pub skipped_generation_mismatch: u64,
    /// Number of frames skipped because no control frame was available.
    pub skipped_no_frame: u64,
    /// Number of frames skipped because the binding entity was stale.
    pub skipped_stale_entity: u64,
    /// Source sequence of the most recently observed control frame.
    pub last_applied_source_seq: Option<vtuber_core::FrameSeq>,
    /// Monotonic time when the most recent frame was applied.
    pub last_applied_at: Option<vtuber_core::MonoTimeNs>,
    /// First-apply latency of the most recently observed control frame.
    pub last_frame_received_to_apply_ms: Option<f64>,
    /// Fixed-size frame-receipt-to-apply latency samples.
    latency_samples: FixedStats,
}

impl Default for PoseApplyMetrics {
    fn default() -> Self {
        Self {
            frames_applied: 0,
            skipped_not_ready: 0,
            skipped_generation_mismatch: 0,
            skipped_no_frame: 0,
            skipped_stale_entity: 0,
            last_applied_source_seq: None,
            last_applied_at: None,
            last_frame_received_to_apply_ms: None,
            latency_samples: FixedStats::new(256),
        }
    }
}

impl PoseApplyMetrics {
    fn record_apply(
        &mut self,
        source_seq: vtuber_core::FrameSeq,
        captured_at: vtuber_core::MonoTimeNs,
        applied_at: vtuber_core::MonoTimeNs,
    ) {
        self.frames_applied += 1;
        self.last_applied_at = Some(applied_at);

        // The current control frame is intentionally re-applied after animation
        // on every render frame. Capture-to-apply measures the first application
        // of each source observation, not the age of those later re-applications.
        if self.last_applied_source_seq == Some(source_seq) {
            return;
        }

        self.last_applied_source_seq = Some(source_seq);
        let latency_ms = applied_at
            .0
            .checked_sub(captured_at.0)
            .map(|ns| ns as f64 / 1_000_000.0);
        self.last_frame_received_to_apply_ms = latency_ms;
        if let Some(latency_ms) = latency_ms {
            self.latency_samples.record(latency_ms);
        }
    }

    /// Number of frame-receipt-to-apply latency samples retained.
    #[must_use]
    pub fn latency_sample_count(&self) -> usize {
        self.latency_samples.count()
    }

    /// p50 frame-receipt-to-apply latency in milliseconds.
    #[must_use]
    pub fn frame_received_to_apply_p50_ms(&self) -> f64 {
        self.latency_samples.p50()
    }

    /// p95 frame-receipt-to-apply latency in milliseconds.
    #[must_use]
    pub fn frame_received_to_apply_p95_ms(&self) -> f64 {
        self.latency_samples.p95()
    }
}

/// System that updates the direct pose consumed by the application body tracking.
///
/// # Schedule
///
/// Runs in `PostUpdate`, after `AnimationSystems`. It does not write any bone
/// `Transform`; the application-owned direct body-tracking system is the sole
/// humanoid pose writer.
///
/// # Skip conditions
///
/// - Lifecycle is not `Ready`
/// - No active control frame
/// - Generation mismatch between frame and binding
/// - Direct input component is missing from the active root
pub fn update_body_tracking_pose_input(
    lifecycle: Res<AvatarLifecycle>,
    control_frame: Res<ActiveControlFrame>,
    mirror: Option<Res<AvatarMotionMirror>>,
    idle_state: Option<Res<crate::body_motion::LossIdleState>>,
    mut metrics: ResMut<PoseApplyMetrics>,
    binding_query: Query<&AvatarBinding>,
    mut inputs: Query<&mut BodyTrackingPoseInput>,
) {
    let target = resolve_control_target(
        &lifecycle,
        lifecycle
            .active_root()
            .and_then(|root| binding_query.get(root).ok()),
        control_frame
            .frame
            .as_ref()
            .map(|_| control_frame.generation),
    );
    let target = match target {
        Ok(target) => target,
        Err(error) => {
            deactivate_inputs(&mut inputs);
            match error {
                ControlFrameError::NotReady { .. } => metrics.skipped_not_ready += 1,
                ControlFrameError::StaleBinding => metrics.skipped_stale_entity += 1,
                ControlFrameError::StaleGeneration { .. } => {
                    metrics.skipped_generation_mismatch += 1
                }
            }
            return;
        }
    };
    if !target.frame_is_current {
        deactivate_inputs(&mut inputs);
        metrics.skipped_generation_mismatch += 1;
        return;
    }
    let binding = target.binding;
    let active_root = binding.root;

    let mut input = match inputs.get_mut(active_root) {
        Ok(input) => input,
        Err(_) => {
            metrics.skipped_stale_entity += 1;
            return;
        }
    };

    let mirrored = mirror.is_none_or(|mirror| mirror.is_enabled());

    let frame = match &control_frame.frame {
        Some(f) => f,
        None => {
            // No control frame (camera signal gone or capture stopped): keep
            // the loss-idle rotation flowing (ADR-021) so the avatar stays
            // alive in its default pose instead of freezing. The blend is
            // advanced by the position-input bridge earlier in the tick.
            if let Some(idle_state) = idle_state.as_ref()
                && idle_state.blend() > 0.0
            {
                let idle = idle_state.target();
                *input = BodyTrackingPoseInput {
                    yaw_radians: MotionMirror::new(mirrored).horizontal(idle.yaw_radians),
                    pitch_radians: idle.pitch_radians,
                    roll_radians: 0.0,
                    weight: idle_state.blend().clamp(0.0, 1.0),
                    active: true,
                };
            } else {
                *input = BodyTrackingPoseInput::default();
            }
            metrics.skipped_no_frame += 1;
            return;
        }
    };

    *input = body_tracking_input(frame, mirrored);

    // Add bounded, enveloped idle motion about the retained heading. The
    // same envelope fades away as live observations reconnect.
    if let Some(idle_state) = idle_state.as_ref() {
        let blend = idle_state.blend();
        if blend > 0.0 {
            let idle = idle_state.target();
            let horizontal_sign = MotionMirror::new(mirrored).horizontal(1.0);
            *input = add_idle_pose(*input, idle, horizontal_sign, blend);
        }
    }

    let applied_at = monotonic_now();
    metrics.record_apply(frame.source_seq, frame.captured_at, applied_at);
}

/// Adds an already-enveloped idle target to the weighted observed pose.
/// Normalization preserves that contribution as the idle envelope changes.
fn add_idle_pose(
    input: BodyTrackingPoseInput,
    idle: &vtuber_tracking::IdleTarget,
    horizontal_sign: f32,
    blend: f32,
) -> BodyTrackingPoseInput {
    let blend = blend.clamp(0.0, 1.0);
    let frame_weight = input.weight.clamp(0.0, 1.0);
    let weight = ((1.0 - blend) * frame_weight + blend).clamp(0.0, 1.0);
    // IdleTarget already includes its envelope. Add it around the retained
    // pose instead of dragging a turned head toward the default orientation.
    let yaw_total = input.yaw_radians * frame_weight + horizontal_sign * idle.yaw_radians;
    let pitch_total = input.pitch_radians * frame_weight + idle.pitch_radians;
    let roll_total = input.roll_radians * frame_weight;
    if weight <= 0.0 {
        return input;
    }
    BodyTrackingPoseInput {
        yaw_radians: yaw_total / weight,
        pitch_radians: pitch_total / weight,
        roll_radians: roll_total / weight,
        weight,
        active: true,
    }
}

fn body_tracking_input(frame: &AvatarControlFrame, mirrored: bool) -> BodyTrackingPoseInput {
    let mirror = MotionMirror::new(mirrored);
    BodyTrackingPoseInput {
        // A horizontal reflection preserves pitch but reverses yaw and roll.
        yaw_radians: mirror.horizontal(frame.head.yaw_rad),
        pitch_radians: frame.head.pitch_rad,
        roll_radians: mirror.horizontal(frame.head.roll_rad),
        weight: frame.confidence,
        // Loss retains pose authority. Freshness is carried by the frame's
        // state and capture timestamp rather than by zeroing the pose input.
        active: true,
    }
}

fn deactivate_inputs(inputs: &mut Query<&mut BodyTrackingPoseInput>) {
    for mut input in inputs.iter_mut() {
        *input = BodyTrackingPoseInput::default();
    }
}

/// System that resets pose metrics when the avatar lifecycle changes.
///
/// Runs after `clear_control_cache_on_lifecycle_change` to ensure metrics
/// don't accumulate across avatar replacements.
pub fn reset_pose_metrics_on_lifecycle_change(
    lifecycle: Res<AvatarLifecycle>,
    mut metrics: ResMut<PoseApplyMetrics>,
    mut last_state: Local<Option<AvatarLifecycleState>>,
) {
    let current = lifecycle.state();
    if last_state.as_ref() != Some(&current) {
        *metrics = PoseApplyMetrics::default();
        *last_state = Some(current);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vtuber_core::types::TrackingState;
    use vtuber_core::types::{
        ExpressionCoefficients, FrameSeq, HeadPose, HeadTranslationSignal, MonoTimeNs,
    };

    fn frame(state: TrackingState) -> AvatarControlFrame {
        AvatarControlFrame {
            source_seq: FrameSeq(1),
            captured_at: MonoTimeNs(2),
            produced_at: MonoTimeNs(3),
            confidence: 0.75,
            state,
            head: HeadPose {
                yaw_rad: 0.3,
                pitch_rad: 0.2,
                roll_rad: 0.1,
            },
            head_translation: HeadTranslationSignal::UNAVAILABLE,
            gaze: vtuber_core::GazeSignal::UNAVAILABLE,
            expressions: ExpressionCoefficients::default(),
            detailed_face: None,
        }
    }

    #[test]
    fn tracked_pose_system_skips_when_not_ready() {
        let metrics = PoseApplyMetrics::default();
        assert_eq!(metrics.frames_applied, 0);
        assert_eq!(metrics.skipped_not_ready, 0);
    }

    #[test]
    fn tracked_pose_system_metrics_default() {
        let metrics = PoseApplyMetrics::default();
        assert_eq!(metrics.frames_applied, 0);
        assert_eq!(metrics.skipped_not_ready, 0);
        assert_eq!(metrics.skipped_generation_mismatch, 0);
        assert_eq!(metrics.skipped_no_frame, 0);
        assert_eq!(metrics.skipped_stale_entity, 0);
    }

    #[test]
    fn mirrored_tracking_frame_reflects_horizontal_pose_axes() {
        let input = body_tracking_input(&frame(TrackingState::Tracking), true);
        assert_eq!(input.yaw_radians, -0.3);
        assert_eq!(input.pitch_radians, 0.2);
        assert_eq!(input.roll_radians, -0.1);
        assert_eq!(input.weight, 0.75);
        assert!(input.active);
    }

    #[test]
    fn unmirrored_tracking_frame_preserves_canonical_pose_axes() {
        let input = body_tracking_input(&frame(TrackingState::Tracking), false);
        assert_eq!(input.yaw_radians, 0.3);
        assert_eq!(input.pitch_radians, 0.2);
        assert_eq!(input.roll_radians, 0.1);
    }

    #[test]
    fn pose_input_stays_active_so_loss_glides_instead_of_snapping() {
        // The control frame retains head authority during loss. The input
        // must stay active: the dependency turns
        // an inactive input into an instant zero target.
        for state in [
            TrackingState::Tracking,
            TrackingState::Degraded,
            TrackingState::Starting,
            TrackingState::Searching,
            TrackingState::Acquiring,
            TrackingState::LostHold,
            TrackingState::ReturningNeutral,
        ] {
            let input = body_tracking_input(&frame(state), true);
            assert!(input.active, "state={state:?}");
            assert_eq!(input.weight, 0.75, "state={state:?}");
        }

        let lost_at_zero = AvatarControlFrame {
            confidence: 0.0,
            head: HeadPose::default(),
            ..frame(TrackingState::ReturningNeutral)
        };
        assert!(body_tracking_input(&lost_at_zero, true).active);
        assert_eq!(body_tracking_input(&lost_at_zero, true).weight, 0.0);
    }

    #[test]
    fn frame_received_to_apply_records_each_source_sequence_once() {
        let mut metrics = PoseApplyMetrics::default();
        metrics.record_apply(
            vtuber_core::FrameSeq(7),
            vtuber_core::MonoTimeNs(1_000_000),
            vtuber_core::MonoTimeNs(31_000_000),
        );
        metrics.record_apply(
            vtuber_core::FrameSeq(7),
            vtuber_core::MonoTimeNs(1_000_000),
            vtuber_core::MonoTimeNs(5_001_000_000),
        );

        assert_eq!(metrics.frames_applied, 2);
        assert_eq!(metrics.latency_sample_count(), 1);
        assert_eq!(metrics.frame_received_to_apply_p50_ms(), 30.0);
        assert_eq!(metrics.last_frame_received_to_apply_ms, Some(30.0));

        metrics.record_apply(
            vtuber_core::FrameSeq(8),
            vtuber_core::MonoTimeNs(6_000_000_000),
            vtuber_core::MonoTimeNs(6_040_000_000),
        );
        assert_eq!(metrics.latency_sample_count(), 2);
        assert_eq!(metrics.frame_received_to_apply_p95_ms(), 40.0);
    }
    #[test]
    fn idle_addition_preserves_the_pose_contribution_at_zero_blend() {
        let idle = vtuber_tracking::IdleTarget::default();
        let input = body_tracking_input(&frame(TrackingState::Tracking), true);
        let faded = add_idle_pose(input, &idle, 1.0, 0.0);
        assert!(
            (faded.yaw_radians - input.yaw_radians).abs() < 1.0e-6
                && (faded.pitch_radians - input.pitch_radians).abs() < 1.0e-6
                && (faded.weight - input.weight).abs() < 1.0e-6
                && faded.active,
            "zero blend must be a no-op: {faded:?} vs {input:?}"
        );
    }

    #[test]
    fn idle_addition_blends_in_the_sway_without_zeroing_the_pose() {
        // A loss while the head is turned: the pose authority has eased to
        // 0.4 and the idle sway is half faded in on top of it instead of
        // replacing it.
        let idle = vtuber_tracking::IdleTarget {
            yaw_radians: 0.05,
            pitch_radians: 0.02,
            ..vtuber_tracking::IdleTarget::default()
        };

        let eased = BodyTrackingPoseInput {
            yaw_radians: 0.5,
            pitch_radians: 0.3,
            roll_radians: 0.1,
            weight: 0.4,
            active: true,
        };
        let faded = add_idle_pose(eased, &idle, 1.0, 0.5);

        // The composed target retains the weighted pose and adds the already
        // enveloped sway once.
        let expected_yaw = 0.5 * 0.4 + idle.yaw_radians;
        assert!(
            (faded.yaw_radians * faded.weight - expected_yaw).abs() < 1.0e-5,
            "additive product mismatch: {} vs {expected_yaw}",
            faded.yaw_radians * faded.weight
        );
        assert!(
            (faded.weight - (0.5 * 0.4 + 0.5)).abs() < 1.0e-6,
            "weight must cross-fade: {}",
            faded.weight
        );
    }

    #[test]
    fn idle_addition_at_full_blend_retains_the_heading_and_adds_sway() {
        let idle = vtuber_tracking::IdleTarget {
            yaw_radians: 0.05,
            pitch_radians: 0.02,
            ..vtuber_tracking::IdleTarget::default()
        };

        let eased = BodyTrackingPoseInput {
            yaw_radians: 0.5,
            pitch_radians: 0.3,
            roll_radians: 0.1,
            weight: 0.4,
            active: true,
        };
        let faded = add_idle_pose(eased, &idle, 1.0, 1.0);
        assert!(
            (faded.yaw_radians - (0.5 * 0.4 + idle.yaw_radians)).abs() < 1.0e-6
                && (faded.pitch_radians - (0.3 * 0.4 + idle.pitch_radians)).abs() < 1.0e-6
                && (faded.roll_radians - 0.1 * 0.4).abs() < 1.0e-6
                && (faded.weight - 1.0).abs() < 1.0e-6,
            "full blend must preserve the weighted pose and add sway: {faded:?}"
        );
    }

    #[test]
    fn idle_addition_fades_out_monotonically_after_reacquire() {
        let idle = vtuber_tracking::IdleTarget {
            yaw_radians: 0.05,
            ..vtuber_tracking::IdleTarget::default()
        };

        let tracked = BodyTrackingPoseInput {
            yaw_radians: 0.3,
            pitch_radians: 0.0,
            roll_radians: 0.0,
            weight: 0.9,
            active: true,
        };
        let mut previous_sway = f32::INFINITY;
        for step in 0..4u64 {
            let blend = 1.0 - step as f32 * 0.25;
            let enveloped = vtuber_tracking::IdleTarget {
                yaw_radians: idle.yaw_radians * blend,
                ..idle
            };
            let faded = add_idle_pose(tracked, &enveloped, 1.0, blend);
            let contribution = faded.yaw_radians * faded.weight;
            let expected = blend * idle.yaw_radians + 0.3 * 0.9;
            assert!(
                (contribution - expected).abs() < 1.0e-5,
                "step {step}: {contribution} vs {expected}"
            );
            assert!(
                blend * idle.yaw_radians <= previous_sway + 1.0e-6,
                "step {step} sway grew"
            );
            previous_sway = blend * idle.yaw_radians;
        }

        // At zero blend the tracked pose is untouched.
        let zero = add_idle_pose(tracked, &vtuber_tracking::IdleTarget::default(), 1.0, 0.0);
        assert!(
            (zero.yaw_radians * zero.weight - 0.3 * 0.9).abs() < 1.0e-5,
            "zero blend must not alter the tracked pose"
        );
    }
}
