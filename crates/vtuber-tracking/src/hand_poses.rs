//! Continuous anatomical finger retargeting and render-clock smoothing.
//!
//! Raw MediaPipe hand landmarks exhibit positive rest-angle offsets on open
//! hands, noisy distal (DIP) tips, and exaggerated pinky spread. This module
//! remaps MCP and PIP flexion through soft dead zones, drives DIP via the
//! anatomical flexor-digitorum-profundus coupling (`DIP = 0.67 * PIP`),
//! clamps finger spread with flexion-dependent collateral-ligament attenuation,
//! and maps thumb opening into continuous CMC coordinates within anatomical
//! limits. The render-clock filter uses a fixed 45 ms first-order response so
//! intermediate hand motion stays continuous without amplifying single-frame
//! detection glitches or overshooting joint limits.

use std::f32::consts::FRAC_PI_4;
use vtuber_core::arm_tracking::HandFingerPose;

use crate::filter::exponential::time_constant_alpha;

/// Soft dead-zone floor and full-flexion calibration points (radians).
const MCP_FLOOR_RAD: f32 = 0.40;
const MCP_FULL_RAD: f32 = 1.35;
const MCP_LIMIT_RAD: f32 = 1.57;

const PIP_FLOOR_RAD: f32 = 0.35;
const PIP_FULL_RAD: f32 = 1.65;
const PIP_LIMIT_RAD: f32 = 1.75;

/// Anatomical DIP-to-PIP tendon coupling ratio and distal flexion limit.
const PIP_TO_DIP_RATIO: f32 = 0.67;
const DIP_LIMIT_RAD: f32 = 1.05;

/// Maximum in-plane finger abduction/adduction magnitude (radians).
const SPREAD_LIMIT_RAD: f32 = 0.35;

const THUMB_MCP_FLOOR_RAD: f32 = 0.25;
const THUMB_MCP_FULL_RAD: f32 = 1.05;
const THUMB_MCP_LIMIT_RAD: f32 = FRAC_PI_4;

const THUMB_IP_FLOOR_RAD: f32 = 0.20;
const THUMB_IP_FULL_RAD: f32 = 1.15;
const THUMB_IP_LIMIT_RAD: f32 = 1.22;

/// Fixed first-order time constant on the render clock (45 ms).
/// First-order interpolation cannot overshoot bounded anatomical angles.
const FINGER_TIME_CONSTANT_SEC: f32 = 0.045;

fn soft_remap(angle: f32, floor: f32, full: f32, out_limit: f32) -> f32 {
    if !angle.is_finite() || angle <= floor {
        return 0.0;
    }
    let span = (full - floor).max(f32::EPSILON);
    (((angle - floor) / span) * out_limit).clamp(0.0, out_limit)
}

/// Converts raw hand-local flexion/spread features into bounded anatomical
/// finger targets while preserving the caller's handed flexion sign.
pub(crate) fn retarget_continuous_fingers(
    observed: HandFingerPose,
    flexion_sign: f32,
) -> HandFingerPose {
    let positive = with_flexion_sign(observed, flexion_sign);
    let mut fingers = [[0.0; 3]; 4];
    let mut spread = [0.0; 4];

    for ((out_joints, out_spread), (raw_joints, raw_spread)) in fingers
        .iter_mut()
        .zip(&mut spread)
        .zip(positive.fingers.into_iter().zip(positive.spread))
    {
        let [raw_mcp, raw_pip, _raw_dip] = raw_joints;
        let mcp = soft_remap(raw_mcp, MCP_FLOOR_RAD, MCP_FULL_RAD, MCP_LIMIT_RAD);
        let pip = soft_remap(raw_pip, PIP_FLOOR_RAD, PIP_FULL_RAD, PIP_LIMIT_RAD);
        let dip = (PIP_TO_DIP_RATIO * pip).clamp(0.0, DIP_LIMIT_RAD);
        *out_joints = [mcp, pip, dip];

        let limit = HandFingerPose::spread_limit(mcp);
        let clamped_spread = if raw_spread.is_finite() {
            raw_spread.clamp(-SPREAD_LIMIT_RAD, SPREAD_LIMIT_RAD)
        } else {
            0.0
        };
        *out_spread = (clamped_spread / SPREAD_LIMIT_RAD) * limit;
    }

    let thumb_mcp = soft_remap(
        positive.thumb[0],
        THUMB_MCP_FLOOR_RAD,
        THUMB_MCP_FULL_RAD,
        THUMB_MCP_LIMIT_RAD,
    );
    let thumb_ip = soft_remap(
        positive.thumb[1],
        THUMB_IP_FLOOR_RAD,
        THUMB_IP_FULL_RAD,
        THUMB_IP_LIMIT_RAD,
    );
    let thumb_spread = if positive.thumb_spread.is_finite() {
        positive.thumb_spread.clamp(-0.6, 1.25)
    } else {
        0.0
    };
    let thumb_close = ((0.85 - thumb_spread) / 0.85).clamp(0.0, 1.0);
    let thumb_cmc = [-0.25 * thumb_close, 0.08 + 0.48 * thumb_close];

    with_flexion_sign(
        HandFingerPose {
            fingers,
            spread,
            thumb: [thumb_mcp, thumb_ip],
            thumb_spread,
            thumb_cmc,
        },
        flexion_sign,
    )
}

fn with_flexion_sign(mut pose: HandFingerPose, sign: f32) -> HandFingerPose {
    pose.fingers = pose.fingers.map(|joints| joints.map(|angle| angle * sign));
    pose.thumb = pose.thumb.map(|angle| angle * sign);
    pose
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FingerSmootherState(HandFingerPose);

impl FingerSmootherState {
    pub(crate) fn new(pose: HandFingerPose) -> Self {
        Self(pose)
    }

    pub(crate) fn step(&mut self, pose: HandFingerPose, dt_sec: f32) {
        let alpha = time_constant_alpha(FINGER_TIME_CONSTANT_SEC, dt_sec);
        let blend = |current: &mut f32, target| *current += (target - *current) * alpha;
        for (current, target) in self
            .0
            .fingers
            .iter_mut()
            .flatten()
            .zip(pose.fingers.into_iter().flatten())
        {
            blend(current, target);
        }
        for (current, target) in self.0.spread.iter_mut().zip(pose.spread) {
            blend(current, target);
        }
        for (current, target) in self.0.thumb.iter_mut().zip(pose.thumb) {
            blend(current, target);
        }
        for (current, target) in self.0.thumb_cmc.iter_mut().zip(pose.thumb_cmc) {
            blend(current, target);
        }
        blend(&mut self.0.thumb_spread, pose.thumb_spread);
        self.0.constrain_spread();
    }

    pub(crate) fn output(self) -> HandFingerPose {
        self.0
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )]

    use super::*;

    fn coordinates(pose: HandFingerPose) -> impl Iterator<Item = f32> {
        pose.fingers
            .into_iter()
            .flatten()
            .chain(pose.spread)
            .chain(pose.thumb)
            .chain(pose.thumb_cmc)
            .chain([pose.thumb_spread])
    }

    #[test]
    fn open_hand_mediapipe_offsets_retarget_to_straight_fingers() {
        // Real MediaPipe 0.10.35 open-hand observation features.
        let open = HandFingerPose {
            fingers: [
                [0.341302, 0.472445, 0.204666],
                [0.349875, 0.288400, 0.376413],
                [0.488831, 0.106997, 0.370489],
                [0.351115, 0.083496, 0.416705],
            ],
            spread: [0.242254, -0.391097, -0.646998, -1.246786],
            thumb: [0.320708, -0.251223],
            thumb_spread: 0.707597,
            thumb_cmc: [0.0; 2],
        };
        let out = retarget_continuous_fingers(open, 1.0);
        for (finger, [mcp, pip, dip]) in out.fingers.into_iter().enumerate() {
            assert!(
                mcp <= 0.16 && pip <= 0.18 && dip <= 0.13,
                "open finger {finger} should be nearly straight: [{mcp}, {pip}, {dip}]"
            );
            assert!((dip - PIP_TO_DIP_RATIO * pip).abs() < 1e-6);
        }
        assert!(
            out.spread
                .into_iter()
                .all(|s| s.abs() <= SPREAD_LIMIT_RAD + 1e-6)
        );
    }

    #[test]
    fn fist_and_peace_mediapipe_observations_retarget_cleanly() {
        let fist = HandFingerPose {
            fingers: [
                [1.04448, 1.61488, 1.05],
                [1.143254, 1.57658, 1.05],
                [1.203998, 1.755347, 1.05],
                [0.853412, 1.085405, 1.05],
            ],
            spread: [0.041159, 0.425530, 0.443225, 0.645296],
            thumb: [0.078473, -0.178378],
            thumb_spread: -0.107488,
            thumb_cmc: [0.0; 2],
        };
        let fist_out = retarget_continuous_fingers(fist, 1.0);
        for (finger, [mcp, pip, dip]) in fist_out.fingers.into_iter().enumerate() {
            assert!(
                mcp > 0.7 && pip > 0.95 && dip > 0.6,
                "fist finger {finger} should curl cleanly: [{mcp}, {pip}, {dip}]"
            );
            assert!(mcp <= MCP_LIMIT_RAD && pip <= PIP_LIMIT_RAD && dip <= DIP_LIMIT_RAD);
        }

        // Peace observation includes a noisy 0.60 rad DIP spike on the extended index.
        let peace = HandFingerPose {
            fingers: [
                [0.113893, -0.020865, 0.603163],
                [-0.032353, 0.357552, 0.014910],
                [0.805441, 1.534018, 0.421264],
                [0.723121, 1.370764, 0.747690],
            ],
            spread: [0.333606, 0.102163, -0.122506, -0.077124],
            thumb: [0.319804, -0.619174],
            thumb_spread: -0.498211,
            thumb_cmc: [0.0; 2],
        };
        let peace_out = retarget_continuous_fingers(peace, 1.0);
        assert_eq!(peace_out.fingers[0], [0.0, 0.0, 0.0]);
        assert!(peace_out.fingers[1][0] == 0.0 && peace_out.fingers[1][1] < 0.02);
        assert!(peace_out.fingers[2][1] > 1.3 && peace_out.fingers[3][1] > 1.1);
    }

    #[test]
    fn continuous_retargeting_is_monotone_bounded_and_mirror_symmetric() {
        let mut prev_pip = -1.0_f32;
        for step in 0..=20 {
            let t = step as f32 / 20.0;
            let raw = HandFingerPose {
                fingers: [[0.3 + 1.2 * t, 0.25 + 1.5 * t, 0.9]; 4],
                spread: [0.2, -0.1, -0.2, -0.4],
                thumb: [0.2 + 0.9 * t, 0.1 + 1.0 * t],
                thumb_spread: 0.9 - 1.1 * t,
                thumb_cmc: [0.0; 2],
            };
            let right = retarget_continuous_fingers(raw, 1.0);
            let left = retarget_continuous_fingers(with_flexion_sign(raw, -1.0), -1.0);
            assert_eq!(with_flexion_sign(left, -1.0), right);
            assert!(right.fingers[0][1] >= prev_pip - 1e-6);
            prev_pip = right.fingers[0][1];
            assert!((-0.78..=0.7).contains(&right.thumb_cmc[0]));
            assert!((-0.5..=0.78).contains(&right.thumb_cmc[1]));
        }
    }

    #[test]
    fn backward_observations_clamp_to_zero_and_smoother_never_overshoots() {
        let backward = HandFingerPose {
            fingers: [[-1.5; 3]; 4],
            spread: [-1.0, 1.0, -2.0, 2.0],
            thumb: [-1.0; 2],
            thumb_spread: 1.0,
            thumb_cmc: [0.0; 2],
        };
        let clamped = retarget_continuous_fingers(backward, 1.0);
        assert!(
            clamped
                .fingers
                .into_iter()
                .flatten()
                .chain(clamped.thumb)
                .all(|a| a == 0.0)
        );
        let closed = retarget_continuous_fingers(
            HandFingerPose {
                fingers: [[1.4, 1.7, 1.0]; 4],
                spread: [0.0; 4],
                thumb: [1.1, 1.2],
                thumb_spread: 0.0,
                thumb_cmc: [0.0; 2],
            },
            1.0,
        );
        let mut smoother = FingerSmootherState::new(clamped);
        for target in [closed, clamped, closed] {
            for _ in 0..8 {
                let before = smoother.output();
                smoother.step(target, 1.0 / 60.0);
                for ([mcp, _, _], spread) in smoother
                    .output()
                    .fingers
                    .into_iter()
                    .zip(smoother.output().spread)
                {
                    assert!(spread.abs() <= HandFingerPose::spread_limit(mcp));
                }
                for ((a, b), c) in coordinates(before)
                    .zip(coordinates(target))
                    .zip(coordinates(smoother.output()))
                {
                    assert!(c >= a.min(b) - 1e-6 && c <= a.max(b) + 1e-6);
                }
            }
        }
    }
}
