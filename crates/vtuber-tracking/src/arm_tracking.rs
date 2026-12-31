//! Pure shoulder-relative retargeting and render-clock arm smoothing.
//!
//! Visibility, loss/recovery, and calibration sample selection are separate
//! policies. Smoothing runs on the render clock toward the latest retained
//! observation, so the control frame is a continuous signal at the consumer
//! frame rate exactly like the head rotation and translation filters.
//!
//! Loss handling follows the shared loss-blend ramp (`crate::loss_blend`): a
//! lost wrist keeps its last authority briefly, then hands authority back to
//! the avatar's virtual arm over the profile's return duration; a
//! reacquisition ramps the observed authority back in from wherever the
//! return had reached. A wrist that teleports farther than
//! [`ArmTrackingProfile::max_wrist_step`] in one observation is quarantined
//! like an outlier head sample, and the first observation after a real loss
//! is accepted as a reacquisition so a hand that moved while hidden can be
//! picked up again.
//!

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector2, Vector3};
use vtuber_core::arm_tracking::{
    ArmBlendWeight, ArmBlendWeights, ArmControlFrame, ArmLandmarks, ArmPositionSource,
    ArmTrackingTarget, ArmTrackingTargets, HandFingerPose, PoseArmFrame, PoseWorldLandmark,
};
use vtuber_core::{FrameSeq, MonoTimeNs};

use crate::filter::damped::RotationSpring;
use crate::filter::time::bounded_dt;
use crate::hand_poses::{FingerSmootherState, retarget_continuous_fingers};
use crate::loss_blend::{LossBlend, LossBlendProfile};

#[path = "arm_tracking_position.rs"]
mod position;
use position::{ArmPositionSmoother, ProjectedArm};

// A reliable shoulder/elbow pair can survive a bad wrist. Reject a
// collapsed or reversed link before calibration or finger extraction.
fn coherent_links(upper: Vector3<f32>, lower: Vector3<f32>) -> bool {
    let a = upper.norm_squared();
    let b = lower.norm_squared();
    a.is_finite()
        && b.is_finite()
        && a.min(b) > f32::EPSILON
        && a.max(b) <= 4.0 * a.min(b)
        && upper.dot(&lower)
            >= vtuber_core::arm_tracking::ELBOW_FLEXION_LIMIT_RAD.cos() * (a * b).sqrt()
}

/// A fixed subject arm length measured at calibration, never remeasured per tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmReferenceLength(f32);

impl ArmReferenceLength {
    /// Total upper-arm plus forearm length in meters.
    #[must_use]
    pub const fn meters(self) -> f32 {
        self.0
    }
}

/// Measures one calibration sample. The caller selects a reliably observed sample.
///
/// Zero-length bones have no usable geometry and return None. This does not
/// invent an average-human arm, reuse another side, or select an idle pose.
#[must_use]
pub fn measure_arm_reference(arm: ArmLandmarks) -> Option<ArmReferenceLength> {
    let upper = (vector(arm.elbow.meters) - vector(arm.shoulder.meters)).norm();
    let lower = (vector(arm.wrist.meters) - vector(arm.elbow.meters)).norm();
    let total = upper + lower;
    (upper > 0.0 && lower > 0.0 && total.is_finite()).then_some(ArmReferenceLength(total))
}

/// Removes subject translation, converts basis once, and divides by a fixed scale.
///
/// Inputs are validated world observations, not normalized image coordinates.
/// The +Y/+Z sign change converts Pose's basis to ArmTrackingTarget's canonical
/// front view. No torso rotation, mirror, avatar scale, confidence policy, or
/// bone-length stretching is applied here. In a partially observed hand,
/// unreadable chains have zero angles. Live tracking applies its per-digit hold.
#[must_use]
pub fn retarget_arm_landmarks(
    arm: ArmLandmarks,
    reference: ArmReferenceLength,
) -> ArmTrackingTarget {
    retarget_with_finger_presence(arm, reference).0
}

fn retarget_with_finger_presence(
    arm: ArmLandmarks,
    reference: ArmReferenceLength,
) -> (ArmTrackingTarget, [bool; 5]) {
    let shoulder = vector(arm.shoulder.meters);
    let offset = |point: [f32; 3]| {
        let v = (vector(point) - shoulder) / reference.meters();
        [v.x, -v.y, -v.z]
    };
    let observation = observed_finger_pose(arm);
    (
        ArmTrackingTarget {
            wrist: offset(arm.wrist.meters),
            elbow_pole: offset(arm.elbow.meters),
            palm_normal: observed_palm_normal(arm),
            palm_forward: observed_palm_forward(arm),
            fingers: observation.map(|(pose, _)| pose),
        },
        observation.map_or([false; 5], |(_, present)| present),
    )
}

/// Long axis from hand-internal differences; never mixes Pose and Hand origins.
fn observed_palm_forward(arm: ArmLandmarks) -> Option<[f32; 3]> {
    let hand = arm.hand?;
    let wrist = vector(hand.landmarks.get(HAND_WRIST)?.meters);
    let index = finite_normalized(vector(hand.landmarks.get(HAND_INDEX_MCP)?.meters) - wrist)?;
    let little = finite_normalized(vector(hand.landmarks.get(HAND_PINKY_MCP)?.meters) - wrist)?;
    let forward = finite_normalized(index + little)?;
    Some([forward.x, -forward.y, -forward.z])
}

/// Palm-plane normal from the hand landmarks, in the canonical basis.
///
/// The index/pinky MCP cross product relative to the wrist points to the same
/// anatomical hand side as the avatar's rest-space index/little cross product,
/// so no per-side sign is applied and the mirror only reflects it. Degenerate
/// or missing landmarks yield `None` instead of a fabricated axis.
fn observed_palm_normal(arm: ArmLandmarks) -> Option<[f32; 3]> {
    let hand = arm.hand?;
    let wrist = vector(hand.landmarks.get(HAND_WRIST)?.meters);
    let index = finite_normalized(vector(hand.landmarks.get(HAND_INDEX_MCP)?.meters) - wrist)?;
    let pinky = finite_normalized(vector(hand.landmarks.get(HAND_PINKY_MCP)?.meters) - wrist)?;
    let normal = index.cross(&pinky);
    finite_normalized(Vector3::new(normal.x, -normal.y, -normal.z)).map(array)
}

/// Hand Landmarker landmarks spanning the palm plane: wrist, index MCP, pinky MCP.
const HAND_WRIST: usize = 0;
const HAND_INDEX_MCP: usize = 5;
const HAND_PINKY_MCP: usize = 17;

/// Hand Landmarker landmark triples for one four-finger chain, as
/// `[mcp, pip, dip, tip]`.
const FINGER_CHAINS: [[usize; 4]; 4] = [
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
];

/// Hand Landmarker landmarks of the thumb chain, as `[mcp, ip, tip]`.
///
/// The CMC (landmark 1) is deliberately absent. The Hand Landmarker places it
/// with the hand model rather than detecting it, and it moves as a rigid part
/// of the whole thumb, so a ray measured from it swings whenever the thumb
/// moves at all. That made the avatar's thumb base travel with the thumb and
/// drove the tip past straight. The two landmarks below are the real detected
/// joints, and they are the only thumb measurements this pipeline needs.
const THUMB_CHAIN: [usize; 3] = [2, 3, 4];

/// Flexion limit of each four-finger joint, in radians.
///
/// These are the anatomical ranges a real finger reaches (knuckle about 100
/// degrees, middle joint about 110, last about 60). A landmark triple beyond
/// them is not a finger pose this rig can show, and applying it would fold the
/// bone back through itself.
const FINGER_FLEXION_LIMIT_RAD: [f32; 3] = [1.75, 1.92, 1.05];

/// Flexion limit of the thumb's interphalangeal joint, in radians.
///
/// The metacarpophalangeal channel now measures the same elevation of a
/// knuckle ray from the palm plane that the four fingers measure, so it
/// reuses their knuckle limit. The thumb is far more oblique to the palm than
/// a finger, and a smaller limit there would clip ordinary motion. The
/// interphalangeal joint is the one joint of this chain that is not a finger
/// joint, and a real thumb stops well short of a finger's middle joint.
const THUMB_IP_FLEXION_LIMIT_RAD: f32 = 1.22;

/// Hand-local joint measurements and validity in index-to-little, then thumb order.
/// Every chain needs the shared palm basis, but no other finger's joint vectors.
fn observed_finger_pose(arm: ArmLandmarks) -> Option<(HandFingerPose, [bool; 5])> {
    let landmarks = arm.hand?.landmarks;
    let point = |index: usize| landmarks.get(index).map(|value| vector(value.meters));
    let wrist = point(HAND_WRIST)?;
    let index = finite_normalized(point(HAND_INDEX_MCP)? - wrist)?;
    let little = finite_normalized(point(HAND_PINKY_MCP)? - wrist)?;
    let normal = finite_normalized(index.cross(&little))?;
    let forward = finite_normalized(index + little)?;
    let across = forward.cross(&normal);
    let local = |ray: Vector3<f32>| [ray.dot(&across), ray.dot(&forward), ray.dot(&normal)];
    let bend = |incoming: Vector3<f32>, outgoing: Vector3<f32>, axis: Vector3<f32>, limit: f32| {
        let incoming = finite_normalized(incoming)?;
        let outgoing = finite_normalized(outgoing)?;
        let angle = axis
            .dot(&incoming.cross(&outgoing))
            .atan2(incoming.dot(&outgoing));
        angle.is_finite().then(|| angle.clamp(-limit, limit))
    };
    let knuckle = |base, next| {
        let proximal = finite_normalized(point(next)? - point(base)?)?;
        let [x, y, z] = local(proximal);
        // A backward projection means flexion past 90 degrees, not reversed spread.
        let facing = if y < 0.0 { -1.0 } else { 1.0 };
        let axis = finite_normalized((proximal * facing).cross(&normal))?;
        let limit = FINGER_FLEXION_LIMIT_RAD[0];
        let curl = z.atan2(facing * x.hypot(y)).clamp(-limit, limit);
        Some((proximal, axis, curl, (facing * x).atan2(facing * y)))
    };
    let four = FINGER_CHAINS.map(|[mcp, pip, dip, tip]| {
        let (proximal, axis, curl, spread) = knuckle(mcp, pip)?;
        let middle = point(dip)? - point(pip)?;
        let pip_curl = bend(proximal, middle, axis, FINGER_FLEXION_LIMIT_RAD[1])?;
        let dip_curl = bend(
            middle,
            point(tip)? - point(dip)?,
            axis,
            FINGER_FLEXION_LIMIT_RAD[2],
        )?;
        Some(([curl, pip_curl, dip_curl], spread))
    });
    let thumb = (|| {
        let [mcp, ip, tip] = THUMB_CHAIN;
        let (proximal, axis, curl, spread) = knuckle(mcp, ip)?;
        let ip_curl = bend(
            proximal,
            point(tip)? - point(ip)?,
            axis,
            THUMB_IP_FLEXION_LIMIT_RAD,
        )?;
        Some(([curl, ip_curl], spread))
    })();
    let [index, middle, ring, little] = four.map(|digit| digit.is_some());
    let present = [index, middle, ring, little, thumb.is_some()];
    let (thumb, thumb_spread) = thumb.unwrap_or_default();
    present.contains(&true).then(|| {
        (
            HandFingerPose {
                fingers: four.map(|digit| digit.unwrap_or_default().0),
                spread: four.map(|digit| digit.unwrap_or_default().1),
                thumb,
                thumb_spread,
                thumb_cmc: [0.0; 2],
            },
            present,
        )
    })
}

/// Keep the last rendered angles during a short partial dropout. After expiry
/// the finger smoother follows the zero angles of the missing chain.
fn hold_missing_fingers(target: &mut HandFingerPose, previous: HandFingerPose, hold: [bool; 5]) {
    let [index, middle, ring, little, thumb] = hold;
    for (((angles, spread), (old_angles, old_spread)), keep) in target
        .fingers
        .iter_mut()
        .zip(&mut target.spread)
        .zip(previous.fingers.into_iter().zip(previous.spread))
        .zip([index, middle, ring, little])
    {
        if keep {
            *angles = old_angles;
            *spread = old_spread;
        }
    }
    if thumb {
        target.thumb = previous.thumb;
        target.thumb_spread = previous.thumb_spread;
        target.thumb_cmc = previous.thumb_cmc;
    }
}

/// One rigid palm frame, with Y toward the fingers and Z along the normal.
/// Both axes come from the same hand observation. Filtering them independently
/// can collapse the frame during a turn and invent an axial half-turn when it
/// is orthogonalized by the avatar solver.
fn palm_rotation(target: ArmTrackingTarget) -> Option<UnitQuaternion<f32>> {
    let forward = finite_normalized(vector(target.palm_forward?))?;
    let normal = finite_normalized(vector(target.palm_normal?))?;
    let across = finite_normalized(forward.cross(&normal))?;
    let basis = Matrix3::from_columns(&[across, forward, across.cross(&forward)]);
    // This basis is already orthonormal. Polar decomposition from an
    // identity seed is ambiguous at a half-turn; convert the rotation itself.
    Some(UnitQuaternion::from_rotation_matrix(
        &Rotation3::from_matrix_unchecked(basis),
    ))
}

/// Quiet response in seconds. Motion in the image and in depth opens
/// the bandwidth independently, before the elbow bend is solved.
const ARM_POSITION_TIME_CONSTANT_SEC: f32 = 0.140;

/// Quiet response of the independent shoulder-relative elbow observation.
/// Large planar elbow motion accelerates without borrowing wrist movement.
/// Splitting it into a fast wrist midpoint and a slower residual creates elbow
/// motion from wrist-only noise: the filters cannot cancel at different bandwidths.
/// Fixed bone lengths and coupled motion belong to the downstream FK solver.
const ARM_ELBOW_TIME_CONSTANT_SEC: f32 = 0.15;

/// Time constant of the observed palm plane, in seconds.
///
/// Quiet response of the noisy hand plane. Large turns advance the same
/// critically damped trajectory faster without changing its damping ratio.
const ARM_PALM_TIME_CONSTANT_SEC: f32 = 0.050;

/// Visibility at or above which an arm observation counts as good.
const ARM_ENTER_VISIBILITY: f32 = 0.7;
/// After a confirmed loss, two supported observations above the middle of
/// the hysteresis band can restore the calibrated arm.
const ARM_REACQUIRE_VISIBILITY: f32 = (ARM_ENTER_VISIBILITY + ARM_EXIT_VISIBILITY) * 0.5;
/// Visibility at or below which an arm observation counts as bad.
const ARM_EXIT_VISIBILITY: f32 = 0.4;
/// Consecutive good observations required before an arm is adopted for the
/// first time.
const ARM_GOOD_FRAMES: u32 = 4;
/// Consecutive good observations required before a previously adopted arm comes
/// back.
///
/// A cold start has to survive the calibration window, so it waits the longer
/// count. An arm that was already tracked has proved the setup works, and the
/// only thing left to guard against is a single spurious detection, which two
/// consecutive good observations already reject. Returning sooner matters
/// because the count is in camera frames: Pose and the Hand Landmarker share one
/// worker, so a frame is tens of milliseconds, and the same wait was added on
/// top of the shared `LossBlend` acquire ramp that already eases the authority
/// back over its configured duration. The gate does not bypass that ramp.
const ARM_REACQUIRE_GOOD_FRAMES: u32 = 2;
/// Consecutive bad observations required before an adopted arm is lost.
const ARM_BAD_FRAMES: u32 = 6;

/// Consecutive observation counts for one arm's adoption state.
///
/// Real visibility hovers around any single threshold, so a one-frame decision
/// makes a lost arm reacquire every other frame and the return and acquire
/// ramps fight instead of returning. A cold start needs [`ARM_GOOD_FRAMES`]
/// consecutive good observations, a return needs [`ARM_REACQUIRE_GOOD_FRAMES`],
/// and losing needs [`ARM_BAD_FRAMES`] consecutive bad ones; a score inside the
/// hysteresis band holds the current state. Missing scores count as bad rather
/// than being invented.
///
/// Shoulder and wrist visibility need corroboration from either a matched
/// hand or a visible elbow and distinct wrist projections in the same image.
/// Only a matched hand supplies palm orientation and finger angles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArmAdoptionGate {
    adopted: bool,
    /// The arm was adopted at least once, so the next return is a reacquisition
    /// rather than a cold start.
    returned: bool,
    good: u32,
    bad: u32,
}

impl ArmAdoptionGate {
    const fn new() -> Self {
        Self {
            adopted: false,
            returned: false,
            good: 0,
            bad: 0,
        }
    }

    fn update(&mut self, score: Option<f32>, supported: bool) -> bool {
        let score = score.unwrap_or(0.0);
        let needed = if self.returned {
            ARM_REACQUIRE_GOOD_FRAMES
        } else {
            ARM_GOOD_FRAMES
        };
        let threshold = if self.returned {
            ARM_REACQUIRE_VISIBILITY
        } else {
            ARM_ENTER_VISIBILITY
        };
        if score >= threshold && supported {
            self.good = self.good.saturating_add(1).min(needed);
            self.bad = 0;
            if self.good >= needed {
                self.adopted = true;
            }
        } else if score <= ARM_EXIT_VISIBILITY || !supported {
            self.bad = self.bad.saturating_add(1).min(ARM_BAD_FRAMES);
            self.good = 0;
            if self.bad >= ARM_BAD_FRAMES {
                // Only an arm that was actually tracked counts as a return; an
                // arm that never came up is still waiting for its cold start.
                self.returned |= self.adopted;
                self.adopted = false;
            }
        }
        self.adopted
    }
}

/// Largest angular speed of the observed elbow's bend plane, in radians per
/// second.
///
/// A human elbow does not swing around the shoulder-wrist axis faster than
/// this, so a plane that turns faster is an artifact of a moving projection
/// axis or a flip in the pole reference, not arm motion. The wrist and reach
/// are untouched: this only caps the direction the elbow bends toward, which is
/// what reads as the elbow popping upward.
const ELBOW_PLANE_MAX_RATE_RAD_PER_SEC: f32 = 3.0;

#[cfg(test)]
#[path = "arm_tracking_noise_tests.rs"]
mod noise_tests;

/// Render-clock critically damped state for one arm's wrist, bend plane, and
/// palm plane.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ArmSmootherState {
    wrist: ArmPositionSmoother,
    elbow: ArmPositionSmoother,
    palm: Option<RotationSpring>,
    fingers: Option<FingerSmootherState>,
    /// Bend-plane direction emitted on the previous tick, used to rate-limit
    /// the next one.
    last_plane: Option<[f32; 3]>,
}

impl ArmSmootherState {
    /// Seeds the smoother at the first adopted target; later ticks advance it.
    fn new(target: ArmTrackingTarget) -> Self {
        Self {
            wrist: ArmPositionSmoother::new(vector(target.wrist)),
            elbow: ArmPositionSmoother::new(vector(target.elbow_pole)),
            palm: palm_rotation(target).map(RotationSpring::new),
            fingers: target.fingers.map(FingerSmootherState::new),
            last_plane: None,
        }
    }

    fn advance(&mut self, target: ArmTrackingTarget, dt_sec: f32) -> ArmTrackingTarget {
        // A new target after a render stall was not observed throughout the
        // gap. Advance the whole arm by at most one camera interval.
        let dt_sec = bounded_dt(dt_sec, 1.0 / 30.0);
        let wrist =
            self.wrist
                .step_for_ik(vector(target.wrist), dt_sec, ARM_POSITION_TIME_CONSTANT_SEC);
        let elbow = self.elbow.step_for_ik(
            vector(target.elbow_pole),
            dt_sec,
            ARM_ELBOW_TIME_CONSTANT_SEC,
        );
        if let Some(rotation) = palm_rotation(target) {
            let palm = self
                .palm
                .get_or_insert_with(|| RotationSpring::new(rotation));
            let turn = palm.value.angle_to(&rotation);
            let speed = 1.0 + 2.0 * ((turn - 0.15) / 0.65).clamp(0.0, 1.0);
            palm.step_world(rotation, dt_sec * speed, ARM_PALM_TIME_CONSTANT_SEC);
        }
        if self.fingers.is_none() {
            self.fingers = target.fingers.map(FingerSmootherState::new);
        }
        if let (Some(fingers), Some(pose)) = (self.fingers.as_mut(), target.fingers) {
            fingers.step_during_reach(pose, dt_sec, self.wrist.sweep_speed());
        }
        let plane = limit_plane_rotation(self.last_plane, elbow, wrist, dt_sec);
        self.last_plane = Some(array(plane));
        // A lost palm or finger observation holds the last smoothed orientation
        // while the blend decays, exactly like a held elbow pole.
        let palm_normal = self.palm.map(|palm| array(palm.value * Vector3::z()));
        let fingers = self.fingers.map(FingerSmootherState::output);
        ArmTrackingTarget {
            wrist: array(wrist),
            elbow_pole: array(plane),
            palm_normal,
            palm_forward: self.palm.map(|palm| array(palm.value * Vector3::y())),
            fingers,
        }
    }
}

/// Caps how fast the bend plane may rotate around the shoulder-wrist axis.
///
/// Only the component perpendicular to the wrist axis is limited; the axial
/// component (how far the elbow sits along the arm) is carried through, so the
/// reach and the wrist target are exactly the smoothed observation's. The
/// first tick and any degenerate axis pass the desired plane through.
fn limit_plane_rotation(
    previous: Option<[f32; 3]>,
    desired: Vector3<f32>,
    wrist: Vector3<f32>,
    dt_sec: f32,
) -> Vector3<f32> {
    let Some(previous) = previous.map(vector) else {
        return desired;
    };
    let Some(axis) = finite_normalized(wrist) else {
        return desired;
    };
    let previous_perp = perpendicular(previous, axis);
    let desired_perp = perpendicular(desired, axis);
    let (Some(previous_dir), Some(desired_dir)) = (
        finite_normalized(previous_perp),
        finite_normalized(desired_perp),
    ) else {
        return desired;
    };
    let angle = axis
        .dot(&previous_dir.cross(&desired_dir))
        .atan2(previous_dir.dot(&desired_dir));
    let max_step = ELBOW_PLANE_MAX_RATE_RAD_PER_SEC * dt_sec;
    if !angle.is_finite() || angle.abs() <= max_step {
        return desired;
    }
    let step = max_step.copysign(angle);
    let rotated = previous_dir * step.cos() + axis.cross(&previous_dir) * step.sin();
    let radius = desired_perp.norm();
    rotated.normalize() * radius + axis * desired.dot(&axis)
}

fn vector([x, y, z]: [f32; 3]) -> Vector3<f32> {
    Vector3::new(x, y, z)
}

fn array(value: Vector3<f32>) -> [f32; 3] {
    [value.x, value.y, value.z]
}

/// Per-side adoption and temporal policy for observed arms.
///
/// Validation belongs to the settings layer; these are research values from the
/// 5/5 video evaluation: a hand must return to the virtual arm slowly enough to
/// read as a relaxed drop rather than a snap, and a reacquired hand must not fly
/// to the observation. Reacquisition continues from the current authority, so
/// [`ArmTrackingProfile::reacquire_position`] sets the wrist/elbow ramp after
/// the adoption gate has registered a loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmTrackingProfile {
    /// Minimum shoulder visibility to use the arm at all.
    pub shoulder_visibility: f32,
    /// Minimum wrist visibility to follow the hand.
    pub wrist_visibility: f32,
    /// Minimum elbow visibility to use the observed bend plane.
    pub elbow_visibility: f32,
    /// Unified hold / return / acquire timing shared with the face pipeline.
    pub blend: LossBlendProfile,
    /// Time to restore wrist/elbow authority after an adopted arm was lost.
    pub reacquire_position: std::time::Duration,
    /// Largest accepted wrist displacement between two observations, in units
    /// of the calibrated arm length.
    ///
    /// A larger single-observation displacement is quarantined. Consistent
    /// subsequent observations resume the existing smoothing; continued
    /// discontinuities return the arm to its virtual pose.
    pub max_wrist_step: f32,
}

impl Default for ArmTrackingProfile {
    fn default() -> Self {
        Self {
            shoulder_visibility: 0.5,
            wrist_visibility: 0.5,
            elbow_visibility: 0.5,
            blend: LossBlendProfile::default(),
            // Rejoin over the same interval as the palm. The constrained
            // path still controls how fast the joints can actually travel.
            reacquire_position: std::time::Duration::from_millis(125),
            max_wrist_step: 0.75,
        }
    }
}

/// Which joints of one arm are visible enough to adopt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmObservationQuality {
    /// The shoulder origin is usable.
    pub shoulder: bool,
    /// The wrist position is usable.
    pub wrist: bool,
    /// The elbow bend plane is usable.
    pub elbow: bool,
    /// A hand was detected for this wrist, so the palm plane can be observed.
    ///
    /// The Hand Landmarker reports no landmark quality, so this is the plain
    /// presence of a detection. Whether those landmarks span a plane is decided
    /// later, when the normal is actually derived.
    pub palm: bool,
}

impl ArmObservationQuality {
    /// Whether the shoulder and wrist together allow following the hand.
    #[must_use]
    pub const fn follows_wrist(self) -> bool {
        self.shoulder && self.wrist
    }

    /// Whether the full chain allows using the observed bend plane.
    #[must_use]
    pub const fn uses_elbow(self) -> bool {
        self.shoulder && self.wrist && self.elbow
    }
}

/// The visibility MediaPipe reported for one landmark, preferring visibility
/// over presence when both exist. `None` is kept as missing, never invented.
fn landmark_score(point: PoseWorldLandmark) -> Option<f32> {
    point.visibility.or(point.presence)
}

/// Classifies one observed arm without fabricating missing confidence.
///
/// A score that MediaPipe did not supply is not treated as `1.0`; the joint is
/// simply not adopted. Visibility is preferred over presence when both exist.
#[must_use]
pub fn assess_arm_observation(
    arm: &ArmLandmarks,
    profile: &ArmTrackingProfile,
) -> ArmObservationQuality {
    let adopt = |point: PoseWorldLandmark, threshold: f32| {
        landmark_score(point).is_some_and(|score| score >= threshold)
    };
    ArmObservationQuality {
        shoulder: adopt(arm.shoulder, profile.shoulder_visibility),
        wrist: adopt(arm.wrist, profile.wrist_visibility),
        elbow: adopt(arm.elbow, profile.elbow_visibility),
        palm: arm.hand.is_some(),
    }
}

/// Number of reliable samples kept before the arm length is fixed.
pub const ARM_CALIBRATION_CAPACITY: usize = 5;

/// A bounded set of reliable length samples and the fixed median once confirmed.
///
/// The length is frozen after confirmation, so per-frame reach changes never
/// renormalize it. The opposite arm's length is never substituted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmCalibrationState {
    samples: [f32; ARM_CALIBRATION_CAPACITY],
    count: usize,
    confirmed: Option<ArmReferenceLength>,
}

impl ArmCalibrationState {
    /// No samples yet and no fixed length.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            samples: [0.0; ARM_CALIBRATION_CAPACITY],
            count: 0,
            confirmed: None,
        }
    }

    /// The fixed total arm length, once enough reliable samples were collected.
    #[must_use]
    pub const fn confirmed_length(self) -> Option<ArmReferenceLength> {
        self.confirmed
    }

    /// How many reliable samples have been retained.
    #[must_use]
    pub const fn sample_count(self) -> usize {
        self.count
    }
}

impl Default for ArmCalibrationState {
    fn default() -> Self {
        Self::new()
    }
}

/// Adds one reliable length sample; confirms the median after enough of them.
///
/// A confirmed length is never replaced. `None` leaves the state untouched.
#[must_use]
pub fn update_arm_calibration(
    previous: &ArmCalibrationState,
    sample: Option<ArmReferenceLength>,
) -> ArmCalibrationState {
    let mut next = *previous;
    if next.confirmed.is_some() {
        return next;
    }
    let Some(length) = sample else {
        return next;
    };
    if next.count >= ARM_CALIBRATION_CAPACITY {
        return next;
    }
    if let Some(slot) = next.samples.get_mut(next.count) {
        *slot = length.meters();
    }
    next.count += 1;
    if next.count == ARM_CALIBRATION_CAPACITY {
        let mut sorted = next.samples;
        sorted.sort_by(f32::total_cmp);
        if let Some(median) = sorted.get(ARM_CALIBRATION_CAPACITY / 2)
            && median.is_finite()
            && *median > 0.0
        {
            next.confirmed = Some(ArmReferenceLength(*median));
        }
    }
    next
}

/// Extension ratio at which the observed pole stops following the observation.
const POLE_EXTENSION_BAND: f32 = 0.08;

/// Observed-plane weight from the shoulder-to-wrist extension ratio.
///
/// `1.0` while the arm is bent enough for the bend side to be well-conditioned,
/// falling to `0.0` at full extension, where the elbow lies on the axis.
fn extension_falloff(extension: f32) -> f32 {
    if extension >= 1.0 {
        0.0
    } else if extension <= 1.0 - POLE_EXTENSION_BAND {
        1.0
    } else {
        (1.0 - extension) / POLE_EXTENSION_BAND
    }
}

/// Stabilizes the elbow's bend plane while preserving its axial position.
///
/// The observed elbow is split along/across the shoulder-to-wrist axis and the
/// previous plane is rotated toward it around that axis with an extension
/// falloff: as the arm approaches full extension the bend side is
/// ill-conditioned, so the plane holds its last well-conditioned direction and
/// only resumes following the observation once the arm bends again. The
/// falloff damps the plane's rotation; it never drops the channel's authority,
/// so an extending arm cannot snap the elbow to the virtual pole. Rotating
/// around the arm axis (rather than linearly blending the two directions) lets
/// an opposed observation cross to the observation's side instead of being
/// pinned on the wrong side or interpolated through zero; the render clock's
/// plane rate limit keeps that crossing smooth. An undefined plane returns
/// `None` instead of a fabricated world axis. The axial component is retained:
/// the constrained solver consumes an elbow position, not just an IK pole.
#[must_use]
pub fn stabilize_elbow_pole(
    previous: Option<[f32; 3]>,
    target: ArmTrackingTarget,
) -> Option<[f32; 3]> {
    let wrist = vector(target.wrist);
    let axial = wrist.norm();
    if !axial.is_finite() || axial <= f32::EPSILON {
        return None;
    }
    let axis = wrist / axial;
    let weight = extension_falloff(axial);
    let along = axis * vector(target.elbow_pole).dot(&axis);

    let observed_perpendicular = perpendicular(vector(target.elbow_pole), axis);
    let observed_length = observed_perpendicular.norm();
    let observed_direction = finite_normalized(observed_perpendicular);
    let previous_perpendicular = previous.map(|value| perpendicular(vector(value), axis));
    let previous_length = previous_perpendicular
        .map(|value| value.norm())
        .unwrap_or(0.0);
    let previous_direction = previous_perpendicular.and_then(finite_normalized);

    match (observed_direction, previous_direction) {
        (Some(observed), Some(prior)) => {
            let direction = rotate_plane_toward(prior, observed, axis, weight);
            let length = if observed_length > f32::EPSILON {
                observed_length
            } else {
                previous_length.max(f32::EPSILON)
            };
            Some(array(direction * length + along))
        }
        (Some(observed), None) => Some(array(observed * observed_length.max(f32::EPSILON) + along)),
        (None, Some(prior)) => Some(array(prior * previous_length.max(f32::EPSILON) + along)),
        (None, None) => None,
    }
}

/// Rotates a unit plane direction toward another around `axis` by `amount` of
/// the angle between them.
///
/// Both inputs are expected to lie in the plane perpendicular to `axis`. The
/// rotation is the short way around the axis, so an opposed pair (angle past
/// 90 degrees) crosses to the other side instead of passing through the axis
/// origin. A zero rotation keeps `from`; a non-normalizable result falls back
/// to `to`.
fn rotate_plane_toward(
    from: Vector3<f32>,
    to: Vector3<f32>,
    axis: Vector3<f32>,
    amount: f32,
) -> Vector3<f32> {
    let angle = axis.dot(&from.cross(&to)).atan2(from.dot(&to));
    let step = angle * amount.clamp(0.0, 1.0);
    if !step.is_finite() || step.abs() <= f32::EPSILON {
        return from;
    }
    let rotated = from * step.cos() + axis.cross(&from) * step.sin();
    finite_normalized(rotated).unwrap_or(to)
}

/// Which observed channels one intake contained.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ChannelPresence {
    wrist: bool,
    elbow: bool,
    palm: bool,
    fingers: bool,
}

impl ChannelPresence {
    const NONE: Self = Self {
        wrist: false,
        elbow: false,
        palm: false,
        fingers: false,
    };
}

/// A retained source may be rendered repeatedly. Only a fresh measurement
/// advances the capture time used to expire a missing digit.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FingerVisibility {
    present: bool,
    last_seen: Option<MonoTimeNs>,
}

/// Per-side observation, calibration, smoothing, and blend state.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ArmSideState {
    calibration: ArmCalibrationState,
    source: Option<ArmTrackingTarget>,
    /// A discontinuity needs a second, nearby observation to be accepted.
    pending_wrist: Option<[f32; 3]>,
    smoother: Option<ArmSmootherState>,
    output: Option<ArmTrackingTarget>,
    last_pole: Option<[f32; 3]>,
    /// Channel presence of the latest consumed frame, reused on held ticks.
    presence: ChannelPresence,
    /// A real wrist gap happened since the last adopted target, so the next
    /// usable observation is a reacquisition rather than a candidate teleport.
    wrist_lost: bool,
    /// Hysteresis on the arm's shoulder/wrist visibility, so a score that
    /// hovers around a single threshold cannot ping-pong the whole arm.
    adoption: ArmAdoptionGate,
    wrist_blend: LossBlend,
    pole_blend: LossBlend,
    palm_blend: LossBlend,
    fingers_blend: LossBlend,
    finger_visibility: [FingerVisibility; 5],
}

impl ArmSideState {
    const fn empty() -> Self {
        Self {
            calibration: ArmCalibrationState::new(),
            source: None,
            pending_wrist: None,
            smoother: None,
            output: None,
            last_pole: None,
            presence: ChannelPresence::NONE,
            wrist_lost: false,
            adoption: ArmAdoptionGate::new(),
            wrist_blend: LossBlend::new(),
            pole_blend: LossBlend::new(),
            palm_blend: LossBlend::new(),
            fingers_blend: LossBlend::new(),
            finger_visibility: [FingerVisibility {
                present: false,
                last_seen: None,
            }; 5],
        }
    }

    fn weights(&self) -> ArmBlendWeight {
        ArmBlendWeight {
            wrist: self.wrist_blend.weight(),
            pole: self.pole_blend.weight(),
            palm: self.palm_blend.weight(),
            fingers: self.fingers_blend.weight(),
        }
    }

    // During a crossing carry the previous forearm with the observed upper
    // arm. The shortest rotation preserves elbow flexion and introduces no
    // twist. This never counts as a new wrist, palm or finger observation.
    fn follow_elbow(&mut self, arm: &ArmLandmarks, reference: ArmReferenceLength) {
        let Some(mut previous) = self.source else {
            return;
        };
        let offset = (vector(arm.elbow.meters) - vector(arm.shoulder.meters)) / reference.meters();
        let new = Vector3::new(offset.x, -offset.y, -offset.z);
        let old = vector(previous.elbow_pole);
        if !(0.25..=0.75).contains(&new.norm()) || old.dot(&new) <= 0.0 {
            return;
        }
        let Some(rotation) = UnitQuaternion::rotation_between(&old, &new) else {
            return;
        };
        let elbow = rotation * old;
        previous.elbow_pole = array(elbow);
        previous.wrist = array(rotation * vector(previous.wrist));
        previous.palm_forward = previous.palm_forward.map(|v| array(rotation * vector(v)));
        previous.palm_normal = previous.palm_normal.map(|v| array(rotation * vector(v)));
        self.last_pole = Some(previous.elbow_pole);
        self.source = Some(previous);
        self.presence.elbow = true;
    }

    /// Adopts the independently observable channels of one new frame.
    fn consume(
        &mut self,
        arm: Option<&ArmLandmarks>,
        image: Option<ProjectedArm>,
        captured_at: MonoTimeNs,
        profile: &ArmTrackingProfile,
        flexion_sign: f32,
    ) {
        let quality = arm.map(|value| assess_arm_observation(value, profile));
        // Only the Pose joint visibilities rank how well located the arm is.
        // The Hand Landmarker adds presence, not a score: its handedness
        // confidence describes the left/right label, so folding it in here would
        // let an ambiguous label drop an otherwise well-observed arm.
        let adoption_score = arm.and_then(|value| {
            let shoulder = landmark_score(value.shoulder)?;
            let wrist = landmark_score(value.wrist)?;
            Some(shoulder.min(wrist))
        });
        let hand_detected = quality.is_some_and(|value| value.palm);
        // A distinct image wrist needs a usable elbow. An overlapping
        // wrist cannot restore tracking from the visibility score alone.
        let supported = hand_detected
            || (quality.is_some_and(|q| q.elbow)
                && image.is_some_and(|projection| projection.distinct_wrist));
        let elbow_usable = quality.is_some_and(|q| q.shoulder && q.elbow);
        let plausible = !elbow_usable
            || arm.is_some_and(|a| {
                let elbow = vector(a.elbow.meters);
                coherent_links(
                    elbow - vector(a.shoulder.meters),
                    vector(a.wrist.meters) - elbow,
                )
            });
        let adopted = self.adoption.update(adoption_score, supported && plausible);
        let wrist_usable = adopted
            && supported
            && plausible
            && quality.is_some_and(ArmObservationQuality::follows_wrist);

        let sample = arm
            .filter(|_| wrist_usable && elbow_usable)
            .and_then(|value| measure_arm_reference(*value));
        self.calibration = update_arm_calibration(&self.calibration, sample);

        let Some(reference) = self.calibration.confirmed_length() else {
            self.presence = ChannelPresence::NONE;
            return;
        };
        self.presence = ChannelPresence::NONE;
        if !wrist_usable {
            self.pending_wrist = None;
            self.wrist_lost = !adopted;
            // A wrist can lose its lock during a sustained crossing. A
            // calibrated shoulder and elbow in the image remain useful.
            // follow_elbow requires a prior arm and never adopts the wrist.
            if (adopted || image.is_some())
                && elbow_usable
                && let Some(arm) = arm
            {
                self.follow_elbow(arm, reference);
            }
            return;
        }
        let Some(arm) = arm else { return };

        let (mut target, finger_presence) = retarget_with_finger_presence(*arm, reference);
        if elbow_usable && let Some(projection) = image {
            projection.align(&mut target);
        }
        let upper = vector(target.elbow_pole);
        let lower = vector(target.wrist) - upper;
        if !vector(target.wrist).norm_squared().is_finite()
            || vector(target.wrist).norm() > 1.5
            || (elbow_usable
                && (!coherent_links(upper, lower)
                    || !(0.5..=1.5).contains(&(upper.norm() + lower.norm()))))
        {
            self.pending_wrist = None;
            if elbow_usable && image.is_some() {
                self.follow_elbow(arm, reference);
            }
            return;
        }
        let far =
            |previous| (vector(target.wrist) - vector(previous)).norm() > profile.max_wrist_step;
        if !self.wrist_lost
            && self.source.is_some_and(|s| far(s.wrist))
            && self.pending_wrist.is_none_or(far)
        {
            self.pending_wrist = Some(target.wrist);
            // Do not freeze a visible upper arm during the one-sample
            // quarantine. Only the previously accepted forearm can move.
            if elbow_usable && image.is_some() {
                self.follow_elbow(arm, reference);
            }
            return;
        }
        self.pending_wrist = None;
        self.wrist_lost = false;

        // Pose and Hand have independent origins. Compare directions only.
        // A reversed palm cannot steer the wrist, but its digits are local.
        if !elbow_usable
            || target.palm_forward.is_some_and(|forward| {
                vector(forward).dot(&lower)
                    < vtuber_core::arm_tracking::WRIST_BEND_LIMIT_RAD.cos() * lower.norm()
            })
        {
            target.palm_normal = None;
            target.palm_forward = None;
        }
        let palm_observed = target.palm_normal.is_some() && target.palm_forward.is_some();
        target.fingers = target.fingers.map(|pose| {
            let mut pose = retarget_continuous_fingers(pose, flexion_sign);
            for (finger, present) in self.finger_visibility.iter_mut().zip(finger_presence) {
                finger.present = present;
                if present {
                    finger.last_seen = Some(captured_at);
                }
            }
            // Zero raw thumb spread maps to a closed CMC. An unseen thumb has no such target.
            if !finger_presence[4] {
                pose.thumb_cmc = [0.0; 2];
            }
            pose
        });
        let fingers_observed = target.fingers.is_some();
        let mut elbow_tracked = false;
        if elbow_usable && let Some(pole) = stabilize_elbow_pole(self.last_pole, target) {
            target.elbow_pole = pole;
            self.last_pole = Some(pole);
            elbow_tracked = true;
        }
        if !elbow_tracked && let Some(source) = self.source {
            target.elbow_pole = source.elbow_pole;
        }
        if self.smoother.is_none() {
            self.smoother = Some(ArmSmootherState::new(target));
            self.output = Some(target);
        }
        self.source = Some(target);
        self.presence = ChannelPresence {
            wrist: true,
            elbow: elbow_tracked,
            palm: palm_observed,
            fingers: fingers_observed,
        };
    }

    fn observe_motion(
        &mut self,
        presence: ChannelPresence,
        image: Option<ProjectedArm>,
        captured_at: MonoTimeNs,
        now: MonoTimeNs,
    ) {
        if let Some(smoother) = &mut self.smoother {
            smoother.wrist.observe_wrist(
                self.source.filter(|_| presence.wrist),
                image.filter(|_| presence.elbow),
                captured_at,
            );
            smoother.elbow.observe(
                self.source.filter(|_| presence.elbow).map(|t| t.elbow_pole),
                captured_at,
            );
            // Estimate the endpoint of one camera segment. An elbow has its
            // own shorter arc and must never borrow the wrist's velocity.
            let age = now.0.saturating_sub(captured_at.0) as f32 * 1e-9;
            // Use one forecast for both display ticks.
            let horizon = age.min(1.0 / 30.0) + 2.0 / 30.0;
            if presence.wrist {
                smoother.wrist.aim_at(horizon, 0.36);
            }
            smoother.elbow.aim_at(0.75 * horizon, 0.14);
        }
    }

    /// Advances the observed blends and the render-clock smoothing by one tick.
    ///
    /// The latest consumed presence is reused so a retained observation keeps
    /// feeding the same channel state on every render tick, exactly like the
    /// face pipeline's held sample. Only a completed no-person result or a
    /// quarantined teleport advances the loss timeline.
    fn advance(
        &mut self,
        now: MonoTimeNs,
        render_dt_ns: Option<u64>,
        profile: &ArmTrackingProfile,
    ) {
        let position_blend = LossBlendProfile {
            acquire: if self.adoption.returned {
                profile.reacquire_position
            } else {
                profile.blend.acquire
            },
            ..profile.blend
        };
        self.wrist_blend
            .advance(now, self.presence.wrist, &position_blend);
        self.pole_blend
            .advance(now, self.presence.elbow, &position_blend);
        // A short gesture can finish before the whole-arm acquisition ramp.
        // Restore distal joints sooner, retaining the same hold and release.
        let hand = LossBlendProfile {
            acquire: profile.blend.acquire / 4,
            ..profile.blend
        };
        self.palm_blend.advance(now, self.presence.palm, &hand);
        self.fingers_blend
            .advance(now, self.presence.fingers, &hand);
        if let (Some(mut source), Some(smoother)) = (self.source, self.smoother.as_mut()) {
            if let (Some(target), Some(previous)) = (&mut source.fingers, smoother.fingers) {
                let hold = self.finger_visibility.map(|finger| {
                    !finger.present
                        && finger.last_seen.is_some_and(|time| {
                            std::time::Duration::from_nanos(now.0.saturating_sub(time.0))
                                <= profile.blend.hold
                        })
                });
                hold_missing_fingers(target, previous.output(), hold);
            }
            let dt_sec = render_dt_ns.unwrap_or(0) as f32 * 1.0e-9;
            self.output = Some(smoother.advance(source, dt_sec));
        }
    }

    fn advance_without_observation(&mut self, now: MonoTimeNs, profile: &ArmTrackingProfile) {
        self.observe_motion(ChannelPresence::NONE, None, now, now);
        self.wrist_blend.advance(now, false, &profile.blend);
        self.pole_blend.advance(now, false, &profile.blend);
        self.palm_blend.advance(now, false, &profile.blend);
        self.fingers_blend.advance(now, false, &profile.blend);
    }
}

/// Tracking decisions for one side of the most recently consumed image.
pub struct ArmObservationStatus {
    /// Current arm position gate.
    pub adopted: bool,
    /// Number of arm length calibration samples.
    pub calibration_samples: usize,
    /// Confirmed arm length in metres.
    pub reference_m: Option<f32>,
    /// Adopted shoulder-relative wrist before position filtering, absent during loss.
    pub wrist: Option<[f32; 3]>,
}

/// Next displayed elbow and wrist, in the camera plane relative to the
/// corresponding shoulder, in units of avatar arm length. Y points up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmForecast {
    /// Predicted elbow offset.
    pub elbow: [f32; 2],
    /// Predicted wrist offset.
    pub wrist: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArmAssignment {
    Direct,
    Wrists,
    Arms,
}

impl ArmAssignment {
    /// Compare both permutations together. A crossing of the wrists alone
    /// is not evidence that Pose has reversed the anatomical labels.
    fn resolve(
        state: &ArmTrackingState,
        frame: &PoseArmFrame,
        forecast: Option<[ArmForecast; 2]>,
    ) -> Option<Self> {
        let [left, right] = forecast?;
        let observation = frame.observation.as_ref()?;
        let trace = frame.trace.as_ref()?;
        let [Some(a), Some(b)] = trace.pose_image else {
            return None;
        };
        let [width, height] = trace.image_size;
        let pixel = |[x, y]: [f32; 2]| Vector2::new(x * width as f32, -y * height as f32);
        // Fit one common image scale. A shortened or mislabelled forearm
        // must not move its own shoulder or change the opposite prediction.
        let mut pixels2 = 0.0;
        let mut lengths2 = 0.0;
        for (side, arm, image) in [
            (&state.left, &observation.left, a),
            (&state.right, &observation.right, b),
        ] {
            let length = side.calibration.confirmed_length()?.meters();
            let upper = vector(arm.elbow.meters) - vector(arm.shoulder.meters);
            let lower = vector(arm.wrist.meters) - vector(arm.elbow.meters);
            lengths2 += (upper.xy().norm_squared() + lower.xy().norm_squared()) / length.powi(2);
            pixels2 += (pixel(image.elbow) - pixel(image.shoulder)).norm_squared()
                + (pixel(image.wrist) - pixel(image.elbow)).norm_squared();
        }
        if !(pixels2 > 0.0 && lengths2 > 0.0) {
            return None;
        }
        let scale = (lengths2 / pixels2).sqrt();
        let cost = |p, q, l: [f32; 2], r: [f32; 2]| {
            let expected_l = pixel(a.shoulder) * scale + Vector2::from(l);
            let expected_r = pixel(b.shoulder) * scale + Vector2::from(r);
            let p = pixel(p) * scale;
            let q = pixel(q) * scale;
            let direct = [
                (p - expected_l).norm_squared(),
                (q - expected_r).norm_squared(),
            ];
            let swapped = [
                (q - expected_l).norm_squared(),
                (p - expected_r).norm_squared(),
            ];
            (direct, swapped)
        };
        let ([dl, dr], [sl, sr]) = cost(a.wrist, b.wrist, left.wrist, right.wrist);
        let interrupted = !state.left.presence.wrist
            || !state.right.presence.wrist
            || state.assignment != Self::Direct;
        // A single large jump can be the first sign of a label flip.
        // Prefer the given labels on ties, overlap or a normal reversal.
        if !((interrupted || dl.max(dr) > 0.55_f32.powi(2)) && sl + 0.04 < dl && sr + 0.04 < dr) {
            return None;
        }
        let ([el, er], [fl, fr]) = cost(a.elbow, b.elbow, left.elbow, right.elbow);
        if fl + fr + 0.06 < el + er {
            // A foreshortened wrist can disappear into the shoulder while
            // the other arm still identifies the pair. Continue a confirmed
            // exchange only while both elbows and wrists favour it.
            let radius: f32 = if state.assignment == Self::Arms {
                0.50
            } else {
                0.35
            };
            return (sl.min(sr) < radius.powi(2)).then_some(Self::Arms);
        }
        // If the elbows kept their identities, exchange only the distal
        // samples. Both reconnected forearms must fit the measured links.
        let compatible = |arm: &ArmLandmarks, other: &ArmLandmarks| {
            let elbow = vector(arm.elbow.meters);
            coherent_links(
                elbow - vector(arm.shoulder.meters),
                vector(other.wrist.meters) - elbow,
            )
        };
        let l = &observation.left;
        let r = &observation.right;
        // At the exit of a crossing, the closest pair is often still
        // crossed. Keep valid forearms even if the old wrists are closer.
        (sl.min(sr) < 0.35_f32.powi(2)
            && (!compatible(l, l) || !compatible(r, r))
            && compatible(l, r)
            && compatible(r, l))
        .then_some(Self::Wrists)
    }
}

/// Pure temporal state for observed arm tracking. It owns no clock or ECS.
///
/// `now` is supplied by the caller on every render tick while the latest
/// observation is re-fed. A new source sequence/capture time is adopted once;
/// retargeting, calibration, and the observed blends advance with it. A result
/// with `observation: None` is a completed "no person" inference and starts the
/// hold/return timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmTrackingState {
    assignment: ArmAssignment,
    thorax: crate::thorax::ThoraxState,
    left: ArmSideState,
    right: ArmSideState,
    last_consumed: Option<(FrameSeq, MonoTimeNs)>,
    last_arrival: Option<MonoTimeNs>,
    last_now: Option<MonoTimeNs>,
    // A preview can be replaced exactly once by the same camera sample.
    // Restore only the arms: hands never change the torso's clock.
    before_hands: Option<([ArmSideState; 2], Option<MonoTimeNs>)>,
}

impl ArmTrackingState {
    /// No calibration, no filter state, no consumed frame.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            assignment: ArmAssignment::Direct,
            left: ArmSideState::empty(),
            thorax: crate::thorax::ThoraxState::new(),
            right: ArmSideState::empty(),
            last_consumed: None,
            last_arrival: None,
            last_now: None,
            before_hands: None,
        }
    }

    /// Render-clock timestamp supplied to the most recent filter step.
    pub fn sampled_at(&self) -> Option<MonoTimeNs> {
        self.last_now
    }

    /// Gate, calibration and currently accepted position per anatomical side.
    pub fn observation_status(&self) -> [ArmObservationStatus; 2] {
        [&self.left, &self.right].map(|side| ArmObservationStatus {
            adopted: side.adoption.adopted,
            calibration_samples: side.calibration.sample_count(),
            reference_m: side
                .calibration
                .confirmed_length()
                .map(ArmReferenceLength::meters),
            wrist: side.source.filter(|_| side.presence.wrist).map(|s| s.wrist),
        })
    }

    /// Drops calibration and observation state after recalibration or capture stop.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Drops temporal state on model replacement, preserving camera arm lengths.
    pub fn reset_temporal(&mut self) {
        for side in [&mut self.left, &mut self.right] {
            *side = ArmSideState {
                calibration: side.calibration,
                ..ArmSideState::empty()
            };
        }
        self.assignment = ArmAssignment::Direct;
        self.thorax = self.thorax.without_motion();
        self.last_consumed = None;
        self.last_now = None;
        self.before_hands = None;
    }
}

impl Default for ArmTrackingState {
    fn default() -> Self {
        Self::new()
    }
}

/// Advances arm tracking by one render tick and emits a control frame.
///
/// The caller re-feeds the retained observation on every tick, exactly like the
/// face pipeline, so the arm smoother and the observed blends advance on the
/// render clock. A stale or duplicate source sequence/capture time is not
/// re-adopted, but it keeps its channels present: only a completed no-person
/// result or a quarantined teleport starts the hold/return timeline. When
/// `observation` is `None` the state only advances its display blend and no
/// frame is produced, so no fictitious source sequence is emitted.
#[must_use]
pub fn step_arm_tracking(
    previous: &ArmTrackingState,
    observation: Option<&PoseArmFrame>,
    now: MonoTimeNs,
    profile: &ArmTrackingProfile,
) -> (ArmTrackingState, Option<ArmControlFrame>) {
    step_arm_tracking_with_forecast(previous, observation, now, profile, None)
}

/// Advance with the last admitted avatar motion in unmirrored camera coordinates.
#[must_use]
pub fn step_arm_tracking_with_forecast(
    previous: &ArmTrackingState,
    observation: Option<&PoseArmFrame>,
    now: MonoTimeNs,
    profile: &ArmTrackingProfile,
    forecast: Option<[ArmForecast; 2]>,
) -> (ArmTrackingState, Option<ArmControlFrame>) {
    let mut state = *previous;
    let render_dt_ns = state.last_now.map(|last| now.0.saturating_sub(last.0));
    state.last_now = Some(now);

    let Some(frame) = observation else {
        state.before_hands = None;
        state.thorax.consume(None, profile.shoulder_visibility);
        state.thorax.advance(now, render_dt_ns, &profile.blend);
        for side in [&mut state.left, &mut state.right] {
            side.advance_without_observation(now, profile);
        }
        return (state, None);
    };

    let is_new = state.last_consumed.is_none_or(|(seq, captured_at)| {
        frame.source_seq.0 > seq.0 && frame.captured_at.0 > captured_at.0
    });
    let mut arm_dt = render_dt_ns;
    let replacement = if state.last_consumed == Some((frame.source_seq, frame.captured_at))
        && frame.trace.is_some_and(|trace| !trace.hand_pending)
    {
        state.before_hands.take().filter(|_| {
            frame.observation.is_some_and(|o| o.left.hand.is_some() || o.right.hand.is_some())
        })
    } else {
        None
    };
    if is_new {
        // Hand completion reuses the decision for this image, even if a
        // render tick has advanced the avatar in the meantime.
        state.assignment =
            ArmAssignment::resolve(previous, frame, forecast).unwrap_or(ArmAssignment::Direct);
        state.before_hands = frame
            .trace
            .is_some_and(|trace| trace.hand_pending)
            .then_some(([state.left, state.right], previous.last_now));
        state
            .thorax
            .consume(frame.observation.as_ref(), profile.shoulder_visibility);
        state.last_consumed = Some((frame.source_seq, frame.captured_at));
        state.last_arrival = Some(now);
    } else if let Some(([left, right], time)) = replacement {
        state.left = left;
        state.right = right;
        arm_dt = time.map(|last| now.0.saturating_sub(last.0));
    }
    if is_new || replacement.is_some() {
        let (mut left, mut right) = match frame.observation {
            Some(value) => (Some(value.left), Some(value.right)),
            None => (None, None),
        };
        let mut images = frame
            .trace
            .as_ref()
            .map(|trace| trace.pose_image)
            .unwrap_or_default();
        let mut hands = frame
            .trace
            .as_ref()
            .map(|trace| trace.hand_image)
            .unwrap_or_default();
        match state.assignment {
            ArmAssignment::Direct => {}
            ArmAssignment::Arms => {
                std::mem::swap(&mut left, &mut right);
                images.reverse();
                hands.reverse();
            }
            ArmAssignment::Wrists => {
                if let (Some(l), Some(r), [Some(a), Some(b)]) = (&mut left, &mut right, &mut images)
                {
                    std::mem::swap(&mut l.wrist, &mut r.wrist);
                    std::mem::swap(&mut l.hand, &mut r.hand);
                    std::mem::swap(&mut a.wrist, &mut b.wrist);
                    hands.reverse();
                }
            }
        }
        let [a, b] = images;
        let side_image = |image: Option<_>, opposite| {
            ProjectedArm::from_image(image?, opposite, frame.trace.as_ref()?.image_size)
        };
        // In a palms-down T-pose, left points +X and the thumb points +Z:
        // index cross little is +Y (dorsal), so inward flexion is negative.
        // The right hand reverses that sign. Presentation mirroring is later.
        for ((side, mut input, image, flexion_sign), hand) in [
            (&mut state.left, left, side_image(a, b), -1.0),
            (&mut state.right, right, side_image(b, a), 1.0),
        ]
        .into_iter()
        .zip(hands)
        {
            // A nearest-wrist match cannot disambiguate two overlapping
            // wrists. Retain the elbow and let the distal channels coast.
            let ambiguous = image.is_some_and(|p| !p.distinct_wrist) && hand.is_some();
            if ambiguous && let Some(value) = &mut input {
                value.hand = None;
            }
            side.consume(
                input.as_ref(),
                image,
                frame.captured_at,
                profile,
                flexion_sign,
            );
            // Both publications describe one pose. A late hand can add
            // finger data, but it must not lengthen the pose forecast.
            side.observe_motion(
                side.presence,
                image,
                frame.captured_at,
                state.last_arrival.unwrap_or(now),
            );
        }
    }
    for side in [&mut state.left, &mut state.right] {
        side.advance(now, arm_dt, profile);
    }
    let thorax = state.thorax.advance(now, render_dt_ns, &profile.blend);

    let Some((source_seq, captured_at)) = state.last_consumed else {
        return (state, None);
    };
    // A 30 Hz sample can span two display ticks. Count a missed deadline
    // from arrival, excluding the inference time of a newly delivered pose.
    const WRIST_DEADLINE_NS: u64 = 1_000_000_000 / 30 + 1_000_000_000 / 120;
    let current = state
        .last_arrival
        .is_some_and(|t| now.0.saturating_sub(t.0) <= WRIST_DEADLINE_NS);
    let control = ArmControlFrame {
        thorax,
        source_seq,
        captured_at,
        produced_at: now,
        position_source: [state.left.presence, state.right.presence].map(|seen| {
            if current && seen.wrist {
                ArmPositionSource::Wrist
            } else if current && seen.elbow {
                ArmPositionSource::ElbowOnly
            } else {
                ArmPositionSource::Missing
            }
        }),
        targets: ArmTrackingTargets {
            left: state.left.output,
            right: state.right.output,
        },
        weights: ArmBlendWeights {
            left: state.left.weights(),
            right: state.right.weights(),
        },
    };
    (state, Some(control))
}

fn perpendicular(value: Vector3<f32>, axis: Vector3<f32>) -> Vector3<f32> {
    value - axis * value.dot(&axis)
}

fn finite_normalized(value: Vector3<f32>) -> Option<Vector3<f32>> {
    let length_squared = value.norm_squared();
    (value.iter().all(|component| component.is_finite())
        && length_squared.is_finite()
        && length_squared > f32::EPSILON)
        .then(|| value / length_squared.sqrt())
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )] // tests may panic (AGENTS.md)
    use super::*;
    use vtuber_core::arm_tracking::{HandWorldLandmarks, PoseWorldLandmark};

    fn point(meters: [f32; 3]) -> PoseWorldLandmark {
        PoseWorldLandmark {
            meters,
            visibility: Some(1.0),
            presence: Some(1.0),
        }
    }

    /// A hand detection with no usable palm plane: the zeroed landmarks cannot
    /// form a normal, so the palm channel stays absent even though the hand was
    /// detected.
    fn detected_hand(handedness: f32) -> HandWorldLandmarks {
        HandWorldLandmarks {
            landmarks: [point([0.0, 0.0, 0.0]); 21],
            handedness_score: Some(handedness),
        }
    }

    fn arm() -> ArmLandmarks {
        ArmLandmarks {
            shoulder: point([0.0, 0.0, 0.0]),
            elbow: point([0.3, 0.0, 0.0]),
            wrist: point([0.3, -0.4, 0.0]),
            hand: Some(detected_hand(1.0)),
        }
    }

    fn target(value: f32) -> ArmTrackingTarget {
        ArmTrackingTarget {
            wrist: [value; 3],
            elbow_pole: [value; 3],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        }
    }

    fn palm_target(normal: [f32; 3]) -> ArmTrackingTarget {
        ArmTrackingTarget {
            palm_normal: Some(normal),
            palm_forward: Some([0.0, 1.0, 0.0]),
            ..target(0.0)
        }
    }

    const RENDER_STEP_SEC: f32 = 1.0 / 60.0;

    fn near(a: [f32; 3], b: [f32; 3]) {
        assert!((vector(a) - vector(b)).norm() < 1.0e-5, "{a:?} != {b:?}");
    }

    #[test]
    fn calibration_is_total_bone_length_not_shoulder_wrist_distance() {
        let reference = measure_arm_reference(arm()).unwrap();
        assert!((reference.meters() - 0.7).abs() < 1.0e-6);
    }

    #[test]
    fn retarget_removes_translation_and_converts_pose_basis() {
        let reference = measure_arm_reference(arm()).unwrap();
        let original = retarget_arm_landmarks(arm(), reference);
        near(original.wrist, [3.0 / 7.0, 4.0 / 7.0, 0.0]);
        let shift =
            |p: PoseWorldLandmark| point(array(vector(p.meters) + Vector3::new(1.0, 2.0, 3.0)));
        let a = arm();
        let translated = ArmLandmarks {
            shoulder: shift(a.shoulder),
            elbow: shift(a.elbow),
            wrist: shift(a.wrist),
            hand: a.hand,
        };
        near(
            retarget_arm_landmarks(translated, reference).wrist,
            original.wrist,
        );
        let closer = ArmLandmarks {
            wrist: point([0.3, -0.4, -0.2]),
            ..a
        };
        assert!(retarget_arm_landmarks(closer, reference).wrist[2] > 0.0);
    }

    /// 21 hand world landmarks with the wrist, index MCP, and pinky MCP set.
    fn hand_with(wrist: [f32; 3], index_mcp: [f32; 3], pinky_mcp: [f32; 3]) -> HandWorldLandmarks {
        let landmarks = std::array::from_fn(|index| match index {
            0 => point(wrist),
            5 => point(index_mcp),
            17 => point(pinky_mcp),
            _ => point(wrist),
        });
        HandWorldLandmarks {
            landmarks,
            handedness_score: Some(1.0),
        }
    }

    /// Hand keypoints whose canonical palm normal points toward the camera (+Z).
    fn hand_toward_camera(wrist: [f32; 3]) -> HandWorldLandmarks {
        let wrist = vector(wrist);
        hand_with(
            array(wrist),
            array(wrist + Vector3::new(0.01, -0.02, 0.0)),
            array(wrist + Vector3::new(-0.01, -0.02, 0.0)),
        )
    }

    /// Hand keypoints whose canonical palm normal points away from the camera.
    fn hand_away_from_camera(wrist: [f32; 3]) -> HandWorldLandmarks {
        let wrist = vector(wrist);
        hand_with(
            array(wrist),
            array(wrist + Vector3::new(-0.01, -0.02, 0.0)),
            array(wrist + Vector3::new(0.01, -0.02, 0.0)),
        )
    }

    #[test]
    fn retarget_maps_hand_landmarks_to_a_canonical_palm_normal() {
        let reference = measure_arm_reference(arm()).unwrap();
        let posed = ArmLandmarks {
            hand: Some(hand_with(
                [0.3, -0.4, 0.0],
                [0.31, -0.4, 0.0],
                [0.30, -0.38, 0.0],
            )),
            ..arm()
        };
        let target = retarget_arm_landmarks(posed, reference);
        near(target.palm_normal.unwrap(), [0.0, 0.0, -1.0]);
        near(
            target.palm_forward.unwrap(),
            [
                std::f32::consts::FRAC_1_SQRT_2,
                -std::f32::consts::FRAC_1_SQRT_2,
                0.0,
            ],
        );

        // A rigid translation of the whole hand keeps the normal fixed.
        let shift =
            |p: PoseWorldLandmark| point(array(vector(p.meters) + Vector3::new(1.0, 2.0, 3.0)));
        let translated_hand = posed.hand.map(|hand| {
            let mut landmarks = hand.landmarks;
            for landmark in landmarks.iter_mut() {
                *landmark = shift(*landmark);
            }
            HandWorldLandmarks {
                landmarks,
                handedness_score: hand.handedness_score,
            }
        });
        let translated = ArmLandmarks {
            shoulder: shift(posed.shoulder),
            elbow: shift(posed.elbow),
            wrist: shift(posed.wrist),
            hand: translated_hand,
        };
        near(
            retarget_arm_landmarks(translated, reference)
                .palm_normal
                .unwrap(),
            target.palm_normal.unwrap(),
        );
        assert_eq!(retarget_arm_landmarks(arm(), reference).palm_normal, None);

        assert_eq!(
            retarget_arm_landmarks(translated, reference).palm_forward,
            target.palm_forward
        );

        // Collinear MCPs span no plane: no fabricated normal.
        let flat = ArmLandmarks {
            hand: Some(hand_with(
                [0.3, -0.4, 0.0],
                [0.31, -0.4, 0.0],
                [0.32, -0.4, 0.0],
            )),
            ..arm()
        };
        assert_eq!(retarget_arm_landmarks(flat, reference).palm_normal, None);
    }

    #[test]
    fn palm_quality_is_the_presence_of_a_hand_detection() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let detected = ArmLandmarks {
            hand: Some(hand_with(
                [0.3, -0.4, 0.0],
                [0.31, -0.4, 0.0],
                [0.30, -0.38, 0.0],
            )),
            ..base
        };
        // The Hand Landmarker reports no landmark quality, so any detection is
        // an observed palm — including one whose left/right label was ambiguous.
        let ambiguous = ArmLandmarks {
            hand: detected.hand.map(|mut hand| {
                hand.handedness_score = Some(0.1);
                hand
            }),
            ..base
        };
        assert!(assess_arm_observation(&detected, &profile).palm);
        assert!(assess_arm_observation(&ambiguous, &profile).palm);
        assert!(
            !assess_arm_observation(&ArmLandmarks { hand: None, ..base }, &profile).palm,
            "no detection means no palm observation"
        );
    }

    #[test]
    fn an_ambiguous_handedness_label_does_not_drop_a_visible_arm() {
        // Pose sees the whole arm and the Hand Landmarker found the hand, but
        // the left/right label was ambiguous. The arm must stay adopted: the
        // handedness score says nothing about how well located the arm is.
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let ambiguous = ArmLandmarks {
            hand: base.hand.map(|mut hand| {
                hand.handedness_score = Some(0.05);
                hand
            }),
            ..base
        };
        let state = tracked_state(ambiguous, &profile);
        assert_eq!(state.left.weights().wrist, 1.0);
        assert_eq!(state.right.weights().wrist, 1.0);
    }

    #[test]
    fn calibration_scale_is_frozen_when_observed_reach_changes() {
        let a = arm();
        let reference = measure_arm_reference(a).unwrap();
        let extended = ArmLandmarks {
            wrist: point([0.6, 0.0, 0.0]),
            ..a
        };
        near(
            retarget_arm_landmarks(extended, reference).wrist,
            [6.0 / 7.0, 0.0, 0.0],
        );
    }

    #[test]
    fn subject_scale_does_not_change_normalized_targets() {
        let a = arm();
        let twice = |p: PoseWorldLandmark| point(array(vector(p.meters) * 2.0));
        let b = ArmLandmarks {
            shoulder: twice(a.shoulder),
            elbow: twice(a.elbow),
            wrist: twice(a.wrist),
            hand: a.hand,
        };
        let a = retarget_arm_landmarks(a, measure_arm_reference(a).unwrap());
        let b = retarget_arm_landmarks(b, measure_arm_reference(b).unwrap());
        near(a.wrist, b.wrist);
        near(a.elbow_pole, b.elbow_pole);
    }

    #[test]
    fn zero_bone_has_no_calibration_instead_of_a_default_length() {
        let a = arm();
        assert_eq!(
            measure_arm_reference(ArmLandmarks {
                elbow: a.shoulder,
                ..a
            }),
            None
        );
        assert_eq!(
            measure_arm_reference(ArmLandmarks {
                wrist: a.elbow,
                ..a
            }),
            None
        );
    }

    #[test]
    fn palm_axes_remain_rigid_through_a_turn_loss_and_reacquisition() {
        let initial = ArmTrackingTarget {
            palm_normal: Some([0.0, 0.0, 1.0]),
            palm_forward: Some([0.0, 1.0, 0.0]),
            ..target(0.0)
        };
        // A rigid half-turn swaps Y/Z. Filtering these two unit vectors
        // separately takes opposite arcs and collapses the palm frame.
        let turned = ArmTrackingTarget {
            palm_normal: initial.palm_forward,
            palm_forward: initial.palm_normal,
            ..initial
        };
        for dt in [1.0 / 30.0, 1.0 / 60.0, 1.0 / 120.0] {
            let mut smoother = ArmSmootherState::new(initial);
            for (goal, ticks) in [
                (turned, 3),
                (
                    ArmTrackingTarget {
                        palm_normal: None,
                        palm_forward: None,
                        ..turned
                    },
                    20,
                ),
                (initial, 120),
            ] {
                for _ in 0..ticks {
                    let output = smoother.advance(goal, dt);
                    let normal = vector(output.palm_normal.unwrap());
                    let forward = vector(output.palm_forward.unwrap());
                    assert!(
                        normal.dot(&forward).abs() < 2.0e-6,
                        "a palm must stay orthogonal: {normal:?}, {forward:?}"
                    );
                    assert!((normal.norm() - 1.0).abs() < 2.0e-6);
                    assert!((forward.norm() - 1.0).abs() < 2.0e-6);
                }
            }
        }
    }

    #[test]
    fn constant_input_converges_without_bias_at_render_rates() {
        for step_sec in [1.0 / 30.0, RENDER_STEP_SEC] {
            let target = target(0.3);
            let mut smoother = ArmSmootherState::new(target);
            let mut value = target;
            for _ in 0..120 {
                value = smoother.advance(target, step_sec);
            }
            assert_eq!(value, target);
        }
    }

    #[test]
    fn a_step_target_converges_monotonically_without_overshoot() {
        let mut smoother = ArmSmootherState::new(target(0.0));
        let mut previous = 0.0;
        for _ in 0..120 {
            let value = smoother.advance(target(1.0), RENDER_STEP_SEC);
            assert!(value.wrist[0] >= previous);
            assert!(value.wrist[0] <= 1.0);
            previous = value.wrist[0];
        }
        assert!(previous > 0.99);
    }

    #[test]
    fn stationary_jitter_is_reduced_and_calls_are_deterministic() {
        let mut smoother = ArmSmootherState::new(target(0.0));
        let mut squared = 0.0;
        for frame in 0..240 {
            let raw = target(if frame % 2 == 0 { 0.01 } else { -0.01 });
            let mut copy = smoother;
            let value = smoother.advance(raw, RENDER_STEP_SEC);
            assert_eq!(value, copy.advance(raw, RENDER_STEP_SEC));
            squared += value.wrist[0].powi(2);
        }
        assert!((squared / 240.0).sqrt() < 0.005);
    }

    #[test]
    fn stationary_endpoints_damp_elbow_noise_at_camera_and_render_rates() {
        let initial = ArmTrackingTarget {
            wrist: [0.0, 0.0, 0.8],
            elbow_pole: [0.3, -0.2, 0.4],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        for fps in [30, 60, 120] {
            let mut smoother = ArmSmootherState::new(initial);
            let mut squared = 0.0;
            for tick in 0..fps * 4 {
                let sample = tick / (fps / 30);
                let phase = sample as f32 * std::f32::consts::TAU * 3.0 / 30.0;
                let mut observed = initial;
                observed.elbow_pole[1] += 0.03 * phase.sin();
                if tick % (fps / 30) == 0 {
                    let time = MonoTimeNs(sample as u64 * 1_000_000_000 / 30);
                    smoother.wrist.observe(Some(observed.wrist), time);
                    smoother.elbow.observe(Some(observed.elbow_pole), time);
                }
                let output = smoother.advance(observed, 1.0 / fps as f32);
                assert_eq!(output.wrist, initial.wrist);
                if tick >= fps {
                    squared += (output.elbow_pole[1] - initial.elbow_pole[1]).powi(2);
                }
            }
            let rms = (squared / (fps * 3) as f32).sqrt();
            assert!(rms < 0.003, "{fps} Hz: elbow jitter RMS {rms}");
            let mut output = initial;
            for _ in 0..fps * 4 {
                output = smoother.advance(initial, 1.0 / fps as f32);
            }
            near(output.elbow_pole, initial.elbow_pole);
        }
    }

    #[test]
    fn a_stationary_elbow_does_not_inherit_wrist_noise() {
        let initial = ArmTrackingTarget {
            wrist: [0.0, 0.0, 0.8],
            elbow_pole: [0.3, -0.2, 0.4],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        for fps in [30, 60, 120] {
            let mut smoother = ArmSmootherState::new(initial);
            let mut largest = 0.0_f32;
            for tick in 0..fps * 4 {
                let sample = tick / (fps / 30);
                let phase = sample as f32 * std::f32::consts::TAU * 3.0 / 30.0;
                let mut observed = initial;
                // A stationary elbow with noisy wrist depth is also a valid
                // forearm motion. The elbow observation did not move.
                observed.wrist[2] += 0.03 * phase.sin();
                if tick % (fps / 30) == 0 {
                    let time = MonoTimeNs(sample as u64 * 1_000_000_000 / 30);
                    smoother.wrist.observe(Some(observed.wrist), time);
                    smoother.elbow.observe(Some(observed.elbow_pole), time);
                }
                let output = smoother.advance(observed, 1.0 / fps as f32);
                largest =
                    largest.max((vector(output.elbow_pole) - vector(initial.elbow_pole)).norm());
            }
            assert!(
                largest < 1.0e-5,
                "{fps} Hz: invented elbow displacement {largest}"
            );
        }
    }

    #[test]
    fn moving_wrist_and_elbow_follow_their_own_observations_without_overshoot() {
        let initial = ArmTrackingTarget {
            wrist: [0.0, 0.0, 0.8],
            elbow_pole: [0.3, -0.2, 0.4],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        let mut smoother = ArmSmootherState::new(initial);
        let mut moved = initial;
        moved.wrist[0] += 0.4;
        moved.elbow_pole[0] += 0.2;
        let mut previous = initial;
        smoother.wrist.observe(Some(initial.wrist), MonoTimeNs(0));
        smoother
            .elbow
            .observe(Some(initial.elbow_pole), MonoTimeNs(0));
        for tick in 0..180 {
            if tick % 2 == 0 {
                let time = MonoTimeNs((tick / 2 + 1) * 1_000_000_000 / 30);
                smoother.wrist.observe(Some(moved.wrist), time);
                smoother.elbow.observe(Some(moved.elbow_pole), time);
            }
            let output = smoother.advance(moved, 1.0 / 60.0);
            assert!(output.wrist[0] >= previous.wrist[0]);
            assert!(
                output.elbow_pole[0] >= previous.elbow_pole[0],
                "elbow reversed on tick {tick}: {} -> {}",
                previous.elbow_pole[0],
                output.elbow_pole[0]
            );
            assert!(output.wrist[0] <= moved.wrist[0] + 1.0e-6);
            assert!(output.elbow_pole[0] <= moved.elbow_pole[0] + 1.0e-6);
            if tick == 23 {
                // Intentional motion must still arrive: over 80% wrist response
                // and 74% elbow response within 400 ms, including a fast step.
                assert!(output.wrist[0] > 0.4 * 0.80);
                assert!(output.elbow_pole[0] - initial.elbow_pole[0] > 0.2 * 0.74);
            }
            previous = output;
        }
        let output = smoother.advance(moved, 1.0 / 60.0);
        near(output.wrist, moved.wrist);
        near(output.elbow_pole, moved.elbow_pole);
    }

    #[test]
    fn a_fast_hand_is_not_slowed_by_its_distance() {
        // A hand crossing the body is motion, not a jump. Its planar response
        // may accelerate, but must never follow a smaller fraction than a drift.
        let target = |value: f32| ArmTrackingTarget {
            wrist: [value, 0.0, 0.0],
            elbow_pole: [value, 0.0, 0.0],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        let dt = 1.0 / 60.0;
        let followed = |distance: f32| {
            let mut smoother = ArmSmootherState::new(target(0.0));
            smoother
                .wrist
                .observe(Some(target(0.0).wrist), MonoTimeNs(0));
            smoother
                .wrist
                .observe(Some(target(distance).wrist), MonoTimeNs(33_333_333));
            smoother.advance(target(distance), dt).wrist[0] / distance
        };
        // A slow drift and a hand thrown across the body in one observation.
        let slow = followed(0.05);
        let fast = followed(1.5);
        assert!(
            fast >= slow,
            "a faster motion must not get a slower response: {slow} vs {fast}"
        );
    }

    #[test]
    fn a_teleport_is_rejected_before_it_reaches_the_smoother() {
        // The position response follows adopted targets, so the discontinuity guard
        // is `max_wrist_step` rather than a stiffer filter. A wrist more than
        // one calibrated arm length away in a single observation is dropped and
        // never becomes a target; a plausible step is followed.
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let settled = state.left.source.unwrap();

        let teleport = arm_at([-0.3, 0.0, 0.0], [-0.5, -0.4, 0.0]);
        let now = TRACKED_FRAMES * OBSERVATION_STEP_NS;
        let _ = feed(&mut state, teleport, 500, now, &profile);
        assert_eq!(state.left.source, Some(settled));

        // The same distance reached over several observations is ordinary motion
        // and is adopted, because the guard looks at one step, not at speed.
        let mut state = tracked_state(base, &profile);
        for step in 1..=10u64 {
            let fraction = step as f32 / 10.0;
            let turn =
                Rotation3::from_axis_angle(&Vector3::y_axis(), fraction * std::f32::consts::PI);
            let moved = arm_at(
                array(turn * vector(base.elbow.meters)),
                array(turn * vector(base.wrist.meters)),
            );
            let now = TRACKED_FRAMES * OBSERVATION_STEP_NS + step * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, moved, 500 + step, now, &profile);
        }
        assert_ne!(state.left.source, Some(settled));
    }

    fn low_visibility(point: PoseWorldLandmark) -> PoseWorldLandmark {
        PoseWorldLandmark {
            visibility: Some(0.1),
            ..point
        }
    }

    fn arm_at(elbow: [f32; 3], wrist: [f32; 3]) -> ArmLandmarks {
        ArmLandmarks {
            shoulder: point([0.0, 0.0, 0.0]),
            elbow: point(elbow),
            wrist: point(wrist),
            hand: Some(detected_hand(1.0)),
        }
    }

    fn observation(
        left: ArmLandmarks,
        right: ArmLandmarks,
    ) -> vtuber_core::arm_tracking::PoseArmObservation {
        vtuber_core::arm_tracking::PoseArmObservation {
            hips: None,
            left,
            right,
        }
    }

    fn pose_frame(
        seq: u64,
        captured_ns: u64,
        observation: Option<vtuber_core::arm_tracking::PoseArmObservation>,
    ) -> PoseArmFrame {
        PoseArmFrame {
            source_seq: FrameSeq(seq),
            captured_at: MonoTimeNs(captured_ns),
            inference_finished_at: MonoTimeNs(captured_ns),
            trace: None,
            observation,
        }
    }

    const OBSERVATION_STEP_NS: u64 = 33_333_333;

    /// Feeds one new observation and advances the state.
    fn feed(
        state: &mut ArmTrackingState,
        arm: ArmLandmarks,
        seq: u64,
        now_ns: u64,
        profile: &ArmTrackingProfile,
    ) -> Option<ArmControlFrame> {
        let frame = pose_frame(seq, now_ns, Some(observation(arm, arm)));
        let (next, control) = step_arm_tracking(state, Some(&frame), MonoTimeNs(now_ns), profile);
        *state = next;
        control
    }

    /// Re-feeds the same retained observation for one render tick.
    fn feed_held(
        state: &mut ArmTrackingState,
        arm: ArmLandmarks,
        seq: u64,
        captured_ns: u64,
        now_ns: u64,
        profile: &ArmTrackingProfile,
    ) -> Option<ArmControlFrame> {
        let frame = pose_frame(seq, captured_ns, Some(observation(arm, arm)));
        let (next, control) = step_arm_tracking(state, Some(&frame), MonoTimeNs(now_ns), profile);
        *state = next;
        control
    }

    /// Frames needed to settle calibration and the acquire ramp.
    const TRACKED_FRAMES: u64 = ARM_CALIBRATION_CAPACITY as u64 + 45;

    /// Tracks a steady arm until calibration and the blends are fully settled.
    fn tracked_state(arm: ArmLandmarks, profile: &ArmTrackingProfile) -> ArmTrackingState {
        let mut state = ArmTrackingState::new();
        for seq in 0..TRACKED_FRAMES {
            let now = seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, arm, seq, now, profile);
        }
        state
    }

    #[test]
    fn model_reset_preserves_arm_lengths_but_drops_temporal_state() {
        let profile = ArmTrackingProfile::default();
        let mut state = tracked_state(arm(), &profile);
        let left_length = state.left.calibration.confirmed_length();
        assert!(left_length.is_some());
        state.reset_temporal();
        assert_eq!(state.left.calibration.confirmed_length(), left_length);
        assert_eq!(state.right.calibration.confirmed_length(), left_length);
        assert!(state.last_consumed.is_none());
        assert!(state.last_now.is_none());
        assert!(state.left.output.is_none());
        assert!(state.left.smoother.is_none());
        let (next, control) = step_arm_tracking(&state, None, MonoTimeNs(1), &profile);
        assert!(control.is_none());
        state = next;
        state.reset();
        assert!(state.left.calibration.confirmed_length().is_none());
        assert!(state.right.calibration.confirmed_length().is_none());
    }

    fn hidden_arm(base: ArmLandmarks) -> ArmLandmarks {
        ArmLandmarks {
            shoulder: low_visibility(base.shoulder),
            elbow: low_visibility(base.elbow),
            wrist: low_visibility(base.wrist),
            hand: None,
        }
    }

    #[test]
    fn tracking_commutes_with_side_exchange_through_loss_recovery_and_reset() {
        let reflect_arm = |mut arm: ArmLandmarks| {
            for point in [&mut arm.shoulder, &mut arm.elbow, &mut arm.wrist] {
                point.meters[0] = -point.meters[0];
            }
            if let Some(hand) = &mut arm.hand {
                for point in &mut hand.landmarks {
                    point.meters[0] = -point.meters[0];
                }
            }
            arm
        };
        let check_target = |actual: Option<ArmTrackingTarget>,
                            expected: Option<ArmTrackingTarget>| {
            assert_eq!(actual.is_some(), expected.is_some());
            let (Some(actual), Some(expected)) = (actual, expected) else {
                return;
            };
            near(actual.wrist, expected.wrist);
            near(actual.elbow_pole, expected.elbow_pole);
            for (actual, expected) in [
                (actual.palm_normal, expected.palm_normal),
                (actual.palm_forward, expected.palm_forward),
            ] {
                assert_eq!(actual.is_some(), expected.is_some());
                if let (Some(actual), Some(expected)) = (actual, expected) {
                    near(actual, expected);
                }
            }
            assert_eq!(actual.fingers.is_some(), expected.fingers.is_some());
            if let (Some(actual), Some(expected)) = (actual.fingers, expected.fingers) {
                let channels = |pose: HandFingerPose| {
                    pose.fingers
                        .into_iter()
                        .flatten()
                        .chain(pose.spread)
                        .chain(pose.thumb)
                        .chain([pose.thumb_spread])
                        .chain(pose.thumb_cmc)
                };
                for (actual, expected) in channels(actual).zip(channels(expected)) {
                    assert!((actual - expected).abs() < 1.0e-5, "{actual} != {expected}");
                }
            }
        };
        let profile = ArmTrackingProfile::default();
        let mut original = ArmTrackingState::new();
        let mut reflected = ArmTrackingState::new();
        let mut tracked_ticks = 0;
        for seq in 0..360 {
            if seq == 270 {
                original.reset_temporal();
                reflected.reset_temporal();
            }
            let t = seq as f32 * 0.04;
            let curl = if seq < 80 { 0.0 } else { -0.7 };
            let mut left = ArmLandmarks {
                hand: Some(flat_hand([[curl; 3]; 4], [curl; 2])),
                ..arm()
            };
            let turn = Rotation3::from_euler_angles(t.sin(), 1.5 * t.cos(), 0.3 * t.sin());
            for point in &mut left.hand.as_mut().unwrap().landmarks {
                point.meters = array(turn * vector(point.meters));
            }
            left.wrist.meters[2] = 0.1 * t.sin();
            // Different per-side lengths, poses and loss histories must remain
            // independent even though every update uses the same algorithm.
            let mut right = reflect_arm(ArmLandmarks {
                elbow: point([0.35, 0.0, 0.0]),
                wrist: point([0.35, -0.45, 0.0]),
                hand: Some(flat_hand([[0.0; 3]; 4], [0.0; 2])),
                ..arm()
            });
            if (100..155).contains(&seq) {
                left.hand = None;
            }
            if (190..225).contains(&seq) {
                right = hidden_arm(right);
            }
            let now = seq * OBSERVATION_STEP_NS;
            let (frame, reflected_frame) = if (250..260).contains(&seq) {
                (pose_frame(seq, now, None), pose_frame(seq, now, None))
            } else {
                (
                    pose_frame(seq, now, Some(observation(left, right))),
                    pose_frame(
                        seq,
                        now,
                        Some(observation(reflect_arm(right), reflect_arm(left))),
                    ),
                )
            };
            for tick in 0..2 {
                let now = MonoTimeNs(now + tick * (OBSERVATION_STEP_NS / 2));
                let absent = (240..250).contains(&seq);
                let (next, control) =
                    step_arm_tracking(&original, (!absent).then_some(&frame), now, &profile);
                let (next_reflected, reflected_control) = step_arm_tracking(
                    &reflected,
                    (!absent).then_some(&reflected_frame),
                    now,
                    &profile,
                );
                original = next;
                reflected = next_reflected;
                assert_eq!(control.is_some(), reflected_control.is_some());
                if let (Some(control), Some(reflected_control)) = (control, reflected_control) {
                    let expected = control.targets.mirrored();
                    check_target(reflected_control.targets.left, expected.left);
                    check_target(reflected_control.targets.right, expected.right);
                    assert_eq!(reflected_control.weights, control.weights.mirrored());
                    if control.weights.left.fingers > 0.9 && control.weights.right.fingers > 0.9 {
                        tracked_ticks += 1;
                    }
                }
                for (actual, expected) in [
                    (&reflected.left, &original.right),
                    (&reflected.right, &original.left),
                ] {
                    assert_eq!(actual.calibration, expected.calibration);
                    assert_eq!(actual.weights(), expected.weights());
                }
            }
        }
        assert!(
            tracked_ticks > 100,
            "exercise actual tracked fingers, not only missing output"
        );
        assert_ne!(original.left.calibration, original.right.calibration);
    }

    #[test]
    fn elbow_plane_rotation_is_rate_limited_and_converges() {
        let target = |pole: [f32; 3]| ArmTrackingTarget {
            wrist: [0.0, 0.0, 1.0],
            elbow_pole: pole,
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        let dt = 1.0 / 60.0;
        let mut smoother = ArmSmootherState::new(target([1.0, 0.0, 0.0]));
        let axis = vector([0.0, 0.0, 1.0]);
        let mut previous = smoother.advance(target([1.0, 0.0, 0.0]), dt).elbow_pole;

        // A one-observation quarter turn is paced out at the capped rate.
        let mut turned = 0.0;
        for _ in 0..240 {
            let value = smoother.advance(target([0.0, 1.0, 0.0]), dt).elbow_pole;
            let before = perpendicular(vector(previous), axis).normalize();
            let after = perpendicular(vector(value), axis).normalize();
            let step = before.dot(&after).clamp(-1.0, 1.0).acos();
            assert!(
                step <= ELBOW_PLANE_MAX_RATE_RAD_PER_SEC * dt + 1.0e-4,
                "the plane must not turn faster than the cap: {step}"
            );
            turned += step;
            previous = value;
        }
        let final_dir = perpendicular(vector(previous), axis).normalize();
        assert!(
            final_dir.dot(&Vector3::new(0.0, 1.0, 0.0)) > 0.99,
            "the plane must reach the observation: {final_dir:?}"
        );
        assert!(
            (turned - std::f32::consts::FRAC_PI_2).abs() < 0.05,
            "the total turn must equal the observation, got {turned}"
        );
    }

    #[test]
    fn arm_adoption_gate_requires_consecutive_good_frames() {
        let mut gate = ArmAdoptionGate::new();
        assert!(!gate.update(Some(0.9), true));
        assert!(!gate.update(Some(0.2), true), "a bad frame resets progress");
        for _ in 0..ARM_GOOD_FRAMES - 1 {
            assert!(!gate.update(Some(0.9), true));
        }
        assert!(
            gate.update(Some(0.9), true),
            "four consecutive good frames adopt"
        );

        // Band values hold the current state without counting either way.
        for _ in 0..10 {
            assert!(gate.update(Some(0.55), true));
        }
        for _ in 0..ARM_BAD_FRAMES - 1 {
            assert!(gate.update(Some(0.2), true));
        }
        assert!(
            !gate.update(Some(0.2), true),
            "six consecutive bad frames lose it"
        );
        assert!(!gate.update(None, true), "a missing score is not good");
    }

    #[test]
    fn unsupported_visibility_cannot_start_or_sustain_tracking() {
        let mut gate = ArmAdoptionGate::new();
        // Perfect Pose visibility with no detected hand is the hidden-limb
        // hallucination a Pose arm produces on its own.
        for _ in 0..ARM_GOOD_FRAMES * 2 {
            assert!(!gate.update(Some(1.0), false));
        }
        assert!(
            !gate.returned,
            "an arm that was never adopted has no return"
        );
        for _ in 0..ARM_GOOD_FRAMES - 1 {
            assert!(!gate.update(Some(1.0), true));
        }
        assert!(gate.update(Some(1.0), true));
        for _ in 0..ARM_BAD_FRAMES - 1 {
            assert!(gate.update(Some(1.0), false));
        }
        assert!(!gate.update(Some(1.0), false));
        assert!(gate.returned);
    }

    fn camera_frame(seq: u64, source: &str) -> PoseArmFrame {
        use vtuber_core::arm_tracking::{ArmImageLandmarks, PoseInferenceTrace};
        let mut left = curled_arm(-0.7);
        if source != "hand" {
            left.hand = None;
        }
        if source == "hiddenElbow" {
            left.elbow = low_visibility(left.elbow);
        }
        if source == "visibleAgain" {
            left.wrist.visibility = Some(0.6);
        }
        if source == "partialElbow" {
            left.elbow.visibility = Some(0.55);
        }
        if source == "folded" {
            left.wrist = point([0.0, 0.0, 0.0]);
        }
        let mut frame = pose_frame(
            seq,
            seq * OBSERVATION_STEP_NS,
            Some(observation(left, arm())),
        );
        let pose = ArmImageLandmarks {
            shoulder: [0.5, 0.5],
            elbow: [0.65, 0.5],
            wrist: match source {
                "outside" => [1.1, 0.1],
                "foreshortened" => [0.51, 0.43],
                _ => [0.65, 0.1],
            },
        };
        let other = ArmImageLandmarks {
            elbow: if source == "overlap" {
                pose.elbow
            } else {
                [0.35, 0.5]
            },
            wrist: if source == "overlap" {
                pose.wrist
            } else {
                [0.35, 0.1]
            },
            ..pose
        };
        frame.trace = Some(PoseInferenceTrace {
            image_size: [1280, 640],
            started_at: frame.captured_at,
            pose_interval: [frame.captured_at; 2],
            hand_pending: source == "preview",
            hand_interval: None,
            detected_hands: None,
            pose_image: [Some(pose), Some(other)],
            hand_image: [None; 2],
        });
        frame
    }

    #[test]
    fn repeated_impossible_bends_never_recalibrate_or_replace_the_wrist() {
        let profile = ArmTrackingProfile::default();
        let mut state = tracked_state(arm(), &profile);
        let before = state.left.source.unwrap();
        for i in 0..12 {
            let bad = arm_at([0.3, 0.0, 0.0], [0.0, 0.0, 0.0]);
            let _ = feed(
                &mut state,
                bad,
                500 + i,
                SETTLED_NS + i * OBSERVATION_STEP_NS,
                &profile,
            );
            assert!(!state.left.presence.wrist);
            assert!(state.left.pending_wrist.is_none());
            near(state.left.source.unwrap().wrist, before.wrist);
        }
    }

    #[test]
    fn a_returning_pair_follows_the_predicted_chains_once_per_image() {
        let profile = ArmTrackingProfile::default();
        let mut state = tracked_state(arm(), &profile);
        state.left.presence.wrist = false;
        state.left.wrist_lost = true;
        let prediction = |x: f32| ArmForecast {
            elbow: [x, 0.0],
            wrist: [x, 4.0 / 7.0],
        };
        let pair = [prediction(-3.0 / 7.0), prediction(3.0 / 7.0)];
        let preview = camera_frame(500, "preview");
        let (pending, _) = step_arm_tracking_with_forecast(
            &state,
            Some(&preview),
            preview.captured_at,
            &profile,
            Some(pair),
        );
        assert_eq!(pending.assignment, ArmAssignment::Arms);
        assert!(pending.left.source.unwrap().wrist[0] < 0.0);
        let reversed = [pair[1], pair[0]];
        let hand = camera_frame(500, "hand");
        let (complete, _) = step_arm_tracking_with_forecast(
            &pending,
            Some(&hand),
            hand.captured_at,
            &profile,
            Some(reversed),
        );
        assert_eq!(complete.assignment, ArmAssignment::Arms);
        assert!(complete.right.presence.fingers && !complete.left.presence.fingers);
        let mut wrists = preview;
        let [Some(a), Some(b)] = &mut wrists.trace.as_mut().unwrap().pose_image else {
            panic!()
        };
        std::mem::swap(&mut a.elbow, &mut b.elbow);
        // A natural opening after an overlap must not be relabelled
        // merely because the hands were still crossed one tick ago.
        assert!(ArmAssignment::resolve(&state, &wrists, Some(pair)).is_none());
        let observations = wrists.observation.as_mut().unwrap();
        observations.left.elbow.meters[0] = -0.3;
        observations.right.wrist.meters[0] = -0.3;
        assert_eq!(
            ArmAssignment::resolve(&state, &wrists, Some(pair)),
            Some(ArmAssignment::Wrists)
        );
        assert!(ArmAssignment::resolve(&state, &preview, Some(reversed)).is_none());
        assert!(
            ArmAssignment::resolve(&state, &camera_frame(500, "overlap"), Some(pair)).is_none()
        );
    }

    #[test]
    fn a_crossing_preserves_forearm_length_and_bend_as_the_visible_elbow_moves() {
        let profile = ArmTrackingProfile::default();
        let state = tracked_state(arm(), &profile);
        let mut frame = camera_frame(500, "overlap");
        frame.trace.as_mut().unwrap().hand_image[0] = Some([0.65, 0.1]);
        let left = &mut frame.observation.as_mut().unwrap().left;
        left.hand = Some(flat_hand([[0.0; 3]; 4], [0.0; 2]));
        left.elbow = point([0.27, 0.1, 0.0]);
        let (next, control) = step_arm_tracking(&state, Some(&frame), frame.captured_at, &profile);
        assert_eq!(
            control.unwrap().position_source,
            [ArmPositionSource::ElbowOnly, ArmPositionSource::Wrist]
        );
        let before = state.left.source.unwrap();
        let after = next.left.source.unwrap();
        assert!(next.left.presence.elbow);
        assert!(
            !next.left.presence.wrist && !next.left.presence.fingers && !next.left.presence.palm
        );
        assert_ne!(before.elbow_pole, after.elbow_pole);
        let shape = |target: ArmTrackingTarget| {
            let u = vector(target.elbow_pole);
            let f = vector(target.wrist) - u;
            [u.norm(), f.norm(), u.dot(&f)]
        };
        near(shape(before), shape(after));
        assert!(next.right.presence.wrist);
    }

    #[test]
    fn a_visible_upper_arm_survives_a_long_wrist_overlap_without_adopting_the_hand() {
        let profile = ArmTrackingProfile::default();
        let mut state = tracked_state(arm(), &profile);
        for seq in 500..512 {
            let frame = camera_frame(seq, "overlap");
            state = step_arm_tracking(&state, Some(&frame), frame.captured_at, &profile).0;
        }
        assert!(!state.left.adoption.adopted);
        let before = state.left.source.unwrap();
        let mut frame = camera_frame(512, "overlap");
        frame.observation.as_mut().unwrap().left.elbow = point([0.27, -0.1, 0.0]);
        let (next, control) = step_arm_tracking(&state, Some(&frame), frame.captured_at, &profile);
        assert_eq!(
            control.unwrap().position_source[0],
            ArmPositionSource::ElbowOnly
        );
        assert!(
            !next.left.presence.wrist && !next.left.presence.palm && !next.left.presence.fingers
        );
        assert!(!next.left.adoption.adopted);
        assert_ne!(before.elbow_pole, next.left.source.unwrap().elbow_pole);
        assert_eq!(state.left.calibration, next.left.calibration);
        let lost = camera_frame(513, "hiddenElbow");
        let (_, output) = step_arm_tracking(&next, Some(&lost), lost.captured_at, &profile);
        assert_eq!(
            output.unwrap().position_source[0],
            ArmPositionSource::Missing
        );
    }

    #[test]
    fn a_reversed_hand_cannot_pull_the_forearm_but_local_digits_survive() {
        let profile = ArmTrackingProfile::default();
        let state = tracked_state(curled_arm(-0.7), &profile);
        assert!(state.left.presence.wrist && state.left.presence.fingers);
        assert!(!state.left.presence.palm);
        assert!(state.left.source.unwrap().palm_forward.is_none());
    }

    #[test]
    fn a_hand_completes_one_observation_without_an_extra_calibration_sample() {
        let profile = ArmTrackingProfile::default();
        let mut state = ArmTrackingState::new();
        for seq in 1..=15 {
            let pose = camera_frame(seq, "preview");
            let hand = camera_frame(seq, "hand");
            let now = MonoTimeNs(hand.captured_at.0 + 16_000_000);
            let preview = step_arm_tracking(&state, Some(&pose), pose.captured_at, &profile).0;
            let complete = step_arm_tracking(&preview, Some(&hand), now, &profile).0;
            let direct = step_arm_tracking(&state, Some(&hand), now, &profile).0;
            assert_eq!(complete.left, direct.left);
            assert_eq!(complete.right, direct.right);
            assert!(complete.before_hands.is_none());
            state = complete;
        }
        assert!(state.left.presence.fingers);
    }

    #[test]
    #[ignore = "requires Quint traces"]
    fn quint_arm_identity() {
        crate::quint_replay::traces("arm_identity", |states| {
            let profile = ArmTrackingProfile::default();
            let mut state = tracked_state(arm(), &profile);
            let mut frame = camera_frame(500, "preview");
            for (i, row) in states.iter().skip(1).enumerate() {
                let seq = 501 + i as u64;
                let evidence = &row["evidence"];
                let mut forecast = None;
                if row["event"] == "camera" {
                    frame = camera_frame(
                        seq,
                        if evidence == "overlap" {
                            "overlap"
                        } else {
                            "preview"
                        },
                    );
                    frame.trace.as_mut().unwrap().hand_pending = true;
                    if evidence == "forearms" {
                        let [Some(a), Some(b)] = &mut frame.trace.as_mut().unwrap().pose_image
                        else {
                            panic!()
                        };
                        std::mem::swap(&mut a.elbow, &mut b.elbow);
                        // Each original forearm would be longer than twice
                        // its upper arm. Both reconnected links fit.
                        let pair = frame.observation.as_mut().unwrap();
                        pair.left.elbow.meters[0] = -0.3;
                        pair.right.wrist.meters[0] = -0.3;
                    }
                    if evidence != "noForecast" {
                        let x = if evidence == "same" {
                            3.0 / 7.0
                        } else {
                            -3.0 / 7.0
                        };
                        forecast = Some([x, -x].map(|x| ArmForecast {
                            elbow: [x, 0.0],
                            wrist: [x, 4.0 / 7.0],
                        }));
                    }
                } else if row["event"] == "complete" {
                    frame.trace.as_mut().unwrap().hand_pending = false;
                    frame.observation.as_mut().unwrap().left.hand = curled_arm(-0.7).hand;
                }
                let now = MonoTimeNs(seq * OBSERVATION_STEP_NS);
                state =
                    step_arm_tracking_with_forecast(&state, Some(&frame), now, &profile, forecast)
                        .0;
                assert_eq!(row["elbowSwap"], state.assignment == ArmAssignment::Arms);
                assert_eq!(row["wristSwap"], state.assignment != ArmAssignment::Direct);
                assert_eq!(row["pending"], state.before_hands.is_some());
            }
        });
    }


    #[test]
    #[ignore = "requires Quint traces"]
    fn quint_arm_observation() {
        crate::quint_replay::traces("arm_observation", |states| {
            let profile = ArmTrackingProfile::default();
            let mut state = ArmTrackingState::new();
            let mut frame = None;
            for (step, event) in states.iter().skip(1).enumerate() {
                let seq = step as u64 + 1;
                if event["fresh"].as_bool().unwrap() {
                    frame = Some(camera_frame(seq, event["source"].as_str().unwrap()));
                } else if event["source"] == "hand"
                    && let Some(preview) = frame
                    && preview.trace.is_some_and(|trace| trace.hand_pending)
                {
                    frame = Some(camera_frame(preview.source_seq.0, "hand"));
                }
                let now = MonoTimeNs(seq * OBSERVATION_STEP_NS);
                let (next, control) = step_arm_tracking(&state, frame.as_ref(), now, &profile);
                state = next;
                if let Some(control) = control {
                    let current = crate::quint_replay::number(&event["held"]) < 2;
                    for (source, seen) in control
                        .position_source
                        .into_iter()
                        .zip([state.left.presence, state.right.presence])
                    {
                        assert_eq!(source == ArmPositionSource::Wrist, current && seen.wrist);
                        assert_eq!(
                            source == ArmPositionSource::ElbowOnly,
                            current && seen.elbow && !seen.wrist
                        );
                    }
                    if event["upperOnly"] == true && state.left.source.is_some() {
                        assert_eq!(control.position_source[0], ArmPositionSource::ElbowOnly);
                        assert!(!state.left.presence.wrist);
                    }
                }
                if event["source"] == "foreshortened"
                    && event["fresh"] == true
                    && event["adopted"] == true
                    && state.left.calibration.confirmed_length().is_some()
                {
                    assert!(state.left.presence.wrist);
                }
                assert_eq!(
                    state.left.adoption.adopted,
                    event["adopted"].as_bool().unwrap()
                );
                assert_eq!(
                    state.left.adoption.returned,
                    event["returned"].as_bool().unwrap()
                );
                assert_eq!(
                    i64::from(state.left.adoption.good),
                    crate::quint_replay::number(&event["good"])
                );
                assert_eq!(
                    i64::from(state.left.adoption.bad),
                    crate::quint_replay::number(&event["bad"])
                );
            }
        });
    }

    #[test]
    fn distinct_pose_wrists_track_without_inventing_fingers() {
        for source in [
            "separate",
            "foreshortened",
            "outside",
            "overlap",
            "hiddenElbow",
        ] {
            let mut state = ArmTrackingState::new();
            let profile = ArmTrackingProfile::default();
            for seq in 0..TRACKED_FRAMES {
                let frame = camera_frame(seq, source);
                state = step_arm_tracking(&state, Some(&frame), frame.captured_at, &profile).0;
            }
            let visible = matches!(source, "separate" | "foreshortened");
            assert_eq!(state.left.weights().wrist, if visible { 1.0 } else { 0.0 });
            assert_eq!(state.left.output.is_some(), visible);
            assert!(state.left.output.and_then(|t| t.palm_normal).is_none());
            assert!(state.left.output.and_then(|t| t.fingers).is_none());
            assert_eq!(state.left.weights().fingers, 0.0);
            assert_eq!(state.right.weights().wrist, 1.0);
        }
    }

    #[test]
    fn an_arm_can_return_on_two_supported_images_below_the_cold_start_threshold() {
        let mut gate = ArmAdoptionGate::new();
        for _ in 0..ARM_GOOD_FRAMES {
            assert!(!gate.update(Some(0.6), true));
        }
        for _ in 0..ARM_GOOD_FRAMES {
            gate.update(Some(0.9), true);
        }
        assert!(gate.adopted);
        for _ in 0..ARM_BAD_FRAMES {
            gate.update(None, false);
        }
        assert!(!gate.update(Some(0.6), true));
        assert!(!gate.update(Some(0.6), false));
        assert!(!gate.update(Some(0.6), true));
        assert!(gate.update(Some(0.6), true));
    }

    #[test]
    fn a_world_only_arm_needs_its_own_hand_to_be_adopted() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let no_hand = ArmLandmarks { hand: None, ..base };
        // Pose reports a perfect arm, but the Hand Landmarker never sees a
        // hand for it: this is the hidden-limb hallucination, so nothing is
        // adopted or calibrated.
        let state = tracked_state(no_hand, &profile);
        assert_eq!(state.left.calibration.confirmed_length(), None);
        assert_eq!(state.left.weights().wrist, 0.0);
        assert!(state.left.output.is_none());

        // The same Pose arm is adopted once a hand is detected for it.
        let state = tracked_state(base, &profile);
        assert_eq!(state.left.weights().wrist, 1.0);
    }

    #[test]
    fn a_world_only_arm_returns_after_losing_the_hand() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        assert_eq!(state.left.weights().wrist, 1.0);

        let no_hand = ArmLandmarks { hand: None, ..base };
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, no_hand, 100 + seq, now, &profile);
        }
        assert_eq!(state.left.weights().wrist, 0.0);
    }

    #[test]
    fn visibility_band_flicker_does_not_restart_the_return() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        assert_eq!(state.left.weights().wrist, 1.0);

        // The hand leaves, but Pose keeps reporting a score that flickers
        // around the old single threshold: inside the hysteresis band most
        // frames, occasionally below the exit threshold. The channel must not
        // re-ramp, and the return must stay monotonic to zero.
        let flicker = |score: f32| ArmLandmarks {
            shoulder: PoseWorldLandmark {
                visibility: Some(score),
                ..base.shoulder
            },
            elbow: PoseWorldLandmark {
                visibility: Some(score),
                ..base.elbow
            },
            wrist: PoseWorldLandmark {
                visibility: Some(score),
                ..base.wrist
            },
            hand: None,
        };
        let mut previous = 1.0;
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let score = if seq % 2 == 0 { 0.65 } else { 0.35 };
            let control = feed(&mut state, flicker(score), 100 + seq, now, &profile).unwrap();
            let weight = control.weights.left.wrist;
            assert!(
                weight <= previous + 1.0e-6,
                "the return must never re-ramp: {weight} > {previous} at {seq}"
            );
            previous = weight;
        }
        assert_eq!(previous, 0.0);
    }

    #[test]
    fn calibration_confirms_only_after_reliable_samples() {
        let profile = ArmTrackingProfile::default();
        let arm = arm();
        let mut state = ArmTrackingState::new();
        // Adoption needs ARM_GOOD_FRAMES good observations before calibration
        // samples are collected at all.
        let frames = ARM_GOOD_FRAMES as u64 + ARM_CALIBRATION_CAPACITY as u64;
        for seq in 0..frames {
            let now = seq * OBSERVATION_STEP_NS;
            let frame = pose_frame(seq, now, Some(observation(arm, arm)));
            let (next, _) = step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
            state = next;
        }
        assert_eq!(
            state.left.calibration.sample_count(),
            ARM_CALIBRATION_CAPACITY
        );
        let length = state.left.calibration.confirmed_length().unwrap();
        assert!((length.meters() - 0.7).abs() < 1.0e-5);
        assert_eq!(state.right.calibration.confirmed_length(), Some(length));
    }

    #[test]
    fn low_confidence_observations_never_confirm_calibration() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let dim = ArmLandmarks {
            shoulder: low_visibility(base.shoulder),
            elbow: low_visibility(base.elbow),
            wrist: low_visibility(base.wrist),
            hand: None,
        };
        let mut state = ArmTrackingState::new();
        for seq in 0..40u64 {
            let now = seq * OBSERVATION_STEP_NS;
            let frame = pose_frame(seq, now, Some(observation(dim, dim)));
            let (next, _) = step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
            state = next;
        }
        assert!(state.left.calibration.confirmed_length().is_none());
        assert!(state.left.output.is_none());
        assert_eq!(state.left.weights().wrist, 0.0);
    }

    #[test]
    fn a_duplicate_capture_is_not_readopted_but_still_emits_a_frame() {
        let profile = ArmTrackingProfile::default();
        let arm = arm();
        let state = tracked_state(arm, &profile);
        let now = 10_000_000_000u64;
        let frame = pose_frame(500, now, Some(observation(arm, arm)));
        let (state, control) = step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
        assert!(control.is_some());
        let source = state.left.source;
        let (again, control) =
            step_arm_tracking(&state, Some(&frame), MonoTimeNs(now + 16_000_000), &profile);
        assert!(control.is_some());
        assert_eq!(again.left.source, source);
    }

    #[test]
    fn render_ticks_interpolate_toward_the_retained_observation() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let moved = arm_at([0.3, 0.2, 0.0], [0.5, -0.3, 0.0]);
        let captured = 2_000_000_000u64;
        let frame = pose_frame(500, captured, Some(observation(moved, moved)));
        let (next, _) = step_arm_tracking(&state, Some(&frame), MonoTimeNs(captured), &profile);
        state = next;
        let source = state.left.source.unwrap();
        let mut previous = state.left.output.unwrap();
        assert_ne!(vector(previous.wrist), vector(source.wrist));
        for step in 1..=150u64 {
            let now = captured + step * 16_666_667;
            let (next, control) =
                step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
            state = next;
            let target = control.unwrap().targets.left.unwrap();
            let error_before = (vector(previous.wrist) - vector(source.wrist)).norm();
            let error_after = (vector(target.wrist) - vector(source.wrist)).norm();
            assert!(error_after <= error_before);
            previous = target;
        }
        assert!((vector(previous.wrist) - vector(source.wrist)).norm() < 1.0e-3);
    }

    #[test]
    fn no_new_frame_is_distinct_from_a_no_person_result() {
        let profile = ArmTrackingProfile::default();
        let (state, control) =
            step_arm_tracking(&ArmTrackingState::new(), None, MonoTimeNs(0), &profile);
        assert!(control.is_none());
        assert!(state.last_consumed.is_none());

        let frame = pose_frame(0, 0, None);
        let (_, control) = step_arm_tracking(&state, Some(&frame), MonoTimeNs(0), &profile);
        let control = control.unwrap();
        assert_eq!(control.source_seq, FrameSeq(0));
        assert!(control.targets.left.is_none());
        assert_eq!(control.weights, ArmBlendWeights::default());
    }

    /// Observations taken long enough after calibration for the blends to settle.
    const SETTLED_NS: u64 = 10_000_000_000;

    /// A loss window longer than hold plus return for the default profile.
    const FULL_RETURN_FRAMES: u64 = 170;

    #[test]
    fn elbow_occlusion_keeps_the_wrist_tracking_while_the_pole_returns() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        assert_eq!(state.left.weights().wrist, 1.0);

        let occluded = ArmLandmarks {
            elbow: low_visibility(base.elbow),
            ..base
        };
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let control = feed(&mut state, occluded, 100 + seq, now, &profile).unwrap();
            assert_eq!(control.weights.left.wrist, 1.0);
        }
        assert_eq!(state.left.weights().pole, 0.0);
        assert!(state.left.output.is_some());
    }

    #[test]
    fn observed_palm_normal_is_smoothed_on_the_render_clock() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let visible = ArmLandmarks {
            hand: Some(hand_toward_camera(base.wrist.meters)),
            ..base
        };
        let mut state = tracked_state(visible, &profile);
        near(
            state.left.source.unwrap().palm_normal.unwrap(),
            [0.0, 0.0, 1.0],
        );
        assert_eq!(state.left.weights().palm, 1.0);

        let flipped = ArmLandmarks {
            hand: Some(hand_away_from_camera(base.wrist.meters)),
            ..base
        };
        let captured = TRACKED_FRAMES * OBSERVATION_STEP_NS;
        let frame = pose_frame(500, captured, Some(observation(flipped, flipped)));
        let (next, control) =
            step_arm_tracking(&state, Some(&frame), MonoTimeNs(captured), &profile);
        state = next;
        near(
            state.left.source.unwrap().palm_normal.unwrap(),
            [0.0, 0.0, -1.0],
        );
        let mut previous = control.unwrap().targets.left.unwrap().palm_normal.unwrap();
        assert!(
            previous[2] > -0.99,
            "the smoothed normal must not snap to the new observation: {previous:?}"
        );

        for tick in 1..=220u64 {
            let now = captured + tick * 16_666_667;
            let (next, control) =
                step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
            state = next;
            let current = control.unwrap().targets.left.unwrap().palm_normal.unwrap();
            assert!(
                current[2] <= previous[2] + 1.0e-6,
                "the palm must turn monotonically: {current:?} after {previous:?}"
            );
            previous = current;
        }
        assert!(previous[2] < -0.99);
    }

    /// 21 hand world landmarks built from a caller-supplied position per index.
    fn hand_from(points: [PoseWorldLandmark; 21]) -> HandWorldLandmarks {
        HandWorldLandmarks {
            landmarks: points,
            handedness_score: Some(1.0),
        }
    }

    /// The ray the fixture's `finger` leaves the wrist along. Splayed so the
    /// palm plane between the index and little roots is well defined, and so a
    /// straight chain is collinear with the wrist and reports no knuckle
    /// flexion.
    fn splayed_ray(finger: usize) -> Vector3<f32> {
        finite_normalized(Vector3::new(1.0, 0.0, (1.5 - finger as f32) * 0.12))
            .expect("a splayed ray is normalizable")
    }

    /// A hand in the Hand Landmarker basis whose four fingers splay from the
    /// wrist along their own ray and fold toward +Y, so every joint's interior
    /// angle is exactly the flexion the fixture asked for.
    fn flat_hand(curl: [[f32; 3]; 4], thumb_curl: [f32; 2]) -> HandWorldLandmarks {
        let mut points = [point([0.0, 0.0, 0.0]); 21];
        let mut place = |slot: usize, value: Vector3<f32>| points[slot] = point(array(value));
        for (finger, chain) in FINGER_CHAINS.iter().enumerate() {
            let ray = splayed_ray(finger);
            let curl = curl.get(finger).copied().unwrap_or([0.0; 3]);
            let mut previous = Vector3::zeros();
            let mut heading = 0.0;
            for step in 0..4 {
                let Some(slot) = chain.get(step) else {
                    break;
                };
                // Each phalanx turns the running heading by its own joint's
                // flexion, so the last segment carries the last curl and the
                // tip is where the last joint becomes readable.
                if step > 0 {
                    heading += curl.get(step - 1).copied().unwrap_or(0.0);
                }
                let segment = ray * (0.02 * heading.cos()) + Vector3::y() * (0.02 * heading.sin());
                place(*slot, previous + segment);
                previous += segment;
            }
        }
        // The thumb is a two-joint chain like a finger: the MCP-to-IP segment
        // carries the knuckle elevation and the IP joint carries its own bend.
        let (Some(mcp), Some(ip), Some(tip)) = (
            THUMB_CHAIN.first().copied(),
            THUMB_CHAIN.get(1).copied(),
            THUMB_CHAIN.get(2).copied(),
        ) else {
            return hand_from(points);
        };
        let ray = finite_normalized(Vector3::new(0.5, 0.0, 0.8)).expect("thumb ray");
        let segment = |angle: f32| ray * (0.02 * angle.cos()) + Vector3::y() * (0.02 * angle.sin());
        let knuckle = thumb_curl.first().copied().unwrap_or(0.0);
        place(mcp, ray * 0.02);
        let ip_point = ray * 0.02 + segment(knuckle);
        place(ip, ip_point);
        let ip_heading = knuckle + thumb_curl.get(1).copied().unwrap_or(0.0);
        place(tip, ip_point + segment(ip_heading));
        hand_from(points)
    }

    /// A hand whose only readable landmarks are the two knuckles the palm plane
    /// is derived from, so the palm channel works and the fingers do not.
    fn palm_only_hand() -> HandWorldLandmarks {
        let mut points = [point([0.0, 0.0, 0.0]); 21];
        if let Some(slot) = points.get_mut(HAND_INDEX_MCP) {
            *slot = point(array(splayed_ray(0) * 0.02));
        }
        if let Some(slot) = points.get_mut(HAND_PINKY_MCP) {
            *slot = point(array(splayed_ray(3) * 0.02));
        }
        hand_from(points)
    }

    #[test]
    fn a_flat_hand_reports_no_finger_flexion() {
        let reference = measure_arm_reference(arm()).unwrap();
        let arm = ArmLandmarks {
            hand: Some(flat_hand([[0.0; 3]; 4], [0.0; 2])),
            ..arm()
        };
        let pose = retarget_arm_landmarks(arm, reference)
            .fingers
            .expect("a flat hand defines its joints");
        for finger in pose.fingers {
            for angle in finger {
                assert!(
                    angle.abs() < 1.0e-4,
                    "a straight chain must report no flexion: {finger:?}"
                );
            }
        }
        for angle in pose.thumb {
            assert!(angle.abs() < 1.0e-4, "{:?}", pose.thumb);
        }
    }

    #[test]
    fn each_finger_reports_its_own_curl() {
        let reference = measure_arm_reference(arm()).unwrap();
        // A peace sign: the index and middle stay flat while the ring and little
        // fold, which a single shared curl amount could not produce.
        let arm = ArmLandmarks {
            hand: Some(flat_hand(
                [[0.0; 3], [0.0; 3], [1.0, 1.2, 0.6], [0.8, 0.9, 0.5]],
                [0.4, 0.5],
            )),
            ..arm()
        };
        let pose = retarget_arm_landmarks(arm, reference)
            .fingers
            .expect("a curled hand defines its joints");
        for (finger, curls) in pose.fingers.iter().enumerate() {
            for (joint, angle) in curls.iter().enumerate() {
                if finger < 2 {
                    assert!(
                        angle.abs() < 1.0e-4,
                        "finger {finger} joint {joint} must stay flat: {angle}"
                    );
                } else {
                    assert!(
                        *angle > 0.1,
                        "finger {finger} joint {joint} must report its curl: {angle}"
                    );
                }
            }
        }
        // The two folded fingers differ from each other, so the articulation is
        // per finger rather than one shared amount.
        let (ring, little) = (pose.fingers[2][0], pose.fingers[3][0]);
        assert!(
            (ring - little).abs() > 0.05,
            "each finger must keep its own knuckle curl: {ring} vs {little}"
        );
        assert!(pose.thumb[0] > 0.1 && pose.thumb[1] > 0.1);
    }

    #[test]
    fn a_finger_flexion_is_clamped_to_the_anatomical_range() {
        let reference = measure_arm_reference(arm()).unwrap();
        // A curl far past anything a finger reaches must stop at the joint's
        // limit rather than folding the bone back through itself.
        let arm = ArmLandmarks {
            hand: Some(flat_hand([[9.0; 3]; 4], [9.0; 2])),
            ..arm()
        };
        let pose = retarget_arm_landmarks(arm, reference)
            .fingers
            .expect("a curled hand defines its joints");
        for finger in pose.fingers {
            for (joint, angle) in finger.iter().enumerate() {
                let limit = FINGER_FLEXION_LIMIT_RAD.get(joint).copied().unwrap_or(0.0);
                assert!(
                    angle.abs() <= limit + 1.0e-4,
                    "joint {joint} must stop at its limit: {angle} > {limit}"
                );
            }
        }
        assert!(
            pose.thumb[0].abs() <= FINGER_FLEXION_LIMIT_RAD[0] + 1.0e-4,
            "{} > {}",
            pose.thumb[0],
            FINGER_FLEXION_LIMIT_RAD[0]
        );
        assert!(
            pose.thumb[1].abs() <= THUMB_IP_FLEXION_LIMIT_RAD + 1.0e-4,
            "{} > {}",
            pose.thumb[1],
            THUMB_IP_FLEXION_LIMIT_RAD
        );
    }

    fn observed_pose(arm: ArmLandmarks) -> Option<HandFingerPose> {
        observed_finger_pose(arm).map(|(pose, _)| pose)
    }

    #[test]
    fn the_thumb_ignores_the_model_placed_cmc_landmark() {
        // The Hand Landmarker places landmark 1 with the hand model rather
        // than detecting it, and it rides along with the whole thumb. A ray
        // measured from it therefore swung the avatar's thumb base whenever
        // the thumb moved at all, and the extra full-length angle drove the
        // tip past straight. Only the two detected joints may be read.
        let baseline = observed_pose(ArmLandmarks {
            hand: Some(flat_hand([[0.0; 3]; 4], [0.4, 0.3])),
            ..arm()
        })
        .expect("the hand defines a thumb");
        let mut moved = flat_hand([[0.0; 3]; 4], [0.4, 0.3]);
        moved.landmarks[1] = point([0.09, -0.06, 0.11]);
        let displaced = observed_pose(ArmLandmarks {
            hand: Some(moved),
            ..arm()
        })
        .expect("the hand still defines a thumb");
        assert_eq!(displaced, baseline);

        // The two detected joints do carry the articulation.
        assert!(baseline.thumb[0] > 0.1, "{:?}", baseline.thumb);
        assert!(baseline.thumb[1] > 0.1, "{:?}", baseline.thumb);
    }

    #[test]
    fn a_thumb_straight_leg_reports_no_flexion() {
        let pose = observed_pose(ArmLandmarks {
            hand: Some(flat_hand([[0.0; 3]; 4], [0.0, 0.0])),
            ..arm()
        })
        .expect("the hand defines a thumb");
        for angle in pose.thumb {
            assert!(angle.abs() < 1.0e-4, "{:?}", pose.thumb);
        }
    }

    #[test]
    fn non_radial_extended_finger_separates_spread_from_flexion() {
        let mut hand = flat_hand([[0.0; 3]; 4], [0.0; 2]);
        hand.landmarks[5] = point([0.02, 0.05, 0.0]);
        hand.landmarks[17] = point([-0.02, 0.05, 0.0]);
        let observe = |spread: f32, curl: f32| {
            let mut posed = hand;
            // Palm normal +Z; spread goes toward +X, curl toward +Z.
            let ray = Vector3::new(
                spread.sin() * curl.cos(),
                spread.cos() * curl.cos(),
                curl.sin(),
            );
            for (step, slot) in [6, 7, 8].into_iter().enumerate() {
                posed.landmarks[slot] = point(array(
                    Vector3::new(0.02, 0.05, 0.0) + ray * (0.03 * (step + 1) as f32),
                ));
            }
            observed_pose(ArmLandmarks {
                hand: Some(posed),
                ..arm()
            })
            .unwrap()
        };
        for (spread, curl) in [(0.0, 0.0), (0.4, 0.0), (0.0, 0.6), (0.4, 0.6), (0.4, 1.6)] {
            let pose = observe(spread, curl);
            assert!((pose.fingers[0][0] - curl).abs() < 1.0e-5);
            assert!((pose.spread[0] - spread).abs() < 1.0e-5);
            assert!(pose.fingers[0][1].abs() < 1.0e-5);
            assert!(pose.fingers[0][2].abs() < 1.0e-5);
        }
    }

    #[test]
    fn local_finger_shape_and_smoothing_ignore_rigid_hand_motion() {
        let hand = flat_hand([[0.3, 0.5, 0.2]; 4], [0.2, 0.4]);
        let pose = observed_pose(ArmLandmarks {
            hand: Some(hand),
            ..arm()
        })
        .unwrap();
        let mut mirrored_hand = hand;
        for point in &mut mirrored_hand.landmarks {
            point.meters[0] = -point.meters[0];
        }
        let original_arm = ArmLandmarks {
            hand: Some(hand),
            ..arm()
        };
        let reflected_arm = ArmLandmarks {
            hand: Some(mirrored_hand),
            ..arm()
        };
        let reference = measure_arm_reference(original_arm).unwrap();
        assert_eq!(
            retarget_arm_landmarks(original_arm, reference)
                .mirrored()
                .fingers,
            retarget_arm_landmarks(reflected_arm, reference).fingers,
        );
        let mut smoother = FingerSmootherState::new(pose);
        for angle in [0.4, 1.2, -0.8] {
            let rotation = nalgebra::Rotation3::from_euler_angles(angle, angle * 0.7, -angle * 0.3);
            let mut moved = hand;
            for point in &mut moved.landmarks {
                point.meters =
                    array(rotation * vector(point.meters) + Vector3::new(0.1, -0.2, 0.4));
            }
            let moved_pose = observed_pose(ArmLandmarks {
                hand: Some(moved),
                ..arm()
            })
            .unwrap();
            smoother.step(moved_pose, 1.0 / 60.0);
            for result in [moved_pose, smoother.output()] {
                for (a, b) in result
                    .fingers
                    .into_iter()
                    .flatten()
                    .chain(result.spread)
                    .chain(result.thumb)
                    .chain([result.thumb_spread])
                    .zip(
                        pose.fingers
                            .into_iter()
                            .flatten()
                            .chain(pose.spread)
                            .chain(pose.thumb)
                            .chain([pose.thumb_spread]),
                    )
                {
                    assert!((a - b).abs() < 1.0e-4, "{a} != {b}");
                }
            }
        }
    }

    fn curled_arm(angle: f32) -> ArmLandmarks {
        ArmLandmarks {
            hand: Some(flat_hand([[angle; 3]; 4], [angle; 2])),
            ..arm()
        }
    }

    fn collapse_tip(arm: &mut ArmLandmarks, tip: usize) {
        let points = &mut arm.hand.as_mut().unwrap().landmarks;
        points[tip] = points[tip - 1];
    }

    #[test]
    #[ignore = "requires Quint traces"]
    fn quint_finger_observation() {
        crate::quint_replay::traces("finger_observation", |states| {
            let profile = ArmTrackingProfile::default();
            let mut good = curled_arm(0.7);
            let mut input = good;
            let mut state = tracked_state(input, &profile);
            let mut expected =
                FingerSmootherState::new(state.right.output.unwrap().fingers.unwrap());
            let start = state.last_now.unwrap().0;
            let mut captured = start;
            let mut seq = TRACKED_FRAMES - 1;
            for (step, event) in states.iter().skip(1).enumerate() {
                let now = start + (step as u64 + 1) * 50_000_000;
                if event["fresh"].as_bool().unwrap() {
                    captured = now;
                    seq += 1;
                    good = curled_arm(if seq % 2 == 0 { 1.1 } else { 0.8 });
                    input = good;
                    for (name, tip) in [("index", 8), ("thumb", 4)] {
                        if !event[name]["visible"].as_bool().unwrap() {
                            collapse_tip(&mut input, tip);
                        }
                    }
                }
                let actual = feed_held(&mut state, input, seq, captured, now, &profile)
                    .unwrap()
                    .targets
                    .right
                    .unwrap()
                    .fingers
                    .unwrap();
                let mut desired = retarget_continuous_fingers(observed_pose(good).unwrap(), 1.0);
                let last = expected.output();
                match event["indexTarget"].as_str().unwrap() {
                    "hold" => {
                        desired.fingers[0] = last.fingers[0];
                        desired.spread[0] = last.spread[0];
                    }
                    "relax" => {
                        desired.fingers[0] = [0.0; 3];
                        desired.spread[0] = 0.0;
                    }
                    "observe" => {}
                    other => panic!("unknown index mode {other}"),
                }
                match event["thumbTarget"].as_str().unwrap() {
                    "hold" => {
                        desired.thumb = last.thumb;
                        desired.thumb_cmc = last.thumb_cmc;
                        desired.thumb_spread = last.thumb_spread;
                    }
                    "relax" => {
                        desired.thumb = [0.0; 2];
                        desired.thumb_cmc = [0.0; 2];
                        desired.thumb_spread = 0.0;
                    }
                    "observe" => {}
                    other => panic!("unknown thumb mode {other}"),
                }
                // The 50 ms trace clock drives visibility and hold time.
                // ArmSmootherState integrates at most one 30 Hz camera step.
                expected.step(desired, 1.0 / 30.0);
                assert_eq!(actual, expected.output());
            }
        });
    }

    fn digit_angles(pose: HandFingerPose) -> [[f32; 5]; 5] {
        let four = std::array::from_fn(|i| {
            let [mcp, pip, dip] = pose.fingers[i];
            [mcp, pip, dip, pose.spread[i], 0.0]
        });
        let [index, middle, ring, little] = four;
        let [mcp, ip] = pose.thumb;
        let [flexion, abduction] = pose.thumb_cmc;
        [
            index,
            middle,
            ring,
            little,
            [mcp, ip, flexion, abduction, pose.thumb_spread],
        ]
    }

    #[test]
    fn a_collapsed_digit_holds_while_the_other_four_follow_motion() {
        let profile = ArmTrackingProfile::default();
        let initial = tracked_state(curled_arm(0.7), &profile);
        let last_time = initial.last_now.unwrap().0;
        let previous = digit_angles(initial.right.output.unwrap().fingers.unwrap());
        for (failed, tip) in [8, 12, 16, 20, 4].into_iter().enumerate() {
            let mut state = initial;
            let mut intact = initial;
            for step in 1..=9 {
                let time = last_time + step * OBSERVATION_STEP_NS;
                let seq = TRACKED_FRAMES + step;
                let moving = curled_arm(if step % 2 == 0 { 1.05 } else { 1.1 });
                let mut partial = moving;
                if step < 9 {
                    collapse_tip(&mut partial, tip);
                }
                let prior = digit_angles(state.right.output.unwrap().fingers.unwrap());
                let actual = feed(&mut state, partial, seq, time, &profile).unwrap();
                let control = feed(&mut intact, moving, seq, time, &profile).unwrap();
                assert_eq!(actual.weights.right, control.weights.right);
                let pose = digit_angles(actual.targets.right.unwrap().fingers.unwrap());
                let good = digit_angles(control.targets.right.unwrap().fingers.unwrap());
                for (digit, angles) in pose.iter().enumerate() {
                    if digit != failed {
                        assert_eq!(*angles, good[digit]);
                        assert!(angles[0] > previous[digit][0]);
                    } else if step <= 4 {
                        assert_eq!(*angles, previous[digit]);
                    } else if step < 9 {
                        assert!(angles[0] < prior[digit][0]);
                    } else {
                        assert!(angles[0] > prior[digit][0]);
                    }
                }
            }
        }
    }

    #[test]
    fn a_hand_without_usable_joints_reports_no_fingers() {
        let reference = measure_arm_reference(arm()).unwrap();
        // Every landmark collapsed onto the wrist spans no joint, so the finger
        // channel stays absent rather than reporting fabricated zero curls.
        let arm = ArmLandmarks {
            hand: Some(detected_hand(1.0)),
            ..arm()
        };
        assert_eq!(retarget_arm_landmarks(arm, reference).fingers, None);
    }

    #[test]
    fn a_usable_palm_does_not_imply_usable_fingers() {
        let reference = measure_arm_reference(arm()).unwrap();
        // A hand whose only readable landmarks are the two knuckles still gives
        // the palm plane, but no finger joint spans anything, so the two
        // channels are decided separately rather than by one flag.
        let arm = ArmLandmarks {
            hand: Some(palm_only_hand()),
            ..arm()
        };
        let target = retarget_arm_landmarks(arm, reference);
        assert!(target.palm_normal.is_some(), "the palm plane is readable");
        assert_eq!(target.fingers, None, "the finger joints are not");
    }

    #[test]
    fn the_finger_channel_follows_the_hand_detection_and_returns_to_rest() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let open = ArmLandmarks {
            hand: Some(flat_hand([[0.0; 3]; 4], [0.0; 2])),
            ..base
        };
        let mut state = tracked_state(open, &profile);
        assert!(
            state.left.weights().fingers > 0.99,
            "the finger channel must follow the hand detection: {}",
            state.left.weights().fingers
        );
        assert!(
            state.left.source.unwrap().fingers.is_some(),
            "an open hand still reports its joints"
        );

        // Losing the hand detection returns the whole arm, and the last
        // articulation is held while the finger weight eases to zero so the
        // avatar returns the fingers to rest instead of snapping them.
        let no_hand = ArmLandmarks { hand: None, ..base };
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, no_hand, 100 + seq, now, &profile);
        }
        assert_eq!(state.left.weights().fingers, 0.0);
        assert_eq!(state.left.weights().wrist, 0.0);
        assert!(
            state.left.output.unwrap().fingers.is_some(),
            "the last articulation is held while the weight returns to the rest pose"
        );
    }

    #[test]
    fn continuous_finger_retargeting_responds_immediately_and_leaves_the_other_hand_alone() {
        let profile = ArmTrackingProfile::default();
        let open = ArmLandmarks {
            hand: Some(flat_hand([[0.0; 3]; 4], [0.0; 2])),
            ..arm()
        };
        let closed = ArmLandmarks {
            hand: Some(flat_hand([[-1.5, -1.6, -1.0]; 4], [-0.7, -1.0])),
            ..arm()
        };
        let mut right = open;
        for point in &mut right.hand.as_mut().unwrap().landmarks {
            point.meters[0] = -point.meters[0];
        }
        let mut state = ArmTrackingState::new();
        for seq in 0..TRACKED_FRAMES {
            let now = seq * OBSERVATION_STEP_NS;
            let frame = pose_frame(seq, now, Some(observation(open, right)));
            state = step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile).0;
        }
        let initial = state.left.source.unwrap().fingers.unwrap();
        let initial_right = state.right.source.unwrap().fingers.unwrap();
        assert_eq!(
            state.left.source.unwrap().mirrored().fingers,
            Some(initial_right)
        );

        // First new observation updates the continuous finger target immediately
        // and the render-clock smoother blends smoothly toward it.
        let frame = pose_frame(500, SETTLED_NS, Some(observation(closed, right)));
        state = step_arm_tracking(&state, Some(&frame), MonoTimeNs(SETTLED_NS), &profile).0;
        let source = state.left.source.unwrap().fingers.unwrap();
        assert_ne!(source, initial);
        assert_eq!(state.right.source.unwrap().fingers, Some(initial_right));
        assert_ne!(
            state.left.output.unwrap().fingers,
            Some(source),
            "render-clock filter smooths toward the new target without snapping"
        );
        for tick in 1..=30 {
            let now = SETTLED_NS + tick * 16_666_667;
            state = step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile).0;
            assert_eq!(state.right.source.unwrap().fingers, Some(initial_right));
        }
        let settled = state.left.output.unwrap().fingers.unwrap();
        assert!((settled.fingers[0][1] - source.fingers[0][1]).abs() < 0.01);
    }

    #[test]
    fn a_quarter_turn_reaches_the_new_palm_direction_in_five_render_ticks() {
        let mut arm = ArmSmootherState::new(palm_target([0.0, 0.0, 1.0]));
        let target = palm_target([1.0, 0.0, 0.0]);
        let first = arm.advance(target, RENDER_STEP_SEC).palm_normal.unwrap();
        assert!(first[0] > 0.0 && first[0] < 0.6);
        for _ in 1..5 {
            let output = arm.advance(target, RENDER_STEP_SEC);
            near(output.palm_forward.unwrap(), [0.0, 1.0, 0.0]);
        }
        let normal = arm.palm.unwrap().value * Vector3::z();
        assert!(normal.x > 0.96, "{normal:?}");
    }

    #[test]
    fn an_exactly_opposed_palm_turns_through_a_stable_side() {
        // Turning the palm over keeps its forward axis. The pair defines the
        // rotation axis even when the normal is exactly opposed.
        let dt = 1.0 / 60.0;
        let start = vector([0.0, 0.0, 1.0]);
        let mut palm = ArmSmootherState::new(palm_target(array(start)));
        let mut previous = start;
        let mut axis = Vector3::zeros();
        for _ in 0..300 {
            let current = vector(
                palm.advance(palm_target(array(-start)), dt)
                    .palm_normal
                    .unwrap(),
            );
            assert!(
                (current.norm() - 1.0).abs() < 1.0e-5,
                "the smoothed palm must stay a unit vector: {current:?}"
            );
            let turn = previous.cross(&current);
            if turn.norm() > 1.0e-6 {
                let first = if axis.norm() > 0.0 { &axis } else { &turn };
                assert!(
                    turn.dot(first) > 0.0,
                    "the palm must not reverse its turn: {turn:?}"
                );
                axis = turn;
            }
            previous = current;
        }
        assert!(
            previous.dot(&(-start)) > 1.0 - 1.0e-4,
            "the palm must reach the opposed observation: {previous:?}"
        );
    }

    #[test]
    fn a_palm_turn_never_leaves_the_plane_of_the_observation() {
        // The rotation between two palm planes is about the line where they meet,
        // so every intermediate direction stays inside the plane the two
        // observations span. A vector-space smoother can leave that plane
        // because it corrects all three components at once.
        let dt = 1.0 / 60.0;
        let from = vector([0.0, 0.0, 1.0]);
        let to = vector([1.0, 0.0, 0.0]);
        let mut palm = ArmSmootherState::new(palm_target(array(from)));
        for _ in 0..300 {
            let current = vector(
                palm.advance(palm_target(array(to)), dt)
                    .palm_normal
                    .unwrap(),
            );
            assert!(
                current.y.abs() < 1.0e-4,
                "the turn must stay in the observation's plane: {current:?}"
            );
        }
    }

    #[test]
    fn an_incomplete_or_degenerate_palm_holds_both_axes() {
        let initial = palm_target([0.0, 0.0, 1.0]);
        let mut palm = ArmSmootherState::new(initial);
        for (normal, forward) in [
            (None, Some([1.0, 0.0, 0.0])),
            (Some([1.0, 0.0, 0.0]), None),
            (Some([0.0; 3]), initial.palm_forward),
            (Some([f32::NAN, 0.0, 0.0]), initial.palm_forward),
            (initial.palm_forward, initial.palm_forward),
        ] {
            let output = palm.advance(
                ArmTrackingTarget {
                    palm_normal: normal,
                    palm_forward: forward,
                    ..initial
                },
                RENDER_STEP_SEC,
            );
            near(output.palm_normal.unwrap(), initial.palm_normal.unwrap());
            near(output.palm_forward.unwrap(), initial.palm_forward.unwrap());
        }
    }

    #[test]
    fn palm_smoothing_commutes_with_avatar_mirroring() {
        let mirror = |target| {
            vtuber_core::mirror::MotionMirror::new(true)
                .arms(
                    ArmTrackingTargets {
                        left: Some(target),
                        right: None,
                    },
                    ArmBlendWeights::default(),
                )
                .0
                .right
                .unwrap()
        };
        let initial = palm_target([0.0, 0.0, 1.0]);
        let mut left = ArmSmootherState::new(initial);
        let mut right = ArmSmootherState::new(mirror(initial));
        for tick in 0..240 {
            let t = tick as f32 / 60.0;
            let turn = UnitQuaternion::from_scaled_axis(Vector3::new(
                1.2 * t.sin(),
                1.8 * (0.7 * t).sin(),
                0.6 * (1.3 * t).sin(),
            ));
            let target = ArmTrackingTarget {
                palm_normal: Some(array(turn * Vector3::z())),
                palm_forward: Some(array(turn * Vector3::y())),
                ..initial
            };
            let expected = mirror(left.advance(target, RENDER_STEP_SEC));
            let actual = right.advance(mirror(target), RENDER_STEP_SEC);
            near(actual.palm_normal.unwrap(), expected.palm_normal.unwrap());
            near(actual.palm_forward.unwrap(), expected.palm_forward.unwrap());
        }
    }

    #[test]
    fn a_palm_flip_settles_within_half_a_second() {
        let mut palm = ArmSmootherState::new(palm_target([0.0, 0.0, 1.0]));
        let target = array(-vector([0.0, 0.0, 1.0]));
        let mut ticks = 0u32;
        loop {
            let current = vector(
                palm.advance(palm_target(target), RENDER_STEP_SEC)
                    .palm_normal
                    .unwrap(),
            );
            ticks += 1;
            if current.dot(&-vector([0.0, 0.0, 1.0])) > 1.0 - 1.0e-3 {
                break;
            }
            assert!(
                ticks < 30,
                "the palm must settle within half a second: {ticks}"
            );
        }
        assert!(
            ticks > 5,
            "the palm must still be smoothed, not snapped: {ticks} ticks"
        );
    }

    #[test]
    fn palm_loss_holds_the_normal_while_the_channel_returns_to_virtual() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let visible = ArmLandmarks {
            hand: Some(hand_toward_camera(base.wrist.meters)),
            ..base
        };
        let mut state = tracked_state(visible, &profile);
        assert_eq!(state.left.weights().palm, 1.0);

        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let control = feed(&mut state, base, 100 + seq, now, &profile).unwrap();
            let output = control.targets.left.unwrap();
            let normal = vector(output.palm_normal.unwrap());
            let forward = vector(output.palm_forward.unwrap());
            assert!(normal.dot(&forward).abs() < 2.0e-6);
        }
        assert_eq!(state.left.weights().palm, 0.0);
        assert_eq!(state.left.weights().wrist, 1.0);
        assert!(state.left.output.unwrap().palm_normal.is_some());
    }

    #[test]
    fn losing_the_wrist_returns_to_virtual_within_a_finite_time() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let hidden = hidden_arm(base);
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, hidden, 100 + seq, now, &profile);
        }
        assert_eq!(state.left.weights().wrist, 0.0);
        assert_eq!(state.left.weights().pole, 0.0);
        assert!(state.left.output.is_some());
    }

    #[test]
    fn losing_one_arm_does_not_stop_the_other() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let hidden = hidden_arm(base);
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let frame = pose_frame(seq + 100, now, Some(observation(hidden, base)));
            let (next, control) =
                step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
            state = next;
            assert_eq!(control.unwrap().weights.right.wrist, 1.0);
        }
        assert_eq!(state.left.weights().wrist, 0.0);
        assert_eq!(state.right.weights().wrist, 1.0);
    }

    #[test]
    fn reacquire_ramps_the_blend_without_a_jump() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let hidden = hidden_arm(base);
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, hidden, 100 + seq, now, &profile);
        }
        assert_eq!(state.left.weights().wrist, 0.0);

        let start = SETTLED_NS + FULL_RETURN_FRAMES * OBSERVATION_STEP_NS;
        let mut previous = 0.0;
        for seq in 0..40u64 {
            let now = start + seq * OBSERVATION_STEP_NS;
            let control = feed(&mut state, base, 1000 + seq, now, &profile).unwrap();
            let weight = control.weights.left.wrist;
            assert!(weight >= previous);
            assert!(weight <= 1.0);
            previous = weight;
        }
        assert_eq!(previous, 1.0);
    }

    #[test]
    fn a_lost_wrist_eases_to_virtual_within_the_hand_lowering_interval() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let hidden = hidden_arm(base);
        let loss_at = SETTLED_NS;

        let mut observations = Vec::new();
        for seq in 0..FULL_RETURN_FRAMES {
            let now = loss_at + seq * OBSERVATION_STEP_NS;
            let control = feed(&mut state, hidden, 100 + seq, now, &profile).unwrap();
            observations.push((now, control.weights.left.wrist));
        }

        // Keep the visibility gate and hold, then lower the arm before the
        // next benchmark gesture. The middle of the return must stay gradual.
        let (_, held) = observations[0];
        assert_eq!(held, 1.0);
        let at_one_second = observations
            .iter()
            .find(|(now, _)| *now >= loss_at + 1_150_000_000)
            .expect("one second is inside the recorded window")
            .1;
        assert!(
            at_one_second > 0.4 && at_one_second < 0.8,
            "the arm should be partway down after a second, got {at_one_second}"
        );
        let at_two_and_half_seconds = observations
            .iter()
            .find(|(now, _)| *now >= loss_at + 2_500_000_000)
            .expect("the hand-lowering interval is inside the recorded window")
            .1;
        assert_eq!(
            at_two_and_half_seconds, 0.0,
            "the arm should settle before the next gesture"
        );

        let mut previous = 1.0;
        for (now, weight) in &observations {
            assert!(
                *weight <= previous + 1.0e-6,
                "return must be monotonic: {weight} > {previous} at {now}"
            );
            previous = *weight;
        }
        assert_eq!(previous, 0.0);
    }

    #[test]
    fn held_observation_keeps_the_channel_present_during_reacquire() {
        // Exercise ten display ticks inside a deliberately long ramp.
        let profile = ArmTrackingProfile {
            reacquire_position: std::time::Duration::from_millis(200),
            ..Default::default()
        };
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let hidden = hidden_arm(base);
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, hidden, 100 + seq, now, &profile);
        }
        assert_eq!(state.left.weights().wrist, 0.0);

        // Reacquisition takes consecutive good camera frames, then the retained
        // observation is re-fed at render rate. The held ticks must keep
        // ramping instead of being mistaken for absence and snapping the
        // weight to full authority.
        let mut captured = SETTLED_NS + (FULL_RETURN_FRAMES + 1) * OBSERVATION_STEP_NS;
        let mut seq = 300;
        let mut first = 0.0;
        for step in 0..ARM_REACQUIRE_GOOD_FRAMES as u64 {
            seq = 300 + step;
            captured = SETTLED_NS + (FULL_RETURN_FRAMES + 1 + step) * OBSERVATION_STEP_NS;
            let control = feed(&mut state, base, seq, captured, &profile).unwrap();
            first = control.weights.left.wrist;
        }
        assert!((0.0..0.25).contains(&first), "got {first}");

        let mut previous = first;
        for tick in 1..=10u64 {
            let now = captured + tick * 16_666_667;
            let control = feed_held(&mut state, base, seq, captured, now, &profile).unwrap();
            let weight = control.weights.left.wrist;
            assert!(
                weight > previous,
                "held ticks must keep ramping: {weight} <= {previous}"
            );
            assert!(weight < 1.0, "held ticks must not snap to full: {weight}");
            previous = weight;
        }
    }

    #[test]
    fn a_stable_new_wrist_position_is_reconsidered_after_quarantine() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let accepted = state.left.source.unwrap();
        let moved = arm_at([-0.3, 0.0, 0.0], [-0.5, -0.4, 0.0]);
        let _ = feed(&mut state, moved, 100, SETTLED_NS, &profile);
        assert_eq!(state.left.source, Some(accepted));
        let _ = feed(
            &mut state,
            moved,
            101,
            SETTLED_NS + OBSERVATION_STEP_NS,
            &profile,
        );
        assert_ne!(state.left.source, Some(accepted));
        assert_ne!(
            state.left.output.unwrap().wrist,
            state.left.source.unwrap().wrist
        );
    }

    #[test]
    fn inconsistent_wrist_teleports_are_quarantined_and_return_to_virtual() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let tracked_source = state.left.source.unwrap();

        // More than one calibrated arm length away in a single observation.
        let teleport = arm_at([-0.3, 0.0, 0.0], [-0.5, -0.4, 0.0]);
        let other = arm_at([0.3, 0.0, 0.0], [0.5, 0.4, 0.0]);
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let input = if seq % 2 == 0 { teleport } else { other };
            let _ = feed(&mut state, input, 100 + seq, now, &profile);
        }

        // Consecutive observations remain inconsistent, so neither becomes
        // a target merely because its visibility/hand presence stays high.
        assert_eq!(state.left.source, Some(tracked_source));
        assert_eq!(state.left.weights().wrist, 0.0);

        // The real hand reappears and its next consistent observation
        // reconnects from zero without a jump.
        let now = SETTLED_NS + FULL_RETURN_FRAMES * OBSERVATION_STEP_NS;
        let _ = feed(&mut state, base, 300, now, &profile);
        let control = feed(&mut state, base, 301, now + OBSERVATION_STEP_NS, &profile).unwrap();
        let weight = control.weights.left.wrist;
        assert!((0.0..0.5).contains(&weight), "got {weight}");
        assert_eq!(state.left.source, Some(tracked_source));
    }

    #[test]
    fn a_far_detection_after_a_real_loss_reacquires_smoothly() {
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let tracked_source = state.left.source.unwrap();
        let hidden = hidden_arm(base);

        // A real gap long enough for the return to be under way.
        for seq in 0..20u64 {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, hidden, 100 + seq, now, &profile);
        }
        assert!(state.left.weights().wrist < 1.0);

        // The hand is detected far from where it was lost and stays good for
        // the frames reacquisition hysteresis requires. It may be anywhere,
        // but it must blend in from the current authority.
        let far = arm_at([-0.3, 0.0, 0.0], [-0.5, -0.4, 0.0]);
        let mut weight = 0.0;
        for step in 0..ARM_REACQUIRE_GOOD_FRAMES as u64 {
            let now = SETTLED_NS + (20 + step) * OBSERVATION_STEP_NS;
            let control = feed(&mut state, far, 120 + step, now, &profile).unwrap();
            weight = control.weights.left.wrist;
        }
        assert!(
            weight > 0.0 && weight < 1.0,
            "reacquisition must ramp, got {weight}"
        );
        assert_ne!(state.left.source, Some(tracked_source));
        near(
            state.left.source.unwrap().wrist,
            [-0.5 / 0.7, 0.4 / 0.7, 0.0],
        );
    }

    #[test]
    fn a_returning_arm_needs_fewer_good_frames_than_a_cold_start() {
        // The count is in camera frames, and Pose and the Hand Landmarker share
        // one worker, so the wait scales with however slow inference currently
        // is. A cold start has to survive the calibration window; a return only
        // has to reject a single spurious detection, because the shared acquire
        // ramp is what brings the authority back.
        let mut gate = ArmAdoptionGate::new();
        for _ in 0..ARM_GOOD_FRAMES - 1 {
            assert!(!gate.update(Some(1.0), true));
        }
        assert!(gate.update(Some(1.0), true), "the cold start adopts");
        for _ in 0..ARM_BAD_FRAMES - 1 {
            assert!(gate.update(Some(0.0), true));
        }
        assert!(!gate.update(Some(0.0), true), "the arm is lost");

        let mut frames = 0u32;
        loop {
            frames += 1;
            if gate.update(Some(1.0), true) {
                break;
            }
            assert!(
                frames <= ARM_REACQUIRE_GOOD_FRAMES,
                "a returning arm must not wait the cold-start count: {frames}"
            );
        }
        assert_eq!(frames, ARM_REACQUIRE_GOOD_FRAMES);

        // A single good frame in the middle of the return is not enough on its
        // own, so the shorter count still rejects a flapping decision.
        let mut gate = ArmAdoptionGate::new();
        for _ in 0..ARM_GOOD_FRAMES - 1 {
            assert!(!gate.update(Some(1.0), true));
        }
        assert!(gate.update(Some(1.0), true));
        for _ in 0..ARM_BAD_FRAMES - 1 {
            assert!(gate.update(Some(0.0), true));
        }
        assert!(!gate.update(Some(0.0), true));
        assert!(!gate.update(Some(1.0), true));
        assert!(gate.update(Some(1.0), true));
    }

    #[test]
    fn a_returned_arm_still_ramps_its_authority_back_in() {
        // Reacquisition starts at the current authority and reaches full weight
        // after the two-frame confirmation and the position ramp.
        let profile = ArmTrackingProfile::default();
        let base = ArmLandmarks {
            hand: Some(flat_hand([[0.0; 3]; 4], [0.0; 2])),
            wrist: point([0.7, 0.0, 0.0]),
            ..arm()
        };
        let mut state = tracked_state(base, &profile);
        let hidden = hidden_arm(base);
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let _ = feed(&mut state, hidden, 100 + seq, now, &profile);
        }
        assert_eq!(state.left.weights().wrist, 0.0);

        let start = SETTLED_NS + (FULL_RETURN_FRAMES + 1) * OBSERVATION_STEP_NS;
        let mut previous = 0.0;
        let mut reached_full_after = None;
        let mut previous_hand = 0.0;
        let mut hand_ramped = false;
        for step in 0..40u64 {
            let now = start + step * OBSERVATION_STEP_NS;
            let weights = feed(&mut state, base, 1000 + step, now, &profile)
                .unwrap()
                .weights
                .left;
            let weight = weights.wrist;
            assert!(weight >= previous, "the acquire ramp must not reverse");
            assert!(weight <= 1.0);
            assert_eq!(weights.palm, weights.fingers);
            assert!(weights.palm >= previous_hand && weights.palm <= 1.0);
            // With both channels visible, the wrist must keep up with
            // the returning palm throughout the default ramp.
            assert!((weight - weights.palm).abs() < 1.0e-5);
            hand_ramped |= weights.palm > 0.0 && weights.palm < 1.0;
            previous_hand = weights.palm;
            if weight >= 1.0 {
                assert!(hand_ramped);
                assert_eq!(weights.palm, 1.0);
                reached_full_after = Some(step);
                break;
            }
            previous = weight;
        }
        let elapsed_sec = reached_full_after.expect("the arm must come back") as f32
            * OBSERVATION_STEP_NS as f32
            * 1.0e-9;
        assert!(
            (profile.reacquire_position.as_secs_f32()
                ..=profile.reacquire_position.as_secs_f32() + 0.07)
                .contains(&elapsed_sec),
            "the authority must still ramp over the acquire time: {elapsed_sec}"
        );
    }

    #[test]
    fn one_sides_loss_does_not_disturb_the_other_sides_recovery() {
        // Losing one arm must not consume the other arm's adoption state, and a
        // return on one side must not be read as the other side being seen.
        let profile = ArmTrackingProfile::default();
        let base = arm();
        let mut state = tracked_state(base, &profile);
        let hidden = hidden_arm(base);

        // Only the left arm goes out of frame; the right keeps good observations
        // and must stay at full authority throughout.
        for seq in 0..FULL_RETURN_FRAMES {
            let now = SETTLED_NS + seq * OBSERVATION_STEP_NS;
            let frame = pose_frame(seq + 100, now, Some(observation(hidden, base)));
            let (next, control) =
                step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
            state = next;
            assert_eq!(control.unwrap().weights.right.wrist, 1.0);
        }
        assert_eq!(state.left.weights().wrist, 0.0);
        assert!(!state.left.adoption.adopted);
        assert!(state.left.adoption.returned);
        assert!(state.right.adoption.adopted);
        assert!(!state.right.adoption.returned);
    }

    #[test]
    fn near_full_extension_does_not_flip_the_elbow_plane() {
        let profile = ArmTrackingProfile::default();
        let theta = std::f32::consts::FRAC_PI_6;
        let upper = 0.4;
        let bent = arm_at(
            [upper * theta.cos(), upper * theta.sin(), 0.0],
            [2.0 * upper * theta.cos(), 0.0, 0.0],
        );
        let state = tracked_state(bent, &profile);
        let mut previous = state.left.last_pole.unwrap();
        let state = (0..30u64).fold(state, |state, step| {
            let noise = if step % 2 == 0 { 0.001 } else { -0.001 };
            let extended = arm_at([upper, noise, 0.0], [2.0 * upper, 0.0, 0.0]);
            let now = 10_000_000_000 + step * OBSERVATION_STEP_NS;
            let frame = pose_frame(100 + step, now, Some(observation(extended, extended)));
            let (next, _) = step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
            if let Some(current) = next.left.last_pole {
                let before = finite_normalized(vector(previous)).unwrap();
                let after = finite_normalized(vector(current)).unwrap();
                assert!(before.dot(&after) > 0.0, "pole flipped at step {step}");
                previous = current;
            }
            next
        });
        let rebent = arm_at(
            [upper * theta.cos(), upper * theta.sin(), 0.0],
            [2.0 * upper * theta.cos(), 0.0, 0.0],
        );
        let now = 10_000_000_000 + 30 * OBSERVATION_STEP_NS;
        let frame = pose_frame(130, now, Some(observation(rebent, rebent)));
        let (next, _) = step_arm_tracking(&state, Some(&frame), MonoTimeNs(now), &profile);
        let before = finite_normalized(vector(previous)).unwrap();
        let after = finite_normalized(vector(next.left.last_pole.unwrap())).unwrap();
        assert!(before.dot(&after) > 0.0);
    }

    #[test]
    fn tracked_elbow_preserves_its_observed_position_not_only_the_bend_plane() {
        let profile = ArmTrackingProfile::default();
        let observed = arm();
        let state = tracked_state(observed, &profile);
        let reference = measure_arm_reference(observed).unwrap();
        let wanted = retarget_arm_landmarks(observed, reference);
        let output = state.left.output.unwrap();
        near(output.wrist, wanted.wrist);
        near(output.elbow_pole, wanted.elbow_pole);
    }

    #[test]
    fn observation_quality_does_not_invent_missing_scores() {
        let profile = ArmTrackingProfile::default();
        let mut arm = arm();
        arm.elbow.visibility = None;
        arm.elbow.presence = None;
        arm.hand = None;
        let quality = assess_arm_observation(&arm, &profile);
        assert!(quality.shoulder);
        assert!(quality.wrist);
        assert!(!quality.elbow);
        assert!(!quality.palm);
        assert!(quality.follows_wrist());
        assert!(!quality.uses_elbow());
    }

    #[test]
    fn an_opposed_elbow_plane_crosses_to_the_observation() {
        // A bent arm establishes a bend side; the hand then moves so the
        // observed plane is on the other side of the shoulder-wrist axis. The
        // retained plane must rotate across to the observation instead of being
        // pinned on the wrong side (which wraps the upper arm past its range).
        let axis = vector([0.0, 0.0, 1.0]);
        let established = stabilize_elbow_pole(
            None,
            ArmTrackingTarget {
                wrist: [0.0, 0.0, 0.6],
                elbow_pole: [1.0, 0.0, 0.0],
                palm_normal: None,
                palm_forward: None,
                fingers: None,
            },
        )
        .expect("a bent arm defines a plane");

        let opposed = ArmTrackingTarget {
            wrist: [0.0, 0.0, 0.6],
            elbow_pole: [-1.0, 0.2, 0.0],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        let crossed = stabilize_elbow_pole(Some(established), opposed).expect("plane");
        let observed = finite_normalized(perpendicular(vector(opposed.elbow_pole), axis))
            .expect("observed plane");
        let crossed_direction = finite_normalized(vector(crossed)).expect("crossed plane");
        assert!(
            crossed_direction.dot(&observed) > 0.999,
            "an opposed plane must cross to the observation: {crossed_direction:?} vs {observed:?}"
        );
    }

    #[test]
    fn undefined_pole_returns_no_pole_instead_of_a_world_axis() {
        assert_eq!(
            stabilize_elbow_pole(
                None,
                ArmTrackingTarget {
                    wrist: [0.0, 0.0, 0.0],
                    elbow_pole: [0.1, 0.2, 0.0],
                    palm_normal: None,
                    palm_forward: None,
                    fingers: None,
                },
            ),
            None
        );
    }

    #[test]
    fn a_near_full_extension_holds_the_elbow_plane_instead_of_flipping_it() {
        // The observed plane is well-conditioned while the arm is bent. As the
        // observation extends it becomes noisy and the plane must hold its last
        // direction rather than jump to the virtual pole.
        let bent = ArmTrackingTarget {
            wrist: [0.6, 0.0, 0.0],
            elbow_pole: [0.3, 0.5, 0.0],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        let established = stabilize_elbow_pole(None, bent).expect("a bent arm defines a plane");
        let noisy = ArmTrackingTarget {
            wrist: [1.05, 0.0, 0.0],
            elbow_pole: [0.3, -0.5, 0.0],
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        };
        let held =
            stabilize_elbow_pole(Some(established), noisy).expect("the previous plane holds");
        let established_direction = finite_normalized(vector(established)).unwrap();
        let held_direction = finite_normalized(vector(held)).unwrap();
        assert!(
            established_direction.dot(&held_direction) > 0.0,
            "an extending arm must keep its bend side: {established:?} -> {held:?}"
        );
    }
}
