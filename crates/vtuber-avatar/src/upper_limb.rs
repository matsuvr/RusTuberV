//! Joint-coordinate candidate and single FK for the upper-limb solver.

use crate::arm::{ArmChainBinding, ArmIkInput, ArmIkTarget, RestSpaceBonePose};
use crate::arm_pose::{ResolvedArmPose, ResolvedBoneDelta};
use crate::collision::BoneMotion;
use bevy::prelude::*;
use vtuber_core::arm_tracking::HandFingerPose;

/// Plane, elevation, axial rotation, elbow, radioulnar rotation, wrist
/// flexion/deviation, independent SC protraction/elevation. AC remains
/// coupled to humeral plane/elevation by the published rhythm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ArmJoints {
    pub angles: [f32; 9],
    pub rest_curl: f32,
}

pub(crate) const BOUNDS: [(f32, f32); 9] = [
    // Same MyoArm 93b0ca8 revision as the axes and offsets. Its inverse
    // phantom joint cancels the plane rotation before shoulder_rot, matching
    // our globe axial coordinate. Do not mix in a different model's bounds.
    (-1.658, 2.269),
    (0.0, std::f32::consts::PI),
    (-1.571, 2.094),
    (0.0, crate::arm::ELBOW_FLEXION_LIMIT_RAD),
    (
        -crate::arm::FOREARM_ROLL_LIMIT_RAD,
        crate::arm::FOREARM_ROLL_LIMIT_RAD,
    ),
    (
        -vtuber_core::arm_tracking::WRIST_BEND_LIMIT_RAD,
        vtuber_core::arm_tracking::WRIST_BEND_LIMIT_RAD,
    ),
    (
        -10.0 * std::f32::consts::PI / 180.0,
        25.0 * std::f32::consts::PI / 180.0,
    ),
    // Envelope of the adopted bivariate rhythm over the admitted humeral
    // plane/elevation domain. MyoArm's one-variable rhythm limits would
    // incorrectly forbid the positive protraction term at anterior planes.
    (-0.120 * 1.658 - 0.242 * std::f32::consts::PI, 0.120 * 2.269),
    (-0.046 * 2.269, 0.046 * 1.658 + 0.123 * std::f32::consts::PI),
];

/// Palm plane normal and longitudinal axis in the same coordinate space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PalmBasis {
    pub normal: Vec3,
    pub forward: Vec3,
}

#[derive(Clone, Debug)]
pub(crate) struct ArmCandidate {
    pub joint_margin: f32,
    pub joint_margins: crate::joint_limits::ShoulderMargins,
    pub resolved: ResolvedArmPose,
    pub shoulder: Vec3,
    pub elbow: Vec3,
    pub wrist: Vec3,
    pub palm: Option<PalmBasis>,
    pub motion: [Option<(Entity, BoneMotion)>; 4],
}

impl ArmCandidate {
    pub fn motion_for(&self, bone: Entity) -> Option<BoneMotion> {
        self.motion.iter().flatten().find_map(|&(id, motion)| {
            (id == bone).then_some(motion)
        })
    }
}

impl ArmJoints {
    /// Smooth small corrections against the last displayed velocity,
    /// even when a camera sample is repeated or arrives early.
    pub(super) fn smooth_output(
        self,
        mut solved: Self,
        displayed: [f32; 9],
        priority: f32,
    ) -> Self {
        use crate::upper_limb_solver::MAX_STEP_RADIANS;
        let activity = (priority * 4.0).min(1.0);
        // Release the quiet response on a new reach, even from rest.
        let onset = (priority / 0.012).powi(2);
        for ((end, now), velocity) in solved.angles.iter_mut().zip(self.angles).zip(displayed) {
            let step = *end - now;
            let carry = velocity.clamp(step.min(0.0), step.max(0.0));
            // Small IK corrections need damping even below the wrist noise
            // radius. During a reach, preserve an established stride instead.
            let quiet = 0.84 / (1.0 + (step / 0.028).powi(4) + onset);
            let power = velocity.powi(4);
            let motion = power / (power + 0.01_f32.powi(4));
            let reach = (0.05 + 0.90 * motion) / (1.0 + (step / MAX_STEP_RADIANS).powi(2));
            *end -= quiet.max(reach * activity) * (step - carry);
        }
        solved.bound();
        solved
    }

    pub(super) const REACH_SCALE: f32 = 2.0 / 3.0;

    /// Give a resolved reach up to 0.5 radians per camera interval in
    /// elevation and flexion. A stationary or unobserved arm keeps 0.375.
    pub(super) fn reach_scale(priority: f32) -> f32 {
        Self::REACH_SCALE * (1.0 - 0.25 * priority)
    }

    // The plane parameter enters a conjugated swing twice with opposite
    // signs. Its angular speed at elevation e is 2 sin(e/2) per radian.
    // Keep the original trust bound above 60 degrees and include the
    // coupled AC rotation even with the arm pointing straight down.
    pub(super) fn plane_scale(self) -> f32 {
        let [_, elevation, ..] = self.angles;
        let [_, _, x, y, z] = crate::girdle::rhythm(1.0, 0.0);
        (2.0 * (0.5 * elevation).sin()).clamp(x.abs() + y.abs() + z.abs(), 1.0)
    }

    // A single angular budget per joint. For the Y-Z-Y shoulder the
    // squared speed is affine in cos(elevation), so its maximum on a
    // linear segment occurs at one of the two endpoint elevations.
    fn shoulder_travel(self, next: Self, priority: f32) -> f32 {
        let [p, e, a, ..] = self.angles;
        let [p1, e1, a1, ..] = next.angles;
        let dp = p1 - p;
        let rise = (e1 - e) * (Self::reach_scale(priority) / Self::REACH_SCALE);
        let swing = |elevation: f32| {
            let (sin, cos) = elevation.sin_cos();
            // R_y(-s*p) R_z(s*e) R_y(s*(p-a)): the two plane
            // rotations contribute opposite spins along the humerus.
            Vec3::new(rise, dp * sin, a1 - a - dp * (1.0 - cos)).length()
        };
        // Neither the plane change nor the twist gains speed from a lift.
        (Self::REACH_SCALE * swing(e).max(swing(e1)))
            .max(dp.abs() * self.plane_scale().max(next.plane_scale()))
            .max((a1 - a).abs())
    }

    /// Lower bound on travel time if a full-speed reach is confirmed.
    pub(super) fn travel_to(self, next: Self) -> f32 {
        self.reach_travel(next, 1.0)
    }

    pub(super) fn reach_travel(self, next: Self, priority: f32) -> f32 {
        let [_, _, _, f, r, x, z, sc, lift] = self.angles;
        let [_, _, _, f1, r1, x1, z1, sc1, lift1] = next.angles;
        self.shoulder_travel(next, priority)
            .max((Self::reach_scale(priority) * (f1 - f)).hypot(r1 - r))
            .max((x1 - x).hypot(z1 - z))
            .max((sc1 - sc).hypot(lift1 - lift))
    }

    /// Only shoulder swing, axial rotation and elbow flexion move the reach.
    /// Keep the last palm and clavicle angles until they can be measured.
    pub(super) fn extrapolate(self, previous: Self, intervals: f32) -> Self {
        let mut next = self;
        for (q, prior) in next.angles.iter_mut().zip(previous.angles).take(4) {
            *q += (*q - prior) * intervals;
        }
        next.bound();
        next.limit_step(self, crate::upper_limb_solver::MAX_STEP_RADIANS);
        next
    }

    /// Spend the elbow's angular budget on flexion first. Forearm roll and
    /// wrist articulation can use the remaining speed without slowing a reach.
    pub(super) fn limit_step(&mut self, from: Self, budget: f32) {
        self.limit_reach(from, budget, 0.0);
    }

    pub(super) fn limit_reach(&mut self, from: Self, budget: f32, priority: f32) {
        // Shortening a shoulder swing cannot increase its peak speed:
        // its interval of elevations is a subset of the original interval.
        let swing = from.shoulder_travel(*self, priority);
        if swing > budget {
            for (to, start) in self.angles.iter_mut().zip(from.angles).take(3) {
                *to = start + (budget / swing) * (*to - start);
            }
        }
        let [_, _, _, bend, roll, x, z, sc, lift] = &mut self.angles;
        let [_, _, _, f0, r0, x0, z0, sc0, lift0] = from.angles;
        let scale = Self::reach_scale(priority);
        let limit = budget / scale;
        *bend = (*bend).clamp(f0 - limit, f0 + limit);
        let flex = scale * (*bend - f0);
        let remaining = (budget * budget - flex * flex).max(0.0).sqrt();
        *roll = r0 + (*roll - r0).clamp(-remaining, remaining);
        for (u, v, u0, v0) in [(x, z, x0, z0), (sc, lift, sc0, lift0)] {
            let length = (*u - u0).hypot(*v - v0);
            if length > budget {
                *u = u0 + (budget / length) * (*u - u0);
                *v = v0 + (budget / length) * (*v - v0);
            }
        }
    }

    pub fn valid(&self) -> bool {
        let [_, _, _, _, _, x, z, ..] = self.angles;
        x.hypot(z) <= vtuber_core::arm_tracking::WRIST_BEND_LIMIT_RAD
            && self
                .angles
                .iter()
                .zip(BOUNDS)
                .all(|(v, (min, max))| v.is_finite() && *v >= min && *v <= max)
    }

    pub fn bound(&mut self) {
        for (angle, (min, max)) in self.angles.iter_mut().zip(BOUNDS) {
            *angle = angle.clamp(min, max);
        }
        // Flexion and deviation share one bend allowance. The disk is
        // convex, so a straight joint segment stays inside for its full span.
        let [_, _, _, _, _, x, z, ..] = &mut self.angles;
        let bend = x.hypot(*z);
        let limit = vtuber_core::arm_tracking::WRIST_BEND_LIMIT_RAD;
        if bend > limit {
            let scale = (limit - 2.0 * f32::EPSILON) / bend;
            *x *= scale;
            *z *= scale;
        }
    }

    pub fn from_solution(
        chain: &ArmChainBinding,
        solution: crate::arm::ArmIkSolution,
    ) -> Option<Self> {
        let input = ArmIkInput::from_chain(
            chain,
            ArmIkTarget {
                wrist: solution.wrist,
                elbow_pole: solution.elbow,
            },
        );
        let shoulder = crate::shoulder::coordinates(chain, solution.upper_arm_global_rotation)?;
        let elbow =
            crate::skeleton::joint_coordinates(input.skeleton_rest(), solution.skeleton_pose())?;
        let p = shoulder.plane.unwrap_or(0.0);
        let sc = crate::girdle::rhythm(p, shoulder.elevation);
        let mut state = Self {
            angles: [
                p,
                shoulder.elevation,
                shoulder.axial,
                elbow.x,
                elbow.y,
                0.0,
                0.0,
                sc[0],
                sc[1],
            ],
            rest_curl: 0.0,
        };
        state.bound();
        Some(state)
    }

    fn shoulder_frame(self, chain: &ArmChainBinding) -> Option<(Quat, crate::girdle::GirdlePose)> {
        if !self.valid() {
            return None;
        }
        let [plane, elevation, axial, _, _, _, _, sc_pro, sc_elv] = self.angles;
        let upper = crate::shoulder::from_coordinates(
            chain,
            crate::shoulder::ShoulderCoordinates {
                plane: Some(plane),
                elevation,
                axial,
            },
        )?;
        let girdle =
            crate::girdle::forward(chain, plane, elevation, Some(Vec2::new(sc_pro, sc_elv)))?;
        Some((upper, girdle))
    }

    /// Check the joint domain without constructing hand/finger poses or skin motions.
    pub fn joint_domain(
        self,
        chain: &ArmChainBinding,
    ) -> Option<(crate::joint_limits::ShoulderMargins, f32)> {
        let (upper, girdle) = self.shoulder_frame(chain)?;
        crate::joint_limits::shoulder_margins(chain, girdle.rotation, upper)
    }

    /// Resolve digits only for the admitted display pose. Collision capsules
    /// are attached to the arm and rigid palm, never to digit bones.
    pub fn display_pose(
        self,
        chain: &ArmChainBinding,
        mut pose: ResolvedArmPose,
        fingers: Option<(HandFingerPose, f32)>,
    ) -> ResolvedArmPose {
        pose.fingers = fingers
            .and_then(|(f, weight)| {
                crate::tracked_arm::observed_finger_deltas(chain, f, weight, self.rest_curl)
            })
            .unwrap_or_else(|| crate::arm_pose::resolve_finger_pose(chain, self.rest_curl));
        pose
    }

    fn skeleton(chain: &ArmChainBinding) -> crate::skeleton::TwoBoneRest {
        let input = ArmIkInput::from_chain(
            chain,
            ArmIkTarget {
                wrist: chain.rest.wrist.position,
                elbow_pole: chain.rest.elbow.position,
            },
        );
        input.skeleton_rest()
    }

    pub(super) fn wrist_projection(chain: &ArmChainBinding) -> impl Fn(Self) -> Option<Vec3> + '_ {
        let project = Self::arm_projection(chain);
        move |arm| project(arm).map(|[_, wrist]| wrist)
    }

    /// Elbow and wrist relative to the same shoulder. No skin or hand FK.
    pub(super) fn arm_projection(
        chain: &ArmChainBinding,
    ) -> impl Fn(Self) -> Option<[Vec3; 2]> + '_ {
        let rest = Self::skeleton(chain);
        move |arm: Self| {
            let (upper, girdle) = arm.shoulder_frame(chain)?;
            let (margins, _) =
                crate::joint_limits::shoulder_margins(chain, girdle.rotation, upper)?;
            if margins.iter().any(|m| *m < 0.0) {
                return None;
            }
            let [_, _, _, flexion, roll, ..] = arm.angles;
            let pose = crate::skeleton::from_joints(rest, upper, flexion, roll)?;
            Some([pose.middle - rest.start, pose.end - rest.start])
        }
    }

    /// Arm and rigid-palm FK used by search and continuous collision checks.
    pub fn forward(self, chain: &ArmChainBinding) -> Option<ArmCandidate> {
        let (upper, girdle) = self.shoulder_frame(chain)?;
        let [_, _, _, flexion, roll, wrist_f, wrist_d, _, _] = self.angles;
        let pose = crate::skeleton::from_joints(Self::skeleton(chain), upper, flexion, roll)?;
        let displacement = girdle.centre - chain.rest.upper_arm.position;
        let elbow = pose.middle + displacement;
        let wrist = pose.end + displacement;
        let lower_model = pose.middle_rotation * chain.rest.elbow.global_rotation.inverse();
        let palm =
            crate::arm::rest_palm_normal(chain).zip(crate::tracked_arm::rest_palm_forward(chain));
        let wrist_delta = if let Some((normal, _)) = palm {
            let frame = crate::tracked_arm::palm_frame(
                normal,
                chain.rest.wrist.position - chain.rest.elbow.position,
            )?;
            crate::skeleton::rest_delta(
                frame
                    * Quat::from_rotation_x(wrist_f)
                    * Quat::from_rotation_z(wrist_d)
                    * frame.inverse(),
                chain.rest.wrist.global_rotation,
            )
        } else if wrist_f == 0.0 && wrist_d == 0.0 {
            Quat::IDENTITY
        } else {
            return None;
        };
        let hand_model = lower_model
            * chain.rest.wrist.global_rotation
            * wrist_delta
            * chain.rest.wrist.global_rotation.inverse();
        let shoulder = chain
            .shoulder
            .zip(chain.rest.shoulder)
            .map(|(entity, rest)| ResolvedBoneDelta {
                entity,
                delta: crate::skeleton::rest_delta(girdle.rotation, rest.global_rotation),
            });
        let resolved = ResolvedArmPose {
            upper_arm: chain.upper_arm,
            lower_arm: chain.lower_arm,
            upper_arm_delta: (chain.rest.upper_arm.global_rotation.inverse()
                * girdle.rotation.inverse()
                * upper)
                .normalize(),
            lower_arm_delta: pose.middle_delta,
            shoulder,
            hand: Some(ResolvedBoneDelta {
                entity: chain.hand,
                delta: wrist_delta,
            }),
            fingers: Default::default(),
        };
        let bone = |entity, rest: RestSpaceBonePose, position, rotation: Quat| {
            (
                entity,
                BoneMotion {
                    rotation,
                    translation: position - rotation * rest.position,
                },
            )
        };
        let motion = [
            chain.shoulder.zip(chain.rest.shoulder).map(|(id, rest)| {
                bone(id, rest, rest.position, girdle.rotation)
            }),
            Some(bone(
                chain.upper_arm,
                chain.rest.upper_arm,
                girdle.centre,
                upper * chain.rest.upper_arm.global_rotation.inverse(),
            )),
            Some(bone(chain.lower_arm, chain.rest.elbow, elbow, lower_model)),
            Some(bone(chain.hand, chain.rest.wrist, wrist, hand_model)),
        ];
        let (joint_margins, _) =
            crate::joint_limits::shoulder_margins(chain, girdle.rotation, upper)?;
        Some(ArmCandidate {
            joint_margin: joint_margins.into_iter().fold(f32::INFINITY, f32::min),
            joint_margins,
            resolved,
            shoulder: girdle.centre,
            elbow,
            wrist,
            palm: palm.map(|(normal, forward)| PalmBasis {
                normal: hand_model * normal,
                forward: hand_model * forward,
            }),
            motion,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic
    )]
    use super::*;
    use crate::arm::*;

    #[test]
    fn current_fingers_reach_display_at_every_point_of_the_admitted_arm_path() {
        for side in [ArmSide::Left, ArmSide::Right] {
            let mut chain = chain(side);
            let proximal = chain.finger_rest.index.proximal.unwrap();
            let mut intermediate = proximal;
            intermediate.entity = Entity::from_raw_u32(80).unwrap();
            intermediate.rest.position += if side == ArmSide::Left {
                Vec3::X
            } else {
                -Vec3::X
            } * 0.03;
            chain.finger_rest.index.intermediate = Some(intermediate);
            let start = state(0.8, 0.7, -0.3, 1.0);
            let mut end = start;
            end.rest_curl = 0.4;
            let fingers = HandFingerPose {
                fingers: [[0.3, 0.5, 0.2]; 4],
                spread: [0.0; 4],
                thumb: [0.2; 2],
                thumb_spread: 0.0,
                thumb_cmc: [0.0; 2],
            };
            let baseline = start.forward(&chain).unwrap();
            for amount in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let joints = crate::upper_limb_path::interpolate(
                    [Some(start), None],
                    [Some(end), None],
                    amount,
                )[0]
                .unwrap();
                let search = joints.forward(&chain).unwrap();
                assert_eq!(search.motion, baseline.motion);
                assert_eq!(search.resolved.fingers, Default::default());
                assert!(search.motion_for(proximal.entity).is_none());
                assert!(search.motion_for(intermediate.entity).is_none());
                let displayed = joints.display_pose(&chain, search.resolved, Some((fingers, 0.8)));
                let expected = crate::tracked_arm::observed_finger_deltas(
                    &chain,
                    fingers,
                    0.8,
                    joints.rest_curl,
                )
                .unwrap();
                assert_eq!(displayed.fingers, expected);
                assert!(displayed.fingers.index.proximal.is_some());
                assert_eq!(displayed.upper_arm_delta, baseline.resolved.upper_arm_delta);
                assert_ne!(
                    displayed.fingers,
                    joints.display_pose(&chain, search.resolved, None).fingers
                );
            }
        }
    }

    #[test]
    fn submilliradian_fk_arcs_do_not_snap_to_identity() {
        let from = Quat::from_euler(EulerRot::XYZ, 0.3, -0.2, 0.4) * Vec3::Y;
        let axis = from.cross(Vec3::Z).normalize();
        for i in -100..=100 {
            let angle = i as f32 * 0.00001;
            let to = Quat::from_axis_angle(axis, angle) * from;
            let arc = crate::skeleton::minimal_arc(from, to).unwrap();
            assert!((arc * from).distance(to) < 4.0 * f32::EPSILON);
        }
    }

    pub fn chain(side: ArmSide) -> ArmChainBinding {
        let s = if side == ArmSide::Left { 1.0 } else { -1.0 };
        let base = if side == ArmSide::Left { 10 } else { 30 };
        let entity = |i: u32| Entity::from_raw_u32(base + i).unwrap();
        let rest = |p| RestSpaceBonePose {
            position: p,
            global_rotation: Quat::from_euler(EulerRot::XYZ, 0.3, -0.2, 0.4),
            local_rotation: Quat::IDENTITY,
        };
        let shoulder = rest(Vec3::new(s * 0.035, 1.35, 0.0));
        let upper = rest(Vec3::new(s * 0.16, 1.35, 0.0));
        let elbow = rest(upper.position + Vec3::new(s * 0.30, 0.0, 0.0));
        let wrist = rest(elbow.position + Vec3::new(s * 0.26, -0.01, 0.0));
        let finger = |i, z| {
            Some(FingerJointRestBinding {
                entity: entity(i),
                rest: rest(wrist.position + Vec3::new(s * 0.06, 0.0, z)),
            })
        };
        ArmChainBinding {
            side,
            shoulder: Some(entity(0)),
            upper_arm: entity(1),
            lower_arm: entity(2),
            hand: entity(3),
            fingers: Default::default(),
            finger_rest: FingerRestReferences {
                index: FingerJointRestReferences {
                    proximal: finger(4, 0.02),
                    ..Default::default()
                },
                little: FingerJointRestReferences {
                    proximal: finger(5, -0.02),
                    ..Default::default()
                },
                ..Default::default()
            },
            rest: ArmRestGeometry {
                shoulder: Some(shoulder),
                upper_arm: upper,
                elbow,
                wrist,
                upper_arm_length: upper.position.distance(elbow.position),
                forearm_length: elbow.position.distance(wrist.position),
                total_arm_length: upper.position.distance(elbow.position)
                    + elbow.position.distance(wrist.position),
            },
            capabilities: ArmChainCapabilities {
                has_shoulder: true,
                has_fingers: true,
            },
        }
    }

    pub(crate) fn raised_elbow() -> ArmJoints {
        let degrees: [f32; 9] = [81.0, 143.1, -43.4, 75.8, 24.8, -7.3, -8.3, 6.3, 7.2];
        ArmJoints {
            angles: degrees.map(f32::to_radians),
            rest_curl: 0.0,
        }
    }

    pub fn state(p: f32, e: f32, a: f32, f: f32) -> ArmJoints {
        let [sp, se, ..] = crate::girdle::rhythm(p, e);
        let mut state = ArmJoints {
            angles: [p, e, a, f, 0.0, 0.0, 0.0, sp, se],
            rest_curl: 0.0,
        };
        state.bound();
        state
    }

    #[test]
    fn a_fast_palm_turn_cannot_slow_the_elbow_step() {
        let start = state(0.8, 1.1, -0.2, 0.7);
        let reach = state(0.8, 1.1, -0.2, 1.0);
        let budget = crate::upper_limb_solver::MAX_STEP_RADIANS;
        for sign in [-1.0, 1.0] {
            let mut combined = reach;
            combined.angles[4] = sign * budget;
            combined.angles[5] = sign * budget;
            combined.angles[6] = 0.15;
            assert!(start.travel_to(combined) > budget);
            combined.limit_step(start, budget);
            assert!(combined.valid());
            assert!(start.travel_to(combined) <= budget + 1.0e-6);
            assert_eq!(combined.angles[..4], reach.angles[..4]);
            assert!(combined.angles[4] * sign > 0.0);
        }
    }

    #[test]
    fn a_confirmed_reach_only_accelerates_lift_and_bend() {
        let start = state(0.4, 0.6, -0.2, 0.7);
        let budget = crate::upper_limb_solver::MAX_STEP_RADIANS;
        let end = state(0.4, 1.2, -0.2, 1.3);
        let mut quiet = end;
        quiet.limit_step(start, budget);
        let mut fast = end;
        fast.limit_reach(start, budget, 1.0);
        for i in [1, 3] {
            assert!((quiet.angles[i] - start.angles[i] - 0.375).abs() < 1e-6);
            assert!((fast.angles[i] - start.angles[i] - 0.5).abs() < 1e-6);
        }
        for i in [0, 2, 4, 5, 6, 7, 8] {
            let mut turn = start;
            turn.angles[i] += 0.5;
            assert_eq!(start.reach_travel(turn, 0.0), start.reach_travel(turn, 1.0));
        }
    }

    #[test]
    fn opposing_plane_and_axial_changes_add_at_high_elevation() {
        let start = state(0.75, 2.4, 0.35, 1.0);
        let mut target = state(0.97, 2.4, 0.13, 1.0);
        let budget = crate::upper_limb_solver::MAX_STEP_RADIANS;
        assert!(start.travel_to(target) > budget);
        target.limit_step(start, budget);
        for side in [ArmSide::Left, ArmSide::Right] {
            let binding = chain(side);
            let rotation = |q: ArmJoints| q.shoulder_frame(&binding).unwrap().0;
            let turn = rotation(start).angle_between(rotation(target));
            assert!(turn > budget && turn * ArmJoints::REACH_SCALE <= budget + 1e-6);
        }
    }

    #[test]
    fn a_plane_change_at_arm_down_keeps_the_elbow_and_wrist_budgets() {
        let start = state(0.0, 0.02, -0.15, 0.5);
        let mut end = state(1.1, 0.38, 0.08, 0.84);
        end.angles[5] = 0.2;
        let budget = crate::upper_limb_solver::MAX_STEP_RADIANS;
        assert!(start.travel_to(end) > budget);
        end.limit_step(start, budget);
        assert!(end.valid() && start.travel_to(end) <= budget + 1.0e-6);
        assert!(end.angles[0] > 0.3);
        assert_eq!(end.angles[3], 0.84);
        assert_eq!(end.angles[5], 0.2);
    }

    #[test]
    fn arm_motion_has_the_same_physical_pose_with_arbitrary_vrm1_rest_axes() {
        for side in [ArmSide::Left, ArmSide::Right] {
            let mut normalized = chain(side);
            let mut authored = normalized;
            for rest in [
                normalized.rest.shoulder.as_mut().unwrap(),
                &mut normalized.rest.upper_arm,
                &mut normalized.rest.elbow,
                &mut normalized.rest.wrist,
            ] {
                rest.global_rotation = Quat::IDENTITY;
                rest.local_rotation = Quat::IDENTITY;
            }
            for (i, rest) in [
                authored.rest.shoulder.as_mut().unwrap(),
                &mut authored.rest.upper_arm,
                &mut authored.rest.elbow,
                &mut authored.rest.wrist,
            ]
            .into_iter()
            .enumerate()
            {
                rest.global_rotation = Quat::from_euler(EulerRot::XYZ, 0.3 + i as f32, -0.5, 0.7);
                rest.local_rotation = Quat::from_rotation_y(0.6 - i as f32);
            }
            for step in 0..120 {
                let t = step as f32 / 119.0;
                let mut joints = state(0.7 + 0.5 * t.sin(), 0.5 + 1.1 * t, -0.4 * t.sin(), 0.2 + t);
                joints.angles[4] = 0.7 * t.sin();
                joints.angles[5] = 0.3 * t.sin();
                joints.angles[6] = 0.15 * t.cos();
                let a = joints.forward(&normalized).unwrap();
                let b = joints.forward(&authored).unwrap();
                for (a, b) in [
                    (a.shoulder, b.shoulder),
                    (a.elbow, b.elbow),
                    (a.wrist, b.wrist),
                ] {
                    assert!(a.distance(b) < 2.0e-6);
                }
                let PalmBasis {
                    normal: an,
                    forward: af,
                } = a.palm.unwrap();
                let PalmBasis {
                    normal: bn,
                    forward: bf,
                } = b.palm.unwrap();
                assert!(an.distance(bn) < 2.0e-6);
                assert!(af.distance(bf) < 2.0e-6);
                for (bone, motion) in a.motion.into_iter().flatten() {
                    let other = b.motion_for(bone).unwrap();
                    assert!(motion.translation.distance(other.translation) < 2.0e-6);
                    assert!(motion.rotation.dot(other.rotation).abs() > 1.0 - 2.0 * f32::EPSILON);
                }
            }
        }
    }

    #[test]
    fn candidate_matches_local_hierarchy_with_oblique_elbow_and_moving_shoulder() {
        for side in [ArmSide::Left, ArmSide::Right] {
            let chain = chain(side);
            let mut joints = state(1.2, 1.5, -0.4, 1.1);
            joints.angles[4] = 0.7;
            joints.angles[5] = 0.3;
            joints.angles[6] = 0.15;
            let pose = joints.forward(&chain).unwrap();
            let rs = chain.rest.shoulder.unwrap();
            let gs = rs.global_rotation
                * pose.resolved.shoulder.unwrap().delta
                * rs.global_rotation.inverse();
            let ru = chain.rest.upper_arm;
            let gu = gs
                * ru.global_rotation
                * pose.resolved.upper_arm_delta
                * ru.global_rotation.inverse();
            let re = chain.rest.elbow;
            let gl = gu
                * re.global_rotation
                * pose.resolved.lower_arm_delta
                * re.global_rotation.inverse();
            let shoulder = rs.position + gs * (ru.position - rs.position);
            let elbow = shoulder + gu * (re.position - ru.position);
            let wrist = elbow + gl * (chain.rest.wrist.position - re.position);
            assert!(shoulder.distance(pose.shoulder) < 2.0e-6);
            assert!(elbow.distance(pose.elbow) < 2.0e-6);
            assert!(wrist.distance(pose.wrist) < 2.0e-6);
            assert!((elbow.distance(wrist) - chain.rest.forearm_length).abs() < 2.0e-6);
        }
    }

    #[test]
    fn reflection_preserves_centres_and_axial_palm_semantics() {
        let left = chain(ArmSide::Left);
        let right = chain(ArmSide::Right);
        let mut l = state(1.2, 1.5, -0.4, 1.1);
        l.angles[4] = 0.7;
        l.angles[5] = 0.3;
        l.angles[6] = 0.15;
        let mut r = l;
        r.angles[4] *= -1.0;
        r.angles[5] *= -1.0;
        let l = l.forward(&left).unwrap();
        let r = r.forward(&right).unwrap();
        let reflect = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
        for (a, b) in [
            (l.shoulder, r.shoulder),
            (l.elbow, r.elbow),
            (l.wrist, r.wrist),
        ] {
            assert!(reflect(a).distance(b) < 2.0e-6);
        }
        let PalmBasis {
            normal: ln,
            forward: lf,
        } = l.palm.unwrap();
        let PalmBasis {
            normal: rn,
            forward: rf,
        } = r.palm.unwrap();
        assert!((-reflect(ln)).distance(rn) < 2.0e-6);
        assert!(reflect(lf).distance(rf) < 2.0e-6);
    }

    #[test]
    fn fixed_plane_fk_is_defined_at_both_poles() {
        let chain = chain(ArmSide::Left);
        for e in [
            0.0,
            1.0e-7,
            std::f32::consts::PI - 1.0e-7,
            std::f32::consts::PI,
        ] {
            let pose = state(1.2, e, -0.4, 0.7).forward(&chain).unwrap();
            assert!(pose.wrist.is_finite());
        }
    }
    #[test]
    fn radius_offset_roundtrips_and_wrist_hinges_do_not_move_the_wrist() {
        for side in [ArmSide::Left, ArmSide::Right] {
            let chain = chain(side);
            let input = ArmIkInput::from_chain(
                &chain,
                ArmIkTarget {
                    wrist: chain.rest.wrist.position,
                    elbow_pole: chain.rest.elbow.position,
                },
            );
            let upper = crate::shoulder::from_coordinates(
                &chain,
                crate::shoulder::ShoulderCoordinates {
                    plane: Some(0.8),
                    elevation: 0.9,
                    axial: -0.4,
                },
            )
            .unwrap();
            for flexion in [0.0, 0.8, 2.0] {
                for roll in [-1.5, -0.5, 0.0, 0.5, 1.5] {
                    let pose =
                        crate::skeleton::from_joints(input.skeleton_rest(), upper, flexion, roll)
                            .unwrap();
                    let inverse = crate::skeleton::joint_coordinates(input.skeleton_rest(), pose)
                        .unwrap_or_else(|| panic!("side={side:?} flexion={flexion} roll={roll}"));
                    assert!((inverse.x - flexion).abs() < 64.0 * f32::EPSILON);
                    assert!((inverse.y - roll).abs() < 64.0 * f32::EPSILON);
                }
            }
            let base = state(0.8, 0.9, -0.4, 0.8);
            let initial = base.forward(&chain).unwrap();
            for (flexion, deviation) in [(0.4, 0.0), (0.0, 0.2), (-0.4, -0.1)] {
                let mut moved = base;
                moved.angles[5] = flexion;
                moved.angles[6] = deviation;
                let pose = moved.forward(&chain).unwrap();
                assert_eq!(pose.wrist, initial.wrist);
                assert_eq!(pose.elbow, initial.elbow);
                assert!(
                    pose.palm
                        .unwrap()
                        .normal
                        .distance(initial.palm.unwrap().normal)
                        + pose
                            .palm
                            .unwrap()
                            .forward
                            .distance(initial.palm.unwrap().forward)
                        > 0.01
                );
            }
        }
    }
}
