//! One producer of bilateral joint paths for the existing arm compositor.
//! Fixed skeletal FK, joint limits and torso/arm contacts are hard constraints.
//! The configured initial pose is solved inside that domain before live targets.

use crate::{
    arm::ArmIkInput,
    arm_pipeline::{ArmPoseSourceKind, ArmSourceSelection, DynamicArmTargets, TrackedArmControl},
    binding::AvatarBinding,
    collision::AvatarCollision,
    upper_limb::ArmJoints,
    upper_limb_body::{BodyCurve, BodyPose, BodyRig},
    upper_limb_path::JointPath,
    upper_limb_solver::{ArmGoal, Problem, SolveStatus},
};
use bevy::prelude::*;
use bevy_vrm1::prelude::RestGlobalTransform;
use vtuber_core::arm_tracking::{ArmPositionSource, HandFingerPose};
use vtuber_tracking::arm_tracking::ArmForecast;

const SOLVE_INTERVAL_SECONDS: f32 = 1.0 / 30.0;
const RENDER_INTERVAL_SECONDS: f32 = 1.0 / 60.0;

// A live camera can steer at each display tick. Without new evidence
// keep integrating the admitted segment, not another camera observation.
fn solve_due(fresh: bool, camera: bool, elapsed: f32) -> bool {
    fresh
        || elapsed
            >= if camera {
                RENDER_INTERVAL_SECONDS * 0.75
            } else {
                SOLVE_INTERVAL_SECONDS
            }
}

/// Sample the displayed joints at camera boundaries, before redirecting
/// the path. The observation is a correction, never a new skeletal pose.
#[derive(Clone, Copy, Default)]
struct ArmMotion {
    sample: Option<ArmJoints>,
    display_step: [f32; 9],
    displayed: Option<[Vec2; 2]>,
    forecast: Option<ArmForecast>,
    elapsed: f32,
    coast: Option<ArmJoints>,
    misses: u8,
    rejoining: bool,
    weight: f32,
}

impl ArmMotion {
    /// Only poses admitted for display contribute to the next association.
    /// The rays are shoulder-relative, so torso translation cannot swap hands.
    fn remember(&mut self, current: [Vec2; 2], dt: f32) {
        let [elbow, wrist] = current;
        let [old_elbow, old_wrist] = self.displayed.replace(current).unwrap_or(current);
        let horizon = if dt > 0.0 && dt <= SOLVE_INTERVAL_SECONDS && self.misses < 2 {
            RENDER_INTERVAL_SECONDS / dt
        } else {
            0.0
        };
        let predict = |p: Vec2, last: Vec2, limit| {
            (p + ((p - last) * horizon).clamp_length_max(limit)).to_array()
        };
        self.forecast = Some(ArmForecast {
            elbow: predict(elbow, old_elbow, 0.09),
            wrist: predict(wrist, old_wrist, 0.16),
        });
    }

    /// Keep the correction active while the first returning image is held.
    fn update(
        &mut self,
        current: Option<ArmJoints>,
        weight: f32,
        observed: bool,
        fresh: bool,
        dt: f32,
    ) -> bool {
        let Some(now) = current.filter(|_| weight > 0.0) else {
            *self = Self::default();
            return false;
        };
        self.elapsed += dt;
        if observed {
            if fresh || self.coast.is_some() {
                self.sample = Some(now);
                self.elapsed = 0.0;
            }
            self.weight = weight;
            self.misses = 0;
            self.rejoining = self.coast.take().is_some() || (self.rejoining && !fresh);
            return self.rejoining;
        }
        self.rejoining = false;
        // One forecast per missing image, including a stalled pose worker.
        // A render refresh or a hand-only replacement cannot add another step.
        // After the second coast the hinge stops. Still anchor every
        // fresh image at the displayed pose: the elbow may have carried
        // the hand since then, even if it too has now disappeared.
        if self.coast.is_some()
            && !fresh
            && (self.misses >= 3 || self.elapsed < SOLVE_INTERVAL_SECONDS)
        {
            return false;
        }
        let mut target = now;
        if let Some(previous) = self.sample
            && self.misses < 2
            && weight >= self.weight
            && self.elapsed > 0.0
            && self.elapsed < 2.0 * SOLVE_INTERVAL_SECONDS
        {
            let gain = if self.misses == 0 { 1.0 } else { 0.5 };
            let scale = gain * SOLVE_INTERVAL_SECONDS / self.elapsed.max(RENDER_INTERVAL_SECONDS);
            target = now.extrapolate(previous, scale);
        }
        self.sample = Some(now);
        self.elapsed = 0.0;
        self.misses = self.misses.saturating_add(1).min(3);
        self.coast = Some(target);
        false
    }

    /// With no elbow to correct a turn, keep unit gain near rest and
    /// soften the forecast above 8% of arm length per camera interval.
    fn free_reach(&self, chain: &crate::arm::ArmChainBinding, mut target: ArmJoints) -> ArmJoints {
        let Some(start) = self.sample.filter(|s| *s != target) else {
            return target;
        };
        let project = ArmJoints::wrist_projection(chain);
        let Some((from, to)) = project(start).zip(project(target)) else {
            return start;
        };
        let radius = 0.08 * chain.rest.total_arm_length;
        let fraction = radius / (radius * radius + from.distance_squared(to)).sqrt();
        for (angle, initial) in target.angles.iter_mut().zip(start.angles).take(4) {
            *angle = initial + fraction * (*angle - initial);
        }
        target
    }

    /// The observed upper arm carries the last measured forearm, usually
    /// ahead of the displayed joints. Only spend the unfulfilled part of
    /// the predicted motion. Never add a second full shoulder displacement.
    fn correct_from_elbow(
        &self,
        goal: &mut ArmGoal,
        chain: &crate::arm::ArmChainBinding,
        target: ArmJoints,
    ) {
        let origin = goal.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let Some(elbow) = goal.elbow.map(|p| p - origin) else {
            return;
        };
        let Some([start, end]) = self.elbow_forecast(elbow, chain, target) else {
            return;
        };
        let step = end - start;
        let gap = end - (goal.wrist - origin);
        let reach = chain.rest.total_arm_length;
        let noise2 = (ArmGoal::NOISE_RADIUS * reach).powi(2);
        let fraction = (gap.dot(step) / (step.length_squared() + noise2)).clamp(0.0, 1.0);
        if fraction == 0.0 {
            return;
        }
        // A large discrepancy can be a different hand: trust the
        // transported measurement over a divergent extrapolation.
        let radius2 = (0.20 * reach).powi(2);
        let correction = step * (fraction * radius2 / (radius2 + gap.length_squared()));
        let ray = goal.wrist - origin + correction;
        goal.wrist = origin
            + goal
                .view_axis
                .map_or(ray, |axis| ArmGoal::wrist_ray(ray, axis, reach));
        let lower = goal.wrist - origin - elbow;
        goal.bend = lower
            .try_normalize()
            .map(|v| elbow.angle_between(v))
            .filter(|angle| *angle <= crate::arm::ELBOW_FLEXION_LIMIT_RAD);
    }

    /// Express the old pose and the extrapolated pose in the same
    /// shoulder frame. Replace their swing by the observed upper arm.
    fn elbow_forecast(
        &self,
        elbow: Vec3,
        chain: &crate::arm::ArmChainBinding,
        target: ArmJoints,
    ) -> Option<[Vec3; 2]> {
        let project = ArmJoints::arm_projection(chain);
        let anchor = self.sample?;
        let current = project(anchor)?;
        let measured = elbow.try_normalize()?;
        let carry = |[upper, wrist]: [Vec3; 2]| {
            let turn = Quat::from_rotation_arc(upper.try_normalize()?, measured);
            Some(turn * (wrist - upper))
        };
        let held = carry(current)?;
        let [start, wrist] = current;
        let upper = measured * chain.rest.upper_arm_length;
        let mut lower = held;
        if target != anchor
            && let Some(prediction) = project(target)
            && let Some(predicted) = carry(prediction)
        {
            // Compare both forearms in the same shoulder frame. Fade
            // independent motion inside the noise band. A reversal of
            // the observed elbow brakes even a fast old hinge velocity.
            let [next, _] = prediction;
            let noise2 = (ArmGoal::NOISE_RADIUS * chain.rest.total_arm_length).powi(2);
            let motion = (predicted.distance_squared(held) / noise2).min(1.0);
            let brake = (1.0 + (next - start).dot(upper - start) / noise2).clamp(0.0, 1.0);
            if let Some(direction) = held.lerp(predicted, motion * brake).try_normalize() {
                lower = direction * held.length();
            }
        }
        Some([wrist, upper + lower])
    }
}

#[derive(Resource, Default)]
#[doc(hidden)]
pub struct UpperLimbState {
    generation: Option<crate::lifecycle::AvatarGeneration>,
    path: JointPath,
    displayed_path_seq: Option<vtuber_core::FrameSeq>,
    status: Option<SolveStatus>,
    solved_goals: Option<[Option<ArmGoal>; 2]>,
    refine: bool,
    solved_body: Option<BodyPose>,
    pending: Option<PendingSolve>,
    power: vtuber_platform::PowerState,
    queued: Option<PreparedStep>,
    geometry: Option<std::sync::Arc<crate::collision::CollisionGeometry>>,
    source_seq: Option<vtuber_core::FrameSeq>,
    neutral: Option<NeutralSolution>,
    recovery_seed: Option<[Option<ArmJoints>; 2]>,
    solve_elapsed: f32,
    reach_priority: [f32; 2],
    previous_anchor: [Option<ArmJoints>; 2],
    motion: [ArmMotion; 2],
    motion_seq: Option<vtuber_core::FrameSeq>,
    mirrored: bool,
    body_rig: Option<std::sync::Arc<BodyRig>>,
    neutral_body: Option<BodyPose>,
    neutral_motions:
        std::sync::Arc<std::collections::HashMap<Entity, crate::collision::BoneMotion>>,
    producer_body: Option<BodyPose>,
}

impl UpperLimbState {
    /// Camera-space predictions in anatomical order, before presentation mirroring.
    pub fn arm_forecast(&self, generation: crate::AvatarGeneration) -> Option<[ArmForecast; 2]> {
        if self.generation != Some(generation)
            || !matches!(self.status, Some(SolveStatus::Feasible { .. }))
        {
            return None;
        }
        let [left, right] = &self.motion;
        let mut pair = [left.forecast?, right.forecast?];
        if self.mirrored {
            pair.reverse();
            for arm in &mut pair {
                let [x, _] = &mut arm.elbow;
                *x = -*x;
                let [x, _] = &mut arm.wrist;
                *x = -*x;
            }
        }
        Some(pair)
    }

    /// Observation that produced the interpolated path last written to the compositor.
    pub fn displayed_path_seq(&self) -> Option<vtuber_core::FrameSeq> {
        self.displayed_path_seq
    }

    pub(crate) fn owns_bone(&self, bone: Entity) -> bool {
        self.body_rig.as_ref().is_some_and(|rig| rig.contains(bone))
    }
}

#[derive(Clone)]
struct NeutralSolution {
    goals: [Option<ArmGoal>; 2],
    pose: [Option<ArmJoints>; 2],
    status: SolveStatus,
}

struct PreparedStep {
    anchor: [Option<ArmJoints>; 2],
    anchor_body: Option<BodyPose>,
    path: JointPath,
    status: SolveStatus,
    refine: bool,
    source_seq: Option<vtuber_core::FrameSeq>,
    neutral: Option<NeutralSolution>,
    recovery_seed: Option<[Option<ArmJoints>; 2]>,
}

struct PendingSolve {
    task: bevy::tasks::Task<PreparedStep>,
    obsolete: std::sync::Arc<std::sync::atomic::AtomicBool>,
    source_seq: Option<vtuber_core::FrameSeq>,
}

impl Drop for PendingSolve {
    fn drop(&mut self) {
        self.obsolete
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

// Poll once on the frame thread. The first yield transfers the very same
// computation, including its incumbent and derivatives, to the worker.
fn local_step_this_tick<T>(
    task: impl Future<Output = T>,
    camera_wrist: bool,
    path_busy: bool,
    remaining: f32,
) -> Option<T> {
    if !camera_wrist || path_busy || remaining <= 0.0 {
        return None;
    }
    use bevy::tasks::futures_lite::future;
    future::block_on(future::poll_once(task))
}

/// Join the preceding solve before advancing a fixed-observation replay tick.
pub fn finish_replay_solve(mut state: ResMut<UpperLimbState>) {
    if let Some(mut pending) = state.pending.take() {
        state.queued = Some(bevy::tasks::futures_lite::future::block_on(
            &mut pending.task,
        ));
    }
}

/// Restore the upstream body result before animation/base detection. The
/// admitted path is a display result, never a new additive animation base.
pub(crate) fn restore_body_inputs(
    state: Res<UpperLimbState>,
    mut transforms: Query<&mut Transform>,
) {
    if let Some(body) = &state.producer_body {
        for (bone, local) in body.locals() {
            if let Ok(mut current) = transforms.get_mut(bone) {
                *current = local;
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy system parameters join current avatar geometry, control sources and the sole arm target writer"
)]
/// Produces the only admitted bilateral arm path for the compositor.
pub fn update_upper_limb_targets(
    mut commands: Commands,
    mut profile_changes: MessageReader<crate::arm_pose::ArmPoseProfileChange>,
    lifecycle: Res<crate::lifecycle::AvatarLifecycle>,
    selection: Res<ArmSourceSelection>,
    tracked: Res<TrackedArmControl>,
    control: Res<crate::unload::ActiveControlFrame>,
    mirror: Option<Res<crate::mirror::AvatarMotionMirror>>,
    overrides: Option<Res<crate::arm_pose::ArmPoseOverrideStore>>,
    time: Res<Time>,
    mut roots: Query<(
        Entity,
        &AvatarBinding,
        &crate::load::AvatarAssetId,
        &crate::arm_motion_geometry::ArmMotionGeometry,
        &crate::body_scale::BodyScaleMeters,
        &crate::direct_position::BodyTrackingPositionInput,
        &AvatarCollision,
        &mut DynamicArmTargets,
    )>,
    mut transform_queries: ParamSet<(
        Query<(&Transform, &GlobalTransform, Option<&RestGlobalTransform>)>,
        Query<(&mut Transform, &mut GlobalTransform)>,
    )>,
    rests: Query<&bevy_vrm1::prelude::RestTransform>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    mut state: ResMut<UpperLimbState>,
) {
    let Ok((root, binding, model_id, motion, scale, position, collision, mut targets)) =
        roots.single_mut()
    else {
        return;
    };
    if lifecycle.state() != crate::lifecycle::AvatarLifecycleState::Ready {
        return;
    }
    if state.generation != Some(binding.generation) {
        *state = UpperLimbState {
            generation: Some(binding.generation),
            ..Default::default()
        };
    }
    let power = vtuber_platform::power_state();
    if state.power != power {
        state.power = power;
        state.pending = None;
        state.queued = None;
        state.solved_goals = None;
        state.motion = Default::default();
        state.previous_anchor = [None; 2];
    }
    if power.sleeping {
        return;
    }
    state.solve_elapsed += time.delta_secs();
    for change in profile_changes.read().filter(|c| &c.model_id == model_id) {
        state.solved_goals = None;
        state.motion = Default::default();
        state.previous_anchor = [None; 2];
        state.path.transition_seconds = Some(if change.return_to_default {
            crate::arm_pose::DEFAULT_ARM_RETURN_SECONDS
        } else {
            crate::arm_pose::DEFAULT_ARM_TRANSITION_SECONDS
        });
    }
    let transforms = transform_queries.p0();
    let ArmGoals {
        neutral,
        neutral_goals,
        mut goals,
        tracking_to_rest,
        mirrored,
        position_source,
        fingers,
        source_seq,
    } = observation_arm_goals(
        binding,
        model_id,
        motion,
        scale,
        position,
        &selection,
        &tracked,
        &control,
        mirror.as_deref(),
        overrides.as_deref(),
        &transforms,
    );
    let chains = [binding.left_arm.as_ref(), binding.right_arm.as_ref()];
    let geometry = match &collision.0 {
        Ok(g) => g,
        Err(error) => {
            report(
                &mut commands,
                root,
                &mut state,
                SolveStatus::InvalidGeometry(*error),
            );
            return;
        }
    };
    if state
        .geometry
        .as_ref()
        .is_some_and(|previous| !std::sync::Arc::ptr_eq(previous, geometry))
    {
        *state = UpperLimbState {
            generation: Some(binding.generation),
            ..Default::default()
        };
        *targets = DynamicArmTargets::default();
        commands.entity(root).insert(Visibility::Hidden);
    }
    state.geometry = Some(std::sync::Arc::clone(geometry));
    let body_pose = (|| -> Result<Option<BodyPose>, crate::collision::CollisionError> {
        if geometry.capsules.is_empty() {
            return Ok(None);
        }
        if state.body_rig.is_none() {
            let controlled: std::collections::HashSet<_> = chains
                .into_iter()
                .zip(neutral)
                .filter_map(|(c, s)| c.zip(s).and_then(|(c, s)| s.forward(c)))
                .flat_map(|a| a.motion.into_iter().flatten().map(|(id, _)| id))
                .collect();
            let chest = binding
                .upper_chest
                .or(binding.chest)
                .or(binding.spine)
                .ok_or(crate::collision::CollisionError::MissingBone)?;
            let rig = BodyRig::bind(
                root,
                chest,
                geometry.bones().filter(|b| !controlled.contains(b)),
                |bone| {
                    let (local, global, rest) = transforms.get(bone).ok()?;
                    Some((
                        *local,
                        rest.map_or(*global, |r| r.0).affine(),
                        parents.get(bone).ok().map(ChildOf::parent),
                    ))
                },
            )?;
            // The default is admitted against the imported rest body before
            // any live torso pose can influence its contact solution.
            let neutral_body = rig.capture(|b| rests.get(b).ok().map(|r| **r))?;
            state.neutral_motions = std::sync::Arc::new(neutral_body.motions()?);
            state.neutral_body = Some(neutral_body);
            state.body_rig = Some(rig);
        }
        state
            .body_rig
            .as_ref()
            .map(|rig| rig.capture(|b| transforms.get(b).ok().map(|(t, _, _)| *t)))
            .transpose()
    })();
    let body_pose = match body_pose {
        Ok(pose) => pose,
        Err(e) => {
            report(
                &mut commands,
                root,
                &mut state,
                SolveStatus::InvalidGeometry(e),
            );
            return;
        }
    };
    state.producer_body = body_pose.clone();
    let body = match body_pose.as_ref().map(BodyPose::motions).transpose() {
        Ok(body) => std::sync::Arc::new(body.unwrap_or_default()),
        Err(e) => {
            report(
                &mut commands,
                root,
                &mut state,
                SolveStatus::InvalidGeometry(e),
            );
            return;
        }
    };
    let extent = chains
        .into_iter()
        .flatten()
        .map(|c| c.rest.total_arm_length)
        .fold(0.0_f32, f32::max);
    if mirrored != state.mirrored {
        state.mirrored = mirrored;
        state.motion = Default::default();
        state.previous_anchor = [None; 2];
    }
    let fresh = state.motion_seq != source_seq;
    state.motion_seq = source_seq;
    let current = state.path.current;
    let mut coast = [None; 2];
    let mut changed = false;
    let UpperLimbState {
        motion,
        previous_anchor,
        ..
    } = &mut *state;
    for (side, ((motion, prior), slot)) in motion
        .iter_mut()
        .zip(previous_anchor)
        .zip(&mut coast)
        .enumerate()
    {
        let Some((goal, chain)) = goals
            .get_mut(side)
            .and_then(Option::as_mut)
            .zip(chains.get(side).copied().flatten())
        else {
            continue;
        };
        let source = position_source.get(side).copied().unwrap_or_default();
        let previous = motion.coast;
        let weight = if goal.view_axis.is_some() {
            goal.weight.wrist
        } else {
            0.0
        };
        let recovered = motion.update(
            current.get(side).copied().flatten(),
            weight,
            source == ArmPositionSource::Wrist,
            fresh,
            time.delta_secs(),
        );
        changed |= previous != motion.coast;
        if let Some(target) = motion.coast {
            if source == ArmPositionSource::ElbowOnly {
                motion.correct_from_elbow(goal, chain, target);
            } else if weight >= motion.weight {
                *slot = Some(motion.free_reach(chain, target));
            } else if let Some([elbow, wrist]) = ArmJoints::arm_projection(chain)(target) {
                // Fade from the same shoulder-relative pose as the camera
                // residuals. Reapplying the absolute clavicle offset each
                // frame makes a hidden arm climb even at zero velocity.
                let origin = goal.shoulder.unwrap_or(chain.rest.upper_arm.position);
                goal.wrist = origin + wrist;
                goal.elbow = Some(origin + elbow);
                goal.elbow_plane = None;
                goal.bend = None;
            }
        }
        if recovered {
            *prior = None;
        }
        if (recovered || (fresh && source == ArmPositionSource::ElbowOnly))
            && let Some(joints) = current.get(side).copied().flatten()
        {
            goal.previous = goal.recovery_motion(chain, joints);
        }
    }
    if changed {
        state.refine = true;
    }
    let problem = Problem {
        chains,
        goals,
        geometry,
        body: &body,
        body_curve: None,
        tolerance: 64.0 * f32::EPSILON * extent,
    };
    use bevy::tasks::AsyncComputeTaskPool;
    let body_changed = match (&state.solved_body, &body_pose) {
        (Some(previous), Some(current)) => !previous.same(current),
        (None, None) => false,
        _ => true,
    };
    let camera_wrist = goals.iter().flatten().any(|goal| goal.view_axis.is_some());
    // Reserve the first display slot for the admitted neutral pose, even
    // when both the startup solve and the first camera step finish quickly.
    let initializing = state.neutral.is_none();
    let (mut status, frame_seconds) = accept_completed_step(
        &mut state,
        &problem,
        goals,
        body_changed,
        source_seq,
        time.delta_secs(),
    );
    if state.pending.is_none()
        && state.queued.is_none()
        && (state.solved_goals != Some(goals) || body_changed || state.refine)
        && (!camera_wrist
            || (!state.path.busy()
                && (state.source_seq != source_seq
                    || frame_seconds >= 0.5 * RENDER_INTERVAL_SECONDS)))
        && solve_due(
            state.solved_goals.is_none() || state.source_seq != source_seq,
            camera_wrist,
            state.solve_elapsed,
        )
    {
        let path = state.path.after_current_segment();
        let anchor = path.current;
        let body_curve = body_pose.clone().map(|to| BodyCurve {
            from: path.body.clone().unwrap_or_else(|| to.clone()),
            to,
        });
        // Constraint restoration may need more than one work batch. Resume
        // its candidate without publishing it as a display pose.
        // Each observation redirects the displayed joint path's continuation.
        let mut seed = state.recovery_seed.unwrap_or(anchor);
        for (seed, goal) in seed.iter_mut().zip(neutral) {
            if let Some(goal) = goal {
                if let Some(current) = seed {
                    current.rest_curl = goal.rest_curl;
                } else {
                    *seed = Some(goal);
                }
            }
        }
        let geometry = std::sync::Arc::clone(geometry);
        let snapshot = std::sync::Arc::clone(&body);
        let neutral_snapshot = std::sync::Arc::clone(&state.neutral_motions);
        let neutral_body_pose = state.neutral_body.clone();
        let chains = [binding.left_arm, binding.right_arm];
        // Publish a feasible local step promptly. Extra capacity completes
        // contact restoration when that first iteration cannot yet be shown.
        let pool = AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        // A 30 Hz camera naturally repeats a sample on alternating render
        // ticks. That is not a stopped target: batching four task steps there
        // creates a large jump in the next two-frame display interval.
        let unchanged = state.solved_goals == Some(goals) && !body_changed && !changed;
        let cached_status = (unchanged && state.source_seq == source_seq)
            .then_some(status)
            .filter(|s| {
                matches!(
                    s,
                    SolveStatus::Feasible {
                        converged: true,
                        ..
                    }
                )
            });
        let cached_neutral = state.neutral.clone().filter(|n| n.goals == neutral_goals);
        let obsolete = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let search_obsolete = std::sync::Arc::clone(&obsolete);
        let mut goals_for_step = goals;
        if state.source_seq != source_seq
            && state.solve_elapsed < 2.0 * SOLVE_INTERVAL_SECONDS
            && state.recovery_seed.is_none()
            && let Some(last) = state.solved_goals
        {
            for ((((goal, chain), joints), last), motion) in goals_for_step
                .iter_mut()
                .zip(&chains)
                .zip(anchor.into_iter().zip(state.previous_anchor))
                .zip(&last)
                .zip(&state.motion)
            {
                if let (Some(goal), Some(chain), (Some(now), Some(prior)), Some(last)) =
                    (goal, chain, joints, last)
                    && goal.previous.is_none()
                    && goal.view_axis.is_some()
                    && last.view_axis.is_some()
                    && motion.coast.is_none()
                {
                    goal.previous = Some(goal.camera_motion(chain, prior, last));
                    if let Some(wrist) = goal.predicted_wrist(chain, now, prior, last) {
                        goal.wrist = wrist;
                    }
                }
            }
        }
        for (((goal, chain), coast), priority) in goals_for_step
            .iter()
            .zip(&chains)
            .zip(coast)
            .zip(&mut state.reach_priority)
        {
            *priority = match (goal, chain, coast) {
                (Some(goal), Some(chain), None) => goal.reach_priority(chain),
                _ => 0.0,
            };
        }
        state.solve_elapsed = 0.0;
        let busy = initializing || state.path.busy() || cached_neutral.is_none();
        let mut task = Box::pin(prepare_step(SolveInput {
            chains,
            goals: goals_for_step,
            display_step: state.motion.map(|motion| motion.display_step),
            coast,
            neutral_goals,
            geometry,
            snapshot,
            neutral_snapshot,
            neutral_body_pose,
            body_curve,
            path,
            seed,
            cached_status,
            cached_neutral,
            search_obsolete,
            extent,
            source_seq,
        }));
        state.solved_goals = Some(goals);
        state.solved_body = body_pose;
        if let Some(prepared) =
            local_step_this_tick(task.as_mut(), camera_wrist, busy, frame_seconds)
        {
            state.queued = Some(prepared);
            status = adopt_path(&mut state, status);
        } else {
            state.pending = Some(PendingSolve {
                obsolete,
                source_seq,
                task: pool.spawn(task),
            });
        }
    }
    status = apply_arm_targets(
        &mut commands,
        root,
        binding.generation,
        fingers,
        &problem,
        &mut state,
        &mut targets,
        status,
        frame_seconds,
        tracking_to_rest.inverse(),
        time.delta_secs(),
    );
    // Measure what actually reached the screen, including a redirected
    // half segment. Express that velocity in radians per solver interval.
    if time.delta_secs() > 0.0 {
        let scale = SOLVE_INTERVAL_SECONDS / time.delta_secs();
        let displayed = state.path.current;
        for ((motion, old), new) in state.motion.iter_mut().zip(current).zip(displayed) {
            if let (Some(before), Some(after)) = (old, new) {
                let deltas = motion.display_step.iter_mut().zip(before.angles);
                for ((step, a), b) in deltas.zip(after.angles) {
                    *step = (b - a) * scale;
                }
            }
        }
    }
    if let Some(body) = &state.path.body {
        let mut transforms = transform_queries.p1();
        for (bone, local) in body.locals() {
            if let Ok((mut current, _)) = transforms.get_mut(bone) {
                *current = local;
            }
        }
        if let Some(global) = crate::skeleton::refresh_global(root, &mut transforms, &parents, None)
        {
            crate::skeleton::refresh_subtree(root, global, &mut transforms, &children);
        }
    }
    report(&mut commands, root, &mut state, status);
}

struct ArmGoals {
    tracking_to_rest: Quat,
    neutral: [Option<ArmJoints>; 2],
    neutral_goals: [Option<ArmGoal>; 2],
    goals: [Option<ArmGoal>; 2],
    mirrored: bool,
    position_source: [ArmPositionSource; 2],
    fingers: [Option<(HandFingerPose, f32)>; 2],
    source_seq: Option<vtuber_core::FrameSeq>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "converts the current ECS control sources into bilateral solver goals"
)]
fn observation_arm_goals(
    binding: &AvatarBinding,
    model_id: &crate::load::AvatarAssetId,
    motion: &crate::arm_motion_geometry::ArmMotionGeometry,
    scale: &crate::body_scale::BodyScaleMeters,
    position: &crate::direct_position::BodyTrackingPositionInput,
    selection: &ArmSourceSelection,
    tracked: &TrackedArmControl,
    control: &crate::unload::ActiveControlFrame,
    mirror: Option<&crate::mirror::AvatarMotionMirror>,
    overrides: Option<&crate::arm_pose::ArmPoseOverrideStore>,
    transforms: &Query<(&Transform, &GlobalTransform, Option<&RestGlobalTransform>)>,
) -> ArmGoals {
    let frame = tracked
        .frame
        .filter(|_| tracked.generation == Some(binding.generation));
    let mirrored = mirror.is_none_or(|m| m.is_enabled());
    let thorax = frame
        .and_then(|f| f.thorax)
        .map(|t| if mirrored { t.mirrored() } else { t });
    let pose_profile = overrides
        .and_then(|s| s.profile_for(model_id))
        .unwrap_or_default();
    let dynamic_profile = overrides
        .and_then(|s| s.dynamic_profile_for(model_id))
        .unwrap_or(selection.profile);
    let control_current = control
        .frame
        .as_ref()
        .filter(|_| control.generation == binding.generation);
    let (observations, weights) = frame
        .map(|f| vtuber_core::mirror::MotionMirror::new(mirrored).arms(f.targets, f.weights))
        .unwrap_or_default();
    let mut position_source = frame.map_or([ArmPositionSource::Missing; 2], |f| f.position_source);
    if mirrored {
        position_source.reverse();
    }
    let torso = binding
        .upper_chest
        .or(binding.chest)
        .or(binding.spine)
        .and_then(|e| {
            transforms
                .get(e)
                .ok()
                .and_then(|(_, g, r)| r.map(|r| (g, r)))
        });
    let (rest_rotation, current_rotation) = torso
        .map(|(g, r)| (r.0.rotation(), g.rotation()))
        .unwrap_or((Quat::IDENTITY, Quat::IDENTITY));
    let tracking_to_rest = crate::tracked_arm::tracking_to_rest_rotation(
        rest_rotation,
        current_rotation,
        tracked.view_to_model,
    );
    let mut neutral = [None, None];
    let mut neutral_goals = [None, None];
    let mut goals = [None, None];
    let mut fingers = [None, None];
    let chains = [binding.left_arm.as_ref(), binding.right_arm.as_ref()];
    let observed = [observations.left, observations.right];
    let weights = [weights.left, weights.right];
    let geometries = [motion.left.as_ref(), motion.right.as_ref()];
    let shoulder_width = binding.left_arm.zip(binding.right_arm).map(|(l, r)| {
        l.rest
            .upper_arm
            .position
            .distance(r.rest.upper_arm.position)
    });
    for (side, ((((slot, goal), chain), geometry), (observed, weight))) in neutral
        .iter_mut()
        .zip(goals.iter_mut())
        .zip(chains)
        .zip(geometries)
        .zip(observed.into_iter().zip(weights))
        .enumerate()
    {
        let Some(chain) = chain else { continue };
        let Some(mut profile_goal) = ArmGoal::resting(chain, pose_profile) else {
            continue;
        };
        let initial = profile_goal.neutral;
        *slot = Some(initial);
        let mut wanted = ArmGoal {
            previous: None,
            wrist: profile_goal.wrist,
            view_axis: None,
            bend: None,
            elbow_plane: None,
            elbow: None,
            palm: None,
            shoulder: None,
            weight: Default::default(),
            shoulder_weight: 0.0,
            neutral: initial,
            neutral_girdle: None,
        };
        let initial_shoulder = initial.forward(chain).map(|c| c.shoulder);
        if let Some((rest, initial_shoulder)) = chain.rest.shoulder.zip(initial_shoulder) {
            let lateral = chain.rest.elbow.position - chain.rest.upper_arm.position;
            if let Some(axis) = lateral.cross(Vec3::Y).try_normalize() {
                let offset = initial_shoulder - rest.position;
                let wanted_centre = rest.position
                    + Quat::from_axis_angle(axis, dynamic_profile.shoulder_elevation_trim_radians)
                        * offset;
                if dynamic_profile.shoulder_elevation_trim_radians != 0.0 {
                    wanted.shoulder = Some(wanted_centre);
                    wanted.shoulder_weight = 1.0;
                }
            }
        }
        if let Some(slot) = neutral_goals.get_mut(side) {
            profile_goal.shoulder = wanted.shoulder;
            profile_goal.shoulder_weight = wanted.shoulder_weight;
            *slot = Some(profile_goal);
        }
        match selection.mode {
            ArmPoseSourceKind::TrackedPose => {
                if let Some(observed) = observed {
                    let target = crate::tracked_arm::tracked_arm_ik_target(
                        chain.rest,
                        observed,
                        tracking_to_rest,
                    );
                    wanted.wrist = target.wrist;
                    wanted.view_axis = (weight.wrist > 0.0).then_some(tracking_to_rest * Vec3::Z);
                    wanted.elbow = Some(target.elbow_pole);
                    if weight.pole > 0.0
                        && weight.wrist > 0.0
                        && let Some(upper) =
                            (target.elbow_pole - chain.rest.upper_arm.position).try_normalize()
                        && let Some(lower) = (target.wrist - target.elbow_pole).try_normalize()
                    {
                        let bend = upper.angle_between(lower);
                        wanted.bend = (bend <= crate::arm::ELBOW_FLEXION_LIMIT_RAD).then_some(bend);
                        // The elbow and wrist are independently timed. A noisy
                        // elbow must not shorten the observed wrist ray. Spend
                        // the remaining reach on the less certain depth.
                        let origin = chain.rest.upper_arm.position;
                        wanted.elbow = Some(origin + upper * chain.rest.upper_arm_length);
                        let axis = tracking_to_rest * Vec3::Z;
                        let ray = target.wrist - origin;
                        let reach = chain.rest.total_arm_length;
                        wanted.wrist = origin + ArmGoal::wrist_ray(ray, axis, reach);
                        // At arm-down the plane is singular. Guide an inward
                        // swing around the front of the torso. In particular,
                        // atan2(-0, negative) would select the posterior limit.
                        let lateral = chain.side.outward_sign() * upper.x;
                        let forward = upper.z.max(0.12 - 0.6 * lateral.max(0.0));
                        let [(min, max), ..] = crate::upper_limb::BOUNDS;
                        let plane = forward.atan2(lateral).clamp(min, max);
                        wanted.elbow_plane = Some((plane, lateral.hypot(forward)));
                    }
                    wanted.palm =
                        observed
                            .palm_normal
                            .zip(observed.palm_forward)
                            .and_then(|(n, f)| {
                                crate::tracked_arm::retarget_palm_frame(
                                    chain,
                                    tracking_to_rest * Vec3::from_array(n),
                                    tracking_to_rest * Vec3::from_array(f),
                                )
                            });
                    // Finger articulation is already smoothed on the render clock.
                    // It moves no collision capsule and needs no arm solve.
                    if let Some(digits) = fingers.get_mut(side) {
                        *digits = observed.fingers.map(|pose| (pose, weight.fingers));
                    }
                    wanted.weight = weight;
                    wanted.weight.fingers = 0.0;
                    if let Some((thorax, width)) = thorax.zip(shoulder_width)
                        && let Some(offset) = thorax.shoulder_offsets.get(side)
                        && let Some(neutral_centre) = initial_shoulder
                    {
                        let centre = wanted.shoulder.unwrap_or(neutral_centre)
                            + Vec3::from_array(*offset) * width;
                        wanted.shoulder = Some(centre);
                        // A visible thorax must not hold an unobserved arm's
                        // shoulder away from its cached resting posture.
                        wanted.shoulder_weight = thorax.weight * weight.pole;
                    }
                    // The tracked offsets use the same origin even when a
                    // manual shoulder trim is the only available correction.
                    if let Some(centre) = wanted.shoulder {
                        wanted.wrist += centre - chain.rest.upper_arm.position;
                        wanted.elbow = wanted
                            .elbow
                            .map(|p| p + centre - chain.rest.upper_arm.position);
                    }
                }
            }
            ArmPoseSourceKind::VirtualHandAnchor => {
                if let Some(motion) = geometry.filter(|_| control_current.is_some()) {
                    let input = crate::arm_pipeline::ArmPipelineInput {
                        chain,
                        motion,
                        pose_profile,
                        dynamic_profile,
                        head_offset: position.tracked_head_target,
                        body_offset: position.tracked_body_target,
                        torso_delta: current_rotation * rest_rotation.inverse(),
                        body_scale_meters: scale.scale_meters,
                    };
                    if let Some(target) = crate::arm_pipeline::virtual_hand_target(&input)
                        && let Some(shoulder) = initial_shoulder
                    {
                        let offset = shoulder - chain.rest.upper_arm.position;
                        wanted.wrist = target.wrist + offset;
                        wanted.weight.wrist = 1.0;
                        // The pole specifies a bend plane, not a measured elbow.
                        // Convert that virtual intent through fixed-length FK.
                        if let Ok(seed) =
                            crate::arm::solve_two_bone_arm(ArmIkInput::from_chain(chain, target))
                        {
                            wanted.elbow = Some(seed.elbow + offset);
                            wanted.weight.pole = 1.0;
                        }
                    }
                }
            }
        }
        if let Some(neutral) = *slot {
            wanted.neutral = neutral;
        }
        *goal = Some(wanted);
    }
    let source_seq = frame
        .map(|f| f.source_seq)
        .or_else(|| control_current.map(|f| f.source_seq));
    ArmGoals {
        neutral,
        neutral_goals,
        goals,
        tracking_to_rest,
        mirrored,
        position_source,
        fingers,
        source_seq,
    }
}

/// Poll and adopt completed work only at its admitted anchor. Generation and
/// geometry resets drop pending/queued work before reaching this boundary.
fn accept_completed_step(
    state: &mut UpperLimbState,
    problem: &Problem<'_>,
    goals: [Option<ArmGoal>; 2],
    body_changed: bool,
    source_seq: Option<vtuber_core::FrameSeq>,
    delta_seconds: f32,
) -> (SolveStatus, f32) {
    use bevy::tasks::futures_lite::future;
    if let Some(pending) = &state.pending
        && pending.source_seq != source_seq
        && (state.solved_goals != Some(goals) || body_changed)
        && goals
            .iter()
            .flatten()
            .any(|g| g.weight != Default::default())
    {
        // Local steps can finish and be displayed, but an expensive global
        // route for an observation that has already changed is wasted work.
        // Damping/idle still evolves after a sample is held or the arms are
        // lost. Let the return route finish even when the camera keeps sending
        // empty arm frames with a moving face/torso. It uses its admitted body
        // snapshot; new body input follows through the next checked segment.
        pending
            .obsolete
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(pending) = state.pending.as_mut()
        && let Some(prepared) = future::block_on(future::poll_once(&mut pending.task))
    {
        state.queued = Some(prepared);
        state.pending = None;
    }
    let mut status = state.status.unwrap_or(SolveStatus::Solving);
    // A newly observed reach supersedes the unplayed part of a camera
    // path. Never detach a worker from its anchor or cut a profile ease.
    if state.source_seq != source_seq
        && state.queued.is_none()
        && state.pending.is_none()
        && state.recovery_seed.is_none()
        && state
            .solved_goals
            .is_some_and(|last| last.iter().flatten().any(|g| g.view_axis.is_some()))
        && goals.iter().flatten().any(|g| g.view_axis.is_some())
        && matches!(status, SolveStatus::Feasible { .. })
    {
        state.path.redirect();
    }
    let mut frame_seconds = delta_seconds;
    if matches!(status, SolveStatus::Feasible { .. }) && state.path.busy() {
        let current = state.path.current;
        match state.path.advance(problem, current, frame_seconds) {
            Ok(remaining) => frame_seconds = remaining,
            Err(error) => {
                status = error;
                state.refine = false;
                frame_seconds = 0.0;
            }
        }
    }
    status = adopt_path(state, status);
    if state.pending.is_none()
        && state.queued.is_none()
        && state.solved_goals == Some(goals)
        && !body_changed
        && !state.refine
    {
        // A new sequence with identical inputs uses the same admitted
        // solution. Retain provenance without solving that pose again.
        state.source_seq = source_seq;
    }
    (status, frame_seconds)
}

fn adopt_path(state: &mut UpperLimbState, mut status: SolveStatus) -> SolveStatus {
    // A frame may cross the endpoint. Carry its remaining time into the
    // prefetched path instead of rounding every camera interval up to a tick.
    if !state.path.busy()
        && let Some(mut prepared) = state.queued.take()
    {
        if prepared.anchor == state.path.current
            && match (&prepared.anchor_body, &state.path.body) {
                (Some(a), Some(b)) => a.same(b),
                (None, None) => true,
                _ => false,
            }
        {
            if state.solved_goals.is_none() {
                prepared.path.transition_seconds = state.path.transition_seconds;
            }
            let camera = state
                .solved_goals
                .unwrap_or_default()
                .map(|g| g.is_some_and(|g| g.view_axis.is_some()));
            prepared.path.retime(camera, state.reach_priority);
            // Measure velocity from one observation to the next. A
            // refinement on a held sample is not a camera displacement.
            if state.source_seq != prepared.source_seq {
                state.previous_anchor = prepared.anchor;
                for (previous, tracked) in state.previous_anchor.iter_mut().zip(camera) {
                    if !tracked || !prepared.path.busy() {
                        *previous = None;
                    }
                }
            }
            state.path = prepared.path;
            status = prepared.status;
            state.refine = prepared.refine;
            state.source_seq = prepared.source_seq;
            state.neutral = prepared.neutral;
            state.recovery_seed = prepared.recovery_seed;
        } else {
            // An external body/geometry change cancelled the path before the
            // worker's starting point. Never splice a different anchor in.
            state.solved_goals = None;
        }
    }
    status
}

#[expect(
    clippy::too_many_arguments,
    reason = "applies the admitted path to the existing target writer"
)]
fn apply_arm_targets(
    commands: &mut Commands,
    root: Entity,
    generation: crate::lifecycle::AvatarGeneration,
    fingers: [Option<(HandFingerPose, f32)>; 2],
    problem: &Problem<'_>,
    state: &mut UpperLimbState,
    targets: &mut DynamicArmTargets,
    mut status: SolveStatus,
    frame_seconds: f32,
    rest_to_tracking: Quat,
    dt: f32,
) -> SolveStatus {
    if matches!(status, SolveStatus::Feasible { .. }) {
        let current = state.path.current;
        if state.path.busy()
            && frame_seconds > 0.0
            && let Err(error) = state.path.advance(problem, current, frame_seconds)
        {
            status = error;
            state.refine = false;
        }
        // The complete segment and its body curve have already passed CCD.
        // FK for display only needs the current joints and the arm bindings.
        let evaluation = problem.pose(state.path.current);
        match evaluation {
            Ok(evaluation) if problem.feasible(&evaluation) => {
                if targets.left.is_none() && targets.right.is_none() {
                    commands.entity(root).insert(Visibility::Inherited);
                }
                let [left, right] = std::array::from_fn(|side| {
                    let arm = evaluation.arms.get(side)?.as_ref()?;
                    let joints = state.path.current.get(side).copied().flatten()?;
                    let chain = problem.chains.get(side).copied().flatten()?;
                    if let Some(history) = state.motion.get_mut(side)
                        && history.sample.is_some()
                    {
                        let ray = |p: Vec3| {
                            (rest_to_tracking * (p - arm.shoulder) / chain.rest.total_arm_length)
                                .truncate()
                        };
                        history.remember([ray(arm.elbow), ray(arm.wrist)], dt);
                    }
                    Some(joints.display_pose(chain, arm.resolved, *fingers.get(side)?))
                });
                state.displayed_path_seq = state.path.current_seq;
                *targets = DynamicArmTargets {
                    generation: Some(generation),
                    source_seq: state.source_seq,
                    left,
                    right,
                };
            }
            Ok(_) => {
                status = SolveStatus::BlockedPath;
                state.refine = false;
            }
            Err(error) => {
                status = SolveStatus::InvalidGeometry(error);
                state.refine = false;
            }
        }
    }
    status
}

/// Owned ECS snapshot for one asynchronous pose calculation.
struct SolveInput {
    chains: [Option<crate::arm::ArmChainBinding>; 2],
    goals: [Option<ArmGoal>; 2],
    display_step: [[f32; 9]; 2],
    coast: [Option<ArmJoints>; 2],
    neutral_goals: [Option<ArmGoal>; 2],
    geometry: std::sync::Arc<crate::collision::CollisionGeometry>,
    snapshot: std::sync::Arc<std::collections::HashMap<Entity, crate::collision::BoneMotion>>,
    neutral_snapshot:
        std::sync::Arc<std::collections::HashMap<Entity, crate::collision::BoneMotion>>,
    neutral_body_pose: Option<BodyPose>,
    body_curve: Option<BodyCurve>,
    path: JointPath,
    seed: [Option<ArmJoints>; 2],
    cached_status: Option<SolveStatus>,
    cached_neutral: Option<NeutralSolution>,
    search_obsolete: std::sync::Arc<std::sync::atomic::AtomicBool>,
    extent: f32,
    source_seq: Option<vtuber_core::FrameSeq>,
}

async fn prepare_step(input: SolveInput) -> PreparedStep {
    let started = std::time::Instant::now();
    let SolveInput {
        chains,
        goals,
        display_step,
        coast,
        neutral_goals,
        geometry,
        snapshot,
        neutral_snapshot,
        neutral_body_pose,
        body_curve,
        path,
        seed,
        cached_status,
        cached_neutral,
        search_obsolete,
        extent,
        source_seq,
    } = input;
    let mut path = path;
    let mut seed = seed;
    let anchor = path.current;
    let anchor_body = path.body.clone();
    let initial = path.current.iter().all(Option::is_none);
    let neutral_problem = Problem {
        chains: [chains[0].as_ref(), chains[1].as_ref()],
        goals: neutral_goals,
        geometry: &geometry,
        body: &neutral_snapshot,
        body_curve: None,
        tolerance: 64.0 * f32::EPSILON * extent,
    };
    // Anatomy and contacts have priority over the requested initial
    // position. Never change collider dimensions to admit that pose.
    let neutral_solution = if let Some(cached) = cached_neutral {
        cached
    } else {
        let seed = neutral_goals.map(|g| g.map(|g| g.neutral));
        let (pose, status) = neutral_problem.solve_neutral(seed);
        if !matches!(status, SolveStatus::Feasible { .. }) {
            return PreparedStep {
                anchor,
                anchor_body,
                path,
                status,
                refine: false,
                source_seq,
                neutral: None,
                recovery_seed: None,
            };
        }
        NeutralSolution {
            goals: neutral_goals,
            pose,
            status,
        }
    };
    if initial {
        let status = match path.advance(&neutral_problem, neutral_solution.pose, 0.0) {
            Ok(_) => {
                path.body = neutral_body_pose;
                neutral_solution.status
            }
            Err(error) => error,
        };
        return PreparedStep {
            anchor,
            anchor_body,
            path,
            status,
            refine: matches!(status, SolveStatus::Feasible { .. }),
            source_seq: None,
            neutral: Some(neutral_solution),
            recovery_seed: None,
        };
    }
    let mut goals = goals;
    for (goal, neutral) in goals.iter_mut().zip(neutral_solution.pose) {
        if let Some((goal, neutral)) = goal.as_mut().zip(neutral) {
            goal.neutral = neutral;
            let [_, _, _, _, _, _, _, protract, elevate] = neutral.angles;
            goal.neutral_girdle = Some(Vec2::new(protract, elevate));
        }
    }
    for (goal, chain) in goals.iter_mut().zip(chains.iter()) {
        if let Some((goal, chain)) = goal.as_mut().zip(chain.as_ref())
            // Preserve the observed bend plane. Searching for a different
            // swivel around a crossed wrist can reverse the entire elbow.
            && goal.view_axis.is_none()
            && goal.weight.wrist > 0.0
            && goal.weight.pole > 0.0
            && let Some(elbow) = goal.elbow
            && let Some(neutral) = goal.neutral.forward(chain)
        {
            goal.elbow = Some(geometry.elbow_target(
                goal.shoulder.unwrap_or(neutral.shoulder),
                elbow,
                goal.wrist,
                chain.side,
                &snapshot,
            ));
        }
    }
    let problem = Problem {
        chains: [chains[0].as_ref(), chains[1].as_ref()],
        goals,
        geometry: &geometry,
        body: &snapshot,
        body_curve: body_curve.as_ref(),
        tolerance: 64.0 * f32::EPSILON * extent,
    };
    for (seed, goal) in seed.iter_mut().zip(goals) {
        if let Some(goal) = goal
            && goal.weight.wrist == 0.0
            && goal.weight.pole == 0.0
            && goal.weight.palm == 0.0
        {
            *seed = Some(goal.neutral);
        }
    }
    // Only observed arms contribute IK tasks. Both arms still participate
    // in contact restoration and in the final continuous path check.
    let mut fit = problem;
    for (goal, predicted) in fit.goals.iter_mut().zip(coast) {
        if predicted.is_some() {
            *goal = None;
        }
    }
    let (mut next, mut status) = if let Some(status) = cached_status {
        (seed, status)
    } else {
        fit.camera_step(seed, started).await
    };
    // Keep the continuation step independent of worker count.
    // Extra workers finish the same contact restoration sooner.
    if matches!(status, SolveStatus::NoFeasibleSolution) && next != seed {
        (next, status) = fit.solve(next, 1);
    }
    let unfinished = |from, to, status| {
        from != to
            && matches!(
                status,
                SolveStatus::Feasible {
                    converged: false,
                    ..
                } | SolveStatus::NoFeasibleSolution
            )
    };
    let progressing = next != seed && matches!(status, SolveStatus::Feasible { .. });
    let mut refine = unfinished(seed, next, status) || progressing;
    let recovery_seed = (matches!(status, SolveStatus::NoFeasibleSolution)
        && unfinished(seed, next, status))
    .then_some(next);
    if matches!(status, SolveStatus::Feasible { .. }) {
        // A required contact restoration takes precedence over inertia.
        for (arm, (start, prediction)) in next.iter_mut().zip(anchor.into_iter().zip(coast)) {
            if prediction.is_some() && *arm == start {
                *arm = prediction;
            }
        }
    }
    if matches!(status, SolveStatus::Feasible { .. })
        && (next != path.current || body_curve.as_ref().is_some_and(|c| !c.from.same(&c.to)))
    {
        let mut smoothed = next;
        for (((arm, start), camera), step) in smoothed
            .iter_mut()
            .zip(anchor)
            .zip(fit.goals.into_iter().zip(fit.chains))
            .zip(display_step)
        {
            if let (Some(solved), Some(from), (Some(goal), Some(chain))) = (arm, start, camera)
                && goal.view_axis.is_some()
                && path.transition_seconds.is_none()
            {
                // Smooth the final IK result before the continuous path check.
                *solved = from.smooth_output(*solved, step, goal.reach_priority(chain));
            }
        }
        if started.elapsed() >= std::time::Duration::from_millis(1) {
            bevy::tasks::futures_lite::future::yield_now().await;
        }
        path.route_seq = source_seq;
        let admitted = path.plan(&problem, next, smoothed, &search_obsolete);
        match admitted {
            Err(error) => {
                status = error;
                refine = matches!(error, SolveStatus::Solving);
            }
            Ok(false) => {
                let endpoint = path.after_current_segment();
                if let Ok(evaluation) = problem.kinematics(endpoint.current) {
                    status = SolveStatus::Feasible {
                        residual: evaluation.error.sqrt() as f32,
                        converged: false,
                    };
                }
                refine = true;
            }
            Ok(_) => {}
        }
    }
    if refine && matches!(status, SolveStatus::NoFeasibleSolution) {
        status = SolveStatus::Solving;
    }
    refine &= matches!(status, SolveStatus::Feasible { .. } | SolveStatus::Solving);
    PreparedStep {
        anchor,
        anchor_body,
        path,
        status,
        refine,
        source_seq,
        neutral: Some(neutral_solution),
        recovery_seed,
    }
}

fn report(commands: &mut Commands, root: Entity, state: &mut UpperLimbState, status: SolveStatus) {
    if state
        .status
        .is_none_or(|previous| std::mem::discriminant(&previous) != std::mem::discriminant(&status))
    {
        match status {
            SolveStatus::Solving => {}
            SolveStatus::InvalidGeometry(error) => {
                warn!("Upper-limb collision geometry unavailable: {error:?}")
            }
            SolveStatus::NoFeasibleSolution => warn!("Upper-limb solve has no feasible candidate"),
            SolveStatus::BlockedPath => warn!("Upper-limb transition has no admissible path"),
            SolveStatus::Feasible {
                residual,
                converged,
            } => debug!("Upper-limb solve residual={residual}, converged={converged}"),
        }
    }
    state.status = Some(status);
    let displayed_status = match status {
        SolveStatus::Feasible {
            residual,
            converged,
        } => SolveStatus::Feasible {
            residual,
            converged: converged
                && !state.path.busy()
                && state.pending.is_none()
                && state.queued.is_none(),
        },
        other => other,
    };
    commands.entity(root).insert(displayed_status);
}

#[cfg(test)]
#[path = "upper_limb_stability_tests.rs"]
mod stability_tests;

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;
    use crate::arm::{ArmChainBinding, ArmSide, RestSpaceBonePose};
    use bevy_vrm1::prelude::RestTransform;
    use vtuber_core::arm_tracking::{
        ArmBlendWeight, ArmBlendWeights, ArmControlFrame, ArmTrackingTarget, ArmTrackingTargets,
    };

    #[test]
    fn fast_camera_sweep_moves_the_displayed_wrist_on_every_render_tick() {
        use crate::upper_limb::tests::{chain, state};
        let arm = chain(ArmSide::Left);
        let problem = Problem {
            chains: [Some(&arm), None],
            goals: [None, None],
            geometry: &Default::default(),
            body: &Default::default(),
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON,
        };
        let pose = |bend| [Some(state(0.6, 0.8, -0.2, bend)), None];
        let wrist =
            |joints: [Option<ArmJoints>; 2]| joints[0].unwrap().forward(&arm).unwrap().wrist;
        let obsolete = std::sync::atomic::AtomicBool::new(false);
        for ticks in [1, 2, 4] {
            let dt = SOLVE_INTERVAL_SECONDS / ticks as f32;
            let mut path = JointPath::default();
            path.advance(&problem, pose(0.7), 0.0).unwrap();
            for bend in [0.9, 1.1, 1.3, 1.1, 0.9] {
                let target = pose(bend);
                let mut last = wrist(path.current);
                let end = wrist(target);
                let stride = last.distance(end) / ticks as f32;
                assert!(path.plan(&problem, target, target, &obsolete).unwrap());
                path.retime([true, false], [1.0, 0.0]);
                for _ in 0..ticks {
                    path.advance(&problem, target, dt).unwrap();
                    let next = wrist(path.current);
                    let step = next.distance(last);
                    assert!((step - stride).abs() < stride * 0.1, "{step} vs {stride}");
                    assert!((next - last).dot(end - last) > 0.0);
                    last = next;
                }
                assert_eq!(path.current, target);
            }
        }
    }

    #[test]
    fn loss_continues_the_displayed_reach_once_then_brakes_until_reacquisition() {
        let pose = |bend| crate::upper_limb::tests::state(0.0, 0.5, -0.2, bend);
        let mut motion = ArmMotion::default();
        let dt = RENDER_INTERVAL_SECONDS;
        motion.update(Some(pose(0.5)), 1.0, true, true, dt);
        motion.update(Some(pose(0.55)), 1.0, true, false, dt);
        motion.update(Some(pose(0.6)), 1.0, false, true, dt);
        let first = motion.coast.unwrap();
        assert!((first.angles[3] - 0.7).abs() < 1e-6);
        motion.update(Some(pose(0.65)), 1.0, false, false, dt);
        assert_eq!(motion.coast, Some(first));
        // Contact allowed only half of the intended motion. Use the
        // displacement actually displayed, never the original proposal.
        motion.update(Some(pose(0.65)), 1.0, false, true, dt);
        assert!((motion.coast.unwrap().angles[3] - 0.675).abs() < 1e-6);
        for _ in 0..10 {
            motion.update(Some(pose(0.675)), 1.0, false, true, SOLVE_INTERVAL_SECONDS);
            assert_eq!(motion.coast, Some(pose(0.675)));
        }
        assert!(motion.update(Some(pose(0.675)), 1.0, true, false, dt));
        assert!(motion.coast.is_none());
        let mut held = motion;
        assert!(held.update(Some(pose(0.67)), 1.0, true, false, dt));
        assert!(!held.update(Some(pose(0.65)), 1.0, true, true, dt));
        motion.update(Some(pose(0.575)), 1.0, false, true, SOLVE_INTERVAL_SECONDS);
        assert!((motion.coast.unwrap().angles[3] - 0.475).abs() < 1e-6);
        motion.update(Some(pose(0.475)), 0.0, false, true, dt);
        assert!(motion.coast.is_none() && motion.sample.is_none());
    }

    #[test]
    fn forecast_uses_display_velocity_and_converts_back_from_the_mirror() {
        let generation = crate::AvatarGeneration(2);
        let mut state = UpperLimbState {
            generation: Some(generation),
            mirrored: true,
            status: Some(SolveStatus::Feasible {
                residual: 0.0,
                converged: true,
            }),
            ..Default::default()
        };
        let dt = RENDER_INTERVAL_SECONDS;
        let [l, r] = &mut state.motion;
        l.remember([Vec2::ZERO; 2], dt);
        l.remember([Vec2::X * 0.02, Vec2::X * 0.05], dt);
        r.remember([Vec2::Y * 0.2, Vec2::Y * 0.6], dt);
        let [left, right] = state.arm_forecast(generation).unwrap();
        assert_eq!(left.wrist, [0.0, 0.6]);
        assert_eq!(right.elbow, [-0.04, 0.0]);
        assert_eq!(right.wrist, [-0.1, 0.0]);
        assert!(state.arm_forecast(crate::AvatarGeneration(3)).is_none());
        state.status = Some(SolveStatus::BlockedPath);
        assert!(state.arm_forecast(generation).is_none());
    }

    #[test]
    fn a_missing_sample_cannot_extend_a_joint_past_its_limit_or_extrapolate_the_palm() {
        let mut motion = ArmMotion::default();
        let before = crate::upper_limb::tests::state(0.0, 0.55, -0.2, 0.15);
        let mut now = crate::upper_limb::tests::state(0.0, 0.5, -0.2, 0.03);
        now.angles[5] = 0.3;
        motion.update(Some(before), 1.0, true, true, SOLVE_INTERVAL_SECONDS);
        motion.update(Some(now), 1.0, false, true, SOLVE_INTERVAL_SECONDS);
        let next = motion.coast.unwrap();
        assert!(next.valid());
        assert_eq!(next.angles[3], 0.0);
        assert_eq!(next.angles[4..], now.angles[4..]);
        assert!(now.travel_to(next) <= crate::upper_limb_solver::MAX_STEP_RADIANS + 1e-6);
    }

    fn redirected_camera_path(fresh: bool, tracking: bool) -> bool {
        let chain = crate::upper_limb::tests::chain(ArmSide::Left);
        let mut goal = ArmGoal::resting(&chain, Default::default()).unwrap();
        goal.view_axis = Some(Vec3::Z);
        goal.weight.wrist = 1.0;
        let goals = [tracking.then_some(goal), None];
        let problem = Problem {
            chains: [Some(&chain), None],
            goals,
            geometry: &crate::collision::CollisionGeometry::default(),
            body: &std::collections::HashMap::new(),
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON,
        };
        let start = [
            Some(crate::upper_limb::tests::state(0.0, 0.5, -0.2, 0.7)),
            None,
        ];
        let end = [
            Some(crate::upper_limb::tests::state(0.12, 0.5, -0.2, 0.7)),
            None,
        ];
        let mut state = UpperLimbState {
            status: Some(SolveStatus::Feasible {
                residual: 0.0,
                converged: false,
            }),
            solved_goals: Some([Some(goal), None]),
            source_seq: Some(vtuber_core::FrameSeq(1)),
            refine: true,
            ..Default::default()
        };
        state.path.advance(&problem, start, 0.0).unwrap();
        state
            .path
            .advance(&problem, end, RENDER_INTERVAL_SECONDS)
            .unwrap();
        let sample = state.path.current;
        let (_, remaining) = accept_completed_step(
            &mut state,
            &problem,
            goals,
            false,
            Some(vtuber_core::FrameSeq(if fresh { 2 } else { 1 })),
            RENDER_INTERVAL_SECONDS,
        );
        state.path.current == sample && !state.path.busy() && remaining == RENDER_INTERVAL_SECONDS
    }

    #[test]
    #[ignore = "generated Quint ITF traces"]
    fn quint_arm_cadence() {
        use crate::quint_tests::replay::{number, traces};
        traces("arm_cadence", |states| {
            let mut motion = ArmMotion::default();
            let pose = crate::upper_limb::tests::state(0.0, 0.5, -0.2, 0.7);
            for row in states.iter().skip(1) {
                let elapsed = number(&row["elapsed"]) as f32 / 60.0;
                let fresh = row["fresh"].as_bool().unwrap();
                let tracking = row["tracking"].as_bool().unwrap();
                let seen = row["seen"].as_bool().unwrap();
                let recovered = motion.update(
                    Some(pose),
                    if tracking { 1.0 } else { 0.0 },
                    seen,
                    fresh,
                    RENDER_INTERVAL_SECONDS,
                );
                assert_eq!(row["correcting"], recovered);
                assert_eq!(number(&row["gap"]), i64::from(motion.misses));
                assert_eq!(motion.coast.is_some(), tracking && !seen);
                let ticks = (motion.elapsed / RENDER_INTERVAL_SECONDS).round().min(4.0);
                assert_eq!(number(&row["ageTicks"]), ticks as i64);
                let due = solve_due(fresh, tracking, elapsed);
                assert_eq!(row["due"], due);
                let slot = row["slot"].as_str().unwrap();
                let redirected = slot == "live" && redirected_camera_path(fresh, tracking);
                assert_eq!(row["redirected"], redirected);
                let busy = slot == "busy" || (slot == "live" && !redirected);
                let remaining = if slot == "spent" {
                    0.0
                } else {
                    RENDER_INTERVAL_SECONDS
                };
                let step = async {
                    if slot == "late" {
                        std::future::pending::<()>().await;
                    }
                };
                let immediate =
                    due && local_step_this_tick(step, tracking, busy, remaining).is_some();
                assert_eq!(row["sameTick"], immediate);
            }
        });
    }

    #[test]
    #[ignore = "generated Quint ITF traces"]
    fn quint_arm_admission() {
        use crate::quint_tests::replay::{number, traces};
        use crate::upper_limb::tests::state as pose;
        let chain = crate::upper_limb::tests::chain(crate::ArmSide::Left);
        let tolerance = 64.0 * f32::EPSILON * chain.rest.total_arm_length;
        let problem = crate::upper_limb_solver::Problem {
            chains: [Some(&chain), None],
            goals: [None, None],
            geometry: &Default::default(),
            body: &Default::default(),
            body_curve: None,
            tolerance,
        };
        let mut eval = problem.kinematics([None, None]).unwrap();
        let contact_limit = chain.rest.total_arm_length * 0.002 - tolerance;
        let boundary = |threshold: f32, side: i64| match side {
            -1 => threshold.next_down(),
            0 => threshold,
            1 => threshold.next_up(),
            _ => unreachable!(),
        };
        let physical_pose = |id, outside| {
            let elbow = if id == 1 { 0.5 } else { 1.0 };
            if outside {
                pose(2.2, std::f32::consts::FRAC_PI_2, -0.8, elbow)
            } else {
                pose(0.0, 0.17, 0.0, elbow)
            }
        };
        traces("arm_admission", |states| {
            let mut world = World::new();
            let root = world.spawn_empty().id();
            let mut state = UpperLimbState::default();
            let mut targets = DynamicArmTargets::default();
            for row in states {
                eval.clearance = boundary(contact_limit, number(&row["clearance"]));
                eval.joint_margin = boundary(0.0, number(&row["joint"]));

                // The renderer receives the planner's contact decision and actual joints.
                // Use two elbow angles so a rejected replacement is visible in the bone output.
                let outside = number(&row["joint"]) < 0;
                let candidate = number(&row["candidate"]);
                let mut joints = physical_pose(candidate, outside);
                if candidate == 3 {
                    joints.angles[5] = crate::upper_limb::BOUNDS[5].1;
                    joints.angles[6] = crate::upper_limb::BOUNDS[6].1;
                    assert!(joints.forward(&chain).is_none());
                } else if candidate == 4 {
                    joints = crate::upper_limb::tests::raised_elbow();
                } else {
                    assert_eq!(joints.forward(&chain).unwrap().joint_margin < 0.0, outside);
                }
                let valid = joints
                    .forward(&chain)
                    .is_some_and(|arm| arm.joint_margin >= 0.0);
                assert_eq!(row["admitted"], problem.feasible(&eval) && valid);
                state.path.current = [Some(joints), None];
                let contact_status = if number(&row["clearance"]) < 0 {
                    SolveStatus::BlockedPath
                } else {
                    SolveStatus::Feasible {
                        residual: 0.0,
                        converged: true,
                    }
                };
                let result = apply_arm_targets(
                    &mut world.commands(),
                    root,
                    crate::AvatarGeneration(1),
                    [None; 2],
                    &problem,
                    &mut state,
                    &mut targets,
                    contact_status,
                    0.0,
                    Quat::IDENTITY,
                    RENDER_INTERVAL_SECONDS,
                );
                assert_eq!(
                    row["admitted"],
                    matches!(result, SolveStatus::Feasible { .. })
                );
                let displayed = number(&row["displayed"]);
                let expected = (displayed != 0).then(|| {
                    let joints = physical_pose(displayed, false);
                    joints.display_pose(&chain, joints.forward(&chain).unwrap().resolved, None)
                });
                assert_eq!(targets.left, expected);
            }
        });
    }

    pub(super) fn update_after_worker(app: &mut App) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while app
            .world()
            .resource::<UpperLimbState>()
            .pending
            .as_ref()
            .is_some_and(|t| !t.task.is_finished())
        {
            assert!(
                std::time::Instant::now() < deadline,
                "upper limb worker did not complete"
            );
            std::thread::yield_now();
        }
        app.update();
    }

    fn spawn_chain(app: &mut App, root: Entity, side: ArmSide) -> ArmChainBinding {
        let mut chain = crate::upper_limb::tests::chain(side);
        chain.finger_rest = Default::default();
        let mut parent = root;
        let mut parent_rest = GlobalTransform::IDENTITY;
        let mut spawn = |rest: RestSpaceBonePose| {
            let global = GlobalTransform::from(
                Transform::from_translation(rest.position).with_rotation(rest.global_rotation),
            );
            let local = global.reparented_to(&parent_rest);
            let entity = app
                .world_mut()
                .spawn((
                    local,
                    global,
                    RestTransform(local),
                    RestGlobalTransform(global),
                    ChildOf(parent),
                ))
                .id();
            parent = entity;
            parent_rest = global;
            entity
        };
        chain.shoulder = Some(spawn(chain.rest.shoulder.unwrap()));
        chain.upper_arm = spawn(chain.rest.upper_arm);
        chain.lower_arm = spawn(chain.rest.elbow);
        chain.hand = spawn(chain.rest.wrist);
        chain
    }

    pub(super) fn rig() -> (App, Entity, ArmChainBinding, ArmChainBinding) {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(1.0 / 120.0),
            ))
            .init_resource::<crate::lifecycle::AvatarLifecycle>()
            .init_resource::<ArmSourceSelection>()
            .init_resource::<TrackedArmControl>()
            .init_resource::<UpperLimbState>()
            .add_message::<crate::arm_pose::ArmPoseProfileChange>()
            .init_resource::<crate::unload::ActiveControlFrame>()
            .add_systems(
                Update,
                (
                    update_upper_limb_targets,
                    crate::arm_pose::apply_default_arm_pose,
                )
                    .chain(),
            );
        let root = app
            .world_mut()
            .spawn((
                crate::lifecycle::ActiveAvatar,
                Transform::IDENTITY,
                GlobalTransform::IDENTITY,
            ))
            .id();
        let left = spawn_chain(&mut app, root, ArmSide::Left);
        let right = spawn_chain(&mut app, root, ArmSide::Right);
        let generation = {
            let mut lifecycle = app
                .world_mut()
                .resource_mut::<crate::lifecycle::AvatarLifecycle>();
            lifecycle.request_load(root).unwrap();
            lifecycle.start_binding(root);
            lifecycle.finish_ready();
            lifecycle.current_generation()
        };
        let mut binding = AvatarBinding::head_only(root, root, generation);
        binding.left_arm = Some(left);
        binding.right_arm = Some(right);
        app.world_mut().entity_mut(root).insert((
            binding,
            crate::load::AvatarAssetId::new("joint-path-test"),
            crate::arm_motion_geometry::ArmMotionGeometry::default(),
            crate::body_scale::BodyScaleMeters {
                generation,
                scale_meters: 0.56,
            },
            crate::direct_position::BodyTrackingPositionInput::default(),
            AvatarCollision(Ok(std::sync::Arc::new(
                crate::collision::CollisionGeometry::default(),
            ))),
            DynamicArmTargets::default(),
        ));
        (app, root, left, right)
    }

    #[test]
    fn neutral_motions_are_bound_once_and_reset_with_geometry_and_generation() {
        use crate::collision::{CapsuleCollider, CollisionGeometry, Region};
        let (mut app, root, _, _) = rig();
        let local = Transform::from_xyz(0.0, 1.0, 0.0);
        let chest_entity = app
            .world_mut()
            .spawn((
                local,
                GlobalTransform::from(local),
                RestTransform(local),
                RestGlobalTransform(GlobalTransform::from(local)),
                ChildOf(root),
            ))
            .id();
        app.world_mut()
            .get_mut::<AvatarBinding>(root)
            .unwrap()
            .chest = Some(chest_entity);
        let geometry = std::sync::Arc::new(CollisionGeometry::new(
            vec![CapsuleCollider {
                bone: chest_entity,
                region: Region::Torso,
                endpoints: [Vec3::new(0.0, 0.9, 0.0), Vec3::new(0.0, 1.1, 0.0)],
                radius: 0.08,
            }],
            &[],
        ));
        app.world_mut().get_mut::<AvatarCollision>(root).unwrap().0 = Ok(geometry.clone());
        app.update();
        let first = app
            .world()
            .resource::<UpperLimbState>()
            .neutral_motions
            .clone();
        assert_eq!(
            *first,
            app.world()
                .resource::<UpperLimbState>()
                .neutral_body
                .as_ref()
                .unwrap()
                .motions()
                .unwrap()
        );
        for _ in 0..3 {
            update_after_worker(&mut app);
        }
        assert!(std::sync::Arc::ptr_eq(
            &first,
            &app.world().resource::<UpperLimbState>().neutral_motions
        ));
        // Replacing the shape snapshot invalidates both binding and cached FK.
        let replacement =
            std::sync::Arc::new(CollisionGeometry::new(geometry.capsules.clone(), &[]));
        app.world_mut().get_mut::<AvatarCollision>(root).unwrap().0 = Ok(replacement);
        update_after_worker(&mut app);
        let second = app
            .world()
            .resource::<UpperLimbState>()
            .neutral_motions
            .clone();
        assert!(!std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(*first, *second);
        app.world_mut().resource_mut::<UpperLimbState>().generation = None;
        update_after_worker(&mut app);
        let third = &app.world().resource::<UpperLimbState>().neutral_motions;
        assert!(!std::sync::Arc::ptr_eq(&second, third));
        assert_eq!(*second, **third);
    }

    #[test]
    fn empty_camera_frames_do_not_cancel_recovery_but_reacquisition_does() {
        let (mut app, root, _, _) = rig();
        update_after_worker(&mut app);
        update_after_worker(&mut app);
        let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
        let obsolete = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let task =
            bevy::tasks::AsyncComputeTaskPool::get().spawn(std::future::pending::<PreparedStep>());
        app.world_mut().resource_mut::<UpperLimbState>().pending = Some(PendingSolve {
            task,
            source_seq: Some(vtuber_core::FrameSeq(1)),
            obsolete: std::sync::Arc::clone(&obsolete),
        });
        app.world_mut().resource_mut::<ArmSourceSelection>().mode = ArmPoseSourceKind::TrackedPose;
        *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
            generation: Some(generation),
            view_to_model: Quat::IDENTITY,
            frame: Some(ArmControlFrame {
                position_source: [ArmPositionSource::Wrist, ArmPositionSource::Missing],
                thorax: None,
                source_seq: vtuber_core::FrameSeq(2),
                captured_at: vtuber_core::MonoTimeNs(2),
                produced_at: vtuber_core::MonoTimeNs(2),
                targets: ArmTrackingTargets {
                    left: Some(ArmTrackingTarget {
                        wrist: [0.3, -0.4, 0.5],
                        elbow_pole: [0.2, -0.3, 0.2],
                        palm_normal: None,
                        palm_forward: None,
                        fingers: None,
                    }),
                    right: None,
                },
                weights: Default::default(),
            }),
        };
        app.update();
        assert!(!obsolete.load(std::sync::atomic::Ordering::Relaxed));
        app.world_mut()
            .resource_mut::<TrackedArmControl>()
            .frame
            .as_mut()
            .unwrap()
            .weights
            .left
            .wrist = 1.0;
        app.update();
        assert!(obsolete.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn completed_paths_require_matching_joint_and_body_anchors() {
        let left = crate::upper_limb::tests::chain(ArmSide::Left);
        let joints = crate::upper_limb::tests::state(0.8, 0.7, -0.3, 1.0);
        let current = [Some(joints), None];
        let geometry = crate::collision::CollisionGeometry::default();
        let body = std::collections::HashMap::new();
        let problem = Problem {
            chains: [Some(&left), None],
            goals: [None, None],
            geometry: &geometry,
            body: &body,
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON,
        };
        let root = Entity::from_raw_u32(100).unwrap();
        let chest = Entity::from_raw_u32(101).unwrap();
        let rig = BodyRig::bind(root, chest, std::iter::once(chest), |bone| {
            Some((
                Transform::IDENTITY,
                bevy::math::Affine3A::IDENTITY,
                (bone == chest).then_some(root),
            ))
        })
        .unwrap();
        let original_body = rig.capture(|_| Some(Transform::IDENTITY)).unwrap();
        let changed_body = rig
            .capture(|_| Some(Transform::from_rotation(Quat::from_rotation_y(0.2))))
            .unwrap();
        for mismatch in [None, Some("joints"), Some("body")] {
            let mut anchor = current;
            if mismatch == Some("joints") {
                anchor[0].as_mut().unwrap().angles[0] += 0.1;
            }
            let mut path = JointPath::default();
            path.current = current;
            path.body = Some(original_body.clone());
            let mut state = UpperLimbState {
                path: path.clone(),
                status: Some(SolveStatus::Feasible {
                    residual: 0.0,
                    converged: true,
                }),
                solved_goals: Some([None, None]),
                source_seq: Some(vtuber_core::FrameSeq(1)),
                queued: Some(PreparedStep {
                    anchor,
                    anchor_body: Some(if mismatch == Some("body") {
                        changed_body.clone()
                    } else {
                        original_body.clone()
                    }),
                    path,
                    status: SolveStatus::Feasible {
                        residual: 0.2,
                        converged: false,
                    },
                    refine: true,
                    source_seq: Some(vtuber_core::FrameSeq(2)),
                    neutral: None,
                    recovery_seed: Some(current),
                }),
                ..Default::default()
            };
            let (status, remaining) = accept_completed_step(
                &mut state,
                &problem,
                [None, None],
                false,
                Some(vtuber_core::FrameSeq(3)),
                1.0 / 60.0,
            );
            assert!(state.queued.is_none());
            assert_eq!(state.path.current, current);
            assert_eq!(remaining, 1.0 / 60.0);
            if mismatch.is_some() {
                assert!(state.solved_goals.is_none());
                assert_eq!(state.source_seq, Some(vtuber_core::FrameSeq(1)));
                assert!(state.recovery_seed.is_none());
                assert!(!state.refine);
                assert!(matches!(
                    status,
                    SolveStatus::Feasible {
                        converged: true,
                        ..
                    }
                ));
            } else {
                assert!(state.refine);
                assert_eq!(state.source_seq, Some(vtuber_core::FrameSeq(2)));
                assert_eq!(state.recovery_seed, Some(current));
                assert!(matches!(
                    status,
                    SolveStatus::Feasible {
                        converged: false,
                        ..
                    }
                ));
            }
        }
    }

    #[test]
    fn startup_admits_initial_positions_before_an_already_visible_observation() {
        let (mut app, root, left, _) = rig();
        let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
        let observed = crate::upper_limb::tests::state(0.6, 0.8, -0.2, 0.7)
            .forward(&left)
            .unwrap();
        app.world_mut().resource_mut::<ArmSourceSelection>().mode = ArmPoseSourceKind::TrackedPose;
        *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
            generation: Some(generation),
            view_to_model: Quat::IDENTITY,
            frame: Some(ArmControlFrame {
                position_source: [ArmPositionSource::Wrist, ArmPositionSource::Missing],
                thorax: None,
                source_seq: vtuber_core::FrameSeq(1),
                captured_at: vtuber_core::MonoTimeNs(1),
                produced_at: vtuber_core::MonoTimeNs(1),
                targets: ArmTrackingTargets {
                    left: Some(ArmTrackingTarget {
                        wrist: ((observed.wrist - left.rest.upper_arm.position)
                            / left.rest.total_arm_length)
                            .to_array(),
                        elbow_pole: ((observed.elbow - left.rest.upper_arm.position)
                            / left.rest.total_arm_length)
                            .to_array(),
                        palm_normal: None,
                        palm_forward: None,
                        fingers: None,
                    }),
                    right: None,
                },
                weights: ArmBlendWeights {
                    left: ArmBlendWeight {
                        wrist: 1.0,
                        pole: 1.0,
                        palm: 0.0,
                        fingers: 0.0,
                    },
                    right: Default::default(),
                },
            }),
        };
        update_after_worker(&mut app);
        update_after_worker(&mut app);
        let state = app.world().resource::<UpperLimbState>();
        let neutral = state.neutral.as_ref().unwrap().pose;
        assert_eq!(state.path.current, neutral);
        assert_eq!(
            app.world()
                .get::<DynamicArmTargets>(root)
                .unwrap()
                .source_seq,
            None
        );
        let expected = neutral[0].unwrap().forward(&left).unwrap().wrist;
        assert!(
            app.world()
                .get::<GlobalTransform>(left.hand)
                .unwrap()
                .translation()
                .distance(expected)
                < 2.0e-6
        );
        for _ in 0..20 {
            update_after_worker(&mut app);
        }
        let targets = app.world().get::<DynamicArmTargets>(root).unwrap();
        assert_eq!(targets.source_seq, Some(vtuber_core::FrameSeq(1)));
        assert_ne!(
            app.world().resource::<UpperLimbState>().path.current,
            neutral
        );
    }

    #[test]
    fn held_arm_frames_preserve_bone_lengths_and_loss_returns_to_initial_positions() {
        let (mut app, root, left, right) = rig();
        let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
        update_after_worker(&mut app);
        update_after_worker(&mut app);
        let initial_positions = [left.lower_arm, left.hand, right.lower_arm, right.hand]
            .map(|b| app.world().get::<GlobalTransform>(b).unwrap().translation());
        let initial = *app.world().get::<DynamicArmTargets>(root).unwrap();
        assert!(initial.left.is_some() && initial.right.is_some());
        let wanted = crate::upper_limb::tests::state(0.6, 0.8, -0.2, 0.7);
        let observe = |chain: &ArmChainBinding| {
            let pose = wanted.forward(chain).unwrap();
            ArmTrackingTarget {
                wrist: ((pose.wrist - chain.rest.upper_arm.position) / chain.rest.total_arm_length)
                    .to_array(),
                elbow_pole: ((pose.elbow - chain.rest.upper_arm.position)
                    / chain.rest.total_arm_length)
                    .to_array(),
                palm_normal: None,
                palm_forward: None,
                fingers: None,
            }
        };
        app.world_mut().resource_mut::<ArmSourceSelection>().mode = ArmPoseSourceKind::TrackedPose;
        *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
            generation: Some(generation),
            view_to_model: Quat::IDENTITY,
            frame: Some(ArmControlFrame {
                position_source: [ArmPositionSource::Wrist; 2],
                thorax: Some(vtuber_core::arm_tracking::ThoraxTarget {
                    rotation: Quat::IDENTITY.to_array(),
                    shoulder_offsets: [[0.03, 0.04, 0.08], [-0.03, 0.04, 0.08]],
                    weight: 1.0,
                }),
                source_seq: vtuber_core::FrameSeq(1),
                captured_at: vtuber_core::MonoTimeNs(1),
                produced_at: vtuber_core::MonoTimeNs(1),
                targets: ArmTrackingTargets {
                    left: Some(observe(&left)),
                    right: Some(observe(&right)),
                },
                weights: ArmBlendWeights {
                    left: ArmBlendWeight {
                        wrist: 1.0,
                        pole: 1.0,
                        palm: 0.0,
                        fingers: 0.0,
                    },
                    right: ArmBlendWeight {
                        wrist: 1.0,
                        pole: 1.0,
                        palm: 0.0,
                        fingers: 0.0,
                    },
                },
            }),
        };
        for tick in 0..400 {
            if tick == 80 {
                app.world_mut()
                    .resource_mut::<TrackedArmControl>()
                    .frame
                    .as_mut()
                    .unwrap()
                    .weights = Default::default();
            }
            update_after_worker(&mut app);
            assert!(matches!(
                app.world().get::<SolveStatus>(root),
                Some(SolveStatus::Feasible { .. })
            ));
            for chain in [left, right] {
                let p = |e| app.world().get::<GlobalTransform>(e).unwrap().translation();
                assert!(
                    (p(chain.upper_arm).distance(p(chain.lower_arm)) - chain.rest.upper_arm_length)
                        .abs()
                        < 2.0e-6
                );
                assert!(
                    (p(chain.lower_arm).distance(p(chain.hand)) - chain.rest.forearm_length).abs()
                        < 2.0e-6
                );
            }
        }
        // This fixture has no palm frame: axial coordinates are unobserved,
        // so compare the neutral FK tasks instead of an arbitrary twist split.
        let before = app.world().resource::<UpperLimbState>().path.current;
        app.world_mut()
            .resource_mut::<TrackedArmControl>()
            .frame
            .as_mut()
            .unwrap()
            .source_seq = vtuber_core::FrameSeq(2);
        app.update();
        assert_eq!(
            app.world()
                .get::<DynamicArmTargets>(root)
                .unwrap()
                .source_seq,
            Some(vtuber_core::FrameSeq(2))
        );
        let state = app.world().resource::<UpperLimbState>();
        assert!(state.pending.is_none());
        assert_eq!(state.path.current, before);
        for (bone, expected) in [left.lower_arm, left.hand, right.lower_arm, right.hand]
            .into_iter()
            .zip(initial_positions)
        {
            assert!(
                app.world()
                    .get::<GlobalTransform>(bone)
                    .unwrap()
                    .translation()
                    .distance(expected)
                    < 2.0e-6
            );
        }
    }
    #[test]
    fn forbidden_plane_branch_and_poles_do_not_jump_the_live_joint_path() {
        let (mut app, root, left, _) = rig();
        update_after_worker(&mut app);
        update_after_worker(&mut app);
        let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
        app.world_mut().resource_mut::<ArmSourceSelection>().mode = ArmPoseSourceKind::TrackedPose;
        let pi = std::f32::consts::PI;
        // Camera goals cross the old 200-degree branch, both coordinate
        // poles, then loss and reacquisition. The joint state is never
        // reconstructed from a discontinuous inverse-angle branch.
        for (plane, elevation, weight) in [
            (199.99_f32.to_radians(), pi / 2.0, 1.0),
            (200.01_f32.to_radians(), pi / 2.0, 1.0),
            (0.0, 0.001, 1.0),
            (pi, 0.001, 1.0),
            (0.0, pi - 0.001, 1.0),
            (pi, pi - 0.001, 1.0),
            (0.0, 0.001, 0.0),
            (0.5, 1.0, 1.0),
        ] {
            let direction = Vec3::new(
                elevation.sin() * plane.cos(),
                -elevation.cos(),
                elevation.sin() * plane.sin(),
            );
            let target = ArmTrackingTarget {
                wrist: (direction * 0.9).to_array(),
                elbow_pole: (direction * 0.5 + Vec3::Z * 0.1).to_array(),
                palm_normal: None,
                palm_forward: None,
                fingers: None,
            };
            *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
                generation: Some(generation),
                view_to_model: Quat::IDENTITY,
                frame: Some(ArmControlFrame {
                    position_source: [ArmPositionSource::Wrist, ArmPositionSource::Missing],
                    source_seq: vtuber_core::FrameSeq(1),
                    captured_at: vtuber_core::MonoTimeNs(1),
                    produced_at: vtuber_core::MonoTimeNs(1),
                    thorax: None,
                    targets: ArmTrackingTargets {
                        left: Some(target),
                        right: None,
                    },
                    weights: ArmBlendWeights {
                        left: ArmBlendWeight {
                            wrist: weight,
                            pole: weight,
                            palm: 0.0,
                            fingers: 0.0,
                        },
                        right: Default::default(),
                    },
                }),
            };
            for _ in 0..60 {
                let before = app.world().resource::<UpperLimbState>().path.current;
                update_after_worker(&mut app);
                let after = app.world().resource::<UpperLimbState>().path.current;
                for (a, b) in before.into_iter().zip(after) {
                    let (a, b) = (a.unwrap(), b.unwrap());
                    assert!(b.valid());
                    for ((a, b), (lo, hi)) in a
                        .angles
                        .into_iter()
                        .zip(b.angles)
                        .zip(crate::upper_limb::BOUNDS)
                    {
                        // A live segment traverses its checked range linearly
                        // over one camera interval, without the old rest envelope.
                        let duration = 1.0 / 30.0;
                        let bound = (hi - lo) / (120.0 * duration) + 64.0 * f32::EPSILON;
                        assert!((b - a).abs() <= bound);
                    }
                }
                let p = |e| app.world().get::<GlobalTransform>(e).unwrap().translation();
                assert!(
                    (p(left.upper_arm).distance(p(left.lower_arm)) - left.rest.upper_arm_length)
                        .abs()
                        < 2.0e-6
                );
                assert!(
                    (p(left.lower_arm).distance(p(left.hand)) - left.rest.forearm_length).abs()
                        < 2.0e-6
                );
            }
        }
    }

    #[test]
    fn mirror_matches_explicit_reflection_and_side_swap_in_the_live_producer() {
        let (mut mirrored, root_a, left_a, _) = rig();
        let (mut explicit, root_b, _, _) = rig();
        let mut off = crate::mirror::AvatarMotionMirror::default();
        off.toggle();
        explicit.insert_resource(off);
        let target = crate::upper_limb::tests::state(0.8, 0.9, -0.3, 0.8)
            .forward(&left_a)
            .unwrap();
        let frame = ArmControlFrame {
            position_source: [ArmPositionSource::Wrist, ArmPositionSource::Missing],
            source_seq: vtuber_core::FrameSeq(42),
            captured_at: vtuber_core::MonoTimeNs(1),
            produced_at: vtuber_core::MonoTimeNs(1),
            thorax: None,
            targets: ArmTrackingTargets {
                left: Some(ArmTrackingTarget {
                    wrist: ((target.wrist - left_a.rest.upper_arm.position)
                        / left_a.rest.total_arm_length)
                        .to_array(),
                    elbow_pole: ((target.elbow - left_a.rest.upper_arm.position)
                        / left_a.rest.total_arm_length)
                        .to_array(),
                    palm_normal: None,
                    palm_forward: None,
                    fingers: None,
                }),
                right: None,
            },
            weights: ArmBlendWeights {
                left: ArmBlendWeight {
                    wrist: 1.0,
                    pole: 1.0,
                    palm: 0.0,
                    fingers: 0.0,
                },
                right: Default::default(),
            },
        };
        let (targets, weights) =
            vtuber_core::mirror::MotionMirror::new(true).arms(frame.targets, frame.weights);
        let reflected = ArmControlFrame {
            position_source: [ArmPositionSource::Missing, ArmPositionSource::Wrist],
            targets,
            weights,
            ..frame
        };
        for (app, root, frame) in [
            (&mut mirrored, root_a, frame),
            (&mut explicit, root_b, reflected),
        ] {
            update_after_worker(app);
            update_after_worker(app);
            app.world_mut().resource_mut::<ArmSourceSelection>().mode =
                ArmPoseSourceKind::TrackedPose;
            let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
            *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
                generation: Some(generation),
                frame: Some(frame),
                view_to_model: Quat::IDENTITY,
            };
        }
        for _ in 0..80 {
            update_after_worker(&mut mirrored);
            update_after_worker(&mut explicit);
            let a = mirrored.world().get::<DynamicArmTargets>(root_a).unwrap();
            let b = explicit.world().get::<DynamicArmTargets>(root_b).unwrap();
            for (a, b) in [a.left, a.right].into_iter().zip([b.left, b.right]) {
                let (a, b) = (a.unwrap(), b.unwrap());
                assert!(
                    (a.upper_arm_delta * Vec3::X).distance(b.upper_arm_delta * Vec3::X)
                        < 64.0 * f32::EPSILON
                );
                assert!(
                    (a.upper_arm_delta * Vec3::Y).distance(b.upper_arm_delta * Vec3::Y)
                        < 64.0 * f32::EPSILON
                );
                assert!(
                    (a.lower_arm_delta * Vec3::X).distance(b.lower_arm_delta * Vec3::X)
                        < 64.0 * f32::EPSILON
                );
                assert!(
                    (a.lower_arm_delta * Vec3::Y).distance(b.lower_arm_delta * Vec3::Y)
                        < 64.0 * f32::EPSILON
                );
            }
        }
        assert_eq!(
            mirrored
                .world()
                .resource::<TrackedArmControl>()
                .frame
                .unwrap()
                .targets,
            frame.targets
        );
    }

    #[test]
    fn head_collider_and_neck_display_the_admitted_body_pose() {
        use crate::collision::{CapsuleCollider, CollisionGeometry, Region};
        let (mut app, root, left, right) = rig();
        let mut spawn = |parent, offset: Vec3| {
            let local = Transform::from_translation(offset);
            let parent_global = *app.world().get::<GlobalTransform>(parent).unwrap();
            let global = parent_global.mul_transform(local);
            app.world_mut()
                .spawn((
                    local,
                    global,
                    RestTransform(local),
                    RestGlobalTransform(global),
                    ChildOf(parent),
                ))
                .id()
        };
        let chest = spawn(root, Vec3::Y * 1.2);
        let neck = spawn(chest, Vec3::Y * 0.25);
        let head = spawn(neck, Vec3::Y * 0.15);
        {
            let mut binding = app.world_mut().get_mut::<AvatarBinding>(root).unwrap();
            binding.chest = Some(chest);
            binding.neck = Some(neck);
            binding.head = head;
        }
        let mut capsules = vec![
            CapsuleCollider {
                bone: chest,
                region: Region::Torso,
                endpoints: [Vec3::Y, Vec3::Y * 1.4],
                radius: 0.10,
            },
            CapsuleCollider {
                bone: head,
                region: Region::Head,
                endpoints: [Vec3::Y * 1.7; 2],
                radius: 0.11,
            },
        ];
        for chain in [left, right] {
            capsules.push(CapsuleCollider {
                bone: chain.lower_arm,
                region: Region::Forearm(chain.side),
                endpoints: [chain.rest.elbow.position, chain.rest.wrist.position],
                radius: 0.03,
            });
        }
        app.world_mut().get_mut::<AvatarCollision>(root).unwrap().0 =
            Ok(std::sync::Arc::new(CollisionGeometry::new(capsules, &[])));

        update_after_worker(&mut app);
        update_after_worker(&mut app);
        {
            let state = app.world().resource::<UpperLimbState>();
            assert!(state.owns_bone(chest));
            assert!(state.owns_bone(neck));
            assert!(state.owns_bone(head));
        }

        let live_neck = Quat::from_rotation_y(0.18);
        let live_head = Quat::from_rotation_z(-0.25);
        app.world_mut().get_mut::<Transform>(neck).unwrap().rotation = live_neck;
        app.world_mut().get_mut::<Transform>(head).unwrap().rotation = live_head;
        app.update();

        let path = &app.world().resource::<UpperLimbState>().path;
        for (bone, admitted) in path.body.as_ref().unwrap().locals() {
            assert_eq!(*app.world().get::<Transform>(bone).unwrap(), admitted);
        }
    }
}
