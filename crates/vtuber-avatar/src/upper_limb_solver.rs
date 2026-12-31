//! Bilateral sequential quadratic programming. Feasibility has lexical
//! priority over observation error; a residual never buys a limit violation.

use crate::{
    arm::ArmChainBinding,
    collision::{BoneMotion, CollisionError, CollisionGeometry},
    upper_limb::{ArmCandidate, ArmJoints, PalmBasis},
};
use bevy::prelude::*;

pub(crate) const MAX_STEP_RADIANS: f32 = 0.25;
use std::{collections::HashMap, sync::Arc};

struct Linearization {
    tasks: nalgebra::DMatrix<f64>,
    constraints: nalgebra::DMatrix<f64>,
}

/// Solve the strictly convex SQP subproblem to its active-set optimum.
/// Fixed dual sweeps can leave opposed, nearly parallel contacts violated;
/// nonlinear backtracking then mistakes the failed tangent for convergence.
fn quadratic_step(
    hessian: nalgebra::DMatrix<f64>,
    linear: nalgebra::DVector<f64>,
    rows: &[[f64; 18]],
    margins: &[f64],
) -> Option<[f32; 18]> {
    use nalgebra::{DMatrix, DVector};
    // The task QP has a feasible zero step. During contact restoration only
    // the joint/trust bounds enter this QP; restoration is its objective.
    if margins.iter().any(|m| *m < 0.0) {
        return None;
    }
    let factor = hessian.cholesky()?;
    let free = factor.solve(&(-linear));
    // Interior motions need no active set, dual system or inverse normals.
    if rows
        .iter()
        .zip(margins)
        .all(|(row, margin)| row.iter().zip(&free).map(|(a, x)| a * x).sum::<f64>() >= -*margin)
    {
        return free
            .as_slice()
            .try_into()
            .ok()
            .map(|x: &[f64; 18]| x.map(|v| v as f32));
    }
    // Only constraints reached by the free motion need an inverse normal.
    // Most shoulder facets and joint bounds stay inactive.
    let mut directions: Vec<Option<DVector<f64>>> = vec![None; rows.len()];
    let mut step = DVector::zeros(18);
    let mut active = Vec::<usize>::new();
    let resolution = 64.0 * f64::EPSILON.sqrt();
    for _ in 0..256 {
        let a = DMatrix::from_fn(active.len(), 18, |i, j| {
            active
                .get(i)
                .and_then(|i| rows.get(*i))
                .and_then(|r| r.get(j))
                .copied()
                .unwrap_or(0.0)
        });
        let inverse_normals = DMatrix::from_fn(18, active.len(), |i, j| {
            active
                .get(j)
                .and_then(|j| directions.get(*j)?.as_ref())
                .and_then(|d| d.get(i))
                .copied()
                .unwrap_or(0.0)
        });
        let free_direction = &free - &step;
        let multipliers = if active.is_empty() {
            DVector::zeros(0)
        } else {
            (&a * &inverse_normals)
                .svd(true, true)
                .solve(&(-&a * &free_direction), f64::EPSILON.sqrt())
                .ok()?
        };
        let direction = free_direction + &inverse_normals * &multipliers;
        if direction.amax() < resolution {
            let remove = multipliers
                .iter()
                .enumerate()
                .filter(|(_, m)| **m < -resolution)
                .min_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i);
            if let Some(remove) = remove {
                active.remove(remove);
                continue;
            }
            return Some(std::array::from_fn(|i| {
                step.get(i).copied().unwrap_or(0.0) as f32
            }));
        }
        let mut amount = 1.0_f64;
        let mut blocker = None;
        let slope_threshold = -f64::EPSILON.sqrt() * direction.norm();
        for (i, (row, margin)) in rows.iter().zip(margins).enumerate() {
            if active.contains(&i) {
                continue;
            }
            let slope = row.iter().zip(&direction).map(|(a, b)| a * b).sum::<f64>();
            if slope >= 0.0 {
                continue;
            }
            let normal = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            // An equality direction has zero slope; do not add a redundant
            // contact because its roundoff is a tiny negative number.
            if slope >= slope_threshold * normal {
                continue;
            }
            let slack = row.iter().zip(&step).map(|(a, b)| a * b).sum::<f64>() + margin;
            let candidate = slack.max(0.0) / -slope;
            if candidate < amount {
                amount = candidate;
                blocker = Some(i);
            }
        }
        step.axpy(amount, &direction, 1.0);
        if let Some(blocker) = blocker {
            let row = rows.get(blocker)?;
            directions
                .get_mut(blocker)?
                .get_or_insert_with(|| factor.solve(&DVector::from_column_slice(row)));
            active.push(blocker);
        }
    }
    // A work-limit exit is not an optimum. The caller retains its admitted
    // pose rather than treating an unfinished, violating QP as convergence.
    None
}

/// Least-norm normal correction to the violated nonlinear boundaries.
/// The numerical interior target is in the same dimensionless coordinates
/// as the existing constraint rounding margin, not an anatomical allowance.
fn second_order_correction(
    jacobian: &nalgebra::DMatrix<f64>,
    constraints: &[f64],
) -> Option<[f32; 18]> {
    let rows: Vec<_> = constraints
        .iter()
        .enumerate()
        .filter(|(_, c)| **c < 0.0)
        .collect();
    let a = nalgebra::DMatrix::from_fn(rows.len(), 18, |i, j| {
        rows.get(i)
            .and_then(|(row, _)| jacobian.get((*row, j)))
            .copied()
            .unwrap_or(0.0)
    });
    let b = nalgebra::DVector::from_iterator(
        rows.len(),
        rows.iter()
            .map(|(_, c)| 64.0 * f64::from(f32::EPSILON) - **c),
    );
    let correction = a.svd(true, true).solve(&b, f64::EPSILON.sqrt()).ok()?;
    Some(std::array::from_fn(|i| {
        correction.get(i).copied().unwrap_or(0.0) as f32
    }))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraMotion {
    anchor: ArmJoints,
    wrist_step: Vec3,
    lift: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ArmGoal {
    pub previous: Option<CameraMotion>,
    pub wrist: Vec3,
    /// Camera axis in solver space, only for monocular arm observations.
    pub view_axis: Option<Vec3>,
    /// Measured angle between the upper arm and forearm, when both are visible.
    pub bend: Option<f32>,
    /// Elbow azimuth and its horizontal lever, relative to the thorax.
    pub elbow_plane: Option<(f32, f32)>,
    pub elbow: Option<Vec3>,
    pub palm: Option<PalmBasis>,
    pub shoulder: Option<Vec3>,
    pub weight: vtuber_core::arm_tracking::ArmBlendWeight,
    pub shoulder_weight: f32,
    pub neutral: ArmJoints,
    /// SC return coordinates after the profile's neutral has been solved.
    pub neutral_girdle: Option<Vec2>,
}

impl ArmGoal {
    pub(super) const NOISE_RADIUS: f32 = 0.025;
    const SCREEN_SCALE: f32 = 4.0;

    /// Advance of the observed wrist relative to its own shoulder. A change
    /// in inferred depth or movement of the torso is not a reach.
    pub(super) fn observed_step(&self, chain: &ArmChainBinding, last: &Self) -> Vec3 {
        let Some(axis) = self.view_axis else {
            return Vec3::ZERO;
        };
        let ray = |goal: &Self| goal.wrist - goal.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let delta = ray(self) - ray(last);
        delta - axis * delta.dot(axis)
    }

    /// Project the observed elbow over two more camera intervals. Work
    /// backwards from the terminal elevation to find the lift which cannot
    /// wait until the next solve. Only the shoulder needs this reservation.
    pub(super) fn camera_motion(
        &self,
        chain: &ArmChainBinding,
        anchor: ArmJoints,
        last: &Self,
    ) -> CameraMotion {
        let wrist_step = self.observed_step(chain, last);
        let elevation = |goal: &Self| {
            let upper = goal.elbow? - goal.shoulder.unwrap_or(chain.rest.upper_arm.position);
            goal.elbow_plane?;
            Some(upper.x.hypot(upper.z).atan2(-upper.y))
        };
        let mut lift = 0.0;
        if wrist_step.y > Self::NOISE_RADIUS * chain.rest.total_arm_length
            && let (Some(now), Some(old)) = (elevation(self), elevation(last))
            && now > old
        {
            let budget = MAX_STEP_RADIANS / ArmJoints::REACH_SCALE;
            let rise = (now - old).min(budget);
            let terminal = (now + 2.0 * rise).min(std::f32::consts::PI);
            lift = (terminal - 2.0 * budget).max(0.0);
        }
        CameraMotion {
            anchor,
            wrist_step,
            lift,
        }
    }

    /// Re-enter from the displayed pose, never from the last camera goal
    /// before an occlusion. The discrepancy is a correction, not velocity
    /// that may be added on top of the old trajectory.
    pub(super) fn recovery_motion(
        &self,
        chain: &ArmChainBinding,
        anchor: ArmJoints,
    ) -> Option<CameraMotion> {
        let axis = self.view_axis?;
        let origin = self.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let delta = self.wrist - origin - ArmJoints::wrist_projection(chain)(anchor)?;
        let correction = delta - axis * delta.dot(axis);
        Some(CameraMotion {
            anchor,
            wrist_step: correction.clamp_length_max(0.20 * chain.rest.total_arm_length)
                * self.weight.wrist,
            lift: 0.0,
        })
    }

    /// How far must the upper arm turn this tick to leave the posterior
    /// plane by the time the wrist moves in front of the torso?
    fn turn_before_crossing(&self, chain: &ArmChainBinding, arm: ArmJoints) -> Option<f32> {
        let [plane, ..] = arm.angles;
        let sign = chain.side.outward_sign();
        let inward = -sign * self.previous?.wrist_step.x;
        if plane >= 0.0 || inward <= Self::NOISE_RADIUS * chain.rest.total_arm_length {
            return None;
        }
        let origin = self.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let outside = (self.wrist.x - origin.x) * sign;
        let ticks = outside.max(0.0) / inward;
        if ticks > 2.0 {
            return None;
        }
        let speed = MAX_STEP_RADIANS / arm.plane_scale();
        let turn = (-plane - ticks * speed).min(speed);
        (turn > 0.0).then_some(turn)
    }

    /// The camera measures a planar displacement. Release secondary
    /// observations only when the wrist moves beyond the noise band.
    pub(super) fn reach_priority(&self, chain: &ArmChainBinding) -> f32 {
        let Some(motion) = self.previous else {
            return 0.0;
        };
        let speed = motion.wrist_step.length() / chain.rest.total_arm_length;
        ((speed - Self::NOISE_RADIUS) / 0.09).clamp(0.0, 1.0)
    }

    /// A wrist near full projected reach has little room for elbow
    /// flexion in *any* depth. Resist pumping the hinge to follow the
    /// tangent of that arc. Release it again as the hand moves inward.
    fn extension(&self, chain: &ArmChainBinding) -> f32 {
        let Some(axis) = self.view_axis else {
            return 0.0;
        };
        let ray = self.wrist - self.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let planar = ray - axis * ray.dot(axis);
        let fraction = planar.length_squared() / chain.rest.total_arm_length.powi(2);
        ((fraction - 0.5) * 2.0).clamp(0.0, 1.0)
    }

    fn screen_scale(&self, chain: &ArmChainBinding) -> f32 {
        Self::SCREEN_SCALE * (1.0 + 0.50 * self.reach_priority(chain))
    }

    /// Velocity reference in the same units as the three wrist rows.
    fn wrist_drive(&self, chain: &ArmChainBinding, motion: Vec3) -> Vec3 {
        let step = motion / chain.rest.total_arm_length;
        let speed = step.length();
        if speed <= Self::NOISE_RADIUS {
            return Vec3::ZERO;
        }
        step * ((1.0 - Self::NOISE_RADIUS / speed)
            * self.screen_scale(chain)
            * self.weight.wrist.sqrt())
    }

    /// First interval of a coordinated swing, expressed in joint coordinates.
    /// When the elbow has several frames to travel, folding the forearm can
    /// reduce today's image error but force a second, opposite turn later.
    fn swing_step(&self, chain: &ArmChainBinding, arm: ArmJoints) -> Option<([f32; 3], f32)> {
        let (plane, _) = self.elbow_plane?;
        let bend = self.bend?;
        let upper = self.elbow? - self.shoulder.unwrap_or(chain.rest.upper_arm.position);
        // At arm-down the plane can flip without a physical swing. Only
        // elevation tells us that a lift needs more than one interval.
        let elevation = upper.x.hypot(upper.z).atan2(-upper.y);
        let [p, e, _, f, ..] = arm.angles;
        let intervals = (elevation - e) * ArmJoints::REACH_SCALE / MAX_STEP_RADIANS;
        if intervals <= 1.0 || f <= bend {
            return None;
        }
        let mut end = arm;
        let [end_plane, end_elevation, _, end_bend, ..] = &mut end.angles;
        *end_plane = plane;
        *end_elevation = elevation;
        *end_bend = bend;
        // Share the time of the slowest joint. Only the guide is linear:
        // the constrained solve can trade plane, twist and elbow motion.
        let fraction = MAX_STEP_RADIANS / arm.travel_to(end).max(MAX_STEP_RADIANS);
        let step = [plane - p, elevation - e, bend - f].map(|d| fraction * d);
        // Fade the reference out with zero slope as the elbow comes
        // within a single interval of the goal.
        let extension = ((f - bend) * ArmJoints::REACH_SCALE / MAX_STEP_RADIANS).min(1.0);
        let weight =
            (intervals - 1.0).powi(2) * extension * self.weight.pole.min(self.weight.wrist);
        Some((step, weight))
    }

    /// Fit a stop or a continuation of the last admitted segment to this
    /// observation. The forecast is a task reference, never a candidate pose.
    pub(super) fn predicted_wrist(
        &self,
        chain: &ArmChainBinding,
        current: ArmJoints,
        previous: ArmJoints,
        last: &Self,
    ) -> Option<Vec3> {
        let axis = self.view_axis?;
        let planar = |v: Vec3| v - axis * v.dot(axis);
        let origin = self.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let measured = self.wrist - origin;
        let last_ray = last.wrist - last.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let observed_step = self.observed_step(chain, last);
        let length = chain.rest.total_arm_length;

        // No directional evidence below the noise radius.
        if observed_step.length_squared() < (Self::NOISE_RADIUS * length).powi(2) {
            return None;
        }

        let project = ArmJoints::wrist_projection(chain);
        let start = project(current)?;
        // A contact can consume the previous step even while both targets
        // move outward. Recover only the missed part of that observation
        // while the wrist is still across the shoulder. Stop at the shoulder
        // line or on the first stationary / reversing sample.
        let outward = planar(Vec3::X * chain.side.outward_sign());
        let opening = outward.dot(observed_step);
        if opening > Self::NOISE_RADIUS * length {
            let missed = outward.dot(last_ray - start);
            let remaining = -outward.dot(measured);
            let recover = missed.min(opening).min(remaining).min(0.10 * length);
            if recover > 0.0 {
                let target = measured + outward * recover;
                return Some(origin + Self::wrist_ray(target, axis, length));
            }
        }

        // Predict only the swing, upper-arm rotation and elbow hinge. Wrist
        // and forearm rotations cannot move the end of the forearm.
        let coast = current.extrapolate(previous, 1.0);
        let forecast = project(coast)?;
        let velocity = planar(forecast - start);
        let error = planar(measured - start);
        // Least squares along the chord from hold to coast. A reversal
        // releases the old direction before any additional lead is applied.
        let speed2 = velocity.length_squared();
        let forward = velocity.dot(error).min(velocity.dot(observed_step));
        if forward <= 0.0 {
            return None;
        }
        let fraction = (forward / (speed2 + (Self::NOISE_RADIUS * length).powi(2))).min(1.0);
        let prediction = velocity * fraction;
        let innovation = error - prediction;
        // Limit the lead to motion the joints can sustain through both
        // following intervals. Check each prefix so a later acceleration
        // cannot hide a stop at a hinge limit or a reversal.
        let mut reachable = 1.0_f32;
        let mut next = coast;
        let mut ray = forecast;
        for ticks in [1.0, 2.0] {
            let from = next;
            for ((q, stop), start) in next
                .angles
                .iter_mut()
                .zip(coast.angles)
                .zip(current.angles)
                .take(4)
            {
                *q += (stop - start) * fraction;
            }
            next.bound();
            next.limit_step(from, MAX_STEP_RADIANS);
            let endpoint = project(next)?;
            if prediction.dot(endpoint - ray) <= 0.0 {
                return None;
            }
            let progress = prediction.dot(endpoint - forecast);
            reachable = reachable.min(progress / (ticks * prediction.length_squared()));
            ray = endpoint;
        }
        // The remaining distance along the tangent is already in the
        // target. Only the lateral residual should steer the prediction.
        // A large gap on either axis still reduces confidence in the lead.
        let lateral = innovation - velocity * (velocity.dot(innovation) / speed2);
        let uncertainty = innovation.length_squared() + 0.5 * prediction.length_squared();
        let gain = 1.0 / (1.0 + uncertainty / (0.10 * length).powi(2));
        let correction = (0.80 * reachable * prediction - 0.25 * fraction * lateral) * gain;
        Some(origin + Self::wrist_ray(measured + correction, axis, length))
    }

    /// Preserve the camera projection first, then spend the remaining reach on depth.
    pub(super) fn wrist_ray(ray: Vec3, axis: Vec3, reach: f32) -> Vec3 {
        let depth = ray.dot(axis);
        let plane = (ray - depth * axis).clamp_length_max(reach);
        let z = (reach * reach - plane.length_squared()).max(0.0).sqrt();
        plane + axis * depth.clamp(-z, z)
    }

    fn wrist_error(&self, chain: &ArmChainBinding, pose: &ArmCandidate) -> Vec3 {
        let scale = chain.rest.total_arm_length;
        let Some(axis) = self.view_axis else {
            return pose.wrist / scale - self.wrist / scale;
        };
        // A camera measures the wrist relative to its shoulder. Moving
        // the clavicle cannot correct a misplaced forearm in that image.
        let origin = self.shoulder.unwrap_or(chain.rest.upper_arm.position);
        let error = ((pose.wrist - pose.shoulder) - (self.wrist - origin)) / scale;
        // During a reach the wrist can choose a shorter route in depth.
        // This changes only the task, never the feasible joint domain.
        let depth = axis * error.dot(axis);
        let priority = self.reach_priority(chain);
        (error - depth) * self.screen_scale(chain) + depth * (1.0 - 0.5 * priority)
    }

    /// Resting targets share the moving shoulder origin. A wrist target alone
    /// lets the optimizer trade elbow flexion and wrist bend against reach.
    pub fn resting(chain: &ArmChainBinding, profile: crate::arm::ArmPoseProfile) -> Option<Self> {
        let target = crate::arm::default_arm_target(chain, profile).ok()?;
        let analytic =
            crate::arm::solve_two_bone_arm(crate::arm::ArmIkInput::from_chain(chain, target))
                .ok()?;
        let mut neutral = ArmJoints::from_solution(chain, analytic)?;
        neutral.rest_curl = profile.finger_curl_radians;
        let pose = neutral.forward(chain)?;
        let offset = pose.shoulder - chain.rest.upper_arm.position;
        let direction = (target.wrist - chain.rest.upper_arm.position).try_normalize()?;
        let palm = crate::arm::rest_palm_normal(chain).map(|_| PalmBasis {
            normal: Vec3::Z.cross(direction).normalize(),
            forward: direction,
        });
        Some(Self {
            previous: None,
            wrist: target.wrist + offset,
            view_axis: None,
            bend: None,
            elbow_plane: None,
            elbow: Some(analytic.elbow + offset),
            palm,
            shoulder: None,
            weight: vtuber_core::arm_tracking::ArmBlendWeight {
                wrist: 1.0,
                pole: 1.0,
                palm: 1.0,
                fingers: 0.0,
            },
            shoulder_weight: 0.0,
            neutral,
            neutral_girdle: None,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Problem<'a> {
    pub chains: [Option<&'a ArmChainBinding>; 2],
    pub goals: [Option<ArmGoal>; 2],
    pub geometry: &'a CollisionGeometry,
    pub body: &'a HashMap<Entity, BoneMotion>,
    pub body_curve: Option<&'a crate::upper_limb_body::BodyCurve>,
    /// World-length rounding allowance, scaled to this avatar's arm length.
    pub tolerance: f32,
}

#[derive(Clone, Copy)]
struct NeutralPose {
    wrist: Vec3,
    elbow: Vec3,
    palm: Option<PalmBasis>,
    shoulder_margins: crate::joint_limits::ShoulderMargins,
}

// A squared residual gives a cubic restoring force near the stop. It
// vanishes before reaching rest, even for asymmetric or short ranges.
// The band and stiffness are solver tuning, not anatomical limits.
fn end_range(margin: f32, band: f32) -> f64 {
    let band = band.clamp(0.0, 0.32);
    let compression = (band - margin).max(0.0);
    f64::from(4.0 * compression * compression)
}

fn joint_resistance(
    state: ArmJoints,
    rest: ArmJoints,
    margins: crate::joint_limits::ShoulderMargins,
    rest_margins: crate::joint_limits::ShoulderMargins,
) -> impl Iterator<Item = f64> {
    use vtuber_core::arm_tracking::WRIST_BEND_LIMIT_RAD;
    let [_, lift, axial, elbow, _, flex, dev, ..] = state.angles;
    let [_, rest_lift, rest_axial, _, _, rest_flex, rest_dev, ..] = rest.angles;
    // Above shoulder height raising the arm takes increasing effort.
    // Lowering it releases that cost immediately, without a velocity filter.
    let raised = (lift - rest_lift.max(std::f32::consts::FRAC_PI_2)).max(0.0);
    // Internal/external rotation moves the wrist around a bent elbow.
    // Prefer rest when the arm is straight and that observation is weak.
    let turn = axial - rest_axial;
    let twist = (0.08 + 0.32 * (1.0 - elbow.sin())) * turn
        + 0.40 * turn.signum() * (turn.abs() - 0.45).max(0.0).powi(2);
    let wrist = end_range(
        WRIST_BEND_LIMIT_RAD - flex.hypot(dev),
        0.4 * (WRIST_BEND_LIMIT_RAD - rest_flex.hypot(rest_dev)),
    );
    let shoulder = margins
        .into_iter()
        .zip(rest_margins)
        .map(|(m, n)| end_range(m, 0.8 * n));
    // The wrist cone already covers flexion. Deviation also has separate
    // radial and ulnar limits. Keep a fixed row count for the Jacobian.
    let hinges = state
        .angles
        .into_iter()
        .zip(rest.angles)
        .zip(crate::upper_limb::BOUNDS)
        .enumerate()
        .filter(|(i, _)| matches!(i, 2 | 3 | 4 | 6 | 7 | 8))
        .map(|(_, ((q, neutral), (min, max)))| {
            end_range(q - min, 0.4 * (neutral - min)) + end_range(max - q, 0.4 * (max - neutral))
        });
    [f64::from(0.65 * raised * raised), f64::from(twist), wrist]
        .into_iter()
        .chain(shoulder)
        .chain(hinges)
}

// A solve owns its neutral FK tasks; no cache survives a changed Problem.
struct PreparedProblem<'a> {
    problem: Problem<'a>,
    neutral: [Option<NeutralPose>; 2],
    #[cfg(test)]
    full_recomputation: bool,
    #[cfg(test)]
    whole_arm_differences: bool,
}

impl<'a> std::ops::Deref for PreparedProblem<'a> {
    type Target = Problem<'a>;

    fn deref(&self) -> &Self::Target {
        &self.problem
    }
}

/// Result of the current constrained upper-limb solve and transition.
#[derive(Component, Clone, Copy, Debug)]
pub enum SolveStatus {
    /// The search is in progress. Keep any previously admitted pose visible.
    Solving,
    /// A constraint-admissible pose; residual is the dimensionless task norm.
    Feasible {
        /// Dimensionless weighted observation residual.
        residual: f32,
        /// The local search reached its numerical stopping criterion.
        converged: bool,
    },
    /// No feasible candidate was found within the local solve budget.
    NoFeasibleSolution,
    /// Skeleton proxies could not be used for collision checks.
    InvalidGeometry(CollisionError),
    /// The current transition did not pass the continuous ROM/skin checks.
    BlockedPath,
}

#[derive(Clone, Debug)]
pub(crate) struct Evaluation {
    // Difference samples share the unchanged arm.
    pub arms: [Option<Arc<ArmCandidate>>; 2],
    pub clearance: f32,
    pub joint_margin: f32,
    pub error: f64,
    residuals: Vec<f64>,
    residual_counts: [usize; 2],
    constraints: Vec<f64>,
    contact_pairs: Vec<bool>,
}

impl Evaluation {
    fn arm_errors(&self) -> [f64; 2] {
        let mut residuals = self.residuals.as_slice();
        self.residual_counts.map(|count| {
            let Some((arm, rest)) = residuals.split_at_checked(count) else {
                return f64::INFINITY;
            };
            residuals = rest;
            arm.iter().map(|v| v * v).sum()
        })
    }

    pub(super) fn motion(&self, bone: Entity) -> Option<BoneMotion> {
        self.arms.iter().flatten().find_map(|arm| arm.motion_for(bone))
    }

    fn shoulder_constraints(&self) -> impl Iterator<Item = f64> + '_ {
        self.arms.iter().flatten().flat_map(|a| {
            a.joint_margins.map(|m| f64::from(m - 256.0 * f32::EPSILON))
        })
    }
}

impl<'a> Problem<'a> {
    fn forward_arms(
        &self,
        state: [Option<ArmJoints>; 2],
    ) -> Result<[Option<Arc<ArmCandidate>>; 2], CollisionError> {
        let mut arms = [None, None];
        for ((slot, chain), state) in arms.iter_mut().zip(self.chains).zip(state) {
            if let Some((chain, state)) = chain.zip(state) {
                let pose = state.forward(chain).ok_or(CollisionError::InvalidGeometry)?;
                *slot = Some(Arc::new(pose));
            }
        }
        Ok(arms)
    }

    /// Path samples and display do not score tasks or re-solve the neutral arms.
    pub(super) fn pose(&self, state: [Option<ArmJoints>; 2]) -> Result<Evaluation, CollisionError> {
        Ok(PreparedProblem::kinematic_evaluation(self.forward_arms(state)?, Vec::new(), [0; 2]))
    }

    fn prepare(&self) -> Result<PreparedProblem<'a>, CollisionError> {
        let mut problem = *self;
        let mut neutral = [None, None];
        for ((slot, chain), goal) in neutral.iter_mut().zip(self.chains).zip(&mut problem.goals) {
            if let Some((chain, goal)) = chain.zip(goal.as_mut()) {
                // Use a single direction test for the whole linearization.
                // Perturbing a joint must not switch task weights between
                // the two finite-difference samples.
                if let Some(motion) = &mut goal.previous {
                    let origin = goal.shoulder.unwrap_or(chain.rest.upper_arm.position);
                    let forward = ArmJoints::wrist_projection(chain)(motion.anchor)
                        .is_some_and(|ray| motion.wrist_step.dot(goal.wrist - origin - ray) > 0.0);
                    if !forward {
                        motion.wrist_step = Vec3::ZERO;
                        motion.lift = 0.0;
                    }
                }
                let pose = goal
                    .neutral
                    .forward(chain)
                    .ok_or(CollisionError::InvalidGeometry)?;
                *slot = Some(NeutralPose {
                    wrist: pose.wrist,
                    elbow: pose.elbow,
                    palm: pose.palm,
                    shoulder_margins: pose.joint_margins,
                });
            }
        }
        Ok(PreparedProblem {
            problem,
            neutral,
            #[cfg(test)]
            full_recomputation: false,
            #[cfg(test)]
            whole_arm_differences: false,
        })
    }

    pub(crate) fn kinematics(
        &self,
        state: [Option<ArmJoints>; 2],
    ) -> Result<Evaluation, CollisionError> {
        self.prepare()?.kinematics(state)
    }

    pub fn evaluate(&self, state: [Option<ArmJoints>; 2]) -> Result<Evaluation, CollisionError> {
        self.prepare()?.evaluate(state)
    }

    pub fn solve_neutral(
        &self,
        seed: [Option<ArmJoints>; 2],
    ) -> ([Option<ArmJoints>; 2], SolveStatus) {
        self.solve_at_resolution(seed, 96, 1.0e-4)
    }

    pub fn solve(
        &self,
        seed: [Option<ArmJoints>; 2],
        rounds: usize,
    ) -> ([Option<ArmJoints>; 2], SolveStatus) {
        self.solve_at_resolution(seed, rounds, 1.0e-3)
    }

    pub(super) async fn camera_step(
        &self,
        seed: [Option<ArmJoints>; 2],
        started: std::time::Instant,
    ) -> ([Option<ArmJoints>; 2], SolveStatus) {
        match self.prepare() {
            // Keep sub-milliradian camera steps visible instead of saving
            // them up for a larger correction several frames later.
            Ok(problem) => problem.iterate(seed, 1, 1.0e-4, Some(started)).await,
            Err(error) => (seed, SolveStatus::InvalidGeometry(error)),
        }
    }

    fn solve_at_resolution(
        &self,
        seed: [Option<ArmJoints>; 2],
        rounds: usize,
        angle_resolution: f32,
    ) -> ([Option<ArmJoints>; 2], SolveStatus) {
        match self.prepare() {
            Ok(problem) => problem.solve_at_resolution(seed, rounds, angle_resolution),
            Err(error) => (seed, SolveStatus::InvalidGeometry(error)),
        }
    }
}

impl PreparedProblem<'_> {
    pub(crate) fn kinematics(
        &self,
        state: [Option<ArmJoints>; 2],
    ) -> Result<Evaluation, CollisionError> {
        self.kinematics_near(state, None)
    }

    fn arm_residuals(
        &self,
        side: usize,
        chain: &ArmChainBinding,
        state: ArmJoints,
        pose: &ArmCandidate,
        reference: Option<&ArmCandidate>,
        residuals: &mut Vec<f64>,
    ) -> Result<(), CollisionError> {
        let goal = self.goals.get(side).copied().flatten();
        let reference_palm = reference.and_then(|arm| arm.palm);
        let palm_error_for_target = |wanted| {
            let current = pose.palm?;
            match reference_palm {
                Some(reference) => crate::tracked_arm::palm_orientation_error_near_reference(
                    chain, current, wanted, reference,
                ),
                None => crate::tracked_arm::palm_orientation_error(chain, current, wanted),
            }
        };
        if let Some(goal) = goal {
            let scale = chain.rest.total_arm_length;
            let mut distance = |a: Vec3, b: Vec3, weight: f32| {
                residuals.extend(((a - b) * weight.sqrt()).to_array().map(f64::from))
            };
            distance(goal.wrist_error(chain, pose), Vec3::ZERO, goal.weight.wrist);
            let palm = goal.palm.and_then(palm_error_for_target);
            if goal.view_axis.is_some() {
                // Fixed camera rows: wrist position, palm rotation, elbow.
                // Both landmarks are displacements from the same shoulder.
                distance(
                    palm.unwrap_or_default() / scale,
                    Vec3::ZERO,
                    goal.weight.palm,
                );
                if let Some(elbow) = goal.elbow {
                    let origin = goal.shoulder.unwrap_or(chain.rest.upper_arm.position);
                    distance(
                        (pose.elbow - pose.shoulder) / scale,
                        (elbow - origin) / scale,
                        (6.0 - 2.5 * goal.reach_priority(chain)) * goal.weight.pole,
                    );
                } else {
                    distance(Vec3::ZERO, Vec3::ZERO, 0.0);
                }
            } else {
                if let Some(elbow) = goal.elbow {
                    distance(pose.elbow / scale, elbow / scale, goal.weight.pole);
                }
                if let Some(error) = palm {
                    distance(error / scale, Vec3::ZERO, goal.weight.palm);
                }
            }
            if let Some(shoulder) = goal.shoulder {
                distance(
                    pose.shoulder / scale,
                    shoulder / scale,
                    goal.shoulder_weight,
                );
            }
            // A missing channel returns to the neutral FK task. Solve it
            // before the path update; do not re-IK a damped Cartesian
            // wrist or penalize every unobserved joint as a measurement.
            let neutral = self
                .neutral
                .get(side)
                .copied()
                .flatten()
                .ok_or(CollisionError::InvalidGeometry)?;
            distance(
                pose.wrist / scale,
                neutral.wrist / scale,
                1.0 - goal.weight.wrist,
            );
            // Startup uses the explicit profile goals above. Only after
            // admission do missing channels return to the solved neutral
            // FK, rather than the bounded analytic starting point.
            if goal.neutral_girdle.is_some() {
                distance(
                    pose.elbow / scale,
                    neutral.elbow / scale,
                    1.0 - goal.weight.pole,
                );
            }
            // Once the entire arm is unobserved, recover its neutral palm
            // as well as elbow/wrist positions. Position-only recovery
            // leaves humeral axial rotation undetermined on a straight arm.
            let unobserved = 1.0
                - goal
                    .weight
                    .wrist
                    .max(goal.weight.pole)
                    .max(goal.weight.palm);
            if let Some(error) = neutral.palm.and_then(palm_error_for_target) {
                distance(error / scale, Vec3::ZERO, unobserved);
            }
            // A resting profile must move the arm to clear the body, not
            // bend the wrist or twist the humerus to keep pursuing its
            // unreachable Cartesian wrist. Preserve the neutral joint
            // articulation while resolving startup contacts.
            if goal.neutral_girdle.is_none() {
                residuals.extend(
                    state
                        .angles
                        .iter()
                        .zip(goal.neutral.angles)
                        .skip(2)
                        .take(2)
                        .map(|(q, neutral)| f64::from(q - neutral)),
                );
            }
            // Missing palm orientation returns only radioulnar/wrist
            // articulation to rest. A neutral world-space palm would
            // falsely oppose an observed arm lift or thorax rotation.
            // Measure the opposing wrist residual on the same lever as the
            // observed rotation. Otherwise one radian of rest error costs
            // an entire arm length and overwhelms a partial palm observation.
            let rest_scale = if goal.neutral_girdle.is_some() && goal.palm.is_some() {
                crate::tracked_arm::palm_length(chain).map_or(1.0, |palm| palm / scale)
            } else {
                1.0
            };
            residuals.extend(
                state
                    .angles
                    .iter()
                    .zip(goal.neutral.angles)
                    .skip(4)
                    .take(3)
                    .map(|(q, neutral)| {
                        let weight = if goal.neutral_girdle.is_none() {
                            1.0
                        } else {
                            1.0 - goal.weight.palm
                        };
                        f64::from((q - neutral) * rest_scale * weight.sqrt())
                    }),
            );
            // Unobserved SC motion is estimated from the published
            // rhythm. This is a model prior, not a measured scapula pose.
            let [p, e, _, _, _, _, _, protract, elevate] = state.angles;
            if goal.view_axis.is_some() {
                residuals.extend(joint_resistance(
                    state,
                    goal.neutral,
                    pose.joint_margins,
                    neutral.shoulder_margins,
                ));
                let [_, _, _, elbow, roll, flex, dev, ..] = state.angles;
                if let Some((plane, lever)) = goal.elbow_plane {
                    // Near arm-down the position Jacobian loses the plane
                    // direction. Guide it from the elbow before lifting again.
                    let error = p - plane;
                    // When the elbow comes across the torso, borrow the
                    // horizontal lever of the *next* lift at the lower pole.
                    // The guidance fades before the arm reaches shoulder level.
                    let inward = (plane - std::f32::consts::FRAC_PI_4).clamp(0.0, 1.0);
                    let guide = lever.max(inward * (0.85 - e).max(0.0));
                    let weight = goal.weight.pole.sqrt();
                    residuals.push(f64::from(0.65 * guide * error * error.abs() * weight));
                    // At zero elevation a change of plane cannot move the
                    // elbow. Once the observed elbow is across the shoulder,
                    // keep some of its lever through the turn. This cost
                    // vanishes for an arm hanging at the side.
                    let across = (plane - std::f32::consts::FRAC_PI_2).max(0.0);
                    let lift = (0.4 * across).min(lever);
                    residuals.push(f64::from(5.0 * (lift - e).max(0.0) * weight));
                }
                if let Some(bend) = goal.bend {
                    // Only resist excess folding from foreshortening. Close
                    // to the measured bend the two position tasks already
                    // carry this information, including their correlated noise.
                    let confidence = goal.weight.pole.min(goal.weight.wrist);
                    let excess = (elbow - bend - 0.15).max(0.0);
                    residuals.push(f64::from(excess * confidence.sqrt()));
                }
                residuals.extend([0.1 * roll, 0.15 * flex, 0.15 * dev].map(f64::from));
            }
            let [rp, re, ..] = crate::girdle::rhythm(p, e);
            let Vec2 { x: np, y: ne } = goal.neutral_girdle.unwrap_or(Vec2::new(rp, re));
            let observed = if goal.view_axis.is_some() {
                goal.weight.pole
            } else {
                goal.weight
                    .wrist
                    .max(goal.weight.pole)
                    .max(goal.weight.palm)
            };
            residuals.extend(
                [
                    protract - (np + observed * (rp - np)),
                    elevate - (ne + observed * (re - ne)),
                ]
                .map(|v| {
                    // A tracked shoulder centre cannot determine both SC
                    // rotations. Retain coupling to the humeral rhythm.
                    let authority = if goal.view_axis.is_some() { 0.5 } else { 1.0 };
                    f64::from(v * (1.0 - authority * goal.shoulder_weight).sqrt())
                }),
            );
        }
        Ok(())
    }

    fn kinematics_near(
        &self,
        state: [Option<ArmJoints>; 2],
        reference: Option<&Evaluation>,
    ) -> Result<Evaluation, CollisionError> {
        #[cfg(test)]
        if self.full_recomputation {
            return tests::uncached_kinematics_near(&self.problem, state, reference);
        }
        let arms = self.forward_arms(state)?;
        self.residuals_near(state, arms, reference)
    }

    fn residuals_near(
        &self,
        state: [Option<ArmJoints>; 2],
        arms: [Option<Arc<ArmCandidate>>; 2],
        reference: Option<&Evaluation>,
    ) -> Result<Evaluation, CollisionError> {
        let mut residuals = Vec::with_capacity(2 * 80);
        let mut residual_counts = [0; 2];
        for (side, ((chain, state), pose)) in
            self.chains.into_iter().zip(state).zip(&arms).enumerate()
        {
            if let Some(((chain, state), pose)) = chain.zip(state).zip(pose.as_deref()) {
                let start = residuals.len();
                self.arm_residuals(
                    side,
                    chain,
                    state,
                    pose,
                    reference
                        .and_then(|r| r.arms.get(side))
                        .and_then(Option::as_deref),
                    &mut residuals,
                )?;
                if let Some(count) = residual_counts.get_mut(side) {
                    *count = residuals.len() - start;
                }
            }
        }
        Ok(Self::kinematic_evaluation(arms, residuals, residual_counts))
    }

    fn kinematic_evaluation(
        arms: [Option<Arc<ArmCandidate>>; 2],
        residuals: Vec<f64>,
        residual_counts: [usize; 2],
    ) -> Evaluation {
        let joint_margin = arms
            .iter()
            .flatten()
            .map(|a| a.joint_margin)
            .fold(f32::INFINITY, f32::min);
        let error = residuals.iter().map(|v| v * v).sum();
        Evaluation {
            arms,
            clearance: f32::INFINITY,
            joint_margin,
            error,
            residuals,
            residual_counts,
            constraints: Vec::new(),
            contact_pairs: Vec::new(),
        }
    }

    fn differential_kinematics(
        &self,
        state: [Option<ArmJoints>; 2],
        side: usize,
        reference: &Evaluation,
    ) -> Result<Evaluation, CollisionError> {
        #[cfg(test)]
        if self.full_recomputation {
            return tests::uncached_kinematics_near(&self.problem, state, Some(reference));
        }
        #[cfg(test)]
        if self.whole_arm_differences {
            return self.kinematics_near(state, Some(reference));
        }
        let chain = self
            .chains
            .get(side)
            .copied()
            .flatten()
            .ok_or(CollisionError::InvalidGeometry)?;
        let state = state
            .get(side)
            .copied()
            .flatten()
            .ok_or(CollisionError::InvalidGeometry)?;
        let pose = state
            .forward(chain)
            .ok_or(CollisionError::InvalidGeometry)?;
        // On the unchanged arm, current and reference palms coincide, so the
        // near-reference branch has the same residual as the admitted evaluation.
        let mut residuals = Vec::with_capacity(reference.residuals.len());
        let mut residual_counts = reference.residual_counts;
        let mut start = 0;
        for (i, count) in reference.residual_counts.into_iter().enumerate() {
            if i == side {
                self.arm_residuals(
                    side,
                    chain,
                    state,
                    &pose,
                    reference.arms.get(side).and_then(Option::as_deref),
                    &mut residuals,
                )?;
                if let Some(count) = residual_counts.get_mut(i) {
                    *count = residuals.len() - start;
                }
            } else {
                residuals.extend(
                    reference
                        .residuals
                        .get(start..start + count)
                        .ok_or(CollisionError::InvalidGeometry)?,
                );
            }
            start += count;
        }
        let mut pose = Some(Arc::new(pose));
        let arms = std::array::from_fn(|i| {
            if i == side {
                pose.take()
            } else {
                reference.arms.get(i).cloned().flatten()
            }
        });
        Ok(Self::kinematic_evaluation(arms, residuals, residual_counts))
    }

    pub fn evaluate(&self, state: [Option<ArmJoints>; 2]) -> Result<Evaluation, CollisionError> {
        self.evaluate_geometry(self.kinematics(state)?)
    }

    fn contact_constraint(&self, separation: f32, length: f32) -> f64 {
        f64::from((separation - self.contact_offset() - 4.0 * self.tolerance) / length)
    }

    fn evaluate_geometry(
        &self,
        mut evaluation: Evaluation,
    ) -> Result<Evaluation, CollisionError> {
        let length = self
            .chains
            .into_iter()
            .flatten()
            .map(|c| c.rest.total_arm_length)
            .fold(0.0_f32, f32::max);
        // A camera step can close a gap much larger than the difference
        // stencil. Include nearby contact normals while the arms can still
        // steer around each other, before line search shortens both steps.
        let lookahead = if self.goals.iter().flatten().any(|g| g.view_axis.is_some()) {
            0.08
        } else {
            f32::EPSILON.cbrt()
        };
        let (margins, active) = self.geometry.solver_margins(
            |bone| evaluation.motion(bone).or_else(|| self.body.get(&bone).copied()),
            self.contact_offset() + length * lookahead,
        )?;
        evaluation.clearance = margins.iter().copied().fold(f32::INFINITY, f32::min);
        let mut constraints = Vec::with_capacity(margins.len() + 2 * crate::joint_limits::SHOULDER_MARGINS);
        // Solve on the positive side of the same rounding allowance used
        // by path admission. Spending that allowance as penetration here
        // leaves no representable interval for the next contact motion.
        constraints.extend(margins.into_iter().zip(&active).map(|(m, active)| {
            if *active { self.contact_constraint(m, length) } else { 1.0 }
        }));
        evaluation.contact_pairs = active;
        // Keep each plane's derivative, including where two facets meet.
        constraints.extend(evaluation.shoulder_constraints());
        evaluation.constraints = constraints;
        Ok(evaluation)
    }

    fn linearize(
        &self,
        current: [Option<ArmJoints>; 2],
        evaluation: &Evaluation,
    ) -> Option<Linearization> {
        use nalgebra::DMatrix;
        let mut linearization = Linearization {
            tasks: DMatrix::zeros(evaluation.residuals.len(), 18),
            constraints: DMatrix::zeros(evaluation.constraints.len(), 18),
        };
        let pool = bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        // A coasting arm has no observation rows. Keep its FK and contact
        // constraints, and only differentiate it if feasibility needs repair.
        let restoring = evaluation.constraints.iter().any(|c| *c < 0.0);
        let columns = linearization
            .tasks
            .column_iter_mut()
            .zip(linearization.constraints.column_iter_mut())
            .enumerate()
            .filter(|(index, _)| {
                restoring || self.goals.get(index / 9).is_some_and(Option::is_some)
            });
        let column = |index, tasks: &mut [f64], constraints: &mut [f64]| {
            self.linearize_column(current, evaluation, index, tasks, constraints)
        };
        // The desktop's three-core configuration has one async worker.
        // It already owns this solve. Write directly into the disjoint
        // columns there, without enqueuing and joining 18 further tasks.
        if pool.thread_num() == 1 {
            for (index, (mut tasks, mut constraints)) in columns {
                column(index, tasks.as_mut_slice(), constraints.as_mut_slice())?;
            }
        } else {
            let results = pool.scope(|scope| {
                for (index, (mut tasks, mut constraints)) in columns {
                    scope.spawn(async move {
                        column(index, tasks.as_mut_slice(), constraints.as_mut_slice())
                    });
                }
            });
            for result in results {
                result?;
            }
        }
        Some(linearization)
    }

    fn camera_arm(&self, side: usize) -> bool {
        self.goals
            .get(side)
            .is_some_and(|g| g.is_some_and(|g| g.view_axis.is_some()))
    }

    fn limit_camera_step(&self, side: usize, arm: &mut ArmJoints, start: ArmJoints) {
        if let Some((goal, chain)) = self
            .goals
            .get(side)
            .and_then(Option::as_ref)
            .zip(self.chains.get(side).copied().flatten())
            && goal.view_axis.is_some()
        {
            arm.limit_reach(start, MAX_STEP_RADIANS, goal.reach_priority(chain));
        }
    }

    fn linearize_column(
        &self,
        current: [Option<ArmJoints>; 2],
        evaluation: &Evaluation,
        index: usize,
        task_column: &mut [f64],
        constraint_column: &mut [f64],
    ) -> Option<()> {
        let h = f32::EPSILON.cbrt();
        let mut minus = current;
        let mut plus = current;
        let change = |state: &mut [Option<ArmJoints>; 2], delta: f32| -> Option<f32> {
            if matches!(index % 9, 5 | 6)
                && evaluation.arms.get(index / 9)?.as_ref()?.palm.is_none()
            {
                return None;
            }
            let arm = state.get_mut(index / 9)?.as_mut()?;
            *arm.angles.get_mut(index % 9)? += delta;
            arm.bound();
            arm.angles.get(index % 9).copied()
        };
        let span = change(&mut plus, h)
            .zip(change(&mut minus, -h))
            .map(|(a, b)| a - b);
        if let Some(span) = span.filter(|v| *v > 0.0) {
            let a = self
                .differential_kinematics(minus, index / 9, evaluation)
                .ok()?;
            let b = self
                .differential_kinematics(plus, index / 9, evaluation)
                .ok()?;
            let (contacts, shoulders) =
                constraint_column.split_at_mut_checked(evaluation.contact_pairs.len())?;
            if evaluation.contact_pairs.contains(&true) {
                let length = self.chains.into_iter().flatten()
                    .map(|chain| chain.rest.total_arm_length).fold(0.0_f32, f32::max);
                self.geometry.differential_margins(
                    &evaluation.contact_pairs,
                    |bone| {
                        let motion = |sample: &Evaluation| {
                            sample.motion(bone).or_else(|| self.body.get(&bone).copied())
                        };
                        Some([motion(&a)?, motion(&b)?])
                    },
                    contacts,
                    |lo, hi| {
                        (self.contact_constraint(hi, length) - self.contact_constraint(lo, length))
                            / f64::from(span)
                    },
                ).ok()?;
            }
            for (slot, (a, b)) in task_column
                .iter_mut()
                .zip(a.residuals.iter().zip(&b.residuals))
            {
                *slot = (b - a) / f64::from(span);
            }
            if self.camera_arm(index / 9) {
                // Palm orientation drives only forearm roll and wrist axes.
                // Conversely the small radius offset must not turn wrist
                // position noise into pronation. Keep the full contact Jacobian.
                let start: usize = evaluation.residual_counts.iter().take(index / 9).sum();
                let skip = if matches!(index % 9, 4..=6) { 0 } else { 3 };
                task_column
                    .get_mut(start + skip..start + skip + 3)?
                    .fill(0.0);
            }
            for (slot, (a, b)) in shoulders
                .iter_mut()
                .zip(a.shoulder_constraints().zip(b.shoulder_constraints()))
            {
                *slot = (b - a) / f64::from(span);
            }
        }
        Some(())
    }

    // Gauss-Newton SQP: constraint restoration minimizes only negative
    // margins; once feasible, the QP improves tasks inside the linear domain.
    fn step(
        &self,
        current: [Option<ArmJoints>; 2],
        evaluation: &Evaluation,
        linearization: &Linearization,
        trust: f32,
    ) -> Option<[f32; 18]> {
        use nalgebra::{DMatrix, DVector};
        let a = &linearization.constraints;
        let restoring = evaluation.constraints.iter().any(|c| *c < 0.0);
        let restoration;
        let (j, mut r) = if restoring {
            let rows: Vec<_> = evaluation
                .constraints
                .iter()
                .enumerate()
                .filter(|(_, c)| **c < 0.0)
                .collect();
            restoration = DMatrix::from_fn(rows.len(), 18, |i, k| {
                rows.get(i)
                    .and_then(|(row, _)| a.get((*row, k)))
                    .copied()
                    .unwrap_or(0.0)
            });
            (
                &restoration,
                // Restore into the numerical interior. Aiming exactly at
                // zero can round to the same violating f32 pose forever.
                DVector::from_iterator(
                    rows.len(),
                    rows.iter()
                        .map(|(_, c)| **c - 64.0 * f64::from(f32::EPSILON)),
                ),
            )
        } else {
            (
                &linearization.tasks,
                DVector::from_column_slice(&evaluation.residuals),
            )
        };
        // For admitted poses, regularize the next task step more strongly to
        // attenuate changes along weakly observed directions. Startup and contact
        // restoration keep the smaller term. The penalty applies to this step,
        // not displacement from a fixed pose; feasibility and the numerical
        // stopping threshold still determine the result.
        let damping = if !restoring
            && self
                .goals
                .iter()
                .flatten()
                .any(|g| g.neutral_girdle.is_some())
        {
            1.0e-2
        } else {
            1.0e-4
        };
        let mut hessian = j.tr_mul(j);
        let mut scales = [1.0_f32; 18];
        let mut penalties = [damping; 18];
        let mut drive = [0.0; 18];
        let mut row = 0;
        for (side, count) in evaluation.residual_counts.into_iter().enumerate() {
            if !restoring && count > 0 && self.camera_arm(side) {
                // The first three residuals per arm are the normalized wrist
                // error. Penalize their combined displacement J*dq so that
                // simultaneous shoulder and elbow turns cannot add a spike.
                let wrist_error: f64 = evaluation
                    .residuals
                    .get(row..row + 3)?
                    .iter()
                    .map(|v| v * v)
                    .sum();
                let start = side * 9;
                let arm = current.get(side)?.as_ref()?;
                // The same task Jacobian maps the last admitted joint step
                // into a wrist tangent. Penalize changes of that velocity
                // during a sweep, never extrapolate through a reversal.
                let goal = self.goals.get(side)?.as_ref()?;
                let chain = self.chains.get(side)?.as_ref()?;
                let previous = goal.previous.map(|motion| {
                    (
                        motion.anchor,
                        goal.wrist_drive(chain, motion.wrist_step).to_array(),
                    )
                });
                // The cost is in squared, weighted arm lengths. Brake small
                // innovations, but release the old tangent as soon as a new
                // reach is resolved, including the first uncrossing step.
                let quiet = 1.0 / (1.0 + (wrist_error / 0.065).powi(2));
                let damping = 0.70 * quiet;
                for (axis, derivative) in j.row_iter().skip(row).take(3).enumerate() {
                    let mut resistance = damping;
                    if let Some((prior, advance)) = previous {
                        let velocity: f64 = derivative
                            .iter()
                            .skip(start)
                            .zip(arm.angles.into_iter().zip(prior.angles))
                            .map(|(slope, (to, from))| slope * f64::from(to - from))
                            .sum();
                        let error = r.get_mut(row + axis)?;
                        // A stationary component must also brake as the
                        // target approaches. Never make it change sign.
                        let inertia = 0.5 / (1.0 + 4.0 * wrist_error) + 1.15 * quiet;
                        // After a speed limit or contact the last step may
                        // have been almost zero. Track the moving target's
                        // velocity too, without adding the two velocities.
                        let measured = f64::from(*advance.get(axis)?);
                        let toward = |v: f64| (-error.signum() * v).max(0.0);
                        let requested = toward(measured).min(error.abs());
                        // A returning wrist has no useful velocity history.
                        // Release damping only along the observed correction.
                        // Retain it on stationary axes and brake against the
                        // remaining error before the wrist reaches the goal.
                        let release = requested / (requested + 0.10);
                        resistance *= 1.0 - release;
                        let inertia = if velocity * measured < 0.0 {
                            inertia * (1.0 - release)
                        } else {
                            inertia
                        };
                        resistance += inertia;
                        let speed = toward(velocity).max(requested).min(error.abs());
                        *error += inertia * error.signum() * speed;
                    }
                    let column = derivative.transpose();
                    hessian.ger(resistance, &column, &column, 1.0);
                }
                // Dampen the proximal joints independently of palm rotation.
                *scales.get_mut(start)? = arm.plane_scale();
                let priority = goal.reach_priority(chain);
                let scale = ArmJoints::reach_scale(priority);
                *scales.get_mut(start + 1)? = scale;
                *scales.get_mut(start + 3)? = scale;
                // Resist changing the upper-arm direction for a quiet elbow.
                // A deliberate elbow displacement releases that resistance.
                let elbow_error: f64 = evaluation
                    .residuals
                    .get(row + 6..row + 9)?
                    .iter()
                    .map(|v| v * v)
                    .sum();
                // Let the pole approach its observation over a longer
                // interval. The wrist keeps the full projected displacement.
                // Both tasks still share the same constrained FK step.
                for offset in 6..9 {
                    *r.get_mut(row + offset)? *= 1.0 - 0.5 * f64::from(priority);
                }
                let proximal = 0.10 + 6.0 / (1.0 + (elbow_error / 0.015).powi(2));
                penalties.get_mut(start..start + 2)?.fill(proximal);
                *penalties.get_mut(start + 2)? = 0.14;
                // Keep this resistance through the intervening display
                // tick even when there is no new wrist measurement.
                let extended = f64::from(goal.extension(chain));
                *penalties.get_mut(start + 3)? =
                    0.10 + f64::from(priority) + 12.0 * extended * (1.0 - quiet);
                penalties.get_mut(start + 7..start + 9)?.fill(0.5);
                if let Some(turn) = goal.turn_before_crossing(chain, *arm) {
                    // Guide the swing plane, leaving elevation and the hinge
                    // free. The ordinary sweep still has to clear both arms.
                    let w = f64::from(6.0 * goal.weight.pole.min(goal.weight.wrist));
                    *penalties.get_mut(start)? += w;
                    *drive.get_mut(start)? += w * f64::from(turn);
                }
                if let Some((step, weight)) = goal.swing_step(chain, *arm) {
                    // Add ||dq - step||² to the QP only. The original FK
                    // objective still has to improve for a step to be used.
                    for (axis, delta) in [0, 1, 3].into_iter().zip(step) {
                        let i = start + axis;
                        let w = f64::from(16.0 * weight);
                        *penalties.get_mut(i)? += w;
                        *drive.get_mut(i)? += w * f64::from(delta);
                    }
                    // An elbow observation alone must not pull up a
                    // folding arm during a crossing. Reserve lift only
                    // within an already coordinated extension.
                    if let Some(motion) = goal.previous {
                        let [_, elevation, ..] = arm.angles;
                        let budget = MAX_STEP_RADIANS / ArmJoints::REACH_SCALE;
                        let required = (motion.lift - elevation).clamp(0.0, budget);
                        // A soft objective inside the existing constrained solve.
                        // Fade out as the projected lift comes back within reach.
                        let w = f64::from(16.0 * goal.weight.pole * (required / budget).powi(2));
                        *penalties.get_mut(start + 1)? += w;
                        *drive.get_mut(start + 1)? += w * f64::from(required);
                    }
                }
            }
            row += count;
        }
        let mut linear = j.tr_mul(&r);
        for (i, ((penalty, scale), force)) in
            penalties.into_iter().zip(scales).zip(drive).enumerate()
        {
            let scale2 = f64::from(scale).powi(2);
            *hessian.get_mut((i, i))? += penalty * scale2;
            *linear.get_mut(i)? -= force * scale2;
        }
        let capacity = 36 + if restoring { 0 } else { evaluation.constraints.len() };
        let mut rows = Vec::<[f64; 18]>::with_capacity(capacity);
        let mut margins = Vec::with_capacity(capacity);
        let mut limits = [(0.0, 0.0); 18];
        for (index, limit) in limits.iter_mut().enumerate() {
            let trust = trust / *scales.get(index)?;
            let (lo, hi) = current
                .get(index / 9)
                .copied()
                .flatten()
                .map(|state| {
                    let q = state.angles.get(index % 9).copied().unwrap_or(0.0);
                    let (min, max) = crate::upper_limb::BOUNDS
                        .get(index % 9)
                        .copied()
                        .unwrap_or((q, q));
                    if matches!(index % 9, 5 | 6)
                        && evaluation
                            .arms
                            .get(index / 9)
                            .and_then(Option::as_ref)
                            .is_none_or(|a| a.palm.is_none())
                    {
                        (0.0, 0.0)
                    } else {
                        ((q - min).min(trust), (max - q).min(trust))
                    }
                })
                .unwrap_or((0.0, 0.0));
            *limit = (f64::from(lo), f64::from(hi));
        }
        if !restoring {
            let camera = self.goals.iter().flatten().any(|g| g.view_axis.is_some());
            for (i, c) in evaluation.constraints.iter().enumerate() {
                let row = std::array::from_fn(|k| a.get((i, k)).copied().unwrap_or(0.0));
                // Support of the joint box in the closing direction. A
                // linearized facet beyond this distance can never bind.
                // The nonlinear endpoint and sweep still test every facet.
                let closure: f64 = row
                    .iter()
                    .zip(limits)
                    .map(
                        |(&slope, (lo, hi))| {
                            if slope > 0.0 { slope * lo } else { -slope * hi }
                        },
                    )
                    .sum();
                let reserve = if camera && i < evaluation.contact_pairs.len() {
                    (0.5 * c).min(0.012)
                } else {
                    0.0
                };
                let margin = c - reserve;
                if closure > margin {
                    rows.push(row);
                    margins.push(margin);
                }
            }
        }
        for (index, (lo, hi)) in limits.into_iter().enumerate() {
            let mut row = [0.0; 18];
            *row.get_mut(index)? = 1.0;
            rows.push(row);
            margins.push(lo);
            *row.get_mut(index)? = -1.0;
            rows.push(row);
            margins.push(hi);
        }
        quadratic_step(hessian, linear, &rows, &margins)
    }

    fn score(&self, evaluation: &Evaluation) -> (f64, f64) {
        (
            evaluation
                .constraints
                .iter()
                .map(|c| c.min(0.0).powi(2))
                .sum(),
            evaluation.error,
        )
    }

    fn solve_at_resolution(
        &self,
        seed: [Option<ArmJoints>; 2],
        rounds: usize,
        angle_resolution: f32,
    ) -> ([Option<ArmJoints>; 2], SolveStatus) {
        bevy::tasks::futures_lite::future::block_on(self.iterate(
            seed,
            rounds,
            angle_resolution,
            None,
        ))
    }

    async fn iterate(
        &self,
        seed: [Option<ArmJoints>; 2],
        rounds: usize,
        angle_resolution: f32,
        mut local: Option<std::time::Instant>,
    ) -> ([Option<ArmJoints>; 2], SolveStatus) {
        let mut current = seed;
        let mut evaluation = match self.evaluate(current) {
            Ok(v) => v,
            Err(e) => return (current, SolveStatus::InvalidGeometry(e)),
        };
        let mut trust = MAX_STEP_RADIANS;
        let mut converged = false;
        let mut accepted_steps = 0;
        let mut restoration_steps = 0;
        let mut linearization = None;
        // Tracking stops at about 0.057 degrees; the cached neutral pose
        // retains its original 0.006-degree solve so its IK branch does not
        // change. Feasibility/ROM and the derivative stencil stay unchanged.
        // Failed proposals contract trust until its numerical stopping
        // threshold. Only accepted improvements spend the work budget.
        // Moving skin/body inputs can put the previous pose just outside the
        // numerical interior. Finish that restoration before spending the
        // observation-step budget; otherwise one arm's contact correction can
        // starve both arms' tracking on every live update. Restoration has the
        // same 96-iteration work limit as the existing neutral solve.
        while accepted_steps < rounds && restoration_steps < 96 {
            let within_numeric_margin = evaluation.constraints.iter().all(|c| *c >= 0.0);
            // The frame thread owns at most one linearization. Restoration
            // and trust-region retries continue from this exact pose.
            if local.is_some() && (!within_numeric_margin || linearization.is_some()) {
                local = None;
                bevy::tasks::futures_lite::future::yield_now().await;
            }
            if within_numeric_margin && evaluation.error <= f64::from(f32::EPSILON).powi(2) {
                converged = true;
                break;
            }
            // A rejected proposal changes only the trust radius. The current
            // pose and its derivatives are identical until a step is accepted.
            if linearization.is_none() {
                linearization = self.linearize(current, &evaluation);
            }
            let Some(linearized) = linearization.as_ref() else {
                break;
            };
            let Some(delta) = self.step(current, &evaluation, linearized, trust) else {
                break;
            };
            let magnitude = delta.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
            if magnitude <= angle_resolution && within_numeric_margin {
                converged = true;
                break;
            }
            let mut accepted = false;
            let camera = within_numeric_margin && (self.camera_arm(0) || self.camera_arm(1));
            let mut scales = [1.0_f32; 2];
            for _ in 0..12 {
                if local.is_some_and(|t| t.elapsed() >= std::time::Duration::from_millis(1)) {
                    local = None;
                    bevy::tasks::futures_lite::future::yield_now().await;
                }
                let mut proposal = current;
                for (side, (arm, scale)) in proposal.iter_mut().zip(scales).enumerate() {
                    if let Some(arm) = arm {
                        let start = *arm;
                        for (i, q) in arm.angles.iter_mut().enumerate() {
                            *q += delta.get(side * 9 + i).copied().unwrap_or(0.0) * scale;
                        }
                        arm.bound();
                        // Simultaneous changes can exceed one camera interval
                        // even when each coordinate is inside its trust box.
                        // Limit that arm before FK so the other arm need not
                        // wait for it. Contacts and ROM are still tested below.
                        if within_numeric_margin {
                            self.limit_camera_step(side, arm, start);
                        }
                    }
                }
                // With a feasible incumbent, a proposal whose FK task error
                // is not lower cannot be accepted or receive an SOC. Avoid
                // rebuilding and clipping its collision geometry at all.
                let attempt = self.kinematics(proposal);
                let mut reduce = [false; 2];
                if camera && let Ok(candidate) = &attempt {
                    // If just one direction is uphill, keep the other arm's
                    // interval. A coupled contact still gets a bilateral step.
                    if candidate.error >= evaluation.error {
                        for ((reduce, error), old) in reduce
                            .iter_mut()
                            .zip(candidate.arm_errors())
                            .zip(evaluation.arm_errors())
                        {
                            *reduce = error > old;
                        }
                    }
                }
                if let Ok(candidate) = attempt
                    && (!within_numeric_margin || candidate.error < evaluation.error)
                    && let Ok(mut candidate) = self.evaluate_geometry(candidate)
                {
                    // A tangent QP step can leave a curved constraint by
                    // O(step²). Correct that normal error with the same
                    // Jacobian before shortening the step (Maratos SOC).
                    // Only the fully reevaluated feasible candidate is kept.
                    if within_numeric_margin
                        && candidate.error < evaluation.error
                        && candidate.constraints.iter().any(|c| *c < 0.0)
                        && let Some(correction) =
                            second_order_correction(&linearized.constraints, &candidate.constraints)
                        && correction
                            .iter()
                            .zip(scales.into_iter().flat_map(|s| [s; 9]))
                            .all(|(c, scale)| c.abs() <= magnitude * scale)
                    {
                        let mut corrected = proposal;
                        for (side, arm) in corrected.iter_mut().enumerate() {
                            if let Some(arm) = arm {
                                for (i, q) in arm.angles.iter_mut().enumerate() {
                                    *q += correction.get(side * 9 + i).copied().unwrap_or(0.0);
                                }
                                arm.bound();
                                if let Some(start) = current.get(side).copied().flatten() {
                                    self.limit_camera_step(side, arm, start);
                                }
                            }
                        }
                        if let Ok(v) = self.evaluate(corrected)
                            && self.score(&v) < self.score(&candidate)
                        {
                            proposal = corrected;
                            candidate = v;
                        }
                    }
                    if self.score(&candidate) < self.score(&evaluation) {
                        current = proposal;
                        evaluation = candidate;
                        accepted = true;
                        break;
                    }
                    if camera {
                        // Only shorten arms closing an offending constraint.
                        // A separating arm can continue opening at full speed.
                        for (i, _) in candidate
                            .constraints
                            .iter()
                            .enumerate()
                            .filter(|(_, c)| **c < 0.0)
                        {
                            for (side, shrink) in reduce.iter_mut().enumerate() {
                                let change: f64 = delta
                                    .iter()
                                    .enumerate()
                                    .skip(9 * side)
                                    .take(9)
                                    .filter_map(|(j, d)| {
                                        Some(linearized.constraints.get((i, j))? * f64::from(*d))
                                    })
                                    .sum();
                                *shrink |= change < 0.0;
                            }
                        }
                    }
                }
                let both = !reduce.contains(&true);
                for (scale, shorten) in scales.iter_mut().zip(reduce) {
                    if both || shorten {
                        *scale *= 0.5;
                    }
                }
            }
            if accepted {
                if within_numeric_margin {
                    accepted_steps += 1;
                } else {
                    restoration_steps += 1;
                }
                linearization = None;
            }
            // A shortened line-search step is not convergence: the full QP
            // proposal above determines that, before backtracking for contact.
            if !accepted {
                trust *= 0.5;
            }
            if trust
                <= if within_numeric_margin {
                    angle_resolution
                } else {
                    64.0 * f32::EPSILON
                }
            {
                converged = evaluation.constraints.iter().all(|c| *c >= 0.0);
                break;
            }
        }
        let status = if !self.feasible(&evaluation) {
            SolveStatus::NoFeasibleSolution
        } else {
            SolveStatus::Feasible {
                residual: evaluation.error.sqrt() as f32,
                converged,
            }
        };
        (current, status)
    }
}

impl Problem<'_> {
    /// Keep an endpoint gap equal to both capsules' existing chord resolution.
    /// Near-zero contact leaves no room for the curved link motion between
    /// observations. This is a geometric contact offset, not a joint limit.
    pub fn contact_offset(&self) -> f32 {
        self.chains
            .into_iter()
            .flatten()
            .map(|c| c.rest.total_arm_length)
            .fold(0.0_f32, f32::max)
            * 0.002
    }

    pub fn feasible(&self, evaluation: &Evaluation) -> bool {
        evaluation.clearance >= self.contact_offset() - self.tolerance
            && evaluation.joint_margin >= 0.0
    }
}

#[cfg(test)]
#[path = "upper_limb_solver_tests.rs"]
mod tests;
