//! Solver regression checks.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic
)]
use super::*;
use crate::arm::ArmSide;
use crate::upper_limb::tests::{chain, state};

#[test]
fn stationary_arm_does_not_amplify_elbow_observation_noise() {
    use vtuber_tracking::filter::damped::VectorSpring;
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let initial = state(1.3, 1.1, -0.3, 1.0);
        let original = initial.forward(&chain).unwrap();
        let geometry = CollisionGeometry::default();
        let body = HashMap::new();
        let mut target = goal(initial, &chain);
        target.neutral_girdle = Some(Vec2::new(initial.angles[7], initial.angles[8]));
        let mut elbow = VectorSpring::new(nalgebra::Vector3::from(original.elbow.to_array()));
        let mut current = [Some(initial), None];
        let mut previous = original.elbow;
        let mut largest_step = 0.0_f32;
        let mut largest_angle_step = 0.0_f32;
        for tick in 0..360 {
            // A 30 Hz camera observation retained over two 60 Hz render ticks.
            // Only the elbow observation jitters; shoulder, wrist and palm hold.
            let phase = (tick / 2) as f32 * std::f32::consts::TAU * 3.0 / 30.0;
            let noise =
                Vec3::new(0.0, phase.sin(), phase.cos()) * (chain.rest.total_arm_length * 0.03);
            elbow.step(
                nalgebra::Vector3::from((original.elbow + noise).to_array()),
                1.0 / 60.0,
                0.15,
            );
            if tick % 2 != 0 {
                continue;
            }
            target.elbow = Some(Vec3::from_array(elbow.position.into()));
            let problem = Problem {
                chains: [Some(&chain), None],
                goals: [Some(target), None],
                geometry: &geometry,
                body: &body,
                body_curve: None,
                tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
            };
            let (next, status) = problem.solve(current, 1);
            assert!(matches!(status, SolveStatus::Feasible { .. }));
            let arm = next[0].unwrap().forward(&chain).unwrap();
            if tick > 120 {
                largest_step = largest_step.max(arm.elbow.distance(previous));
                for (a, b) in current[0]
                    .unwrap()
                    .angles
                    .into_iter()
                    .zip(next[0].unwrap().angles)
                {
                    largest_angle_step = largest_angle_step.max((b - a).abs());
                }
            }
            previous = arm.elbow;
            current = next;
        }
        eprintln!(
            "{side:?}: elbow_step={largest_step}, joint_step_deg={}",
            largest_angle_step.to_degrees()
        );
        assert!(largest_step < chain.rest.total_arm_length * 0.002);
        assert!(largest_angle_step < 0.3_f32.to_radians());

        // Once the observations hold, continued solves must also hold: no
        // residual joint motion or solver-induced oscillation after settling.
        target.elbow = Some(original.elbow);
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &geometry,
            body: &body,
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
        };
        let (settled, status) = problem.solve(current, 96);
        assert!(matches!(
            status,
            SolveStatus::Feasible {
                converged: true,
                ..
            }
        ));
        for _ in 0..60 {
            let (next, status) = problem.solve(settled, 1);
            assert!(matches!(
                status,
                SolveStatus::Feasible {
                    converged: true,
                    ..
                }
            ));
            assert_eq!(next, settled);
        }
    }
}

#[test]
fn near_opposed_contacts_keep_the_feasible_tangent_independent_of_row_order() {
    let mut a = [0.0; 18];
    a[0] = 1.0;
    a[1] = 0.001;
    let mut b = a;
    b[0] = -1.0;
    for rows in [[a, b], [b, a]] {
        let linear = nalgebra::DVector::from_fn(18, |i, _| match i {
            0 | 2 => -f64::from(MAX_STEP_RADIANS),
            1 => f64::from(MAX_STEP_RADIANS),
            _ => 0.0,
        });
        let step = quadratic_step(
            nalgebra::DMatrix::identity(18, 18),
            linear,
            &rows,
            &[0.0; 2],
        )
        .unwrap();
        assert!(step[0].abs() < 1.0e-5 && step[1].abs() < 1.0e-5);
        assert!((step[2] - MAX_STEP_RADIANS).abs() < 1.0e-6);
        for row in rows {
            assert!(
                row.iter()
                    .zip(step)
                    .map(|(a, b)| a * f64::from(b))
                    .sum::<f64>()
                    >= -1.0e-7
            );
        }
    }
}

#[test]
fn contradictory_linear_contacts_report_absence_of_a_step() {
    let mut a = [0.0; 18];
    a[0] = 1.0;
    let mut b = a;
    b[0] = -1.0;
    assert!(
        quadratic_step(
            nalgebra::DMatrix::identity(18, 18),
            nalgebra::DVector::zeros(18),
            &[a, b],
            &[-1.0, 0.0]
        )
        .is_none()
    );
}

#[test]
fn normal_correction_allows_a_tangent_step_at_a_curved_boundary() {
    // Unit disk at (1, 0): its tangent step violates the true boundary
    // although the linear constraint admits it. A short SOC moves back
    // inside while retaining the tangential progress.
    let step = 0.02_f64;
    let mut jacobian = nalgebra::DMatrix::zeros(1, 18);
    jacobian[(0, 0)] = -2.0;
    let correction = second_order_correction(&jacobian, &[-step * step]).unwrap();
    let x = 1.0 + f64::from(correction[0]);
    assert!(1.0 - x * x - step * step > 0.0);
    assert!(correction[0].abs() < step as f32 * step as f32);
    assert!(correction.iter().skip(1).all(|c| *c == 0.0));
}

#[test]
fn resting_pose_is_independent_of_vrm1_authored_rest_rotations() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let mut chain_with_identity_arm_rotations = chain(side);
        let mut chain_with_authored_arm_rotations = chain_with_identity_arm_rotations;
        for rest in [
            &mut chain_with_identity_arm_rotations.rest.upper_arm,
            &mut chain_with_identity_arm_rotations.rest.elbow,
            &mut chain_with_identity_arm_rotations.rest.wrist,
        ] {
            rest.global_rotation = Quat::IDENTITY;
            rest.local_rotation = Quat::IDENTITY;
        }
        for (i, rest) in [
            &mut chain_with_authored_arm_rotations.rest.upper_arm,
            &mut chain_with_authored_arm_rotations.rest.elbow,
            &mut chain_with_authored_arm_rotations.rest.wrist,
        ]
        .into_iter()
        .enumerate()
        {
            rest.global_rotation = Quat::from_euler(EulerRot::XYZ, 0.34 + i as f32, -0.5, 0.7);
            rest.local_rotation = Quat::from_rotation_y(0.6 - i as f32);
        }
        let geometry = CollisionGeometry::default();
        let body = HashMap::new();
        let solve = |chain: &ArmChainBinding| {
            let target = ArmGoal::resting(chain, Default::default()).unwrap();
            let problem = Problem {
                chains: [Some(chain), None],
                goals: [Some(target), None],
                geometry: &geometry,
                body: &body,
                body_curve: None,
                tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
            };
            let (solved, status) = problem.solve_neutral([Some(target.neutral), None]);
            assert!(matches!(status, SolveStatus::Feasible { .. }));
            solved[0].unwrap().forward(chain).unwrap()
        };
        let a = solve(&chain_with_identity_arm_rotations);
        let b = solve(&chain_with_authored_arm_rotations);
        for (a, b) in [
            (a.shoulder, b.shoulder),
            (a.elbow, b.elbow),
            (a.wrist, b.wrist),
        ] {
            assert!(a.distance(b) < 2.0e-5);
        }
        let PalmBasis {
            normal: an,
            forward: af,
        } = a.palm.unwrap();
        let PalmBasis {
            normal: bn,
            forward: bf,
        } = b.palm.unwrap();
        assert!(an.distance(bn) < 2.0e-5);
        assert!(af.distance(bf) < 2.0e-5);
        assert!(bf.cross(bn).dot(Vec3::Z) > 0.99);
    }
}

#[test]
fn resting_profile_keeps_elbow_extended_and_thumb_forward() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let target = ArmGoal::resting(&chain, Default::default()).unwrap();
        let geometry = CollisionGeometry::default();
        let body = HashMap::new();
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &geometry,
            body: &body,
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
        };
        let (solved, status) = problem.solve_neutral([Some(target.neutral), None]);
        let joints = solved[0].unwrap();
        let pose = joints.forward(&chain).unwrap();
        let PalmBasis { normal, forward } = pose.palm.unwrap();
        assert!(matches!(status, SolveStatus::Feasible { .. }));
        assert!(joints.angles[3] < 5.0_f32.to_radians());
        assert!(forward.cross(normal).dot(Vec3::Z) > 0.99);
        assert!(forward.dot((pose.wrist - pose.elbow).normalize()) > 0.99);
    }
}

#[test]
fn neutral_solve_clears_hand_torso_contact_and_preserves_arm_lengths() {
    use crate::collision::{CapsuleCollider, Region};
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let target = ArmGoal::resting(&chain, Default::default()).unwrap();
        let initial = target.neutral.forward(&chain).unwrap();
        let torso = Entity::from_raw_u32(100).unwrap();
        let geometry = CollisionGeometry::new(
            vec![
                CapsuleCollider {
                    bone: torso,
                    region: Region::Torso,
                    endpoints: [initial.wrist + Vec3::Z * 0.05; 2],
                    radius: 0.08,
                },
                CapsuleCollider {
                    bone: chain.hand,
                    region: Region::Hand(side),
                    endpoints: [chain.rest.wrist.position; 2],
                    radius: 0.03,
                },
            ],
            &[],
        );
        let body = HashMap::from([(
            torso,
            BoneMotion {
                rotation: Quat::IDENTITY,
                translation: Vec3::ZERO,
            },
        )]);
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &geometry,
            body: &body,
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
        };
        let seed = [Some(target.neutral), None];
        assert!(!problem.feasible(&problem.evaluate(seed).unwrap()));
        let (solved, status) = problem.solve_neutral(seed);
        let evaluated = problem.evaluate(solved).unwrap();
        assert!(
            matches!(status, SolveStatus::Feasible { residual, .. } if residual > 0.0),
            "{status:?}"
        );
        assert!(problem.feasible(&evaluated));
        let arm = evaluated.arms[0].as_ref().unwrap();
        assert!(arm.wrist.distance(initial.wrist + Vec3::Z * 0.05) >= 0.11);
        assert!((arm.elbow.distance(arm.wrist) - chain.rest.forearm_length).abs() < 2.0e-6);
        assert!((arm.shoulder.distance(arm.elbow) - chain.rest.upper_arm_length).abs() < 2.0e-6);
    }
}

fn goal(joints: ArmJoints, chain: &ArmChainBinding) -> ArmGoal {
    let target = joints.forward(chain).unwrap();
    ArmGoal {
        previous: None,
        wrist: target.wrist,
        view_axis: None,
        bend: None,
        elbow_plane: None,
        elbow: Some(target.elbow),
        palm: target.palm,
        shoulder: Some(target.shoulder),
        weight: vtuber_core::arm_tracking::ArmBlendWeight {
            wrist: 1.0,
            pole: 1.0,
            palm: 1.0,
            fingers: 0.0,
        },
        shoulder_weight: 1.0,
        neutral: joints,
        neutral_girdle: None,
    }
}

#[test]
fn camera_output_keeps_a_sweep_and_changes_direction_on_the_first_step() {
    let bend = |angle| state(0.8, 0.9, -0.3, angle);
    let now = bend(1.0);
    assert!(now.smooth_output(bend(1.1), [0.0; 9], 1.0).angles[3] > 1.09);
    let mut step = [0.0; 9];
    step[3] = 0.15;
    let output = |angle| now.smooth_output(bend(angle), step, 1.0).angles[3];
    assert_eq!(output(1.15), 1.15);
    assert_eq!(output(1.0), 1.0);
    assert!(output(0.65) < 0.8);
    assert!((0.96..1.0).contains(&output(0.9)));
}

#[test]
fn a_joint_forecast_only_extends_a_confirmed_sweep_in_the_image_plane() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let old = state(0.8, 0.9, 0.0, 0.7);
        let now = state(0.8, 0.9, 0.0, 0.85);
        let next = state(0.8, 0.9, 0.0, 1.0);
        let project = ArmJoints::wrist_projection(&chain);
        for mut q in [old, now, next] {
            q.angles[4] = 0.75;
            let pose = q.forward(&chain).unwrap();
            assert!(project(q).unwrap().distance(pose.wrist - pose.shoulder) < 1.0e-6);
        }
        let mut last = goal(now, &chain);
        last.view_axis = Some(Vec3::Z);
        let mut observation = goal(next, &chain);
        observation.view_axis = last.view_axis;
        let target = observation
            .predicted_wrist(&chain, now, old, &last)
            .unwrap();
        let motion = observation.wrist - last.wrist;
        let extension = target - observation.wrist;
        assert!(extension.dot(motion) > 0.0);
        assert!(extension.length() < motion.length());
        assert!(extension.z.abs() < 1.0e-6);
        assert!(target.distance(last.shoulder.unwrap()) <= chain.rest.total_arm_length);
        assert!(last.predicted_wrist(&chain, now, old, &last).is_none());
        let mut reversed = goal(old, &chain);
        reversed.view_axis = last.view_axis;
        assert!(reversed.predicted_wrist(&chain, now, old, &last).is_none());
        let mut palm_only = now;
        palm_only.angles[4] += 0.22;
        palm_only.angles[5] -= 0.18;
        assert!(
            observation
                .predicted_wrist(&chain, now, palm_only, &last)
                .is_none()
        );
    }
}

#[test]
fn a_wrist_still_behind_a_straight_reach_does_not_brake_against_the_gap() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let old = state(0.8, 0.9, 0.0, 0.7);
        let now = state(0.8, 0.9, 0.0, 0.85);
        let next = state(0.8, 0.9, 0.0, 1.0);
        let mut last = goal(now, &chain);
        last.view_axis = Some(Vec3::Z);
        let mut measured = goal(next, &chain);
        measured.view_axis = last.view_axis;
        let direction = measured.observed_step(&chain, &last).normalize();
        let lag = direction * (0.18 * chain.rest.total_arm_length);
        last.wrist += lag;
        measured.wrist += lag;
        let predicted = measured.predicted_wrist(&chain, now, old, &last).unwrap();
        let lead = (predicted - measured.wrist).dot(direction);
        assert!(lead > 0.0 && lead <= measured.observed_step(&chain, &last).length());
    }
}

#[test]
fn uncrossing_can_catch_up_only_while_the_wrist_moves_outward() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        // The preceding goal was ahead, but contact held this pose.
        let now = state(2.1, 0.9, -0.2, 0.2);
        let old = now;
        let mut last = goal(now, &chain);
        last.view_axis = Some(Vec3::Z);
        let outward = Vec3::X * chain.side.outward_sign();
        let length = chain.rest.total_arm_length;
        assert!((last.wrist - last.shoulder.unwrap()).dot(outward) < -0.2 * length);
        last.wrist += 0.05 * length * outward;
        let mut opening = last;
        opening.wrist += 0.10 * length * outward;
        let ahead = opening.predicted_wrist(&chain, now, old, &last).unwrap();
        let recovered = (ahead - opening.wrist).dot(outward);
        assert!((recovered - 0.05 * length).abs() < 1.0e-6);
        assert!(last.predicted_wrist(&chain, now, old, &last).is_none());
        let mut released = last;
        released.wrist -= (released.wrist - released.shoulder.unwrap()).dot(outward) * outward;
        assert!(released.predicted_wrist(&chain, now, old, &last).is_none());
        assert!(ahead.distance(last.shoulder.unwrap()) <= chain.rest.total_arm_length);
        let mut closing = last;
        closing.wrist -= 0.18 * chain.rest.total_arm_length * outward;
        assert!(closing.predicted_wrist(&chain, now, old, &last).is_none());
    }
}

#[test]
fn end_range_cost_rises_progressively_and_releases_on_return() {
    let rest = state(0.9, 1.2, -0.3, 0.6);
    let cost = |pose, margin| {
        joint_resistance(
            pose,
            rest,
            [margin; crate::joint_limits::SHOULDER_MARGINS],
            [1.0; crate::joint_limits::SHOULDER_MARGINS],
        )
        .map(|r| r * r)
        .sum::<f64>()
    };
    assert_eq!(cost(rest, 0.5), 0.0);
    assert!(cost(rest, 0.0) > 2.0 * cost(rest, 0.1));
    for index in [1, 2, 3, 4, 5, 6, 7, 8] {
        let (lo, hi) = crate::upper_limb::BOUNDS[index];
        for limit in [lo, hi] {
            if index == 1 && limit == lo {
                continue; // Lowering the arm has no overhead cost.
            }
            let at = |fraction| {
                let mut next = rest;
                next.angles[index] += fraction * (limit - rest.angles[index]);
                cost(next, 1.0)
            };
            assert!(
                at(1.0) - at(0.9) > at(0.9) - at(0.8),
                "joint {index}, stop {limit}"
            );
            assert_eq!(at(0.0), 0.0);
        }
    }
    let mut wrist = rest;
    wrist.angles[5] = 0.58;
    let straight = cost(wrist, 1.0);
    wrist.angles[6] = 0.24;
    assert!(cost(wrist, 1.0) > straight);
}

#[test]
fn a_visible_open_elbow_resists_folding_for_a_foreshortened_wrist() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let seed = state(0.9, 1.2, -0.3, 1.0);
        let mut target = goal(seed, &chain);
        target.view_axis = Some(Vec3::Z);
        target.neutral_girdle = Some(Vec2::new(seed.angles[7], seed.angles[8]));
        let shoulder = target.shoulder.unwrap();
        target.wrist = shoulder + 0.5 * (target.wrist - shoulder);
        let solve = |bend| {
            let problem = Problem {
                chains: [Some(&chain), None],
                goals: [Some(ArmGoal { bend, ..target }), None],
                geometry: &CollisionGeometry::default(),
                body: &HashMap::new(),
                body_curve: None,
                tolerance: 64.0 * f32::EPSILON,
            };
            let (next, status) = problem.solve([Some(seed), None], 8);
            assert!(matches!(status, SolveStatus::Feasible { .. }));
            let result = next[0].unwrap();
            assert!(result.forward(&chain).unwrap().joint_margin >= 0.0);
            result.angles[3]
        };
        assert!(solve(Some(0.7)) < solve(None));
    }
}

#[test]
fn an_expired_camera_step_resumes_the_same_constrained_solution() {
    use bevy::tasks::futures_lite::future;
    let arm = chain(ArmSide::Left);
    let seed = state(0.8, 0.7, -0.3, 1.0);
    let mut target = goal(state(1.2, 1.0, -0.2, 1.2), &arm);
    target.view_axis = Some(Vec3::Z);
    target.neutral = seed;
    target.neutral_girdle = Some(Vec2::new(seed.angles[7], seed.angles[8]));
    let problem = Problem {
        chains: [Some(&arm), None],
        goals: [Some(target), None],
        geometry: &CollisionGeometry::default(),
        body: &HashMap::new(),
        body_curve: None,
        tolerance: 64.0 * f32::EPSILON,
    };
    let seed = [Some(seed), None];
    let expired = std::time::Instant::now() - std::time::Duration::from_secs(1);
    let mut task = Box::pin(problem.camera_step(seed, expired));
    assert!(future::block_on(future::poll_once(&mut task)).is_none());
    let resumed = future::block_on(task);
    assert!(matches!(resumed.1, SolveStatus::Feasible { .. }));
    assert_eq!(resumed.0, problem.solve(seed, 1).0);
    assert_ne!(resumed.0, seed);
    assert!(crate::upper_limb_path::check_transition(
        &problem, seed, resumed.0
    ));
}

#[test]
fn a_lift_across_the_chest_turns_in_front_from_the_lower_pole() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let start = state(0.0, 0.025, -0.15, 0.5);
        let mut target = goal(state(2.1, 0.9, -0.2, 1.1), &chain);
        target.view_axis = Some(Vec3::Z);
        target.elbow_plane = Some((2.1, 0.9_f32.sin()));
        target.neutral = start;
        target.neutral_girdle = Some(Vec2::new(start.angles[7], start.angles[8]));
        target.palm = None;
        target.weight.palm = 0.0;
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &CollisionGeometry::default(),
            body: &HashMap::new(),
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON,
        };
        let mut pose = [Some(start), None];
        let error = |pose: ArmJoints| {
            target
                .wrist_error(&chain, &pose.forward(&chain).unwrap())
                .length()
        };
        for tick in 0..5 {
            let (next, status) = problem.solve(pose, 1);
            assert!(matches!(status, SolveStatus::Feasible { .. }));
            assert!(crate::upper_limb_path::check_transition(
                &problem, pose, next
            ));
            let arm = next[0].unwrap();
            assert!(pose[0].unwrap().travel_to(arm) <= MAX_STEP_RADIANS + 1.0e-5);
            if tick == 0 {
                assert!(arm.angles[0] > 0.2, "{arm:?}");
            }
            pose = next;
        }
        assert!(pose[0].unwrap().angles[1] > 0.15);
        assert!(error(pose[0].unwrap()) < 0.6 * error(start), "{pose:?}");
    }
}

#[test]
fn a_released_wrist_catches_up_without_borrowing_torso_motion() {
    let chain = chain(ArmSide::Left);
    let start = state(0.8, 0.9, 0.0, 0.7);
    let mut last = goal(start, &chain);
    last.view_axis = Some(Vec3::Z);
    let mut target = goal(state(0.8, 0.9, 0.0, 0.88), &chain);
    target.view_axis = last.view_axis;
    target.neutral = start;
    target.neutral_girdle = Some(Vec2::new(start.angles[7], start.angles[8]));
    let mut shifted = last;
    let translation = Vec3::new(0.08, 0.15, -0.1);
    shifted.shoulder = shifted.shoulder.map(|p| p + translation);
    shifted.wrist += translation + 0.2 * Vec3::Z;
    let still = shifted.observed_step(&chain, &last);
    assert_eq!(target.wrist_drive(&chain, still), Vec3::ZERO);
    let stationary = shifted.recovery_motion(&chain, start).unwrap();
    assert!(stationary.wrist_step.length() < 1e-6);
    let recovered = target.recovery_motion(&chain, start).unwrap();
    assert_eq!(recovered.anchor, start);
    assert_eq!(recovered.lift, 0.0);
    let error = |motion| {
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [
                Some(ArmGoal {
                    previous: Some(CameraMotion {
                        anchor: start,
                        wrist_step: motion,
                        lift: 0.0,
                    }),
                    ..target
                }),
                None,
            ],
            geometry: &CollisionGeometry::default(),
            body: &HashMap::new(),
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON,
        };
        let seed = [Some(start), None];
        let (next, status) = problem.solve(seed, 1);
        assert!(matches!(status, SolveStatus::Feasible { .. }));
        assert!(crate::upper_limb_path::check_transition(
            &problem, seed, next
        ));
        let arm = next[0].unwrap();
        assert!(start.travel_to(arm) <= MAX_STEP_RADIANS + 1.0e-5);
        target
            .wrist_error(&chain, &arm.forward(&chain).unwrap())
            .length()
    };
    let step = target.observed_step(&chain, &last);
    assert!(error(step) < error(still));
    assert!(error(recovered.wrist_step) < error(still));
    assert_eq!(error(-step), error(still));
}

#[test]
fn a_posterior_arm_starts_turning_before_an_inward_crossing() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let arm = state(-1.0, 0.6, 0.0, 0.7);
        let mut target = goal(arm, &chain);
        target.view_axis = Some(Vec3::Z);
        let step = Vec3::X * side.outward_sign() * 0.1 * chain.rest.total_arm_length;
        let turn = |distance: f32, motion: f32| {
            let mut current = target;
            current.wrist = target.shoulder.unwrap() + step * distance;
            let last = ArmGoal {
                wrist: current.wrist + step * motion,
                ..target
            };
            current.previous = Some(current.camera_motion(&chain, arm, &last));
            current.turn_before_crossing(&chain, arm)
        };
        let speed = MAX_STEP_RADIANS / arm.plane_scale();
        assert!(turn(3.0, 1.0).is_none());
        assert!((turn(1.75, 1.0).unwrap() - (1.0 - 1.75 * speed)).abs() < 1.0e-5);
        assert!(turn(0.0, 1.0).unwrap() <= speed);
        assert!(turn(0.0, -1.0).is_none());
        assert!(turn(0.0, 0.0).is_none());
    }
}

#[test]
fn a_rising_elbow_reserves_only_the_elevation_that_cannot_wait() {
    let chain = chain(ArmSide::Left);
    let pose = |e: f32| {
        let mut target = goal(state(1.0, e, 0.0, 0.7), &chain);
        target.elbow_plane = Some((1.0, e.sin()));
        target.view_axis = Some(Vec3::Z);
        target
    };
    let old = pose(0.6);
    let anchor = old.neutral;
    let budget = MAX_STEP_RADIANS / ArmJoints::REACH_SCALE;
    let rising = pose(0.6 + budget);
    let motion = rising.camera_motion(&chain, anchor, &old);
    assert!((motion.lift - 0.6 - budget).abs() < 1.0e-5);
    assert_eq!(rising.camera_motion(&chain, anchor, &rising).lift, 0.0);
    assert_eq!(old.camera_motion(&chain, anchor, &rising).lift, 0.0);
    let stopped = ArmGoal {
        wrist: old.wrist,
        shoulder: old.shoulder,
        ..rising
    };
    assert_eq!(stopped.camera_motion(&chain, anchor, &old).lift, 0.0);

    // A noisy elbow can rise by a full interval while a crossed arm
    // continues folding. Its forecast must not affect either joint.
    let folding = pose(0.6 + 1.5 * budget);
    let motion = folding.camera_motion(&chain, anchor, &old);
    assert!(motion.lift > 0.6 + budget);
    let solve = |lift| {
        let target = ArmGoal {
            previous: Some(CameraMotion { lift, ..motion }),
            bend: Some(1.2),
            ..folding
        };
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &CollisionGeometry::default(),
            body: &HashMap::new(),
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON,
        };
        let (next, status) = problem.solve([Some(anchor), None], 1);
        assert!(matches!(status, SolveStatus::Feasible { .. }));
        next
    };
    assert_eq!(solve(motion.lift), solve(0.0));
}

#[test]
fn the_wrist_brakes_before_the_third_step_runs_out_of_elbow_travel() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let limit = crate::arm::ELBOW_FLEXION_LIMIT_RAD;
        let pose = |remaining| state(0.8, 0.9, 0.0, limit - remaining);
        let forecast = |remaining: f32| {
            let now = pose(remaining);
            let mut last = goal(now, &chain);
            let mut observed = goal(pose(remaining - 0.15), &chain);
            last.view_axis = Some(Vec3::X);
            observed.view_axis = last.view_axis;
            let step = observed.observed_step(&chain, &last);
            assert!(step.length() > ArmGoal::NOISE_RADIUS * chain.rest.total_arm_length);
            observed.predicted_wrist(&chain, now, pose(remaining + 0.15), &last)
        };
        assert!(forecast(0.65).is_some());
        // The first 0.15 rad is available in either case. At the second
        // position there is only 0.05 rad left for two more intervals.
        assert!(forecast(0.2).is_none());
    }
}

#[test]
fn a_long_reach_does_not_fold_the_elbow_to_shortcut_the_swing() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let start = state(1.55, 0.34, -0.2, 0.80);
        let mut target = goal(state(2.1, 2.45, -0.2, 0.20), &chain);
        target.view_axis = Some(Vec3::Z);
        target.elbow_plane = Some((2.1, 2.45_f32.sin()));
        target.bend = Some(0.20);
        target.neutral = start;
        target.neutral_girdle = Some(Vec2::new(start.angles[7], start.angles[8]));
        target.palm = None;
        target.weight.palm = 0.0;
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &CollisionGeometry::default(),
            body: &HashMap::new(),
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON,
        };
        let mut pose = [Some(start), None];
        for _ in 0..3 {
            let (next, status) = problem.solve(pose, 1);
            assert!(matches!(status, SolveStatus::Feasible { .. }));
            assert!(crate::upper_limb_path::check_transition(
                &problem, pose, next
            ));
            let arm = next[0].unwrap();
            assert!(pose[0].unwrap().travel_to(arm) <= MAX_STEP_RADIANS + 1.0e-5);
            assert!(arm.angles[3] <= start.angles[3] + 0.12, "{arm:?}");
            pose = next;
        }
        let arm = pose[0].unwrap();
        assert!(arm.angles[1] > 1.05, "{arm:?}");
        let wrist = arm.forward(&chain).unwrap();
        assert!(wrist.wrist.y > wrist.shoulder.y - 0.3 * chain.rest.total_arm_length);
    }
}

#[test]
fn shoulder_rotation_recovers_a_wrist_arc_around_a_stationary_elbow() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let seed = state(0.9, 1.2, -0.3, 1.2);
        let start = seed.forward(&chain).unwrap();
        for turn in [-0.45, 0.45] {
            let mut wanted = seed;
            wanted.angles[2] += turn;
            let mut target = goal(wanted, &chain);
            target.view_axis = Some(Vec3::Z);
            target.neutral = seed;
            target.neutral_girdle = Some(Vec2::new(seed.angles[7], seed.angles[8]));
            target.palm = None;
            target.weight.palm = 0.0;
            let problem = Problem {
                chains: [Some(&chain), None],
                goals: [Some(target), None],
                geometry: &CollisionGeometry::default(),
                body: &HashMap::new(),
                body_curve: None,
                tolerance: 64.0 * f32::EPSILON,
            };
            let (next, status) = problem.solve([Some(seed), None], 6);
            assert!(matches!(status, SolveStatus::Feasible { .. }));
            let solved = next[0].unwrap();
            let arm = solved.forward(&chain).unwrap();
            assert!(solved.valid() && arm.joint_margin >= 0.0);
            assert!((solved.angles[2] - seed.angles[2]) * turn.signum() > 0.2);
            assert!(arm.elbow.distance(start.elbow) < 0.02 * chain.rest.total_arm_length);
            assert!(arm.wrist.distance(target.wrist) < 0.2 * start.wrist.distance(target.wrist));
        }
    }
}

#[test]
fn camera_palm_twist_never_uses_the_upper_arm_as_a_free_axis() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let seed = state(0.9, 1.2, -0.3, 0.8);
        let mut target = goal(seed, &chain);
        target.view_axis = Some(Vec3::Z);
        target.neutral_girdle = Some(Vec2::new(seed.angles[7], seed.angles[8]));
        let axial = seed.angles[2];
        let palm = target.palm.unwrap();
        for turn in [-1.0, 1.0] {
            target.palm = Some(PalmBasis {
                normal: Quat::from_axis_angle(palm.forward, turn) * palm.normal,
                forward: palm.forward,
            });
            let problem = Problem {
                chains: [Some(&chain), None],
                goals: [Some(target), None],
                geometry: &CollisionGeometry::default(),
                body: &HashMap::new(),
                body_curve: None,
                tolerance: 64.0 * f32::EPSILON,
            };
            let (first, _) = problem.solve([Some(seed), None], 1);
            assert!((first[0].unwrap().angles[2] - axial).abs() < 1.0e-5);
            let (next, status) = problem.solve([Some(seed), None], 6);
            assert!(matches!(status, SolveStatus::Feasible { .. }));
            let solved = next[0].unwrap();
            let arm = solved.forward(&chain).unwrap();
            // Rolling the radius also moves the wrist slightly. Any ensuing
            // correction must stay small even after several solver steps.
            assert!((solved.angles[2] - axial).abs() < 0.1);
            assert!(arm.elbow.distance(target.elbow.unwrap()) < 0.02 * chain.rest.total_arm_length);
            assert!(solved.valid());
            assert!((solved.angles[4] - seed.angles[4]).abs() > 0.01);
            assert!(solved.forward(&chain).unwrap().joint_margin >= 0.0);
        }
    }
}

#[test]
fn a_wide_sweep_leaves_less_flexion_than_a_close_reach_at_any_depth() {
    let chain = chain(ArmSide::Left);
    let mut target = goal(state(0.9, 1.2, -0.3, 0.8), &chain);
    target.view_axis = Some(Vec3::Z);
    let base = target.shoulder.unwrap();
    let length = chain.rest.total_arm_length;
    for depth in [-0.1, 0.0, 0.1] {
        target.wrist = base + length * Vec3::new(0.3, 0.4, depth);
        assert_eq!(target.extension(&chain), 0.0);
        target.wrist = base + length * Vec3::new(0.7, 0.7, depth);
        assert!(target.extension(&chain) > 0.9);
    }
}

#[test]
fn a_fast_reach_trades_depth_for_screen_accuracy_only_while_moving() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let start = state(0.9, 1.2, -0.3, 0.8);
        let mut target = goal(start, &chain);
        target.view_axis = Some(Vec3::Z);
        let mut arm = start.forward(&chain).unwrap();
        arm.wrist += Vec3::new(0.04, 0.0, 0.04) * chain.rest.total_arm_length;
        let still = target.wrist_error(&chain, &arm);
        target.previous = Some(CameraMotion {
            anchor: start,
            wrist_step: Vec3::X * (0.15 * chain.rest.total_arm_length),
            lift: 0.0,
        });
        let moving = target.wrist_error(&chain, &arm);
        assert!(moving.x > still.x && moving.z < still.z);
        target.previous.as_mut().unwrap().wrist_step = Vec3::ZERO;
        assert_eq!(target.wrist_error(&chain, &arm), still);
    }
}

#[test]
fn a_camera_wrist_is_relative_to_its_shoulder_and_uses_the_view_plane() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let joints = state(0.9, 1.2, -0.3, 0.8);
        let mut target = goal(joints, &chain);
        let mut arm = joints.forward(&chain).unwrap();
        let shift = Vec3::new(-0.02, 0.04, 0.01);
        arm.shoulder += shift;
        arm.wrist += shift;
        assert!(target.wrist_error(&chain, &arm).length() > 0.05);
        target.view_axis = Some(Vec3::X);
        assert!(target.wrist_error(&chain, &arm).length() < 1.0e-6);
        arm.wrist += Vec3::new(0.02, 0.0, -0.02) * chain.rest.total_arm_length;
        let error = target.wrist_error(&chain, &arm);
        assert!((error.x - 0.02).abs() < 1.0e-6);
        assert!(error.y.abs() < 1.0e-6);
        assert!((error.z + 0.08).abs() < 1.0e-6);
    }
}

#[test]
fn elbow_contact_swivel_reaches_clear_pose_while_preserving_hand_performance() {
    use crate::collision::{CapsuleCollider, Region};
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let initial = state(1.0, 0.6, -0.4, 1.2);
        let pose = initial.forward(&chain).unwrap();
        let axis = (pose.wrist - pose.shoulder).normalize();
        let offset = pose.elbow - pose.shoulder;
        let radial = (offset - axis * offset.dot(axis)).normalize();
        let torso = Entity::from_raw_u32(100).unwrap();
        let geometry = CollisionGeometry::new(
            vec![
                CapsuleCollider {
                    bone: torso,
                    region: Region::Torso,
                    endpoints: [pose.elbow - radial * 0.04; 2],
                    radius: 0.025,
                },
                CapsuleCollider {
                    bone: chain.lower_arm,
                    region: Region::Forearm(side),
                    endpoints: [chain.rest.elbow.position, chain.rest.wrist.position],
                    radius: chain.rest.forearm_length * 0.15,
                },
            ],
            &[],
        );
        let body = HashMap::from([(
            torso,
            BoneMotion {
                rotation: Quat::IDENTITY,
                translation: Vec3::ZERO,
            },
        )]);
        let mut target = goal(initial, &chain);
        target.palm = None;
        target.weight.palm = 0.0;
        target.neutral_girdle = Some(Vec2::new(initial.angles[7], initial.angles[8]));
        target.elbow =
            Some(geometry.elbow_target(pose.shoulder, pose.elbow, pose.wrist, side, &body));
        assert_eq!(target.wrist, pose.wrist);
        assert!(target.elbow.unwrap().distance(pose.elbow) > 0.01);
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &geometry,
            body: &body,
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
        };
        assert!(!problem.feasible(&problem.evaluate([Some(initial), None]).unwrap()));
        let (solved, status) = problem.solve([Some(initial), None], 96);
        let evaluated = problem.evaluate(solved).unwrap();
        assert!(
            matches!(status, SolveStatus::Feasible { .. }),
            "{side:?}: {status:?}"
        );
        assert!(problem.feasible(&evaluated));
        let arm = evaluated.arms[0].as_ref().unwrap();
        assert!(
            arm.wrist.distance(pose.wrist) < 0.002,
            "wrist drift {}",
            arm.wrist.distance(pose.wrist)
        );
        assert!((arm.shoulder.distance(arm.elbow) - chain.rest.upper_arm_length).abs() < 2e-6);
        assert!((arm.elbow.distance(arm.wrist) - chain.rest.forearm_length).abs() < 2e-6);
    }
}

#[test]
fn bilateral_solve_reaches_a_feasible_fk_goal_and_reports_unreachable_residual() {
    let left = chain(ArmSide::Left);
    let right = chain(ArmSide::Right);
    let target = state(1.0, 1.2, -0.4, 0.8);
    let body = HashMap::new();
    let geometry = CollisionGeometry::default();
    let mut problem = Problem {
        chains: [Some(&left), Some(&right)],
        goals: [Some(goal(target, &left)), Some(goal(target, &right))],
        body: &body,
        body_curve: None,
        geometry: &geometry,
        tolerance: 64.0 * f32::EPSILON * left.rest.total_arm_length,
    };
    let start = [Some(state(0.0, 0.2, 0.0, 0.0)); 2];
    let before = problem.evaluate(start).unwrap().error;
    let clock = std::time::Instant::now();
    let (solved, status) = problem.solve(start, 96);
    let result = problem.evaluate(solved).unwrap();
    eprintln!(
        "bilateral {:?}: {:?}, before={before}, after={}",
        clock.elapsed(),
        status,
        result.error
    );
    assert!(problem.feasible(&result));
    assert!(result.error < 1.0e-4);
    let [l, r] = result.arms;
    let l = l.unwrap();
    let r = r.unwrap();
    assert!(Vec3::new(-l.wrist.x, l.wrist.y, l.wrist.z).distance(r.wrist) < 2.0e-4);
    problem.goals[0].as_mut().unwrap().wrist = Vec3::splat(100.0);
    let (_, status) = problem.solve(solved, 16);
    assert!(matches!(status,SolveStatus::Feasible{residual,..} if residual>1.0));
}

#[test]
fn lost_arm_recovers_neutral_palm_and_joint_pose() {
    let chain = chain(ArmSide::Left);
    let neutral = state(0.1, 0.3, -0.4, 0.2);
    let mut target = goal(neutral, &chain);
    target.weight = Default::default();
    target.shoulder_weight = 0.0;
    target.neutral_girdle = Some(Vec2::new(neutral.angles[7], neutral.angles[8]));
    let geometry = CollisionGeometry::default();
    let body = HashMap::new();
    let problem = Problem {
        chains: [Some(&chain), None],
        goals: [Some(target), None],
        geometry: &geometry,
        body: &body,
        body_curve: None,
        tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
    };
    let mut tracked = neutral;
    tracked.angles[2] += 0.5;
    tracked.angles[4] -= 0.3;
    let (recovered, status) = problem.solve([Some(tracked), None], 96);
    assert!(matches!(status, SolveStatus::Feasible { .. }));
    let expected = neutral.forward(&chain).unwrap();
    let recovered = recovered[0].unwrap().forward(&chain).unwrap();
    assert!(recovered.wrist.distance(expected.wrist) < 0.002);
    assert!(recovered.elbow.distance(expected.elbow) < 0.002);
    let PalmBasis { normal, forward } = recovered.palm.unwrap();
    let PalmBasis {
        normal: wanted_normal,
        forward: wanted_forward,
    } = expected.palm.unwrap();
    assert!(normal.dot(wanted_normal) > 0.999);
    assert!(forward.dot(wanted_forward) > 0.999);
}

#[test]
fn unreachable_palm_rotation_does_not_pull_the_arm_away_from_its_positions() {
    let chain = chain(ArmSide::Left);
    let pose = state(1.3, 1.1, -0.3, 1.5);
    let original = pose.forward(&chain).unwrap();
    let mut target = goal(pose, &chain);
    let PalmBasis { normal, forward } = target.palm.unwrap();
    let turn = Quat::from_axis_angle(forward, 2.5);
    target.palm = Some(PalmBasis {
        normal: turn * normal,
        forward,
    });
    let body = HashMap::new();
    let geometry = CollisionGeometry::default();
    let problem = Problem {
        chains: [Some(&chain), None],
        goals: [Some(target), None],
        body: &body,
        body_curve: None,
        geometry: &geometry,
        tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
    };
    let start = [Some(pose), None];
    let (solved, _) = problem.solve(start, 96);
    let result = problem.evaluate(solved).unwrap();
    let arm = result.arms[0].as_ref().unwrap();
    assert!(problem.feasible(&result));
    assert!(arm.wrist.distance(original.wrist) < chain.rest.total_arm_length * 0.05);
    assert!(arm.elbow.distance(original.elbow) < chain.rest.total_arm_length * 0.05);
    assert!(result.error < problem.evaluate(start).unwrap().error);
}

#[test]
fn partial_palm_acquisition_turns_the_hand_and_tracks_the_wrist_goal() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let chain = chain(side);
        let initial = state(1.0, 1.2, -0.4, 1.0);
        let mut wanted = initial;
        // Axial rotation moves the radius around the ulna. The wrist goal
        // belongs to the turned pose, not the initial pronation angle.
        wanted.angles[4] = 0.8;
        let mut target = goal(wanted, &chain);
        target.neutral = initial;
        target.neutral_girdle = Some(Vec2::new(initial.angles[7], initial.angles[8]));
        target.weight.palm = 0.6;
        let geometry = CollisionGeometry::default();
        let body = HashMap::new();
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &geometry,
            body: &body,
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
        };
        let (solved, status) = problem.solve([Some(initial), None], 32);
        assert!(matches!(status, SolveStatus::Feasible { .. }));
        let displayed = solved[0].unwrap().forward(&chain).unwrap();
        let error = displayed
            .palm
            .unwrap()
            .normal
            .angle_between(target.palm.unwrap().normal);
        assert!(error < 0.45, "{side:?} palm error: {error}");
        let distance = displayed.wrist.distance(target.wrist) / chain.rest.total_arm_length;
        assert!(distance < 0.02, "{side:?} wrist error: {distance}");
    }
}

#[test]
fn narrow_palm_recovers_a_large_forearm_rotation_without_moving_the_elbow() {
    for side in [ArmSide::Left, ArmSide::Right] {
        let mut chain = chain(side);
        let wrist = chain.rest.wrist.position;
        let sign = if side == ArmSide::Left { 1.0 } else { -1.0 };
        chain
            .finger_rest
            .index
            .proximal
            .as_mut()
            .unwrap()
            .rest
            .position = wrist + Vec3::new(sign * 0.06, 0.0, 0.002);
        chain
            .finger_rest
            .little
            .proximal
            .as_mut()
            .unwrap()
            .rest
            .position = wrist + Vec3::new(sign * 0.06, 0.0, -0.002);
        let mut wanted = state(1.0, 1.2, -0.4, 1.0);
        wanted.angles[4] = -1.3;
        let mut initial = wanted;
        initial.angles[4] = 1.3;
        let expected = wanted.forward(&chain).unwrap();
        let first = initial.forward(&chain).unwrap();
        assert!(
            first
                .palm
                .unwrap()
                .normal
                .dot(expected.palm.unwrap().normal)
                < -0.5
        );
        let mut target = goal(wanted, &chain);
        target.neutral = initial;
        target.neutral_girdle = Some(Vec2::new(initial.angles[7], initial.angles[8]));
        let geometry = CollisionGeometry::default();
        let body = HashMap::new();
        let problem = Problem {
            chains: [Some(&chain), None],
            goals: [Some(target), None],
            geometry: &geometry,
            body: &body,
            body_curve: None,
            tolerance: 64.0 * f32::EPSILON * chain.rest.total_arm_length,
        };
        let (solved, status) = problem.solve([Some(initial), None], 96);
        assert!(matches!(status, SolveStatus::Feasible { .. }));
        let result = solved[0].unwrap().forward(&chain).unwrap();
        assert!(
            result
                .palm
                .unwrap()
                .normal
                .dot(expected.palm.unwrap().normal)
                > 0.999
        );
        assert!(
            result
                .palm
                .unwrap()
                .forward
                .dot(expected.palm.unwrap().forward)
                > 0.999
        );
        assert!(result.elbow.distance(expected.elbow) < 0.002);
        assert!(result.wrist.distance(expected.wrist) < 0.002);
    }
}

#[test]
fn restoring_one_arm_contact_does_not_starve_the_other_arms_target() {
    use crate::collision::{CapsuleCollider, Region};
    let left = chain(ArmSide::Left);
    let right = chain(ArmSide::Right);
    let start = state(0.9, 1.0, -0.3, 1.2);
    let right_pose = start.forward(&right).unwrap();
    let torso = Entity::from_raw_u32(100).unwrap();
    let body = HashMap::from([(
        torso,
        BoneMotion {
            rotation: Quat::IDENTITY,
            translation: Vec3::ZERO,
        },
    )]);
    let geometry = CollisionGeometry::new(
        vec![
            CapsuleCollider {
                bone: torso,
                region: Region::Torso,
                endpoints: [right_pose.wrist + Vec3::Z * 0.139; 2],
                radius: 0.1,
            },
            CapsuleCollider {
                bone: right.hand,
                region: Region::Hand(ArmSide::Right),
                endpoints: [right.rest.wrist.position; 2],
                radius: 0.04,
            },
        ],
        &[],
    );
    let problem = Problem {
        chains: [Some(&left), Some(&right)],
        goals: [
            Some(goal(state(1.4, 1.2, -0.3, 1.2), &left)),
            Some(goal(start, &right)),
        ],
        geometry: &geometry,
        body: &body,
        body_curve: None,
        tolerance: 64.0 * f32::EPSILON * left.rest.total_arm_length,
    };
    let before = problem.evaluate([Some(start); 2]).unwrap();
    assert!(!problem.feasible(&before));
    let (solved, status) = problem.solve([Some(start); 2], 1);
    let after = problem.evaluate(solved).unwrap();
    assert!(matches!(status, SolveStatus::Feasible { .. }));
    assert!(problem.feasible(&after));
    let target = problem.goals[0].unwrap().wrist;
    assert!(
        after.arms[0].as_ref().unwrap().wrist.distance(target)
            < before.arms[0].as_ref().unwrap().wrist.distance(target) - 0.01
    );
}

fn serial_linearize(
    problem: &PreparedProblem<'_>,
    current: [Option<ArmJoints>; 2],
    evaluation: &Evaluation,
) -> Linearization {
    let mut output = Linearization {
        tasks: nalgebra::DMatrix::zeros(evaluation.residuals.len(), 18),
        constraints: nalgebra::DMatrix::zeros(evaluation.constraints.len(), 18),
    };
    for (index, (mut tasks, mut constraints)) in output
        .tasks
        .column_iter_mut()
        .zip(output.constraints.column_iter_mut())
        .enumerate()
    {
        problem
            .linearize_column(
                current,
                evaluation,
                index,
                tasks.as_mut_slice(),
                constraints.as_mut_slice(),
            )
            .unwrap();
    }
    output
}

fn with_linearization_fixture(check: impl FnOnce(Problem<'_>, [Option<ArmJoints>; 2])) {
    use crate::collision::{CapsuleCollider, Region};
    let left = chain(ArmSide::Left);
    let right = chain(ArmSide::Right);
    let current = [Some(state(0.8, 0.7, -0.3, 1.0)); 2];
    let torso = Entity::from_raw_u32(100).unwrap();
    let mut capsules = vec![CapsuleCollider {
        bone: torso,
        region: Region::Torso,
        endpoints: [current[0].unwrap().forward(&left).unwrap().wrist + Vec3::Z * 0.05; 2],
        radius: 0.08,
    }];
    for chain in [left, right] {
        capsules.extend([
            CapsuleCollider {
                bone: chain.upper_arm,
                region: Region::Upper(chain.side),
                endpoints: [chain.rest.upper_arm.position, chain.rest.elbow.position],
                radius: 0.06,
            },
            CapsuleCollider {
                bone: chain.lower_arm,
                region: Region::Forearm(chain.side),
                endpoints: [chain.rest.elbow.position, chain.rest.wrist.position],
                radius: 0.039,
            },
            CapsuleCollider {
                bone: chain.hand,
                region: Region::Hand(chain.side),
                endpoints: [
                    chain.rest.wrist.position,
                    chain.rest.wrist.position + Vec3::X * 0.06,
                ],
                radius: 0.02,
            },
        ]);
    }
    let geometry = CollisionGeometry::new(capsules, &[]);
    let mut body = HashMap::from([(
        torso,
        BoneMotion {
            rotation: Quat::IDENTITY,
            translation: Vec3::ZERO,
        },
    )]);
    body.extend(current[0].unwrap().forward(&left).unwrap().motion.into_iter().flatten());
    body.extend(current[1].unwrap().forward(&right).unwrap().motion.into_iter().flatten());
    let problem = Problem {
        chains: [Some(&left), Some(&right)],
        goals: [
            Some(goal(state(1.0, 0.8, -0.2, 1.2), &left)),
            Some(goal(state(1.0, 0.8, -0.2, 1.2), &right)),
        ],
        geometry: &geometry,
        body: &body,
        body_curve: None,
        tolerance: 64.0 * f32::EPSILON * left.rest.total_arm_length,
    };
    check(problem, current);
}

#[test]
fn matrix_columns_match_serial_differences_including_missing_arm_and_palm() {
    with_linearization_fixture(|problem, current| {
        let evaluation = problem.evaluate(current).unwrap();
        assert!(evaluation.contact_pairs.iter().any(|active| *active));
        let compare = |problem: Problem<'_>, current| {
            let problem = problem.prepare().unwrap();
            let evaluation = problem.evaluate(current).unwrap();
            let serial = serial_linearize(&problem, current, &evaluation);
            let parallel = problem.linearize(current, &evaluation).unwrap();
            assert_eq!(serial.tasks, parallel.tasks);
            assert_eq!(serial.constraints, parallel.constraints);
        };
        compare(problem, current);
        compare(
            Problem {
                chains: [problem.chains[0], None],
                ..problem
            },
            [current[0], None],
        );
        let mut left = *problem.chains[0].unwrap();
        left.finger_rest = Default::default();
        compare(
            Problem {
                chains: [Some(&left), None],
                ..problem
            },
            [current[0], None],
        );
    });
}

#[test]
#[ignore = "Release timing experiment; run alone under a three-core process affinity"]
fn compare_linearization_execution() {
    use std::{hint::black_box, time::Instant};
    let pool = bevy::tasks::AsyncComputeTaskPool::get_or_init(|| {
        bevy::tasks::TaskPoolBuilder::new().num_threads(3).build()
    });
    bevy::tasks::futures_lite::future::block_on(pool.spawn(async {
        with_linearization_fixture(|problem, current| {
            let problem = problem.prepare().unwrap();
            let evaluation = problem.evaluate(current).unwrap();
            let run = |parallel| {
                if parallel {
                    problem
                        .linearize(black_box(current), black_box(&evaluation))
                        .unwrap()
                } else {
                    serial_linearize(&problem, black_box(current), black_box(&evaluation))
                }
            };
            for _ in 0..20 {
                black_box(run(false));
                black_box(run(true));
            }
            for batch in 0..7 {
                // Alternate order to avoid assigning all warm-cache runs to one mode.
                for parallel in if batch % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let start = Instant::now();
                    for _ in 0..200 {
                        black_box(run(parallel));
                    }
                    println!(
                        "batch={batch} parallel={parallel} us_per_linearization={:.3}",
                        start.elapsed().as_secs_f64() * 1.0e6 / 200.0
                    );
                }
            }
        });
    }));
}

// Full recomputation before the FK optimizations, retained only for comparison.
pub(super) fn uncached_kinematics_near(
    problem: &Problem<'_>,
    state: [Option<ArmJoints>; 2],
    reference: Option<&Evaluation>,
) -> Result<Evaluation, CollisionError> {
    let mut arms = [None, None];
    let mut residuals = Vec::new();
    let mut residual_counts = [0; 2];
    let mut previous_count = 0;
    for (side, (((slot, chain), state), goal)) in arms
        .iter_mut()
        .zip(problem.chains)
        .zip(state)
        .zip(problem.goals)
        .enumerate()
    {
        let Some((chain, state)) = chain.zip(state) else {
            continue;
        };
        let pose = state
            .forward(chain)
            .ok_or(CollisionError::InvalidGeometry)?;
        let reference_palm = reference
            .and_then(|r| r.arms.get(side))
            .and_then(Option::as_ref)
            .and_then(|arm| arm.palm);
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
            distance(
                goal.wrist_error(chain, &pose),
                Vec3::ZERO,
                goal.weight.wrist,
            );
            if let Some(elbow) = goal.elbow {
                distance(pose.elbow / scale, elbow / scale, goal.weight.pole);
            }
            if let Some(error) = goal.palm.and_then(palm_error_for_target) {
                distance(error / scale, Vec3::ZERO, goal.weight.palm);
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
            let neutral = goal
                .neutral
                .forward(chain)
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
                        let lever = if goal.neutral_girdle.is_some() && goal.palm.is_some() {
                            crate::tracked_arm::palm_length(chain).map_or(1.0, |palm| palm / scale)
                        } else {
                            1.0
                        };
                        f64::from((q - neutral) * lever * weight.sqrt())
                    }),
            );
            // Unobserved SC motion is estimated from the published
            // rhythm. This is a model prior, not a measured scapula pose.
            let [p, e, _, _, _, _, _, protract, elevate] = state.angles;
            let [rp, re, ..] = crate::girdle::rhythm(p, e);
            let Vec2 { x: np, y: ne } = goal.neutral_girdle.unwrap_or(Vec2::new(rp, re));
            let observed = goal
                .weight
                .wrist
                .max(goal.weight.pole)
                .max(goal.weight.palm);
            residuals.extend(
                [
                    protract - (np + observed * (rp - np)),
                    elevate - (ne + observed * (re - ne)),
                ]
                .map(|v| f64::from(v * (1.0 - goal.shoulder_weight).sqrt())),
            );
        }
        residual_counts[side] = residuals.len() - previous_count;
        previous_count = residuals.len();
        *slot = Some(Arc::new(pose));
    }
    let joint_margin = arms
        .iter()
        .flatten()
        .map(|a| a.joint_margin)
        .fold(f32::INFINITY, f32::min);
    let error = residuals.iter().map(|v| v * v).sum();
    Ok(Evaluation {
        arms,
        clearance: f32::INFINITY,
        joint_margin,
        error,
        residuals,
        residual_counts,
        constraints: Vec::new(),
        contact_pairs: Vec::new(),
    })
}

fn assert_same_evaluation(a: &Evaluation, b: &Evaluation) {
    assert_eq!(a.residual_counts, b.residual_counts);
    assert_eq!(a.residuals, b.residuals);
    assert_eq!(a.constraints, b.constraints);
    assert_eq!(a.contact_pairs, b.contact_pairs);
    assert_eq!(a.clearance, b.clearance);
    assert_eq!(a.joint_margin, b.joint_margin);
    assert_eq!(a.error, b.error);
    for (a, b) in a.arms.iter().zip(&b.arms) {
        match (a, b) {
            (Some(a), Some(b)) => {
                assert_eq!(a.shoulder, b.shoulder);
                assert_eq!(a.elbow, b.elbow);
                assert_eq!(a.wrist, b.wrist);
                assert_eq!(a.palm, b.palm);
                assert_eq!(a.motion, b.motion);
                assert_eq!(a.joint_margins, b.joint_margins);
            }
            (None, None) => {}
            _ => panic!("arm presence differs"),
        }
    }
}

#[test]
fn cached_arm_differences_match_full_fk_residuals_contacts_jacobians_and_solutions() {
    with_linearization_fixture(|problem, initial| {
        let mut no_palm = *problem.chains[0].unwrap();
        no_palm.finger_rest = Default::default();
        for case in 0..8 {
            let mut problem = problem;
            let mut current = initial;
            match case {
                0 => {} // startup neutral tasks, both arms, body and arm contacts
                1 => {
                    for goal in problem.goals.iter_mut().flatten() {
                        goal.neutral_girdle =
                            Some(Vec2::new(goal.neutral.angles[7], goal.neutral.angles[8]));
                        goal.weight = vtuber_core::arm_tracking::ArmBlendWeight {
                            wrist: 0.7,
                            pole: 0.3,
                            palm: 0.2,
                            fingers: 0.0,
                        };
                        goal.shoulder_weight = 0.4;
                    }
                }
                2 => {
                    for goal in problem.goals.iter_mut().flatten() {
                        goal.neutral_girdle = Some(Vec2::ZERO);
                        goal.weight = Default::default();
                        goal.elbow = None;
                        goal.palm = None;
                        goal.shoulder = None;
                    }
                }
                3 | 4 => {
                    for (side, goal) in problem.goals.iter_mut().enumerate() {
                        let chain = problem.chains[side].unwrap();
                        let PalmBasis { normal, forward } =
                            current[side].unwrap().forward(chain).unwrap().palm.unwrap();
                        let half_turn = Quat::from_axis_angle(
                            forward,
                            std::f32::consts::PI + if case == 3 { -1.0e-4 } else { 1.0e-4 },
                        );
                        goal.as_mut().unwrap().palm = Some(PalmBasis {
                            normal: half_turn * normal,
                            forward,
                        });
                    }
                }
                5 => {
                    problem.chains[0] = None;
                    current[0] = None;
                }
                6 => {
                    problem.chains[0] = Some(&no_palm);
                }
                7 => {
                    problem.goals[1] = None;
                    current[0].as_mut().unwrap().angles[3] = 0.0;
                    current[1].as_mut().unwrap().angles[6] = crate::upper_limb::BOUNDS[6].1;
                }
                _ => unreachable!(),
            }
            let optimized = problem.prepare().unwrap();
            let mut full = problem.prepare().unwrap();
            full.full_recomputation = true;
            let evaluation = optimized.evaluate(current).unwrap();
            let reference_evaluation = full.evaluate(current).unwrap();
            assert_same_evaluation(&evaluation, &reference_evaluation);
            for side in 0..2 {
                if current[side].is_none() {
                    continue;
                }
                for index in 0..9 {
                    if matches!(index, 5 | 6)
                        && evaluation.arms[side].as_ref().unwrap().palm.is_none()
                    {
                        continue;
                    }
                    for delta in [-f32::EPSILON.cbrt(), f32::EPSILON.cbrt()] {
                        let mut sample = current;
                        let arm = sample[side].as_mut().unwrap();
                        arm.angles[index] += delta;
                        arm.bound();
                        let partial = optimized
                            .differential_kinematics(sample, side, &evaluation)
                            .unwrap();
                        let whole = full.kinematics_near(sample, Some(&evaluation)).unwrap();
                        assert_same_evaluation(&partial, &whole);
                        let partial = optimized.evaluate_geometry(partial).unwrap();
                        let whole = full.evaluate_geometry(whole).unwrap();
                        assert_same_evaluation(&partial, &whole);
                        assert_eq!(problem.feasible(&partial), problem.feasible(&whole));
                    }
                }
            }
            let a = optimized.linearize(current, &evaluation).unwrap();
            let b = full.linearize(current, &reference_evaluation).unwrap();
            assert_eq!(a.tasks, b.tasks, "task Jacobian case {case}");
            assert_eq!(
                a.constraints, b.constraints,
                "constraint Jacobian case {case}"
            );
            let (a, sa) = optimized.solve_at_resolution(current, 2, 1.0e-3);
            let (b, sb) = full.solve_at_resolution(current, 2, 1.0e-3);
            assert_eq!(a, b, "solution case {case}");
            assert_eq!(format!("{sa:?}"), format!("{sb:?}"));
            assert_same_evaluation(&optimized.evaluate(a).unwrap(), &full.evaluate(b).unwrap());
        }
    });
}

#[test]
#[ignore = "Release FK reuse experiment; run alone under a three-core process affinity"]
fn compare_fk_reuse() {
    use std::{hint::black_box, time::Instant};
    let pool = bevy::tasks::AsyncComputeTaskPool::get_or_init(|| {
        bevy::tasks::TaskPoolBuilder::new().num_threads(3).build()
    });
    bevy::tasks::futures_lite::future::block_on(pool.spawn(async {
        with_linearization_fixture(|problem, current| {
            let mut uncached = problem.prepare().unwrap();
            uncached.full_recomputation = true;
            let mut cached = problem.prepare().unwrap();
            cached.whole_arm_differences = true;
            let partial = problem.prepare().unwrap();
            let variants = [
                ("full", uncached),
                ("neutral_cache", cached),
                ("single_arm", partial),
            ];
            let evaluations = variants
                .each_ref()
                .map(|(_, p)| p.evaluate(current).unwrap());
            let mut jacobian_us = [Vec::new(), Vec::new(), Vec::new()];
            let mut solve_us = [Vec::new(), Vec::new(), Vec::new()];
            for sample in 0..80 {
                // Rotate the order, including warmup, with all variants on one fixture.
                for offset in 0..3 {
                    let i = (sample + offset) % 3;
                    let start = Instant::now();
                    black_box(
                        variants[i]
                            .1
                            .linearize(black_box(current), black_box(&evaluations[i]))
                            .unwrap(),
                    );
                    let jacobian = start.elapsed().as_secs_f64() * 1.0e6;
                    let start = Instant::now();
                    black_box(
                        variants[i]
                            .1
                            .solve_at_resolution(black_box(current), 2, 1.0e-3),
                    );
                    let solve = start.elapsed().as_secs_f64() * 1.0e6;
                    if sample >= 20 {
                        jacobian_us[i].push(jacobian);
                        solve_us[i].push(solve);
                    }
                }
            }
            for (i, (name, _)) in variants.iter().enumerate() {
                for (metric, samples) in [
                    ("jacobian", &mut jacobian_us[i]),
                    ("solve", &mut solve_us[i]),
                ] {
                    samples.sort_by(f64::total_cmp);
                    println!(
                        "variant={name} metric={metric} samples={} p50_us={:.3} p95_us={:.3}",
                        samples.len(),
                        samples[samples.len() / 2],
                        samples[samples.len() * 95 / 100]
                    );
                }
            }
        });
    }));
}
