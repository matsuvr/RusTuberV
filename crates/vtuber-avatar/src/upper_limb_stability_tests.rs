//! Sensor-to-render regression: filtering alone cannot certify elbow stability.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]
use super::tests::{rig, update_after_worker};
use super::*;
use vtuber_core::arm_tracking::{
    ArmLandmarks, HandWorldLandmarks, PoseArmFrame, PoseArmObservation, PoseWorldLandmark,
};
use vtuber_tracking::arm_tracking::{ArmTrackingProfile, ArmTrackingState, step_arm_tracking};

#[test]
fn free_reach_preserves_small_steps_and_brakes_large_unsupported_swings() {
    let chain = crate::upper_limb::tests::chain(crate::arm::ArmSide::Left);
    let pose = |bend| crate::upper_limb::tests::state(0.6, 0.8, -0.2, bend);
    let start = pose(0.7);
    let motion = ArmMotion {
        sample: Some(start),
        ..Default::default()
    };
    let small = motion.free_reach(&chain, pose(0.71));
    assert!((small.angles[3] - 0.71).abs() < 0.0001);
    let fast = motion.free_reach(&chain, pose(1.05));
    assert!(fast.valid() && fast.angles[3] > 0.71 && fast.angles[3] < 1.05);
    let project = ArmJoints::wrist_projection(&chain);
    let travel = project(fast).unwrap().distance(project(start).unwrap());
    assert!(travel < 0.081 * chain.rest.total_arm_length);
}

#[test]
fn an_elbow_that_already_carried_the_wrist_does_not_add_a_second_sweep() {
    let chain = crate::upper_limb::tests::chain(crate::arm::ArmSide::Left);
    let start = crate::upper_limb::tests::state(0.6, 0.8, -0.2, 0.7);
    let end = crate::upper_limb::tests::state(0.6, 0.8, -0.2, 0.9);
    let project = ArmJoints::arm_projection(&chain);
    let [elbow, wrist] = project(start).unwrap();
    let [_, predicted] = project(end).unwrap();
    let mut goal = ArmGoal::resting(&chain, Default::default()).unwrap();
    let origin = chain.rest.upper_arm.position;
    goal.shoulder = Some(origin);
    goal.elbow = Some(origin + elbow);
    let at = origin + wrist;
    let step = predicted - wrist;
    let motion = ArmMotion {
        sample: Some(start),
        misses: 1,
        ..Default::default()
    };
    goal.wrist = at;
    motion.correct_from_elbow(&mut goal, &chain, end);
    let traveled = (goal.wrist - at).dot(step) / step.length_squared();
    assert!(traveled > 0.0 && traveled <= 1.0);
    let carried = at + step;
    goal.wrist = carried;
    motion.correct_from_elbow(&mut goal, &chain, end);
    assert!(goal.wrist.distance(carried) < 1e-6);
    let ahead = at + 1.5 * step;
    goal.wrist = ahead;
    motion.correct_from_elbow(&mut goal, &chain, end);
    assert_eq!(goal.wrist, ahead);
}

#[test]
fn a_quiet_elbow_does_not_amplify_small_wrist_oscillations_during_a_gap() {
    let chain = crate::upper_limb::tests::chain(crate::arm::ArmSide::Left);
    let pose = |angle| crate::upper_limb::tests::state(0.6, 0.8, -0.2, angle);
    let start = pose(0.7);
    let project = ArmJoints::arm_projection(&chain);
    let [elbow, wrist] = project(start).unwrap();
    let origin = chain.rest.upper_arm.position;
    let mut goal = ArmGoal::resting(&chain, Default::default()).unwrap();
    goal.shoulder = Some(origin);
    goal.elbow = Some(origin + elbow);
    let motion = ArmMotion {
        sample: Some(start),
        misses: 1,
        ..Default::default()
    };
    for angle in [0.69, 0.71] {
        let step = pose(angle);
        let [_, predicted] = project(step).unwrap();
        goal.wrist = origin + wrist;
        motion.correct_from_elbow(&mut goal, &chain, step);
        assert!(goal.wrist.distance(origin + wrist) < 0.1 * wrist.distance(predicted));
    }
}

#[test]
fn a_reversing_upper_arm_transports_the_current_bend_without_the_old_velocity() {
    for side in [crate::arm::ArmSide::Left, crate::arm::ArmSide::Right] {
        let chain = crate::upper_limb::tests::chain(side);
        let project = ArmJoints::arm_projection(&chain);
        let start = crate::upper_limb::tests::state(0.6, 0.8, -0.2, 0.7);
        let next = crate::upper_limb::tests::state(0.6, 1.0, -0.2, 0.9);
        let [u, w] = project(start).unwrap();
        let [v, z] = project(next).unwrap();
        let motion = ArmMotion {
            sample: Some(start),
            misses: 1,
            ..Default::default()
        };
        let [from, to] = motion.elbow_forecast(v, &chain, next).unwrap();
        assert_eq!(from, w);
        assert!(to.distance(z) < 1e-6);
        let measured = (u * 2.0 - v).normalize() * u.length();
        let forecast = motion.elbow_forecast(measured, &chain, next).unwrap();
        let [_, end] = forecast;
        let lower = end - measured;
        assert!((lower.length() - (w - u).length()).abs() < 1e-6);
        assert!((measured.angle_between(lower) - u.angle_between(w - u)).abs() < 1e-5);
        assert_eq!(
            motion.elbow_forecast(measured, &chain, next),
            Some(forecast)
        );
    }
}

#[test]
fn displayed_wrist_damps_alternating_bends_then_tracks_a_sweep_through_loss() {
    use vtuber_core::arm_tracking::{
        ArmBlendWeight, ArmBlendWeights, ArmControlFrame, ArmTrackingTarget, ArmTrackingTargets,
    };
    let (mut app, root, left, right) = rig();
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_secs_f32(RENDER_INTERVAL_SECONDS),
    ));
    let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
    app.world_mut().resource_mut::<ArmSourceSelection>().mode = ArmPoseSourceKind::TrackedPose;
    let target = |angle, elevation| {
        let pose = crate::upper_limb::tests::state(0.6, elevation, -0.2, angle)
            .forward(&left)
            .unwrap();
        let relative =
            |p: Vec3| ((p - left.rest.upper_arm.position) / left.rest.total_arm_length).to_array();
        ArmTrackingTarget {
            wrist: relative(pose.wrist),
            elbow_pole: relative(pose.elbow),
            palm_normal: None,
            palm_forward: None,
            fingers: None,
        }
    };
    let mut motion = Vec::new();
    for seq in 1_u64..=100 {
        let visible = seq <= 40 || (46..=48).contains(&seq) || seq > 70;
        let guided = (49..=60).contains(&seq);
        let fading = (63..=70).contains(&seq);
        let bend = if seq > 70 {
            // After reacquisition, deliver two intervals of travel at once.
            0.7 + 0.115 * (seq.saturating_sub(75) / 2) as f32
        } else if (16..=29).contains(&seq) {
            // Alternate around the same pose, then hold still before the sweep.
            0.7 + if seq % 2 == 0 { 0.12 } else { -0.12 }
        } else if seq >= 46 {
            0.88 // The hand reversed while hidden.
        } else if visible {
            0.7 + 0.07 * (seq.min(40_u64).saturating_sub(32)) as f32
        } else {
            0.1 // A held target contradicting the visible sweep.
        };
        let mut sample = target(bend, 0.8);
        if guided {
            // ElbowOnly transports the last forearm without a wrist measurement.
            let lift = (seq - 48) as f32 * 0.035;
            let elbow = target(bend, 0.8 + lift).elbow_pole;
            let turn = Quat::from_rotation_arc(
                Vec3::from_array(sample.elbow_pole).normalize(),
                Vec3::from_array(elbow).normalize(),
            );
            sample.elbow_pole = elbow;
            sample.wrist = (turn * Vec3::from_array(sample.wrist)).to_array();
        }
        let t = vtuber_core::MonoTimeNs(seq * 33_333_333);
        *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
            generation: Some(generation),
            view_to_model: Quat::IDENTITY,
            frame: Some(ArmControlFrame {
                source_seq: vtuber_core::FrameSeq(seq),
                captured_at: t,
                produced_at: t,
                thorax: fading.then_some(vtuber_core::arm_tracking::ThoraxTarget {
                    rotation: Quat::IDENTITY.to_array(),
                    shoulder_offsets: [[0.0, -0.06, 0.0]; 2],
                    weight: 1.0,
                }),
                position_source: [
                    if visible {
                        ArmPositionSource::Wrist
                    } else if guided {
                        ArmPositionSource::ElbowOnly
                    } else {
                        ArmPositionSource::Missing
                    },
                    ArmPositionSource::Missing,
                ],
                targets: ArmTrackingTargets {
                    left: Some(sample),
                    right: None,
                },
                weights: ArmBlendWeights {
                    left: ArmBlendWeight {
                        wrist: if fading { 0.98 } else { 1.0 },
                        pole: 1.0,
                        ..Default::default()
                    },
                    right: Default::default(),
                },
            }),
        };
        update_after_worker(&mut app);
        update_after_worker(&mut app);
        let position = |entity| {
            app.world()
                .get::<GlobalTransform>(entity)
                .unwrap()
                .translation()
        };
        let wrist = position(right.hand);
        motion.push(wrist);
        if seq >= 39 {
            let state = app.world().resource::<UpperLimbState>();
            assert_eq!(state.motion[1].coast.is_some(), !visible);
            assert!(state.path.current[1].unwrap().valid());
            assert!(
                (wrist.distance(position(right.lower_arm)) - right.rest.forearm_length).abs()
                    < 2e-6
            );
            if fading {
                // A new shoulder centre must not be added to an absolute
                // hand position on every loss tick.
                let goal = state.solved_goals.unwrap()[1].unwrap();
                let origin = goal.shoulder.unwrap_or(right.rest.upper_arm.position);
                let projected =
                    ArmJoints::arm_projection(&right)(state.motion[1].coast.unwrap()).unwrap();
                assert!((goal.elbow.unwrap() - origin).distance(projected[0]) < 1e-5);
                assert!((goal.wrist - origin).distance(projected[1]) < 1e-5);
            }
        }
    }
    let jitter = motion[16..29]
        .windows(2)
        .map(|w| w[0].distance(w[1]))
        .sum::<f32>()
        / 12.0;
    // The sweep starts on observation 33. Check both onset and total travel.
    let start = motion[31];
    assert!(jitter < 0.015, "mean wrist step {jitter} m");
    assert!(start.distance(motion[32]) > 0.0075);
    assert!(start.distance(motion[33]) > 0.022);
    assert!(start.distance(motion[39]) > 0.13);
    let wrists = &motion[38..];
    let velocity = wrists[1] - wrists[0];
    assert!(velocity.length() > 1e-4);
    assert!(velocity.dot(wrists[2] - wrists[1]) > 0.0);
    assert!(wrists[5].distance(wrists[6]) < 1e-5);
    assert!(velocity.dot(wrists[7] - wrists[6]) < 0.0);
    assert!(wrists[6].distance(wrists[9]) > 1e-4);
    // The elbow continues to lift after wrist inertia has expired.
    // Losing both joints must not send the hand back to an old anchor.
    assert!(wrists[21].y > wrists[14].y + 0.01, "{:?}", &wrists[14..]);
    assert!(wrists[21].distance(wrists[23]) < 1e-5);

    // Check speed changes on the final hand bone, alongside total travel
    // so that slowing the entire reach cannot pass as smoother movement.
    let reach = &motion[77..100];
    let mean_step_change = reach
        .windows(3)
        .map(|p| (p[2] - p[1]).distance(p[1] - p[0]))
        .sum::<f32>()
        / (reach.len() - 2) as f32;
    assert!(mean_step_change < 0.008, "{mean_step_change} m");
    assert!(motion[77].distance(motion[99]) > 0.28);
}

#[test]
fn slow_image_sweep_moves_the_displayed_hand_continuously() {
    use vtuber_core::arm_tracking::{ArmImageLandmarks, PoseInferenceTrace};
    for (stride, noise) in [(0.0006, 0.0), (0.004, 0.025), (0.012, 0.04), (0.020, 0.03)] {
        let (mut app, root, left, right) = rig();
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f32(RENDER_INTERVAL_SECONDS),
        ));
        let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
        app.world_mut().resource_mut::<ArmSourceSelection>().mode = ArmPoseSourceKind::TrackedPose;
        let mut tracking = ArmTrackingState::new();
        let mut path = Vec::new();
        let profile = ArmTrackingProfile::default();
        let point = |v: Vec3| PoseWorldLandmark {
            meters: [v.x, -v.y, -v.z],
            visibility: Some(1.0),
            presence: Some(1.0),
        };
        for tick in 0..180_u64 {
            // One late camera frame in four. The display gets 3, 1, 2, 2 ticks per image.
            let sample = (tick - u64::from(tick % 8 == 2)) / 2;
            let elapsed = sample.saturating_sub(30);
            let error = noise * (elapsed as f32 * 1.5).sin();
            let bend = 0.8 + stride * elapsed as f32 + error;
            let pose = crate::upper_limb::tests::state(0.6, 0.8, -0.2, bend)
                .forward(&left)
                .unwrap();
            let arm = ArmLandmarks {
                shoulder: point(pose.shoulder),
                elbow: point(pose.elbow),
                wrist: point(pose.wrist),
                hand: Some(HandWorldLandmarks {
                    landmarks: [point(Vec3::ZERO); 21],
                    handedness_score: None,
                }),
            };
            let project = |v: Vec3| {
                let p = (v - pose.shoulder) * 0.4;
                [0.5 + p.x, 0.5 - p.y]
            };
            let image = ArmImageLandmarks {
                shoulder: project(pose.shoulder),
                elbow: project(pose.elbow),
                wrist: project(pose.wrist),
            };
            let captured = vtuber_core::MonoTimeNs(sample * 1_000_000_000 / 30);
            let frame = PoseArmFrame {
                source_seq: vtuber_core::FrameSeq(sample + 1),
                captured_at: captured,
                inference_finished_at: captured,
                trace: Some(PoseInferenceTrace {
                    image_size: [512, 512],
                    started_at: captured,
                    pose_interval: [captured; 2],
                    hand_pending: false,
                    hand_interval: None,
                    detected_hands: Some(1),
                    pose_image: [Some(image), None],
                    hand_image: [None; 2],
                }),
                observation: Some(PoseArmObservation {
                    hips: None,
                    left: arm,
                    right: ArmLandmarks { hand: None, ..arm },
                }),
            };
            let now = vtuber_core::MonoTimeNs(tick * 1_000_000_000 / 60);
            let (next, control) = step_arm_tracking(&tracking, Some(&frame), now, &profile);
            tracking = next;
            *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
                generation: Some(generation),
                frame: control,
                view_to_model: Quat::IDENTITY,
            };
            update_after_worker(&mut app);
            let wrist = app
                .world()
                .get::<GlobalTransform>(right.hand)
                .unwrap()
                .translation();
            path.push(wrist);
        }
        // Compare changes in displacement with the mean step on the same bone.
        // Retain the travel of the underlying arc, including at sub-milliradian speed.
        let sweep = &path[102..];
        let mean_step =
            sweep.windows(2).map(|p| p[1].distance(p[0])).sum::<f32>() / (sweep.len() - 1) as f32;
        let change = (sweep
            .windows(3)
            .map(|p| (p[2] - p[1]).distance_squared(p[1] - p[0]))
            .sum::<f32>()
            / (sweep.len() - 2) as f32)
            .sqrt();
        let expected = 2.0 * right.rest.forearm_length * (38.0 * stride / 2.0).sin();
        assert!(path[179].distance(path[102]) > 0.8 * expected);
        assert!(
            change < 0.22 * mean_step,
            "{stride}: {}",
            change / mean_step
        );
    }
}

#[test]
fn stationary_camera_noise_at_30_hz() {
    stationary_camera_noise(30, false);
}

#[test]
fn stationary_camera_noise_at_60_hz() {
    stationary_camera_noise(60, false);
}

#[test]
fn stationary_camera_noise_at_120_hz() {
    stationary_camera_noise(120, false);
}

#[test]
fn stationary_camera_noise_with_head_and_torso_collision() {
    stationary_camera_noise(60, true);
}

#[test]
fn mixed_landmark_noise_does_not_gain_energy_in_the_final_bones() {
    // Same metric on both sides: squared displacement of elbow AND wrist in
    // meters, relative to the settled pose. Angular gain near an extended arm
    // is not bounded by a Cartesian gain of one; flexion steps are checked
    // separately below. This is a regression for this feasible bent posture,
    // not a global contraction claim about constrained inverse kinematics.
    for phase_offset in [0.0_f32, std::f32::consts::FRAC_PI_2, std::f32::consts::PI] {
        let noise: Vec<_> = (0..150)
            .map(|sample| {
                std::array::from_fn(|joint| {
                    std::array::from_fn(|axis| {
                        if sample >= 120 {
                            return 0.0; // Include a second of the settling tail.
                        }
                        let phase = phase_offset * (joint * 3 + axis) as f32;
                        [(0.5, 0.4), (3.0, 0.35), (7.0, 0.25)]
                            .into_iter()
                            .map(|(hz, amplitude)| {
                                amplitude
                                    * (std::f32::consts::TAU * hz * sample as f32 / 30.0 + phase)
                                        .sin()
                            })
                            .sum::<f32>()
                            * 0.01
                    })
                })
            })
            .collect();
        for fps in [30, 60, 120] {
            let (raw, [elbow, wrist]) = arm_noise_response(fps, true, &noise);
            let rendered = elbow + wrist;
            assert!(
                rendered <= raw,
                "{fps} Hz, phase={phase_offset}: final Cartesian energy gain={}",
                rendered / raw
            );
            assert!(
                rendered > raw * 0.001,
                "tracking must still follow the motion"
            );
        }
    }
}

#[test]
fn wrist_only_noise_is_attenuated_before_it_reaches_the_elbow() {
    let noise: Vec<_> = (0..150)
        .map(|tick| {
            let t = std::f32::consts::TAU * tick as f32 / 30.0;
            let wrist = [3.0, 7.0, 12.0].map(|hz| 0.012 * (hz * t).sin());
            [[0.0; 3], wrist]
        })
        .collect();
    for fps in [30, 60, 120] {
        let (raw, [elbow, wrist]) = arm_noise_response(fps, true, &noise);
        assert!(wrist > 0.0 && wrist + elbow < raw);
        assert!(
            elbow < 0.25 * wrist,
            "{fps} Hz: elbow={elbow}, wrist={wrist}"
        );
    }
}

fn stationary_camera_noise(fps: u32, with_body: bool) {
    let noise: Vec<[[f32; 3]; 2]> =
        serde_json::from_str(include_str!("../tests/fixtures/stationary_arm_noise.json")).unwrap();
    arm_noise_response(fps, with_body, &noise);
}

fn arm_noise_response(fps: u32, with_body: bool, noise: &[[[f32; 3]; 2]]) -> (f64, [f64; 2]) {
    let (mut app, root, left, right) = rig();
    if with_body {
        use crate::collision::{CapsuleCollider, CollisionGeometry, Region};
        use bevy_vrm1::prelude::RestTransform;
        let mut spawn = |height| {
            let local = Transform::from_translation(Vec3::Y * height);
            app.world_mut()
                .spawn((
                    local,
                    GlobalTransform::from(local),
                    RestTransform(local),
                    RestGlobalTransform(GlobalTransform::from(local)),
                    ChildOf(root),
                ))
                .id()
        };
        let chest = spawn(1.2);
        let head = spawn(1.6);
        let mut binding = app.world_mut().get_mut::<AvatarBinding>(root).unwrap();
        binding.chest = Some(chest);
        binding.head = head;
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
            capsules.extend([
                CapsuleCollider {
                    bone: chain.upper_arm,
                    region: Region::Upper(chain.side),
                    endpoints: [chain.rest.upper_arm.position, chain.rest.elbow.position],
                    radius: 0.035,
                },
                CapsuleCollider {
                    bone: chain.lower_arm,
                    region: Region::Forearm(chain.side),
                    endpoints: [chain.rest.elbow.position, chain.rest.wrist.position],
                    radius: 0.03,
                },
            ]);
        }
        app.world_mut().get_mut::<AvatarCollision>(root).unwrap().0 =
            Ok(std::sync::Arc::new(CollisionGeometry::new(capsules, &[])));
    }
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_secs_f64(1.0 / f64::from(fps)),
    ));
    let mut mirror = crate::mirror::AvatarMotionMirror::default();
    let mirrored = fps == 60;
    if !mirrored {
        mirror.toggle();
    }
    app.insert_resource(mirror);
    let (displayed, side) = if mirrored { (right, 1) } else { (left, 0) };
    app.world_mut().resource_mut::<ArmSourceSelection>().mode = ArmPoseSourceKind::TrackedPose;
    let generation = app.world().get::<AvatarBinding>(root).unwrap().generation;
    let wanted = crate::upper_limb::tests::state(0.86, 0.97, 0.18, 1.94);
    let pose = wanted.forward(&left).unwrap();
    let point = |v: Vec3| PoseWorldLandmark {
        meters: [v.x, -v.y, -v.z],
        visibility: Some(1.0),
        presence: Some(1.0),
    };
    let arm = ArmLandmarks {
        shoulder: point(pose.shoulder),
        elbow: point(pose.elbow),
        wrist: point(pose.wrist),
        // Detection presence admits the arm. A degenerate synthetic hand
        // supplies no palm/finger goal, isolating positional sensor noise.
        hand: Some(HandWorldLandmarks {
            landmarks: [point(Vec3::ZERO); 21],
            handedness_score: None,
        }),
    };
    let missing = ArmLandmarks { hand: None, ..arm };
    let profile = ArmTrackingProfile::default();
    let mut tracking = ArmTrackingState::new();
    let mut previous: Option<(Vec3, f32)> = None;
    let mut largest_elbow_step = 0.0_f32;
    let mut largest_flexion_step = 0.0_f32;
    let mut elbow_positions = Vec::new();
    let mut settled_endpoints = None;
    let mut input_energy = 0.0_f64;
    let mut output_energy = [0.0_f64; 2];
    for tick in 0..fps * 8 {
        let sample = (tick / (fps / 30)).saturating_sub(90) as usize;
        let mut observed = arm;
        if tick >= fps * 3
            && let Some(offset) = noise.get(sample)
        {
            observed.elbow =
                point(pose.elbow + Vec3::from_array(offset[0]) * left.rest.total_arm_length);
            observed.wrist =
                point(pose.wrist + Vec3::from_array(offset[1]) * left.rest.total_arm_length);
        }
        let now = vtuber_core::MonoTimeNs((tick as u64 * 1_000_000_000) / fps as u64);
        let captured =
            vtuber_core::MonoTimeNs((tick as u64 / (fps as u64 / 30)) * 1_000_000_000 / 30);
        let frame = PoseArmFrame {
            source_seq: vtuber_core::FrameSeq(tick as u64 / (fps as u64 / 30) + 1),
            captured_at: captured,
            inference_finished_at: captured,
            trace: None,
            observation: Some(PoseArmObservation {
                hips: None,
                left: observed,
                right: missing,
            }),
        };
        let (next, control) = step_arm_tracking(&tracking, Some(&frame), now, &profile);
        tracking = next;
        *app.world_mut().resource_mut::<TrackedArmControl>() = TrackedArmControl {
            generation: Some(generation),
            frame: control,
            view_to_model: Quat::IDENTITY,
        };
        update_after_worker(&mut app);
        if tick < fps * 3 {
            settled_endpoints = Some([
                app.world()
                    .get::<GlobalTransform>(displayed.lower_arm)
                    .unwrap()
                    .translation(),
                app.world()
                    .get::<GlobalTransform>(displayed.hand)
                    .unwrap()
                    .translation(),
            ]);
            continue;
        }
        let control = control.unwrap();
        assert_eq!(control.weights.left.wrist, 1.0);
        assert_eq!(control.weights.left.pole, 1.0);
        assert!(matches!(
            app.world().get::<SolveStatus>(root),
            Some(SolveStatus::Feasible { .. })
        ));
        let joints = app.world().resource::<UpperLimbState>().path.current[side].unwrap();
        assert!(joints.valid());
        // Measure the rendered humerus relative to the rendered girdle.
        let rotation = |entity| {
            app.world()
                .get::<GlobalTransform>(entity)
                .unwrap()
                .rotation()
        };
        let girdle = rotation(displayed.shoulder.unwrap())
            * displayed.rest.shoulder.unwrap().global_rotation.inverse();
        let upper =
            rotation(displayed.upper_arm) * displayed.rest.upper_arm.global_rotation.inverse();
        let (margins, _) =
            crate::joint_limits::shoulder_margins(&displayed, girdle, upper).unwrap();
        assert!(margins.into_iter().all(|margin| margin >= 0.0));
        assert!(
            joints.angles[3] > 60.0_f32.to_radians(),
            "tracking must not silently freeze at rest"
        );
        let p = |e| app.world().get::<GlobalTransform>(e).unwrap().translation();
        let elbow = p(displayed.lower_arm);
        for ((current, baseline), energy) in [elbow, p(displayed.hand)]
            .into_iter()
            .zip(settled_endpoints.unwrap())
            .zip(&mut output_energy)
        {
            *energy += f64::from(current.distance_squared(baseline));
        }
        if let Some(offset) = noise.get(sample) {
            input_energy += offset
                .iter()
                .map(|point| {
                    f64::from(
                        (Vec3::from_array(*point) * left.rest.total_arm_length).length_squared(),
                    )
                })
                .sum::<f64>();
        }
        assert!(
            (p(displayed.upper_arm).distance(elbow) - displayed.rest.upper_arm_length).abs()
                < 2.0e-6
        );
        assert!((elbow.distance(p(displayed.hand)) - displayed.rest.forearm_length).abs() < 2.0e-6);
        if with_body {
            let state = app.world().resource::<UpperLimbState>();
            let mut motions = state.path.body.as_ref().unwrap().motions().unwrap();
            for (chain, joints) in [left, right].iter().zip(state.path.current) {
                motions.extend(joints.unwrap().forward(chain).unwrap().motion.into_iter().flatten());
            }
            let geometry = app
                .world()
                .get::<AvatarCollision>(root)
                .unwrap()
                .0
                .as_ref()
                .unwrap();
            assert!(
                geometry
                    .pose_is_clear(&|bone| motions.get(&bone).copied(), 2.0e-6)
                    .unwrap()
            );
        }
        if let Some((prev_elbow, prev_angle)) = previous {
            largest_elbow_step =
                largest_elbow_step.max(elbow.distance(prev_elbow) * fps as f32 / 60.0);
            largest_flexion_step =
                largest_flexion_step.max((joints.angles[3] - prev_angle).abs() * fps as f32 / 60.0);
        }
        previous = Some((elbow, joints.angles[3]));
        elbow_positions.push(elbow);
    }
    let mean = elbow_positions.iter().copied().sum::<Vec3>() / elbow_positions.len() as f32;
    let rms = (elbow_positions
        .iter()
        .map(|p| p.distance_squared(mean))
        .sum::<f32>()
        / elbow_positions.len() as f32)
        .sqrt();
    eprintln!(
        "{fps} Hz, body={with_body}: elbow RMS={rms}m, step@60={largest_elbow_step}m, flexion step@60={}deg",
        largest_flexion_step.to_degrees()
    );
    // Quiet posture: no visible one-frame twitch at any render rate.
    assert!(largest_elbow_step < 0.0015);
    assert!(largest_flexion_step < 0.5_f32.to_radians());
    assert!(rms < 0.004);
    (input_energy, output_energy)
}
