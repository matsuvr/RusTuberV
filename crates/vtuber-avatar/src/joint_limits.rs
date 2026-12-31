//! Full-rotation k-DOP shoulder ROM fitted to four CMU range-of-motion clips.
//! This empirical admissible region is not a population maximum or a personal
//! passive-tissue measurement. Fixed source-model ranges and skin collision
//! constrain the elbow/radioulnar DOFs; the CMU shoulder fit does not claim to.

use crate::arm::ArmChainBinding;
use bevy::prelude::{Quat, Vec3};

mod data {
    include!("data/cmu_shoulder_rom.rs");
}

// Chart boundary, paired CMU planes, and the two humeral twist stops.
pub(crate) const SHOULDER_MARGINS: usize = 1 + 2 * data::SHOULDER_ROM.len() + 2;
pub(crate) type ShoulderMargins = [f32; SHOULDER_MARGINS];

/// Conservative angular distance to the ROM boundary in the source's right
/// anatomical T-reference. A full rotation couples direction and axial roll.
pub(crate) fn shoulder_margins(
    chain: &ArmChainBinding,
    girdle: Quat,
    upper: Quat,
) -> Option<(ShoulderMargins, f32)> {
    let reference = crate::shoulder::from_coordinates(
        chain,
        crate::shoulder::ShoulderCoordinates {
            plane: Some(0.0),
            elevation: std::f32::consts::FRAC_PI_2,
            axial: 0.0,
        },
    )?;
    let q = (girdle.inverse() * upper * reference.inverse()).normalize();
    let axis = chain.side.reflect_axial(q.xyz());
    let mut q = Quat::from_xyzw(axis.x, axis.y, axis.z, q.w);
    if q.w < 0.0 {
        q = -q;
    }
    let (axis, angle) = q.to_axis_angle();
    let v = axis * angle;
    // The SO(3) logarithm derivative is bounded by pi/2 on this principal
    // chart. Keep distance to the pi boundary as well: path certification
    // must not silently wrap its coordinates at that boundary.
    let chart_margin = std::f32::consts::PI - angle;
    let mut margins = [chart_margin; SHOULDER_MARGINS];
    let planes = data::SHOULDER_ROM
        .into_iter()
        .flat_map(|[x, y, z, min, max]| {
            let value = Vec3::new(x, y, z).dot(v);
            [
                (value - min) / std::f32::consts::FRAC_PI_2,
                (max - value) / std::f32::consts::FRAC_PI_2,
            ]
        });
    // A globe angle alone cannot constrain the elbow hinge in the moving
    // shoulder frame. In the anatomical T reference +X is the internal
    // rotation axis on both sides after reflection. Projecting onto (w,x)
    // removes swing. Bound the resulting half-angle by the same axial stops
    // as the globe, without dividing by the swing projection near a pole.
    // These unit linear forms in q share the path's quaternion curvature bound.
    let [_, _, (lo, hi), ..] = crate::upper_limb::BOUNDS;
    let (sl, cl) = (lo * 0.5).sin_cos();
    let (sh, ch) = (hi * 0.5).sin_cos();
    let twist = [q.x * cl - q.w * sl, q.w * sh - q.x * ch];
    for (margin, value) in margins.iter_mut().skip(1).zip(planes.chain(twist)) {
        *margin = value;
    }
    Some((margins, chart_margin))
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic
    )]
    use crate::arm::ArmSide;
    use crate::upper_limb::tests::{chain, raised_elbow, state};

    #[test]
    fn raised_elbow_cannot_reverse_by_combining_swing_and_twist() {
        // Crossed-hands replay, 12.73 s. All nine scalar angles and the
        // fitted planes admit this pose, but the hinge has turned backwards.
        for side in [ArmSide::Left, ArmSide::Right] {
            let binding = chain(side);
            let joints = raised_elbow();
            assert!(joints.valid());
            let arm = joints.forward(&binding).unwrap();
            let (planes, twist) = arm.joint_margins.split_at(super::SHOULDER_MARGINS - 2);
            assert!(planes.iter().all(|&v| v >= 0.0));
            assert!(twist[0] < 0.0 && arm.joint_margin < 0.0);
            let start = state(0.5, 1.0, 0.0, 1.2);
            let problem = crate::upper_limb_solver::Problem {
                chains: [Some(&binding), None],
                goals: [None; 2],
                geometry: &Default::default(),
                body: &Default::default(),
                body_curve: None,
                tolerance: 0.0,
            };
            assert!(!crate::upper_limb_path::check_transition(
                &problem,
                [Some(start), None],
                [Some(joints), None],
            ));
        }
    }

    #[test]
    fn independent_ranges_admit_combinations_rejected_by_full_rotation_data() {
        let left = chain(ArmSide::Left);
        let right = chain(ArmSide::Right);
        let mut rejected = 0;
        let mut accepted = 0;
        let mut pose_dependent = 0;
        for p in [-1.5, 0.0, 0.8, 1.5, 2.2] {
            for e in [0.17, 0.7, 1.57, 2.5, 3.0] {
                let mut decisions = Vec::new();
                for a in [-1.5, -0.8, 0.0, 0.34] {
                    let state = state(p, e, a, 1.0);
                    assert!(state.valid());
                    let l = state.forward(&left).unwrap();
                    let r = state.forward(&right).unwrap();
                    assert!((l.joint_margin - r.joint_margin).abs() < 3.0e-6);
                    decisions.push(l.joint_margin >= 0.0);
                    if l.joint_margin < 0.0 {
                        rejected += 1;
                    } else {
                        accepted += 1;
                    }
                }
                if decisions.iter().any(|v| *v) && decisions.iter().any(|v| !*v) {
                    pose_dependent += 1;
                }
            }
        }
        assert!(
            rejected > 0 && accepted > 0 && pose_dependent > 0,
            "{accepted}/{rejected}/{pose_dependent}"
        );
        assert!(
            state(0.0, 0.17, 0.0, 0.0)
                .forward(&left)
                .unwrap()
                .joint_margin
                > 0.0
        );
    }
}
