use crate::system_set::VrmSystemSets;
use crate::vrm::gltf::extensions::vrmc_spring_bone::{ColliderShape, SpringBoneLimit};
use crate::vrm::spring_bone::limit::{WorldSpringLimit, rotation_arc};
use crate::vrm::spring_bone::{SpringJointProps, SpringJointState, SpringRoot};
use bevy::app::App;
use bevy::math::{Mat4, Vec3};
use bevy::prelude::*;
use bevy::time::Time;
use bevy::transform::TransformSystems;

pub struct SpringBoneUpdatePlugin;

impl Plugin for SpringBoneUpdatePlugin {
    fn build(
        &self,
        app: &mut App,
    ) {
        app.add_systems(
            PostUpdate,
            update_spring_bones
                .in_set(VrmSystemSets::SpringBone)
                .after(VrmSystemSets::PropagateAfterExpressions)
                .before(TransformSystems::Propagate),
        );
    }
}

fn update_spring_bones(
    mut transforms: Query<(&mut Transform, &mut GlobalTransform)>,
    mut joints: Query<(
        &ChildOf,
        &mut SpringJointState,
        &SpringJointProps,
        Option<&SpringBoneLimit>,
    )>,
    spring_roots: Query<&SpringRoot>,
    parents: Query<&ChildOf>,
    time: Res<Time>,
) {
    let delta_time = time.delta_secs();
    let mut intermediates = Vec::new();
    for spring_root in spring_roots.iter() {
        let center_gtf = spring_root
            .center_node
            .and_then(|center| transforms.get(center).ok())
            .map(|(_, gtf)| gtf)
            .copied();
        let mut previous_head = None;
        for joint in spring_root.joints.iter().copied() {
            let Ok((child_of, mut state, props, limit)) = joints.get_mut(joint) else {
                continue;
            };
            // Propagate the previous solved head through any skipped glTF nodes.
            if let Some(previous) = previous_head {
                let mut ancestor = child_of.parent();
                intermediates.clear();
                while ancestor != previous {
                    let Ok(parent) = parents.get(ancestor) else { break };
                    intermediates.push(ancestor);
                    ancestor = parent.parent();
                }
                if ancestor == previous && !intermediates.is_empty() {
                    let Ok((_, global)) = transforms.get(previous) else { continue };
                    let mut global = *global;
                    for &node in intermediates.iter().rev() {
                        let Ok((local, mut stored)) = transforms.get_mut(node) else { break };
                        global = global.mul_transform(*local);
                        *stored = global;
                    }
                }
            }
            let parent_gtf = transforms
                .get(child_of.parent())
                .map(|(_, gtf)| *gtf)
                .unwrap_or_default();
            let parent_global_rotation = parent_gtf.to_scale_rotation_translation().1;
            let Ok((tf, _)) = transforms.get(joint) else {
                continue;
            };
            // An earlier joint in this chain may have just moved the parent.
            let head_global_pos = parent_gtf.transform_point(tf.translation);
            let local_bone = tf.scale * state.bone_axis * state.bone_length;
            let bone_length = parent_gtf
                .affine()
                .transform_vector3(tf.rotation * local_bone)
                .length();

            let current_tail = center_local_to_global(state.current_tail, &center_gtf);
            let prev_tail = center_local_to_global(state.prev_tail, &center_gtf);
            let inertia = (current_tail - prev_tail) * (1. - props.drag_force);
            let rest_rotation = parent_global_rotation * state.initial_local_rotation;
            let stiffness = delta_time * (rest_rotation * state.bone_axis * props.stiffness);
            let external = delta_time * props.gravity_dir * props.gravity_power;

            let next_tail = current_tail + inertia + stiffness + external;
            let limit = limit.map(|limit| limit.in_world(rest_rotation, state.bone_axis));
            let direction = next_tail - head_global_pos;
            let direction = match &limit {
                Some(limit) => limit.constrain(direction),
                None => direction.normalize(),
            };
            let mut next_tail = head_global_pos + direction * bone_length;

            apply_collision(
                &mut next_tail,
                spring_root.colliders.iter().copied(),
                props.hit_radius,
                head_global_pos,
                bone_length,
                limit.as_ref(),
                &transforms,
            );

            state.prev_tail = state.current_tail;
            state.current_tail = global_to_center_local(next_tail, &center_gtf);

            let Ok((mut tf, mut gtf)) = transforms.get_mut(joint) else {
                continue;
            };

            let delta_rotation = if limit.is_some() {
                // Map the constrained direction into the live head's rest
                // rotation frame. The head scale acts on the bone axis before
                // the rotation, so remove the parent scale from the target only.
                let from = tf.scale * state.bone_axis;
                let to = state.initial_local_rotation.conjugate()
                    * parent_gtf
                        .affine()
                        .inverse()
                        .transform_vector3(next_tail - head_global_pos);
                match (from.try_normalize(), to.try_normalize()) {
                    (Some(from), Some(to)) => {
                        rotation_arc(from, to, || from.any_orthonormal_vector())
                    }
                    _ => Quat::IDENTITY,
                }
            } else {
                let initial_global_matrix = parent_gtf.to_matrix() * state.initial_local_matrix;
                tail_rotation_or_identity(state.bone_axis, initial_global_matrix, next_tail)
            };
            tf.rotation = state.initial_local_rotation * delta_rotation;
            *gtf = parent_gtf.mul_transform(*tf);
            previous_head = Some(joint);
        }
    }
}

fn tail_rotation_or_identity(
    from: Vec3,
    initial_global_matrix: Mat4,
    tail_global_pos: Vec3,
) -> Quat {
    let inverse = initial_global_matrix.inverse();
    let to = inverse.transform_point3(tail_global_pos);
    if let Some(to) = to.try_normalize() {
        Quat::from_rotation_arc(from, to)
    } else {
        let initial_head_global_pos = initial_global_matrix.transform_point3(Vec3::ZERO);
        let to = inverse.transform_vector3(tail_global_pos - initial_head_global_pos);
        rotation_arc_or_identity(from, to)
    }
}

fn rotation_arc_or_identity(
    from: Vec3,
    to: Vec3,
) -> Quat {
    to.try_normalize()
        .map(|to| Quat::from_rotation_arc(from, to))
        .unwrap_or(Quat::IDENTITY)
}

fn center_local_to_global(
    tail_pos: Vec3,
    center_gtf: &Option<GlobalTransform>,
) -> Vec3 {
    if let Some(gtf) = center_gtf.as_ref() {
        gtf.transform_point(tail_pos)
    } else {
        tail_pos
    }
}

fn global_to_center_local(
    tail_pos: Vec3,
    center_gtf: &Option<GlobalTransform>,
) -> Vec3 {
    if let Some(gtf) = center_gtf.as_ref() {
        gtf.to_matrix().inverse().transform_point3(tail_pos)
    } else {
        tail_pos
    }
}

fn apply_collision(
    next_tail: &mut Vec3,
    collider_entities: impl Iterator<Item = (Entity, ColliderShape)>,
    joint_radius: f32,
    head_global_pos: Vec3,
    bone_length: f32,
    limit: Option<&WorldSpringLimit>,
    transforms: &Query<(&mut Transform, &mut GlobalTransform)>,
) {
    for (collider, collider_shape) in collider_entities {
        let Ok((_, collider_gtf)) = transforms.get(collider) else {
            continue;
        };
        let previous_tail = *next_tail;
        collider_shape.apply_collision(
            next_tail,
            collider_gtf,
            head_global_pos,
            joint_radius,
            bone_length,
        );
        if let Some(limit) = limit
            && *next_tail != previous_tail
        {
            *next_tail =
                head_global_pos + limit.constrain(*next_tail - head_global_pos) * bone_length;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_rotation_matches_previous_behavior_for_finite_direction() {
        let from = Vec3::new(1.0, 2.0, 3.0).normalize();
        let matrix = Mat4::from_scale_rotation_translation(
            Vec3::new(0.75, 1.25, 0.5),
            Quat::from_euler(EulerRot::XYZ, 0.2, -0.3, 0.4),
            Vec3::new(-1.0, 2.0, 3.0),
        );
        let tail = matrix.transform_point3(Vec3::new(-4.0, 5.0, 6.0));

        let actual = tail_rotation_or_identity(from, matrix, tail);
        let previous =
            Quat::from_rotation_arc(from, matrix.inverse().transform_point3(tail).normalize());

        assert_eq!(actual, previous);
    }

    #[test]
    fn tail_rotation_falls_back_when_point_transform_cancels_out() {
        let matrix = Mat4::from_cols_array(&[
            0.35692674,
            -0.6559648,
            -0.06937952,
            0.0,
            1.0731882,
            0.60601205,
            -0.20860665,
            0.0,
            0.0954045,
            3.7252903e-9,
            0.49081358,
            0.0,
            -0.09683231,
            1.3288133,
            0.070472986,
            1.0,
        ]);
        let head = matrix.transform_point3(Vec3::ZERO);
        let tail = Vec3::new(-0.0968323, 1.3288133, 0.070473);
        let inverse = matrix.inverse();
        let via_point = inverse.transform_point3(tail);
        let via_vector = inverse.transform_vector3(tail - head);

        let actual = tail_rotation_or_identity(Vec3::Y, matrix, tail);
        let expected = Quat::from_rotation_arc(Vec3::Y, via_vector.normalize());

        assert_eq!(via_point, Vec3::ZERO);
        assert_ne!(via_vector, Vec3::ZERO);
        assert!(actual.is_finite());
        assert_eq!(actual, expected);
    }

    #[test]
    fn rotation_arc_is_identity_for_zero_direction() {
        assert_eq!(
            rotation_arc_or_identity(Vec3::Y, Vec3::ZERO),
            Quat::IDENTITY
        );
        assert_eq!(
            tail_rotation_or_identity(Vec3::Y, Mat4::IDENTITY, Vec3::ZERO),
            Quat::IDENTITY
        );
    }
}
