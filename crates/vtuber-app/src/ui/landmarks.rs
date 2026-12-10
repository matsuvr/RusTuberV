//! One transparent display-only image; canonical camera and inference pixels are untouched.
use super::widgets::LandmarkMonitor;
use crate::{preview::PreviewState, preview_landmarks::PreviewLandmarkState};
use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
#[derive(Resource, Default)]
pub(crate) struct LandmarkImage {
    handle: Option<Handle<Image>>,
    sequence: Option<vtuber_core::FrameSeq>,
}
pub(crate) fn sync_landmarks(
    preview: Res<PreviewState>,
    landmarks: Res<PreviewLandmarkState>,
    mut state: ResMut<LandmarkImage>,
    mut assets: ResMut<Assets<Image>>,
    mut nodes: Query<(&mut ImageNode, &mut Visibility), With<LandmarkMonitor>>,
) {
    let snapshot = preview
        .visible
        .then(|| landmarks.latest_fresh_at(vtuber_core::monotonic_now()))
        .flatten();
    let sequence = snapshot.map(|s| s.source_seq);
    if state.handle.is_none() && snapshot.is_some() {
        state.handle = Some(assets.add(Image::new_fill(
            Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0, 0, 0, 0],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        )));
    }
    if sequence != state.sequence {
        if let Some(handle) = &state.handle
            && let Some(mut image) = assets.get_mut(handle)
            && let Some(data) = image.data.as_mut()
        {
            data.fill(0);
            if let Some(snapshot) = snapshot {
                for point in snapshot.landmarks.iter() {
                    paint_point(data, point.x, point.y);
                }
            }
        }
        state.sequence = sequence;
    }
    for (mut node, mut visibility) in &mut nodes {
        if let Some(handle) = &state.handle
            && node.image != *handle
        {
            node.image = handle.clone();
        }
        if node.flip_x != preview.mirrored {
            node.flip_x = preview.mirrored;
        }
        let next = if snapshot.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *visibility != next {
            *visibility = next;
        }
    }
}
fn paint_point(data: &mut [u8], x: f32, y: f32) {
    if !x.is_finite() || !y.is_finite() || !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        return;
    }
    let x = (x * (WIDTH - 1) as f32).round() as i32;
    let y = (y * (HEIGHT - 1) as f32).round() as i32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let px = x + dx;
            let py = y + dy;
            if px >= 0 && py >= 0 && px < WIDTH as i32 && py < HEIGHT as i32 {
                let offset = (py as usize * WIDTH as usize + px as usize) * 4;
                if let Some(pixel) = data.get_mut(offset..offset + 4) {
                    pixel.copy_from_slice(&[255, 235, 0, 255]);
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rasterization_clips_invalid_and_edge_points() {
        let mut data = vec![0; (WIDTH * HEIGHT * 4) as usize];
        paint_point(&mut data, f32::NAN, 0.5);
        paint_point(&mut data, -0.1, 0.5);
        assert!(data.iter().all(|b| *b == 0));
        paint_point(&mut data, 1., 1.);
        assert_eq!(data.iter().filter(|b| **b == 235).count(), 4);
    }
}
