//! Option layouts for the pinned official wheels. The macOS 0.10.33 C API
//! ends BaseOptions after host_version (48 bytes). In 0.10.35 the trailing
//! ca_bundle_path moves every task's running_mode forward by eight bytes.
//! Both differ from the generated post-rename bindings (72 bytes).

use super::bindings::{
    MpDelegate, MpFaceDetectorOptions_result_callback_fn,
    MpFaceLandmarkerOptions_result_callback_fn, MpHostEnvironment, MpHostSystem,
    MpPoseLandmarkerOptions_result_callback_fn, MpRunningMode,
};
use std::os::raw::{c_char, c_int, c_uint};

/// Base options passed to the pinned C runtime.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpBaseOptionsPinned {
    pub model_asset_buffer: *const c_char,
    pub model_asset_buffer_count: c_uint,
    pub model_asset_path: *const c_char,
    pub delegate: MpDelegate,
    pub host_environment: MpHostEnvironment,
    pub host_system: MpHostSystem,
    pub host_version: *const c_char,
    #[cfg(not(target_os = "macos"))]
    pub ca_bundle_path: *const c_char,
}

impl MpBaseOptionsPinned {
    /// Zeroed except for the model source and delegate, which is all this crate sets.
    pub fn new(
        model_asset_buffer: *const c_char,
        model_asset_buffer_count: c_uint,
        model_asset_path: *const c_char,
        delegate: MpDelegate,
    ) -> Self {
        Self {
            model_asset_buffer,
            model_asset_buffer_count,
            model_asset_path,
            delegate,
            host_environment: MpHostEnvironment::MP_HOST_ENVIRONMENT_UNKNOWN,
            host_system: MpHostSystem::MP_HOST_SYSTEM_UNKNOWN,
            host_version: std::ptr::null(),
            #[cfg(not(target_os = "macos"))]
            ca_bundle_path: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpFaceDetectorOptionsPinned {
    pub base_options: MpBaseOptionsPinned,
    pub running_mode: MpRunningMode,
    pub min_detection_confidence: f32,
    pub min_suppression_threshold: f32,
    pub result_callback: MpFaceDetectorOptions_result_callback_fn,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpFaceLandmarkerOptionsPinned {
    pub base_options: MpBaseOptionsPinned,
    pub running_mode: MpRunningMode,
    pub num_faces: c_int,
    pub min_face_detection_confidence: f32,
    pub min_face_presence_confidence: f32,
    pub min_tracking_confidence: f32,
    pub output_face_blendshapes: bool,
    pub output_facial_transformation_matrixes: bool,
    pub result_callback: MpFaceLandmarkerOptions_result_callback_fn,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpPoseLandmarkerOptionsPinned {
    pub base_options: MpBaseOptionsPinned,
    pub running_mode: MpRunningMode,
    pub num_poses: c_int,
    pub min_pose_detection_confidence: f32,
    pub min_pose_presence_confidence: f32,
    pub min_tracking_confidence: f32,
    pub output_segmentation_masks: bool,
    pub result_callback: MpPoseLandmarkerOptions_result_callback_fn,
}

pub(super) const BASE_SIZE: usize = if cfg!(target_os = "macos") { 48 } else { 56 };
const _: () = assert!(size_of::<MpBaseOptionsPinned>() == BASE_SIZE);
const _: () = assert!(size_of::<super::MpBaseOptions>() == 72);
const _: () = assert!(std::mem::offset_of!(MpBaseOptionsPinned, delegate) == 24);
const _: () = assert!(std::mem::offset_of!(super::MpBaseOptions, delegate) == 28);
const _: () = assert!(size_of::<MpFaceDetectorOptionsPinned>() == BASE_SIZE + 24);
const _: () = assert!(size_of::<super::MpFaceDetectorOptions>() == 96);
const _: () = assert!(size_of::<MpFaceLandmarkerOptionsPinned>() == BASE_SIZE + 32);
const _: () = assert!(size_of::<super::MpFaceLandmarkerOptions>() == 104);
const _: () = assert!(size_of::<MpPoseLandmarkerOptionsPinned>() == BASE_SIZE + 32);
const _: () = assert!(size_of::<super::MpPoseLandmarkerOptions>() == 104);
const _: () = assert!(std::mem::offset_of!(MpFaceDetectorOptionsPinned, running_mode) == BASE_SIZE);
const _: () = assert!(std::mem::offset_of!(super::MpFaceDetectorOptions, running_mode) == 72);
const _: () =
    assert!(std::mem::offset_of!(MpPoseLandmarkerOptionsPinned, running_mode) == BASE_SIZE);
const _: () = assert!(std::mem::offset_of!(super::MpPoseLandmarkerOptions, running_mode) == 72);
