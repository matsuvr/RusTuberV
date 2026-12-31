//! Application pipeline wiring: worker ownership, system ordering, and shutdown.
//!
//! Installed by `AppRuntimePlugin`, independently of the UI shell. The face and Pose
//! workers share the capture source; shutdown stops consumers before capture.

use crate::actions::ActionQueue;
#[cfg(not(feature = "dev-synthetic-input"))]
use crate::avatar_bridge::publish_control_frame_system;
use crate::avatar_bridge::sync_avatar_diagnostics;
use crate::avatar_io::{AvatarIoRuntime, prepare_avatar_io_system};
use crate::expression_keys::ExpressionBindingStore;
use crate::metrics_export::MetricsExportState;
use crate::ndi_output::NdiOutputIntent;
use crate::preview::PreviewState;
use crate::preview_landmarks::PreviewLandmarkState;
use crate::ui_model::UiViewModel;
use bevy::prelude::*;
use vtuber_avatar::AvatarMotionMirror;
use vtuber_avatar::AvatarOutputState;

use crate::capture_runtime::{
    CaptureRuntime, LatestVideoFrame, capture_bridge_system, default_camera_backend,
    read_latest_frame, sync_capture_diagnostics,
};
use crate::diagnostics::{DiagnosticsSnapshot, sync_engine_diagnostics};
use crate::error_presenter::ErrorPresenter;
use crate::inference_runtime::{
    InferenceProjectRoot, InferenceRuntime, inference_bridge_system, read_inference_output_system,
};
use crate::metrics_export::export_diagnostics_system;
use crate::ndi_output::{
    NdiOutputRuntime, SpoutOutputRuntime, ndi_output_bridge_system, shutdown_ndi_output,
    sync_ndi_output_view_model_system,
};
use crate::orchestrator::{
    Orchestrator, process_ui_actions_system, sync_avatar_lifecycle_system,
    sync_expression_view_model,
};
use crate::pose_runtime::{
    PoseRuntime, pose_source_selection_system, pose_worker_bridge_system, read_pose_output_system,
};
use crate::preview_landmarks::sync_preview_landmark_system;
use crate::settings::{
    AppSettings, restore_arm_pose_settings_system, restore_expression_binding_settings_system,
};
use crate::tracking_runtime::{TrackingRuntime, tracking_bridge_system};

/// Installs application resources, worker bridges and their execution order.
/// Add the avatar plugin first; this plugin can run without the UI shell.
pub struct AppRuntimePlugin;

/// Give the desktop and camera replay the same presentation and worker scheduling.
pub fn desktop_plugins(
    pools: bevy::app::TaskPoolOptions,
    window: Window,
) -> bevy::app::PluginGroupBuilder {
    let plugins = DefaultPlugins.set(bevy::app::TaskPoolPlugin {
        task_pool_options: pools,
    });
    // Keep Metal on the main thread. On Windows, sample the camera after
    // the previous render has finished waiting for its swap-chain image.
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let plugins = plugins.disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>();
    #[cfg(target_os = "windows")]
    let window = Window {
        desired_maximum_frame_latency: std::num::NonZeroU32::new(1),
        ..window
    };
    plugins.set(WindowPlugin {
        primary_window: Some(window),
        ..default()
    })
}

// Acquire the next image after present, before the next input sample.
// Bevy reuses it in PrepareViews and releases it on resize or mode change.
// A separate system keeps this pass out of prepare_windows' ordering set.
#[cfg(target_os = "windows")]
fn acquire_next_image(
    windows: Query<(
        bevy::render::sync_world::MainEntity,
        &mut bevy::render::view::ExtractedWindow,
        Option<&bevy::render::view::SurfaceData>,
    )>,
    device: Res<bevy::render::renderer::RenderDevice>,
    cameras: Res<bevy::render::camera::SortedCameras>,
) {
    if windows
        .iter()
        .all(|(_, window, _)| window.swap_chain_texture.is_none())
    {
        bevy::render::view::prepare_windows(windows, device, cameras);
    }
}

/// Keeps short ordered scene systems and blocking render work inline.
/// Call after installing the avatar, runtime and UI plugins, in both the
/// desktop and recorded-camera measurement application.
pub fn configure_execution_schedules(app: &mut App) {
    use bevy::ecs::schedule::{ScheduleLabel, SingleThreadedExecutor};
    for label in [
        First.intern(),
        PreUpdate.intern(),
        Update.intern(),
        PostUpdate.intern(),
        Last.intern(),
    ] {
        app.edit_schedule(label, |schedule| {
            schedule.set_executor(SingleThreadedExecutor::new());
        });
    }
    // Keep the surface wait off the pool shared with the anatomy solver.
    if let Some(render) = app.get_sub_app_mut(bevy::render::RenderApp) {
        #[cfg(target_os = "windows")]
        render.add_systems(
            bevy::render::Render,
            acquire_next_image.in_set(bevy::render::RenderSystems::Cleanup),
        );
        render.edit_schedule(bevy::render::Render, |schedule| {
            schedule.set_executor(SingleThreadedExecutor::new());
        });
    }
}

impl Plugin for AppRuntimePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ActionQueue>()
            .init_resource::<Orchestrator>()
            .init_resource::<AppSettings>()
            .init_resource::<UiViewModel>()
            .init_resource::<ExpressionBindingStore>()
            .insert_resource(PreviewState {
                visible: false,
                ..Default::default()
            })
            .init_resource::<PreviewLandmarkState>()
            .init_resource::<NdiOutputIntent>()
            .init_resource::<NdiOutputRuntime>()
            .init_resource::<SpoutOutputRuntime>()
            .init_resource::<AvatarMotionMirror>()
            .init_resource::<DiagnosticsSnapshot>()
            .init_resource::<MetricsExportState>()
            .init_resource::<ErrorPresenter>()
            .init_resource::<AvatarIoRuntime>();
        configure_pipeline(app);
        #[cfg(not(feature = "dev-synthetic-input"))]
        app.add_systems(
            Update,
            publish_control_frame_system.after(tracking_bridge_system),
        )
        .add_systems(
            Update,
            sync_avatar_diagnostics.after(publish_control_frame_system),
        );
        #[cfg(feature = "dev-synthetic-input")]
        app.insert_resource(crate::synthetic_tracking::SyntheticTrackingSource::default())
            .add_systems(
                Update,
                crate::synthetic_tracking::synthetic_tracking_system.after(tracking_bridge_system),
            )
            .add_systems(
                Update,
                sync_avatar_diagnostics.after(crate::synthetic_tracking::synthetic_tracking_system),
            );
    }
}

pub(crate) fn configure_pipeline(app: &mut App) {
    let project_root = app
        .world()
        .get_resource::<InferenceProjectRoot>()
        .map(|root| root.0.clone())
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    init_tracking_runtimes(app, project_root);
    app.add_systems(
        Startup,
        (
            restore_arm_pose_settings_system,
            restore_expression_binding_settings_system,
            crate::pose_runtime::restore_pose_settings_system,
            crate::tracking_runtime::load_eye_closure_profile_system,
        ),
    )
    .add_systems(
        Update,
        (
            process_ui_actions_system,
            prepare_avatar_io_system,
            sync_avatar_lifecycle_system.after(vtuber_avatar::unload::despawn_unloading_avatar),
        )
            .chain(),
    )
    .configure_sets(
        Update,
        vtuber_avatar::ManualExpressionSet.after(process_ui_actions_system),
    )
    .add_systems(
        Update,
        sync_expression_view_model
            .after(process_ui_actions_system)
            .after(vtuber_avatar::ManualExpressionSet),
    )
    .add_systems(
        Update,
        auto_start_tracking_system
            .after(sync_avatar_lifecycle_system)
            .before(inference_bridge_system),
    )
    .add_systems(
        Update,
        sync_error_presenter
            .after(sync_avatar_lifecycle_system)
            .after(sync_capture_diagnostics),
    )
    .add_systems(
        Update,
        ndi_output_bridge_system.after(sync_avatar_lifecycle_system),
    )
    .add_systems(
        Update,
        sync_ndi_output_view_model_system.after(ndi_output_bridge_system),
    )
    .add_systems(
        Update,
        (
            capture_bridge_system,
            read_latest_frame,
            sync_capture_diagnostics,
        )
            .chain(),
    )
    .add_systems(
        Update,
        (inference_bridge_system, read_inference_output_system)
            .chain()
            .before(capture_bridge_system),
    )
    .add_systems(
        Update,
        sync_preview_landmark_system.after(read_inference_output_system),
    )
    .add_systems(
        Update,
        tracking_bridge_system.after(read_inference_output_system),
    )
    .add_systems(
        Update,
        pose_worker_bridge_system
            .after(read_inference_output_system)
            .after(capture_bridge_system),
    )
    // Take a single snapshot as late as the first consumer permits. Results
    // completed during Update can drive both torso and hands this frame.
    .add_systems(
        PostUpdate,
        (read_pose_output_system, pose_source_selection_system)
            .chain()
            .after(bevy::app::AnimationSystems)
            .before(vtuber_avatar::body_motion::update_body_tracking_position_input),
    )
    .add_systems(
        Last,
        (sync_engine_diagnostics, export_diagnostics_system)
            .chain()
            .before(shutdown_workers_on_exit),
    )
    .add_systems(Last, shutdown_workers_on_exit);
}

/// Installs the Pose, capture and inference runtimes, keeping any the caller
/// inserted first.
///
/// A caller that wires a Pose/Capture pair on one slot before this plugin runs
/// keeps both halves: replacing only the Pose runtime would leave the capture
/// worker publishing into the previous slot, so the arm input never arrives.
/// The Pose slot is taken from the runtime that is actually retained, and an
/// existing capture runtime keeps its backend, worker and sinks untouched; no
/// running controller is rebuilt here.
fn init_tracking_runtimes(app: &mut App, project_root: std::path::PathBuf) {
    // The Pose consumer exists before the capture runtime so its slot can be
    // handed to the constructor: one camera open serves both face and Pose, and
    // the output is fixed before any worker can start.
    if !app.world().contains_resource::<PoseRuntime>() {
        app.insert_resource(PoseRuntime::new(project_root.clone()));
    }
    app.init_resource::<TrackingRuntime>()
        .insert_resource(LatestVideoFrame::default());
    let pose_slot = app.world().resource::<PoseRuntime>().frame_slot();
    if !app.world().contains_resource::<CaptureRuntime>() {
        app.insert_resource(CaptureRuntime::with_backend_and_pose_output(
            default_camera_backend(),
            Some(pose_slot),
        ));
    }
    let frame_slot = app.world().resource::<CaptureRuntime>().frame_slot();
    app.insert_resource(InferenceRuntime::new(frame_slot, project_root));
}

/// Starts tracking as soon as the avatar is ready and a camera is selected,
/// so completing setup is enough and no extra Start press is needed.
fn auto_start_tracking_system(mut orchestrator: ResMut<Orchestrator>) {
    orchestrator.maybe_auto_start_tracking();
}

fn shutdown_workers_on_exit(
    mut exits: MessageReader<AppExit>,
    mut pose: ResMut<crate::pose_runtime::PoseRuntime>,
    mut inference: ResMut<InferenceRuntime>,
    mut capture: ResMut<CaptureRuntime>,
    ndi: Option<ResMut<NdiOutputRuntime>>,
    mut spout: Option<ResMut<SpoutOutputRuntime>>,
    output: Option<ResMut<AvatarOutputState>>,
) {
    if exits.read().next().is_some() {
        shutdown_ndi_output(ndi, output);
        if let Some(spout) = spout.as_deref_mut() {
            spout.stop();
        }
        if let Err(error) = pose.stop() {
            error!("pose shutdown failed: {error}");
        }
        if let Err(error) = inference.stop_model() {
            error!("inference shutdown failed: {error}");
        }
        if let Err(error) = capture.shutdown() {
            error!("capture shutdown failed: {error}");
        }
    }
}

fn sync_error_presenter(
    orchestrator: Res<Orchestrator>,
    mut presenter: ResMut<ErrorPresenter>,
    mut diagnostics: ResMut<DiagnosticsSnapshot>,
    settings: Option<Res<AppSettings>>,
) {
    let lang = settings
        .as_deref()
        .map(|settings| settings.language())
        .unwrap_or_default();
    let error = orchestrator.last_error();
    presenter.update(error, lang);
    match error {
        Some(error) => {
            let presentation = crate::error_presenter::present_error(error, lang);
            diagnostics.last_error = Some(presentation.user_message);
            diagnostics.last_error_code = Some(presentation.code.to_owned());
        }
        None => {
            diagnostics.last_error = None;
            diagnostics.last_error_code = None;
        }
    }
}

#[cfg(test)]
mod tests;
