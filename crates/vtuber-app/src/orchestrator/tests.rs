#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)] // tests may panic (AGENTS.md)
use super::lifecycle::current_model_target;
use super::*;
use crate::actions::ActionQueue;
use crate::avatar_io::{AvatarIoRuntime, format_import_error, prepare_avatar_io_system};
use crate::expression_keys::{ExpressionBindingStore, ExpressionBindings, ExpressionKey};
use crate::import::{self, ModelImportError};
use crate::ndi_output::NdiOutputIntent;
use crate::preview::PreviewState;
use crate::settings::AppSettings;
use crate::ui_model::{UiViewModel, map_avatar_lifecycle_state};
use bevy::prelude::*;
use sha2::{Digest, Sha256};
use vtuber_avatar::{
    ArmPoseOverrideStore, ArmPoseProfileChange, ArmPoseProfileOverride, AvatarAssetId,
    AvatarLifecycle, AvatarMotionMirror,
};

#[test]
#[ignore = "generated Quint ITF traces"]
fn quint_camera_selection() {
    let descriptors = |order: &str| {
        order
            .chars()
            .map(|id| CameraDescriptor {
                id: id.to_string(),
                label: format!("Camera {id}"),
            })
            .collect()
    };
    crate::quint_replay::traces("camera_selection", |states| {
        let mut orch = Orchestrator {
            imported_model: Some(stub_imported_model()),
            lifecycle_state: AvatarLifecycleState::Ready,
            ..Default::default()
        };
        orch.set_camera_list(descriptors("AB"));
        for row in states {
            match row["event"].as_str().unwrap() {
                "init" => {}
                op @ ("AB" | "BA" | "B") => orch.set_camera_list(descriptors(op)),
                "empty" => orch.set_camera_list(Vec::new()),
                "first" => orch.process_action(&UiAction::SelectCamera { index: 0 }),
                "second" => orch.process_action(&UiAction::SelectCamera { index: 1 }),
                "invalid" => orch.process_action(&UiAction::SelectCamera { index: 2 }),
                "stopAccepted" => orch.set_capture_ack(true),
                "backOff" | "inferenceStartError" => {
                    let error = if row["event"] == "backOff" {
                        OrchestratorError::CameraFailed("back-off".into())
                    } else {
                        OrchestratorError::InferenceFailed("start failed".into())
                    };
                    orch.set_pipeline_state(PipelineState::Failed);
                    orch.set_last_error(Some(error));
                }
                "cameraError" => orch.fail_camera("offline".into()),
                "inferenceError" => orch.fail_inference("lost worker".into()),
                "auto" => orch.maybe_auto_start_tracking(),
                "autoWithoutAvatar" => {
                    orch.set_lifecycle_state(AvatarLifecycleState::NoAvatar);
                    orch.maybe_auto_start_tracking();
                    orch.set_lifecycle_state(AvatarLifecycleState::Ready);
                    let model = orch.imported_model.take();
                    orch.maybe_auto_start_tracking();
                    orch.imported_model = model;
                }
                "started" => {
                    orch.set_pipeline_state(PipelineState::Running);
                    orch.set_capture_ack(true);
                }
                "stopped" => {
                    orch.complete_capture_stop();
                    orch.set_capture_ack(true);
                }
                "retry" => {
                    let had_inference_error = matches!(
                        orch.last_error(),
                        Some(OrchestratorError::InferenceFailed(_))
                    );
                    orch.process_action(&UiAction::RetryAfterError);
                    assert_eq!(
                        orch.take_inference_retry_request(),
                        had_inference_error && row["phase"] == "Starting"
                    );
                }
                other => panic!("{other}"),
            }
            assert_eq!(
                orch.selected_camera_descriptor()
                    .map(|d| d.id)
                    .unwrap_or_default(),
                row["selected"]
            );
            assert_eq!(format!("{:?}", orch.pipeline_state()), row["phase"]);
            assert_eq!(orch.capture_desired(), row["desired"]);
            assert_eq!(orch.capture_ack(), row["ack"]);
            let error = match orch.last_error() {
                None => "",
                Some(OrchestratorError::CameraFailed(_)) => "camera",
                Some(OrchestratorError::InferenceFailed(_)) => "inference",
                other => panic!("{other:?}"),
            };
            assert_eq!(error, row["errorKind"].as_str().unwrap());
        }
    });
}

fn lifecycle_app() -> App {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .init_resource::<NdiOutputIntent>()
        .init_resource::<AvatarLifecycle>()
        .init_resource::<AvatarIoRuntime>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<bevy_vrm1::prelude::MToonMaterial>>()
        .add_message::<vtuber_avatar::LoadImportedAvatarRequest>()
        .add_message::<vtuber_avatar::LoadImportedAvatarResult>()
        .add_message::<vtuber_avatar::lifecycle::UnloadAvatarRequest>()
        .add_systems(
            Update,
            (
                process_ui_actions_system,
                prepare_avatar_io_system,
                sync_avatar_lifecycle_system,
            )
                .chain(),
        );
    use vtuber_avatar::lifecycle::*;
    app.add_plugins((MinimalPlugins, AssetPlugin::default()))
        .init_asset::<bevy_vrm1::prelude::VrmAsset>()
        .add_message::<LoadAvatarRequest>()
        .add_message::<LoadAvatarResult>()
        .add_message::<ReplaceAvatarRequest>()
        .add_message::<ReplaceAvatarResult>()
        .add_message::<UnloadAvatarResult>()
        .add_systems(
            Update,
            (
                vtuber_avatar::load::handle_load_imported_avatar_requests,
                apply_avatar_request_events,
                vtuber_avatar::unload::despawn_unloading_avatar,
            )
                .chain()
                .before(sync_avatar_lifecycle_system),
        );
    app
}

fn wait_for_avatar_preparation(app: &mut App) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while app.world().resource::<Orchestrator>().import_state() == &ImportState::InProgress {
        assert!(
            std::time::Instant::now() < deadline,
            "avatar preparation timed out"
        );
        app.update();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn model_action_target(app: &App) -> crate::actions::ModelActionTarget {
    current_model_target(
        app.world().resource::<Orchestrator>(),
        app.world().resource::<AvatarLifecycle>(),
    )
    .unwrap()
}

#[test]
fn orchestrator_error_has_the_standard_error_contract() {
    let error = OrchestratorError::ImportFailed("original detail".into());
    let standard: &dyn std::error::Error = &error;
    assert_eq!(standard.to_string(), "Import failed: original detail");
    assert!(standard.source().is_none());
}

fn import_two_distinct_models(dir: &tempfile::TempDir) -> (ImportedModel, ImportedModel) {
    let first = write_review_fixture(dir);
    let mut bytes = std::fs::read(&first).unwrap();
    let index = bytes
        .windows(b"Review Fixture".len())
        .position(|part| part == b"Review Fixture")
        .unwrap();
    bytes[index] = b'B';
    let second = dir.path().join("second.vrm");
    std::fs::write(&second, bytes).unwrap();
    let root = dir.path().join("assets");
    (
        import::import_vrm(&first, &root, import::DEFAULT_SIZE_LIMIT).unwrap(),
        import::import_vrm(&second, &root, import::DEFAULT_SIZE_LIMIT).unwrap(),
    )
}

fn import_model(app: &mut App, model: &ImportedModel) {
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .import_avatar(model.original_path.clone(), None);
    wait_for_avatar_preparation(app);
    app.update();
}

fn finish_model_load(app: &mut App) {
    {
        let mut lifecycle = app.world_mut().resource_mut::<AvatarLifecycle>();
        let root = lifecycle.active_root().unwrap();
        lifecycle.start_binding(root);
        lifecycle.finish_ready();
    }
    app.update();
}

fn assert_selected_model(app: &App, model: &ImportedModel) {
    let world = app.world();
    let root = world.resource::<AvatarLifecycle>().active_root().unwrap();
    assert_eq!(
        world.get::<AvatarAssetId>(root).unwrap().0,
        model.id,
        "actual avatar"
    );
    assert_eq!(
        world.resource::<Orchestrator>().active_model_id(),
        Some(model.id.as_str()),
        "UI model owner"
    );
    let vm = world.resource::<UiViewModel>();
    assert_eq!(
        vm.avatar.imported_model.as_ref().unwrap().id,
        model.id,
        "UI snapshot model"
    );
}

#[test]
fn lifecycle_rejected_switch_keeps_loading_model() {
    rejected_switch_keeps_model(false);
}

#[test]
fn lifecycle_rejected_switch_keeps_binding_model() {
    rejected_switch_keeps_model(true);
}

fn rejected_switch_keeps_model(binding: bool) {
    use vtuber_avatar::LoadImportedAvatarResult;
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = import_two_distinct_models(&dir);
    let mut app = lifecycle_app();
    app.world_mut().resource_mut::<Orchestrator>().asset_root = dir.path().join("assets");
    import_model(&mut app, &a);
    if binding {
        let mut lifecycle = app.world_mut().resource_mut::<AvatarLifecycle>();
        let root = lifecycle.active_root().unwrap();
        lifecycle.start_binding(root);
    }
    let mut results = app
        .world()
        .resource::<Messages<LoadImportedAvatarResult>>()
        .get_cursor_current();
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .import_avatar(b.original_path.clone(), None);
    let request_id = app
        .world()
        .resource::<Orchestrator>()
        .active_request_id
        .unwrap();
    assert_selected_model(&app, &a);
    wait_for_avatar_preparation(&mut app); // prepared and submitted, but not accepted
    assert_selected_model(&app, &a);
    app.update(); // production rejection and result handling
    assert_selected_model(&app, &a);
    assert!(
        results
            .read(app.world().resource::<Messages<LoadImportedAvatarResult>>())
            .any(|result| matches!(result, LoadImportedAvatarResult::Rejected { request_id: rejected, .. } if *rejected == request_id))
    );
    finish_model_load(&mut app);
    assert_selected_model(&app, &a);
    assert!(matches!(
        app.world().resource::<Orchestrator>().last_error(),
        Some(OrchestratorError::AvatarLoadRejected(_))
    ));
}

#[test]
fn accepted_switch_replaces_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = import_two_distinct_models(&dir);
    let mut app = lifecycle_app();
    app.world_mut().resource_mut::<Orchestrator>().asset_root = dir.path().join("assets");
    import_model(&mut app, &a);
    finish_model_load(&mut app);
    let old_root = app
        .world()
        .resource::<AvatarLifecycle>()
        .active_root()
        .unwrap();
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .import_avatar(b.original_path.clone(), None);
    assert_selected_model(&app, &a);
    wait_for_avatar_preparation(&mut app);
    assert_selected_model(&app, &a);
    app.update();
    finish_model_load(&mut app);
    assert!(app.world().get_entity(old_root).is_err());
    assert_selected_model(&app, &b);
}

#[test]
fn orchestrator_default_state() {
    let orch = Orchestrator::default();
    assert_eq!(orch.import_state(), &ImportState::Idle);
    assert!(orch.last_error().is_none());
    assert!(orch.camera_refresh_requested());
}

#[test]
fn preview_actions_update_preview_state_and_view_model() {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .add_systems(Update, process_ui_actions_system);

    {
        let mut actions = app.world_mut().resource_mut::<ActionQueue>();
        actions.emit(UiAction::TogglePreview);
        actions.emit(UiAction::ToggleMirror);
        actions.emit(UiAction::ToggleAvatarMotionMirror);
        actions.emit(UiAction::SwitchPane(crate::ui_model::Pane::PoseCamera));
    }
    app.update();

    let preview = app.world().resource::<PreviewState>();
    assert!(!preview.visible);
    assert!(!preview.mirrored);

    let view_model = app.world().resource::<UiViewModel>();
    assert!(!view_model.preview_visible);
    assert!(!view_model.mirror_preview);
    assert!(!view_model.mirror_avatar_motion);
    assert_eq!(view_model.pane, crate::ui_model::Pane::PoseCamera);
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .set_camera_list(vec![CameraDescriptor {
            id: "test:0".into(),
            label: "Camera".into(),
        }]);
    app.update();
    // Domain snapshot rebuilding must preserve the UI-owned navigation choice.
    assert_eq!(
        app.world().resource::<UiViewModel>().pane,
        crate::ui_model::Pane::PoseCamera
    );
}

#[test]
fn ndi_output_actions_update_session_intent_without_starting_tracking() {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<crate::ndi_output::NdiOutputIntent>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .add_systems(Update, process_ui_actions_system);

    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::StartNdiOutput);
    app.update();
    let intent = app.world().resource::<crate::ndi_output::NdiOutputIntent>();
    assert!(intent.is_requested());
    assert_eq!(intent.generation(), 1);
    assert_eq!(
        app.world().resource::<Orchestrator>().pipeline_state(),
        PipelineState::Idle
    );

    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::StopNdiOutput);
    app.update();
    assert!(
        !app.world()
            .resource::<crate::ndi_output::NdiOutputIntent>()
            .is_requested()
    );
}

#[test]
fn reset_camera_action_bridges_the_ready_generation_once() {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .init_resource::<vtuber_avatar::AvatarLifecycle>()
        .add_message::<vtuber_avatar::ResetCameraRequest>()
        .add_systems(Update, process_ui_actions_system);

    let root = app.world_mut().spawn_empty().id();
    let generation = {
        let mut lifecycle = app
            .world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>();
        lifecycle.request_load(root).expect("test load is valid");
        lifecycle.start_binding(root);
        lifecycle.finish_ready();
        lifecycle.current_generation()
    };
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .set_pipeline_state(PipelineState::Running);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ResetAvatarCamera);
    app.update();

    let messages = app
        .world()
        .resource::<Messages<vtuber_avatar::ResetCameraRequest>>();
    let mut cursor = messages.get_cursor();
    let requests = cursor.read(messages).collect::<Vec<_>>();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].generation, generation);
    assert_eq!(
        app.world_mut()
            .resource_mut::<Orchestrator>()
            .take_calibration_request(),
        Some(CalibrationRequest::Begin)
    );
}

#[test]
fn reset_camera_action_skips_tracking_recenter_while_idle() {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .init_resource::<vtuber_avatar::AvatarLifecycle>()
        .add_message::<vtuber_avatar::ResetCameraRequest>()
        .add_systems(Update, process_ui_actions_system);

    let root = app.world_mut().spawn_empty().id();
    {
        let mut lifecycle = app
            .world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>();
        lifecycle.request_load(root).expect("test load is valid");
        lifecycle.start_binding(root);
        lifecycle.finish_ready();
    }
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ResetAvatarCamera);
    app.update();

    assert!(
        app.world_mut()
            .resource_mut::<Orchestrator>()
            .take_calibration_request()
            .is_none()
    );
}

#[test]
fn arm_pose_settings_edits_commit_and_notify_only_after_a_successful_save() {
    let directory = tempfile::tempdir().expect("temporary settings directory");
    let path = directory.path().join("settings.toml");
    let model_id = "sha256:active".to_string();
    let profile = vtuber_avatar::ArmPoseProfile {
        arm_drop_radians: 0.4,
        ..Default::default()
    };
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .init_resource::<vtuber_avatar::ArmPoseOverrideStore>()
        .init_resource::<AvatarLifecycle>()
        .insert_resource(AppSettings::empty_at(&path))
        .add_message::<ArmPoseProfileChange>()
        .add_systems(Update, process_ui_actions_system);

    let root = app.world_mut().spawn_empty().id();
    {
        let mut lifecycle = app.world_mut().resource_mut::<AvatarLifecycle>();
        lifecycle.request_load(root).unwrap();
        lifecycle.start_binding(root);
        lifecycle.finish_ready();
    }

    app.world_mut()
        .resource_mut::<Orchestrator>()
        .imported_model = Some(ImportedModel {
        id: model_id.clone(),
        name: "test".to_string(),
        asset_path: directory.path().join("model.vrm"),
        meta_path: directory.path().join("import.toml"),
        summary: crate::import::VrmInspectionSummary::default(),
        original_path: directory.path().join("original.vrm"),
        size: 1,
    });
    let target = model_action_target(&app);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::SetArmPoseProfile {
            target: target.clone(),
            profile: ArmPoseProfileOverride::from_profile(profile),
        });
    app.update();

    let id = vtuber_avatar::AvatarAssetId::new(&model_id);
    let store = app
        .world()
        .resource::<vtuber_avatar::ArmPoseOverrideStore>();
    assert_eq!(store.profile_for(&id), Some(profile));
    assert!(path.is_file());
    assert_eq!(
        app.world().resource::<UiViewModel>().arm_pose.profile,
        profile
    );
    assert_eq!(
        crate::settings::load_arm_pose_overrides(&path)
            .unwrap()
            .profile_for(&id),
        Some(profile)
    );
    let notifications: Vec<_> = app
        .world_mut()
        .resource_mut::<Messages<ArmPoseProfileChange>>()
        .drain()
        .collect();
    assert_eq!(notifications.len(), 1);
    assert_eq!(notifications[0].model_id, id);
    assert!(!notifications[0].return_to_default);

    let saved = std::fs::read(&path).unwrap();
    let foreign = "schema_version = 99\n";
    std::fs::write(&path, foreign).unwrap();
    for action in [
        UiAction::SetArmPoseProfile {
            target: target.clone(),
            profile: ArmPoseProfileOverride::from_profile(vtuber_avatar::ArmPoseProfile {
                arm_drop_radians: 0.7,
                ..profile
            }),
        },
        UiAction::ResetArmPoseProfile {
            target: target.clone(),
        },
    ] {
        app.world_mut().resource_mut::<ActionQueue>().emit(action);
        app.update();
        assert_eq!(
            app.world()
                .resource::<ArmPoseOverrideStore>()
                .profile_for(&id),
            Some(profile)
        );
        assert_eq!(
            app.world().resource::<UiViewModel>().arm_pose.profile,
            profile
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), foreign);
        assert!(
            app.world()
                .resource::<Messages<ArmPoseProfileChange>>()
                .is_empty()
        );
        assert!(matches!(
            app.world().resource::<Orchestrator>().last_error(),
            Some(OrchestratorError::ArmPoseSettingsFailed(_))
        ));
    }
    std::fs::write(&path, saved).unwrap();

    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ResetArmPoseProfile {
            target: target.clone(),
        });
    app.update();

    assert!(
        app.world()
            .resource::<vtuber_avatar::ArmPoseOverrideStore>()
            .profile_for(&id)
            .is_none()
    );
    let restored = crate::settings::load_arm_pose_overrides(&path).expect("reset file");
    assert!(restored.profile_for(&id).is_none());
    let notifications: Vec<_> = app
        .world_mut()
        .resource_mut::<Messages<ArmPoseProfileChange>>()
        .drain()
        .collect();
    assert_eq!(notifications.len(), 1);
    assert_eq!(notifications[0].model_id, id);
    assert!(notifications[0].return_to_default);
}

/// Minimal app that runs the UI action processor with a real settings
/// resource, so a save is observed through the same path the shell uses.
fn arm_tracking_action_app(settings: AppSettings) -> App {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .init_resource::<crate::pose_runtime::PoseRuntime>()
        .insert_resource(settings)
        .add_systems(Update, process_ui_actions_system);
    app
}

/// The persisted switch, the runtime switch, and the rendered switch.
fn arm_tracking_switches(app: &App) -> (bool, bool, bool) {
    (
        app.world().resource::<AppSettings>().arm_tracking_enabled(),
        app.world()
            .resource::<crate::pose_runtime::PoseRuntime>()
            .enabled(),
        app.world().resource::<UiViewModel>().arm_tracking_enabled,
    )
}

fn toggle_arm_tracking(app: &mut App, enabled: bool) {
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::SetArmTrackingEnabled { enabled });
    app.update();
}

fn assert_settings_save_refused(app: &App) {
    assert!(matches!(
        app.world().resource::<Orchestrator>().last_error(),
        Some(OrchestratorError::ArmPoseSettingsFailed(_))
    ));
}

#[test]
fn a_successful_arm_tracking_save_switches_the_runtime_and_the_file() {
    let directory = tempfile::tempdir().expect("temporary settings directory");
    let path = directory.path().join("settings.toml");
    let mut app = arm_tracking_action_app(AppSettings::load(&path).expect("initial values"));
    assert_eq!(arm_tracking_switches(&app), (false, false, false));

    toggle_arm_tracking(&mut app, true);

    assert_eq!(arm_tracking_switches(&app), (true, true, true));
    assert!(crate::settings::load_arm_tracking_enabled(&path).expect("saved switch"));
    toggle_arm_tracking(&mut app, false);

    assert_eq!(arm_tracking_switches(&app), (false, false, false));
    assert!(!crate::settings::load_arm_tracking_enabled(&path).expect("saved switch"));
}

#[test]
fn a_refused_arm_tracking_save_keeps_the_runtime_switch() {
    let directory = tempfile::tempdir().expect("temporary settings directory");
    let path = directory.path().join("settings.toml");
    let current = "schema_version = 1\n";
    std::fs::write(&path, current).expect("settings seed");
    let mut app = arm_tracking_action_app(AppSettings::load(&path).expect("current schema"));
    assert_eq!(arm_tracking_switches(&app), (false, false, false));

    // A newer document on the same path refuses every later save, in both
    // directions, and leaves the runtime switch where the operator had it.
    let foreign = "schema_version = 99\n";
    std::fs::write(&path, foreign).expect("foreign schema");
    toggle_arm_tracking(&mut app, true);

    assert_eq!(arm_tracking_switches(&app), (false, false, false));
    assert_settings_save_refused(&app);
    assert_eq!(
        std::fs::read_to_string(&path).expect("settings bytes"),
        foreign
    );

    std::fs::write(&path, current).expect("current schema");
    toggle_arm_tracking(&mut app, true);
    assert_eq!(arm_tracking_switches(&app), (true, true, true));

    std::fs::write(&path, foreign).expect("foreign schema");
    toggle_arm_tracking(&mut app, false);

    assert_eq!(arm_tracking_switches(&app), (true, true, true));
    assert_settings_save_refused(&app);
    assert_eq!(
        std::fs::read_to_string(&path).expect("settings bytes"),
        foreign
    );
}

#[test]
fn directory_settings_path_refuses_enabling_arm_tracking() {
    let directory = tempfile::tempdir().expect("temporary settings directory");
    let mut app = arm_tracking_action_app(AppSettings::empty_at(directory.path()));

    toggle_arm_tracking(&mut app, true);

    assert_eq!(arm_tracking_switches(&app), (false, false, false));
    assert_settings_save_refused(&app);
}

#[test]
fn orchestrator_refresh_cameras() {
    let mut orch = Orchestrator::default();
    orch.process_action(&UiAction::RefreshCameras);
    // Refresh only signals enumeration; it must not manufacture devices.
    assert!(orch.cameras.is_empty());
    orch.set_camera_list(vec![
        CameraDescriptor {
            id: "test:0".into(),
            label: "Test camera 0".into(),
        },
        CameraDescriptor {
            id: "test:1".into(),
            label: "Test camera 1".into(),
        },
    ]);
    assert_eq!(orch.cameras.len(), 2);
}

#[test]
fn orchestrator_select_camera() {
    let mut orch = Orchestrator::default();
    orch.process_action(&UiAction::RefreshCameras);
    orch.set_camera_list(vec![CameraDescriptor {
        id: "test:0".into(),
        label: "Test camera 0".into(),
    }]);
    orch.process_action(&UiAction::SelectCamera { index: 0 });
    assert_eq!(orch.selected_camera, Some(0));
}

#[test]
fn orchestrator_select_invalid_camera_ignored() {
    let mut orch = Orchestrator::default();
    orch.process_action(&UiAction::RefreshCameras);
    orch.set_camera_list(vec![CameraDescriptor {
        id: "test:0".into(),
        label: "Test camera 0".into(),
    }]);
    orch.process_action(&UiAction::SelectCamera { index: 99 });
    assert_eq!(orch.selected_camera, None);
}

#[test]
fn camera_refresh_preserves_selected_identity_across_reordering() {
    let mut orch = Orchestrator::default();
    let c922 = CameraDescriptor {
        id: "msmf:c922-symbolic-link".into(),
        label: "C922".into(),
    };
    let elecom = CameraDescriptor {
        id: "msmf:elecom-symbolic-link".into(),
        label: "ELECOM".into(),
    };
    orch.set_camera_list(vec![c922.clone(), elecom.clone()]);
    orch.process_action(&UiAction::SelectCamera { index: 0 });

    orch.set_camera_list(vec![elecom, c922.clone()]);

    assert_eq!(orch.selected_camera, Some(1));
    assert_eq!(orch.selected_camera_descriptor(), Some(c922));
}

#[test]
fn successful_refresh_retries_failed_camera_after_stop() {
    let camera = CameraDescriptor {
        id: "test:0".into(),
        label: "Test camera".into(),
    };
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        lifecycle_state: AvatarLifecycleState::Ready,
        cameras: vec![camera.clone()],
        selected_camera: Some(0),
        pipeline_state: PipelineState::Failed,
        capture_desired: true,
        last_error: Some(OrchestratorError::CameraFailed("open failed".into())),
        ..Default::default()
    };
    orch.process_action(&UiAction::RefreshCameras);
    orch.set_camera_list(vec![camera]);
    assert_eq!(orch.pipeline_state(), PipelineState::Stopping);
    assert!(!orch.capture_desired());
    assert!(!orch.capture_ack());
    assert!(orch.last_error().is_none());
    orch.complete_capture_stop();
    orch.maybe_auto_start_tracking();
    assert_eq!(orch.pipeline_state(), PipelineState::Starting);
    assert!(orch.capture_desired());
    assert!(!orch.capture_ack());
}

#[test]
fn capture_bridge_keeps_failure_detail_and_allows_dismissal() {
    use crate::capture_runtime::{CameraBackendKind, CaptureRuntime, capture_bridge_system};
    use vtuber_camera::{CameraRequest, CaptureServiceState};
    let backend = vtuber_camera::mock::MockBackend {
        formats: vec![],
        ..Default::default()
    };
    let camera = backend.descriptors[0].clone();
    let mut capture = CaptureRuntime::with_backend(CameraBackendKind::Mock);
    capture.controller_mut().start_worker(backend).unwrap();
    capture
        .controller_mut()
        .select_and_start(camera.clone(), CameraRequest::default())
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while capture.state() != CaptureServiceState::BackOff {
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let orch = Orchestrator {
        cameras: vec![camera],
        selected_camera: Some(0),
        pipeline_state: PipelineState::Starting,
        capture_desired: true,
        capture_ack: true,
        ..Default::default()
    };
    let mut app = App::new();
    app.insert_resource(capture)
        .insert_resource(orch)
        .add_systems(Update, capture_bridge_system);
    app.update();
    let orch = app.world().resource::<Orchestrator>();
    assert_eq!(orch.pipeline_state(), PipelineState::Failed);
    assert!(
        matches!(orch.last_error(), Some(OrchestratorError::CameraFailed(detail)) if detail.contains("NoSuitableFormat"))
    );
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .process_action(&UiAction::DismissError);
    app.update();
    assert!(
        app.world()
            .resource::<Orchestrator>()
            .last_error()
            .is_none()
    );
    app.world_mut()
        .resource_mut::<CaptureRuntime>()
        .shutdown()
        .unwrap();
}

#[test]
fn successful_refresh_clears_enumeration_error_without_restarting_running_camera() {
    let mut orch = Orchestrator {
        pipeline_state: PipelineState::Running,
        capture_desired: true,
        last_error: Some(OrchestratorError::CameraFailed("enumeration failed".into())),
        ..Default::default()
    };
    orch.set_camera_list(vec![]);
    assert_eq!(orch.pipeline_state(), PipelineState::Running);
    assert!(orch.capture_desired());
    assert!(orch.last_error().is_none());
}

#[test]
fn orchestrator_unload_avatar() {
    let mut orch = Orchestrator {
        imported_model: Some(ImportedModel {
            id: "test".into(),
            name: "test".into(),
            asset_path: PathBuf::new(),
            meta_path: PathBuf::new(),
            summary: Default::default(),
            original_path: PathBuf::new(),
            size: 0,
        }),
        ..Default::default()
    };
    orch.process_action(&UiAction::UnloadAvatar);
    assert!(orch.imported_model.is_none());
}

#[test]
fn auto_start_waits_quietly_for_avatar() {
    let mut orch = Orchestrator {
        selected_camera: Some(0),
        lifecycle_state: AvatarLifecycleState::Ready,
        ..Default::default()
    };
    orch.maybe_auto_start_tracking();
    assert_eq!(orch.pipeline_state(), PipelineState::Idle);
    assert!(!orch.capture_desired());
    assert!(orch.last_error().is_none());
}

#[test]
fn auto_start_fires_when_setup_is_complete() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        selected_camera: Some(0),
        lifecycle_state: AvatarLifecycleState::Ready,
        ..Default::default()
    };

    orch.maybe_auto_start_tracking();

    assert_eq!(orch.pipeline_state(), PipelineState::Starting);
    assert!(orch.capture_desired());
    assert!(!orch.capture_ack());
}

#[test]
fn auto_start_waits_for_ready_lifecycle() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        selected_camera: Some(0),
        lifecycle_state: AvatarLifecycleState::Binding,
        ..Default::default()
    };

    orch.maybe_auto_start_tracking();

    assert_eq!(orch.pipeline_state(), PipelineState::Idle);
    assert!(!orch.capture_desired());
}

#[test]
fn auto_start_waits_for_camera_selection() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        lifecycle_state: AvatarLifecycleState::Ready,
        ..Default::default()
    };

    orch.maybe_auto_start_tracking();

    assert_eq!(orch.pipeline_state(), PipelineState::Idle);
    assert!(!orch.capture_desired());
}

#[test]
fn camera_change_waits_for_capture_stop_then_starts_latest_selection() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        selected_camera: Some(0),
        lifecycle_state: AvatarLifecycleState::Ready,
        cameras: (0..3)
            .map(|index| CameraDescriptor {
                id: format!("test:{index}"),
                label: format!("Test camera {index}"),
            })
            .collect(),
        pipeline_state: PipelineState::Running,
        capture_desired: true,
        ..Default::default()
    };

    orch.process_action(&UiAction::SelectCamera { index: 1 });
    orch.maybe_auto_start_tracking();
    assert_eq!(orch.pipeline_state(), PipelineState::Stopping);
    assert!(!orch.capture_desired());
    assert!(!orch.capture_ack());

    // Another dropdown choice during shutdown replaces the pending camera.
    orch.process_action(&UiAction::SelectCamera { index: 2 });
    orch.maybe_auto_start_tracking();
    assert_eq!(orch.pipeline_state(), PipelineState::Stopping);
    assert_eq!(orch.selected_camera, Some(2));

    orch.complete_capture_stop();
    orch.maybe_auto_start_tracking();
    assert_eq!(orch.pipeline_state(), PipelineState::Starting);
    assert!(orch.capture_desired());
    assert!(!orch.capture_ack());
}

#[test]
fn selecting_the_running_camera_keeps_the_session() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        selected_camera: Some(0),
        lifecycle_state: AvatarLifecycleState::Ready,
        cameras: vec![CameraDescriptor {
            id: "test:0".into(),
            label: "Test camera".into(),
        }],
        pipeline_state: PipelineState::Running,
        capture_desired: true,
        ..Default::default()
    };

    orch.process_action(&UiAction::SelectCamera { index: 0 });
    orch.maybe_auto_start_tracking();

    assert_eq!(orch.pipeline_state(), PipelineState::Running);
    assert!(orch.capture_desired());
    assert!(orch.capture_ack());
}

#[test]
fn orchestrator_dismiss_error() {
    let mut orch = Orchestrator {
        last_error: Some(OrchestratorError::NoCameraSelected),
        ..Default::default()
    };
    orch.process_action(&UiAction::DismissError);
    assert!(orch.last_error().is_none());
}

#[test]
fn orchestrator_update_view_model() {
    let mut orch = Orchestrator::default();
    orch.process_action(&UiAction::RefreshCameras);
    orch.set_camera_list(vec![
        CameraDescriptor {
            id: "test:0".into(),
            label: "Test camera 0".into(),
        },
        CameraDescriptor {
            id: "test:1".into(),
            label: "Test camera 1".into(),
        },
    ]);
    orch.process_action(&UiAction::SelectCamera { index: 0 });

    let mut vm = UiViewModel::default();
    vm.update_from_orchestrator(&orch);

    assert_eq!(vm.camera.available_cameras.len(), 2);
    assert_eq!(vm.camera.selected_index, Some(0));
}

#[test]
fn format_import_error_not_vrm() {
    let err = ModelImportError::NotVrm {
        reason: "missing VRM or VRMC_vrm extension".into(),
    };
    let msg = format_import_error(&err);
    assert!(msg.contains("supported VRM"));
}

#[test]
fn format_import_error_missing_bone() {
    let err = ModelImportError::MissingRequiredBone("hips".to_string());
    let msg = format_import_error(&err);
    assert_eq!(msg, "Missing required bone: hips");
}

fn stub_imported_model() -> ImportedModel {
    ImportedModel {
        id: "abc123".into(),
        name: "Test Model".into(),
        asset_path: PathBuf::new(),
        meta_path: PathBuf::new(),
        summary: Default::default(),
        original_path: PathBuf::new(),
        size: 0,
    }
}

#[test]
fn orchestrator_unload_clears_pending_load() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        pending_load: Some(PendingLoadRequest {
            request_id: 1,
            model: stub_imported_model(),
        }),
        ..Default::default()
    };
    orch.process_action(&UiAction::UnloadAvatar);
    assert!(orch.imported_model.is_none());
    assert!(orch.take_pending_load_request().is_none());
}

#[test]
fn orchestrator_retry_after_failure_creates_pending_load() {
    let model = stub_imported_model();
    let mut orch = Orchestrator {
        imported_model: Some(model.clone()),
        lifecycle_state: AvatarLifecycleState::Failed,
        ..Default::default()
    };
    orch.process_action(&UiAction::RetryAfterError);
    let pending = orch
        .take_pending_load_request()
        .expect("should have pending load");
    assert_eq!(pending.request_id, 1);
    assert_eq!(pending.model.id, model.id);
    assert_eq!(orch.lifecycle_state, AvatarLifecycleState::NoAvatar);
}

#[test]
fn orchestrator_retry_ignored_when_not_failed() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        lifecycle_state: AvatarLifecycleState::Ready,
        ..Default::default()
    };
    orch.process_action(&UiAction::RetryAfterError);
    assert!(orch.take_pending_load_request().is_none());
}

#[test]
fn orchestrator_retry_after_inference_failure_restarts_only_inference() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        capture_desired: true,
        capture_ack: true,
        pipeline_state: PipelineState::Failed,
        last_error: Some(OrchestratorError::InferenceFailed("model failed".into())),
        ..Default::default()
    };

    orch.process_action(&UiAction::RetryAfterError);

    assert_eq!(orch.pipeline_state, PipelineState::Starting);
    assert!(orch.capture_desired);
    assert!(orch.capture_ack);
    assert!(orch.last_error.is_none());
    assert!(orch.take_inference_retry_request());
    assert!(!orch.take_inference_retry_request());
    assert!(orch.take_pending_load_request().is_none());
}

#[test]
fn inference_failure_requests_capture_stop_then_reports_failed_state() {
    let mut orch = Orchestrator {
        capture_desired: true,
        capture_ack: true,
        pipeline_state: PipelineState::Running,
        ..Default::default()
    };

    orch.fail_inference("landmark failed".into());

    assert_eq!(orch.pipeline_state, PipelineState::Stopping);
    assert!(!orch.capture_desired);
    assert!(!orch.capture_ack);
    assert!(matches!(
        orch.last_error(),
        Some(OrchestratorError::InferenceFailed(message)) if message == "landmark failed"
    ));

    orch.complete_capture_stop();
    assert_eq!(orch.pipeline_state, PipelineState::Failed);
}

#[test]
fn retry_after_failed_inference_restarts_capture_when_it_was_stopped() {
    let mut orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        selected_camera: Some(0),
        capture_desired: false,
        capture_ack: true,
        pipeline_state: PipelineState::Failed,
        last_error: Some(OrchestratorError::InferenceFailed("model failed".into())),
        ..Default::default()
    };

    orch.process_action(&UiAction::RetryAfterError);

    assert_eq!(orch.pipeline_state, PipelineState::Starting);
    assert!(orch.capture_desired);
    assert!(!orch.capture_ack);
    assert!(orch.take_inference_retry_request());
}

#[test]
fn orchestrator_view_model_reflects_lifecycle_not_import() {
    let orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        lifecycle_state: AvatarLifecycleState::Loading,
        ..Default::default()
    };
    let mut vm = UiViewModel::default();
    vm.update_from_orchestrator(&orch);

    // Model is imported but lifecycle is Loading, so is_ready must be false.
    assert!(vm.avatar.imported_model.is_some());
    assert!(!vm.avatar.is_ready);
    assert_eq!(
        vm.avatar.lifecycle,
        crate::ui_model::AvatarLifecycleState::Loading
    );
    assert!(!vm.avatar.load_failed);
}

#[test]
fn ready_lifecycle_sets_avatar_ready_in_view_model() {
    let orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        lifecycle_state: AvatarLifecycleState::Ready,
        ..Default::default()
    };
    let mut vm = UiViewModel::default();
    vm.update_from_orchestrator(&orch);

    assert!(vm.avatar.is_ready);
    assert_eq!(
        vm.avatar.lifecycle,
        crate::ui_model::AvatarLifecycleState::Ready
    );
    assert!(!vm.avatar.load_failed);
}

#[test]
fn orchestrator_view_model_failed_sets_load_failed() {
    let orch = Orchestrator {
        imported_model: Some(stub_imported_model()),
        lifecycle_state: AvatarLifecycleState::Failed,
        ..Default::default()
    };
    let mut vm = UiViewModel::default();
    vm.update_from_orchestrator(&orch);

    assert!(!vm.avatar.is_ready);
    assert!(vm.avatar.load_failed);
    assert_eq!(
        vm.avatar.lifecycle,
        crate::ui_model::AvatarLifecycleState::Failed
    );
}

#[test]
fn map_lifecycle_state_round_trip() {
    use vtuber_avatar::lifecycle::AvatarLifecycleState as Engine;

    assert_eq!(
        map_avatar_lifecycle_state(Engine::NoAvatar),
        crate::ui_model::AvatarLifecycleState::None
    );
    assert_eq!(
        map_avatar_lifecycle_state(Engine::Loading),
        crate::ui_model::AvatarLifecycleState::Loading
    );
    assert_eq!(
        map_avatar_lifecycle_state(Engine::Binding),
        crate::ui_model::AvatarLifecycleState::Binding
    );
    assert_eq!(
        map_avatar_lifecycle_state(Engine::Ready),
        crate::ui_model::AvatarLifecycleState::Ready
    );
    assert_eq!(
        map_avatar_lifecycle_state(Engine::Unloading),
        crate::ui_model::AvatarLifecycleState::Unloading
    );
    assert_eq!(
        map_avatar_lifecycle_state(Engine::Failed),
        crate::ui_model::AvatarLifecycleState::Failed
    );
}

const REVIEW_FIXTURE_JSON: &str = r#"{
    "asset": {"version": "2.0"},
    "scenes": [{"nodes": [0]}],
    "nodes": [{"name": "Hips", "children": [1]}, {"name": "Head"}],
    "extensionsUsed": ["VRMC_vrm"],
    "extensions": {
        "VRMC_vrm": {
            "specVersion": "1.0",
            "meta": {
                "name": "Review Fixture",
                "authors": ["Fixture Author"],
                "avatarPermission": "onlyAuthor",
                "allowExcessivelyViolentUsage": false,
                "allowExcessivelySexualUsage": false,
                "commercialUsage": "personalNonProfit",
                "modification": "prohibited",
                "licenseUrl": "https://vrm.dev/licenses/1.0/"
            },
            "humanoid": {
                "humanBones": {
                    "hips": {"node": 0},
                    "head": {"node": 1}
                }
            }
        }
    }
}"#;

fn write_review_fixture(dir: &tempfile::TempDir) -> PathBuf {
    let mut json_chunk = REVIEW_FIXTURE_JSON.as_bytes().to_vec();
    while !json_chunk.len().is_multiple_of(4) {
        json_chunk.push(b' ');
    }
    let bin_chunk = [0_u8; 12];
    let total_length = 12 + 8 + json_chunk.len() + 8 + bin_chunk.len();
    let mut bytes = Vec::with_capacity(total_length);
    bytes.extend_from_slice(&0x46546C67_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    bytes.extend_from_slice(&(total_length as u32).to_le_bytes());
    bytes.extend_from_slice(&(json_chunk.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&0x4E4F534A_u32.to_le_bytes());
    bytes.extend_from_slice(&json_chunk);
    bytes.extend_from_slice(&(bin_chunk.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&0x004E4942_u32.to_le_bytes());
    bytes.extend_from_slice(&bin_chunk);

    let path = dir.path().join("review.vrm");
    std::fs::write(&path, bytes).unwrap();
    path
}

fn complete_review(orch: &mut Orchestrator) {
    let (request_id, work) = orch.pending_file_work.take().unwrap();
    let AvatarFileWork::Review(path) = work else {
        panic!("expected review work")
    };
    let binary = [0; 12];
    let glb = vtuber_avatar::glb::Glb::new(
        serde_json::from_str(REVIEW_FIXTURE_JSON).unwrap(),
        Some(&binary),
    )
    .to_vec()
    .unwrap();
    let review = crate::license_review::extract_vrm_license_review(&path, &glb).unwrap();
    orch.complete_avatar_work(
        request_id,
        Ok(AvatarFileResult::Review {
            path,
            review,
            source_id: hex::encode(Sha256::digest(&glb)),
        }),
    );
}

#[test]
fn cancelled_or_superseded_work_cannot_commit_a_model_or_report_an_error() {
    for unload in [false, true] {
        let mut orch = Orchestrator::default();
        orch.queue_imported_model(stub_imported_model_with_id("candidate"));
        let pending = orch.take_pending_load_request().unwrap();
        if unload {
            orch.process_action(&UiAction::UnloadAvatar);
        } else {
            orch.queue_imported_model(stub_imported_model_with_id("replacement"));
        }
        let id = vtuber_avatar::AvatarAssetId::new(&pending.model.id);
        let imported = vtuber_avatar::ImportedAvatar::new(
            id.clone(),
            vtuber_avatar::UserAssetPath::avatar_model_path(&id).unwrap(),
            "candidate",
        );
        orch.complete_avatar_work(
            pending.request_id,
            Ok(AvatarFileResult::Load(
                vtuber_avatar::LoadImportedAvatarRequest {
                    request_id: pending.request_id,
                    imported,
                },
                pending.model,
            )),
        );
        orch.complete_avatar_work(
            pending.request_id,
            Err(OrchestratorError::AvatarLoadRejected("late failure".into())),
        );
        assert!(orch.prepared_load.is_none());
        assert!(orch.last_error().is_none());
        assert!(orch.imported_model.is_none());
        if !unload {
            assert_eq!(
                orch.take_pending_load_request().unwrap().model.id,
                "replacement"
            );
        }
    }
}

#[test]
fn cancelling_a_review_ignores_its_late_completion() {
    let mut orch = Orchestrator::default();
    orch.process_action(&UiAction::RequestAvatarImportReview {
        path: PathBuf::from("review.vrm"),
    });
    let (request_id, _) = orch.pending_file_work.take().unwrap();
    complete_review_value(&mut orch, request_id);
    let pending = orch.pending_avatar_import.take().unwrap();
    orch.process_action(&UiAction::CancelAvatarImportReview);
    orch.complete_avatar_work(
        request_id,
        Ok(AvatarFileResult::Review {
            path: pending.path,
            source_id: pending.source_id,
            review: pending.review,
        }),
    );
    assert!(orch.pending_avatar_import.is_none());
    assert_eq!(orch.import_state(), &ImportState::Idle);
}

fn complete_review_value(orch: &mut Orchestrator, request_id: u64) {
    let path = PathBuf::from("review.vrm");
    let bytes =
        vtuber_avatar::glb::Glb::new(serde_json::from_str(REVIEW_FIXTURE_JSON).unwrap(), None)
            .to_vec()
            .unwrap();
    let review = crate::license_review::extract_vrm_license_review(&path, &bytes).unwrap();
    orch.complete_avatar_work(
        request_id,
        Ok(AvatarFileResult::Review {
            path,
            review,
            source_id: hex::encode(Sha256::digest(&bytes)),
        }),
    );
}

#[test]
#[ignore = "generated Quint ITF traces"]
fn quint_review() {
    use crate::quint_replay::{number, traces};
    traces("review", |states| {
        let dir = tempfile::tempdir().unwrap();
        let path_a = dir.path().join("A.vrm");
        let path_b = dir.path().join("B.vrm");
        let bytes = std::fs::read(write_review_fixture(&dir)).unwrap();
        let marker = bytes
            .windows(14)
            .position(|w| w == b"Review Fixture")
            .unwrap();
        let versions = (*b"AXB").map(|name| {
            let mut bytes = bytes.clone();
            bytes[marker] = name;
            bytes
        });
        let ids = versions
            .each_ref()
            .map(|bytes| hex::encode(Sha256::digest(bytes)));
        let mut a_version = 0;
        std::fs::write(&path_a, &versions[a_version]).unwrap();
        std::fs::write(&path_b, &versions[2]).unwrap();
        let mut app = App::new();
        app.insert_resource(Orchestrator::new(dir.path().join("managed")))
            .init_resource::<AvatarIoRuntime>()
            .add_systems(Update, prepare_avatar_io_system);
        let mut stale_id = 0;
        for row in states {
            let event = row["event"].as_str().unwrap();
            let mut orch = app.world_mut().resource_mut::<Orchestrator>();
            if matches!(event, "chooseA" | "chooseB" | "cancel" | "unload") {
                stale_id = orch.active_request_id.unwrap_or(stale_id);
            }
            match event {
                "chooseA" | "chooseB" => {
                    let path = if event == "chooseA" {
                        path_a.clone()
                    } else {
                        path_b.clone()
                    };
                    orch.process_action(&UiAction::RequestAvatarImportReview { path });
                }
                "complete" | "error"
                    if matches!(orch.pending_file_work, Some((_, AvatarFileWork::Review(_)))) =>
                {
                    if event == "complete" {
                        wait_for_avatar_preparation(&mut app);
                    } else {
                        let (id, _) = orch.pending_file_work.take().unwrap();
                        orch.complete_avatar_work(
                            id,
                            Err(OrchestratorError::LicenseReviewFailed("unreadable".into())),
                        );
                    }
                }
                "editA" => {
                    a_version = 1 - a_version;
                    std::fs::write(&path_a, &versions[a_version]).unwrap();
                }
                "readImport"
                    if matches!(
                        orch.pending_file_work,
                        Some((_, AvatarFileWork::Import { .. }))
                    ) =>
                {
                    wait_for_avatar_preparation(&mut app);
                    if row["phase"] == "Failed" {
                        let orch = app.world().resource::<Orchestrator>();
                        assert!(
                            matches!(orch.last_error(), Some(OrchestratorError::ImportFailed(detail))
                            if detail == &ModelImportError::ReviewedFileChanged.to_string())
                        );
                        assert!(orch.prepared_load.is_none());
                    }
                }
                "stale" => complete_review_value(&mut orch, stale_id),
                "check" | "uncheck" => {
                    orch.process_action(&UiAction::SetAvatarImportReviewAccepted {
                        accepted: event == "check",
                    })
                }
                "confirm" => orch.process_action(&UiAction::AcceptAvatarImportReview),
                "cancel" => orch.process_action(&UiAction::CancelAvatarImportReview),
                "unload" => orch.process_action(&UiAction::UnloadAvatar),
                "init" | "complete" | "readImport" | "error" => {}
                other => panic!("unknown review event {other}"),
            }
            let orch = app.world().resource::<Orchestrator>();
            let (phase, path) = match (
                &orch.pending_file_work,
                &orch.pending_avatar_import,
                orch.import_state(),
            ) {
                (Some((_, AvatarFileWork::Review(path))), None, ImportState::InProgress) => {
                    ("Reading", Some(path))
                }
                (
                    Some((
                        _,
                        AvatarFileWork::Import {
                            path,
                            reviewed_id: Some(id),
                        },
                    )),
                    None,
                    ImportState::InProgress,
                ) => {
                    assert_eq!(id, &ids[number(&row["reviewed"]) as usize - 1]);
                    ("Importing", Some(path))
                }
                (None, Some(pending), ImportState::Idle) => {
                    assert_eq!(
                        pending.source_id,
                        ids[number(&row["reviewed"]) as usize - 1]
                    );
                    ("Review", Some(&pending.path))
                }
                (None, None, ImportState::Failed(_)) => ("Failed", None),
                (None, None, ImportState::Idle) => ("Idle", None),
                (None, None, ImportState::Success) => {
                    let (_, model) = orch.prepared_load.as_ref().unwrap();
                    assert_eq!(model.id, ids[number(&row["imported"]) as usize - 1]);
                    ("Loaded", Some(&model.original_path))
                }
                other => panic!("inconsistent review state {other:?}"),
            };
            assert_eq!(row["phase"], phase);
            assert_eq!(
                row["checked"],
                orch.pending_avatar_import
                    .as_ref()
                    .is_some_and(|p| p.accepted)
            );
            if let Some(path) = path {
                assert_eq!(
                    path,
                    if number(&row["file"]) == 1 {
                        &path_a
                    } else {
                        &path_b
                    }
                );
            }
        }
    });
}

#[test]
fn review_request_holds_the_model_until_explicit_acceptance() {
    let path = PathBuf::from("review.vrm");
    let mut orch = Orchestrator::default();

    orch.process_action(&UiAction::RequestAvatarImportReview { path: path.clone() });
    complete_review(&mut orch);

    let pending = orch.pending_avatar_import.as_ref().expect("review pending");
    assert_eq!(pending.path, path);
    assert!(!pending.accepted);
    assert!(!orch.has_imported_model());

    orch.process_action(&UiAction::SetAvatarImportReviewAccepted { accepted: true });
    assert!(
        orch.pending_avatar_import
            .as_ref()
            .expect("review pending")
            .accepted
    );
    assert!(!orch.has_imported_model());

    orch.process_action(&UiAction::AcceptAvatarImportReview);

    assert!(!orch.has_imported_model());
    assert!(orch.pending_avatar_import.is_none());
    assert!(matches!(
        orch.pending_file_work,
        Some((
            _,
            AvatarFileWork::Import {
                reviewed_id: Some(_),
                ..
            }
        ))
    ));
}

#[test]
fn import_is_blocked_while_the_review_is_unchecked() {
    let path = PathBuf::from("review.vrm");
    let mut orch = Orchestrator::default();

    orch.process_action(&UiAction::RequestAvatarImportReview { path });
    complete_review(&mut orch);
    orch.process_action(&UiAction::AcceptAvatarImportReview);

    assert!(!orch.has_imported_model());
    assert!(orch.pending_load.is_none());
    assert!(orch.pending_avatar_import.is_some());
}

#[test]
fn cancel_discards_the_pending_review_and_allows_a_fresh_one() {
    let path = PathBuf::from("review.vrm");
    let mut orch = Orchestrator::default();

    orch.process_action(&UiAction::RequestAvatarImportReview { path: path.clone() });
    complete_review(&mut orch);
    orch.process_action(&UiAction::SetAvatarImportReviewAccepted { accepted: true });
    orch.process_action(&UiAction::CancelAvatarImportReview);

    assert!(orch.pending_avatar_import.is_none());
    assert!(!orch.has_imported_model());

    // The same file must be reviewed again; acceptance is never remembered.
    orch.process_action(&UiAction::RequestAvatarImportReview { path });
    complete_review(&mut orch);
    let pending = orch.pending_avatar_import.as_ref().expect("review pending");
    assert!(!pending.accepted);
}

#[test]
fn failed_review_result_leaves_no_pending_review_or_model() {
    let mut orch = Orchestrator::default();
    orch.process_action(&UiAction::RequestAvatarImportReview {
        path: PathBuf::from("broken.vrm"),
    });
    let (id, _) = orch.pending_file_work.take().unwrap();
    let error = OrchestratorError::LicenseReviewFailed("invalid GLB".into());
    orch.complete_avatar_work(id, Err(error.clone()));
    assert!(orch.pending_avatar_import.is_none());
    assert!(!orch.has_imported_model());
    assert_eq!(orch.last_error(), Some(&error));
}

fn expression_action_app(settings_path: PathBuf) -> App {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .init_resource::<vtuber_avatar::AvatarLifecycle>()
        .init_resource::<ExpressionBindingStore>()
        .init_resource::<vtuber_avatar::ManualExpressionSelection>()
        .init_resource::<crate::ndi_output::NdiOutputIntent>()
        .insert_resource(AppSettings::empty_at(settings_path))
        .add_message::<vtuber_avatar::ManualExpressionRequest>()
        .add_message::<vtuber_avatar::ArmPoseProfileChange>()
        .add_message::<vtuber_avatar::ResetCameraRequest>()
        .add_systems(Update, process_ui_actions_system);
    let root = app.world_mut().spawn_empty().id();
    let generation = {
        let mut lifecycle = app
            .world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>();
        lifecycle.request_load(root).unwrap();
        lifecycle.start_binding(root);
        lifecycle.finish_ready();
        lifecycle.current_generation()
    };
    let catalog = vtuber_avatar::AvatarExpressionCatalog::build(
        "model-a".into(),
        generation.0,
        [
            ("happy", true),
            ("angry", true),
            ("smile", false),
            ("custom49", false),
        ]
        .into_iter()
        .map(|(id, preset)| vtuber_avatar::ExpressionCatalogInput {
            id,
            declared_as_preset: preset,
            declared_morph_bind_count: 1,
            resolved_morph_bind_count: 1,
            declared_material_bind_count: 0,
            resolved_material_bind_count: 0,
            unresolved_material_bind_count: 0,
            unsupported_material_bind_count: 0,
        }),
    );
    app.world_mut()
        .resource_mut::<vtuber_avatar::AvatarLifecycle>()
        .set_expression_catalog(Some(catalog));
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .set_imported_model_for_tests(Some(stub_imported_model_with_id("model-a")));
    app
}

fn stub_imported_model_with_id(id: &str) -> ImportedModel {
    ImportedModel {
        id: id.into(),
        name: "Test Model".into(),
        asset_path: PathBuf::new(),
        meta_path: PathBuf::new(),
        summary: Default::default(),
        original_path: PathBuf::new(),
        size: 0,
    }
}

fn take_manual_requests(app: &mut App) -> Vec<vtuber_avatar::ManualExpressionRequest> {
    app.world_mut()
        .resource_mut::<Messages<vtuber_avatar::ManualExpressionRequest>>()
        .drain()
        .collect()
}

/// Model ID and generation of the currently loaded test avatar.
fn expression_target(app: &App) -> (String, vtuber_avatar::AvatarGeneration) {
    (
        "model-a".to_string(),
        app.world()
            .resource::<vtuber_avatar::AvatarLifecycle>()
            .current_generation(),
    )
}

#[test]
fn assigning_a_far_catalog_expression_persists_and_clears_manual() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    let mut app = expression_action_app(path.clone());
    let (model_id, generation) = expression_target(&app);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::AssignExpressionKey {
            target: crate::actions::ModelActionTarget {
                model_id,
                generation,
            },
            key: ExpressionKey::Digit1,
            expression: Some("custom49".into()),
        });
    app.update();

    let store = app.world().resource::<ExpressionBindingStore>();
    assert_eq!(
        store
            .bindings_for("model-a")
            .expect("saved entry")
            .expression_for(ExpressionKey::Digit1),
        Some("custom49")
    );
    let saved = crate::settings::load_expression_bindings(&path).expect("reload");
    assert_eq!(
        saved
            .bindings_for("model-a")
            .expect("persisted model")
            .expression_for(ExpressionKey::Digit1),
        Some("custom49")
    );
    assert!(matches!(
        take_manual_requests(&mut app).as_slice(),
        [vtuber_avatar::ManualExpressionRequest::Clear { .. }]
    ));
    assert!(
        app.world()
            .resource::<Orchestrator>()
            .last_error()
            .is_none()
    );
}

#[test]
fn reassign_moves_the_expression_and_vacates_the_old_key() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    // The fixture catalog defaults to Digit1=happy and Digit2=angry.
    let mut app = expression_action_app(path);
    let (model_id, generation) = expression_target(&app);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::AssignExpressionKey {
            target: crate::actions::ModelActionTarget {
                model_id,
                generation,
            },
            key: ExpressionKey::Digit1,
            expression: Some("angry".into()),
        });
    app.update();

    let store = app.world().resource::<ExpressionBindingStore>();
    let bindings = store.bindings_for("model-a").expect("saved entry");
    assert_eq!(
        bindings.expression_for(ExpressionKey::Digit1),
        Some("angry")
    );
    assert_eq!(bindings.expression_for(ExpressionKey::Digit2), None);
    assert_eq!(bindings.key_for("happy"), None);
}

#[test]
fn reset_restores_the_deterministic_defaults() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    let mut app = expression_action_app(path);
    let (model_id, generation) = expression_target(&app);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::AssignExpressionKey {
            target: crate::actions::ModelActionTarget {
                model_id,
                generation,
            },
            key: ExpressionKey::Digit1,
            expression: None,
        });
    app.update();
    assert_eq!(
        app.world()
            .resource::<ExpressionBindingStore>()
            .bindings_for("model-a")
            .expect("saved entry")
            .expression_for(ExpressionKey::Digit1),
        None
    );

    let (model_id, generation) = expression_target(&app);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ResetExpressionBindings {
            target: crate::actions::ModelActionTarget {
                model_id,
                generation,
            },
        });
    app.update();
    assert_eq!(
        app.world()
            .resource::<ExpressionBindingStore>()
            .bindings_for("model-a")
            .expect("saved entry")
            .expression_for(ExpressionKey::Digit1),
        Some("happy")
    );
}

#[test]
fn save_failure_keeps_the_previous_assignment_and_reports_an_error() {
    let directory = tempfile::tempdir().unwrap();
    // A directory path makes the atomic settings write fail.
    let path = directory.path().to_path_buf();
    let mut app = expression_action_app(path);
    let defaults = ExpressionBindings::default_for(
        app.world()
            .resource::<vtuber_avatar::AvatarLifecycle>()
            .expression_catalog()
            .expect("catalog"),
    );
    app.world_mut()
        .resource_mut::<ExpressionBindingStore>()
        .set("model-a".into(), defaults);
    let (model_id, generation) = expression_target(&app);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::AssignExpressionKey {
            target: crate::actions::ModelActionTarget {
                model_id,
                generation,
            },
            key: ExpressionKey::Digit1,
            expression: Some("smile".into()),
        });
    app.update();

    let store = app.world().resource::<ExpressionBindingStore>();
    assert_eq!(
        store
            .bindings_for("model-a")
            .expect("previous entry")
            .expression_for(ExpressionKey::Digit1),
        Some("happy"),
        "a failed save must not apply the candidate"
    );
    assert!(matches!(
        app.world().resource::<Orchestrator>().last_error(),
        Some(OrchestratorError::ExpressionSettingsFailed(_))
    ));
    assert!(take_manual_requests(&mut app).is_empty());
}

#[test]
fn toggle_key_emits_a_generation_bound_manual_request() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    let mut app = expression_action_app(path);
    let generation = app
        .world()
        .resource::<vtuber_avatar::AvatarLifecycle>()
        .current_generation();
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ToggleExpressionKey {
            generation,
            key: ExpressionKey::Digit1,
        });
    app.update();

    assert_eq!(
        take_manual_requests(&mut app),
        vec![vtuber_avatar::ManualExpressionRequest::Toggle {
            generation,
            expression: "happy".into(),
        }]
    );

    // A key with no binding emits nothing.
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ToggleExpressionKey {
            generation,
            key: ExpressionKey::KeyM,
        });
    app.update();
    assert!(take_manual_requests(&mut app).is_empty());
}

#[test]
fn stale_model_actions_never_reach_the_replacement_model() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    let mut app = expression_action_app(path.clone());
    app.init_resource::<ArmPoseOverrideStore>();
    let b_profile = ArmPoseProfileOverride::from_profile(vtuber_avatar::ArmPoseProfile {
        arm_drop_radians: 0.4,
        ..Default::default()
    });
    app.world_mut()
        .resource_mut::<ArmPoseOverrideStore>()
        .set("model-b", b_profile)
        .unwrap();
    let arms_before = app.world().resource::<ArmPoseOverrideStore>().clone();
    let (model_a, generation_a) = expression_target(&app);

    // Actions issued from model A's snapshot are already queued.
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ToggleExpressionKey {
            generation: generation_a,
            key: ExpressionKey::Digit1,
        });
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ClearManualExpression {
            generation: generation_a,
        });
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::AssignExpressionKey {
            target: crate::actions::ModelActionTarget {
                model_id: model_a.clone(),
                generation: generation_a,
            },
            key: ExpressionKey::Digit1,
            expression: Some("smile".into()),
        });
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ResetExpressionBindings {
            target: crate::actions::ModelActionTarget {
                model_id: model_a.clone(),
                generation: generation_a,
            },
        });
    let target_a = crate::actions::ModelActionTarget {
        model_id: model_a.clone(),
        generation: generation_a,
    };
    for action in [
        UiAction::SetArmPoseProfile {
            target: target_a.clone(),
            profile: ArmPoseProfileOverride::from_profile(vtuber_avatar::ArmPoseProfile::default()),
        },
        UiAction::ResetArmPoseProfile { target: target_a },
    ] {
        app.world_mut().resource_mut::<ActionQueue>().emit(action);
    }

    // Replace model A with model B before the orchestrator consumes them.
    let root_b = app.world_mut().spawn_empty().id();
    let generation_b = {
        let mut lifecycle = app
            .world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>();
        lifecycle.request_replace(root_b).unwrap();
        lifecycle.finish_unload();
        lifecycle.start_binding(root_b);
        let catalog = vtuber_avatar::AvatarExpressionCatalog::build(
            "model-b".into(),
            lifecycle.current_generation().0,
            [vtuber_avatar::ExpressionCatalogInput {
                id: "happy",
                declared_as_preset: true,
                declared_morph_bind_count: 1,
                resolved_morph_bind_count: 1,
                declared_material_bind_count: 0,
                resolved_material_bind_count: 0,
                unresolved_material_bind_count: 0,
                unsupported_material_bind_count: 0,
            }],
        );
        lifecycle.set_expression_catalog(Some(catalog));
        lifecycle.finish_ready();
        lifecycle.current_generation()
    };
    assert_ne!(generation_a, generation_b);
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .set_imported_model_for_tests(Some(stub_imported_model_with_id("model-b")));

    // A matching model ID also cannot authorize an old instance generation.
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ResetArmPoseProfile {
            target: crate::actions::ModelActionTarget {
                model_id: "model-b".into(),
                generation: generation_a,
            },
        });

    app.update();

    let requests = take_manual_requests(&mut app);
    assert!(
        !requests.iter().any(|request| matches!(
            request,
            vtuber_avatar::ManualExpressionRequest::Toggle { .. }
        )),
        "an A toggle must not become a B toggle"
    );
    assert!(
        requests.iter().all(|request| !matches!(
            request,
            vtuber_avatar::ManualExpressionRequest::Clear { generation } if *generation == generation_b
        )),
        "an A clear must not clear B"
    );

    let store = app.world().resource::<ExpressionBindingStore>();
    assert!(
        store.bindings_for("model-b").is_none(),
        "an A assignment must not be saved for B"
    );
    assert!(
        store.bindings_for("model-a").is_none(),
        "a stale assignment must not be saved at all"
    );
    assert_eq!(app.world().resource::<ArmPoseOverrideStore>(), &arms_before);
    assert!(
        app.world()
            .resource::<Messages<ArmPoseProfileChange>>()
            .is_empty()
    );
    assert!(
        !path.exists(),
        "stale operations must not save either model"
    );
}

#[test]
fn expression_snapshot_rejects_pending_model_catalog_mismatch() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    let mut app = expression_action_app(path);
    app.add_systems(Update, sync_expression_view_model);

    // The import of B succeeded, but the lifecycle and catalog still
    // describe the rendered model A.
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .set_imported_model_for_tests(Some(stub_imported_model_with_id("model-b")));
    app.update();

    let vm = app.world().resource::<UiViewModel>();
    assert!(
        !vm.expression.has_catalog,
        "a mixed B/gA/A snapshot must not be operable"
    );
    assert!(vm.expression.target.is_none());
    assert!(vm.expression.entries.is_empty());
    assert!(vm.expression.selected.is_none());
}

#[test]
fn pending_model_bindings_are_not_used_for_old_generation_actions() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    let mut app = expression_action_app(path.clone());
    let generation_a = app
        .world()
        .resource::<vtuber_avatar::AvatarLifecycle>()
        .current_generation();

    // A's default is Digit1=happy; B has a conflicting saved binding.
    let mut b_bindings = ExpressionBindings::default();
    b_bindings.assign(ExpressionKey::Digit1, "angry");
    app.world_mut()
        .resource_mut::<ExpressionBindingStore>()
        .set("model-b".into(), b_bindings);

    // Pending-import state: only the orchestrator model changed.
    app.world_mut()
        .resource_mut::<Orchestrator>()
        .set_imported_model_for_tests(Some(stub_imported_model_with_id("model-b")));

    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ToggleExpressionKey {
            generation: generation_a,
            key: ExpressionKey::Digit1,
        });
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::AssignExpressionKey {
            target: crate::actions::ModelActionTarget {
                model_id: "model-b".into(),
                generation: generation_a,
            },
            key: ExpressionKey::Digit1,
            expression: Some("smile".into()),
        });
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ResetExpressionBindings {
            target: crate::actions::ModelActionTarget {
                model_id: "model-b".into(),
                generation: generation_a,
            },
        });
    app.update();

    assert!(
        take_manual_requests(&mut app).is_empty(),
        "an A-generation toggle must not use pending B bindings"
    );
    let store = app.world().resource::<ExpressionBindingStore>();
    assert_eq!(
        store
            .bindings_for("model-b")
            .expect("B entry")
            .expression_for(ExpressionKey::Digit1),
        Some("angry"),
        "B settings must be unchanged"
    );
    assert!(store.bindings_for("model-a").is_none());
    assert!(
        !path.is_file(),
        "a mismatched action must not write the settings file"
    );

    // Complete the swap; normal B operations still work.
    let root_b = app.world_mut().spawn_empty().id();
    let generation_b = {
        let mut lifecycle = app
            .world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>();
        lifecycle.request_replace(root_b).unwrap();
        lifecycle.finish_unload();
        lifecycle.start_binding(root_b);
        let catalog = vtuber_avatar::AvatarExpressionCatalog::build(
            "model-b".into(),
            lifecycle.current_generation().0,
            [vtuber_avatar::ExpressionCatalogInput {
                id: "angry",
                declared_as_preset: true,
                declared_morph_bind_count: 1,
                resolved_morph_bind_count: 1,
                declared_material_bind_count: 0,
                resolved_material_bind_count: 0,
                unresolved_material_bind_count: 0,
                unsupported_material_bind_count: 0,
            }],
        );
        lifecycle.set_expression_catalog(Some(catalog));
        lifecycle.finish_ready();
        lifecycle.current_generation()
    };
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::ToggleExpressionKey {
            generation: generation_b,
            key: ExpressionKey::Digit1,
        });
    app.update();
    assert_eq!(
        take_manual_requests(&mut app),
        vec![vtuber_avatar::ManualExpressionRequest::Toggle {
            generation: generation_b,
            expression: "angry".into(),
        }]
    );
}

#[test]
fn expression_view_model_lists_every_entry_and_all_36_rows() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.toml");
    let mut app = expression_action_app(path);
    app.add_systems(Update, sync_expression_view_model);
    let (model_id, generation) = expression_target(&app);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::AssignExpressionKey {
            target: crate::actions::ModelActionTarget {
                model_id,
                generation,
            },
            key: ExpressionKey::Digit1,
            expression: Some("custom49".into()),
        });
    app.world_mut()
        .resource_mut::<vtuber_avatar::ManualExpressionSelection>()
        .toggle(generation, "smile");
    app.update();
    app.update();

    let vm = app.world().resource::<UiViewModel>();
    assert_eq!(vm.expression.entries.len(), 4);
    assert_eq!(vm.expression.bindings.len(), 36);
    assert_eq!(
        vm.expression.bindings[0].expression.as_deref(),
        Some("custom49")
    );
    assert!(vm.expression.has_catalog);
    assert_eq!(
        vm.expression
            .target
            .as_ref()
            .map(|target| target.model_id.as_str()),
        Some("model-a")
    );
    assert_eq!(
        vm.expression
            .target
            .as_ref()
            .map(|target| target.generation),
        Some(generation)
    );
    assert_eq!(vm.expression.selected.as_deref(), Some("smile"));
    let smile_row = vm
        .expression
        .bindings
        .iter()
        .find(|row| row.expression.as_deref() == Some("smile"))
        .expect("smile keeps its default key");
    assert!(
        smile_row.selected,
        "selection is marked on the assigned key"
    );
}

#[test]
fn view_model_exposes_review_and_acceptance_state() {
    let path = PathBuf::from("review.vrm");
    let mut orch = Orchestrator::default();
    let mut vm = UiViewModel::default();

    orch.process_action(&UiAction::RequestAvatarImportReview { path });
    complete_review(&mut orch);
    orch.process_action(&UiAction::SetAvatarImportReviewAccepted { accepted: true });
    vm.update_from_orchestrator(&orch);

    assert!(vm.avatar_import_review.review.is_some());
    assert!(vm.avatar_import_review.accepted);

    orch.process_action(&UiAction::CancelAvatarImportReview);
    vm.update_from_orchestrator(&orch);

    assert!(vm.avatar_import_review.review.is_none());
    assert!(!vm.avatar_import_review.accepted);
}

#[test]
fn spout_actions_are_independent_of_ndi_and_tracking() {
    let mut app = App::new();
    app.init_resource::<Orchestrator>()
        .init_resource::<ActionQueue>()
        .init_resource::<UiViewModel>()
        .init_resource::<crate::ndi_output::NdiOutputIntent>()
        .init_resource::<PreviewState>()
        .init_resource::<AvatarMotionMirror>()
        .add_systems(Update, process_ui_actions_system);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::StartSpoutOutput);
    app.update();
    let intent = app.world().resource::<crate::ndi_output::NdiOutputIntent>();
    assert!(intent.spout_requested);
    assert!(!intent.is_requested());
    assert_eq!(
        app.world().resource::<Orchestrator>().pipeline_state(),
        PipelineState::Idle
    );
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::StartNdiOutput);
    app.world_mut()
        .resource_mut::<ActionQueue>()
        .emit(UiAction::StopSpoutOutput);
    app.update();
    let intent = app.world().resource::<crate::ndi_output::NdiOutputIntent>();
    assert!(!intent.spout_requested);
    assert!(intent.is_requested());
}
