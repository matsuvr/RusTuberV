//! Orchestration bridge and UI snapshot for optional NDI output.
//!
//! This module owns no sender handles in the UI model. It translates explicit
//! UI intent into the `vtuber-ndi` controller, coordinates the avatar output
//! resources, and publishes a small immutable snapshot for Bevy UI.

use bevy::prelude::*;
use vtuber_avatar::{AvatarOutputFrameSlot, AvatarOutputState};
use vtuber_ndi::{NdiOutputConfig, NdiOutputController, NdiOutputStatus};

use crate::orchestrator::Orchestrator;
use crate::ui_model::{NdiOutputUiState, UiViewModel};

/// Session-local desired state emitted by explicit Start/Stop UI actions.
#[derive(Resource, Debug, Default)]
pub struct NdiOutputIntent {
    requested: bool,
    generation: u64,
    /// Independent, session-local OS-local texture output intent.
    pub spout_requested: bool,
}

impl NdiOutputIntent {
    /// Requests one sender start. Repeated requests in the same session are
    /// intentionally idempotent.
    pub fn request_start(&mut self) {
        if !self.requested {
            self.generation = self.generation.saturating_add(1);
            self.requested = true;
        }
    }

    /// Requests sender stop and deactivates future output submissions.
    pub fn request_stop(&mut self) {
        self.requested = false;
    }

    /// Returns whether the current intent wants a sender.
    #[must_use]
    pub const fn is_requested(&self) -> bool {
        self.requested
    }

    /// Returns the monotonically increasing start-intent generation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

/// OS-local sender state (Spout2 on Windows, Syphon on macOS); native handles never enter the UI or Bevy world.
#[derive(Resource, Default)]
pub struct SpoutOutputRuntime {
    controller: crate::local_output::Controller,
    power: Option<vtuber_platform::PowerState>,
    attempted: bool,
}

impl SpoutOutputRuntime {
    /// Stop without joining the native worker on the UI thread.
    pub fn stop(&mut self) {
        self.controller.stop();
    }
    fn update(&mut self, requested: &mut bool, has_model: bool, ready: bool) -> bool {
        self.controller.poll();
        let power = vtuber_platform::power_state();
        let changed = self.power.is_some_and(|previous| previous != power);
        self.power = Some(power);
        if !has_model {
            *requested = false;
        }
        if changed || power.sleeping || !ready || !*requested {
            self.controller.stop();
            self.attempted = false;
            return false;
        }
        if self.controller.is_stopping() {
            return false;
        }
        if !self.attempted {
            self.controller.start();
            self.attempted = true;
        }
        match self.controller.status() {
            crate::local_output::Status::Error(_) => {
                *requested = false;
                false
            }
            crate::local_output::Status::Off => false,
            #[cfg(target_os = "macos")]
            crate::local_output::Status::Starting | crate::local_output::Status::Live => {
                self.controller.has_clients()
            }
            #[cfg(not(target_os = "macos"))]
            crate::local_output::Status::Starting | crate::local_output::Status::Live => true,
        }
    }
}

/// App-owned resource that retains the NDI controller and start-attempt state.
#[derive(Resource, Debug)]
pub struct NdiOutputRuntime {
    controller: NdiOutputController,
    attempted_generation: Option<u64>,
    power: vtuber_platform::PowerState,
}

impl Default for NdiOutputRuntime {
    fn default() -> Self {
        Self::from_controller(NdiOutputController::new())
    }
}

impl NdiOutputRuntime {
    /// Wraps an existing backend controller.
    ///
    /// Tests inject a scripted sender here. Production uses [`Default`].
    #[must_use]
    pub fn from_controller(controller: NdiOutputController) -> Self {
        Self {
            controller,
            attempted_generation: None,
            power: vtuber_platform::power_state(),
        }
    }
}

impl NdiOutputRuntime {
    /// Returns the transport-neutral backend status.
    #[must_use]
    pub fn status(&self) -> NdiOutputStatus {
        self.controller.status()
    }

    /// Returns the bounded sender metrics.
    #[must_use]
    pub fn metrics(&self) -> vtuber_ndi::NdiOutputMetrics {
        self.controller.metrics()
    }

    fn start_for_generation(
        &mut self,
        generation: u64,
        config: NdiOutputConfig,
    ) -> Result<(), vtuber_ndi::NdiOutputError> {
        self.attempted_generation = Some(generation);
        match self.controller.start(config) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.attempted_generation = None;
                Err(error)
            }
        }
    }

    fn stop(&mut self) {
        let _ = self.controller.request_stop();
        self.attempted_generation = None;
    }

    fn sync_power(&mut self, power: vtuber_platform::PowerState) -> bool {
        let changed = power != self.power;
        self.power = power;
        let _ = self.controller.poll();
        if changed || power.sleeping {
            self.stop();
        }
        changed || power.sleeping || self.controller.is_stopping()
    }

    fn submit_frame(&self, frame: vtuber_core::VideoOutputFrame) {
        let _ = self.controller.submit_frame(frame);
    }
}

/// Converts backend state and small metrics into the UI-only snapshot.
pub fn sync_ndi_output_view_model_system(
    runtime: Res<NdiOutputRuntime>,
    spout: Option<Res<SpoutOutputRuntime>>,
    mut view_model: ResMut<UiViewModel>,
) {
    if let Some(spout) = spout {
        view_model.spout_status = spout.controller.status();
        view_model.spout_replaced_frames = spout.controller.replaced_frames();
    }
    let status = runtime.status();
    let metrics = runtime.metrics();
    let default_source = NdiOutputConfig::default().source_name;
    let ndi = &mut view_model.ndi_output;
    ndi.available = vtuber_ndi::is_sdk_feature_enabled();
    ndi.runtime_installed = vtuber_ndi::is_ndi_runtime_installed();
    ndi.source_name = Some(default_source);
    ndi.connections = None;
    ndi.error_code = None;
    ndi.error_message = None;
    ndi.state = match status {
        NdiOutputStatus::Off => NdiOutputUiState::Off,
        NdiOutputStatus::Starting => NdiOutputUiState::Starting,
        NdiOutputStatus::Live {
            connections,
            source_name,
        } => {
            ndi.source_name = Some(source_name);
            ndi.connections = Some(connections);
            NdiOutputUiState::Live
        }
        NdiOutputStatus::Error { code, message } => {
            ndi.error_code = Some(code.as_str().to_owned());
            ndi.error_message = Some(message);
            NdiOutputUiState::Error
        }
    };
    ndi.dropped_frames = metrics.dropped_frames;
    ndi.replaced_frames = metrics.replaced_frames;
}

/// Coordinates UI intent, avatar readiness, readback activation, and sender
/// submission without coupling tracking/camera lifecycle to NDI output.
pub fn ndi_output_bridge_system(
    mut runtime: ResMut<NdiOutputRuntime>,
    mut intent: ResMut<NdiOutputIntent>,
    mut spout: Option<ResMut<SpoutOutputRuntime>>,
    orchestrator: Res<Orchestrator>,
    lifecycle: Option<Res<vtuber_avatar::AvatarLifecycle>>,
    mut output_state: Option<ResMut<AvatarOutputState>>,
    mut frame_slot: Option<ResMut<AvatarOutputFrameSlot>>,
) {
    let (Some(lifecycle), Some(output_state), Some(frame_slot)) = (
        lifecycle,
        output_state.as_deref_mut(),
        frame_slot.as_deref_mut(),
    ) else {
        return;
    };
    // Preserve user intent while native teardown completes off the UI thread.
    let suspended = runtime.sync_power(vtuber_platform::power_state());
    let ready = lifecycle.state() == vtuber_avatar::AvatarLifecycleState::Ready;
    let has_model = orchestrator.has_imported_model();
    let spout_active = spout
        .as_deref_mut()
        .is_some_and(|spout| spout.update(&mut intent.spout_requested, has_model, ready));
    // Fan out one Bevy readback. Only the NDI worker needs straight alpha.
    let frame = frame_slot.take_latest();
    if spout_active && let (Some(spout), Some(frame)) = (spout.as_deref(), frame.as_ref()) {
        spout.controller.submit(frame.clone());
    }
    let status = runtime.status();

    // An explicit unload leaves no avatar to publish and therefore performs
    // the initial policy's automatic sender stop. A replacement keeps the
    // sender but deactivates readback until the new generation is ready.
    if !has_model {
        intent.request_stop();
        output_state.set_active(spout_active);
        runtime.stop();
        return;
    }

    if !intent.is_requested() {
        output_state.set_active(spout_active);
        if matches!(
            status,
            NdiOutputStatus::Starting | NdiOutputStatus::Live { .. }
        ) {
            runtime.stop();
        }
        return;
    }

    if suspended {
        output_state.set_active(spout_active);
        return;
    }

    if !ready {
        // Keep a live session across VRM replacement, but never forward a
        // frame from the old generation while the replacement is loading.
        output_state.set_active(spout_active);
        if matches!(status, NdiOutputStatus::Off) {
            intent.request_stop();
        }
        return;
    }

    if matches!(status, NdiOutputStatus::Off | NdiOutputStatus::Error { .. })
        && runtime.attempted_generation != Some(intent.generation())
        && runtime
            .start_for_generation(intent.generation(), NdiOutputConfig::default())
            .is_err()
    {
        // Keep the backend's typed error visible for the Live section but
        // prevent an automatic retry loop on every Bevy frame.
        intent.request_stop();
    }

    match runtime.status() {
        NdiOutputStatus::Live { .. } => {
            output_state.activate();
            if let Some(frame) = frame {
                runtime.submit_frame(frame);
            }
        }
        NdiOutputStatus::Starting => output_state.set_active(spout_active),
        NdiOutputStatus::Error { .. } => {
            output_state.set_active(spout_active);
            intent.request_stop();
        }
        NdiOutputStatus::Off => output_state.set_active(spout_active),
    }
}

/// Stops NDI before the app's other worker shutdown paths complete.
pub fn shutdown_ndi_output(
    mut runtime: Option<ResMut<NdiOutputRuntime>>,
    mut output_state: Option<ResMut<AvatarOutputState>>,
) {
    if let Some(runtime) = runtime.as_deref_mut() {
        runtime.stop();
    }
    if let Some(output_state) = output_state.as_deref_mut() {
        output_state.deactivate();
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )] // tests may panic (AGENTS.md)
    use super::*;

    #[cfg(windows)]
    mod spout_render;

    fn finish_stop(runtime: &mut NdiOutputRuntime) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while runtime.controller.is_stopping() {
            runtime.controller.poll().unwrap();
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
    }

    #[test]
    fn missed_sleep_cycle_restarts_sender_without_losing_intent() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut runtime = NdiOutputRuntime::from_controller(
            NdiOutputController::with_scripted_backend(backend.clone()),
        );
        let mut intent = NdiOutputIntent::default();
        intent.request_start();
        runtime
            .start_for_generation(intent.generation(), NdiOutputConfig::default())
            .unwrap();
        backend.wait_until_ready().expect("NDI startup");
        let awake = vtuber_platform::PowerState {
            sleeping: false,
            generation: runtime.power.generation + 1,
        };
        assert!(runtime.sync_power(awake));
        assert!(intent.is_requested());
        assert_eq!(runtime.attempted_generation, None);
        finish_stop(&mut runtime);
        assert_eq!(backend.live_senders(), 0);
        assert!(!runtime.sync_power(awake));
        runtime
            .start_for_generation(intent.generation(), NdiOutputConfig::default())
            .unwrap();
        runtime.stop();
        finish_stop(&mut runtime);
    }

    #[test]
    fn explicit_stop_while_asleep_does_not_restart_on_wake() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        let sleeping = vtuber_platform::PowerState {
            sleeping: true,
            generation: 1,
        };
        app.world_mut()
            .resource_mut::<NdiOutputRuntime>()
            .sync_power(sleeping);
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_stop();
        finish_stop(&mut app.world_mut().resource_mut::<NdiOutputRuntime>());
        app.update();
        assert!(!app.world().resource::<NdiOutputIntent>().is_requested());
        assert_eq!(backend.live_senders(), 0);
    }

    #[test]
    fn intent_start_is_idempotent_and_stop_clears_request() {
        let mut intent = NdiOutputIntent::default();
        intent.request_start();
        let generation = intent.generation();
        intent.request_start();
        assert_eq!(intent.generation(), generation);
        assert!(intent.is_requested());
        intent.request_stop();
        assert!(!intent.is_requested());
    }

    #[test]
    fn default_view_model_is_off_and_small() {
        let vm = crate::ui_model::NdiOutputViewModel::default();
        assert_eq!(vm.state, NdiOutputUiState::Off);
        assert!(vm.source_name.is_none());
        assert_eq!(vm.dropped_frames, 0);
    }

    #[cfg(not(feature = "ndi-output"))]
    #[test]
    fn feature_disabled_backend_is_not_available() {
        assert!(!vtuber_ndi::is_sdk_feature_enabled());
    }

    #[test]
    fn backend_error_code_is_not_published_as_app_lifecycle_failure() {
        assert_eq!(
            vtuber_ndi::NdiErrorCode::FeatureDisabled.as_str(),
            "NDI_FEATURE_DISABLED"
        );
    }

    fn stub_imported_model() -> crate::import::ImportedModel {
        crate::import::ImportedModel {
            id: "abc123".into(),
            name: "Test Model".into(),
            asset_path: std::path::PathBuf::new(),
            meta_path: std::path::PathBuf::new(),
            summary: crate::import::VrmInspectionSummary::default(),
            original_path: std::path::PathBuf::new(),
            size: 0,
        }
    }

    fn ready_lifecycle(app: &mut App) {
        let root = app.world_mut().spawn_empty().id();
        let mut lifecycle = vtuber_avatar::AvatarLifecycle::default();
        lifecycle
            .request_load(root)
            .expect("load from empty is valid");
        lifecycle.start_binding(root);
        lifecycle.finish_ready();
        app.insert_resource(lifecycle);
    }

    fn ndi_app(backend: vtuber_ndi::NdiScriptedBackend) -> App {
        let mut app = App::new();
        let mut orchestrator = Orchestrator::default();
        orchestrator.set_imported_model_for_tests(Some(stub_imported_model()));
        app.insert_resource(orchestrator)
            .insert_resource(NdiOutputIntent::default())
            .insert_resource(NdiOutputRuntime::from_controller(
                NdiOutputController::with_scripted_backend(backend),
            ))
            .insert_resource(UiViewModel::default())
            .init_resource::<AvatarOutputState>()
            .init_resource::<AvatarOutputFrameSlot>()
            .add_systems(
                Update,
                (ndi_output_bridge_system, sync_ndi_output_view_model_system).chain(),
            );
        ready_lifecycle(&mut app);
        app
    }

    fn profile_frame(seq: u64) -> vtuber_core::VideoOutputFrame {
        let profile = vtuber_core::VideoOutputProfile::DEFAULT;
        let mut data = vec![0_u8; profile.packed_stride_bytes() * profile.height as usize];
        data[..4].copy_from_slice(&[1, 2, 3, 255]);
        vtuber_core::VideoOutputFrame::new_bgra8(
            profile.width,
            profile.height,
            vtuber_core::FrameSeq(seq),
            vtuber_core::MonoTimeNs(seq),
            data,
        )
        .expect("profile-sized opaque frame is valid")
    }

    #[test]
    fn start_success_activates_readback_and_marks_sender_live() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        app.update();
        assert!(matches!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Live { .. }
        ));
        assert!(app.world().resource::<AvatarOutputState>().is_active());
        assert_eq!(
            app.world().resource::<UiViewModel>().ndi_output.state,
            NdiOutputUiState::Live
        );
        assert_eq!(
            app.world()
                .resource::<UiViewModel>()
                .ndi_output
                .source_name
                .as_deref(),
            Some("RusTuberV")
        );
    }

    #[test]
    fn start_failure_does_not_leave_readback_active() {
        let backend = vtuber_ndi::NdiScriptedBackend::fail_initialize(
            vtuber_ndi::NdiErrorCode::RuntimeInitFailed,
        );
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        app.update();
        assert!(matches!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Error { .. }
        ));
        assert!(!app.world().resource::<AvatarOutputState>().is_active());
        assert!(!app.world().resource::<NdiOutputIntent>().is_requested());
        assert_eq!(
            app.world().resource::<UiViewModel>().lifecycle,
            crate::ui_model::AppLifecycle::Idle
        );
        assert_eq!(
            app.world().resource::<UiViewModel>().ndi_output.state,
            NdiOutputUiState::Error
        );
        assert_eq!(
            app.world()
                .resource::<UiViewModel>()
                .ndi_output
                .error_code
                .as_deref(),
            Some("NDI_RUNTIME_INIT_FAILED")
        );
    }

    #[test]
    fn stop_deactivates_readback_and_duplicate_stop_is_safe() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        app.update();
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_stop();
        app.update();
        assert_eq!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Off
        );
        assert!(!app.world().resource::<AvatarOutputState>().is_active());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_stop();
        app.update();
        assert_eq!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Off
        );
    }

    #[test]
    fn tracking_pipeline_stop_and_lost_do_not_stop_ndi() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        app.update();
        app.world_mut()
            .resource_mut::<Orchestrator>()
            .set_pipeline_state(crate::orchestrator::PipelineState::Stopping);
        app.world_mut().resource_mut::<UiViewModel>().tracking.state =
            crate::ui_model::TrackingState::Lost;
        app.update();
        assert!(matches!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Live { .. }
        ));
        assert!(app.world().resource::<NdiOutputIntent>().is_requested());
        assert!(app.world().resource::<AvatarOutputState>().is_active());
    }

    #[test]
    fn avatar_unload_stops_ndi_automatically() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        app.update();
        app.world_mut()
            .resource_mut::<Orchestrator>()
            .set_imported_model_for_tests(None);
        app.update();
        assert_eq!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Off
        );
        assert!(!app.world().resource::<AvatarOutputState>().is_active());
        assert!(!app.world().resource::<NdiOutputIntent>().is_requested());
    }

    #[test]
    fn replacement_keeps_the_sender_and_drops_old_generation_frames() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        app.update();
        app.world_mut()
            .resource_mut::<AvatarOutputFrameSlot>()
            .publish(profile_frame(1));
        let next = app.world_mut().spawn_empty().id();
        app.world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>()
            .request_replace(next)
            .expect("ready avatar can be replaced");
        app.update();
        assert!(matches!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Live { .. }
        ));
        assert!(!app.world().resource::<AvatarOutputState>().is_active());
        assert!(
            app.world()
                .resource::<AvatarOutputFrameSlot>()
                .latest()
                .is_none()
        );
        assert_eq!(backend.sent_frames(), 0);

        app.world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>()
            .finish_unload();
        app.world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>()
            .start_binding(next);
        app.world_mut()
            .resource_mut::<vtuber_avatar::AvatarLifecycle>()
            .finish_ready();
        app.world_mut()
            .resource_mut::<AvatarOutputFrameSlot>()
            .publish(profile_frame(2));
        app.update();
        assert!(app.world().resource::<AvatarOutputState>().is_active());
        let started = std::time::Instant::now();
        while backend.sent_frames() == 0 && started.elapsed() < std::time::Duration::from_secs(1) {
            std::thread::yield_now();
        }
        assert!(backend.sent_frames() >= 1);
        assert!(
            app.world()
                .resource::<AvatarOutputFrameSlot>()
                .latest()
                .is_none()
        );
    }

    #[test]
    fn shutdown_cleans_up_the_backend() {
        let backend = vtuber_ndi::NdiScriptedBackend::successful();
        let mut app = ndi_app(backend.clone());
        app.world_mut()
            .resource_mut::<NdiOutputIntent>()
            .request_start();
        app.update();
        backend.wait_until_ready().expect("NDI startup");
        app.update();
        app.world_mut().resource_mut::<NdiOutputRuntime>().stop();
        app.world_mut()
            .resource_mut::<AvatarOutputState>()
            .deactivate();
        assert_eq!(
            app.world().resource::<NdiOutputRuntime>().status(),
            NdiOutputStatus::Off
        );
        assert!(!app.world().resource::<AvatarOutputState>().is_active());
        finish_stop(&mut app.world_mut().resource_mut::<NdiOutputRuntime>());
        assert_eq!(backend.live_senders(), 0);
    }

    #[test]
    fn view_model_does_not_copy_video_frame_payloads() {
        let vm = crate::ui_model::NdiOutputViewModel {
            source_name: Some("RusTuberV".into()),
            connections: Some(2),
            dropped_frames: 7,
            replaced_frames: 3,
            ..Default::default()
        };
        assert!(
            std::mem::size_of_val(&vm) < 512,
            "NDI UI snapshot must stay a small status struct"
        );
        let encoded = format!("{vm:?}");
        assert!(!encoded.contains("data:"));
        assert!(!encoded.contains("VideoOutputFrame"));
    }
}
