//! Retained studio lifecycle, privacy and image bridges.
use super::{
    fonts::UiFonts,
    privacy::{CameraPreviewConsent, CameraPreviewEvent, next_camera_preview_consent},
    widgets::*,
};
use crate::{
    actions::{ActionQueue, UiAction},
    preview::PreviewState,
    settings::AppSettings,
    ui_model::{Pane, UiViewModel},
};
use bevy::camera::visibility::RenderLayers;
use bevy::prelude::*;
use bevy::window::{FileDragAndDrop, PrimaryWindow};
use std::collections::BTreeSet;
use vtuber_avatar::{
    AvatarOutputCamera, AvatarOutputState, AvatarOutputTarget, AvatarViewportCamera,
    CameraInputSet, CameraPointerInputGate,
};

/// Session state; consent is never written to settings.
#[derive(Resource, Debug, Clone)]
pub struct UiState {
    pub(crate) controls_open: bool,
    pub(crate) avatar_only_progress: f32,
    pub(crate) camera_consent: CameraPreviewConsent,
    last_pane: Option<Pane>,
    pub(crate) import_requested: bool,
    pub(crate) looking_glass_selection: Option<crate::looking_glass::OutputPreferences>,
    pub(crate) dropdown: Option<String>,
    pub(crate) disclosures: BTreeSet<String>,
}
impl Default for UiState {
    fn default() -> Self {
        Self {
            controls_open: true,
            avatar_only_progress: 0.,
            camera_consent: CameraPreviewConsent::Hidden,
            last_pane: None,
            import_requested: false,
            looking_glass_selection: None,
            dropdown: None,
            disclosures: BTreeSet::new(),
        }
    }
}
impl UiState {
    /// Enqueue a command and revoke camera consent for navigation or source replacement.
    pub fn emit(&mut self, actions: &mut ActionQueue, action: UiAction) {
        if matches!(
            action,
            UiAction::SwitchPane(_)
                | UiAction::SelectCamera { .. }
                | UiAction::UnloadAvatar
                | UiAction::RequestAvatarImportReview { .. }
        ) {
            self.preview_event(CameraPreviewEvent::Hide);
            self.dropdown = None;
        }
        actions.emit(action);
    }
    pub(crate) fn preview_event(&mut self, event: CameraPreviewEvent) {
        self.camera_consent = next_camera_preview_consent(self.camera_consent, event);
    }
    pub(crate) fn set_controls_open(&mut self, open: bool) {
        self.controls_open = open;
        self.dropdown = None;
        self.preview_event(CameraPreviewEvent::Hide);
    }
    fn sync_pane(&mut self, pane: Pane) {
        if self.last_pane != Some(pane) {
            self.preview_event(CameraPreviewEvent::Hide);
            self.dropdown = None;
            self.last_pane = Some(pane);
        }
    }
}
/// Installs standard Bevy UI without adding UI to any external output camera.
pub struct UiShellPlugin;
impl Plugin for UiShellPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(bevy::input_focus::tab_navigation::TabNavigationPlugin)
            // Only the main viewport reveals the AppKit backdrop. The preview tile
            // stays opaque and the separate video output keeps its zero alpha.
            .insert_resource(ClearColor(if cfg!(target_os = "macos") {
                super::studio::AVATAR_BACKGROUND.with_alpha(0.65)
            } else {
                super::studio::AVATAR_BACKGROUND
            }))
            .init_resource::<super::landmarks::LandmarkImage>()
            .init_resource::<UiState>()
            .init_resource::<RetainedView>()
            .init_resource::<CameraPointerInputGate>()
            .init_resource::<super::file_dialog::FileDialogState>()
            .init_resource::<super::input::InputOwnership>()
            .add_systems(Startup, super::fonts::load_fonts)
            .add_observer(super::input::activate)
            .add_observer(super::input::slider_changed)
            .add_observer(super::input::toggle_changed)
            .add_observer(super::input::tab_changed)
            .add_observer(super::input::close_modal)
            .add_systems(
                Update,
                (
                    super::input::keyboard_input,
                    super::input::avatar_monitor_input,
                    session_update,
                    render_view,
                    super::widgets::sync_button_labels,
                )
                    .chain()
                    .after(crate::orchestrator::process_ui_actions_system),
            )
            .add_systems(
                Update,
                crate::capture_runtime::update_preview_texture_system
                    .after(session_update)
                    .after(crate::capture_runtime::read_latest_frame),
            )
            .add_systems(
                PostUpdate,
                (
                    sync_images,
                    super::landmarks::sync_landmarks,
                    transition,
                    super::widgets::sync_slider_thumbs,
                    super::widgets::sync_widget_style,
                    super::widgets::sync_focus_style,
                    super::input::pointer_gate,
                )
                    .chain()
                    .before(CameraInputSet),
            )
            .add_systems(
                PostUpdate,
                super::widgets::position_dropdown.after(bevy::ui::UiSystems::Layout),
            );
    }
}
fn session_update(
    mut state: ResMut<UiState>,
    vm: Res<UiViewModel>,
    mut actions: ResMut<ActionQueue>,
    mut dialog: ResMut<super::file_dialog::FileDialogState>,
    settings: Res<AppSettings>,
    mut preview: ResMut<PreviewState>,
    mut drops: MessageReader<FileDragAndDrop>,
) {
    super::file_dialog::poll_file_dialog(&mut actions, &mut dialog, &mut state);
    state.sync_pane(vm.pane);
    if vm.pane == Pane::LookingGlassOutput
        && !vm.looking_glass.discovered
        && !vm.looking_glass.loading
    {
        actions.emit(UiAction::RefreshLookingGlass);
    }
    if std::mem::take(&mut state.import_requested) {
        state.preview_event(CameraPreviewEvent::Hide);
        dialog.start(settings.language());
    }
    super::file_dialog::handle_dropped_files(
        &mut actions,
        drops.read().filter_map(|event| match event {
            FileDragAndDrop::DroppedFile { path_buf, .. } => Some(path_buf.clone()),
            _ => None,
        }),
        &mut state,
    );
    let visible = state.controls_open
        && vm.pane == Pane::PoseCamera
        && state.camera_consent == CameraPreviewConsent::Visible;
    if preview.visible != visible {
        preview.visible = visible;
    }
}
struct ViewCache {
    vm: UiViewModel,
    state: UiState,
    language: crate::settings::UiLanguage,
    size: Vec2,
    dialog: bool,
    error: Option<crate::error_presenter::ErrorPresentation>,
    at: f64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Bevy systems declare their independent resources"
)]
fn render_view(
    mut commands: Commands,
    vm: Res<UiViewModel>,
    state: Res<UiState>,
    settings: Res<AppSettings>,
    diagnostics: Res<crate::diagnostics::DiagnosticsSnapshot>,
    errors: Res<crate::error_presenter::ErrorPresenter>,
    dialog: Res<super::file_dialog::FileDialogState>,
    fonts: Option<Res<UiFonts>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cameras: Query<Entity, (With<AvatarViewportCamera>, Without<AvatarOutputCamera>)>,
    mut retained: ResMut<RetainedView>,
    time: Res<Time>,
    mut last: Local<Option<ViewCache>>,
) {
    let (Ok(camera), Ok(window), Some(fonts)) = (cameras.single(), windows.single(), fonts) else {
        return;
    };
    let language = settings.language();
    let size = Vec2::new(window.width(), window.height());
    let unchanged = last.as_ref().is_some_and(|old| {
        super::studio::same_view(&old.vm, &vm)
            && old.state.camera_consent == state.camera_consent
            && old.state.dropdown == state.dropdown
            && old.state.disclosures == state.disclosures
            && old.state.looking_glass_selection == state.looking_glass_selection
            && old.language == language
            && old.size == size
            && old.dialog == dialog.is_active()
            && old.error.as_ref() == errors.current()
    });
    let diagnostic_due = vm.pane == Pane::Diagnostics
        && last
            .as_ref()
            .is_none_or(|old| time.elapsed_secs_f64() - old.at >= 0.25);
    if unchanged && !diagnostic_due {
        return;
    }
    let view = super::studio::view(
        &vm,
        &state,
        settings.language(),
        window.width(),
        window.height(),
        dialog.is_active(),
        &diagnostics,
        errors.current(),
    );
    retained.apply(&mut commands, view, camera, &fonts, settings.language());
    *last = Some(ViewCache {
        vm: vm.clone(),
        state: state.clone(),
        language,
        size,
        dialog: dialog.is_active(),
        error: errors.current().cloned(),
        at: time.elapsed_secs_f64(),
    });
}
fn sync_images(
    mut images: Query<(
        &mut ImageNode,
        &mut Visibility,
        Option<&AvatarMonitor>,
        Option<&CameraMonitor>,
    )>,
    target: Option<Res<AvatarOutputTarget>>,
    preview: Res<PreviewState>,
    vm: Res<UiViewModel>,
) {
    for (mut image, mut visibility, avatar, camera) in &mut images {
        let handle = if avatar.is_some() {
            target
                .as_ref()
                .filter(|_| vm.avatar.is_ready)
                .map(|target| target.image().clone())
        } else if camera.is_some() {
            preview
                .visible
                .then(|| preview.image_handle.clone())
                .flatten()
        } else {
            continue;
        };
        let visible = handle.is_some();
        if let Some(handle) = handle {
            if image.image != handle {
                image.image = handle;
            }
            if camera.is_some() && image.flip_x != preview.mirrored {
                image.flip_x = preview.mirrored;
            }
        }
        let next = if visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *visibility != next {
            *visibility = next;
        }
    }
}
fn transition(
    time: Res<Time>,
    mut state: ResMut<UiState>,
    mut workspace: Query<
        (&mut UiTransform, &mut Visibility, &ComputedNode),
        (With<Workspace>, Without<SettingsControl>),
    >,
    mut settings: Query<(&mut UiTransform, &mut Visibility), With<SettingsControl>>,
    mut viewport: Query<(&mut RenderLayers, &mut Msaa), With<AvatarViewportCamera>>,
    mut output: Option<ResMut<AvatarOutputState>>,
    vm: Res<UiViewModel>,
) {
    let target = if state.controls_open { 0. } else { 1. };
    let delta = time.delta_secs() / 0.36;
    let progress = if target > state.avatar_only_progress {
        (state.avatar_only_progress + delta).min(target)
    } else {
        (state.avatar_only_progress - delta).max(target)
    };
    if progress != state.avatar_only_progress {
        state.avatar_only_progress = progress;
    }
    // The opaque workspace covers the window only at rest. Its live preview
    // comes from the separate output camera, which keeps its full quality.
    let covered = progress == 0. && !workspace.is_empty();
    for (mut layers, mut msaa) in &mut viewport {
        if covered {
            layers.set_if_neq(RenderLayers::none());
            msaa.set_if_neq(Msaa::Off);
        } else {
            layers.set_if_neq(AvatarViewportCamera::render_layers());
            msaa.set_if_neq(Msaa::default());
        }
    }
    let eased = progress * progress;
    for (mut transform, mut visibility, node) in &mut workspace {
        let logical = node.size() * node.inverse_scale_factor;
        let translation = Val2::px(
            (logical.x * 0.5 - 36.) * eased,
            (-logical.y * 0.5 + 36.) * eased,
        );
        if transform.translation != translation {
            transform.translation = translation;
        }
        let scale = Vec2::splat((1. - eased).max(0.001));
        if transform.scale != scale {
            transform.scale = scale;
        }
        let next = if progress >= 1. {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
        if *visibility != next {
            *visibility = next;
        }
    }
    for (mut transform, mut visibility) in &mut settings {
        let next = if progress > 0. {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *visibility != next {
            *visibility = next;
        }
        let scale = Vec2::splat(0.75 + 0.25 * eased);
        if transform.scale != scale {
            transform.scale = scale;
        }
    }
    if let Some(output) = output.as_deref_mut() {
        output.set_preview_visible(vm.avatar.is_ready && (state.controls_open || progress < 1.));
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

    #[test]
    fn only_a_fully_covered_viewport_skips_scene_rendering() {
        let mut app = App::new();
        app.init_resource::<Time>()
            .init_resource::<UiState>()
            .init_resource::<UiViewModel>()
            .init_resource::<AvatarOutputState>()
            .add_systems(Update, transition);
        app.world_mut()
            .resource_mut::<UiViewModel>()
            .avatar
            .is_ready = true;
        let scene = AvatarViewportCamera::render_layers();
        let window = app
            .world_mut()
            .spawn((
                AvatarViewportCamera::from_default_transform(Transform::default()),
                scene.clone(),
                Msaa::default(),
            ))
            .id();
        let avatar = RenderLayers::layer(vtuber_avatar::AVATAR_RENDER_LAYER);
        let preview = app
            .world_mut()
            .spawn((AvatarOutputCamera, avatar.clone(), Msaa::default()))
            .id();

        app.update();
        assert_eq!(app.world().get::<RenderLayers>(window), Some(&scene));
        app.world_mut().spawn((Workspace, Node::default()));
        app.update();
        assert_eq!(
            app.world().get::<RenderLayers>(window),
            Some(&RenderLayers::none())
        );
        assert_eq!(app.world().get::<Msaa>(window), Some(&Msaa::Off));
        assert!(app.world().resource::<AvatarOutputState>().is_rendering());
        assert_eq!(app.world().get::<RenderLayers>(preview), Some(&avatar));
        assert_eq!(app.world().get::<Msaa>(preview), Some(&Msaa::default()));

        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(100));
        app.world_mut()
            .resource_mut::<UiState>()
            .set_controls_open(false);
        app.update();
        assert_eq!(app.world().get::<RenderLayers>(window), Some(&scene));
        assert_eq!(app.world().get::<Msaa>(window), Some(&Msaa::default()));
        assert!(app.world().resource::<AvatarOutputState>().is_rendering());
        for _ in 0..3 {
            app.update();
        }
        assert!(!app.world().resource::<AvatarOutputState>().is_rendering());
        assert_eq!(app.world().get::<RenderLayers>(window), Some(&scene));
        app.world_mut()
            .resource_mut::<UiState>()
            .set_controls_open(true);
        app.update();
        assert_eq!(app.world().get::<RenderLayers>(window), Some(&scene));
        for _ in 0..3 {
            app.update();
        }
        assert_eq!(
            app.world().get::<RenderLayers>(window),
            Some(&RenderLayers::none())
        );
    }

    #[test]
    fn ui_state_emit_and_take() {
        let mut actions = ActionQueue::default();
        let mut state = UiState::default();
        assert!(actions.pending_actions.is_empty());
        state.emit(&mut actions, UiAction::RefreshCameras);
        state.emit(&mut actions, UiAction::SelectCamera { index: 0 });
        assert_eq!(
            actions.take_actions(),
            vec![
                UiAction::RefreshCameras,
                UiAction::SelectCamera { index: 0 }
            ]
        );
        assert!(actions.pending_actions.is_empty());
    }

    #[test]
    #[ignore = "generated Quint ITF traces"]
    fn quint_preview_consent() {
        crate::quint_replay::traces("preview_consent", |states| {
            let mut app = App::new();
            app.init_resource::<UiState>()
                .init_resource::<ActionQueue>()
                .init_resource::<AppSettings>()
                .init_resource::<PreviewState>()
                .init_resource::<super::super::file_dialog::FileDialogState>()
                .insert_resource(UiViewModel {
                    pane: Pane::PoseCamera,
                    ..default()
                })
                .add_message::<FileDragAndDrop>()
                .add_systems(Update, session_update);
            for row in states {
                app.world_mut()
                    .resource_scope(|world, mut state: Mut<UiState>| {
                        let mut actions = world.resource_mut::<ActionQueue>();
                        match row["event"].as_str().unwrap() {
                            "init" => {}
                            "request" => state.preview_event(CameraPreviewEvent::Request),
                            "confirm" => state.preview_event(CameraPreviewEvent::Confirm),
                            "hide" => state.preview_event(CameraPreviewEvent::Hide),
                            "camera" => world.resource_mut::<UiViewModel>().pane = Pane::PoseCamera,
                            "other" => world.resource_mut::<UiViewModel>().pane = Pane::VrmCamera,
                            "open" => state.set_controls_open(true),
                            "close" => state.set_controls_open(false),
                            "navigate" => {
                                state.emit(&mut actions, UiAction::SwitchPane(Pane::VrmCamera))
                            }
                            "select" => {
                                state.emit(&mut actions, UiAction::SelectCamera { index: 1 })
                            }
                            "unload" => state.emit(&mut actions, UiAction::UnloadAvatar),
                            "import" => state.emit(
                                &mut actions,
                                UiAction::RequestAvatarImportReview {
                                    path: "A.vrm".into(),
                                },
                            ),
                            other => panic!("{other}"),
                        }
                    });
                app.update();
                let state = app.world().resource::<UiState>();
                assert_eq!(state.controls_open, row["controls"]);
                assert_eq!(
                    state.last_pane == Some(Pane::PoseCamera),
                    row["pane"] == "camera"
                );
                assert_eq!(format!("{:?}", state.camera_consent), row["phase"]);
                assert_eq!(
                    app.world().resource::<PreviewState>().visible,
                    row["phase"] == "Visible"
                );
            }
        });
    }

    #[test]
    fn navigation_is_deduplicated_and_always_revokes_camera_consent() {
        let mut actions = ActionQueue::default();
        let mut state = UiState {
            camera_consent: CameraPreviewConsent::Visible,
            ..Default::default()
        };
        state.emit(&mut actions, UiAction::SwitchPane(Pane::PoseCamera));
        state.emit(&mut actions, UiAction::SwitchPane(Pane::PoseCamera));
        assert_eq!(actions.pending_actions.len(), 1);
        assert_eq!(state.camera_consent, CameraPreviewConsent::Hidden);
        actions.take_actions();
        state.emit(&mut actions, UiAction::SwitchPane(Pane::PoseCamera));
        assert_eq!(actions.pending_actions.len(), 1);
    }

    #[test]
    fn closing_and_reopening_controls_never_reveals_the_camera() {
        let mut state = UiState::default();
        assert!(state.controls_open);
        state.camera_consent = CameraPreviewConsent::Visible;
        state.set_controls_open(false);
        state.set_controls_open(true);
        assert_eq!(state.camera_consent, CameraPreviewConsent::Hidden);
    }

    #[test]
    fn camera_change_and_unload_revoke_preview() {
        let mut actions = ActionQueue::default();
        for action in [UiAction::SelectCamera { index: 1 }, UiAction::UnloadAvatar] {
            let mut state = UiState {
                camera_consent: CameraPreviewConsent::Visible,
                ..Default::default()
            };
            state.emit(&mut actions, action);
            assert_eq!(state.camera_consent, CameraPreviewConsent::Hidden);
        }
    }

    #[test]
    fn same_page_rerender_preserves_consent_but_external_navigation_does_not() {
        let mut state = UiState::default();
        state.sync_pane(Pane::PoseCamera);
        state.camera_consent = CameraPreviewConsent::Visible;
        state.sync_pane(Pane::PoseCamera);
        assert_eq!(state.camera_consent, CameraPreviewConsent::Visible);
        state.sync_pane(Pane::VrmCamera);
        assert_eq!(state.camera_consent, CameraPreviewConsent::Hidden);
    }

    #[test]
    fn ui_state_emit_deduplicates_toggles_not_camera_refresh() {
        let mut actions = ActionQueue::default();
        let mut state = UiState::default();
        state.emit(&mut actions, UiAction::ToggleMirror);
        state.emit(&mut actions, UiAction::ToggleMirror);
        state.emit(&mut actions, UiAction::ToggleAvatarMotionMirror);
        state.emit(&mut actions, UiAction::ToggleAvatarMotionMirror);
        assert_eq!(actions.take_actions().len(), 2);
        state.emit(&mut actions, UiAction::RefreshCameras);
        state.emit(&mut actions, UiAction::RefreshCameras);
        assert_eq!(actions.take_actions().len(), 2);
    }
    #[test]
    #[ignore = "manual retained UI CPU benchmark; excludes renderer and inference"]
    fn benchmark_retained_ui() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Font>>()
            .init_resource::<UiState>()
            .init_resource::<UiViewModel>()
            .init_resource::<AppSettings>()
            .init_resource::<crate::diagnostics::DiagnosticsSnapshot>()
            .init_resource::<crate::error_presenter::ErrorPresenter>()
            .init_resource::<super::super::file_dialog::FileDialogState>()
            .init_resource::<RetainedView>()
            .add_systems(Startup, super::super::fonts::load_fonts)
            .add_systems(
                Update,
                (render_view, super::super::widgets::sync_button_labels).chain(),
            );
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        app.world_mut()
            .spawn(AvatarViewportCamera::from_default_transform(
                Transform::default(),
            ));
        for _ in 0..50 {
            app.update();
        }
        let count = app.world().entities().len();
        let started = std::time::Instant::now();
        for _ in 0..10_000 {
            app.update();
        }
        let micros = started.elapsed().as_secs_f64() * 1_000_000. / 10_000.;
        assert_eq!(count, app.world().entities().len());
        println!(
            "retained UI steady state: {micros:.3} us/update; {count} entities; 10000 updates; no renderer/inference"
        );
    }
}
