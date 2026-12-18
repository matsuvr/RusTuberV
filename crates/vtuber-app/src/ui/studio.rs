//! Studio views expressed as stable, retained Bevy nodes.
use super::{
    i18n::t,
    privacy::{CameraPreviewConsent, CameraPreviewEvent},
    shell::UiState,
    widgets::*,
};
use crate::ui_model::AvatarLifecycleState;
use crate::{
    actions::UiAction,
    diagnostics::DiagnosticsSnapshot,
    error_presenter::ErrorPresentation,
    settings::UiLanguage,
    ui_model::{Pane, UiViewModel},
};
use bevy::prelude::*;
const DESTINATIONS: [Pane; 7] = [
    Pane::VrmCamera,
    Pane::PoseCamera,
    Pane::ExpressionKeys,
    Pane::NdiOutput,
    Pane::LookingGlassOutput,
    Pane::Diagnostics,
    Pane::OssLicenses,
];
fn title(pane: Pane) -> &'static str {
    match pane {
        Pane::VrmCamera => "VRM & camera",
        Pane::PoseCamera => "Pose & camera",
        Pane::ExpressionKeys => "Expressions",
        Pane::NdiOutput => "Video output",
        Pane::LookingGlassOutput => "Looking Glass output",
        Pane::Diagnostics => "Diagnostics",
        Pane::OssLicenses => "OSS licenses",
    }
}

pub(super) fn same_view(a: &UiViewModel, b: &UiViewModel) -> bool {
    if a.pane != b.pane || a.avatar != b.avatar || a.avatar_import_review != b.avatar_import_review
    {
        return false;
    }
    match a.pane {
        Pane::VrmCamera => a.camera == b.camera && a.arm_tracking_enabled == b.arm_tracking_enabled,
        Pane::PoseCamera => {
            a.lifecycle == b.lifecycle
                && a.arm_tracking_enabled == b.arm_tracking_enabled
                && a.tracking.state == b.tracking.state
                && a.model_target == b.model_target
                && a.arm_pose == b.arm_pose
                && a.calibration == b.calibration
                && a.mirror_preview == b.mirror_preview
                && a.mirror_avatar_motion == b.mirror_avatar_motion
        }
        Pane::ExpressionKeys => a.expression == b.expression,
        Pane::NdiOutput => a.ndi_output == b.ndi_output && a.spout_status == b.spout_status,
        Pane::LookingGlassOutput => {
            let (a, b) = (&a.looking_glass, &b.looking_glass);
            a.preferences == b.preferences
                && a.running == b.running
                && a.loading == b.loading
                && a.discovered == b.discovered
                && a.error == b.error
                && a.devices.len() == b.devices.len()
                && a.devices.iter().zip(&b.devices).all(|(a, b)| {
                    a.id == b.id
                        && a.name == b.name
                        && a.screen == b.screen
                        && a.aspect == b.aspect
                        && a.format == b.format
                        && match (&a.quilt, &b.quilt) {
                            (None, None) => true,
                            (Some(a), Some(b)) => {
                                a.width == b.width
                                    && a.height == b.height
                                    && a.columns == b.columns
                                    && a.rows == b.rows
                            }
                            _ => false,
                        }
                })
        }
        Pane::Diagnostics | Pane::OssLicenses => true,
    }
}
#[expect(
    clippy::too_many_arguments,
    reason = "The view consumes independent immutable snapshots"
)]
pub(super) fn view(
    vm: &UiViewModel,
    state: &UiState,
    lang: UiLanguage,
    width: f32,
    height: f32,
    dialog: bool,
    diagnostics: &DiagnosticsSnapshot,
    error: Option<&ErrorPresentation>,
) -> View {
    let mut v = View::default();
    let sidebar =
        width >= SIDEBAR_WIDTH + MIN_SETTINGS_WIDTH + MIN_MONITOR_WIDTH + PANEL_PADDING * 2.;
    v.container(
        "workspace",
        "",
        Node {
            width: percent(100),
            height: px(height),
            flex_direction: if sidebar {
                FlexDirection::Row
            } else {
                FlexDirection::Column
            },
            ..default()
        },
        gray(247),
    );
    navigation(&mut v, vm.pane, state, lang, sidebar);
    v.container(
        "content",
        "workspace",
        Node {
            flex_grow: 1.,
            flex_basis: px(0),
            min_width: px(0),
            min_height: px(0),
            flex_direction: if sidebar {
                FlexDirection::RowReverse
            } else {
                FlexDirection::Column
            },
            ..default()
        },
        Color::NONE,
    );
    let monitor_width = (width - SIDEBAR_WIDTH - MIN_SETTINGS_WIDTH).clamp(
        MIN_MONITOR_WIDTH + PANEL_PADDING * 2.,
        MAX_MONITOR_WIDTH + PANEL_PADDING * 2.,
    );
    v.container(
        "monitor",
        "content",
        Node {
            width: if sidebar {
                px(monitor_width)
            } else {
                percent(100)
            },
            padding: UiRect {
                top: px(PANEL_PADDING + 3.),
                ..UiRect::all(px(PANEL_PADDING))
            },
            row_gap: px(6),
            flex_shrink: 0.,
            ..column()
        },
        gray(250),
    );
    v.ink(
        "monitor-title",
        "monitor",
        t(lang, "Avatar preview"),
        14.,
        Color::BLACK,
    );
    v.container(
        "avatar-image",
        "monitor",
        Node {
            width: if sidebar {
                percent(100)
            } else {
                px(MIN_MONITOR_WIDTH)
            },
            max_width: percent(100),
            display: if vm.avatar.is_ready {
                Display::Flex
            } else {
                Display::None
            },
            margin: UiRect::top(px(6)),
            aspect_ratio: Some(16. / 9.),
            border_radius: BorderRadius::all(px(8)),
            flex_shrink: 0.,
            ..default()
        },
        AVATAR_BACKGROUND,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.kind = Kind::Image(true);
    }
    if vm.avatar.is_ready {
        v.ink(
            "monitor-help",
            "monitor",
            t(
                lang,
                "Left-drag to orbit, right-drag to pan, and scroll to zoom.",
            ),
            12.,
            gray(85),
        );
        if let Some(spec) = v.specs.last_mut() {
            spec.node.margin = UiRect::top(px(7));
        }
        v.ink(
            "monitor-full-screen-help",
            "monitor",
            t(lang, "Click to show the avatar full screen"),
            12.,
            gray(85),
        );
    } else {
        v.text(
            "monitor-status",
            "monitor",
            avatar_label(vm.avatar.lifecycle, lang),
            14.,
        );
    }
    v.container(
        "settings-scroll",
        "content",
        Node {
            flex_grow: 1.,
            flex_basis: px(0),
            min_width: px(0),
            min_height: px(0),
            height: if sidebar { px(height) } else { Val::Auto },
            overflow: Overflow::scroll_y(),
            ..column()
        },
        gray(247),
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.scroll = true;
    }
    v.container(
        "page",
        "settings-scroll",
        Node {
            width: percent(100),
            padding: UiRect {
                top: px(PANEL_PADDING + 5.),
                ..UiRect::all(px(PANEL_PADDING))
            },
            flex_shrink: 0.,
            ..column()
        },
        Color::NONE,
    );
    v.ink(
        "page-title",
        "page",
        t(lang, title(vm.pane)),
        26.,
        Color::BLACK,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.node.margin = UiRect::bottom(px(5));
    }
    if let Some(error) = error {
        v.text("error", "page", &error.user_message, 14.);
        v.action(
            "dismiss-error",
            "page",
            t(lang, "Dismiss"),
            UiAction::DismissError,
            true,
        );
        v.action(
            "retry-error",
            "page",
            t(lang, "Retry load"),
            UiAction::RetryAfterError,
            true,
        );
    }
    match vm.pane {
        Pane::VrmCamera => camera(&mut v, vm, state, lang, dialog),
        Pane::PoseCamera => pose(&mut v, vm, state, lang),
        Pane::ExpressionKeys => expressions(&mut v, vm, state, lang),
        Pane::NdiOutput => output(&mut v, vm, state, lang),
        Pane::LookingGlassOutput => looking_glass(&mut v, vm, state, lang, dialog),
        Pane::Diagnostics => {
            v.section("tracking", t(lang, "Tracking"));
            v.text(
                "tracking-status",
                "tracking",
                format!(
                    "{} · {:.0}%",
                    tracking_label(vm.tracking.state, lang),
                    vm.tracking.confidence * 100.
                ),
                14.,
            );
            v.section("diagnostics", t(lang, "Detailed diagnostics"));
            disclosure(
                &mut v,
                state,
                "technical",
                "diagnostics",
                t(lang, "Open technical details"),
            );
            if state.disclosures.contains("technical") {
                v.text(
                    "diagnostic-values",
                    "diagnostics",
                    format!("{diagnostics:#?}"),
                    12.,
                );
            }
        }
        Pane::OssLicenses => licenses(&mut v, state, lang),
    }
    v.button(
        "controls",
        "",
        format!("{} (F1)", t(lang, "Settings")),
        UiCommand::Controls,
        true,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.color = Color::srgb_u8(0, 122, 255);
        spec.border = Color::srgba_u8(255, 255, 255, 50);
        spec.node = Node {
            position_type: PositionType::Absolute,
            top: px(16),
            right: px(16),
            width: px(40),
            height: px(40),
            border_radius: BorderRadius::MAX,
            border: UiRect::all(px(1)),
            ..default()
        };
    }
    if let Some(review) = &vm.avatar_import_review.review {
        review_modal(
            &mut v,
            review,
            vm.avatar_import_review.accepted,
            lang,
            height,
        );
    }
    v
}
pub(super) const AVATAR_BACKGROUND: Color = Color::srgb_u8(43, 44, 47);
const SIDEBAR_WIDTH: f32 = 200.;
const MIN_SETTINGS_WIDTH: f32 = 400.;
const MIN_MONITOR_WIDTH: f32 = 200.;
const MAX_MONITOR_WIDTH: f32 = 660.;
const PANEL_PADDING: f32 = 16.;

fn navigation(v: &mut View, pane: Pane, state: &UiState, lang: UiLanguage, sidebar: bool) {
    v.container(
        "navigation",
        "workspace",
        Node {
            width: if sidebar {
                px(SIDEBAR_WIDTH)
            } else {
                percent(100)
            },
            padding: UiRect::all(px(PANEL_PADDING)),
            border: if sidebar {
                UiRect::right(px(1))
            } else {
                UiRect::ZERO
            },
            flex_shrink: 0.,
            flex_direction: if sidebar {
                FlexDirection::Column
            } else {
                FlexDirection::Row
            },
            flex_wrap: if sidebar {
                FlexWrap::NoWrap
            } else {
                FlexWrap::Wrap
            },
            column_gap: px(8),
            row_gap: px(4),
            ..default()
        },
        gray(242),
    );
    if sidebar {
        v.container(
            "tabs",
            "navigation",
            Node {
                flex_grow: 1.,
                min_height: px(0),
                padding: UiRect::top(px(12)),
                overflow: Overflow::scroll_y(),
                ..column()
            },
            Color::NONE,
        );
        if let Some(spec) = v.specs.last_mut() {
            spec.kind = Kind::Tabs;
            spec.scroll = true;
        }
        for destination in DESTINATIONS {
            v.action(
                &format!("tab/{destination:?}"),
                "tabs",
                t(lang, title(destination)),
                UiAction::SwitchPane(destination),
                true,
            );
            if let Some(spec) = v.specs.last_mut() {
                spec.kind = Kind::Tab(destination);
                spec.node.width = percent(100);
                spec.node.min_height = px(30);
                spec.node.border = UiRect::ZERO;
                spec.node.justify_content = JustifyContent::Center;
                spec.color = if pane == destination {
                    SELECTION_FILL
                } else {
                    Color::NONE
                };
                if pane == destination {
                    spec.ink = SELECTION_TEXT;
                }
            }
        }
    } else {
        let key = "compact-navigation";
        v.dropdown(key, "navigation", t(lang, title(pane)), true);
        if state.dropdown.as_deref() == Some(key) {
            options(v, key);
            for destination in DESTINATIONS {
                v.action(
                    &format!("compact-option/{destination:?}"),
                    "compact-navigation/options",
                    t(lang, title(destination)),
                    UiAction::SwitchPane(destination),
                    true,
                );
            }
        }
    }
    v.container(
        "languages",
        "navigation",
        Node {
            flex_direction: if sidebar {
                FlexDirection::Column
            } else {
                FlexDirection::Row
            },
            flex_wrap: if sidebar {
                FlexWrap::NoWrap
            } else {
                FlexWrap::Wrap
            },
            flex_shrink: 0.,
            padding: if sidebar {
                UiRect {
                    top: px(11),
                    bottom: px(14),
                    ..UiRect::ZERO
                }
            } else {
                UiRect::ZERO
            },
            border: if sidebar {
                UiRect::top(px(1))
            } else {
                UiRect::ZERO
            },
            column_gap: px(4),
            row_gap: px(3),
            ..default()
        },
        Color::NONE,
    );
    if sidebar {
        v.ink(
            "language-title",
            "languages",
            t(lang, "Display language"),
            12.,
            gray(85),
        );
    }
    for (language, label) in [
        (UiLanguage::Ja, "日本語"),
        (UiLanguage::En, "ENGLISH"),
        (UiLanguage::Zh, "中文"),
        (UiLanguage::Ko, "한국어"),
    ] {
        v.action(
            &format!("language/{language:?}"),
            "languages",
            label,
            UiAction::SetLanguage(language),
            true,
        );
        if let Some(spec) = v.specs.last_mut() {
            spec.node.justify_content = JustifyContent::Center;
            if sidebar {
                spec.node.width = percent(100);
                spec.node.min_height = px(24);
            }
            spec.node.border = UiRect::ZERO;
            spec.color = if lang == language {
                SELECTION_FILL
            } else {
                Color::NONE
            };
            if lang == language {
                spec.ink = SELECTION_TEXT;
            }
        }
    }
    v.button(
        "privacy-policy",
        "navigation",
        t(lang, "Privacy policy"),
        UiCommand::Link("https://github.com/matsuvr/RusTuberV/blob/main/PRIVACY.md".into()),
        true,
    );
}

fn text(v: &mut View, key: &str, parent: &str, lang: UiLanguage, label: &str) {
    v.text(key, parent, t(lang, label), 14.);
}
fn action(
    v: &mut View,
    key: &str,
    parent: &str,
    lang: UiLanguage,
    label: &str,
    action: UiAction,
    enabled: bool,
) {
    v.action(key, parent, t(lang, label), action, enabled);
}
fn disclosure(v: &mut View, state: &UiState, key: &str, parent: &str, label: &str) {
    v.button(
        key,
        parent,
        format!(
            "{} {label}",
            if state.disclosures.contains(key) {
                "-"
            } else {
                "+"
            }
        ),
        UiCommand::Disclosure(key.into()),
        true,
    );
}
fn options(v: &mut View, key: &str) {
    v.container(
        "dropdown-barrier",
        "",
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            ..default()
        },
        Color::NONE,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.kind = Kind::Barrier;
    }
    v.container(
        &format!("{key}/options"),
        "dropdown-barrier",
        Node {
            position_type: PositionType::Absolute,
            top: percent(100),
            max_height: percent(60),
            padding: UiRect::all(px(6)),
            border: UiRect::all(px(1)),
            border_radius: BorderRadius::all(px(6)),
            overflow: Overflow::scroll_y(),
            ..column()
        },
        gray(248),
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.kind = Kind::Popup(key.into());
        spec.scroll = true;
    }
}
fn camera(v: &mut View, vm: &UiViewModel, state: &UiState, lang: UiLanguage, dialog: bool) {
    v.section("model", t(lang, "Model"));
    if let Some(model) = &vm.avatar.imported_model {
        v.ink("model-name", "model", &model.name, 14., Color::BLACK);
        v.text(
            "model-version",
            "model",
            match model.generation {
                crate::import::VrmGeneration::Vrm0 => "VRM 0.x",
                crate::import::VrmGeneration::Vrm1 => "VRM 1.0",
            },
            14.,
        );
    }
    v.text(
        "model-state",
        "model",
        avatar_label(vm.avatar.lifecycle, lang),
        14.,
    );
    v.button(
        "import",
        "model",
        t(lang, "Choose VRM…"),
        UiCommand::Import,
        !dialog,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.color = Color::srgb_u8(0, 155, 255);
        spec.ink = Color::WHITE;
        spec.node.min_height = px(30);
    }
    v.ink(
        "drop-help",
        "model",
        t(
            lang,
            "VRM 0.x / 1.0. You can also drop a file into this window.",
        ),
        12.,
        gray(85),
    );
    if vm.avatar.imported_model.is_some() {
        action(
            v,
            "unload",
            "model",
            lang,
            "Unload avatar",
            UiAction::UnloadAvatar,
            true,
        );
    }
    if vm.avatar.load_failed {
        action(
            v,
            "retry",
            "model",
            lang,
            "Retry load",
            UiAction::RetryAfterError,
            true,
        );
    }
    v.section("camera", t(lang, "Input camera"));
    let label = vm
        .camera
        .selected_index
        .and_then(|i| vm.camera.available_cameras.get(i))
        .map(|c| c.name.as_str())
        .unwrap_or(t(lang, "Select camera"));
    v.dropdown("camera-select", "camera", label, true);
    if let Some(spec) = v.specs.last_mut() {
        spec.node.width = percent(100);
        spec.node.max_width = px(360);
    }
    if state.dropdown.as_deref() == Some("camera-select") {
        options(v, "camera-select");
        for (index, camera) in vm.camera.available_cameras.iter().enumerate() {
            v.action(
                &format!("camera-option/{index}"),
                "camera-select/options",
                &camera.name,
                UiAction::SelectCamera { index },
                true,
            );
        }
    }
    action(
        v,
        "camera-refresh",
        "camera",
        lang,
        "Refresh cameras",
        UiAction::RefreshCameras,
        true,
    );
    if vm.camera.selected_index.is_some() {
        v.toggle(
            "arm-tracking",
            "camera",
            t(lang, "Hand tracking"),
            UiAction::SetArmTrackingEnabled {
                enabled: !vm.arm_tracking_enabled,
            },
            vm.arm_tracking_enabled,
        );
    }
    if vm.camera.available_cameras.is_empty() {
        text(
            v,
            "camera-empty",
            "camera",
            lang,
            "No camera found. Check the connection and OS camera permission.",
        );
    }
}
fn pose(v: &mut View, vm: &UiViewModel, state: &UiState, lang: UiLanguage) {
    v.section("neutral", t(lang, "Neutral pose"));
    text(
        v,
        "neutral-help",
        "neutral",
        lang,
        "Face the camera with a relaxed expression.",
    );
    if vm.calibration.is_calibrating {
        text(
            v,
            "calibrating",
            "neutral",
            lang,
            "The neutral pose will update when a face is detected. Face the camera.",
        );
        action(
            v,
            "cancel-calibration",
            "neutral",
            lang,
            "Cancel",
            UiAction::CancelCalibration,
            true,
        );
    } else if vm.calibration.is_complete {
        text(v, "calibrated", "neutral", lang, "Calibrated");
        action(
            v,
            "retry-calibration",
            "neutral",
            lang,
            "Redo",
            UiAction::RetryCalibration,
            true,
        );
    } else {
        action(
            v,
            "calibrate",
            "neutral",
            lang,
            "Begin calibration",
            UiAction::BeginCalibration,
            vm.can_calibrate(),
        );
        if let Some(spec) = v.specs.last_mut() {
            spec.node.min_height = px(30);
            if vm.can_calibrate() {
                spec.color = Color::srgb_u8(0, 155, 255);
                spec.ink = Color::WHITE;
            } else {
                spec.color = Color::srgb_u8(180, 198, 221);
                spec.ink = gray(175);
            }
        }
        if !vm.can_calibrate() {
            text(
                v,
                "calibrate-help",
                "neutral",
                lang,
                "Select a VRM and camera, then wait for the camera feed.",
            );
        }
    }
    if let Some(score) = vm.calibration.quality_score {
        v.text(
            "calibration-quality",
            "neutral",
            format!("{}: {:.0}%", t(lang, "Quality"), score * 100.),
            14.,
        );
    }
    if vm.tracking.state == crate::ui_model::TrackingState::WaitingForFace
        && !vm.calibration.is_complete
    {
        text(
            v,
            "neutral-waiting",
            "neutral",
            lang,
            "Waiting for a face. The first detected face sets the neutral pose automatically.",
        );
    }
    v.section("arm-tracking-settings", t(lang, "Arm tracking"));
    action(
        v,
        "arm-recalibrate",
        "arm-tracking-settings",
        lang,
        "Recalibrate arm length",
        UiAction::RecalibrateArms,
        vm.arm_tracking_enabled,
    );
    text(
        v,
        "arm-tracking-help",
        "arm-tracking-settings",
        lang,
        "Keep the hands in frame along with the shoulders, elbows, and wrists.",
    );
    if let Some(reason) = &vm.calibration.last_reject_reason {
        v.text("calibration-reason", "neutral", reason, 14.);
    }
    if let Some(target) = &vm.model_target {
        v.section("arm", t(lang, "Arm pose"));
        text(v, "arm-saved", "arm", lang, "Saved for this model.");
        let p = vm.arm_pose.profile;
        for (field, label, value, min, max) in [
            (0, "Arm drop", p.arm_drop_radians.to_degrees(), 0., 90.),
            (1, "Reach ratio", p.reach_ratio, 0.01, 1.),
            (2, "Forward offset", p.forward_hand_offset_ratio, -1., 1.),
            (3, "Elbow pole", p.elbow_pole_offset_ratio, 0., 1.),
            (
                4,
                "Finger curl",
                p.finger_curl_radians.to_degrees(),
                0.,
                90.,
            ),
        ] {
            v.slider(
                &format!("arm/{field}"),
                "arm",
                t(lang, label),
                ArmSlider {
                    target: target.clone(),
                    field,
                },
                value,
                min..=max,
            );
        }
        if vm.arm_pose.has_override {
            action(
                v,
                "arm-reset",
                "arm",
                lang,
                "Reset to automatic",
                UiAction::ResetArmPoseProfile {
                    target: target.clone(),
                },
                true,
            );
        }
    }
    v.section("preview", t(lang, "Check camera preview"));
    match state.camera_consent {
        CameraPreviewConsent::Hidden => v.button(
            "preview-request",
            "preview",
            t(lang, "Preview camera…"),
            UiCommand::Consent(CameraPreviewEvent::Request),
            true,
        ),
        CameraPreviewConsent::Confirming => {
            text(
                v,
                "preview-warning",
                "preview",
                lang,
                "This will show the actual camera image in this window.",
            );
            text(
                v,
                "preview-risk",
                "preview",
                lang,
                "Desktop or window capture can broadcast your face and room. NDI output will not include them.",
            );
            v.button(
                "preview-cancel",
                "preview",
                t(lang, "Cancel"),
                UiCommand::Consent(CameraPreviewEvent::Hide),
                true,
            );
            v.button(
                "preview-confirm",
                "preview",
                t(lang, "Show camera image"),
                UiCommand::Consent(CameraPreviewEvent::Confirm),
                true,
            );
        }
        CameraPreviewConsent::Visible => {
            v.button(
                "preview-hide",
                "preview",
                t(lang, "Hide camera (Esc)"),
                UiCommand::Consent(CameraPreviewEvent::Hide),
                true,
            );
            v.container(
                "camera-image",
                "preview",
                Node {
                    width: percent(100),
                    aspect_ratio: Some(16. / 9.),
                    ..default()
                },
                Color::NONE,
            );
            if let Some(spec) = v.specs.last_mut() {
                spec.kind = Kind::Image(false);
            }
            v.container(
                "landmarks",
                "camera-image",
                Node {
                    position_type: PositionType::Absolute,
                    width: percent(100),
                    height: percent(100),
                    ..default()
                },
                Color::NONE,
            );
            if let Some(spec) = v.specs.last_mut() {
                spec.kind = Kind::Landmarks;
            }
        }
    }
    v.toggle(
        "mirror-preview",
        "preview",
        t(lang, "Mirror camera preview"),
        UiAction::ToggleMirror,
        vm.mirror_preview,
    );
    v.section("framing", t(lang, "Display and framing"));
    v.toggle(
        "mirror-avatar",
        "framing",
        t(lang, "Mirror avatar motion"),
        UiAction::ToggleAvatarMotionMirror,
        vm.mirror_avatar_motion,
    );
    action(
        v,
        "reset-camera",
        "framing",
        lang,
        "Reset avatar framing",
        UiAction::ResetAvatarCamera,
        vm.can_reset_camera(),
    );
}
fn expressions(v: &mut View, vm: &UiViewModel, state: &UiState, lang: UiLanguage) {
    use super::expression_labels::{expression_availability_suffix, expression_entry_name};
    v.section("expressions", t(lang, "Expressions & Key Bindings"));
    text(
        v,
        "expression-help",
        "expressions",
        lang,
        "Press Escape or Space to return to the standard expression.",
    );
    if !vm.expression.has_catalog {
        text(
            v,
            "no-expressions",
            "expressions",
            lang,
            if vm.avatar.imported_model.is_some() {
                "No selectable expressions."
            } else {
                "Load a model to continue."
            },
        );
        return;
    }
    text(
        v,
        "binding-help",
        "expressions",
        lang,
        "Up to 36 keys can be assigned. You can also choose expressions that were not assigned automatically.",
    );
    let Some(target) = &vm.expression.target else {
        return;
    };
    for row in &vm.expression.bindings {
        let key = format!("binding/{}", row.key.label());
        let label = row
            .expression
            .as_deref()
            .and_then(|id| vm.expression.entries.iter().find(|entry| entry.id == id))
            .map(|entry| expression_entry_name(entry, lang))
            .unwrap_or_else(|| {
                row.expression
                    .clone()
                    .unwrap_or_else(|| t(lang, "Unassigned").into())
            });
        let row_key = format!("{key}/row");
        v.row(&row_key, "expressions");
        v.ink(
            &format!("{key}/key"),
            &row_key,
            row.key.label(),
            14.,
            Color::BLACK,
        );
        if let Some(spec) = v.specs.last_mut() {
            spec.node.width = px(28);
        }
        v.dropdown(&key, &row_key, &label, true);
        if let Some(spec) = v.specs.last_mut() {
            spec.node.width = px(320);
            spec.node.flex_shrink = 1.;
        }
        if row.selected {
            v.ink(
                &format!("{key}/selected"),
                &row_key,
                t(lang, "Selected"),
                12.,
                gray(85),
            );
        }
        if state.dropdown.as_deref() == Some(&key) {
            options(v, &key);
            let parent = format!("{key}/options");
            action(
                v,
                &format!("{key}/none"),
                &parent,
                lang,
                "Unassigned",
                UiAction::AssignExpressionKey {
                    target: target.clone(),
                    key: row.key,
                    expression: None,
                },
                true,
            );
            for (index, entry) in vm.expression.entries.iter().enumerate() {
                v.action(
                    &format!("{key}/option/{index}"),
                    &parent,
                    format!(
                        "{}{}",
                        expression_entry_name(entry, lang),
                        expression_availability_suffix(&entry.availability, lang)
                    ),
                    UiAction::AssignExpressionKey {
                        target: target.clone(),
                        key: row.key,
                        expression: Some(entry.id.clone()),
                    },
                    entry.availability.is_ready(),
                );
            }
        }
    }
    action(
        v,
        "clear-expression",
        "expressions",
        lang,
        "Clear Expression",
        UiAction::ClearManualExpression {
            generation: target.generation,
        },
        true,
    );
    action(
        v,
        "reset-bindings",
        "expressions",
        lang,
        "Restore Default Bindings",
        UiAction::ResetExpressionBindings {
            target: target.clone(),
        },
        true,
    );
}
fn output(v: &mut View, vm: &UiViewModel, state: &UiState, lang: UiLanguage) {
    v.section("ndi", t(lang, "NDI — avatar only"));
    v.text(
        "ndi-status",
        "ndi",
        format!(
            "{}: {}",
            t(lang, "Status"),
            t(
                lang,
                match vm.ndi_output.state {
                    crate::ui_model::NdiOutputUiState::Off => "Off",
                    crate::ui_model::NdiOutputUiState::Starting => "Starting…",
                    crate::ui_model::NdiOutputUiState::Live => "Sending",
                    crate::ui_model::NdiOutputUiState::Error => "Error",
                }
            )
        ),
        14.,
    );
    if let Some(name) = &vm.ndi_output.source_name {
        v.text(
            "ndi-name",
            "ndi",
            format!("{}: {name}", t(lang, "Source name")),
            14.,
        );
    }
    if let Some(count) = vm.ndi_output.connections {
        v.text(
            "ndi-connections",
            "ndi",
            format!("{}: {count}", t(lang, "Receivers")),
            14.,
        );
    }
    if !vm.ndi_output.available {
        text(
            v,
            "ndi-unavailable",
            "ndi",
            lang,
            "This build does not include NDI output.",
        );
    } else if !vm.ndi_output.runtime_installed {
        text(
            v,
            "ndi-runtime",
            "ndi",
            lang,
            "NDI runtime not found. It is needed only when using NDI.",
        );
    }
    v.button(
        "ndi-link",
        "ndi",
        t(lang, "NDI® website"),
        UiCommand::Link("https://ndi.video".into()),
        true,
    );
    v.text(
        "ndi-trademark",
        "ndi",
        "NDI® is a registered trademark of Vizrt NDI AB.",
        12.,
    );
    v.row("ndi-actions", "ndi");
    action(
        v,
        "ndi-start",
        "ndi-actions",
        lang,
        "Start NDI",
        UiAction::StartNdiOutput,
        vm.can_start_ndi_output() && vm.ndi_output.runtime_installed,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.node.min_height = px(30);
        if matches!(spec.kind, Kind::Button(_, true)) {
            spec.color = Color::srgb_u8(0, 155, 255);
            spec.ink = Color::WHITE;
        }
    }

    action(
        v,
        "ndi-stop",
        "ndi-actions",
        lang,
        "Stop NDI",
        UiAction::StopNdiOutput,
        vm.can_stop_ndi_output(),
    );
    if let Some(code) = &vm.ndi_output.error_code {
        v.text("ndi-error-code", "ndi", code, 14.);
    }
    if let Some(detail) = &vm.ndi_output.error_message {
        disclosure(
            v,
            state,
            "ndi-details",
            "ndi",
            t(lang, "Technical details (original)"),
        );
        if state.disclosures.contains("ndi-details") {
            v.text("ndi-error-detail", "ndi", detail, 12.);
        }
    }
    let backend = if cfg!(target_os = "macos") {
        "Syphon"
    } else {
        "Spout2"
    };
    v.section("local-output", backend);
    if !crate::local_output::available() {
        text(
            v,
            "local-unavailable",
            "local-output",
            lang,
            "Spout2 is Windows only.",
        );
        return;
    }
    if let crate::local_output::Status::Error(message) = &vm.spout_status {
        v.text("local-error", "local-output", message, 14.);
    }
    let active = matches!(
        vm.spout_status,
        crate::local_output::Status::Starting | crate::local_output::Status::Live
    );
    v.text(
        "local-state",
        "local-output",
        t(
            lang,
            match &vm.spout_status {
                crate::local_output::Status::Off => "Off",
                crate::local_output::Status::Starting => "Starting…",
                crate::local_output::Status::Live => "Sending",
                crate::local_output::Status::Error(_) => "Error",
            },
        ),
        14.,
    );
    text(
        v,
        "local-help",
        "local-output",
        lang,
        if cfg!(target_os = "macos") {
            "Send a transparent avatar to Syphon apps on this Mac. Select RusTuberV as the source."
        } else {
            "Send a transparent avatar to OBS on this PC. Add Spout2 Capture and set Composite Mode to Premultiplied Alpha."
        },
    );
    v.row("local-output-actions", "local-output");
    v.action(
        "local-start",
        "local-output-actions",
        format!("{backend} {}", t(lang, "Start")),
        UiAction::StartSpoutOutput,
        !active && vm.can_reset_camera(),
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.node.min_height = px(30);
        if matches!(spec.kind, Kind::Button(_, true)) {
            spec.color = Color::srgb_u8(0, 155, 255);
            spec.ink = Color::WHITE;
        }
    }

    v.action(
        "local-stop",
        "local-output-actions",
        format!("{backend} {}", t(lang, "Stop")),
        UiAction::StopSpoutOutput,
        active,
    );
}
fn looking_glass(v: &mut View, vm: &UiViewModel, state: &UiState, lang: UiLanguage, dialog: bool) {
    let output = &vm.looking_glass;
    let selection = state
        .looking_glass_selection
        .as_ref()
        .unwrap_or(&output.preferences);
    let selected = output
        .devices
        .iter()
        .find(|d| d.id == selection.device_id)
        .or_else(|| {
            output
                .devices
                .iter()
                .find(|d| d.format == crate::looking_glass::DisplayFormat::LightField)
        });
    v.section("looking-glass", t(lang, "Output display"));
    text(
        v,
        "lg-state",
        "looking-glass",
        lang,
        if output.loading {
            "Querying Bridge…"
        } else if output.running {
            "Output active"
        } else {
            "Stopped"
        },
    );
    action(
        v,
        "lg-refresh",
        "looking-glass",
        lang,
        "Refresh devices",
        UiAction::RefreshLookingGlass,
        !output.running && !output.loading && !dialog,
    );
    v.dropdown(
        "lg-select",
        "looking-glass",
        selected
            .map(|d| d.name.as_str())
            .unwrap_or(t(lang, "Select display")),
        !output.running && !output.loading && !dialog,
    );
    if state.dropdown.as_deref() == Some("lg-select") {
        options(v, "lg-select");
        for (index, device) in output.devices.iter().enumerate() {
            v.button(
                &format!("lg-option/{index}"),
                "lg-select/options",
                &device.name,
                UiCommand::LookingGlass(device.id.clone()),
                true,
            );
        }
    }
    if let Some(device) = selected {
        let [width, height] = device.screen;
        v.text(
            "lg-resolution",
            "looking-glass",
            format!("{width} × {height} px · {:.4}:1", device.aspect),
            14.,
        );
        if let Some(quilt) = &device.quilt {
            v.text(
                "lg-quilt",
                "looking-glass",
                format!(
                    "Quilt: {} × {} px · {} × {} = {} views",
                    quilt.width,
                    quilt.height,
                    quilt.columns,
                    quilt.rows,
                    quilt.columns * quilt.rows
                ),
                14.,
            );
            text(
                v,
                "lg-calibration",
                "looking-glass",
                lang,
                "Factory calibration is retrieved automatically from Bridge.",
            );
        } else if device.format == crate::looking_glass::DisplayFormat::Hld {
            text(
                v,
                "lg-hld",
                "looking-glass",
                lang,
                "HLD: standard portrait video; no quilt needed.",
            );
        }
    }
    action(
        v,
        "lg-start",
        "looking-glass",
        lang,
        "Start output",
        UiAction::StartLookingGlass(crate::looking_glass::OutputPreferences {
            device_id: selected.map(|d| d.id.clone()).unwrap_or_default(),
        }),
        selected.is_some() && !output.running && !output.loading && !dialog,
    );
    action(
        v,
        "lg-stop",
        "looking-glass",
        lang,
        "Stop output",
        UiAction::StopLookingGlass,
        output.running || output.loading,
    );
    if let Some(error) = &output.error {
        v.text("lg-error", "looking-glass", error, 14.);
    }
}
fn licenses(v: &mut View, state: &UiState, lang: UiLanguage) {
    for (section, heading, groups) in [
        (
            "assets",
            "Bundled assets",
            crate::licenses::bundled_groups(),
        ),
        (
            "dependencies",
            "Dependency packages",
            crate::licenses::dependency_groups(),
        ),
    ] {
        v.section(section, t(lang, heading));
        for (index, group) in groups.iter().enumerate() {
            let key = format!("license/{section}/{index}");
            disclosure(
                v,
                state,
                &key,
                section,
                &format!(
                    "{} ({} {})",
                    group.expression,
                    group.items.len(),
                    t(lang, "items")
                ),
            );
            if !state.disclosures.contains(&key) {
                continue;
            }
            v.text(
                &format!("{key}/items"),
                section,
                group
                    .items
                    .iter()
                    .map(|item| format!("{} {}", item.name, item.version))
                    .collect::<Vec<_>>()
                    .join("\n"),
                12.,
            );
            if group.texts.is_empty() {
                text(
                    v,
                    &format!("{key}/missing"),
                    section,
                    lang,
                    "These packages ship no license text. See their upstream distribution.",
                );
            }
            for (index, body) in group.texts.iter().enumerate() {
                let text_key = format!("{key}/text/{index}");
                let title = format!(
                    "{} — {}",
                    body.file_name,
                    body.body.lines().next().unwrap_or_default()
                );
                disclosure(v, state, &text_key, section, &title);
                if state.disclosures.contains(&text_key) {
                    v.text(&format!("{text_key}/body"), section, body.body, 12.);
                }
            }
        }
    }
}
fn review_modal(
    v: &mut View,
    review: &crate::license_review::VrmLicenseReview,
    accepted: bool,
    lang: UiLanguage,
    height: f32,
) {
    v.container(
        "review-barrier",
        "",
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            padding: UiRect::ZERO,
            ..default()
        },
        Color::srgba_u8(0, 0, 0, 100),
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.kind = Kind::Barrier;
    }
    v.container(
        "review",
        "review-barrier",
        Node {
            width: percent(80),
            max_height: percent(100),
            padding: UiRect::all(px(12)),
            border: UiRect::all(px(1)),
            border_radius: BorderRadius::all(px(6)),
            row_gap: px(8),
            ..column()
        },
        gray(248),
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.kind = Kind::Modal;
    }
    v.container(
        "review-details",
        "review",
        Node {
            max_height: px(height * 0.6),
            overflow: Overflow::scroll_y(),
            ..column()
        },
        Color::NONE,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.scroll = true;
    }
    v.ink(
        "review-title",
        "review-details",
        t(lang, "License review"),
        19.,
        Color::BLACK,
    );
    v.text("review-name", "review-details", &review.model_name, 15.);
    v.ink(
        "review-generation",
        "review-details",
        match review.generation {
            crate::import::VrmGeneration::Vrm0 => "VRM 0.x",
            crate::import::VrmGeneration::Vrm1 => "VRM 1.0",
        },
        12.,
        gray(85),
    );
    let authors = review.authors.join(", ");
    let references = review.references.join("\n");
    for (key, label, value) in [
        ("version", "Version", review.version.as_deref()),
        ("authors", "Author", Some(authors.as_str())),
        ("contact", "Contact", review.contact_information.as_deref()),
        ("references", "Reference", Some(references.as_str())),
        (
            "permission",
            "Avatar permission",
            review.avatar_permission.as_deref(),
        ),
        ("violent", "Violent", review.allow_violent_usage.as_deref()),
        ("sexual", "Sexual", review.allow_sexual_usage.as_deref()),
        (
            "commercial",
            "Commercial",
            review.commercial_usage.as_deref(),
        ),
        (
            "other-permission",
            "Other permission",
            review.other_permission_url.as_deref(),
        ),
        (
            "modification",
            "Modification",
            review.modification_license.as_deref(),
        ),
        ("license", "License name", review.license_name.as_deref()),
        ("license-url", "License URL", review.license_url.as_deref()),
        (
            "other-license",
            "Other license URL",
            review.other_license_url.as_deref(),
        ),
    ] {
        let label = t(lang, label);
        let value = value
            .filter(|s| !s.is_empty())
            .unwrap_or(t(lang, "Not specified"));
        let key = format!("review/{key}");
        if value.starts_with("https://") || value.starts_with("http://") {
            v.button(
                &key,
                "review-details",
                format!("{label}: {value}"),
                UiCommand::Link(value.into()),
                true,
            );
        } else {
            v.text(&key, "review-details", format!("{label}: {value}"), 14.);
        }
    }
    v.toggle(
        "review-accepted",
        "review",
        t(lang, "I have reviewed this VRM's license and usage terms"),
        UiAction::SetAvatarImportReviewAccepted {
            accepted: !accepted,
        },
        accepted,
    );
    v.container(
        "review-actions",
        "review",
        Node {
            justify_content: JustifyContent::End,
            align_items: AlignItems::Center,
            column_gap: px(8),
            ..default()
        },
        Color::NONE,
    );
    action(
        v,
        "review-cancel",
        "review-actions",
        lang,
        "Cancel",
        UiAction::CancelAvatarImportReview,
        true,
    );
    action(
        v,
        "review-import",
        "review-actions",
        lang,
        "Import",
        UiAction::AcceptAvatarImportReview,
        accepted,
    );
    if let Some(spec) = v.specs.last_mut() {
        spec.node.min_height = px(30);
        if accepted {
            spec.color = Color::srgb_u8(0, 155, 255);
            spec.ink = Color::WHITE;
        }
    }
}

fn avatar_label(state: AvatarLifecycleState, lang: UiLanguage) -> &'static str {
    match state {
        AvatarLifecycleState::None => {
            lang.pick("未読み込み", "Not loaded", "未加载", "불러오지 않음")
        }
        AvatarLifecycleState::Loading => {
            lang.pick("読み込み中…", "Loading…", "正在加载…", "불러오는 중…")
        }
        AvatarLifecycleState::Binding => {
            lang.pick("準備中…", "Preparing…", "正在准备…", "준비 중…")
        }
        AvatarLifecycleState::Ready => lang.pick("準備完了", "Ready", "就绪", "준비 완료"),
        AvatarLifecycleState::Unloading => {
            lang.pick("解除中…", "Unloading…", "正在卸载…", "해제 중…")
        }
        AvatarLifecycleState::Failed => {
            lang.pick("読み込み失敗", "Load failed", "加载失败", "불러오기 실패")
        }
    }
}

fn tracking_label(state: crate::ui_model::TrackingState, lang: UiLanguage) -> &'static str {
    use crate::ui_model::TrackingState;
    t(
        lang,
        match state {
            TrackingState::Idle => "Idle",
            TrackingState::Initializing => "Initializing",
            TrackingState::WaitingForFace => "Waiting for a face (face the camera)",
            TrackingState::Tracking => "Tracking",
            TrackingState::Lost => "Face lost",
        },
    )
}
