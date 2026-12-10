//! UI ownership and ordered physical keyboard input.
use super::{privacy::CameraPreviewEvent, shell::UiState, widgets::*};
use crate::{
    actions::{ActionQueue, UiAction},
    expression_keys::ExpressionKey,
    ui_model::{AvatarLifecycleState, UiViewModel},
};
use bevy::input::{ButtonState, keyboard::KeyboardInput};
use bevy::input_focus::InputFocus;
use bevy::picking::{
    events::{PointerClick, PointerDragEnd},
    hover::Hovered,
    pointer::PointerButton,
};
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, RequestClose, ValueChange};
use bevy::window::PrimaryWindow;
use std::collections::HashSet;

#[derive(Resource, Default)]
pub(crate) struct InputOwnership {
    modifiers: HashSet<KeyCode>,
    drag_ui: Option<bool>,
    preview_size: Option<Vec2>,
    suppress_keys: bool,
}
pub(crate) fn activate(
    event: On<Activate>,
    commands: Query<&ClickCommand>,
    mut state: ResMut<UiState>,
    mut actions: ResMut<ActionQueue>,
    mut focus: ResMut<InputFocus>,
    mut ownership: ResMut<InputOwnership>,
) {
    let Ok(command) = commands.get(event.entity) else {
        return;
    };
    match &command.0 {
        UiCommand::Action(action) => {
            state.emit(&mut actions, action.clone());
            state.dropdown = None;
        }
        UiCommand::Controls => {
            let open = !state.controls_open;
            state.set_controls_open(open);
            focus.clear();
        }
        UiCommand::Import => state.import_requested = true,
        UiCommand::Consent(event) => state.preview_event(*event),
        UiCommand::Dropdown(key) => {
            state.dropdown = if state.dropdown.as_ref() == Some(key) {
                None
            } else {
                Some(key.clone())
            };
            ownership.suppress_keys = true;
        }
        UiCommand::Disclosure(key) => {
            if !state.disclosures.remove(key) {
                state.disclosures.insert(key.clone());
            }
        }
        UiCommand::LookingGlass(id) => {
            state.looking_glass_selection = Some(crate::looking_glass::OutputPreferences {
                device_id: id.clone(),
            });
            state.dropdown = None;
        }
        UiCommand::Link(url) => {
            if let Err(error) = webbrowser::open(url) {
                warn!("Could not open link: {error}");
            }
        }
    }
}
pub(crate) fn toggle_changed(
    event: On<ValueChange<bool>>,
    commands: Query<&ClickCommand>,
    mut state: ResMut<UiState>,
    mut actions: ResMut<ActionQueue>,
) {
    let Ok(ClickCommand(UiCommand::Action(action))) = commands.get(event.source) else {
        return;
    };
    let action = match action {
        UiAction::SetAvatarImportReviewAccepted { .. } => UiAction::SetAvatarImportReviewAccepted {
            accepted: event.value,
        },
        UiAction::SetArmTrackingEnabled { .. } => UiAction::SetArmTrackingEnabled {
            enabled: event.value,
        },
        action => action.clone(),
    };
    state.emit(&mut actions, action);
}
pub(crate) fn slider_changed(
    event: On<ValueChange<f32>>,
    sliders: Query<&ArmSlider>,
    vm: Res<UiViewModel>,
    mut state: ResMut<UiState>,
    mut actions: ResMut<ActionQueue>,
) {
    let Ok(binding) = sliders.get(event.source) else {
        return;
    };
    if vm.model_target.as_ref() != Some(&binding.target) {
        return;
    }
    let mut profile = vm.arm_pose.profile;
    match binding.field {
        0 => profile.arm_drop_radians = event.value.to_radians(),
        1 => profile.reach_ratio = event.value,
        2 => profile.forward_hand_offset_ratio = event.value,
        3 => profile.elbow_pole_offset_ratio = event.value,
        4 => profile.finger_curl_radians = event.value.to_radians(),
        _ => return,
    }
    state.emit(
        &mut actions,
        UiAction::SetArmPoseProfile {
            target: binding.target.clone(),
            profile: vtuber_avatar::ArmPoseProfileOverride::from_profile(profile),
        },
    );
}
pub(crate) fn tab_changed(
    event: On<ValueChange<Option<Entity>>>,
    tabs: Query<&ClickCommand>,
    mut state: ResMut<UiState>,
    mut actions: ResMut<ActionQueue>,
) {
    if let Some(entity) = event.value
        && let Ok(ClickCommand(UiCommand::Action(action))) = tabs.get(entity)
    {
        state.emit(&mut actions, action.clone());
    }
}
pub(crate) fn close_modal(
    mut event: On<RequestClose>,
    mut state: ResMut<UiState>,
    vm: Res<UiViewModel>,
    mut actions: ResMut<ActionQueue>,
    mut ownership: ResMut<InputOwnership>,
) {
    event.propagate(false);
    ownership.suppress_keys = true;
    if state.dropdown.take().is_none() && vm.avatar_import_review.review.is_some() {
        state.emit(&mut actions, UiAction::CancelAvatarImportReview);
    }
}
fn modifier(key: KeyCode) -> bool {
    matches!(
        key,
        KeyCode::ShiftLeft
            | KeyCode::ShiftRight
            | KeyCode::ControlLeft
            | KeyCode::ControlRight
            | KeyCode::AltLeft
            | KeyCode::AltRight
            | KeyCode::SuperLeft
            | KeyCode::SuperRight
    )
}
fn expression_key(code: KeyCode) -> Option<ExpressionKey> {
    Some(match code {
        KeyCode::Digit1 => ExpressionKey::Digit1,
        KeyCode::Digit2 => ExpressionKey::Digit2,
        KeyCode::Digit3 => ExpressionKey::Digit3,
        KeyCode::Digit4 => ExpressionKey::Digit4,
        KeyCode::Digit5 => ExpressionKey::Digit5,
        KeyCode::Digit6 => ExpressionKey::Digit6,
        KeyCode::Digit7 => ExpressionKey::Digit7,
        KeyCode::Digit8 => ExpressionKey::Digit8,
        KeyCode::Digit9 => ExpressionKey::Digit9,
        KeyCode::Digit0 => ExpressionKey::Digit0,
        KeyCode::KeyQ => ExpressionKey::KeyQ,
        KeyCode::KeyW => ExpressionKey::KeyW,
        KeyCode::KeyE => ExpressionKey::KeyE,
        KeyCode::KeyR => ExpressionKey::KeyR,
        KeyCode::KeyT => ExpressionKey::KeyT,
        KeyCode::KeyY => ExpressionKey::KeyY,
        KeyCode::KeyU => ExpressionKey::KeyU,
        KeyCode::KeyI => ExpressionKey::KeyI,
        KeyCode::KeyO => ExpressionKey::KeyO,
        KeyCode::KeyP => ExpressionKey::KeyP,
        KeyCode::KeyA => ExpressionKey::KeyA,
        KeyCode::KeyS => ExpressionKey::KeyS,
        KeyCode::KeyD => ExpressionKey::KeyD,
        KeyCode::KeyF => ExpressionKey::KeyF,
        KeyCode::KeyG => ExpressionKey::KeyG,
        KeyCode::KeyH => ExpressionKey::KeyH,
        KeyCode::KeyJ => ExpressionKey::KeyJ,
        KeyCode::KeyK => ExpressionKey::KeyK,
        KeyCode::KeyL => ExpressionKey::KeyL,
        KeyCode::KeyZ => ExpressionKey::KeyZ,
        KeyCode::KeyX => ExpressionKey::KeyX,
        KeyCode::KeyC => ExpressionKey::KeyC,
        KeyCode::KeyV => ExpressionKey::KeyV,
        KeyCode::KeyB => ExpressionKey::KeyB,
        KeyCode::KeyN => ExpressionKey::KeyN,
        KeyCode::KeyM => ExpressionKey::KeyM,
        _ => return None,
    })
}
#[expect(
    clippy::too_many_arguments,
    reason = "Bevy input system owns resources from independent plugins"
)]
pub(crate) fn keyboard_input(
    mut events: MessageReader<KeyboardInput>,
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    mut focus: ResMut<InputFocus>,
    vm: Res<UiViewModel>,
    dialog: Res<super::file_dialog::FileDialogState>,
    mut state: ResMut<UiState>,
    mut actions: ResMut<ActionQueue>,
    mut ownership: ResMut<InputOwnership>,
) {
    let window_focused = windows.single().is_ok_and(|(_, w)| w.focused);
    let blocked = dialog.is_active()
        || vm.avatar_import_review.review.is_some()
        || state.dropdown.is_some()
        || focus
            .get()
            .is_some_and(|e| windows.single().is_ok_and(|(window, _)| e != window))
        || ownership.suppress_keys;
    ownership.suppress_keys = false;
    for event in events.read() {
        if windows
            .single()
            .is_ok_and(|(window, _)| event.window != window)
        {
            continue;
        }
        if modifier(event.key_code) {
            if event.state == ButtonState::Pressed {
                ownership.modifiers.insert(event.key_code);
            } else {
                ownership.modifiers.remove(&event.key_code);
            }
            continue;
        }
        if event.repeat || event.state != ButtonState::Pressed || !window_focused {
            continue;
        }
        if event.key_code == KeyCode::F1 {
            let open = !state.controls_open;
            state.set_controls_open(open);
            focus.clear();
            continue;
        }
        if event.key_code == KeyCode::Escape {
            state.preview_event(CameraPreviewEvent::Hide);
            state.dropdown = None;
        }
        if blocked
            || !ownership.modifiers.is_empty()
            || !vm.avatar.is_ready
            || vm.avatar.lifecycle != AvatarLifecycleState::Ready
        {
            continue;
        }
        let Some(target) = &vm.expression.target else {
            continue;
        };
        let action = match event.key_code {
            KeyCode::Escape | KeyCode::Space => Some(UiAction::ClearManualExpression {
                generation: target.generation,
            }),
            code => expression_key(code).map(|key| UiAction::ToggleExpressionKey {
                generation: target.generation,
                key,
            }),
        };
        if let Some(action) = action {
            state.emit(&mut actions, action);
        }
    }
    if !window_focused {
        ownership.modifiers.clear();
    }
}
pub(crate) fn avatar_monitor_input(
    mut clicks: MessageReader<PointerClick>,
    mut drag_ends: MessageReader<PointerDragEnd>,
    monitor: Query<Entity, With<AvatarMonitor>>,
    vm: Res<UiViewModel>,
    mut state: ResMut<UiState>,
) {
    let monitor = monitor.single().ok();
    let clicked = clicks
        .read()
        .filter(|event| Some(event.entity) == monitor && event.button == PointerButton::Primary)
        .count()
        != 0;
    // Bevy sends Click as well as DragEnd when the pointer releases over its drag target.
    let dragged = drag_ends
        .read()
        .filter(|event| Some(event.entity) == monitor && event.button == PointerButton::Primary)
        .count()
        != 0;
    if clicked && !dragged && state.controls_open && state.dropdown.is_none() && vm.avatar.is_ready
    {
        state.set_controls_open(false);
    }
}

pub(crate) fn pointer_gate(
    surfaces: Query<(&Hovered, Option<&AvatarMonitor>, &ComputedNode), With<StudioSurface>>,
    buttons: Res<ButtonInput<MouseButton>>,
    state: Res<UiState>,
    vm: Res<UiViewModel>,
    dialog: Res<super::file_dialog::FileDialogState>,
    mut ownership: ResMut<InputOwnership>,
    mut gate: ResMut<vtuber_avatar::CameraPointerInputGate>,
) {
    let mut over_ui = false;
    let mut preview_size = None;
    for (hover, avatar, node) in &surfaces {
        if hover.0 {
            over_ui = true;
            if avatar.is_some() {
                preview_size = Some(node.size() * node.inverse_scale_factor);
            }
        }
    }
    let modal = dialog.is_active()
        || vm.avatar_import_review.review.is_some()
        || state.dropdown.is_some()
        || (state.avatar_only_progress > 0. && state.avatar_only_progress < 1.);
    let mouse_held =
        buttons.any_pressed([MouseButton::Left, MouseButton::Right, MouseButton::Middle]);
    if !mouse_held {
        ownership.drag_ui = None;
        ownership.preview_size = None;
    }
    if ownership.drag_ui.is_none() && mouse_held {
        ownership.drag_ui = Some(modal || (over_ui && preview_size.is_none()));
        ownership.preview_size = preview_size;
    }
    gate.set_ui_owns_pointer(
        modal
            || ownership
                .drag_ui
                .unwrap_or(over_ui && preview_size.is_none()),
    );
    gate.set_preview_size(ownership.preview_size.or(preview_size));
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )]
    use super::*;
    use crate::actions::ModelActionTarget;
    use bevy::input::keyboard::Key;
    fn app() -> (App, Entity) {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<InputFocus>()
            .init_resource::<UiState>()
            .init_resource::<ActionQueue>()
            .init_resource::<InputOwnership>()
            .init_resource::<super::super::file_dialog::FileDialogState>()
            .add_message::<KeyboardInput>()
            .add_message::<PointerClick>()
            .add_message::<PointerDragEnd>()
            .add_systems(Update, (keyboard_input, avatar_monitor_input).chain());
        let window = app
            .world_mut()
            .spawn((
                Window {
                    focused: true,
                    ..default()
                },
                PrimaryWindow,
            ))
            .id();
        let mut vm = UiViewModel::default();
        vm.avatar.is_ready = true;
        vm.avatar.lifecycle = AvatarLifecycleState::Ready;
        vm.expression.target = Some(ModelActionTarget {
            model_id: "test".into(),
            generation: vtuber_avatar::AvatarGeneration(7),
        });
        app.insert_resource(vm);
        (app, window)
    }
    fn key(app: &mut App, window: Entity, code: KeyCode, state: ButtonState, repeat: bool) {
        app.world_mut().write_message(KeyboardInput {
            key_code: code,
            logical_key: Key::Character("different keyboard layout".into()),
            state,
            repeat,
            window,
            text: None,
        });
    }
    fn release_avatar_monitor(app: &mut App, window: Entity, monitor: Entity, dragged: bool) {
        use bevy::picking::{
            backend::HitData,
            events::Pointer,
            pointer::{Location, PointerId},
        };
        let pointer = Pointer::new(
            PointerId::Mouse,
            Location {
                target: bevy::camera::NormalizedRenderTarget::Window(
                    bevy::window::WindowRef::Entity(window)
                        .normalize(Some(window))
                        .unwrap(),
                ),
                position: Vec2::X * 24.,
            },
        );
        app.world_mut().write_message(PointerClick {
            entity: monitor,
            pointer: pointer.clone(),
            button: PointerButton::Primary,
            hit: HitData::new(window, 0., None, None),
            duration: std::time::Duration::from_millis(20),
            count: 1,
        });
        if dragged {
            app.world_mut().write_message(PointerDragEnd {
                entity: monitor,
                pointer,
                button: PointerButton::Primary,
                distance: Vec2::X * 24.,
            });
        }
    }

    #[test]
    fn avatar_monitor_click_closes_controls_without_treating_an_orbit_as_a_click() {
        let (mut app, window) = app();
        let monitor = app.world_mut().spawn(AvatarMonitor).id();
        app.world_mut().resource_mut::<UiState>().camera_consent =
            super::super::privacy::CameraPreviewConsent::Visible;

        release_avatar_monitor(&mut app, window, monitor, true);
        app.update();
        assert!(app.world().resource::<UiState>().controls_open);

        release_avatar_monitor(&mut app, window, monitor, false);
        app.update();
        let state = app.world().resource::<UiState>();
        assert!(!state.controls_open);
        assert_eq!(
            state.camera_consent,
            super::super::privacy::CameraPreviewConsent::Hidden
        );
    }

    #[test]
    fn standard_button_pointer_events_deliver_language_action_and_respect_disabled() {
        use bevy::picking::{
            backend::HitData,
            events::{Pointer, PointerClick, PointerPress},
            pointer::{Location, PointerButton, PointerId},
        };
        let (mut app, window) = app();
        app.add_plugins(bevy::ui_widgets::ButtonPlugin)
            .add_observer(activate);
        let button = app
            .world_mut()
            .spawn((
                Node::default(),
                bevy::ui_widgets::Button,
                ClickCommand(UiCommand::Action(UiAction::SetLanguage(
                    crate::settings::UiLanguage::En,
                ))),
            ))
            .id();
        let pointer = Pointer::new(
            PointerId::Mouse,
            Location {
                target: bevy::camera::NormalizedRenderTarget::Window(
                    bevy::window::WindowRef::Entity(window)
                        .normalize(Some(window))
                        .unwrap(),
                ),
                position: Vec2::ZERO,
            },
        );
        for disabled in [false, true] {
            if disabled {
                app.world_mut()
                    .entity_mut(button)
                    .insert(bevy::ui::InteractionDisabled);
            }
            app.world_mut().trigger(PointerPress {
                entity: button,
                pointer: pointer.clone(),
                button: PointerButton::Primary,
                hit: HitData::new(window, 0., None, None),
                count: 1,
            });
            app.world_mut().flush();
            app.world_mut().trigger(PointerClick {
                entity: button,
                pointer: pointer.clone(),
                button: PointerButton::Primary,
                hit: HitData::new(window, 0., None, None),
                duration: std::time::Duration::from_millis(20),
                count: 1,
            });
            app.world_mut().flush();
            let actions = app.world_mut().resource_mut::<ActionQueue>().take_actions();
            assert_eq!(actions.len(), usize::from(!disabled));
            if !disabled {
                assert!(matches!(
                    actions.as_slice(),
                    [UiAction::SetLanguage(crate::settings::UiLanguage::En)]
                ));
            }
        }
    }
    #[test]
    fn checkbox_review_and_dropdown_events_reach_owned_state() {
        let (mut app, _) = app();
        app.add_observer(activate).add_observer(toggle_changed);
        let checkbox = app
            .world_mut()
            .spawn(ClickCommand(UiCommand::Action(
                UiAction::SetAvatarImportReviewAccepted { accepted: false },
            )))
            .id();
        app.world_mut().trigger(ValueChange {
            source: checkbox,
            value: true,
            is_final: true,
        });
        assert!(matches!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .as_slice(),
            [UiAction::SetAvatarImportReviewAccepted { accepted: true }]
        ));
        let dropdown = app
            .world_mut()
            .spawn(ClickCommand(UiCommand::Dropdown("camera".into())))
            .id();
        app.world_mut().trigger(Activate { entity: dropdown });
        assert_eq!(
            app.world().resource::<UiState>().dropdown.as_deref(),
            Some("camera")
        );
        app.world_mut().trigger(Activate { entity: dropdown });
        assert!(app.world().resource::<UiState>().dropdown.is_none());
    }
    #[test]
    fn another_windows_keyboard_events_are_ignored() {
        let (mut app, _) = app();
        let other = app.world_mut().spawn_empty().id();
        key(&mut app, other, KeyCode::F1, ButtonState::Pressed, false);
        key(
            &mut app,
            other,
            KeyCode::Digit1,
            ButtonState::Pressed,
            false,
        );
        app.update();
        assert!(app.world().resource::<UiState>().controls_open);
        assert!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .is_empty()
        );
    }
    #[test]
    fn physical_key_order_modifiers_and_repeats_are_preserved() {
        let (mut app, window) = app();
        for (code, state, repeat) in [
            (KeyCode::Digit1, ButtonState::Pressed, false),
            (KeyCode::KeyQ, ButtonState::Pressed, false),
            (KeyCode::KeyQ, ButtonState::Pressed, true),
            (KeyCode::ControlLeft, ButtonState::Pressed, false),
            (KeyCode::KeyA, ButtonState::Pressed, false),
            (KeyCode::ControlLeft, ButtonState::Released, false),
            (KeyCode::KeyZ, ButtonState::Pressed, false),
        ] {
            key(&mut app, window, code, state, repeat);
        }
        app.update();
        let actions = app.world_mut().resource_mut::<ActionQueue>().take_actions();
        let keys = actions
            .iter()
            .filter_map(|a| match a {
                UiAction::ToggleExpressionKey { key, .. } => Some(*key),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            keys,
            vec![
                ExpressionKey::Digit1,
                ExpressionKey::KeyQ,
                ExpressionKey::KeyZ
            ]
        );
    }
    #[test]
    fn dropdown_escape_does_not_leak_into_expression_clear() {
        let (mut app, window) = app();
        app.world_mut().resource_mut::<UiState>().dropdown = Some("camera-select".into());
        key(
            &mut app,
            window,
            KeyCode::Escape,
            ButtonState::Pressed,
            false,
        );
        app.update();
        assert!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .is_empty()
        );
        assert!(app.world().resource::<UiState>().dropdown.is_none());
        key(
            &mut app,
            window,
            KeyCode::Escape,
            ButtonState::Pressed,
            false,
        );
        app.update();
        assert!(matches!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .as_slice(),
            [UiAction::ClearManualExpression { .. }]
        ));
    }
    #[test]
    fn primary_window_focus_allows_keys_but_widget_focus_and_unfocused_windows_do_not() {
        let (mut app, window) = app();
        app.world_mut()
            .resource_mut::<InputFocus>()
            .set(window, bevy::input_focus::FocusCause::Auto);
        key(&mut app, window, KeyCode::KeyA, ButtonState::Pressed, false);
        app.update();
        assert_eq!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .len(),
            1
        );
        let widget = app.world_mut().spawn_empty().id();
        app.world_mut()
            .resource_mut::<InputFocus>()
            .set(widget, bevy::input_focus::FocusCause::Auto);
        key(&mut app, window, KeyCode::KeyA, ButtonState::Pressed, false);
        app.update();
        assert!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .is_empty()
        );
        app.world_mut().resource_mut::<InputFocus>().clear();
        app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
        key(&mut app, window, KeyCode::KeyA, ButtonState::Pressed, false);
        app.update();
        assert!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .is_empty()
        );
    }
    #[test]
    fn f1_hides_controls_without_disabling_unmodified_expression_shortcuts() {
        let (mut app, window) = app();
        key(&mut app, window, KeyCode::F1, ButtonState::Pressed, false);
        key(&mut app, window, KeyCode::KeyQ, ButtonState::Pressed, false);
        app.update();
        assert!(!app.world().resource::<UiState>().controls_open);
        assert_eq!(
            app.world_mut()
                .resource_mut::<ActionQueue>()
                .take_actions()
                .len(),
            1
        );
    }
    #[test]
    #[ignore = "generated Quint ITF traces"]
    fn quint_ui_input() {
        crate::quint_replay::traces("ui_input", |states| {
            let (mut app, window) = app();
            let widget = app.world_mut().spawn_empty().id();
            let monitor = app.world_mut().spawn(AvatarMonitor).id();
            for row in states {
                match row["event"].as_str().unwrap() {
                    "init" => {}
                    "blur" => app.world_mut().get_mut::<Window>(window).unwrap().focused = false,
                    "window" => app.world_mut().get_mut::<Window>(window).unwrap().focused = true,
                    "widget" => app
                        .world_mut()
                        .resource_mut::<InputFocus>()
                        .set(widget, bevy::input_focus::FocusCause::Auto),
                    "background" => app.world_mut().resource_mut::<InputFocus>().clear(),
                    "popup" => {
                        app.world_mut().resource_mut::<UiState>().dropdown = Some("test".into())
                    }
                    "unload" => {
                        app.world_mut()
                            .resource_mut::<UiViewModel>()
                            .avatar
                            .is_ready = false
                    }
                    "ready" => {
                        app.world_mut()
                            .resource_mut::<UiViewModel>()
                            .avatar
                            .is_ready = true
                    }
                    "shiftDown" => key(
                        &mut app,
                        window,
                        KeyCode::ShiftLeft,
                        ButtonState::Pressed,
                        false,
                    ),
                    "shiftUp" => key(
                        &mut app,
                        window,
                        KeyCode::ShiftLeft,
                        ButtonState::Released,
                        false,
                    ),
                    "key" => key(
                        &mut app,
                        window,
                        KeyCode::Digit1,
                        ButtonState::Pressed,
                        false,
                    ),
                    "repeat" => key(
                        &mut app,
                        window,
                        KeyCode::Digit1,
                        ButtonState::Pressed,
                        true,
                    ),
                    "escape" => key(
                        &mut app,
                        window,
                        KeyCode::Escape,
                        ButtonState::Pressed,
                        false,
                    ),
                    "f1" => key(&mut app, window, KeyCode::F1, ButtonState::Pressed, false),
                    "avatarClick" => release_avatar_monitor(&mut app, window, monitor, false),
                    "avatarDrag" => release_avatar_monitor(&mut app, window, monitor, true),
                    other => panic!("{other}"),
                }
                app.update();
                let actions = app.world_mut().resource_mut::<ActionQueue>().take_actions();
                let emitted = match actions.as_slice() {
                    [] => "",
                    [
                        UiAction::ToggleExpressionKey {
                            key: ExpressionKey::Digit1,
                            ..
                        },
                    ] => "1",
                    [UiAction::ClearManualExpression { .. }] => "clear",
                    other => panic!("{other:?}"),
                };
                assert_eq!(emitted, row["emitted"]);
                let state = app.world().resource::<UiState>();
                assert_eq!(state.dropdown.is_some(), row["popup"]);
                assert_eq!(state.controls_open, row["controls"]);
            }
        });
    }
}
