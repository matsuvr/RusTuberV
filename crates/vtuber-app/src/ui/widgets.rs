//! Small retained view reconciler. Stable keys preserve focus, capture and scroll offsets.
use super::{fonts::UiFonts, privacy::CameraPreviewEvent};
use crate::{
    actions::{ModelActionTarget, UiAction},
    settings::UiLanguage,
};
use bevy::a11y::AccessibilityNode;
use bevy::input_focus::tab_navigation::TabIndex;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui::{Checked, InteractionDisabled};
use bevy::ui_widgets::{
    self as widgets, ScrollArea, Slider, SliderRange, SliderThumb, SliderValue,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const fn gray(value: u8) -> Color {
    Color::srgb_u8(value, value, value)
}
pub(crate) const SELECTION_FILL: Color = Color::srgb_u8(144, 209, 255);
pub(crate) const SELECTION_TEXT: Color = Color::srgb_u8(0, 83, 125);

#[derive(Component)]
pub(crate) struct SettingsControl;

#[derive(Component)]
pub(crate) struct DropdownPopup(String);

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum UiCommand {
    Action(UiAction),
    Controls,
    Import,
    Consent(CameraPreviewEvent),
    Dropdown(String),
    Disclosure(String),
    LookingGlass(String),
    Link(String),
}
#[derive(Component, Clone, Debug, PartialEq)]
pub(crate) struct ClickCommand(pub UiCommand);
#[derive(Component, Clone, Debug, PartialEq)]
pub(crate) struct ArmSlider {
    pub target: ModelActionTarget,
    pub field: usize,
}
#[derive(Component)]
pub(crate) struct StudioSurface;
#[derive(Component)]
pub(crate) struct AvatarMonitor;
#[derive(Component)]
pub(crate) struct CameraMonitor;
#[derive(Component)]
pub(crate) struct LandmarkMonitor;
#[derive(Component)]
pub(crate) struct Workspace;
#[derive(Component)]
pub(crate) struct StudioRoot;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Kind {
    Container,
    Text(f32),
    Button(UiCommand, bool),
    Toggle(UiCommand, bool),
    Slider(ArmSlider, f32, f32, f32),
    Image(bool),
    Landmarks,
    Tab(crate::ui_model::Pane),
    Tabs,
    Modal,
    Popup(String),
    Barrier,
}
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spec {
    pub key: String,
    pub parent: String,
    pub node: Node,
    pub label: String,
    pub kind: Kind,
    pub color: Color,
    pub ink: Color,
    pub border: Color,
    pub scroll: bool,
}
#[derive(Default)]
pub(crate) struct View {
    pub specs: Vec<Spec>,
}
impl View {
    pub fn container(&mut self, key: &str, parent: &str, node: Node, color: Color) {
        self.specs.push(Spec {
            key: key.into(),
            parent: parent.into(),
            node,
            color,
            ink: gray(80),
            border: gray(190),
            label: String::new(),
            kind: Kind::Container,
            scroll: false,
        });
    }
    pub fn text(&mut self, key: &str, parent: &str, label: impl Into<String>, size: f32) {
        self.ink(
            key,
            parent,
            label,
            if size == 14. { 13. } else { size },
            gray(80),
        );
    }
    pub fn ink(
        &mut self,
        key: &str,
        parent: &str,
        label: impl Into<String>,
        size: f32,
        ink: Color,
    ) {
        self.specs.push(Spec {
            key: key.into(),
            parent: parent.into(),
            node: Node {
                flex_shrink: 0.,
                min_width: px(0),
                max_width: percent(100),
                ..default()
            },
            label: label.into(),
            kind: Kind::Text(size),
            color: Color::NONE,
            ink,
            border: Color::NONE,
            scroll: false,
        });
    }
    pub fn button(
        &mut self,
        key: &str,
        parent: &str,
        label: impl Into<String>,
        command: UiCommand,
        enabled: bool,
    ) {
        self.specs.push(Spec {
            key: key.into(),
            parent: parent.into(),
            node: Node {
                min_height: px(22),
                border_radius: BorderRadius::all(px(2)),
                padding: UiRect::axes(px(5), px(2)),
                border: UiRect::all(px(1)),
                flex_shrink: 0.,
                max_width: percent(100),
                align_self: AlignSelf::Start,
                align_items: AlignItems::Center,
                ..default()
            },
            label: label.into(),
            kind: Kind::Button(command, enabled),
            color: if enabled { gray(230) } else { gray(241) },
            ink: if enabled { gray(60) } else { gray(145) },
            border: Color::NONE,
            scroll: false,
        });
    }
    pub fn action(
        &mut self,
        key: &str,
        parent: &str,
        label: impl Into<String>,
        action: UiAction,
        enabled: bool,
    ) {
        self.button(key, parent, label, UiCommand::Action(action), enabled);
    }
    pub fn toggle(
        &mut self,
        key: &str,
        parent: &str,
        label: &str,
        action: UiAction,
        checked: bool,
    ) {
        self.button(key, parent, label, UiCommand::Action(action.clone()), true);
        if let Some(spec) = self.specs.last_mut() {
            spec.kind = Kind::Toggle(UiCommand::Action(action), checked);
            spec.node.column_gap = px(8);
        }
    }
    pub fn section(&mut self, key: &str, title: &str) {
        self.container(
            key,
            "page",
            Node {
                width: percent(100),
                padding: UiRect {
                    top: px(20),
                    ..UiRect::all(px(16))
                },
                margin: UiRect::top(px(12)),
                border: UiRect::all(px(1)),
                border_radius: BorderRadius::all(px(10)),
                row_gap: px(5),
                flex_direction: FlexDirection::Column,
                flex_shrink: 0.,
                ..default()
            },
            Color::WHITE,
        );
        if let Some(spec) = self.specs.last_mut() {
            spec.border = gray(220);
        }
        self.ink(&format!("{key}/title"), key, title, 17., Color::BLACK);
        if let Some(spec) = self.specs.last_mut() {
            spec.node.margin = UiRect::bottom(px(15));
        }
    }
    pub fn dropdown(&mut self, key: &str, parent: &str, label: &str, enabled: bool) {
        self.button(key, parent, label, UiCommand::Dropdown(key.into()), enabled);
        if let Some(spec) = self.specs.last_mut() {
            spec.node.justify_content = JustifyContent::SpaceBetween;
            spec.node.column_gap = px(8);
        }
    }
    pub fn row(&mut self, key: &str, parent: &str) {
        self.container(
            key,
            parent,
            Node {
                align_items: AlignItems::Center,
                flex_wrap: FlexWrap::Wrap,
                column_gap: px(8),
                row_gap: px(3),
                ..default()
            },
            Color::NONE,
        );
    }

    pub fn slider(
        &mut self,
        key: &str,
        parent: &str,
        label: &str,
        binding: ArmSlider,
        value: f32,
        range: std::ops::RangeInclusive<f32>,
    ) {
        let row = format!("{key}/row");
        let degrees = matches!(binding.field, 0 | 4);
        self.row(&row, parent);
        self.specs.push(Spec {
            key: key.into(),
            parent: row.clone(),
            label: String::new(),
            node: Node {
                width: px(100),
                height: px(18),
                align_items: AlignItems::Center,
                ..default()
            },
            color: Color::NONE,
            ink: gray(80),
            border: Color::NONE,
            kind: Kind::Slider(binding, value, *range.start(), *range.end()),
            scroll: false,
        });
        let formatted = if degrees {
            format!("{value:.0}")
        } else {
            format!("{value:.2}")
        };
        self.text(&format!("{key}/value"), &row, formatted, 13.);
        if let Some(spec) = self.specs.last_mut() {
            spec.node.width = px(40);
            spec.node.min_height = px(23);
            spec.node.padding = UiRect::top(px(3));
            spec.node.border_radius = BorderRadius::all(px(2));
            spec.color = gray(230);
        }
        self.text(&format!("{key}/label"), &row, label, 13.);
        if let Some(spec) = self.specs.last_mut() {
            spec.node.min_width = px(140);
        }
    }
}

pub(crate) fn column() -> Node {
    Node {
        flex_direction: FlexDirection::Column,
        row_gap: px(3),
        ..default()
    }
}
#[derive(Resource, Default)]
pub(crate) struct RetainedView {
    entries: BTreeMap<String, (Entity, Spec)>,
    language: Option<UiLanguage>,
    children: BTreeMap<String, Vec<Entity>>,
}
impl RetainedView {
    #[cfg(test)]
    pub fn entity(&self, key: &str) -> Option<Entity> {
        self.entries.get(key).map(|v| v.0)
    }
    pub fn apply(
        &mut self,
        commands: &mut Commands,
        view: View,
        camera: Entity,
        fonts: &UiFonts,
        language: UiLanguage,
    ) {
        let keys: BTreeSet<_> = view.specs.iter().map(|s| s.key.clone()).collect();
        let obsolete: Vec<_> = self
            .entries
            .keys()
            .filter(|key| !keys.contains(*key))
            .cloned()
            .collect();
        // Despawn leaves first so parent removal never targets already removed children.
        for key in obsolete.iter().rev() {
            if let Some((entity, _)) = self.entries.remove(key) {
                commands.entity(entity).try_despawn();
            }
        }
        let mut children: BTreeMap<String, Vec<Entity>> = BTreeMap::new();
        for spec in view.specs {
            let existing = self.entries.get(&spec.key);
            if let Some((entity, _)) = existing {
                children
                    .entry(spec.parent.clone())
                    .or_default()
                    .push(*entity);
            }
            if existing.is_some_and(|(_, old)| old == &spec) && self.language == Some(language) {
                continue;
            }
            let fresh = existing.is_none();
            let entity = existing
                .map(|v| v.0)
                .unwrap_or_else(|| commands.spawn_empty().id());
            if fresh {
                children
                    .entry(spec.parent.clone())
                    .or_default()
                    .push(entity);
                commands.entity(entity).insert((
                    spec.node.clone(),
                    Name::new(spec.key.clone()),
                    BackgroundColor(spec.color),
                    StudioSurface,
                    Hovered::default(),
                    BorderColor::all(spec.border),
                ));
                if let Some((parent, _)) = self.entries.get(&spec.parent) {
                    commands.entity(*parent).add_child(entity);
                } else {
                    commands
                        .entity(entity)
                        .insert((UiTargetCamera(camera), StudioRoot));
                }
                if spec.key == "workspace" {
                    commands.entity(entity).insert((
                        Workspace,
                        bevy::input_focus::tab_navigation::TabGroup::default(),
                    ));
                }
                if spec.scroll {
                    commands.entity(entity).insert(ScrollArea);
                }
            } else if let Some((_, old)) = existing {
                if old.node != spec.node {
                    commands.entity(entity).insert(spec.node.clone());
                }
                if old.color != spec.color {
                    commands.entity(entity).insert(BackgroundColor(spec.color));
                }
                if old.border != spec.border {
                    commands
                        .entity(entity)
                        .insert(BorderColor::all(spec.border));
                }
            }
            match &spec.kind {
                Kind::Text(size) => {
                    commands.entity(entity).insert((
                        Text::new(&spec.label),
                        if spec.key.ends_with("/value") {
                            TextLayout::new(Justify::Center, LineBreak::NoWrap)
                        } else {
                            TextLayout::linebreak(LineBreak::WordOrCharacter)
                        },
                        fonts.text(language, *size),
                        TextColor(spec.ink),
                        Pickable::IGNORE,
                    ));
                }
                Kind::Button(command, enabled) => {
                    commands.entity(entity).insert((
                        widgets::Button,
                        TabIndex(0),
                        ClickCommand(command.clone()),
                    ));
                    if *enabled {
                        commands.entity(entity).remove::<InteractionDisabled>();
                    } else {
                        commands.entity(entity).insert(InteractionDisabled);
                    }
                    if matches!(command, UiCommand::Controls) {
                        if fresh {
                            commands.entity(entity).insert((
                                SettingsControl,
                                Visibility::Hidden,
                                GlobalZIndex(5),
                                BoxShadow::new(
                                    Color::srgba_u8(0, 0, 0, 80),
                                    px(0),
                                    px(3),
                                    px(0),
                                    px(10),
                                ),
                            ));
                            settings_glyph(commands, entity);
                        }
                    } else if fresh {
                        let child = commands
                            .spawn((
                                Text::new(&spec.label),
                                TextLayout::linebreak(LineBreak::WordOrCharacter),
                                fonts.text(language, 13.),
                                TextColor(spec.ink),
                                Pickable::IGNORE,
                            ))
                            .id();
                        commands.entity(entity).add_child(child);
                        if matches!(command, UiCommand::Dropdown(_)) {
                            dropdown_arrow(commands, entity);
                        }
                    }
                }
                Kind::Toggle(command, checked) => {
                    commands.entity(entity).insert((
                        widgets::Checkbox,
                        TabIndex(0),
                        ClickCommand(command.clone()),
                    ));
                    if *checked {
                        commands.entity(entity).insert(Checked);
                    } else {
                        commands.entity(entity).remove::<Checked>();
                    }
                    if fresh {
                        let mark = commands
                            .spawn((
                                ToggleMark,
                                Node {
                                    width: px(16),
                                    height: px(16),
                                    min_width: px(16),
                                    border: UiRect::all(px(1)),
                                    border_radius: BorderRadius::all(px(3)),
                                    ..default()
                                },
                                BorderColor::all(Color::srgb_u8(100, 100, 110)),
                                BackgroundColor(Color::WHITE),
                                Pickable::IGNORE,
                            ))
                            .id();
                        let label = commands
                            .spawn((
                                Text::new(&spec.label),
                                TextLayout::linebreak(LineBreak::WordOrCharacter),
                                fonts.text(language, 13.),
                                TextColor(spec.ink),
                                Pickable::IGNORE,
                            ))
                            .id();
                        commands.entity(entity).add_children(&[mark, label]);
                    }
                }
                Kind::Slider(binding, value, min, max) => {
                    commands.entity(entity).insert((
                        Slider::default(),
                        SliderRange::new(*min, *max),
                        SliderValue(*value),
                        binding.clone(),
                        TabIndex(0),
                    ));
                    if fresh {
                        let track = commands
                            .spawn((
                                Node {
                                    width: percent(100),
                                    height: px(4),
                                    border_radius: BorderRadius::MAX,
                                    ..default()
                                },
                                BackgroundColor(gray(230)),
                                Pickable::IGNORE,
                            ))
                            .id();
                        let thumb = commands
                            .spawn((
                                SliderThumb,
                                Node {
                                    position_type: PositionType::Absolute,
                                    width: px(12),
                                    height: px(16),
                                    top: px(1),
                                    border_radius: BorderRadius::all(px(2)),
                                    border: UiRect::all(px(1)),
                                    ..default()
                                },
                                BackgroundColor(gray(230)),
                                BorderColor::all(gray(105)),
                            ))
                            .id();
                        commands.entity(entity).add_children(&[track, thumb]);
                    }
                }
                Kind::Image(avatar) => {
                    if fresh {
                        commands.entity(entity).insert(ImageNode::default());
                    }
                    if *avatar {
                        commands.entity(entity).insert(AvatarMonitor);
                    } else {
                        commands.entity(entity).insert(CameraMonitor);
                    }
                }
                Kind::Landmarks => {
                    if fresh {
                        commands.entity(entity).insert((
                            ImageNode::default(),
                            LandmarkMonitor,
                            Pickable::IGNORE,
                        ));
                    }
                }
                Kind::Tab(pane) => {
                    if fresh {
                        let child = commands
                            .spawn((
                                Text::new(&spec.label),
                                TextLayout::linebreak(LineBreak::WordOrCharacter),
                                fonts.text(language, 13.),
                                TextColor(spec.ink),
                                Pickable::IGNORE,
                            ))
                            .id();
                        commands.entity(entity).add_child(child);
                    }
                    if spec.color == SELECTION_FILL
                        && let Some((parent, _)) = self.entries.get(&spec.parent)
                    {
                        commands
                            .entity(*parent)
                            .insert(widgets::SelectedTab(Some(entity)));
                    }

                    commands.entity(entity).insert((
                        widgets::Tab,
                        ClickCommand(UiCommand::Action(UiAction::SwitchPane(*pane))),
                    ));
                }
                Kind::Tabs => {
                    commands.entity(entity).insert(widgets::TabList::default());
                }
                Kind::Modal => {
                    commands.entity(entity).insert(widgets::ModalDialog);
                }
                Kind::Popup(anchor) => {
                    commands.entity(entity).insert((
                        widgets::ModalDialog,
                        DropdownPopup(anchor.clone()),
                        BoxShadow::new(Color::srgba_u8(0, 0, 0, 25), px(6), px(10), px(0), px(8)),
                    ));
                }
                Kind::Barrier => {
                    commands
                        .entity(entity)
                        .insert((widgets::ModalDialogBarrier, GlobalZIndex(100)));
                }
                Kind::Container => {}
            }
            self.entries.insert(spec.key.clone(), (entity, spec));
        }
        for (parent, order) in &children {
            if self.children.get(parent) != Some(order)
                && let Some((entity, _)) = self.entries.get(parent)
            {
                commands.entity(*entity).replace_children(order);
            }
        }
        self.children = children;
        self.language = Some(language);
    }
}

fn dropdown_arrow(commands: &mut Commands, button: Entity) {
    commands.entity(button).with_children(|parent| {
        parent.spawn((
            Node {
                flex_shrink: 0.,
                border: UiRect {
                    top: px(5),
                    left: px(5),
                    right: px(5),
                    bottom: px(0),
                },
                ..default()
            },
            BorderColor {
                top: gray(60),
                ..BorderColor::all(Color::NONE)
            },
            Pickable::IGNORE,
        ));
    });
}

fn settings_glyph(commands: &mut Commands, button: Entity) {
    let ink = BackgroundColor(Color::srgba_u8(255, 255, 255, 235));
    commands.entity(button).with_children(|parent| {
        for (dy, dx) in [(-6., -3.), (0., 4.), (6., -5.)] {
            parent.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: px(9.),
                    top: px(18.15 + dy),
                    width: px(20),
                    height: px(1.7),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                ink,
                Pickable::IGNORE,
            ));
            parent.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: px(16.3 + dx),
                    top: px(16.3 + dy),
                    width: px(5.4),
                    height: px(5.4),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                ink,
                Pickable::IGNORE,
            ));
        }
    });
}

// Text children are updated in place. No despawn/respawn on status or language changes.
pub(crate) fn sync_button_labels(
    view: Res<RetainedView>,
    fonts: Res<UiFonts>,
    mut text: Query<(&mut Text, &mut TextFont, &mut TextColor)>,
    children: Query<&Children>,
    mut controls: Query<&mut AccessibilityNode, With<SettingsControl>>,
) {
    if !view.is_changed() {
        return;
    }
    let Some(language) = view.language else {
        return;
    };
    for (entity, spec) in view.entries.values() {
        if !matches!(
            spec.kind,
            Kind::Button(..) | Kind::Tab(..) | Kind::Toggle(..)
        ) {
            continue;
        }
        if let Ok(mut accessible) = controls.get_mut(*entity) {
            accessible.0.set_label(spec.label.clone());
        }
        if let Ok(children) = children.get(*entity) {
            for child in children {
                if let Ok((mut text, mut font, mut ink)) = text.get_mut(*child) {
                    if text.0 != spec.label {
                        text.0.clone_from(&spec.label);
                    }
                    if ink.0 != spec.ink {
                        ink.0 = spec.ink;
                    }
                    let next = fonts.text(language, 13.);
                    if *font != next {
                        *font = next;
                    }
                }
            }
        }
    }
}
pub(crate) fn position_dropdown(
    view: Res<RetainedView>,
    windows: Query<&Window, With<bevy::window::PrimaryWindow>>,
    anchors: Query<(&ComputedNode, &UiGlobalTransform)>,
    mut popups: Query<(&DropdownPopup, &ComputedNode, &mut Node)>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    for (popup, popup_size, mut node) in &mut popups {
        let Some((anchor, _)) = view.entries.get(&popup.0) else {
            continue;
        };
        let Ok((bounds, transform)) = anchors.get(*anchor) else {
            continue;
        };
        let scale = bounds.inverse_scale_factor;
        let center = transform.translation * scale;
        let anchor_size = bounds.size() * scale;
        let popup_height = popup_size.size().y * popup_size.inverse_scale_factor;
        let width = anchor_size.x.max(160.).min(window.width());
        let left = px((center.x - anchor_size.x / 2.).clamp(0., (window.width() - width).max(0.)));
        let below = center.y + anchor_size.y / 2.;
        let top = px(if below + popup_height <= window.height() {
            below
        } else {
            (center.y - anchor_size.y / 2. - popup_height).max(0.)
        });
        if node.left != left || node.top != top || node.width != px(width) {
            node.left = left;
            node.top = top;
            node.width = px(width);
        }
    }
}

pub(crate) fn sync_slider_thumbs(
    sliders: Query<(&SliderValue, &SliderRange, &ComputedNode, &Children)>,
    mut thumbs: Query<&mut Node, With<SliderThumb>>,
) {
    for (value, range, computed, children) in &sliders {
        for child in children {
            if let Ok(mut node) = thumbs.get_mut(*child) {
                let width = computed.size().x * computed.inverse_scale_factor;
                let left = px((width - 12.).max(0.) * range.thumb_position(value.0));
                if node.left != left {
                    node.left = left;
                }
            }
        }
    }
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
    use crate::{
        diagnostics::DiagnosticsSnapshot,
        ui::{shell::UiState, studio},
        ui_model::{Pane, UiViewModel},
    };
    #[derive(Resource)]
    struct Pending(Option<View>, Entity);
    fn render(
        mut commands: Commands,
        mut pending: ResMut<Pending>,
        mut retained: ResMut<RetainedView>,
        fonts: Res<UiFonts>,
    ) {
        if let Some(view) = pending.0.take() {
            retained.apply(&mut commands, view, pending.1, &fonts, UiLanguage::Ja);
        }
    }
    fn app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Font>>()
            .init_resource::<RetainedView>()
            .add_systems(Startup, super::super::fonts::load_fonts)
            .add_systems(Update, (render, sync_button_labels).chain());
        let camera = app.world_mut().spawn_empty().id();
        app.insert_resource(Pending(None, camera));
        app
    }
    fn draw(app: &mut App, vm: &UiViewModel, state: &UiState, width: f32) {
        app.world_mut().resource_mut::<Pending>().0 = Some(studio::view(
            vm,
            state,
            UiLanguage::Ja,
            width,
            900.,
            false,
            &DiagnosticsSnapshot::default(),
            None,
        ));
        app.update();
    }
    #[test]
    fn retained_entities_keep_scroll_and_target_only_the_viewport() {
        let mut app = app();
        let vm = UiViewModel::default();
        let state = UiState::default();
        draw(&mut app, &vm, &state, 1200.);
        let ids = app
            .world()
            .resource::<RetainedView>()
            .entries
            .iter()
            .map(|(key, (entity, _))| (key.clone(), *entity))
            .collect::<BTreeMap<_, _>>();
        let content = app
            .world()
            .resource::<RetainedView>()
            .entity("settings-scroll")
            .unwrap();
        app.world_mut()
            .entity_mut(content)
            .insert(ScrollPosition(Vec2::new(0., 73.)));
        draw(&mut app, &vm, &state, 1200.);
        for (key, entity) in ids {
            assert_eq!(
                app.world().resource::<RetainedView>().entity(&key),
                Some(entity)
            );
        }
        assert_eq!(app.world().get::<ScrollPosition>(content).unwrap().y, 73.);
        let camera = app.world().resource::<Pending>().1;
        let mut roots = app.world_mut().query::<&UiTargetCamera>();
        assert!(roots.iter(app.world()).all(|target| target.0 == camera));
    }
    #[test]
    fn wheel_over_the_avatar_leaves_settings_scroll_unchanged_in_both_layouts() {
        use bevy::input::{
            mouse::{MouseScrollPixelsPerLine, MouseScrollUnit},
            touch::TouchPhase,
        };
        use bevy::picking::{
            backend::HitData,
            events::{Pointer, PointerScroll},
            pointer::{Location, PointerId},
        };

        let mut app = app();
        app.init_resource::<MouseScrollPixelsPerLine>()
            .add_plugins(widgets::ScrollAreaPlugin);
        let window = app.world_mut().spawn(Window::default()).id();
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
        let mut vm = UiViewModel::default();
        vm.avatar.is_ready = true;
        let state = UiState::default();
        for width in [1280., 800.] {
            draw(&mut app, &vm, &state, width);
            let retained = app.world().resource::<RetainedView>();
            let monitor = retained.entity("avatar-image").unwrap();
            let page = retained.entity("settings-scroll").unwrap();
            let mut ancestor = app.world().get::<ChildOf>(monitor);
            while let Some(parent) = ancestor {
                assert!(app.world().get::<ScrollArea>(parent.parent()).is_none());
                ancestor = app.world().get::<ChildOf>(parent.parent());
            }
            assert_eq!(
                app.world().get::<BackgroundColor>(monitor).unwrap().0,
                studio::AVATAR_BACKGROUND
            );
            if width == 1280. {
                assert_eq!(app.world().get::<Node>(page).unwrap().height, px(900.));
            }
            app.world_mut().entity_mut(page).insert((
                ScrollPosition::default(),
                ComputedNode {
                    size: Vec2::splat(200.),
                    content_size: Vec2::new(200., 800.),
                    inverse_scale_factor: 1.,
                    ..default()
                },
            ));
            for unit in [MouseScrollUnit::Line, MouseScrollUnit::Pixel] {
                let scroll = |entity| PointerScroll {
                    entity,
                    pointer: pointer.clone(),
                    unit,
                    x: 0.,
                    y: -1.,
                    hit: HitData::new(window, 0., None, None),
                    phase: TouchPhase::Moved,
                };
                let old = app.world().get::<ScrollPosition>(page).unwrap().y;
                app.world_mut().trigger(scroll(monitor));
                assert_eq!(
                    app.world().get::<ScrollPosition>(page).unwrap().y,
                    old,
                    "{width}, {unit:?}"
                );
                app.world_mut().trigger(scroll(page));
                assert!(
                    app.world().get::<ScrollPosition>(page).unwrap().y > old,
                    "{width}, {unit:?}"
                );
            }
        }
    }

    #[test]
    fn pane_changes_resize_without_replacing_the_workspace_or_camera_preview() {
        let mut app = app();
        let mut vm = UiViewModel::default();
        let state = UiState::default();
        draw(&mut app, &vm, &state, 832.);
        let workspace = app
            .world()
            .resource::<RetainedView>()
            .entity("workspace")
            .unwrap();
        let monitor = app
            .world()
            .resource::<RetainedView>()
            .entity("avatar-image")
            .unwrap();
        assert_eq!(
            app.world().get::<Node>(workspace).unwrap().flex_direction,
            FlexDirection::Row
        );
        vm.pane = Pane::PoseCamera;
        draw(&mut app, &vm, &state, 831.);
        assert_eq!(
            app.world()
                .resource::<RetainedView>()
                .entity("avatar-image"),
            Some(monitor)
        );
        assert_eq!(
            app.world().get::<Node>(workspace).unwrap().flex_direction,
            FlexDirection::Column
        );
        assert!(
            app.world()
                .resource::<RetainedView>()
                .entity("model")
                .is_none()
        );
        assert!(
            app.world()
                .resource::<RetainedView>()
                .entity("preview")
                .is_some()
        );
    }
    #[test]
    fn chinese_buttons_select_distinct_scripts_in_both_layouts() {
        for width in [480., 1280.] {
            for (language, import) in [
                (UiLanguage::Zh, "选择VRM…"),
                (UiLanguage::ZhHant, "選擇 VRM…"),
            ] {
                let view = studio::view(
                    &UiViewModel::default(),
                    &UiState::default(),
                    language,
                    width,
                    600.,
                    false,
                    &DiagnosticsSnapshot::default(),
                    None,
                );
                for (label, target) in [
                    ("简体中文", UiLanguage::Zh),
                    ("繁體中文", UiLanguage::ZhHant),
                ] {
                    assert!(view.specs.iter().any(|spec| {
                        spec.label == label
                            && spec.kind
                                == Kind::Button(
                                    UiCommand::Action(UiAction::SetLanguage(target)),
                                    true,
                                )
                    }));
                }
                assert!(
                    view.specs
                        .iter()
                        .any(|spec| spec.key == "import" && spec.label == import)
                );
            }
        }
    }

    #[test]
    fn all_seven_panes_render_in_every_language_without_implicit_camera_roots() {
        for language in [
            UiLanguage::Ja,
            UiLanguage::En,
            UiLanguage::Ko,
            UiLanguage::Zh,
            UiLanguage::ZhHant,
        ] {
            for pane in [
                Pane::VrmCamera,
                Pane::PoseCamera,
                Pane::ExpressionKeys,
                Pane::NdiOutput,
                Pane::LookingGlassOutput,
                Pane::Diagnostics,
                Pane::OssLicenses,
            ] {
                let vm = UiViewModel { pane, ..default() };
                let view = studio::view(
                    &vm,
                    &UiState::default(),
                    language,
                    832.,
                    600.,
                    false,
                    &DiagnosticsSnapshot::default(),
                    None,
                );
                let keys = view
                    .specs
                    .iter()
                    .map(|s| s.key.as_str())
                    .collect::<BTreeSet<_>>();
                assert_eq!(keys.len(), view.specs.len());
                assert!(view.specs.iter().any(|spec| matches!(
                    &spec.kind,
                    Kind::Button(UiCommand::Link(url), true)
                        if url == "https://github.com/matsuvr/RusTuberV/blob/main/PRIVACY.md"
                )));
                for spec in &view.specs {
                    assert!(spec.parent.is_empty() || keys.contains(spec.parent.as_str()));
                }
                assert_eq!(
                    view.specs
                        .iter()
                        .filter(|s| matches!(s.kind, Kind::Tab(_)))
                        .count(),
                    7
                );
            }
        }
    }
    #[test]
    fn review_import_stays_disabled_until_acceptance() {
        let mut vm = UiViewModel::default();
        vm.avatar_import_review.review = Some(review_fixture());
        for accepted in [false, true] {
            vm.avatar_import_review.accepted = accepted;
            let view = studio::view(
                &vm,
                &UiState::default(),
                UiLanguage::En,
                832.,
                600.,
                false,
                &DiagnosticsSnapshot::default(),
                None,
            );
            let spec = view
                .specs
                .iter()
                .find(|s| s.key == "review-import")
                .unwrap();
            assert!(
                matches!(&spec.kind, Kind::Button(UiCommand::Action(UiAction::AcceptAvatarImportReview), enabled) if *enabled==accepted)
            );
            assert!(
                view.specs
                    .iter()
                    .any(|s| s.key == "review" && matches!(s.kind, Kind::Modal))
            );
        }
    }
    fn review_fixture() -> crate::license_review::VrmLicenseReview {
        crate::license_review::VrmLicenseReview {
            generation: crate::import::VrmGeneration::Vrm1,
            model_name: "Test model".to_string(),
            version: None,
            authors: vec!["Author".to_string()],
            contact_information: None,
            references: Vec::new(),
            avatar_permission: Some("everyone".to_string()),
            allow_violent_usage: Some("false".to_string()),
            allow_sexual_usage: Some("false".to_string()),
            commercial_usage: Some("personalNonProfit".to_string()),
            other_permission_url: None,
            modification_license: Some("prohibited".to_string()),
            license_name: None,
            license_url: None,
            other_license_url: None,
            source_path: std::path::PathBuf::from("model.vrm"),
        }
    }
    #[test]
    fn preview_requires_confirmation_and_uses_one_landmark_node() {
        let vm = UiViewModel {
            pane: Pane::PoseCamera,
            ..default()
        };
        let mut state = UiState::default();
        for (event, visible) in [
            (super::super::privacy::CameraPreviewEvent::Confirm, false),
            (super::super::privacy::CameraPreviewEvent::Request, false),
            (super::super::privacy::CameraPreviewEvent::Confirm, true),
            (super::super::privacy::CameraPreviewEvent::Hide, false),
        ] {
            state.preview_event(event);
            let view = studio::view(
                &vm,
                &state,
                UiLanguage::En,
                1200.,
                900.,
                false,
                &DiagnosticsSnapshot::default(),
                None,
            );
            assert_eq!(
                view.specs
                    .iter()
                    .any(|s| matches!(s.kind, Kind::Image(false))),
                visible
            );
            assert_eq!(
                view.specs
                    .iter()
                    .filter(|s| matches!(s.kind, Kind::Landmarks))
                    .count(),
                usize::from(visible)
            );
        }
    }
}

#[derive(Component)]
pub(crate) struct ToggleMark;
pub(crate) fn sync_widget_style(
    widgets: Query<(&Children, Has<Checked>), With<widgets::Checkbox>>,
    mut marks: Query<&mut BackgroundColor, With<ToggleMark>>,
) {
    for (children, checked) in &widgets {
        for child in children {
            if let Ok(mut color) = marks.get_mut(*child) {
                let next = if checked {
                    Color::srgb_u8(0, 122, 255)
                } else {
                    Color::WHITE
                };
                if color.0 != next {
                    color.0 = next;
                }
            }
        }
    }
}

// Focus and hover outlines do not invalidate layout or the retained view.
pub(crate) fn sync_focus_style(
    focus: Res<bevy::input_focus::InputFocus>,
    visible: Res<bevy::input_focus::InputFocusVisible>,
    mut buttons: Query<
        (
            Entity,
            Has<InteractionDisabled>,
            Has<SettingsControl>,
            &mut BorderColor,
        ),
        With<ClickCommand>,
    >,
) {
    for (entity, disabled, settings, mut border) in &mut buttons {
        let color = if !disabled && visible.0 && focus.get() == Some(entity) {
            Color::srgb_u8(0, 122, 255)
        } else if settings {
            Color::srgba_u8(255, 255, 255, 50)
        } else {
            Color::NONE
        };
        let next = BorderColor::all(color);
        if *border != next {
            *border = next;
        }
    }
}
