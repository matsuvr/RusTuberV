//! Retained Bevy studio UI. Domain state is read through snapshots; changes use actions.
pub mod file_dialog;
mod fonts;
mod input;
mod privacy;
pub mod shell;
mod studio;
mod widgets;
pub use shell::{UiShellPlugin, UiState};
mod expression_labels;
mod i18n;
mod landmarks;
