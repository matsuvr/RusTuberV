use super::i18n::t;
use crate::{settings::UiLanguage, ui_model::ExpressionEntryViewModel};
use vtuber_avatar::{ExpressionAvailability, ExpressionKind};
/// Translates standard presets and keeps the exact runtime ID visible.
pub(super) fn expression_entry_name(entry: &ExpressionEntryViewModel, lang: UiLanguage) -> String {
    // Only expressions classified as standard presets get a translated label.
    // A custom expression that happens to be named `happy` keeps its author
    // string and is never displayed as the standard 喜 label.
    let standard = match entry.kind {
        ExpressionKind::EmotionalPreset | ExpressionKind::Neutral => match entry.id.as_str() {
            "happy" => Some(t(lang, "Happy")),
            "angry" => Some(t(lang, "Angry")),
            "sad" => Some(t(lang, "Sad")),
            "relaxed" => Some(t(lang, "Relaxed")),
            "surprised" => Some(t(lang, "Surprised")),
            "neutral" => Some(t(lang, "Neutral")),
            _ => None,
        },
        ExpressionKind::Custom | ExpressionKind::Tracking => None,
    };
    let base = match standard {
        Some(label) => format!("{label} ({})", entry.id),
        None => entry.source_name.clone(),
    };
    if entry.kind == ExpressionKind::Tracking {
        format!("{} [{}]", base, t(lang, "Tracking"))
    } else {
        base
    }
}

/// Describes availability as a disabled-candidate suffix.
pub(super) fn expression_availability_suffix(
    availability: &ExpressionAvailability,
    lang: UiLanguage,
) -> String {
    match availability {
        ExpressionAvailability::Ready => String::new(),
        ExpressionAvailability::Empty => {
            format!(" — {}", t(lang, "Empty"))
        }
        ExpressionAvailability::Unresolved { reason }
        | ExpressionAvailability::Unsupported { reason } => {
            format!(" — {}: {reason}", t(lang, "Unavailable"))
        }
    }
}
