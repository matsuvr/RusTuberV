use crate::{settings::UiLanguage, ui_model::ExpressionEntryViewModel};
use vtuber_avatar::{ExpressionAvailability, ExpressionKind};
/// Translates standard presets and keeps the exact runtime ID visible.
pub(super) fn expression_entry_name(entry: &ExpressionEntryViewModel, lang: UiLanguage) -> String {
    // Only expressions classified as standard presets get a translated label.
    // A custom expression that happens to be named `happy` keeps its author
    // string and is never displayed as the standard 喜 label.
    let standard = match entry.kind {
        ExpressionKind::EmotionalPreset | ExpressionKind::Neutral => match entry.id.as_str() {
            "happy" => Some(lang.pick("喜", "Happy", "喜悦", "기쁨")),
            "angry" => Some(lang.pick("怒", "Angry", "愤怒", "분노")),
            "sad" => Some(lang.pick("哀", "Sad", "悲伤", "슬픔")),
            "relaxed" => Some(lang.pick("楽", "Relaxed", "放松", "편안함")),
            "surprised" => Some(lang.pick("驚き", "Surprised", "惊讶", "놀람")),
            "neutral" => Some(lang.pick("通常", "Neutral", "自然", "중립")),
            _ => None,
        },
        ExpressionKind::Custom | ExpressionKind::Tracking => None,
    };
    let base = match standard {
        Some(label) => format!("{label} ({})", entry.id),
        None => entry.source_name.clone(),
    };
    if entry.kind == ExpressionKind::Tracking {
        format!(
            "{} [{}]",
            base,
            lang.pick("追跡用", "Tracking", "跟踪用", "트래킹용")
        )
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
            format!(" — {}", lang.pick("未定義", "Empty", "空定义", "비어 있음"))
        }
        ExpressionAvailability::Unresolved { reason } => format!(
            " — {}: {reason}",
            lang.pick("利用できません", "Unavailable", "不可用", "사용할 수 없음")
        ),
        ExpressionAvailability::Unsupported { reason } => format!(
            " — {}: {reason}",
            lang.pick("利用できません", "Unavailable", "不可用", "사용할 수 없음")
        ),
    }
}
