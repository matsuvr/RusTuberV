//! Maps domain errors to localized user-facing summaries.
//! Technical backend details retain their original text.

use bevy::prelude::*;

use crate::actions::UiAction;
use crate::settings::UiLanguage;

/// A user-facing error presentation.
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorPresentation {
    /// Stable technical error code.
    pub code: &'static str,
    /// Localized summary.
    pub user_message: String,
    /// Suggested recovery actions.
    pub suggested_actions: Vec<UiAction>,
}

/// Present a domain error in the selected language.
#[must_use]
pub fn present_error(
    error: &crate::orchestrator::OrchestratorError,
    language: UiLanguage,
) -> ErrorPresentation {
    use crate::orchestrator::OrchestratorError;
    let message =
        |ja: &'static str,
         en: &'static str,
         zh: &'static str,
         zh_hant: &'static str,
         ko: &'static str| { language.pick(ja, en, zh, zh_hant, ko).to_string() };
    match error {
        OrchestratorError::FileDialogFailed(detail) => ErrorPresentation {
            code: "FILE_DIALOG_FAILED",
            user_message: format!(
                "{}: {detail}",
                language.pick(
                    "ファイル選択に失敗しました",
                    "File selection failed",
                    "文件选择失败",
                    "選取檔案失敗",
                    "파일 선택에 실패했습니다",
                )
            ),
            suggested_actions: vec![UiAction::DismissError],
        },
        OrchestratorError::ImportFailed(detail) => ErrorPresentation {
            code: "IMPORT_FAILED",
            user_message: format!(
                "{}: {detail}",
                language.pick(
                    "モデルを読み込めませんでした",
                    "Could not import model",
                    "无法加载模型",
                    "無法載入模型",
                    "모델을 불러오지 못했습니다"
                )
            ),
            suggested_actions: vec![UiAction::DismissError],
        },
        OrchestratorError::NoCameraSelected => ErrorPresentation {
            code: "NO_CAMERA",
            user_message: message(
                "カメラを選択してください。",
                "Please select a camera.",
                "请选择摄像头。",
                "請選擇攝影機。",
                "카메라를 선택하세요.",
            ),
            suggested_actions: vec![UiAction::RefreshCameras, UiAction::DismissError],
        },
        OrchestratorError::NoAvatarLoaded => ErrorPresentation {
            code: "NO_AVATAR",
            user_message: message(
                "アバターを読み込んでください。",
                "Please import an avatar.",
                "请加载虚拟形象。",
                "請載入虛擬角色。",
                "아바타를 불러오세요.",
            ),
            suggested_actions: vec![UiAction::DismissError],
        },
        OrchestratorError::AvatarLoadRejected(detail) => ErrorPresentation {
            code: "AVATAR_LOAD_REJECTED",
            user_message: format!(
                "{}: {detail}",
                message(
                    "アバターを読み込めませんでした。モデルを確認して再試行してください。",
                    "The avatar could not be loaded. Check the model and try again.",
                    "无法加载虚拟形象。请检查模型后重试。",
                    "無法載入虛擬角色。請檢查模型後再試一次。",
                    "아바타를 불러오지 못했습니다. 모델을 확인하고 다시 시도하세요.",
                )
            ),
            suggested_actions: vec![UiAction::RetryAfterError, UiAction::DismissError],
        },
        OrchestratorError::AvatarLifecycleFailed(detail) => ErrorPresentation {
            code: "AVATAR_LIFECYCLE_FAILED",
            user_message: format!(
                "{}: {detail}",
                message(
                    "アバターを読み込めませんでした",
                    "The avatar failed during loading or binding. Try again.",
                    "虚拟形象加载或绑定失败，请重试。",
                    "虛擬角色載入或綁定失敗，請再試一次。",
                    "아바타를 불러오거나 바인딩하는 중 실패했습니다. 다시 시도하세요.",
                )
            ),
            suggested_actions: vec![UiAction::RetryAfterError, UiAction::DismissError],
        },
        OrchestratorError::ArmPoseSettingsFailed(_) => ErrorPresentation {
            code: "ARM_POSE_SETTINGS_FAILED",
            user_message: message(
                "設定を保存できませんでした。",
                "The setting could not be saved.",
                "无法保存设置。",
                "無法儲存設定。",
                "설정을 저장하지 못했습니다.",
            ),
            suggested_actions: vec![UiAction::DismissError],
        },
        OrchestratorError::ExpressionSettingsFailed(_) => ErrorPresentation {
            code: "EXPRESSION_SETTINGS_FAILED",
            user_message: message(
                "表情キーの設定を保存できませんでした。以前の割り当てを維持します。",
                "The expression key bindings could not be saved. The previous assignment is kept.",
                "无法保存表情按键设置。将保留之前的分配。",
                "無法儲存表情按鍵設定。將保留原有的按鍵設定。",
                "표정 키 설정을 저장하지 못했습니다. 이전 할당을 유지합니다.",
            ),
            suggested_actions: vec![UiAction::DismissError],
        },
        OrchestratorError::LicenseReviewFailed(detail) => ErrorPresentation {
            code: "LICENSE_REVIEW_FAILED",
            user_message: format!(
                "{}: {detail}",
                language.pick(
                    "ライセンス情報を確認できないため、この VRM は読み込めません",
                    "This VRM cannot be imported because its license could not be reviewed",
                    "无法确认许可信息，因此不能加载该 VRM",
                    "無法確認授權資訊，因此無法載入此 VRM",
                    "라이선스 정보를 확인할 수 없어 이 VRM을 불러올 수 없습니다"
                )
            ),
            suggested_actions: vec![UiAction::DismissError],
        },
        OrchestratorError::CameraFailed(detail) => ErrorPresentation {
            code: "CAMERA_FAILED",
            user_message: format!(
                "{}\n{detail}",
                message(
                    "カメラを開始できなかったか、切断されました。",
                    "The camera could not be started or was disconnected.",
                    "无法启动摄像头，或摄像头已断开连接。",
                    "無法啟動攝影機，或攝影機已中斷連線。",
                    "카메라를 시작하지 못했거나 연결이 끊겼습니다.",
                )
            ),
            suggested_actions: vec![UiAction::RefreshCameras, UiAction::DismissError],
        },
        OrchestratorError::InferenceFailed(_) => ErrorPresentation {
            code: "INFERENCE_FAILED",
            user_message: message(
                "顔トラッキングモデルの読み込みまたは実行に失敗しました。",
                "The face tracking model failed to load or run.",
                "面部跟踪模型加载或运行失败。",
                "臉部追蹤模型載入或執行失敗。",
                "얼굴 트래킹 모델을 불러오거나 실행하는 데 실패했습니다.",
            ),
            suggested_actions: vec![UiAction::RetryAfterError, UiAction::DismissError],
        },
        OrchestratorError::PoseInferenceFailed(detail) => ErrorPresentation {
            code: "POSE_INFERENCE_FAILED",
            user_message: format!(
                "{}: {detail}",
                message(
                    "腕トラッキングの開始・モデル読み込み・実行に失敗しました。再試行するには腕トラッキングをオフにしてからオンにしてください。",
                    "Arm tracking failed to start, load its model, or run. To retry, turn arm tracking off and then on again.",
                    "手臂追踪启动、模型加载或运行失败。要重试，请先关闭手臂追踪，然后重新打开。",
                    "手臂追蹤啟動、模型載入或執行失敗。如要重試，請先關閉手臂追蹤，再重新開啟。",
                    "팔 추적을 시작하거나 모델을 불러오거나 실행하는 데 실패했습니다. 다시 시도하려면 팔 추적을 껐다가 다시 켜세요.",
                )
            ),
            suggested_actions: vec![UiAction::DismissError],
        },
    }
}

/// Tracks the currently presented error, including language changes.
#[derive(Resource, Debug, Default)]
pub struct ErrorPresenter {
    current: Option<ErrorPresentation>,
}
impl ErrorPresenter {
    /// Returns true when a different presentation replaces the current one.
    pub fn update(
        &mut self,
        error: Option<&crate::orchestrator::OrchestratorError>,
        language: UiLanguage,
    ) -> bool {
        match error {
            Some(error) => {
                let presentation = present_error(error, language);
                if self.current.as_ref() == Some(&presentation) {
                    return false;
                }
                self.current = Some(presentation);
                true
            }
            None => {
                self.current = None;
                false
            }
        }
    }
    /// Current presentation.
    #[must_use]
    pub fn current(&self) -> Option<&ErrorPresentation> {
        self.current.as_ref()
    }
    /// Dismiss the presentation.
    pub fn dismiss(&mut self) {
        self.current = None;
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
    use crate::orchestrator::OrchestratorError;
    #[test]
    fn error_presenter_no_error() {
        let mut presenter = ErrorPresenter::default();
        assert!(!presenter.update(None, UiLanguage::Ja));
        assert!(presenter.current().is_none());
    }
    #[test]
    fn error_presenter_new_error() {
        let mut presenter = ErrorPresenter::default();
        assert!(presenter.update(Some(&OrchestratorError::NoCameraSelected), UiLanguage::Ja));
        assert_eq!(presenter.current().unwrap().code, "NO_CAMERA");
    }
    #[test]
    fn error_presenter_same_error_not_re_presented() {
        let mut presenter = ErrorPresenter::default();
        let error = OrchestratorError::NoCameraSelected;
        assert!(presenter.update(Some(&error), UiLanguage::Ja));
        assert!(!presenter.update(Some(&error), UiLanguage::Ja));
    }
    #[test]
    fn error_presenter_language_switch_re_presents() {
        let mut presenter = ErrorPresenter::default();
        let error = OrchestratorError::NoCameraSelected;
        for language in [
            UiLanguage::Ja,
            UiLanguage::En,
            UiLanguage::Zh,
            UiLanguage::ZhHant,
            UiLanguage::Ko,
        ] {
            assert!(presenter.update(Some(&error), language));
            assert!(!presenter.update(Some(&error), language));
            assert!(!presenter.current().unwrap().user_message.is_empty());
        }
    }
    #[test]
    fn error_presenter_different_error_re_presented() {
        let mut presenter = ErrorPresenter::default();
        assert!(presenter.update(Some(&OrchestratorError::NoCameraSelected), UiLanguage::Ja));
        assert!(presenter.update(Some(&OrchestratorError::NoAvatarLoaded), UiLanguage::Ja));
        assert_eq!(presenter.current().unwrap().code, "NO_AVATAR");
    }
    #[test]
    fn error_presenter_dismiss() {
        let mut presenter = ErrorPresenter::default();
        presenter.update(Some(&OrchestratorError::NoCameraSelected), UiLanguage::Ja);
        presenter.dismiss();
        assert!(presenter.current().is_none());
    }
    #[test]
    fn present_error_defaults_to_japanese_and_keeps_detail() {
        let presentation = present_error(
            &OrchestratorError::ImportFailed("bad file".to_owned()),
            UiLanguage::Ja,
        );
        assert_eq!(presentation.code, "IMPORT_FAILED");
        assert!(
            presentation
                .user_message
                .starts_with("モデルを読み込めませんでした")
        );
        assert!(presentation.user_message.contains("bad file"));
        assert!(
            presentation
                .suggested_actions
                .contains(&UiAction::DismissError)
        );
    }
    #[test]
    fn runtime_load_failures_show_the_reason() {
        for error in [
            OrchestratorError::AvatarLifecycleFailed("invalid head transform".into()),
            OrchestratorError::AvatarLoadRejected("invalid head transform".into()),
        ] {
            let presentation = present_error(&error, UiLanguage::Ja);
            assert!(presentation.user_message.contains("読み込めませんでした"));
            assert!(presentation.user_message.contains("invalid head transform"));
        }
    }
    #[test]
    fn present_error_no_camera_has_refresh() {
        let presentation = present_error(&OrchestratorError::NoCameraSelected, UiLanguage::En);
        assert!(
            presentation
                .suggested_actions
                .contains(&UiAction::RefreshCameras)
        );
        assert!(
            presentation
                .user_message
                .starts_with("Please select a camera")
        );
    }

    #[test]
    fn camera_error_preserves_backend_detail_in_every_language() {
        let error = OrchestratorError::CameraFailed("OpenFailed: 0x80070005".into());
        for language in [
            UiLanguage::Ja,
            UiLanguage::En,
            UiLanguage::Zh,
            UiLanguage::ZhHant,
            UiLanguage::Ko,
        ] {
            assert!(
                present_error(&error, language)
                    .user_message
                    .contains("OpenFailed: 0x80070005")
            );
        }
    }
    #[test]
    fn present_error_pose_failure_names_arm_tracking_in_every_language() {
        let error = OrchestratorError::PoseInferenceFailed("resource exhausted".to_owned());
        let summaries = [
            UiLanguage::Ja,
            UiLanguage::En,
            UiLanguage::Zh,
            UiLanguage::ZhHant,
            UiLanguage::Ko,
        ]
        .map(|language| {
            let presentation = present_error(&error, language);
            assert_eq!(presentation.code, "POSE_INFERENCE_FAILED");
            assert_eq!(presentation.suggested_actions, vec![UiAction::DismissError]);
            assert!(presentation.user_message.contains("resource exhausted"));
            presentation.user_message
        });
        assert!(summaries[0].contains("腕トラッキングをオフにしてからオンにしてください"));
        assert!(summaries[1].contains("turn arm tracking off and then on again"));
        assert!(summaries[2].contains("先关闭手臂追踪，然后重新打开"));
        assert!(summaries[3].contains("先關閉手臂追蹤，再重新開啟"));
        assert!(summaries[4].contains("팔 추적을 껐다가 다시 켜세요"));
    }
}
