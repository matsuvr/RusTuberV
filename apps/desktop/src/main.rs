//! Desktop entry point for RusTuberV.

#![cfg_attr(windows, windows_subsystem = "windows")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod power;

use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bevy::asset::io::{AssetSourceBuilder, AssetSourceBuilders};
use bevy::diagnostic::{FrameTimeDiagnosticsPlugin, SystemInformationDiagnosticsPlugin};
use bevy::prelude::*;
use vtuber_app::import;
use vtuber_app::inference_runtime::InferenceProjectRoot;
use vtuber_app::orchestrator::Orchestrator;
use vtuber_app::settings::{AppSettings, default_settings_path};
use vtuber_app::tracking_file::{TRACKING_PROFILE_FILE_NAME, load_tracking_profile};
use vtuber_app::ui::UiShellPlugin;
use vtuber_app::{AppRuntimePlugin, configure_execution_schedules};
use vtuber_avatar::{ArmPoseSourceKind, ArmSourceSelection, StartupModelPath, VtuberAvatarPlugin};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Failed to start RusTuberV: {error}");
            #[cfg(target_os = "windows")]
            if let Err(dialog_error) = vtuber_platform::show_error_dialog(
                "RusTuberV — Startup error / 起動エラー",
                &format!(
                    "RusTuberV could not start. / RusTuberVを起動できませんでした。\n\n{error}\n\nSee the user guide: Troubleshooting.\n利用マニュアルの「起動しない場合」を参照してください。"
                ),
            ) {
                eprintln!("Could not display startup error: {dialog_error}");
            }
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug)]
enum StartupError {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    PowerNotifications(std::io::Error),
    MissingModelPath,
    NonUnicodeAssetRoot(PathBuf),
    CreateManagedRoot {
        path: PathBuf,
        source: std::io::Error,
    },
    Tracking {
        path: PathBuf,
        source: vtuber_app::tracking_file::TrackingProfileFileError,
    },
    Settings {
        path: PathBuf,
        source: vtuber_app::settings::SettingsError,
    },
    Import {
        path: PathBuf,
        source: import::ModelImportError,
    },
    LookingGlass(vtuber_app::looking_glass::LookingGlassError),
}

impl fmt::Display for StartupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            Self::PowerNotifications(error) => {
                write!(f, "could not register power notifications: {error}")
            }
            Self::MissingModelPath => f.write_str("--model requires a path"),
            Self::NonUnicodeAssetRoot(path) => {
                write!(f, "asset source root is not valid UTF-8: {path:?}")
            }
            Self::CreateManagedRoot { path, source } => {
                write!(
                    f,
                    "could not create managed asset directory {}: {source}",
                    path.display()
                )
            }
            Self::Tracking { path, source } => write!(
                f,
                "could not load tracking profile {}: {source}",
                path.display()
            ),
            Self::Settings { path, source } => {
                write!(f, "could not load settings {}: {source}", path.display())
            }
            Self::Import { path, source } => {
                write!(f, "could not import CLI model {}: {source}", path.display())
            }
            Self::LookingGlass(error) => {
                write!(f, "could not configure Looking Glass output: {error}")
            }
        }
    }
}

impl std::error::Error for StartupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CreateManagedRoot { source, .. } => Some(source),
            Self::Tracking { source, .. } => Some(source),
            Self::Settings { source, .. } => Some(source),
            Self::Import { source, .. } => Some(source),
            Self::LookingGlass(error) => Some(error),
            Self::MissingModelPath | Self::NonUnicodeAssetRoot(_) => None,
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            Self::PowerNotifications(error) => Some(error),
        }
    }
}

#[cfg(target_os = "macos")]
fn enable_window_blur(
    _: bevy::ecs::system::NonSendMarker,
    primary: Single<Entity, With<bevy::window::PrimaryWindow>>,
) {
    bevy::winit::WINIT_WINDOWS.with_borrow(|windows| {
        if let Some(window) = windows.get_window(*primary) {
            window.set_blur(true);
        }
    });
}

fn run() -> Result<(), StartupError> {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    let _power_notifications =
        vtuber_platform::PowerNotifications::new().map_err(StartupError::PowerNotifications)?;
    let model_path = parse_model_arg(std::env::args_os().skip(1))?;
    let managed_root = managed_asset_root();
    std::fs::create_dir_all(&managed_root).map_err(|source| StartupError::CreateManagedRoot {
        path: managed_root.clone(),
        source,
    })?;

    // User-tunable tracking distribution: a missing file is seeded with the
    // generated template so every knob is visible for editing.
    let tracking_path = resource_root().join(TRACKING_PROFILE_FILE_NAME);
    let tracking =
        load_tracking_profile(&tracking_path).map_err(|source| StartupError::Tracking {
            path: tracking_path,
            source,
        })?;

    // An unreadable, malformed, or newer settings document is reported instead
    // of being replaced with the current defaults.
    let settings = match default_settings_path() {
        Some(path) => {
            AppSettings::load(&path).map_err(|source| StartupError::Settings { path, source })?
        }
        None => AppSettings::default(),
    };

    // Import CLI model through the managed asset source so that the same
    // `user://avatars/<sha256>/model.vrm` path invariant is used.
    let startup_model = model_path
        .map(|path| {
            import::import_vrm(&path, &managed_root, import::DEFAULT_SIZE_LIMIT)
                .map_err(|source| StartupError::Import { path, source })
        })
        .transpose()?;

    // Register the `user` asset source BEFORE DefaultPlugins so that
    // `user://avatars/<sha256>/model.vrm` resolves to
    // `<managed_root>/avatars/<sha256>/model.vrm`.
    let mut sources = AssetSourceBuilders::default();
    sources.insert(
        "user",
        AssetSourceBuilder::platform_default(asset_source_root(&managed_root)?, None),
    );

    // Keep one worker in each Bevy pool within the three-core CPU budget.
    // Windows may report every host CPU even under a restricted process affinity.
    let pools = bevy::app::TaskPoolOptions {
        max_total_threads: 3,
        ..default()
    };
    let plugins = DefaultPlugins.set(bevy::app::TaskPoolPlugin {
        task_pool_options: pools,
    });
    // Metal surface creation/acquisition accesses NSView/NSWindow. Keep it on
    // the macOS main thread alongside the sleep/wake notifications.
    #[cfg(target_os = "macos")]
    let plugins = plugins
        .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
        .set(WindowPlugin {
            primary_window: Some(Window {
                transparent: true,
                composite_alpha_mode: bevy::window::CompositeAlphaMode::PostMultiplied,
                ..default()
            }),
            ..default()
        });
    let mut app = App::new();
    app.insert_resource(sources)
        // Avatar output must keep its cadence while OBS or another app has focus.
        // Window presentation still follows the existing VSync setting.
        .insert_resource(bevy::winit::WinitSettings::continuous())
        .add_plugins(plugins)
        .add_plugins((
            FrameTimeDiagnosticsPlugin::default(),
            SystemInformationDiagnosticsPlugin,
        ))
        .add_plugins(VtuberAvatarPlugin)
        .insert_resource(tracking.body)
        .insert_resource(ArmSourceSelection {
            // The hips-relative virtual-hand source is the documented default
            // authority (arm_pipeline.rs); the enum's `#[default]` names the
            // fallback-only static pose, which must not win at startup.
            mode: ArmPoseSourceKind::VirtualHandAnchor,
            profile: tracking.arm,
        })
        .insert_resource(settings)
        .insert_resource(InferenceProjectRoot(resource_root()))
        .insert_resource(Orchestrator::new(managed_root))
        .add_plugins(AppRuntimePlugin)
        .add_plugins(UiShellPlugin);

    #[cfg(target_os = "macos")]
    app.add_systems(Startup, enable_window_blur);

    configure_execution_schedules(&mut app);

    vtuber_app::looking_glass::configure(&mut app, std::env::args_os().skip(1))
        .map_err(StartupError::LookingGlass)?;
    power::configure(&mut app);

    if let Some(imported) = startup_model {
        app.insert_resource(StartupModelPath(Some(imported.id.clone())));
        app.world_mut()
            .resource_mut::<Orchestrator>()
            .queue_imported_model(imported);
    }

    // Dev-only synthetic tracking: generates AvatarControlFrame values from
    // sine waves so the avatar apply path can be verified without a camera.
    #[cfg(feature = "dev-synthetic-input")]
    {
        // AppRuntimePlugin installs this source once, after the tracking bridge.
        bevy::log::warn!("dev-synthetic-input enabled: using synthetic tracking source");
    }

    app.run();
    Ok(())
}

/// Locates packaged model resources without depending on the process cwd.
fn resource_root() -> PathBuf {
    let mut candidates = Vec::new();
    if let Ok(executable) = std::env::current_exe()
        && let Some(parent) = executable.parent()
    {
        candidates.push(parent.to_path_buf());
        candidates.push(parent.join("resources"));
        #[cfg(target_os = "macos")]
        candidates.push(parent.join("../Resources"));
    }
    if let Ok(current_dir) = std::env::current_dir() {
        candidates.push(current_dir);
    }
    candidates
        .into_iter()
        .find(|root| root.join("assets/models/manifest.toml").is_file())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Returns the application-managed asset root directory.
///
/// On Windows this is `%APPDATA%\RusTuberV`. Falls back to
/// `.vtuber` in the current directory when the platform directories
/// crate cannot determine a suitable location.
fn managed_asset_root() -> PathBuf {
    if let Some(proj_dirs) = directories::ProjectDirs::from("", "", "RusTuberV") {
        proj_dirs.data_dir().to_path_buf()
    } else {
        PathBuf::from(".vtuber")
    }
}

/// Parses the optional `--model <path>` command-line argument.
///
/// Accepts both absolute paths and paths relative to the workspace root.
/// When omitted, no default model is loaded.
fn parse_model_arg(
    args: impl IntoIterator<Item = OsString>,
) -> Result<Option<PathBuf>, StartupError> {
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if arg == "--model" {
            return args
                .next()
                .map(PathBuf::from)
                .map(Some)
                .ok_or(StartupError::MissingModelPath);
        }
    }
    Ok(None)
}

/// Bevy's platform asset source requires UTF-8; preserve OS paths until this boundary.
fn asset_source_root(path: &Path) -> Result<&str, StartupError> {
    path.to_str()
        .ok_or_else(|| StartupError::NonUnicodeAssetRoot(path.to_path_buf()))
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
    use std::error::Error;

    #[test]
    fn model_argument_is_optional_and_unrelated_arguments_are_unchanged() {
        assert_eq!(parse_model_arg([]).unwrap(), None);
        assert_eq!(parse_model_arg([OsString::from("--other")]).unwrap(), None);
        assert_eq!(
            parse_model_arg(["--other", "--model", "モデル.vrm"].map(OsString::from)).unwrap(),
            Some(PathBuf::from("モデル.vrm"))
        );
        assert!(matches!(
            parse_model_arg([OsString::from("--model")]),
            Err(StartupError::MissingModelPath)
        ));
    }

    #[test]
    fn startup_error_preserves_the_io_cause() {
        let error = StartupError::CreateManagedRoot {
            path: PathBuf::from("C:/利用者/RusTuberV"),
            source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
        };
        assert!(error.to_string().contains("C:/利用者/RusTuberV"));
        assert!(
            error
                .source()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .is_some()
        );
    }

    #[test]
    fn configuration_errors_identify_the_file_and_schema() {
        let settings = StartupError::Settings {
            path: PathBuf::from("C:/利用者/RusTuberV/settings.toml"),
            source: vtuber_app::settings::SettingsError::UnsupportedSchema { version: 999 },
        };
        let tracking = StartupError::Tracking {
            path: PathBuf::from("C:/アプリ/tracking_profile.toml"),
            source: vtuber_app::tracking_file::TrackingProfileFileError::UnsupportedSchema {
                version: 999,
            },
        };
        for (error, path) in [
            (settings, "C:/利用者/RusTuberV/settings.toml"),
            (tracking, "C:/アプリ/tracking_profile.toml"),
        ] {
            let message = error.to_string();
            assert!(message.contains(path));
            assert!(message.contains("999"));
            assert!(error.source().is_some());
        }
    }

    #[cfg(unix)]
    #[test]
    fn os_model_path_is_preserved_and_utf8_only_asset_boundary_rejects_it() {
        use std::os::unix::ffi::OsStringExt;
        let path = PathBuf::from(OsString::from_vec(vec![b'a', 0xff, b'b']));
        let parsed =
            parse_model_arg([OsString::from("--model"), path.clone().into_os_string()]).unwrap();
        assert_eq!(parsed, Some(path.clone()));
        assert!(
            matches!(asset_source_root(&path), Err(StartupError::NonUnicodeAssetRoot(rejected)) if rejected == path)
        );
    }
}
