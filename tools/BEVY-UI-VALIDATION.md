# Bevy UI 移行の開発記録

基点: `main` の `8f268caa621a6696806c586ceaaa729439324649`。2026-12-10 に Linux Cloud / Rust 1.100.1 で検証。

## 実装

- 7 ペイン、VRM 利用条件確認、4 言語、カメラ表示の同意を retained `Node` / Flexbox に移行。`UiViewModel` → view → `UiAction` / `ActionQueue` の境界を維持。
- 安定キーで既存エンティティ・スクロール・フォーカスを保持し、変更した component だけ更新。診断の文字列更新は 4 Hz。静止中は view を組み立て直さない。
- Bevy 0.20.0 の `Button`、`Checkbox`、`Slider`、`TabList` / `Tab`、`ModalDialog` / barrier、`ScrollArea`、`TabNavigationPlugin` を使用。ドロップダウンはスクロール可能な modal と選択ボタンで構成する。テーマはアプリ内で指定し、Feathers 依存は不要。
- 全 UI ルートの `UiTargetCamera` は `AvatarViewportCamera`。`AvatarOutputTarget` と `PreviewState` の既存画像を `ImageNode` で参照し、外部出力用カメラには UI を割り当てない。
- ランドマークは単一の透明な表示用画像へ描画する。ソース連番が変わった場合だけ更新し、500 ms の鮮度判定・同意・ミラーを維持。推論入力を書き換えず、非表示時には表示用画像を消去する。
- `Hovered`、pointer events、`InputFocus` から UI 中立の `CameraPointerInputGate` を更新。物理キーのイベント順序、修飾キー、リピート、ウィンドウフォーカス、modal の Escape 消費を扱う。
- フォントは LINE Seed JP / KR / NotoSansCJKsc の言語優先リスト、weight 400。CJK の折り返し機能を有効化。832 logical px の境界、0.36 秒の `UiTransform` 移動・縮小による表示切替。
- 旧 UI の直接・推移依存、プラグイン、専用 schedule、テクスチャ登録、旧 UI テストを削除。`tracking_replay` の起動経路も同じ標準 UI を使用する。

## API の確認先

Cargo が取得した **0.20.0** のソースとコンパイラで確認した。主な参照先:

- [bevy_ui_widgets](https://docs.rs/bevy_ui_widgets/0.20.0/bevy_ui_widgets/) の button / checkbox / slider / tab / modal / scrollarea / pointer_focus
- [UiTargetCamera](https://docs.rs/bevy_ui/0.20.0/bevy_ui/struct.UiTargetCamera.html)、[UiTransform](https://docs.rs/bevy_ui/0.20.0/bevy_ui/struct.UiTransform.html)、[ImageNode](https://docs.rs/bevy_ui/0.20.0/bevy_ui/widget/struct.ImageNode.html)
- [FontSource](https://docs.rs/bevy_text/0.20.0/bevy_text/enum.FontSource.html)、[bevy_input_focus](https://docs.rs/bevy_input_focus/0.20.0/bevy_input_focus/)、[pointer events](https://docs.rs/bevy_picking/0.20.0/bevy_picking/events/index.html)

## 自動検証

```sh
cargo test --quiet --locked -p vtuber-app -p vtuber-avatar -p vtuber-desktop -p xtask --no-default-features --lib --bins -j 3
cargo clippy --quiet --locked -p vtuber-app -p vtuber-avatar -p vtuber-desktop -p xtask --no-default-features --all-targets -j 3 -- -D warnings
cargo fmt --all --check
cargo tree --quiet --locked --target all
```

- Rust: 753 passed（app 298、avatar 387、desktop 5、xtask 63）。19 件の既存・手動実行用テストは通常実行から除外。
- clippy: exit 0。Linux では既存の macOS 専用 `vtuber-syphon` 依存に Cargo の unused-dependency 警告が残る。Rust / clippy の警告はなし。
- fmt / diff whitespace: 成功。全ターゲットの依存ツリーと lockfile に旧 UI 系パッケージなし。
- retained entity / scroll の維持、831 / 832 境界、7 ペイン × 4 言語、同意前の画像不在、単一ランドマーク node、VRM acceptance の import ゲート、標準ボタンの pointer → language action、checkbox / dropdown、物理キー順序・修飾・リピート・focus・F1 を検査。
- Quint 0.34.0: `preview_consent`, `ui_input`, `review`, `manual_expression` の TLC `safety`、シナリオ、seed 2026 / 12 traces / 25 steps の生成、および Rust の照合テスト 4 件が成功。`tools/verify-quint.ps1` と同じコマンド列を Linux shell で実行した。共通の replay 基盤と既存の契約は変更していない。

```sh
RUSTUBERV_QUINT_TRACES=<trace-directory> cargo test --quiet --locked -p vtuber-app -p vtuber-avatar --no-default-features --lib -j 3 -- --ignored quint_preview_consent quint_ui_input quint_review quint_manual_expression
taskset -c 0,1,2 cargo test --quiet --locked -p vtuber-app --no-default-features --lib benchmark_retained_ui -j 3 -- --ignored --nocapture
```

3 logical CPU に限定した debug の retained UI 更新ベンチは、10,000 回平均 **291.767 µs/update**、エンティティ数 **128** で増加なし。これは view 差分処理と Bevy の更新のみで、GPU 描画・文字組み・推論・外部送信を含まない。60 fps / 30 Hz の実機達成を示す測定ではない。

## 起動経路と未確認範囲

`vtuber-desktop` の実行ファイル `target/debug/RusTuberV` を共有 Linux デスクトップで起動した。Mesa lavapipe で日本語画面、VRM / 姿勢ペイン切替、F1 遷移を確認した。初回確認で右端の余白不足と記号の欠落があり、レイアウトと表示を修正した。

その後、共有画面が `Sky desktop connection closed` / `Browser runtime unavailable` となり、再接続できなかった。最終修正後の目視再確認、言語ボタン操作の実画面での確定、全ペインのスクロール、スライダードラッグ、ファイルピッカーとドロップ、modal、DPI 切替は未完了。標準ボタンのイベント経路は上記テストで確認したが、実画面の確認とは区別する。

NDI を含む標準 feature の `cargo test` も試行したが、`grafton-ndi` が `/usr/share/NDI SDK for Linux/include/Processing.NDI.Lib.h` を見つけられずビルド停止。この環境には NDI SDK / runtime、実カメラ、Looking Glass、Windows / macOS の出力環境がない。NDI / Spout / Syphon / Looking Glass の実送信、実 VRM とカメラによる表示・性能、Windows LLVM / macOS の native build、3 コアでの描画 60 fps / 推論 30 Hz は未確認。`tracking-replay` はコンパイルと既存テストまでで、録画入力・VRM による実行ベンチは未実施。

テスト環境用 Rust と Linux ネイティブライブラリは workspace 内に用意し、推論モデルは manifest のハッシュを照合した。環境ファイルや生成トレース、モデル、ビルド成果物はコミットしない。
