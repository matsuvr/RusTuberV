# 配布の作成と確認

配布は各OSのローカル環境で作成する。開発環境・推論モデルの準備は
[README](../README.md)を参照。ビルド中から梱包終了まではソース、コンパイラ、
SDKを変更しない。公開時にはコミット済みのソースを使い、配布ファイルとSHA-256を一組で扱う。

## Windows x64

[MSYS2 CLANG64環境](WINDOWS-LLVM.md)を準備する。

```powershell
.\tools\package-windows.ps1 -Version 0.2.3
```

この処理は指定NDI SDKとMSYS2 CLANG64で x86_64-pc-windows-gnullvm 向けの既定機能をビルドし、
`target/llvm/x86_64-pc-windows-gnullvm/release`の実行ファイルを梱包する。
LLVMの`libunwind.dll`とそのライセンス、MinGW-w64 CRTの通知も同梱する。
MSYS2が標準パス以外にある場合は`-MsysRoot`を指定する。
BUILD-INFO.txtにはビルド時のコミット、未コミット変更の有無、rustc、
ビルド完了時刻と同梱実行ファイルのSHA-256を記録する。
同名の出力フォルダーがある場合は停止するため、既存配布物を上書きしない。

### MSIXインストーラー

[Windows SDK](https://developer.microsoft.com/windows/downloads/windows-sdk/)をインストールする。
別のSDKを使う場合は、`MakeAppx.exe` が入ったx64フォルダーを `-WindowsSdkBin` に指定する。

Microsoft Storeへの提出には次のコマンドを使う。Storeが認定後に署名する。

```powershell
.\tools\package-windows.ps1 -Version 0.2.8 -Installer
```

`release/win-RusTuberV-0.2.8-x64.msix` をPartner Centerにアップロードする。
通常版はSpout2がOBSと名前付き共有メモリやミューテックスを共有するため、
申請オプションで `runFullTrust` の用途を説明する。
Store登録情報の各言語に説明とスクリーンショットを登録する。

Store外で直接配布する場合は、配布先のWindowsが信頼するコード署名証明書を
秘密鍵付きで `Cert:\CurrentUser\My` に用意し、`SignTool.exe` を含むSDKを使う。

```powershell
.\tools\package-windows.ps1 -Version 0.2.8 -Installer `
    -SigningCertificateThumbprint '<コード署名証明書の拇印>' `
    -TimestampUrl 'http://timestamp.digicert.com'
```

署名した `release/win-RusTuberV-0.2.8-x64.msix` と対応する `.msix.sha256` を公開する。
Windows 10 バージョン1809以降またはWindows 11のx64版で、`.msix` を開いてインストールすると、
スタートメニューに「RusTuberV」が追加される。
リリース説明から[同梱ランタイムの利用条件](windows-runtime-terms.txt)を案内する。

パッケージのPublisherには証明書のSubjectを設定する。既存のMSIXを更新できるよう、
更新版は同じSubjectの証明書で署名し、バージョンを上げる。
公開前は生成したMSIXの署名と、配布先と同じ信頼設定のWindowsでのインストール、
スタートメニューからの起動、アンインストールを確認する。

## Mac App Store

[macOS のビルド手順](BUILDING.md#macosでのビルド)でローカル確認する。
Xcode の Settings → Apple Accounts で Apple Developer Program のチームを確認する。
`TEAM_ID` は Apple Developer の Membership details にある10文字の Team ID に置き換える。

```bash
export NDI_SDK_DIR="/Library/NDI SDK for Apple"
export DEVELOPMENT_TEAM="TEAM_ID"
export BUILD_NUMBER=3
bash tools/build-macos.sh
open release/RusTuberV-1.0.0-3.xcarchive
```

[ビルドスクリプト](build-macos.sh)は Cargo からバージョンを取得し、Xcode の自動署名で
`release/RusTuberV-<version>-<build>.xcarchive` を作成する。
再提出時は `BUILD_NUMBER` を増やす。チーム未指定で作成した `target` 内の確認用アーカイブは提出に使用しない。

1. [App Store Connect](https://appstoreconnect.apple.com/apps) で macOS アプリを登録する。
   Bundle ID は `io.github.matsuvr.RusTuberV`。登録済みの場合は既存レコードを使う。
2. Xcode Organizer で該当のアーカイブを選び、Validate App を実行する。
   Distribute App → App Store Connect でチームと署名を確認し、アップロードする。
3. [掲載情報と審査メモ](MAC-APP-STORE.md)を使い、無料価格、公開地域、年齢区分、プライバシー、
   暗号化の申告、利用条件、連絡先、画面写真を設定する。
   App Review Information の Notes に「App Review Notes」の NDI 接続手順までを記入する。
   着信接続の指摘には App Review のメッセージにも返信し、処理済みの新しいビルドを選んで審査に提出する。

## 提出前の確認

- ストア向けの構成で起動し、VRM のファイル選択、利用条件の表示、保存、再起動を確認する。
- カメラへのアクセス許可と拒否、顔、腕、手の追従、表情キー、背景透過を確認する。
- NDI と、Windows の Spout2 または Mac の Syphon を開始し、受信アプリで映像と停止を確認する。
- 同梱する NDI SDK の利用条件と [NDI の配布要件](https://docs.ndi.video/all/developing-with-ndi/sdk/software-distribution) を確認する。
  [Windows](windows-runtime-terms.txt) と [Mac](macos-runtime-terms.txt) のランタイム条項を配布時の使用許諾に反映する。

## Windows 配布ZIPに対応した短い確認記録

開発用実行ファイルではなく、配布ZIPを別フォルダーに展開したものを使う。
公開後に確認する場合は公開アセットを取得し直してSHA-256を照合する。
同じZIPについて以下を記録し、未実施の欄は未確認とする。長時間のカメラ待機は不要。

- リリースURL、ZIP名、ZIPのSHA-256、BUILD-INFO.txt、確認日。
- OSバージョン、CPU/GPU、カメラ、使用VRMの形式・モデル、OBS/DistroAVの版。
- 起動 → VRM読込 → カメラ追従 → OBSでNDI受信 → NDI停止 → 通常終了の結果。
- Windowsの起動エラー確認は別のテスト用設定で行う。壊れたTOML・非対応スキーマで
  原因とパスを表示し、終了後もファイル内容が保持されることを確認する。
- 実施していないOS、VRM、カメラ、OBS、Looking Glassなどの範囲。

v0.1.0の過去の実行確認範囲は[公開リリース説明](https://github.com/matsuvr/RusTuberV/releases/tag/v0.1.0)
を参照。ZIPのハッシュ一致・内容確認や空フレーム推論を、実カメラ追従やOBS受信の成功とは扱わない。

2026-10-14のZIP照合・Windows起動・起動エラー通知の確認結果は
[検証記録](RELEASE-VALIDATION-2026-10-14.md)を参照。
