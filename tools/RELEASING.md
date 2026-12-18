# ストアへの提出

RusTuberV は Microsoft Store と Mac App Store で無料配布する。
[ビルド環境と推論モデル](BUILDING.md)を用意し、各OSで同じソースから作成する。
提出時にはコミット、アプリのバージョン、ビルド番号を記録する。
プライバシーポリシーは [PRIVACY.md](https://github.com/matsuvr/RusTuberV/blob/main/PRIVACY.md) を使用する。

## Microsoft Store

[MSYS2 CLANG64](WINDOWS-LLVM.md)、NDI Standard SDK、[Windows SDK](https://developer.microsoft.com/windows/downloads/windows-sdk/) をインストールする。
リポジトリのルートから Cargo.toml のバージョンを指定する。

```powershell
.\tools\package-windows.ps1 -Version 1.0.1
```

MSYS2、NDI SDK、MakeAppx.exe の配置が標準と異なる場合は、それぞれ
`-MsysRoot`、`-NdiSdk`、`-WindowsSdkBin` でディレクトリを指定する。
[パッケージスクリプト](package-windows.ps1)は LLVM ビルドを実行し、
[Store の ID と Publisher](windows-installer.appxmanifest) を維持した MSIX を作成する。
[Microsoft Store の採番規則](https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/package-version-numbering?pivots=store-installer-msix)に合わせ、
MSIX のメジャー番号はアプリのメジャー番号に 1 を足し、第 4 要素は 0 に固定する。
アプリ `1.0.1` の場合、MSIX は `2.0.1.0` になる。更新時は Partner Center の前回の番号を上回ることを確認する。

`release/win-RusTuberV-1.0.1-x64.msix` を Partner Center に登録する。
署名は Store が行う。申請オプションには、Spout2 が OBS と名前付き共有メモリや
ミューテックスを共有するために `runFullTrust` を使うことを記載する。
価格を無料に設定し、各言語の説明とスクリーンショットを登録する。

## Mac App Store

[macOS のビルド手順](BUILDING.md#macosでのビルド)でローカル確認する。
Xcode の Settings → Apple Accounts で Apple Developer Program のチームを確認する。
`TEAM_ID` は Apple Developer の Membership details にある10文字の Team ID に置き換える。

```bash
export NDI_SDK_DIR="/Library/NDI SDK for Apple"
export DEVELOPMENT_TEAM="TEAM_ID"
export BUILD_NUMBER=3
bash tools/build-macos.sh
open release/RusTuberV-1.0.1-3.xcarchive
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
