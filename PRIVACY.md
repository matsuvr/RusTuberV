# RusTuberV プライバシーポリシー / Privacy Policy

[日本語](#日本語) · [English](#english) · [简体中文](#简体中文) · [繁體中文](#繁體中文) · [한국어](#한국어)

2026-12-18 · 松xR (matsuvr)

## 日本語

個人開発者の松xRが配布する無料のデスクトップアプリ RusTuberV に適用します。アカウント登録は不要です。

### カメラとトラッキング

選択したカメラの映像から、顔の表情、姿勢、手の動きを端末内で推定し、アバターに反映します。人物の特定や本人認証には使いません。通常の配布版はカメラ映像を録画せず、映像や動きの推定結果を開発者に送信しません。開発者はこれらを販売したり広告に使ったりしません。

カメラのプレビューを許可すると、本人や周囲の人、室内が画面に映ることがあります。画面共有や録画の前にプレビューを閉じてください。プレビューを隠しても追跡は続きます。カメラの使用を止めるにはアプリを終了してください。

### 映像の共有

「映像出力」で送信を開始すると、表情や動きを反映したアバター映像を共有します。カメラの元映像はこの出力に含まれません。

- Spout2（Windows）とSyphon（macOS）では、同じ端末の対応アプリが受信できます。
- NDIでは、同じネットワーク上の他の端末も受信できる場合があります。信頼できるネットワークでのみ使ってください。

「映像出力」で各送信を停止できます。すでに受信側が録画・配信した内容は取り消せません。OBSなどの受信アプリ、配信サービス、外部リンク先、ストアによる情報の扱いには、それぞれの規約やポリシーが適用されます。

### 端末に残るデータと削除方法

選択したVRMを読み込み、表示や再利用のためにモデルのコピーを端末に保存します。モデルには作者名などの情報が含まれることがあります。表示言語、追跡設定、モデルごとの腕の調整値や表情キーの割り当ても保存します。診断用の出力を有効にすると、性能の記録が端末に残ります。開発用ビルドでは関節や手の座標も記録することがあります。

保存データの保護にはOSのアクセス制御を利用します。自動削除期限はありません。アプリを終了してから、次の場所で必要なファイルを確認・バックアップし、不要なコピーや設定を削除できます。診断ファイルは出力先で削除してください。

- Windows — %APPDATA%\RusTuberV の data と config。Store版では %LOCALAPPDATA%\Packages\44601F0F.RusTuberV_1s136nsdgyh8j 以下に保存される場合もあります。
- Mac App Store — `~/Library/Containers/io.github.matsuvr.RusTuberV/Data/Library/Application Support/RusTuberV`
- macOS（旧バージョン） — `~/Library/Application Support/RusTuberV`

### 問い合わせとライセンス

Mac App Store 版のお問い合わせは <matsu.xr@gmail.com> へお送りください。

[GitHub Issues](https://github.com/matsuvr/RusTuberV/issues) は公開されます。顔写真、個人情報、ファイルパスを含むログなどは投稿しないでください。投稿内容は問い合わせ対応に使います。変更時はこのページと更新日を改めます。

本プロジェクトのコードは [MITライセンス](LICENSE) のもとで現状のまま無保証で提供します。適用法が認める範囲で、作者と著作権者は利用に伴う損害等について責任を負いません。[第三者の素材やライブラリ](THIRD_PARTY_NOTICES.md)には各提供元の条件が適用されます。

## English

This policy covers the free RusTuberV desktop app distributed by independent developer 松xR (matsuvr). No account is required.

**Camera and tracking.** The app processes frames from your selected camera on your device to animate your avatar from facial expressions, posture and hand movements. It does not identify or authenticate people. Standard releases do not record camera video or send camera frames or tracking results to the developer. The developer does not sell this data or use it for advertising.

If you enable the camera preview, it may show you, bystanders and your surroundings. Close it before screen sharing or recording. Hiding the preview leaves tracking active. Quit the app to stop camera access.

**Sharing.** Starting an output shares rendered avatar video reflecting your expressions and movements. It excludes the original camera feed. Spout2 on Windows and Syphon on macOS let compatible apps on the same device receive the video. Other devices on the network may receive NDI video, so use NDI only on trusted networks. Stop each output in the video output panel. This cannot recall recordings or broadcasts made by recipients. Receiving apps such as OBS, streaming services, linked sites and stores have their own policies and terms.

**Local files.** The app reads and copies selected VRM models for display and reuse. They may contain author details. It saves language, tracking preferences, per-model arm adjustments and expression shortcuts. Optional performance exports create local files. Development builds may also log joint and hand coordinates.

Files rely on OS access controls and have no automatic expiry. Quit the app, review and back up files in the Windows or macOS locations listed above, then delete unwanted copies and settings. Delete diagnostic files at their output location.

**Contact and license.** For Mac App Store support, email <matsu.xr@gmail.com>. [GitHub Issues](https://github.com/matsuvr/RusTuberV/issues) are public. Omit faces, personal details and logs containing file paths. The developer uses posts to respond to inquiries and updates this page and its date when the policy changes.

Project code is provided as is without warranty under the [MIT License](LICENSE). To the extent permitted by applicable law, the authors and copyright holders disclaim liability for damages arising from use. [Third-party components](THIRD_PARTY_NOTICES.md) have their own terms.

## 简体中文

本政策适用于独立开发者松xR（matsuvr）发布的免费桌面应用 RusTuberV。无需注册账号。

**摄像头与追踪**　应用在本机处理所选摄像头的画面，根据表情、姿势和手部动作驱动虚拟形象，不用于身份识别或验证。正式版不会录制摄像头视频，也不会将画面或追踪结果发送给开发者。开发者不会出售这些数据或将其用于广告。预览可能显示本人、旁人和周围环境。共享屏幕或录屏前请关闭预览。隐藏预览后追踪仍会继续，退出应用即可停止使用摄像头。

**视频共享**　开启输出后，共享的是反映表情和动作的虚拟形象视频，不包含摄像头原始画面。同一设备上的兼容应用可通过 Spout2（Windows）或 Syphon（macOS）接收。网络中的其他设备也可能接收 NDI 视频，请仅在可信网络中使用。可在视频输出面板分别停止发送，但无法撤回接收方已录制或播出的内容。OBS 等接收应用、直播服务、外部网站和商店各有其政策和条款。

**本地文件**　应用读取并复制所选 VRM 模型以供显示和复用，模型可能包含作者信息。应用还会保存语言、追踪设置、各模型的手臂调整值和表情快捷键。可选的性能导出功能会生成本地文件，开发版还可能记录关节和手部坐标。文件由操作系统的访问控制保护，无自动删除期限。退出应用后，可在上文列出的 Windows 或 macOS 路径查看、备份并删除不需要的副本和设置。请在输出位置删除诊断文件。

**联系与许可**　如需 Mac App Store 版的支持，请联系 <matsu.xr@gmail.com>。[GitHub Issues](https://github.com/matsuvr/RusTuberV/issues) 公开可见，请勿上传人脸照片、个人信息或含文件路径的日志。开发者使用帖子回复咨询，并在政策变更时更新本页和日期。项目代码按 [MIT 许可证](LICENSE) 原样提供，不作任何担保。在适用法律允许的范围内，作者和版权持有人不对使用造成的损失承担责任。[第三方组件](THIRD_PARTY_NOTICES.md)适用各自的条款。

## 繁體中文

本政策適用於獨立開發者松xR（matsuvr）發布的免費桌面應用程式 RusTuberV。使用本程式無須註冊帳號。

**攝影機與追蹤**　本程式在您的裝置上處理所選攝影機的畫面，依據表情、姿勢和手部動作控制虛擬角色，不會用於辨識或驗證身分。正式版不會錄製攝影機影像，也不會將畫面或追蹤結果傳送給開發者。開發者不會出售這些資料或用於廣告。預覽畫面可能會顯示您本人、旁人和周遭環境，請在分享或錄製螢幕前關閉預覽。隱藏預覽後仍會繼續追蹤。結束程式即可停止使用攝影機。

**影像分享**　開啟輸出後，分享的虛擬角色影像會呈現您的表情和動作，不含攝影機的原始畫面。同一台裝置上相容的應用程式可透過 Spout2（Windows）或 Syphon（macOS）接收影像。網路上的其他裝置也可能接收到 NDI 影像，請只在可信任的網路中使用。您可以在「影像輸出」中分別停止傳送，但無法收回接收端已錄製或播出的內容。OBS 等接收程式、直播服務、外部網站與商店各有其政策和條款。

**本機檔案**　本程式會讀取所選的 VRM 模型，並儲存副本以供顯示和重複使用。模型可能含有作者資訊。本程式也會儲存語言、追蹤設定，以及各模型的手臂調整值和表情快捷鍵。啟用效能記錄匯出功能後會在本機產生檔案，開發版也可能記錄關節和手部座標。檔案受作業系統的存取權限保護，不會定期自動刪除。結束程式後，您可以在上方列出的 Windows 或 macOS 路徑查看、備份及刪除不需要的副本和設定。診斷檔案請至匯出位置刪除。

**聯絡與授權**　如需 Mac App Store 版的協助，請來信 <matsu.xr@gmail.com>。[GitHub Issues](https://github.com/matsuvr/RusTuberV/issues) 的內容公開可見，請勿上傳臉部照片、個人資料或包含檔案路徑的記錄。開發者會使用貼文內容回覆問題，並在政策變更時更新本頁及日期。專案原始碼依 [MIT 授權條款](LICENSE) 按現狀提供，不附任何擔保。在適用法律允許的範圍內，作者及著作權人對使用所造成的損失不負賠償責任。[第三方元件](THIRD_PARTY_NOTICES.md) 適用各自的條款。

## 한국어

개인 개발자 松xR(matsuvr)이 배포하는 무료 데스크톱 앱 RusTuberV에 적용됩니다. 회원 가입은 필요하지 않습니다.

**카메라와 추적**　선택한 카메라 영상을 기기에서 처리하여 표정, 자세, 손동작을 아바타에 반영합니다. 개인 식별이나 본인 인증에는 사용하지 않습니다. 정식 배포판은 카메라 영상을 녹화하거나 영상과 추적 결과를 개발자에게 보내지 않습니다. 개발자는 이 데이터를 판매하거나 광고에 사용하지 않습니다. 미리보기에 본인과 주변 사람, 실내가 보일 수 있으므로 화면 공유나 녹화 전에 닫아 주세요. 미리보기를 숨겨도 추적은 계속됩니다. 카메라 사용을 중지하려면 앱을 종료하세요.

**영상 공유**　출력을 시작하면 표정과 동작이 반영된 아바타 영상이 공유됩니다. 카메라 원본 영상은 포함되지 않습니다. Spout2(Windows)와 Syphon(macOS)은 같은 기기의 호환 앱에서 수신할 수 있습니다. NDI 영상은 네트워크의 다른 기기에서도 수신할 수 있으므로 신뢰할 수 있는 네트워크에서만 사용하세요. 영상 출력 화면에서 각각 중지할 수 있습니다. 수신자가 이미 녹화하거나 방송한 내용은 회수할 수 없습니다. OBS 등 수신 앱, 방송 서비스, 외부 사이트와 스토어에는 각각의 정책과 약관이 적용됩니다.

**로컬 파일**　앱은 선택한 VRM 모델을 읽고 표시 및 재사용을 위해 사본을 저장합니다. 모델에는 제작자 정보가 포함될 수 있습니다. 언어, 추적 설정, 모델별 팔 조정값과 표정 단축키도 저장합니다. 성능 내보내기를 켜면 기기에 파일이 남으며 개발용 빌드에서는 관절과 손 좌표도 기록할 수 있습니다. 파일은 운영체제의 접근 제어로 보호되며 자동 삭제 기한은 없습니다. 앱을 종료한 후 위에 표시한 Windows 또는 macOS 경로에서 파일을 확인하고 백업한 뒤 불필요한 사본과 설정을 삭제할 수 있습니다. 진단 파일은 출력 위치에서 삭제하세요.

**문의와 라이선스**　Mac App Store 버전은 <matsu.xr@gmail.com> 로 문의해 주세요. [GitHub Issues](https://github.com/matsuvr/RusTuberV/issues)는 공개됩니다. 얼굴 사진, 개인정보, 파일 경로가 포함된 로그는 게시하지 마세요. 개발자는 문의에 답하기 위해 게시물을 사용하며 정책이 변경되면 이 페이지와 날짜를 갱신합니다. 프로젝트 코드는 [MIT 라이선스](LICENSE)에 따라 보증 없이 있는 그대로 제공됩니다. 관련 법률이 허용하는 범위에서 저자와 저작권자는 사용에 따른 손해에 책임을 지지 않습니다. [타사 구성 요소](THIRD_PARTY_NOTICES.md)에는 각 제공자의 조건이 적용됩니다.
