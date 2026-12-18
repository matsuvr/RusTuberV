# RusTuberV の Mac App Store 登録情報

[作成と提出の手順](RELEASING.md#mac-app-store)

| 項目 | 入力案 |
| --- | --- |
| 名前 | RusTuberV |
| プラットフォーム | macOS |
| 主言語 | 日本語 |
| Bundle ID | `io.github.matsuvr.RusTuberV` |
| SKU（初回のみ） | `rustuberv-macos` |
| カテゴリ | 写真／ビデオ |
| 価格 | 無料 |
| 著作権 | 2026 matsuvr and RusTuberV contributors |
| サポート URL | [お問い合わせ](https://github.com/matsuvr/RusTuberV/blob/main/SUPPORT.md) |
| 公開問い合わせ先 | <matsu.xr@gmail.com> |
| プライバシー | [プライバシーポリシー](https://github.com/matsuvr/RusTuberV/blob/main/PRIVACY.md) |

## 日本語

**サブタイトル**　WebカメラでVRMアバターを動かそう

**キーワード**　VTuber,配信,表情,モーションキャプチャ,トラッキング,OBS,NDI,Syphon,背景透過

**説明**

いつものカメラで、まばたきや笑顔、手の動きをアバターに伝えましょう。使いたいVRMファイルを開いてカメラを選ぶと、Mac上で動きを推定します。アカウント登録は不要です。

- 表情をキーに割り当て、配信中に切り替えられます。
- 画角や腕の姿勢を調整し、アバターだけを大きく表示できます。
- 背景を透過したアバター映像を、同じMacにはSyphonで、同じネットワークの配信ソフトにはNDI®で送れます。カメラの元映像は送りません。

Apple Silicon搭載のMacと、利用許可のあるVRM 0.xまたは1.0のモデルをご用意ください。動きの追跡にはカメラが必要です。配信には対応する受信ソフトを別途ご用意ください。

## English

**Subtitle**　Bring your VRM avatar to life

**Keywords**　VTuber,webcam,streaming,motion capture,face tracking,OBS,NDI,Syphon,transparent,3D

**Description**

Blink, smile or wave and watch your avatar follow along. Open a VRM file and select your webcam. RusTuberV processes movement on your Mac without an account.

- Assign expressions to keys and switch between them while streaming.
- Adjust framing and arm pose, then expand the avatar preview.
- Send transparent avatar video to another app on your Mac with Syphon or to a receiver on your local network with NDI®. The output excludes your camera feed.

Bring your own VRM 0.x or 1.0 model that you have permission to use. Requires a Mac with Apple silicon. Tracking needs a camera. Streaming requires compatible receiving software.

## 简体中文

**副标题**　用摄像头驱动你的 VRM 虚拟形象

**关键词**　VTuber,直播,表情,动作捕捉,面部跟踪,手部追踪,OBS,NDI,Syphon,透明背景,3D

**描述**

眨眨眼、笑一笑、挥挥手，让虚拟形象跟着你一起动。打开 VRM 文件并选择摄像头即可开始。动作识别在 Mac 上完成，无需注册账号。

- 为表情分配快捷键，在直播中随时切换。
- 调整画面构图和手臂姿势，放大预览虚拟形象。
- 使用 Syphon 向同一台 Mac 上的应用发送透明背景视频，或通过 NDI® 发送到局域网内的接收软件。输出不包含摄像头原始画面。

请准备搭载 Apple 芯片的 Mac 和你有权使用的 VRM 0.x 或 1.0 模型。动作跟踪需要摄像头，直播需要另行准备兼容的接收软件。

## 한국어

**부제**　웹캠으로 움직이는 나만의 VRM 아바타

**키워드**　VTuber,버튜버,방송,표정,모션캡처,얼굴 추적,손 추적,OBS,NDI,Syphon,투명 배경

**설명**

눈을 깜빡이거나 웃고 손을 흔들면 아바타가 따라 움직입니다. VRM 파일을 열고 카메라를 선택하세요. 회원 가입 없이 Mac에서 동작을 인식합니다.

- 표정에 단축키를 지정하고 방송 중에 전환할 수 있습니다.
- 구도와 팔 자세를 조정하고 아바타를 크게 볼 수 있습니다.
- 투명 배경의 아바타 영상을 같은 Mac의 앱에는 Syphon으로, 같은 네트워크의 수신 프로그램에는 NDI®로 보냅니다. 카메라 원본 영상은 전송하지 않습니다.

Apple Silicon이 탑재된 Mac과 사용 권한이 있는 VRM 0.x 또는 1.0 모델을 준비하세요. 동작 추적에는 카메라가 필요하며 방송에는 호환되는 수신 프로그램이 필요합니다.

## App Review Notes

No sign-in or purchase is required. Unzip ReviewSample.zip and use Vivi.vrm (Vivi v2.0 by coati, permissions embedded in the file). Select the file each time you launch the app.

1. Allow camera access when prompted at launch to test tracking. Click ENGLISH in the navigation area. In VRM & camera, click Choose VRM… and select Vivi.vrm.
2. Review the model terms, tick the checkbox and click Import. Open Expressions and press 1 for a smile or Space to reset. This also works without a camera.
3. In VRM & camera, select a camera. If needed, click Refresh cameras. Face the camera and blink. Pose & camera includes arm tracking and framing controls.
4. Camera processing runs on the Mac. The camera preview is hidden until explicitly requested. Syphon provides local video output on the same Mac.
5. Looking Glass output is optional and requires a compatible display and Looking Glass Bridge. These are not required for the avatar preview.

### Incoming network connections (com.apple.security.network.server)

RusTuberV sends video, but the NDI receiver initiates the connection. When the user clicks Start NDI, the bundled NDI SDK advertises the source and listens for incoming connections. A receiver connects to request the rendered avatar video. The camera feed and microphone audio are never streamed. No camera is required for this test.

1. Import Vivi.vrm as above. Open Video output → NDI — avatar only, click Start NDI and allow local network access if prompted. The status changes to Sending.
2. On the same Mac or another computer on the same local network, open OBS Studio with DistroAV and the NDI Runtime installed (https://distroav.org/download).
3. In OBS, choose Sources → + → NDI Source. Create a new source. Under Source name, select the entry ending in (RusTuberV) and click OK.
4. Check that Receivers in RusTuberV increases and the avatar appears in OBS. Click Stop NDI in RusTuberV to end the stream.

NDI sender documentation https://docs.ndi.video/all/developing-with-ndi/sdk/ndi-send

## App Review への返信案

Thank you for your review. In version 1.0.0, build 3, we replaced the private window blur implementation in winit with AppKit’s public NSVisualEffectView. We verified that the app executable and embedded frameworks contain no references to _CGSSetWindowBackgroundBlurRadius or _CGSMainConnectionID.

We retained com.apple.security.network.server for NDI video output. Although RusTuberV sends the video, the receiving application initiates the TCP connection to RusTuberV. This requires permission to accept incoming connections.

We tested the sandboxed app from the build 3 archive with an NDI receiver on the same Mac. RusTuberV had no TCP listeners before Start NDI. After Start NDI, the receiver connected to RusTuberV on TCP port 5961 and received 1920 × 1080 avatar video with transparency. Stop NDI closed the listening sockets.

To reproduce, import Vivi.vrm from the attached ReviewSample.zip, then choose Video output → Start NDI. In OBS Studio with DistroAV and the NDI Runtime installed, add an NDI Source and choose the source ending in (RusTuberV). The Receivers count increases, and OBS displays the rendered avatar. Click Stop NDI to stop sending.

## 登録前に揃えるもの

- [画面写真](https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications/)は実機のアプリ画面を使用する。Mac 用は 1280×800、1440×900、2560×1600、2880×1800 のいずれかで、アルファチャンネルなし。カメラのプレビューや個人情報を写さない。
- 掲載画像は `release/app-store/screenshots/<言語>/` に、再配布が許可された VRM と利用条件は `release/app-store/review/` に用意する。これらは Git 管理外。VRM は直接添付できないため、モデルと利用条件のみを `ReviewSample.zip` にまとめて [審査資料](https://developer.apple.com/documentation/appstoreconnectapi/app-store-review-details) に添付する。
- 審査連絡先の氏名・電話・メール、年齢区分、配信地域、暗号化の申告をアカウント所有者が確認する。
- カメラ映像、推定結果、設定は開発者に送信しない。アプリと同梱 SDK の実際の取り扱いを確認し、[App Privacy](https://developer.apple.com/app-store/app-privacy-details/) に回答する。
- Xcode Organizer でプライバシーレポートを作成する。MediaPipe の UserDefaults と NDI の statfs について、同梱バージョンの実際の用途と [Apple の API 使用理由](https://developer.apple.com/documentation/bundleresources/app-privacy-configuration/nsprivacyaccessedapitypes/nsprivacyaccessedapitype) を照合する。シンボルの有無だけで使用理由を選ばない。
- [NDI の配布要件](https://docs.ndi.video/all/developing-with-ndi/sdk/software-distribution) と [ランタイム条項](macos-runtime-terms.txt) を確認し、[使用許諾契約の設定](https://developer.apple.com/help/app-store-connect/manage-app-information/provide-a-custom-license-agreement/) に反映する。
