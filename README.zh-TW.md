# RusTuberV

[日本語](README.md) · [English](README.en.md) · [简体中文](README.zh-CN.md) · **繁體中文** · [한국어](README.ko.md)

RusTuberV 是一款透過攝影機控制 VRM 虛擬角色的桌面應用程式。虛擬角色會跟著您眨眼、轉頭和揮手。您可以將透明背景的角色影像傳送到 OBS，也可以在 Looking Glass 上顯示角色。

## 安裝

| 商店 | 系統需求 |
| --- | --- |
| [![Microsoft Store](https://get.microsoft.com/images/en-us%20dark.svg)](https://apps.microsoft.com/detail/9n5j9m6fr7g2) | Windows 10 版本 1809 以上或 Windows 11（x64） |
| Mac App Store（審核中） | Apple Silicon、macOS 14 以上 |

RusTuberV 免費提供，內含推論模型和必要的執行階段。

如果不方便使用應用程式商店，可前往 [BOOTH](https://matsuvr.booth.pm/items/8993812) 或 [GitHub Releases（舊版 v0.2.7）](https://github.com/matsuvr/RusTuberV/releases/tag/v0.2.7) 下載。若要自行編譯，請參閱[原始碼與建置說明](tools/BUILDING.md)。

## 開始使用

請準備虛擬角色的 `.vrm` 檔案和攝影機。您也可以使用電腦內建的攝影機。

收到提示時，請允許存取攝影機以追蹤動作。若要透過 NDI 傳送影像，也請允許存取區域網路。

1. 在語言選單中選擇「繁體中文」。
2. 按一下「選擇 VRM…」，選擇虛擬角色，確認使用條款後匯入。
3. 在「輸入攝影機」中選擇攝影機。
4. 面向攝影機，試著眨眼、轉頭或揮手。

[繁體中文使用手冊](manual/zh-TW/README.md)介紹如何調整構圖、切換表情，以及將影像傳送到 OBS。

## 主要功能

- 載入 VRM 0.x 和 1.0 模型，顯示模型內的材質與表情
- 追蹤臉部、眨眼、視線、嘴部、上半身、手臂和雙手的動作
- 校正自然姿勢與手臂長度，左右翻轉畫面並調整構圖
- 使用鍵盤切換表情，為每個模型分別儲存按鍵設定
- 透過 NDI®、Spout2 或 Syphon 傳送透明背景的影像
- 透過 Looking Glass Bridge 偵測裝置並輸出影像
- 支援日文、英文、簡體中文、繁體中文和韓文介面

## 傳送影像

開啟「影像輸出」，即可分別控制各種傳送方式。預覽中調整的大小、位置和角度也會套用到輸出影像。請在 OBS 中另外設定麥克風。

| 方式 | 接收端 | 設定 |
| --- | --- | --- |
| [Spout2](manual/SPOUT2.md#繁體中文) | 同一台 Windows 電腦上的 OBS | 安裝 OBS Spout2 外掛程式，將 Spout2 Capture 的 Composite Mode 設為 Premultiplied Alpha |
| [Syphon](manual/zh-TW/README.md#透過-syphon-傳送mac) | 同一台 Mac 上支援 Syphon 的應用程式 | 選擇 RusTuberV 作為來源 |
| [NDI](manual/zh-TW/README.md#透過-ndi-傳送windowsmac) | 同一台電腦或同一網路中其他電腦上的 OBS | 安裝 DistroAV 及所需的 NDI Runtime |

## 技術支援

如有使用上的問題或要回報錯誤，請前往 [GitHub Issues](https://github.com/matsuvr/RusTuberV/issues)。貼文內容公開可見，請勿提供臉部照片、個人資料或檔案路徑。

## 使用手冊

[日本語](manual/ja/README.md) · [English](manual/en/README.md) · [简体中文](manual/zh-CN/README.md) · [繁體中文](manual/zh-TW/README.md) · [한국어](manual/ko/README.md)

如需選擇顯示裝置或使用 Looking Glass Bridge，請參閱[輸出到 Looking Glass](manual/zh-TW/README.md#輸出到-looking-glass)。

## 原始碼

請參閱[建置指南](tools/BUILDING.md)，了解如何準備開發環境及從原始碼建置程式。

## 授權與隱私權

專案原始碼採用 [MIT 授權條款](LICENSE)。相依套件、字型和推論模型的授權資訊請參閱 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。使用虛擬角色和直播素材時，請遵守各權利人訂定的使用條件。

[隱私權政策](PRIVACY.md#繁體中文)

NDI® is a registered trademark of Vizrt NDI AB.
