# RusTuberV

[日本語](README.md) · [English](README.en.md) · **简体中文** · [繁體中文](README.zh-TW.md) · [한국어](README.ko.md)

RusTuberV 是通过摄像头驱动 VRM 虚拟形象的桌面应用。它将脸部和手部动作反映到虚拟形象上，通过 NDI® 或 Spout2 向 OBS 发送视频，并支持 Looking Glass 显示设备。

![RusTuberV界面](manual/zh-CN/images/16-workspace.png)

## 安装

| 应用商店 | 系统要求 |
| --- | --- |
| [![Microsoft Store](https://get.microsoft.com/images/en-us%20dark.svg)](https://apps.microsoft.com/detail/9n5j9m6fr7g2) | Windows 10 版本 1809 及以上或 Windows 11（x64） |
| Mac App Store（审核中） | Apple 芯片，macOS 14 及以上 |

RusTuberV 免费，已包含推理模型及所需的运行库。

如果不方便使用应用商店，可前往 [BOOTH](https://matsuvr.booth.pm/items/8993812) 或 [GitHub Releases（旧版 v0.2.7）](https://github.com/matsuvr/RusTuberV/releases/tag/v0.2.7) 下载。若要自行编译，请参阅[源码与构建说明](tools/BUILDING.md)。

## 开始使用

准备好虚拟形象的 `.vrm` 文件和摄像头。电脑内置摄像头也可以使用。

收到提示时，请允许访问摄像头以跟踪动作。如果使用 NDI 发送视频，还需允许访问本地网络。

1. 点击“选择VRM…”，选择虚拟形象并确认使用条件。
2. 在“输入摄像头”中选择摄像头。
3. 面对摄像头，试着眨眼、转头和移动双手。

[简体中文使用手册](manual/zh-CN/README.md)介绍了构图、表情调整和 OBS 输出。

## 主要功能

- 加载 VRM 0.x / 1.0
- 使用 VRM 中保存的材质和表情显示虚拟形象
- 跟踪脸部、眨眼、视线、嘴部、上半身、手臂和手部
- 自然姿势与手臂校准、镜像和构图调整
- 键盘表情切换及按模型保存按键绑定
- 通过 NDI 发送透明背景虚拟形象视频
- [通过 Spout2 向同一台 Windows 电脑上的 OBS 发送透明背景视频](manual/SPOUT2.md#简体中文)
- 通过 Looking Glass Bridge 检测设备并输出
- 日语、英语、简体中文、繁体中文和韩语界面

## 在OBS中显示

打开“NDI与Spout2输出”，使用各自的开始和停止按钮控制发送。在预览中调整的大小、位置和角度会反映到透明背景视频中。声音通过 OBS 的麦克风设置输入。

| 方式 | 接收端 | OBS准备与操作 |
| --- | --- | --- |
| Spout2 | 同一台 Windows 电脑上的 OBS | 安装 OBS Spout2 plugin，将 Spout2 Capture 的 Composite Mode 设为 Premultiplied Alpha。[Spout2手册](manual/SPOUT2.md#简体中文) |
| NDI | 同一台 Windows 或 Mac 电脑，或同一网络中另一台电脑上的 OBS | 安装 DistroAV 及其所需的 NDI Runtime。[NDI手册](manual/zh-CN/README.md#通过ndi发送windowsmac) |

## 使用手册

[日本語](manual/ja/README.md) · [English](manual/en/README.md) · [简体中文](manual/zh-CN/README.md) · [繁體中文](manual/zh-TW/README.md) · [한국어](manual/ko/README.md)

Looking Glass 输出使用 Looking Glass Bridge。设备选择与输出操作请参阅[输出到Looking Glass](manual/zh-CN/README.md#输出到looking-glass)。

## 支持

如需帮助或报告问题，请使用 [GitHub Issues](https://github.com/matsuvr/RusTuberV/issues)。帖子会公开显示，请勿提交人脸照片、个人信息或文件路径。

## 源代码

[构建指南](tools/BUILDING.md)介绍了开发环境准备和源码构建方法。

## 许可证

项目代码以 [MIT License](LICENSE) 发布。依赖库、字体和推理模型的许可证请参阅 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

[隐私政策](PRIVACY.md#简体中文)

虚拟形象和直播素材请按各权利人规定的条件使用。

NDI® is a registered trademark of Vizrt NDI AB.
