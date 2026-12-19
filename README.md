# RusTuberV

**日本語** · [English](README.en.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [한국어](README.ko.md)

WebカメラでVRMアバターを動かすデスクトップアプリです。顔や手の動きをアバターに反映し、NDI®やSpout2でOBSへ映像を送れます。Looking Glassへの表示にも対応しています。

![RusTuberVの画面](manual/ja/images/16-workspace.png)

## インストール

| ストア | 対応環境 |
| --- | --- |
| [![Microsoft Store](https://get.microsoft.com/images/en-us%20dark.svg)](https://apps.microsoft.com/detail/9n5j9m6fr7g2) | Windows 10 バージョン1809以降、Windows 11（x64） |
| Mac App Store（審査中） | Apple Silicon、macOS 14以降 |

RusTuberVは無料です。推論モデルと必要なランタイムはアプリに含まれています。

ストアを利用しにくい場合は、[BOOTH](https://matsuvr.booth.pm/items/8993812)または[GitHub Releasesの旧版 v0.2.7](https://github.com/matsuvr/RusTuberV/releases/tag/v0.2.7)から入手できます。自分でビルドする場合は、[ソースとビルド手順](tools/BUILDING.md)をご覧ください。

## はじめる

使いたいアバターの`.vrm`ファイルとWebカメラを用意します。パソコン内蔵のカメラも使えます。

カメラの使用を求められたら、トラッキングに使うために許可します。NDIで映像を送信する場合は、ローカルネットワークへのアクセスも許可してください。

1. 「VRMを読み込む…」からアバターを選び、モデルの利用条件を確認します。
2. 「入力カメラ」で使用するカメラを選びます。
3. カメラに顔を向け、まばたきや顔の向き、手の動きを試します。

画角や表情の調整、OBSへの出力は[日本語の利用マニュアル](manual/ja/README.md)で紹介しています。

## 主な機能

- VRM 0.x / 1.0の読み込み
- VRMに保存されたマテリアルと表情を使ったアバター表示
- 顔、まばたき、視線、口、上半身・腕・手のトラッキング
- 中立姿勢と腕の校正、左右反転、画角調整
- キーボードによる表情切り替えとモデルごとのキー割り当て
- NDI®による背景透過映像の送信
- [Spout2による同じWindows PCのOBSへの背景透過出力](manual/SPOUT2.md)
- Syphonによる同じMacの配信アプリへの背景透過出力
- Looking Glass Bridgeによる機器検出と出力
- 日本語、英語、中国語（簡体字・繁体字）、韓国語のUI

## OBSへ映す

「映像出力」で送信方式を選び、それぞれの開始・停止ボタンで操作します。プレビューで調整した大きさ・位置・向きが、背景透過のアバター映像に反映されます。声はOBSでマイクを設定します。

| 方式 | 送信先 | OBSの準備と手順 |
| --- | --- | --- |
| Syphon | 同じMacのSyphon対応アプリ | 「Syphon 送信を開始」を押し、受信アプリで`RusTuberV`を選択。[Syphonの手順](manual/ja/README.md#syphonで送るmac) |
| Spout2 | 同じWindows PCのOBS | OBS Spout2 pluginを導入し、Spout2 CaptureのComposite ModeをPremultiplied Alphaに設定。[Spout2の手順](manual/SPOUT2.md) |
| NDI | Windows・Macの同じPC、または同じネットワーク上のOBS | DistroAVと対応するNDI Runtimeを導入。[NDIの手順](manual/ja/README.md#ndiで送るwindowsmac) |

## サポート

使い方の質問や不具合は [GitHub Issues](https://github.com/matsuvr/RusTuberV/issues) で受け付けています。投稿は公開されるため、顔写真や個人情報、ファイルパスは含めないでください。

## マニュアル

[日本語](manual/ja/README.md) · [English](manual/en/README.md) · [简体中文](manual/zh-CN/README.md) · [繁體中文](manual/zh-TW/README.md) · [한국어](manual/ko/README.md)

Looking Glassへの出力にはLooking Glass Bridgeを使用します。機器の選択と出力方法は[Looking Glassに映す](manual/ja/README.md#looking-glassに映す)を参照してください。

## ソースコード

開発環境の準備やソースからのビルド方法は、[ビルド手順](tools/BUILDING.md)にまとめています。

## ライセンス

本プロジェクトのコードは[MIT License](LICENSE)で公開しています。依存ライブラリ、フォント、推論モデルのライセンスは[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)をご確認ください。

[プライバシーポリシー](PRIVACY.md#日本語)

アバターや配信素材は、各権利者が定める利用条件に沿ってご利用ください。

NDI® is a registered trademark of Vizrt NDI AB.
