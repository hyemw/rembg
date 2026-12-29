# 红白蓝证件照 (Android)

离线 AI 抠图换底证件照 App，基于 rembg 使用的开源模型（BiRefNet / ViTMatte），图片不上传，全部在本机处理。

## 功能
- 主页用途菜单：证件照 / 换底色 / 抠图透明底 / 6寸排版打印
- 常用用途：身份证/社保卡、驾驶证、简历照片、护照/港澳通行证、一寸、二寸、小二寸，点选预设尺寸与推荐底色
- 背景：透明 / 白 / 蓝 / 红，PNG 保存到相册
- 证件照尺寸：一寸 295×413、二寸 413×579、小二寸 413×531、身份证/社保卡 358×441、驾驶证 260×378、护照/港澳通行证 390×567，6寸排版 1800×1200
- 模型按需下载（勾选才下载）：BiRefNet-Lite（默认）/ BiRefNet；边缘精修 ViTMatte small-distinctions-646（平时默认）/ base-distinctions-646（证件照），另有 Alpha Matting、去边缘色污染、蒙版后处理（默认关）
- 默认组合：BiRefNet-Lite + ViTMatte small-distinctions-646 + 去色开 + 后处理关

## 构建
Android 13+，arm64-v8a。JDK 17 + Android SDK 35，`./gradlew assembleRelease`。
签名需自备 keystore，并设置环境变量 `KEYSTORE_PASSWORD` / `KEY_PASSWORD`（keystore 文件不随仓库提供）。

## 版本
- v3.2.0：常用用途网格（身份证/驾驶证/简历/护照港澳/一寸/二寸/小二寸）+ 驾驶证尺寸
- v3.1.0：品牌区与红白蓝示例图、证件照大卡、字体裁切修复
- v3.0.0：改名「红白蓝证件照」，用途菜单主页，模型设置收进后台，边缘模型只留两个
- v2.4.2：新图标；修复 BiRefNet sigmoid 缺失导致的发白鬼影；蒙版后处理默认关
