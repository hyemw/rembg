# Lin抠图 (Lin Koutu) — Android

Offline background-removal Android app built on [rembg](https://github.com/danielgatis/rembg) models.
All inference runs on-device (ONNX Runtime, arm64-v8a); images never leave the phone.

## Features
- Segmentation: BiRefNet-Lite (default) / BiRefNet, downloaded on demand from rembg releases
- Edge refinement: ViTMatte (small-distinctions-646 default, base-distinctions-646, small-composition-1k) or Alpha Matting (closed-form, no model file)
- Decontaminate edges, mask post-processing (off by default), only-mask output
- Backgrounds: transparent / white / blue / red; original preview & save
- ID photos: 1-inch, 2-inch, small 2-inch, ID/social-security card 358x441, passport/HK-Macao permit 390x567, plus 6-inch layout
- Model storage management: installed list, delete, SAF folder, manual placement guide
- Material 3 UI, light text, graphic-first

## Recommended default
BiRefNet-Lite + ViTMatte small-distinctions-646 + decontaminate on + post-process off + Alpha Matting off.

## Build
JDK 17 + Android SDK 35. Release signing expects `linkoutu-release.keystore` (not in repo)
and env vars `KEYSTORE_PASSWORD` / `KEY_PASSWORD`.

## License
MIT, same as rembg. Models are downloaded from upstream rembg releases; check each model's license before commercial use.
