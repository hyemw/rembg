package com.lin.koutu;

/**
 * 模型清单。预处理参数逐个核对 rembg 源码（danielgatis/rembg, MIT）：
 * - base.py normalize(): resize 到 size（PIL Lanczos，Android 用双线性近似），
 *   像素除以全图最大像素值（不是 255），再 (x-mean)/std，NCHW float32。
 * - isnet-general-use: 1024, mean=(0.5,0.5,0.5), std=(1,1,1)（DIS GOSNormalize；
 *   rembg dis_custom 同参数。注：rembg 旧 dis.py 曾用 mean=(0.485,0.456,0.406)）
 * - birefnet-general / -lite: 1024, ImageNet mean/std（BiRefNet 官方 transform；
 *   rembg BiRefNetSessionGeneral 同系）
 * 后处理：ISNet 输出已是概率，min-max 拉伸；BiRefNet 输出 logits，rembg 先 sigmoid 再 min-max
 * （漏 sigmoid 时异常大 logit 会把人物 alpha 压成鬼影，v2.4.0 根因）。
 * resize 回原图尺寸作 alpha。
 */
public final class Models {
    public static final class Model {
        public final String id, label, desc, asset, md5;
        public final long sizeBytes;
        public final int input;
        public final boolean sigmoid; // BiRefNet输出logits须先sigmoid再min-max(rembg源码);ISNet图内已sigmoid
        public final float[] mean, std;
        Model(String id, String label, String desc, String asset, long sizeBytes,
              int input, float[] mean, float[] std, String md5, boolean sigmoid) {
            this.id = id; this.label = label; this.desc = desc; this.asset = asset;
            this.sizeBytes = sizeBytes; this.input = input;
            this.mean = mean; this.std = std; this.md5 = md5; this.sigmoid = sigmoid;
        }
        public String url() {
            return "https://github.com/danielgatis/rembg/releases/download/v0.0.0/" + asset;
        }
        public String fileName() { return id + ".onnx"; }
        public String sizeText() { return String.format("%.0f MB", sizeBytes / 1048576.0); }
    }

    private static final float[] IM_MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] IM_STD = {0.229f, 0.224f, 0.225f};

    // 主界面只显示 BiRefNet-Lite（默认）+ BiRefNet；ISNet 仅设置已安装管理可删。
    public static final Model[] ALL = {
        new Model("isnet-general-use", "ISNet（旧）",
            "1024输入，边缘细节好，证件照/人像首选。170MB，内存约1GB级。",
            "isnet-general-use.onnx", 178648008L, 1024,
            new float[]{0.5f, 0.5f, 0.5f}, new float[]{1f, 1f, 1f},
            "fc16ebd8b0c10d971d3513d564d01e29", false),
        new Model("birefnet-general-lite", "BiRefNet-Lite（高品质）",
            "1024输入，头发丝级边缘，214MB，内存占用大、较慢，可选下载对比。",
            "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx", 224005088L, 1024,
            IM_MEAN, IM_STD, "4fab47adc4ff364be1713e97b7e66334", true),
        new Model("birefnet-general", "BiRefNet（最高品质·慎用）",
            "1024输入，928MB，内存峰值很高、可能很慢或失败，失败会提示不闪退。慎用。",
            "BiRefNet-general-epoch_244.onnx", 972666916L, 1024,
            IM_MEAN, IM_STD, null, true),
    };
}
