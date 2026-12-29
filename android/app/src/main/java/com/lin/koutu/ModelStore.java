package com.lin.koutu;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * 已安装模型管理：扫描 models 目录、列出已知模型（含历史遗留）、删除并校验。
 * 纯 java.io 逻辑，桌面可测。文件命名与旧版一致：分割模型 <id>.onnx，
 * ViTMatte 为 vitmatte-small-distinctions-646.onnx，遗留 u2net/u2net_human_seg/silueta 同规则。
 */
public final class ModelStore {
    public static final class Entry {
        public final String id;        // 模型 id（分割）或 "vitmatte" / 遗留 id
        public final String label;
        public final String fileName;
        public final long expectedBytes; // 0=未知（遗留按实际大小显示）
        public final boolean segmentation; // true=3 个可选分割模型
        public final boolean legacy;       // true=界面已不提供下载，仅已下载时列出可删
        public boolean installed;
        public long actualBytes;
        Entry(String id, String label, String fileName, long expectedBytes,
              boolean segmentation, boolean legacy) {
            this.id = id; this.label = label; this.fileName = fileName;
            this.expectedBytes = expectedBytes;
            this.segmentation = segmentation; this.legacy = legacy;
        }
        public long displayBytes() { return installed ? actualBytes : expectedBytes; }
        public String sizeText() { return String.format("%.0f MB", displayBytes() / 1048576.0); }
    }

    public static final String VIT_ID = "vitmatte-small-distinctions-646";
    public static final String VIT_FILE = "vitmatte-small-distinctions-646.onnx";
    public static final long VIT_SIZE = 114423212L;
    public static final long VIT_BASE_SIZE = 397910545L;

    /** ViTMatte 边缘模型只留 2 个 distinctions（composition 已移除，见 catalog 遗留项可删）（rembg 上游 matting.py，2026-12-29 HEAD 实测大小）。 */
    public static final class VitVariant {
        public final String variant, label, desc;
        public final long sizeBytes;
        VitVariant(String v, String label, String desc, long size) {
            variant = v; this.label = label; this.desc = desc; sizeBytes = size;
        }
        public String id() { return "vitmatte-" + variant; }
        public String fileName() { return id() + ".onnx"; }
        public String url() {
            return "https://github.com/danielgatis/rembg/releases/download/v0.0.0/" + fileName();
        }
        public String sizeText() { return (sizeBytes / 1048576) + " MB"; } // 109/379，与真机显示一致
    }
    public static final VitVariant[] VIT_VARIANTS = {
        new VitVariant("small-distinctions-646", "small-distinctions-646",
            "平时默认", VIT_SIZE),
        new VitVariant("base-distinctions-646", "base-distinctions-646",
            "证件照", VIT_BASE_SIZE),
    };
    public static VitVariant vitVariant(String variant) {
        for (VitVariant v : VIT_VARIANTS) if (v.variant.equals(variant)) return v;
        return VIT_VARIANTS[0];
    }
    /** ViTMatte alpha 缓存有效性：同一 alpha 源且同一 checkpoint 才可复用（切换模型必须失效）。 */
    public static boolean vitCacheValid(boolean sameAlphaSrc, String cachedVariant, String currentVariant) {
        return sameAlphaSrc && cachedVariant != null && cachedVariant.equals(currentVariant);
    }
    public static boolean isVitFile(String fileName) {
        return fileName != null && fileName.startsWith("vitmatte-"); // 含已移除的 composition 遗留
    }

    /** SAF documentId（如 primary:Download/Lin抠图/models）转可读路径；非主存储返回原样。 */
    public static String pathFromDocumentId(String docId) {
        if (docId == null) return "";
        int i = docId.indexOf(':');
        if (i < 0) return docId;
        String vol = docId.substring(0, i), rel = docId.substring(i + 1);
        if ("primary".equals(vol)) return "/storage/emulated/0/" + rel;
        return "/storage/" + vol + "/" + rel;
    }

    /** 迁移计划：src 有而 dst 缺失或大小不同 -> 拷贝；dst 已有同大小 -> 跳过拷贝可删源。 */
    public static List<String> planCopy(Map<String, Long> src, Map<String, Long> dst) {
        List<String> out = new ArrayList<>();
        for (Map.Entry<String, Long> e : src.entrySet()) {
            Long d = dst.get(e.getKey());
            if (d == null || !d.equals(e.getValue())) out.add(e.getKey());
        }
        return out;
    }
    /** 文件夹内模型文件数（.onnx，含遗留/手动放入；.part 半成品不算）。 */
    public static int countModelFiles(java.util.Collection<String> names) {
        int n = 0;
        if (names != null) for (String name : names)
            if (name != null && name.endsWith(".onnx")) n++;
        return n;
    }
    /** 本地推理缓存是否需从 SAF 同步：缓存缺失或大小与 SAF 不一致。 */
    public static boolean needsCacheSync(long safBytes, long cacheBytes) {
        return safBytes > 0 && safBytes != cacheBytes;
    }

    /** 全部已知模型定义（不含文件状态）。 */
    public static List<Entry> catalog() {
        List<Entry> out = new ArrayList<>();
        for (Models.Model m : Models.ALL)
            out.add(new Entry(m.id, m.label, m.fileName(), m.sizeBytes, true, false));
        for (VitVariant v : VIT_VARIANTS)
            out.add(new Entry(v.id(), "ViTMatte " + v.label, v.fileName(), v.sizeBytes, false, false));
        out.add(new Entry("vitmatte-small-composition-1k", "ViTMatte small-composition-1k（旧）",
            "vitmatte-small-composition-1k.onnx", VIT_SIZE, false, true));
        out.add(new Entry("vitmatte-base-composition-1k", "ViTMatte base-composition-1k（旧）",
            "vitmatte-base-composition-1k.onnx", VIT_BASE_SIZE, false, true));
        out.add(new Entry("u2net", "u2net（旧）", "u2net.onnx", 175997641L, false, true));
        out.add(new Entry("u2net_human_seg", "u2net 人像（旧）", "u2net_human_seg.onnx", 175997641L, false, true));
        out.add(new Entry("silueta", "silueta（旧）", "silueta.onnx", 44173029L, false, true));
        return out;
    }

    /**
     * 扫描目录填充状态。遗留模型未下载的不列出（界面已不提供）；
     * 其余全部列出（含未下载，显示下载入口）。.part 半成品计入占用单独返回。
     */
    public static List<Entry> scan(File dir) { return scan(dir, null); }

    /** 扫描新目录 + 旧目录（迁移前识别旧位置），任一处有即已安装。 */
    public static List<Entry> scan(File dir, File oldDir) {
        List<Entry> out = new ArrayList<>();
        for (Entry e : catalog()) {
            File f = new File(dir, e.fileName);
            if (!(f.isFile() && f.length() > 0) && oldDir != null)
                f = new File(oldDir, e.fileName);
            e.installed = f.isFile() && f.length() > 0;
            e.actualBytes = e.installed ? f.length() : 0;
            if (e.legacy && !e.installed) continue;
            out.add(e);
        }
        return out;
    }

    /** 主界面模型区：只显示 BiRefNet-Lite + BiRefNet（ISNet/ViTMatte/遗留不在此占位）。 */
    public static List<Entry> scanSegmentation(File dir, File oldDir) {
        List<Entry> out = new ArrayList<>();
        for (Entry e : scan(dir, oldDir))
            if (e.segmentation && !"isnet-general-use".equals(e.id)) out.add(e);
        return out;
    }

    /**
     * 把旧目录已知模型（含 .part）迁到新目录：优先 rename，跨文件系统回退拷贝+删源。
     * 新目录已有同名则删旧的重复件。返回迁移文件数。
     */
    public static int migrate(File oldDir, File newDir) {
        if (oldDir == null || !oldDir.isDirectory()) return 0;
        newDir.mkdirs();
        int moved = 0;
        List<String> names = new ArrayList<>();
        for (Entry e : catalog()) { names.add(e.fileName); names.add(e.fileName + ".part"); }
        for (String name : names) {
            File src = new File(oldDir, name);
            if (!src.isFile()) continue;
            File dst = new File(newDir, name);
            try {
                if (dst.isFile() && dst.length() > 0) { src.delete(); continue; }
                if (src.renameTo(dst)) { moved++; continue; }
                try (InputStream in = new FileInputStream(src);
                     OutputStream out = new FileOutputStream(dst)) {
                    byte[] buf = new byte[1 << 16]; int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
                if (dst.length() == src.length() && src.delete()) moved++;
                else dst.delete();
            } catch (Exception ignored) { /* 单个失败不阻塞，其余继续；旧位置仍可识别 */ }
        }
        return moved;
    }

    /** 已安装模型总占用（含 .part 半成品，避免空间对不上）。 */
    public static long totalInstalledBytes(File dir) { return totalInstalledBytes(dir, null); }

    public static long totalInstalledBytes(File dir, File oldDir) {
        long total = 0;
        for (Entry e : scan(dir, oldDir)) if (e.installed) total += e.actualBytes;
        for (File d : new File[]{dir, oldDir}) {
            if (d == null) continue;
            File[] files = d.listFiles();
            if (files != null) for (File f : files)
                if (f.getName().endsWith(".part")) total += f.length();
        }
        return total;
    }

    public static String totalText(File dir) { return totalText(dir, null); }

    public static String totalText(File dir, File oldDir) {
        return String.format("已安装模型共占 %.0f MB", totalInstalledBytes(dir, oldDir) / 1048576.0);
    }

    /**
     * 删除模型文件（含同名 .part），删后校验不存在。
     * @return null=成功；非 null=失败原因
     */
    public static String delete(File dir, Entry e) {
        File f = new File(dir, e.fileName);
        File part = new File(dir, e.fileName + ".part");
        if (part.exists() && !part.delete() && part.exists())
            return "半成品文件删除失败：" + part.getName();
        if (!f.exists()) return null; // 本来就没有，视为已删
        if (!f.delete() || f.exists())
            return "文件删除失败（可能正被占用）：" + e.fileName;
        return null;
    }
}
