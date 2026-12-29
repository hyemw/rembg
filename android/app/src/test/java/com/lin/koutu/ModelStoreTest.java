package com.lin.koutu;

import static org.junit.Assert.*;
import org.junit.Test;
import java.io.File;
import java.io.FileOutputStream;
import java.nio.file.Files;
import java.util.List;
import java.util.HashMap;
import java.util.Map;

public class ModelStoreTest {
    private File dirWith(String... names) throws Exception {
        File dir = Files.createTempDirectory("models").toFile();
        for (String n : names) {
            try (FileOutputStream o = new FileOutputStream(new File(dir, n))) {
                o.write(new byte[1024 * 100]); // 100KB 假模型
            }
        }
        return dir;
    }
    private ModelStore.Entry find(List<ModelStore.Entry> list, String id) {
        for (ModelStore.Entry e : list) if (e.id.equals(id)) return e;
        return null;
    }

    @Test public void scanListsInstalledLegacyAndHidesMissingLegacy() throws Exception {
        File dir = dirWith("isnet-general-use.onnx", "u2net.onnx",
            "vitmatte-small-distinctions-646.onnx");
        List<ModelStore.Entry> list = ModelStore.scan(dir);
        assertTrue(find(list, "isnet-general-use").installed);
        assertTrue(find(list, "vitmatte-small-distinctions-646").installed);
        assertNotNull("已下载遗留 u2net 要列出可删", find(list, "u2net"));
        assertNull("未下载遗留 silueta 不列出", find(list, "silueta"));
        assertNull(find(list, "u2net_human_seg"));
        assertFalse(find(list, "birefnet-general").installed);
        assertEquals(3 + 3 + 1, list.size());
    }

    @Test public void deleteRemovesFileAndPartAndVerifies() throws Exception {
        File dir = dirWith("u2net.onnx", "u2net.onnx.part");
        ModelStore.Entry e = find(ModelStore.scan(dir), "u2net");
        assertNull(ModelStore.delete(dir, e));
        assertFalse(new File(dir, "u2net.onnx").exists());
        assertFalse(new File(dir, "u2net.onnx.part").exists());
        assertNull("重复删除视为已删", ModelStore.delete(dir, e));
        assertNull(find(ModelStore.scan(dir), "u2net"));
    }

    @Test public void totalCountsInstalledAndPart() throws Exception {
        File dir = dirWith("isnet-general-use.onnx", "birefnet-general.onnx.part");
        assertEquals(2L * 1024 * 100, ModelStore.totalInstalledBytes(dir));
        assertTrue(ModelStore.totalText(dir).contains("MB"));
    }

    @Test public void segmentationScanOnlyTwo() throws Exception {
        File dir = dirWith("isnet-general-use.onnx", "vitmatte-small-distinctions-646.onnx", "u2net.onnx");
        List<ModelStore.Entry> list = ModelStore.scanSegmentation(dir, null);
        assertEquals(2, list.size());
        for (ModelStore.Entry e : list) assertTrue(e.segmentation);
        assertNull(find(list, "isnet-general-use"));
        assertNull(find(list, "vitmatte-small-distinctions-646"));
    }

    @Test public void migrateMovesModelsAndPartAndDedupes() throws Exception {
        File oldDir = dirWith("isnet-general-use.onnx", "birefnet-general.onnx.part",
            "vitmatte-small-distinctions-646.onnx", "u2net.onnx");
        File newDir = dirWith("u2net.onnx"); // 新目录已有 u2net，旧重复件应删
        int moved = ModelStore.migrate(oldDir, newDir);
        assertEquals(3, moved);
        assertTrue(new File(newDir, "isnet-general-use.onnx").exists());
        assertTrue(new File(newDir, "birefnet-general.onnx.part").exists());
        assertTrue(new File(newDir, "vitmatte-small-distinctions-646.onnx").exists());
        assertFalse(new File(oldDir, "isnet-general-use.onnx").exists());
        assertFalse("旧重复件删除", new File(oldDir, "u2net.onnx").exists());
        assertEquals(0, ModelStore.migrate(oldDir, newDir));
    }

    @Test public void scanRecognizesOldDirBeforeMigration() throws Exception {
        File newDir = dirWith();
        File oldDir = dirWith("isnet-general-use.onnx");
        assertTrue(find(ModelStore.scan(newDir, oldDir), "isnet-general-use").installed);
        assertEquals(1024L * 100, ModelStore.totalInstalledBytes(newDir, oldDir));
    }
    @Test public void vitVariantsCatalog() {
        assertEquals(3, ModelStore.VIT_VARIANTS.length);
        assertEquals("small-distinctions-646", ModelStore.VIT_VARIANTS[0].variant);
        assertEquals(114423212L, ModelStore.VIT_VARIANTS[0].sizeBytes);
        // 主界面边缘处理区顺序：平时默认 / 证件照 / 商品物体
        assertEquals("base-distinctions-646", ModelStore.VIT_VARIANTS[1].variant);
        assertEquals("平时默认", ModelStore.VIT_VARIANTS[0].desc);
        assertEquals("证件照", ModelStore.VIT_VARIANTS[1].desc);
        assertEquals("small-composition-1k", ModelStore.VIT_VARIANTS[2].variant);
        assertEquals("商品物体", ModelStore.VIT_VARIANTS[2].desc);
        assertEquals(397910545L, ModelStore.VIT_VARIANTS[1].sizeBytes);
        assertEquals(114423212L, ModelStore.VIT_VARIANTS[2].sizeBytes);
        assertEquals("109 MB", ModelStore.VIT_VARIANTS[0].sizeText());
        assertEquals("379 MB", ModelStore.VIT_VARIANTS[1].sizeText());
        assertEquals("small-distinctions-646",
            ModelStore.vitVariant("base-composition-1k").variant); // 已移除自动切默认
        assertFalse(ModelStore.isVitFile("vitmatte-base-composition-1k.onnx"));
        assertTrue(ModelStore.VIT_VARIANTS[1].url().endsWith("vitmatte-base-distinctions-646.onnx"));
        assertEquals("small-distinctions-646", ModelStore.vitVariant("bogus").variant);
        assertTrue(ModelStore.isVitFile("vitmatte-small-composition-1k.onnx"));
        assertFalse(ModelStore.isVitFile("isnet-general-use.onnx"));
    }

    @Test public void vitCacheInvalidatesOnVariantSwitch() {
        assertTrue(ModelStore.vitCacheValid(true, "small-distinctions-646", "small-distinctions-646"));
        assertFalse(ModelStore.vitCacheValid(true, "small-distinctions-646", "base-distinctions-646"));
        assertFalse(ModelStore.vitCacheValid(false, "small-distinctions-646", "small-distinctions-646"));
        assertFalse(ModelStore.vitCacheValid(true, null, "small-distinctions-646"));
    }

    @Test public void safPathAndMigrationPlan() {
        assertEquals("/storage/emulated/0/Download/Lin抠图/models",
            ModelStore.pathFromDocumentId("primary:Download/Lin抠图/models"));
        assertEquals("/storage/1234-ABCD/models", ModelStore.pathFromDocumentId("1234-ABCD:models"));
        Map<String, Long> src = new HashMap<>();
        src.put("a.onnx", 100L); src.put("b.onnx", 200L); src.put("c.onnx", 300L);
        Map<String, Long> dst = new HashMap<>();
        dst.put("a.onnx", 100L); dst.put("b.onnx", 150L);
        List<String> copy = ModelStore.planCopy(src, dst);
        assertEquals(2, copy.size());
        assertTrue(copy.contains("b.onnx") && copy.contains("c.onnx"));
        assertFalse(copy.contains("a.onnx"));
        assertTrue(ModelStore.needsCacheSync(100, 0));
        assertTrue(ModelStore.needsCacheSync(100, 90));
        assertFalse(ModelStore.needsCacheSync(100, 100));
        assertFalse(ModelStore.needsCacheSync(0, 0));
    }

    @Test public void countModelFilesForFolderStatus() {
        // 打开文件夹前报数：只数 .onnx，.part/其它文件不算，空目录=0（v1.9 空白根因场景）
        assertEquals(0, ModelStore.countModelFiles(java.util.Collections.emptyList()));
        assertEquals(0, ModelStore.countModelFiles(null));
        assertEquals(2, ModelStore.countModelFiles(java.util.Arrays.asList(
            "birefnet-general-lite.onnx", "vitmatte-small-distinctions-646.onnx",
            "birefnet-general.onnx.part", "readme.txt")));
    }

    @Test public void exportPlanSyncsCacheModelsMissingInSaf() {
        // v1.9 根因：模型在本地缓存、SAF 文件夹为空 -> 全部要同步进去
        Map<String, Long> local = new HashMap<>();
        local.put("birefnet-general-lite.onnx", 224000000L);
        local.put("vitmatte-small-distinctions-646.onnx", 114423212L);
        assertEquals(2, ModelStore.planCopy(local, new HashMap<>()).size());
        // SAF 已有同大小 -> 不重复拷贝
        assertEquals(0, ModelStore.planCopy(local, new HashMap<>(local)).size());
    }
}
