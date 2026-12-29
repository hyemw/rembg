package com.lin.koutu;
import org.junit.Test;
import static org.junit.Assert.*;

public class IdPhotoLayoutTest {
    @Test public void sizesExact() {
        assertEquals(295, IdPhotoLayout.SIZES[0].w); assertEquals(413, IdPhotoLayout.SIZES[0].h);
        assertEquals(413, IdPhotoLayout.SIZES[1].w); assertEquals(579, IdPhotoLayout.SIZES[1].h);
        assertEquals(413, IdPhotoLayout.SIZES[2].w); assertEquals(531, IdPhotoLayout.SIZES[2].h);
        assertEquals(358, IdPhotoLayout.SIZES[3].w); assertEquals(441, IdPhotoLayout.SIZES[3].h);
        assertEquals(390, IdPhotoLayout.SIZES[4].w); assertEquals(567, IdPhotoLayout.SIZES[4].h);
        assertEquals(260, IdPhotoLayout.SIZES[5].w); assertEquals(378, IdPhotoLayout.SIZES[5].h);
        assertEquals(6, IdPhotoLayout.SIZES.length); // 同尺寸合并去重：身份证/社保卡、护照/港澳通行证各一项
        java.util.Set<String> seen = new java.util.HashSet<>();
        for (IdPhotoLayout.Size sz : IdPhotoLayout.SIZES)
            assertTrue("尺寸重复: " + sz.label, seen.add(sz.w + "x" + sz.h));
        assertTrue(IdPhotoLayout.SIZES[3].label.contains("身份证/社保卡"));
        assertTrue(IdPhotoLayout.SIZES[4].label.contains("护照/港澳通行证"));
        assertTrue(IdPhotoLayout.SIZES[5].label.contains("驾驶证"));
        assertEquals(3, IdPhotoLayout.ID_CARD_INDEX);
        assertEquals(5, IdPhotoLayout.DRIVING_INDEX);
        assertEquals(1800, IdPhotoLayout.SHEET_W); assertEquals(1200, IdPhotoLayout.SHEET_H);
    }
    @Test public void cropAspectAndInside() {
        // 1000x1500 图，人物框 x300 y200 w400 h900，一寸
        int[] c = IdPhotoLayout.computeCrop(1000, 1500, 300, 200, 400, 900, 295, 413);
        assertTrue(c[0] >= 0 && c[1] >= 0);
        assertTrue(c[0] + c[2] <= 1000 && c[1] + c[3] <= 1500);
        double aspect = (double) c[2] / c[3];
        assertEquals(295.0 / 413, aspect, 0.01);
        // 人物水平居中（裁切中心接近人物中心 500）
        assertEquals(500, c[0] + c[2] / 2, 30);
    }
    @Test public void gridCounts() {
        int[] g1 = IdPhotoLayout.grid(295, 413);
        assertTrue(g1[2] >= 8); // 一寸6寸至少8张
        int[] g2 = IdPhotoLayout.grid(413, 579);
        assertTrue(g2[2] >= 4);
        for (IdPhotoLayout.Size s : IdPhotoLayout.SIZES) {
            int[] g = IdPhotoLayout.grid(s.w, s.h);
            int pw = g[3] == 1 ? s.h : s.w, ph = g[3] == 1 ? s.w : s.h;
            assertTrue(g[0] * pw + (g[0] - 1) * 12 + 40 <= 1800);
            assertTrue(g[1] * ph + (g[1] - 1) * 12 + 40 <= 1200);
            assertEquals(g[0] * g[1], g[2]);
        }
    }
}
