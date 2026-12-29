package com.lin.koutu;

import org.junit.Test;
import static org.junit.Assert.*;

/** v1.1.0 边缘处理：去色污染方向 + trimap 三值/腐蚀。桌面与 pymatting/scipy 机械比对见 tools/verify_edge.py。 */
public class EdgeRefineTest {
    @Test public void decontaminateRecoversForegroundColor() {
        int w = 200, h = 120;
        int[] argb = new int[w * h], alpha = new int[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int a = x < 60 ? 255 : (x < 140 ? 255 - (x - 60) * 255 / 79 : 0);
            alpha[y * w + x] = a;
            int r = (200 * a + 30 * (255 - a)) / 255;
            int b = (30 * a + 220 * (255 - a)) / 255;
            argb[y * w + x] = (255 << 24) | (r << 16) | (30 << 8) | b;
        }
        int[] out = EdgeRefine.decontaminate(argb, w, h, alpha);
        long rSum = 0, bSum = 0, n = 0;
        for (int i = 0; i < w * h; i++) if (alpha[i] > 20 && alpha[i] < 235) {
            rSum += (out[i] >> 16) & 255; bSum += out[i] & 255; n++;
            assertEquals(alpha[i], (out[i] >>> 24));
        }
        assertTrue(n > 0);
        assertTrue("R 应恢复到前景红附近", rSum / n > 190);
        assertTrue("B 应去掉背景蓝", bSum / n < 40);
    }

    @Test public void trimapThreeValuesAndErosion() {
        int w = 100, h = 100;
        int[] alpha = new int[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            alpha[y * w + x] = (x >= 30 && x < 70 && y >= 30 && y < 70) ? 255 : 0;
        int[] tri = EdgeRefine.trimap(alpha, w, h);
        assertEquals(255, tri[50 * w + 50]);   // 前景中心腐蚀后仍确定
        assertEquals(0, tri[5 * w + 5]);       // 背景远处确定
        assertEquals(128, tri[50 * w + 30]);   // 边缘落入 unknown 带
        assertEquals(128, tri[50 * w + 26]);   // 背景侧腐蚀带
    }

    @Test public void alphaMattingRecoversSoftEdge() {
        // 红前景圆/蓝背景，baseAlpha 为硬边 mask，Alpha Matting 应给出软过渡且前景中心=255、远背景=0
        int w = 160, h = 160;
        int[] argb = new int[w * h], base = new int[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            double d = Math.hypot(x - 80, y - 80);
            double a = d < 38 ? 1 : (d > 44 ? 0 : (44 - d) / 6);
            int r = (int) (220 * a + 30 * (1 - a)), b = (int) (40 * a + 210 * (1 - a));
            argb[y * w + x] = (255 << 24) | (r << 16) | (60 << 8) | b;
            base[y * w + x] = d < 41 ? 255 : 0;
        }
        int[] alpha = EdgeRefine.alphaMatting(argb, w, h, base, 240, 10, 40);
        assertEquals(255, alpha[80 * w + 80]);
        assertEquals(0, alpha[2 * w + 2]);
        int soft = 0;
        for (int v : alpha) if (v > 10 && v < 245) soft++;
        assertTrue("应有软边缘像素", soft > 100);
        // 参数方向：前景阈值调低 -> 确定前景更多 -> unknown 更少
        EdgeRefine.alphaMatting(argb, w, h, base, 240, 10, 40);
        int unknownHigh = EdgeRefine.lastUnknownCount;
        EdgeRefine.alphaMatting(argb, w, h, base, 100, 10, 0);
        assertTrue(EdgeRefine.lastUnknownCount < unknownHigh);
    }

    @Test public void postProcessBinaryAndRemovesNoise() {
        int w = 100, h = 100;
        int[] alpha = new int[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            alpha[y * w + x] = (x >= 30 && x < 70 && y >= 30 && y < 70) ? 255 : 0;
        alpha[5 * w + 5] = 255; // 孤立噪点应被开运算去掉
        int[] out = EdgeRefine.postProcessMask(alpha, w, h);
        for (int v : out) assertTrue(v == 0 || v == 255); // 二值硬边
        assertEquals(255, out[50 * w + 50]);
        assertEquals(0, out[5 * w + 5]);
        assertEquals(0, out[2 * w + 2]);
    }

    @Test public void alphaMattingAdaptiveKeepsForeground() {
        // 平滑低对比（皮肤色前景/浅色背景）易不收敛场景：自适应应给出不塌陷结果并报实际腐蚀
        int w = 200, h = 200;
        int[] argb = new int[w * h], base = new int[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            double d = Math.hypot(x - 100, y - 100);
            double a = d < 55 ? 1 : (d > 65 ? 0 : (65 - d) / 10);
            int r = (int) (225 * a + 240 * (1 - a));
            int g = (int) (190 * a + 238 * (1 - a));
            int b = (int) (165 * a + 235 * (1 - a));
            argb[y * w + x] = (255 << 24) | (r << 16) | (g << 8) | b;
            base[y * w + x] = d < 60 ? 255 : 0;
        }
        int[] alpha = EdgeRefine.alphaMattingAdaptive(argb, w, h, base, 240, 10);
        assertFalse(EdgeRefine.alphaCollapsed(base, alpha));
        assertTrue(EdgeRefine.lastErodeUsed == 40 || EdgeRefine.lastErodeUsed == 20
            || EdgeRefine.lastErodeUsed == 10);
        assertTrue(EdgeRefine.lastAmAttempts >= 1 && EdgeRefine.lastAmAttempts <= 3);
        assertEquals(255, alpha[100 * w + 100]);
        assertEquals(0, alpha[2 * w + 2]);
    }

    @Test public void decontaminatePreservesDefiniteForeground() {
        int w=200,h=120; int[] argb=new int[w*h], alpha=new int[w*h];
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){int a=x<60?255:(x<140?255-(x-60)*255/79:0);
            alpha[y*w+x]=a; int r=(200*a+30*(255-a))/255, b=(30*a+220*(255-a))/255;
            argb[y*w+x]=(255<<24)|(r<<16)|(30<<8)|b;}
        int[] out=EdgeRefine.decontaminate(argb,w,h,alpha);
        for(int i=0;i<out.length;i++) if(alpha[i]>=250||alpha[i]<=5)
            assertEquals("确定前景/背景RGB必须逐字保留", argb[i]&0xFFFFFF, out[i]&0xFFFFFF);
    }
    @Test public void alphaCollapsedIgnoresBackgroundCleanup() {
        // 精修清掉背景残留(alpha 120->0)不是塌陷;核心前景变透明才是
        int[] before=new int[10000], cleaned=new int[10000], ghost=new int[10000];
        for(int i=0;i<10000;i++){ before[i]=i<4000?255:120;
            cleaned[i]=i<4000?255:0; ghost[i]=i<4000?40:0; }
        assertFalse(EdgeRefine.alphaCollapsed(before,cleaned));
        assertTrue(EdgeRefine.alphaCollapsed(before,ghost));
    }
    @Test public void alphaCollapsedDetectsGhost() {
        int[] before = new int[10000], ghost = new int[10000], ok = new int[10000];
        for (int i = 0; i < 10000; i++) {
            before[i] = i < 4500 ? 255 : 0;          // 前景 45%
            ghost[i] = i < 4500 ? 35 : 0;            // 发白鬼影：前景 alpha 骤降
            ok[i] = i < 4400 ? 255 : (i < 4600 ? 128 : 0); // 正常软边
        }
        assertTrue(EdgeRefine.alphaCollapsed(before, ghost));
        assertFalse(EdgeRefine.alphaCollapsed(before, ok));
        assertFalse(EdgeRefine.alphaCollapsed(new int[100], ghost)); // 本就全透明不判
    }
}
