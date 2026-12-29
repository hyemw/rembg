package com.lin.koutu;

/**
 * 边缘处理，移植自 rembg 源码（danielgatis/rembg, MIT）：
 * - decontaminate_cutout (rembg/bg.py)：foreground = estimate_foreground_ml(img/255, alpha/255)，
 *   输出 RGB=foreground、A=alpha。estimate_foreground_ml 来自 pymatting 1.1.16
 *   (pymatting/foreground/estimate_foreground_ml.py, MIT)，此处逐行等价移植
 *   _estimate_fb_ml：多层金字塔（层尺寸 w0^(i/n_levels)）、最近邻缩放、
 *   regularization=1e-5、gradient_weight=1.0、small_size=32、
 *   小层 10 次迭代、大层 2 次迭代、F/B 初值=alpha>0.9 / alpha<0.1 区域均色。
 *   唯一差别：pymatting 用 numba prange 并行更新（本身有竞态），这里顺序更新。
 * - trimap_from_mask (rembg/matting.py)：fg=mask>240、bg=mask<10，
 *   两者都用 10x10 全 1 结构腐蚀（scipy binary_erosion，bg 的 border_value=1、
 *   fg 的 border_value=0），其余填 128。
 * 纯 Java 无 Android 依赖，便于 JVM 桌面验证。
 */
public final class EdgeRefine {
    private EdgeRefine() {}

    /** 去边缘色污染。argb 为原图（alpha 忽略），alpha 0..255。返回新 argb 数组。 */
    public static int[] decontaminate(int[] argb, int w, int h, int[] alpha) {
        float[] img = new float[w * h * 3];
        float[] a = new float[w * h];
        for (int i = 0; i < w * h; i++) {
            img[i * 3] = ((argb[i] >> 16) & 0xFF) / 255f;
            img[i * 3 + 1] = ((argb[i] >> 8) & 0xFF) / 255f;
            img[i * 3 + 2] = (argb[i] & 0xFF) / 255f;
            a[i] = alpha[i] / 255f;
        }
        float[] fg = estimateForegroundMl(img, a, w, h);
        int[] out = new int[w * h];
        for (int i = 0; i < w * h; i++) {
            // v2.3.0: 确定前景(alpha>=250)与确定背景(<=5)RGB逐字保留原图,
            // 只改半透明边缘带;旧版全图替换,alpha软时头发整片被平滑发灰。
            if (alpha[i] >= 250 || alpha[i] <= 5) {
                out[i] = (alpha[i] << 24) | (argb[i] & 0xFFFFFF);
                continue;
            }
            int r = clamp255(fg[i * 3]), g = clamp255(fg[i * 3 + 1]), b = clamp255(fg[i * 3 + 2]);
            out[i] = (alpha[i] << 24) | (r << 16) | (g << 8) | b;
        }
        return out;
    }

    private static int clamp255(float v) {
        int x = (int) (v * 255f); // 与 rembg 一致：clip 后 astype(uint8) 截断
        return x < 0 ? 0 : Math.min(x, 255);
    }

    /** pymatting estimate_foreground_ml 默认参数等价实现，返回前景 RGB float[h*w*3]。 */
    static float[] estimateForegroundMl(float[] image, float[] alpha, int w0, int h0) {
        final float regularization = 1e-5f, gradientWeight = 1.0f;
        final int nSmall = 10, nBig = 2, smallSize = 32, depth = 3;

        float[] fMean = new float[depth], bMean = new float[depth];
        long fCount = 0, bCount = 0;
        for (int i = 0; i < w0 * h0; i++) {
            if (alpha[i] > 0.9f) { for (int c = 0; c < depth; c++) fMean[c] += image[i * 3 + c]; fCount++; }
            if (alpha[i] < 0.1f) { for (int c = 0; c < depth; c++) bMean[c] += image[i * 3 + c]; bCount++; }
        }
        for (int c = 0; c < depth; c++) { fMean[c] /= (fCount + 1e-5f); bMean[c] /= (bCount + 1e-5f); }

        int wPrev = 1, hPrev = 1;
        float[] fPrev = fMean.clone(), bPrev = bMean.clone();
        int nLevels = (int) Math.ceil(Math.log(Math.max(w0, h0)) / Math.log(2));
        if (nLevels < 1) nLevels = 1;

        float[] F = fPrev, B = bPrev;
        int[] dx = {-1, 1, 0, 0}, dy = {0, 0, -1, 1};
        for (int level = 0; level <= nLevels; level++) {
            int w = Math.max(1, Math.round((float) Math.pow(w0, (double) level / nLevels)));
            int h = Math.max(1, Math.round((float) Math.pow(h0, (double) level / nLevels)));
            float[] img = resizeNearest3(image, w0, h0, w, h);
            float[] al = resizeNearest1(alpha, w0, h0, w, h);
            F = resizeNearest3(fPrev, wPrev, hPrev, w, h);
            B = resizeNearest3(bPrev, wPrev, hPrev, w, h);
            int nIter = (w <= smallSize && h <= smallSize) ? nSmall : nBig;
            float[][] b = new float[2][depth];
            for (int iter = 0; iter < nIter; iter++) {
                for (int y = 0; y < h; y++) {
                    for (int x = 0; x < w; x++) {
                        int idx = y * w + x;
                        float a0 = al[idx], a1 = 1f - a0;
                        float a00 = a0 * a0, a01 = a0 * a1, a11 = a1 * a1;
                        for (int c = 0; c < depth; c++) {
                            b[0][c] = a0 * img[idx * 3 + c];
                            b[1][c] = a1 * img[idx * 3 + c];
                        }
                        for (int d = 0; d < 4; d++) {
                            int x2 = Math.max(0, Math.min(w - 1, x + dx[d]));
                            int y2 = Math.max(0, Math.min(h - 1, y + dy[d]));
                            int idx2 = y2 * w + x2;
                            float gradient = Math.abs(a0 - al[idx2]);
                            float da = regularization + gradientWeight * gradient;
                            a00 += da; a11 += da;
                            for (int c = 0; c < depth; c++) {
                                b[0][c] += da * F[idx2 * 3 + c];
                                b[1][c] += da * B[idx2 * 3 + c];
                            }
                        }
                        float invDet = 1f / (a00 * a11 - a01 * a01);
                        float b00 = invDet * a11, b01 = invDet * -a01, b11 = invDet * a00;
                        for (int c = 0; c < depth; c++) {
                            float fc = b00 * b[0][c] + b01 * b[1][c];
                            float bc = b01 * b[0][c] + b11 * b[1][c];
                            F[idx * 3 + c] = Math.max(0f, Math.min(1f, fc));
                            B[idx * 3 + c] = Math.max(0f, Math.min(1f, bc));
                        }
                    }
                }
            }
            fPrev = F; bPrev = B; wPrev = w; hPrev = h;
        }
        return F;
    }

    private static float[] resizeNearest3(float[] src, int wSrc, int hSrc, int wDst, int hDst) {
        float[] dst = new float[wDst * hDst * 3];
        for (int y = 0; y < hDst; y++) {
            int ySrc = Math.max(0, Math.min(hSrc - 1, y * hSrc / hDst));
            for (int x = 0; x < wDst; x++) {
                int xSrc = Math.max(0, Math.min(wSrc - 1, x * wSrc / wDst));
                System.arraycopy(src, (ySrc * wSrc + xSrc) * 3, dst, (y * wDst + x) * 3, 3);
            }
        }
        return dst;
    }

    private static float[] resizeNearest1(float[] src, int wSrc, int hSrc, int wDst, int hDst) {
        float[] dst = new float[wDst * hDst];
        for (int y = 0; y < hDst; y++) {
            int ySrc = Math.max(0, Math.min(hSrc - 1, y * hSrc / hDst));
            for (int x = 0; x < wDst; x++) {
                int xSrc = Math.max(0, Math.min(wSrc - 1, x * wSrc / wDst));
                dst[y * wDst + x] = src[ySrc * wSrc + xSrc];
            }
        }
        return dst;
    }

    /** rembg trimap_from_mask：返回 0/128/255 数组。erodeSize=10（源码默认）。 */
    public static int[] trimap(int[] alpha, int w, int h) {
        return trimap(alpha, w, h, 240, 10, 10);
    }

    public static int[] trimap(int[] alpha, int w, int h, int fgThresh, int bgThresh, int erodeSize) {
        boolean[] isFg = new boolean[w * h], isBg = new boolean[w * h];
        for (int i = 0; i < w * h; i++) {
            isFg[i] = alpha[i] > fgThresh;
            isBg[i] = alpha[i] < bgThresh;
        }
        if (erodeSize != 0) {
            isFg = erode(isFg, w, h, erodeSize, false);
            isBg = erode(isBg, w, h, erodeSize, true);
        }
        int[] out = new int[w * h];
        for (int i = 0; i < w * h; i++) out[i] = isFg[i] ? 255 : (isBg[i] ? 0 : 128);
        return out;
    }

    /** alpha 均值（0..255）。 */
    public static double alphaMean(int[] alpha) {
        long sum = 0; for (int v : alpha) sum += v;
        return alpha.length == 0 ? 0 : sum / (double) alpha.length;
    }

    /** 前景占比（alpha>200）。 */
    public static double fgFraction(int[] alpha) {
        int fg = 0; for (int v : alpha) if (v > 200) fg++;
        return alpha.length == 0 ? 0 : fg / (double) alpha.length;
    }

    /**
     * 精修结果校验：均值或前景占比相对精修前骤降（>40%）视为 alpha 被弄坏
     * （发白鬼影），调用方应回退精修前 alpha。精修前本就近乎全透明时不判。
     */
    public static boolean alphaCollapsed(int[] before, int[] after) {
        // v2.3.0: 只看精修前确定前景核心(before>200)在精修后的alpha均值。
        // 旧版看全图均值:精修清掉背景残留(alpha高)会让均值大降被误判塌陷,
        // 回退软蒙版=头发发灰+背景云雾。清背景不是塌陷,核心变透明才是。
        long coreSum = 0, coreN = 0;
        for (int i = 0; i < before.length; i++)
            if (before[i] > 200) { coreSum += after[i]; coreN++; }
        if (coreN < before.length * 0.02) return false;
        return coreSum / (double) coreN < 200 * 0.6;
    }

    /**
     * rembg bg.py post_process 移植：grey_opening（十字 kernel [[0,1,0],[1,1,1],[0,1,0]]）
     * -> gaussian_filter sigma=2（scipy 默认 truncate=4.0，半径 8，mode=reflect）
     * -> 阈值 127 二值化。输入/输出 alpha 0..255，结果为 0/255 硬边蒙版。
     */
    public static int[] postProcessMask(int[] alpha, int w, int h) {
        int[] eroded = greyErodeCross(alpha, w, h);
        int[] opened = greyDilateCross(eroded, w, h);
        float[] blurred = gaussianBlur(opened, w, h, 2.0);
        int[] out = new int[w * h];
        for (int i = 0; i < out.length; i++) out[i] = blurred[i] < 127f ? 0 : 255;
        return out;
    }

    private static int reflect(int i, int n) { // scipy mode='reflect'：(d c b a | a b c d | d c b a)
        if (n == 1) return 0;
        int period = 2 * n;
        i = ((i % period) + period) % period;
        return i < n ? i : period - 1 - i;
    }

    private static int[] greyErodeCross(int[] in, int w, int h) {
        int[] out = new int[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int m = in[y * w + x];
            m = Math.min(m, in[y * w + reflect(x - 1, w)]);
            m = Math.min(m, in[y * w + reflect(x + 1, w)]);
            m = Math.min(m, in[reflect(y - 1, h) * w + x]);
            m = Math.min(m, in[reflect(y + 1, h) * w + x]);
            out[y * w + x] = m;
        }
        return out;
    }

    private static int[] greyDilateCross(int[] in, int w, int h) {
        int[] out = new int[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int m = in[y * w + x];
            m = Math.max(m, in[y * w + reflect(x - 1, w)]);
            m = Math.max(m, in[y * w + reflect(x + 1, w)]);
            m = Math.max(m, in[reflect(y - 1, h) * w + x]);
            m = Math.max(m, in[reflect(y + 1, h) * w + x]);
            out[y * w + x] = m;
        }
        return out;
    }

    private static float[] gaussianBlur(int[] in, int w, int h, double sigma) {
        int radius = (int) (4.0 * sigma + 0.5); // scipy truncate=4.0
        double[] kernel = new double[2 * radius + 1];
        double sum = 0;
        for (int i = -radius; i <= radius; i++) {
            kernel[i + radius] = Math.exp(-(double) i * i / (2 * sigma * sigma));
            sum += kernel[i + radius];
        }
        for (int i = 0; i < kernel.length; i++) kernel[i] /= sum;
        float[] tmp = new float[w * h], out = new float[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            double s = 0;
            for (int i = -radius; i <= radius; i++) s += kernel[i + radius] * in[y * w + reflect(x + i, w)];
            tmp[y * w + x] = (float) s;
        }
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            double s = 0;
            for (int i = -radius; i <= radius; i++) s += kernel[i + radius] * tmp[reflect(y + i, h) * w + x];
            out[y * w + x] = (float) s;
        }
        return out;
    }

    // ---------- Alpha Matting（rembg bg.py alpha_matting_cutout + pymatting estimate_alpha_cf） ----------
    public static volatile int lastCgIterations, lastUnknownCount, lastMattingW, lastMattingH;
    public static volatile double lastCgResidual = 0;
    /** v2.2.0 自适应重试实际用的腐蚀值与尝试次数（状态栏报告）。 */
    public static volatile int lastErodeUsed = 40, lastAmAttempts = 1;
    /** 闭式解算子内存/耗时随像素涨，精修在最长边 1024 内算，alpha 再放大回原图。 */
    public static final int MATTING_MAX_SIDE = 1024;

    /**
     * Alpha Matting：trimap(fg/bg/erode) -> pymatting estimate_alpha_cf
     * （Levin 闭式 Laplacian，epsilon=1e-7、radius=1，解 L_U x = -R·m，
     * pymatting 用 ichol 预条件 CG rtol=1e-7；这里 Jacobi 预条件 CG rtol=1e-6，
     * 同一线性系统，解的差别在容差内）。返回原图尺寸 alpha 0..255。
     * 无确定前景/背景时抛 IllegalStateException，调用方回退原 mask（对应 rembg 的 ValueError 回退）。
     */
    public static int[] alphaMatting(int[] argb, int w, int h, int[] baseAlpha,
                                     int fgThresh, int bgThresh, int erodeSize) {
        int mw = w, mh = h;
        int[] mArgb = argb, mAlpha = baseAlpha;
        int longest = Math.max(w, h);
        if (longest > MATTING_MAX_SIDE) {
            double s = (double) MATTING_MAX_SIDE / longest;
            mw = Math.max(2, (int) Math.round(w * s));
            mh = Math.max(2, (int) Math.round(h * s));
            mArgb = resizeBilinearArgb(argb, w, h, mw, mh);
            mAlpha = resizeBilinear1(baseAlpha, w, h, mw, mh);
        }
        lastMattingW = mw; lastMattingH = mh;
        int[] tri = trimap(mAlpha, mw, mh, fgThresh, bgThresh, erodeSize);
        float[] alpha = estimateAlphaCf(mArgb, tri, mw, mh, mAlpha);
        int[] outSmall = new int[mw * mh];
        for (int i = 0; i < outSmall.length; i++)
            outSmall[i] = Math.max(0, Math.min(255, Math.round(alpha[i] * 255f)));
        if (mw == w && mh == h) return outSmall;
        return resizeBilinear1(outSmall, mw, mh, w, h);
    }

    /**
     * v2.2.0 自适应 Alpha Matting（Lin 实测效果最好，保留 240/10/40 优先）：
     * 先腐蚀 40（精修带最宽、效果最好）；求解不收敛或结果 alphaCollapsed 时
     * 自动降腐蚀 20 -> 10 重试（未知区变小、系统更好解），状态栏报实际腐蚀值。
     * 三档都失败才抛错，调用方回退原 mask。
     */
    public static int[] alphaMattingAdaptive(int[] argb, int w, int h, int[] baseAlpha,
                                             int fgThresh, int bgThresh) {
        int[] erodes = {40, 20, 10};
        RuntimeException lastErr = null;
        for (int i = 0; i < erodes.length; i++) {
            lastAmAttempts = i + 1;
            try {
                int[] refined = alphaMatting(argb, w, h, baseAlpha, fgThresh, bgThresh, erodes[i]);
                if (alphaCollapsed(baseAlpha, refined)) {
                    lastErr = new IllegalStateException(
                        "Alpha Matting 腐蚀 " + erodes[i] + " 结果 alpha 骤降");
                    continue;
                }
                lastErodeUsed = erodes[i];
                return refined;
            } catch (RuntimeException e) {
                lastErr = e;
            }
        }
        lastErodeUsed = 0;
        throw lastErr != null ? lastErr
            : new IllegalStateException("Alpha Matting 三档腐蚀均失败");
    }

    /**
     * pymatting estimate_alpha_cf 等价实现，trimap 0/128/255，返回 alpha 0..1。
     * v2.2.0：CG 初值用原 mask alpha（initAlpha，未知区取其值）而非 0，
     * 起点离真解近、迭代少；即使迭代上限截断，未知区也停在原 mask 附近，
     * 不再整体发白。线性系统不变，收敛解与初值无关。
     */
    static float[] estimateAlphaCf(int[] argb, int[] trimap, int w, int h, int[] initAlpha) {
        int n = w * h;
        int[] index = new int[n];
        java.util.Arrays.fill(index, -1);
        int unknown = 0; boolean hasFg = false, hasBg = false;
        for (int i = 0; i < n; i++) {
            if (trimap[i] == 128) index[i] = unknown++;
            else if (trimap[i] == 255) hasFg = true;
            else hasBg = true;
        }
        lastUnknownCount = unknown;
        float[] alpha = new float[n];
        for (int i = 0; i < n; i++) alpha[i] = trimap[i] / 255f;
        if (unknown == 0) { lastCgIterations = 0; return alpha; }
        if (!hasFg || !hasBg)
            throw new IllegalStateException("Alpha Matting 无确定" + (!hasFg ? "前景" : "背景")
                + "像素，请调低前景阈值或调高背景阈值");

        // 构建未知像素行的 Laplacian 5x5 模板（radius=1，窗口 3x3）
        float[] stencil = new float[unknown * 25];
        double[] rhs = new double[unknown];
        final double epsilon = 1e-7;
        double[][] c = new double[9][3];
        for (int y = 1; y < h - 1; y++) {
            for (int x = 1; x < w - 1; x++) {
                boolean allKnown = true;
                for (int dy = -1; dy <= 1 && allKnown; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                        if (trimap[(y + dy) * w + x + dx] == 128) { allKnown = false; break; }
                if (allKnown) continue;
                double[] mean = new double[3];
                for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                    int p = argb[(y + dy) * w + x + dx];
                    mean[0] += ((p >> 16) & 255) / 255.0;
                    mean[1] += ((p >> 8) & 255) / 255.0;
                    mean[2] += (p & 255) / 255.0;
                }
                for (int ch = 0; ch < 3; ch++) mean[ch] /= 9.0;
                int k = 0;
                for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++, k++) {
                    int p = argb[(y + dy) * w + x + dx];
                    c[k][0] = ((p >> 16) & 255) / 255.0 - mean[0];
                    c[k][1] = ((p >> 8) & 255) / 255.0 - mean[1];
                    c[k][2] = (p & 255) / 255.0 - mean[2];
                }
                double a00 = epsilon, a01 = 0, a02 = 0, a11 = epsilon, a12 = 0, a22 = epsilon;
                for (int i = 0; i < 9; i++) {
                    a00 += c[i][0] * c[i][0] / 9; a01 += c[i][0] * c[i][1] / 9;
                    a02 += c[i][0] * c[i][2] / 9; a11 += c[i][1] * c[i][1] / 9;
                    a12 += c[i][1] * c[i][2] / 9; a22 += c[i][2] * c[i][2] / 9;
                }
                double det = a00 * a12 * a12 + a01 * a01 * a22 + a02 * a02 * a11
                           - a00 * a11 * a22 - 2 * a01 * a02 * a12;
                double invDet = 1.0 / det;
                double m00 = (a12 * a12 - a11 * a22) * invDet;
                double m01 = (a01 * a22 - a02 * a12) * invDet;
                double m02 = (a02 * a11 - a01 * a12) * invDet;
                double m11 = (a02 * a02 - a00 * a22) * invDet;
                double m12 = (a00 * a12 - a01 * a02) * invDet;
                double m22 = (a01 * a01 - a00 * a11) * invDet;
                for (int i = 0; i < 9; i++) {
                    int xi = x + (i % 3) - 1, yi = y + (i / 3) - 1;
                    int row = index[yi * w + xi];
                    if (row < 0) continue;
                    double c0 = m00 * c[i][0] + m01 * c[i][1] + m02 * c[i][2];
                    double c1 = m01 * c[i][0] + m11 * c[i][1] + m12 * c[i][2];
                    double c2 = m02 * c[i][0] + m12 * c[i][1] + m22 * c[i][2];
                    for (int j = 0; j < 9; j++) {
                        int xj = x + (j % 3) - 1, yj = y + (j / 3) - 1;
                        double temp = c0 * c[j][0] + c1 * c[j][1] + c2 * c[j][2];
                        double value = (i == j ? 1.0 : 0.0) - (1.0 + temp) / 9.0;
                        int off = (yj - yi + 2) * 5 + (xj - xi + 2);
                        stencil[row * 25 + off] += (float) value;
                        if (trimap[yj * w + xj] == 255) rhs[row] -= value; // -R·m，m=前景1
                    }
                }
            }
        }

        // Jacobi 预条件 CG
        int[] ux = new int[unknown], uy = new int[unknown];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int id = index[y * w + x];
            if (id >= 0) { ux[id] = x; uy[id] = y; }
        }
        double[] xv = new double[unknown], r = rhs.clone(), z = new double[unknown], p = new double[unknown];
        double[] diag = new double[unknown];
        // 初值 = 原 mask alpha；r = rhs - A·x0
        for (int i = 0; i < unknown; i++)
            xv[i] = initAlpha[uy[i] * w + ux[i]] / 255.0;
        double[] ax0 = new double[unknown];
        matvec(stencil, index, ux, uy, w, h, xv, ax0);
        for (int i = 0; i < unknown; i++) {
            r[i] = rhs[i] - ax0[i];
            diag[i] = stencil[i * 25 + 12];
            if (Math.abs(diag[i]) < 1e-12) diag[i] = 1e-12;
            z[i] = r[i] / diag[i]; p[i] = z[i];
        }
        double rz = dot(r, z), normB = Math.sqrt(dot(rhs, rhs));
        if (normB == 0) normB = 1;
        int iter = 0;
        double[] ap = new double[unknown];
        for (; iter < 2000; iter++) {
            matvec(stencil, index, ux, uy, w, h, p, ap);
            double pAp = dot(p, ap);
            if (pAp <= 0) break;
            double aStep = rz / pAp;
            for (int i = 0; i < unknown; i++) { xv[i] += aStep * p[i]; r[i] -= aStep * ap[i]; }
            if (Math.sqrt(dot(r, r)) / normB < 1e-6) { iter++; break; }
            for (int i = 0; i < unknown; i++) z[i] = r[i] / diag[i];
            double rzNew = dot(r, z), beta = rzNew / rz;
            for (int i = 0; i < unknown; i++) p[i] = z[i] + beta * p[i];
            rz = rzNew;
        }
        lastCgIterations = iter;
        lastCgResidual = Math.sqrt(dot(r, r)) / normB;
        // 未收敛的解会整体发白（未知区 alpha 停在初值 0 附近），宁可抛错让调用方回退原 mask
        if (lastCgResidual > 5e-3)
            throw new IllegalStateException("Alpha Matting 求解未收敛（残差 "
                + String.format("%.4f", lastCgResidual) + "，迭代 " + iter + "），已回退");
        for (int i = 0; i < n; i++) if (index[i] >= 0)
            alpha[i] = (float) Math.max(0, Math.min(1, xv[index[i]]));
        return alpha;
    }

    private static double dot(double[] a, double[] b) {
        double s = 0; for (int i = 0; i < a.length; i++) s += a[i] * b[i]; return s;
    }

    private static void matvec(float[] stencil, int[] index, int[] ux, int[] uy,
                               int w, int h, double[] in, double[] out) {
        for (int row = 0; row < ux.length; row++) {
            double sum = 0;
            for (int dy = -2; dy <= 2; dy++) {
                int y = uy[row] + dy; if (y < 0 || y >= h) continue;
                for (int dx = -2; dx <= 2; dx++) {
                    int x = ux[row] + dx; if (x < 0 || x >= w) continue;
                    int col = index[y * w + x];
                    if (col >= 0) sum += stencil[row * 25 + (dy + 2) * 5 + dx + 2] * in[col];
                }
            }
            out[row] = sum;
        }
    }

    static int[] resizeBilinear1(int[] src, int w, int h, int nw, int nh) {
        int[] out = new int[nw * nh];
        for (int y = 0; y < nh; y++) {
            double sy = (y + 0.5) * h / nh - 0.5;
            int y0 = Math.max(0, Math.min(h - 1, (int) Math.floor(sy)));
            int y1 = Math.min(h - 1, y0 + 1);
            double fy = Math.max(0, Math.min(1, sy - y0));
            for (int x = 0; x < nw; x++) {
                double sx = (x + 0.5) * w / nw - 0.5;
                int x0 = Math.max(0, Math.min(w - 1, (int) Math.floor(sx)));
                int x1 = Math.min(w - 1, x0 + 1);
                double fx = Math.max(0, Math.min(1, sx - x0));
                double v = src[y0 * w + x0] * (1 - fx) * (1 - fy) + src[y0 * w + x1] * fx * (1 - fy)
                         + src[y1 * w + x0] * (1 - fx) * fy + src[y1 * w + x1] * fx * fy;
                out[y * nw + x] = (int) Math.round(v);
            }
        }
        return out;
    }

    static int[] resizeBilinearArgb(int[] src, int w, int h, int nw, int nh) {
        int[] out = new int[nw * nh];
        for (int ch = 0; ch < 4; ch++) {
            int shift = 24 - ch * 8;
            int[] plane = new int[w * h];
            for (int i = 0; i < plane.length; i++) plane[i] = (src[i] >> shift) & 255;
            int[] small = resizeBilinear1(plane, w, h, nw, nh);
            for (int i = 0; i < out.length; i++) out[i] |= small[i] << shift;
        }
        return out;
    }

    /** scipy binary_erosion 等价：size×size 窗口内全为真才保留（积分图加速）。 */
    static boolean[] erode(boolean[] in, int w, int h, int size, boolean borderValue) {
        int lo = -(size / 2), hi = size - 1 + lo; // 10 -> -5..4
        int[] integral = new int[(w + 1) * (h + 1)];
        for (int y = 0; y < h; y++) {
            int rowSum = 0;
            for (int x = 0; x < w; x++) {
                rowSum += in[y * w + x] ? 1 : 0;
                integral[(y + 1) * (w + 1) + x + 1] = integral[y * (w + 1) + x + 1] + rowSum;
            }
        }
        boolean[] out = new boolean[w * h];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int x0 = x + lo, x1 = x + hi, y0 = y + lo, y1 = y + hi;
                int cx0 = Math.max(0, x0), cx1 = Math.min(w - 1, x1);
                int cy0 = Math.max(0, y0), cy1 = Math.min(h - 1, y1);
                int sum = integral[(cy1 + 1) * (w + 1) + cx1 + 1]
                        - integral[cy0 * (w + 1) + cx1 + 1]
                        - integral[(cy1 + 1) * (w + 1) + cx0]
                        + integral[cy0 * (w + 1) + cx0];
                int inside = (cx1 - cx0 + 1) * (cy1 - cy0 + 1);
                int outside = size * size - inside;
                out[y * w + x] = sum == inside && (borderValue || outside == 0);
            }
        }
        return out;
    }
}
