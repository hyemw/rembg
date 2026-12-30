package com.lin.koutu;

/** 证件照裁切与6寸排版的纯几何逻辑（无 Android 依赖，可 JVM 单测）。 */
public final class IdPhotoLayout {
    public static final class Size {
        public final String label; public final int w, h;
        Size(String label, int w, int h) { this.label = label; this.w = w; this.h = h; }
    }
    // 同尺寸合并一项（Lin 要求）：身份证与社保卡同为 358×441；护照与港澳通行证同为 390×567（33×48mm）
    public static final Size[] SIZES = {
        new Size("一寸 295×413（25×35mm）", 295, 413),
        new Size("二寸 413×579（35×49mm）", 413, 579),
        new Size("小二寸 413×531（35×45mm，护照/签证常用）", 413, 531),
        new Size("身份证/社保卡 358×441（26×32mm，建议白底）", 358, 441),
        new Size("护照/港澳通行证 390×567（33×48mm）", 390, 567),
        new Size("驾驶证 260×378（22×32mm，建议白底）", 260, 378),
    };
    public static final int ID_CARD_INDEX = 3; // 身份证/社保卡，选中时默认白底（可改）
    public static final int DRIVING_INDEX = 5; // 驾驶证，选中时默认白底（可改）
    public static final int SHEET_W = 1800, SHEET_H = 1200; // 6寸 300dpi

    /**
     * 按人物 alpha 包围盒算裁切矩形：人物高度约占画面 85%，水平居中，头顶留约 7% 空。
     * 返回 {left, top, width, height}（原图坐标，宽高比 = 目标宽高比，钳制在图内）。
     */
    public static int[] computeCrop(int imgW, int imgH, int bx, int by, int bw, int bh,
                                    int targetW, int targetH) {
        double aspect = (double) targetW / targetH;
        double cropH = bh / 0.85;
        double cropW = cropH * aspect;
        if (cropW < bw * 1.15) { cropW = bw * 1.15; cropH = cropW / aspect; }
        if (cropW > imgW) { cropW = imgW; cropH = cropW / aspect; }
        if (cropH > imgH) { cropH = imgH; cropW = cropH * aspect; }
        double cx = bx + bw / 2.0;
        double left = cx - cropW / 2.0;
        double top = by - cropH * 0.07;
        left = Math.max(0, Math.min(left, imgW - cropW));
        top = Math.max(0, Math.min(top, imgH - cropH));
        return new int[]{(int) Math.round(left), (int) Math.round(top),
                         (int) Math.round(cropW), (int) Math.round(cropH)};
    }

    /** 人脸定裁切：eyeDist 眼距，midX/midY 两眼中点。头高≈2.9×眼距，头顶≈眼线-1.35×眼距；
        裁切高=头高/0.65（头部占65%），头顶留白10%，水平以脸居中。 */
    public static int[] computeCropFace(int imgW,int imgH,double midX,double midY,double eyeDist,int targetW,int targetH){
        double headH=2.9*eyeDist, headTop=midY-1.35*eyeDist;
        double cropH=headH/0.65; double aspect=(double)targetW/targetH; double cropW=cropH*aspect;
        if(cropW>imgW){cropW=imgW;cropH=cropW/aspect;}
        if(cropH>imgH){cropH=imgH;cropW=cropH*aspect;}
        double left=midX-cropW/2, top=headTop-cropH*0.10;
        left=Math.max(0,Math.min(left,imgW-cropW)); top=Math.max(0,Math.min(top,imgH-cropH));
        return new int[]{(int)Math.round(left),(int)Math.round(top),(int)Math.round(cropW),(int)Math.round(cropH)};
    }
    /** 无脸回退：alpha包围盒顶部为头顶，头高≈包围盒高42%（上半身），同规范比例裁。 */
    public static int[] computeCropNorm(int imgW,int imgH,int bx,int by,int bw,int bh,int targetW,int targetH){
        double headH=bh*0.42; double cropH=headH/0.65; double aspect=(double)targetW/targetH; double cropW=cropH*aspect;
        if(cropW<bw*0.9){cropW=bw*0.9;cropH=cropW/aspect;}
        if(cropW>imgW){cropW=imgW;cropH=cropW/aspect;}
        if(cropH>imgH){cropH=imgH;cropW=cropH*aspect;}
        double left=bx+bw/2.0-cropW/2, top=by-cropH*0.10;
        left=Math.max(0,Math.min(left,imgW-cropW)); top=Math.max(0,Math.min(top,imgH-cropH));
        return new int[]{(int)Math.round(left),(int)Math.round(top),(int)Math.round(cropW),(int)Math.round(cropH)};
    }
    /** 手动微调：中心+裁切高（原图坐标）钳制。 */
    public static int[] cropFromCenter(int imgW,int imgH,double cx,double cy,double cropH,int targetW,int targetH){
        double aspect=(double)targetW/targetH; double cropW=cropH*aspect;
        if(cropW>imgW){cropW=imgW;cropH=cropW/aspect;}
        if(cropH>imgH){cropH=imgH;cropW=cropH*aspect;}
        double left=Math.max(0,Math.min(cx-cropW/2,imgW-cropW));
        double top=Math.max(0,Math.min(cy-cropH/2,imgH-cropH));
        return new int[]{(int)Math.round(left),(int)Math.round(top),(int)Math.round(cropW),(int)Math.round(cropH)};
    }
    /** 6寸排版：返回 {cols, rows, count}，含 20px 边距与 12px 间隔。 */
    public static int[] grid(int photoW, int photoH) {
        int margin = 20, gap = 12;
        int cols = Math.max(1, (SHEET_W - 2 * margin + gap) / (photoW + gap));
        int rows = Math.max(1, (SHEET_H - 2 * margin + gap) / (photoH + gap));
        // 横放更划算时自动转置照片
        int cols2 = Math.max(1, (SHEET_W - 2 * margin + gap) / (photoH + gap));
        int rows2 = Math.max(1, (SHEET_H - 2 * margin + gap) / (photoW + gap));
        if (cols2 * rows2 > cols * rows) return new int[]{cols2, rows2, cols2 * rows2, 1};
        return new int[]{cols, rows, cols * rows, 0};
    }
}
