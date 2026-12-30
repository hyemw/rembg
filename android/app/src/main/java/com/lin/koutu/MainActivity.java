package com.lin.koutu;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ContentValues;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.content.res.ColorStateList;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.PointF;
import android.media.FaceDetector;
import android.view.MotionEvent;
import android.graphics.Typeface;
import android.graphics.drawable.BitmapDrawable;
import android.graphics.drawable.GradientDrawable;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.provider.DocumentsContract;
import android.provider.MediaStore;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.reflect.Method;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.FloatBuffer;
import java.security.MessageDigest;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * v3.5.0：回退 ML Kit（真机效果不如 v3.3.0），恢复系统 FaceDetector 裁切，versionCode 24 可覆盖 v3.4.1。
 * v3.3.0：证件照真裁切——FaceDetector定位人脸按规范裁（头占65%/头顶留白10%），
 * 预览即最终证件照，拖动/双指缩放微调；无脸回退alpha规范裁。旧版预览不裁、按全身85%裁头部太小。
 * v3.2.0：主页证件照大卡下加「常用用途」网格（身份证/驾驶证/简历/护照港澳 +
 * 一寸/二寸/小二寸），点入预选尺寸与推荐底色；制作页尺寸加驾驶证 260×378，
 * 共 6 个两行等宽 3+3。
 * v3.1.0：主页品牌区（深蓝渐变+红白蓝示例图）+ 证件照大卡 + 彩色小卡，字体行高 1.5 防裁切。
 * v3.0.0：三层结构重构——主页用途菜单（证件照/换底色/抠图透明底/6寸排版）/
 * 制作页简化（无模型名无开关）/ 设置后台（主模型+边缘两模型+开关+存放管理）；
 * 改名「红白蓝证件照」；边缘只留 small/base distinctions，composition 遗留可删。
 * v2.0.0：边缘模型选择移到主界面「边缘处理」区（ViTMatte 开关下方 3 行），
 * 设置只做模型存放管理（已安装/删除/文件夹/复制路径/手动放入指引）。
 * v1.9.0：设置「打开文件夹」打开空白修复——根因：迁移只搬旧目录
 * (Android/data/models、私有 models)，没搬推理缓存 models-cache；未选文件夹时
 * 下载的模型只在缓存，选好文件夹后 SAF 目录仍是空的，打开自然什么都没有。
 * 另：复制路径未选时复制的是提示文字、设置路径显示不刷新、打开无数量反馈。
 * 修复：迁移/打开前把缓存+旧目录模型全部同步进 SAF 并校验；打开前报路径+模型数；
 * intent 带 ClipData 授权，无处理者回退系统文件夹选择器定位该目录；复制真实路径。
 * v1.7.0：打开文件夹失效修复——Android/data 受限 intent 直达不了，模型目录改 SAF
 * 用户选定文件夹（建议 Download/红白蓝证件照/models），持久授权，打开/手动放入/删除都走该目录；
 * 推理用本地缓存副本（按需从 SAF 同步，只留当前分割+当前边缘模型，防双份占满）。
 * ViTMatte 3 个 checkpoint 进设置可选可下载；勾选才下载，未下载开关默认关、不预下载。
 * v1.6.0：布局等宽修复；模型区只显示 3 个分割模型，删除/路径/手动放入移到设置。
 * v1.5.0：已安装模型统一列表管理（查看/下载/删除，含遗留模型）。
 * v1.4.0：Material 3 配色对比度审计修复 + 模型清单精简为 3 个。
 * v1.3.0：Material 3 风格界面 + 并发/保存修复。
 * 旧版“总是显示稍后”根因：推理、下载、保存共用一条单线程队列且 busy 时直接丢弃操作，
 * 保存排在长推理后面看起来像没反应；NNAPI 每次建 session 都重新编译且无缓存。
 * 本版：推理/下载/保存三条独立队列，保存用点击瞬间的结果快照立即执行；
 * 任务带代号，过期结果丢弃不排队堆积；状态分阶段+已用时+可取消；
 * 推理改 XNNPACK 优先（无编译等待），CPU 回退。
 */
public class MainActivity extends Activity {
    // 三条独立队列：保存永远不排在推理/下载后面
    private final ExecutorService workExec = Executors.newSingleThreadExecutor();
    private final ExecutorService downloadExec = Executors.newSingleThreadExecutor();
    private final ExecutorService saveExec = Executors.newSingleThreadExecutor();
    private final AtomicInteger workGen = new AtomicInteger();
    private volatile boolean downloading;
    private volatile HttpURLConnection activeConn;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private long stageStartMs;
    private String stageText = "";
    private final Runnable ticker = new Runnable() {
        public void run() {
            if (stageStartMs > 0) {
                long s = (System.currentTimeMillis() - stageStartMs) / 1000;
                if (status != null) status.setText(stageText + (s >= 2 ? "（已用 " + s + " 秒）" : ""));
                ui.postDelayed(this, 1000);
            }
        }
    };

    private TextView status, modelTotal;
    private LinearLayout modelList;
    private int modelIndex = 1; // 默认 BiRefNet-Lite（ISNet 已从主界面去掉）
    private ProgressBar progress;
    private Button cancelBtn, saveBtn;
    private ImageView preview;
    private Bitmap original, cutout, maskBmp;
    private int[] baseAlpha, finalAlpha, alphaBox;
    private double faceMidX=-1,faceMidY,faceEyeDist; private boolean manualCrop; private double manCx,manCy,manCropH;
    private int[] postAlphaCache; private int[] postAlphaSrc;
    private int[] vitAlphaCache; private int[] vitAlphaSrc; private String vitAlphaVariant;
    private TextView vitNote; private LinearLayout vitListMain;
    private final TextView[] vitSubs = new TextView[2];
    private volatile String vitDownloadingVariant; private volatile int vitDownloadPct = -1;
    private Switch deconSw, vitSw, alphaSw, onlyMaskSw, postSw;
    // v3.0.0 三层结构：主页用途菜单 / 制作页 / 设置后台。开关状态用字段存，
    // 设置页的 Switch 只是编辑入口，流水线读字段（制作页不出现模型与开关）。
    private int mode = 0; // 0证件照 1换底色 2抠图透明底 3六寸排版
    private boolean onHome = true;
    private boolean vitOn = true, deconOn = true, postOn = false, alphaOn = false, onlyMaskOn = false;
    private static final String[] MODE_TITLES = {"证件照", "换底色", "抠图透明底", "6寸排版打印"};
    private Uri originalUri;
    private String presetNote = ""; // 主页常用用途点入时的预选提示（制作页状态栏显示）
    private int bgIndex = 0;        // 0透明 1白 2蓝 3红
    private int viewIndex = 0;      // 0抠图 1原图
    private int idIndex = 0;
    private Button[] bgChips, viewChips, idChips;
    private boolean suppress;
    private OrtEnvironment env;
    private OrtSession session, vitSession;
    private String sessionModelId, providerUsed = "", vitProviderUsed = "";

    private static final String VIT_SHA256 = "d232841ac9d9657df3e62f6c92ed425ee25df18d337245cd8b903fc1ba183631";
    private String vitVariant = "small-distinctions-646";
    private Uri safTreeUri; // SAF 模型文件夹（持久授权），null=未授权
    private String vitSessionVariant;
    // Alpha Matting 固定默认（Lin 要求去掉滑杆，保持默认效果与电脑版一致）
    private static final int AM_FG = 240, AM_BG = 10; // 腐蚀自适应 40->20->10（EdgeRefine）
    private static final int REQ_PICK = 1, REQ_CAMERA = 2, REQ_TREE = 3;

    // Material 3 配色（跟随系统深浅色）
    private boolean dark;
    private int cPrimary, cOnPrimary, cPrimaryContainer, cOnPrimaryContainer;
    private int cSurface, cSurfaceCard, cSurfaceVariant, cOnSurface, cOnSurfaceVariant, cOutline;

    @Override protected void onCreate(Bundle s) {
        super.onCreate(s);
        // v2.3.0 闪退防护:未捕获异常落盘 crash.log,下次启动状态栏报出;native崩溃无法捕获,靠内存防护
        Thread.setDefaultUncaughtExceptionHandler((t, e) -> {
            try (java.io.PrintWriter pw = new java.io.PrintWriter(
                    new FileOutputStream(new File(getFilesDir(), "crash.log"), true))) {
                pw.println(new java.util.Date() + " thread=" + t.getName());
                e.printStackTrace(pw);
            } catch (Exception ignored) {}
            android.os.Process.killProcess(android.os.Process.myPid());
        });
        dark = (getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK)
                == Configuration.UI_MODE_NIGHT_YES;
        if (dark) {
            cPrimary = 0xFFD0BCFF; cOnPrimary = 0xFF381E72;
            cPrimaryContainer = 0xFF4F378B; cOnPrimaryContainer = 0xFFEADDFF;
            cSurface = 0xFF141218; cSurfaceCard = 0xFF211F26; cSurfaceVariant = 0xFF49454F;
            cOnSurface = 0xFFE6E0E9; cOnSurfaceVariant = 0xFFCAC4D0; cOutline = 0xFF938F99;
        } else {
            cPrimary = 0xFF6750A4; cOnPrimary = 0xFFFFFFFF;
            cPrimaryContainer = 0xFFEADDFF; cOnPrimaryContainer = 0xFF21005D;
            cSurface = 0xFFFEF7FF; cSurfaceCard = 0xFFF3EDF7; cSurfaceVariant = 0xFFE7E0EC;
            cOnSurface = 0xFF1D1B20; cOnSurfaceVariant = 0xFF49454F; cOutline = 0xFF79747E;
        }
        SharedPreferences prefs = getSharedPreferences("koutu", MODE_PRIVATE);
        vitVariant = prefs.getString("vitVariant", "small-distinctions-646");
        vitVariant = ModelStore.vitVariant(vitVariant).variant; // 已移除的 variant 自动切默认
        String tree = prefs.getString("safTreeUri", null);
        if (tree != null) {
            Uri u = Uri.parse(tree);
            for (android.content.UriPermission perm : getContentResolver().getPersistedUriPermissions())
                if (perm.getUri().equals(u) && perm.isWritePermission()) safTreeUri = u;
        }
        if (modelIndex == 0) modelIndex = 1;
        vitOn = prefs.getBoolean("vitOn", true);
        postOn = prefs.getBoolean("postOn", false);
        buildUi();
        refreshModelList();
        migrateModelsAsync();
        File crashLog = new File(getFilesDir(), "crash.log");
        if (crashLog.exists() && crashLog.length() > 0)
            setStatus("上次运行异常退出，日志已保存（crash.log " + crashLog.length()
                + " 字节）。选图即可抠图，图片全程本地处理。");
        else
            setStatus("选一个用途开始，图片全程本地处理不上传。");
    }

    // ---------- Material 3 风格组件 ----------
    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }
    private GradientDrawable rounded(int color, int radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color); d.setCornerRadius(dp(radiusDp)); return d;
    }
    private LinearLayout card() {
        LinearLayout c = new LinearLayout(this);
        c.setOrientation(LinearLayout.VERTICAL);
        c.setBackground(rounded(cSurfaceCard, 24));
        c.setPadding(dp(20), dp(18), dp(20), dp(18));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, 0, dp(16)); c.setLayoutParams(lp);
        return c;
    }
    private TextView text(String t, int sp, int color, boolean bold) {
        TextView v = new TextView(this);
        v.setText(t); v.setTextSize(sp); v.setTextColor(color);
        if (bold) v.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        v.setLineSpacing(0, 1.5f);
        v.setIncludeFontPadding(true);
        return v;
    }
    private TextView cardTitle(String t) {
        TextView v = text(t, 17, cOnSurface, true);
        v.setPadding(0, 0, 0, dp(6)); return v;
    }
    private TextView note(String t) {
        TextView v = text(t, 13, cOnSurfaceVariant, false);
        v.setPadding(0, dp(2), 0, dp(10)); return v;
    }
    private Button filledBtn(String t, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(t); b.setTextSize(15); b.setAllCaps(false);
        b.setTextColor(cOnPrimary); b.setBackground(rounded(cPrimary, 24));
        b.setPadding(dp(20), dp(10), dp(20), dp(10));
        b.setOnClickListener(l); return b;
    }
    private Button tonalBtn(String t, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(t); b.setTextSize(15); b.setAllCaps(false);
        b.setTextColor(cOnPrimaryContainer); b.setBackground(rounded(cPrimaryContainer, 24));
        b.setPadding(dp(18), dp(10), dp(18), dp(10));
        b.setOnClickListener(l); return b;
    }
    private Button chip(String t) {
        Button b = new Button(this);
        b.setText(t); b.setTextSize(14); b.setAllCaps(false);
        b.setPadding(dp(16), dp(8), dp(16), dp(8));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, dp(8), dp(8)); b.setLayoutParams(lp);
        return b;
    }
    private void styleChips(Button[] chips, int selected) {
        for (int i = 0; i < chips.length; i++) {
            boolean sel = i == selected;
            chips[i].setTextColor(sel ? cOnPrimaryContainer : cOnSurfaceVariant);
            GradientDrawable d = rounded(sel ? cPrimaryContainer : cSurface, 16);
            d.setStroke(dp(1), sel ? cPrimaryContainer : cOutline);
            chips[i].setBackground(d);
        }
    }
    private LinearLayout chipRow(Button[] chips) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        for (Button b : chips) row.addView(b);
        HorizontalScrollView hsv = new HorizontalScrollView(this);
        hsv.setHorizontalScrollBarEnabled(false); hsv.addView(row);
        LinearLayout wrap = new LinearLayout(this); wrap.addView(hsv);
        return wrap;
    }
    /** 等宽行：背景色四等分，避免横向溢出截断。 */
    private LinearLayout equalRow(Button[] chips) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        for (int i = 0; i < chips.length; i++) {
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
            lp.setMargins(0, 0, i == chips.length - 1 ? 0 : dp(6), dp(8));
            chips[i].setLayoutParams(lp);
            chips[i].setTextSize(13);
            chips[i].setPadding(dp(4), dp(8), dp(4), dp(8));
            chips[i].setSingleLine(true);
            row.addView(chips[i]);
        }
        return row;
    }
    /** 开关行：左标题+备注小字，右 Switch。返回 Switch。 */
    private Switch switchRow(LinearLayout parent, String title, String desc, boolean checked) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp(8), 0, dp(8));
        LinearLayout texts = new LinearLayout(this);
        texts.setOrientation(LinearLayout.VERTICAL);
        texts.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        texts.addView(text(title, 16, cOnSurface, false));
        TextView descView = text(desc, 13, cOnSurfaceVariant, false);
        texts.addView(descView);
        row.addView(texts);
        Switch sw = new Switch(this);
        // Material 3 配对：开=primary 轨/onPrimary 钮，关=outline 轨/surface 钮（轨道与卡片对比≥3:1）
        int[][] states = {{android.R.attr.state_checked}, {}};
        sw.setTrackTintList(new ColorStateList(states, new int[]{cPrimary, cOutline}));
        sw.setThumbTintList(new ColorStateList(states, new int[]{cOnPrimary, cSurface}));
        sw.setChecked(checked); sw.setTag(descView);
        row.addView(sw);
        parent.addView(row);
        return sw;
    }


    /** 示例证件照小图：纯色底 + 人像剪影（头+肩），无真人照片。 */
    private View samplePhoto(int bg, int fg) {
        View v = new View(this) {
            @Override protected void onDraw(Canvas c) {
                Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
                float w = getWidth(), h = getHeight(), r = dp(10);
                paint.setColor(bg);
                c.drawRoundRect(0, 0, w, h, r, r, paint);
                c.save();
                android.graphics.Path clip = new android.graphics.Path();
                clip.addRoundRect(0, 0, w, h, r, r, android.graphics.Path.Direction.CW);
                c.clipPath(clip);
                paint.setColor(fg);
                c.drawCircle(w / 2f, h * 0.42f, w * 0.21f, paint);
                c.drawOval(w * 0.16f, h * 0.66f, w * 0.84f, h * 1.18f, paint);
                c.restore();
            }
        };
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(64), dp(84));
        lp.setMargins(0, 0, dp(12), 0); v.setLayoutParams(lp);
        return v;
    }
    private GradientDrawable gradient(int c1, int c2, int radiusDp) {
        GradientDrawable d = new GradientDrawable(
            GradientDrawable.Orientation.TL_BR, new int[]{c1, c2});
        d.setCornerRadius(dp(radiusDp)); return d;
    }
    /** 彩色图标圆底 + 白色粗字形。 */
    private TextView iconCircle(String glyph, int bgColor, int sizeDp, int glyphSp) {
        TextView v = text(glyph, glyphSp, 0xFFFFFFFF, true);
        v.setGravity(Gravity.CENTER);
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL); d.setColor(bgColor);
        v.setBackground(d);
        v.setLayoutParams(new LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp)));
        return v;
    }

    private void buildUi() { showHome(); }

    /** 第一层：主页用途菜单。品牌区 + 证件照大卡 + 小卡，先问用途。 */
    private void showHome() {
        onHome = true;
        modelList = null; vitListMain = null; status = null; progress = null; cancelBtn = null;
        FrameLayout frame = new FrameLayout(this);
        frame.setBackgroundColor(cSurface);
        ScrollView sv = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(20), dp(20), dp(20), dp(28));

        // 顶部品牌区：深蓝渐变 + 大标题 + 红/白/蓝示例小图
        LinearLayout brand = new LinearLayout(this);
        brand.setOrientation(LinearLayout.VERTICAL);
        brand.setBackground(gradient(0xFF0B2E6B, 0xFF1565C0, 28));
        brand.setPadding(dp(24), dp(24), dp(24), dp(24));
        LinearLayout titleRow = new LinearLayout(this);
        titleRow.setOrientation(LinearLayout.HORIZONTAL);
        titleRow.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = text("红白蓝证件照", 32, 0xFFFFFFFF, true);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        titleRow.addView(title);
        Button gear = iconBtn("⚙", "设置");
        gear.setTextSize(20);
        gear.setTextColor(0xFFFFFFFF);
        gear.setBackground(rounded(0x33FFFFFF, 14));
        gear.setOnClickListener(v -> showSettings());
        titleRow.addView(gear);
        brand.addView(titleRow);
        TextView sub = text("抠图 · 换红白蓝底 · 出证件照", 15, 0xFFD6E4FF, false);
        sub.setPadding(0, dp(6), 0, dp(18)); brand.addView(sub);
        LinearLayout samples = new LinearLayout(this);
        samples.setOrientation(LinearLayout.HORIZONTAL);
        samples.addView(samplePhoto(0xFFD32F2F, 0xFFFFFFFF));
        samples.addView(samplePhoto(0xFFFFFFFF, 0xFF37474F));
        samples.addView(samplePhoto(0xFF438EDB, 0xFFFFFFFF));
        TextView privacy = text("图片\n不上传", 14, 0xFFD6E4FF, true);
        privacy.setGravity(Gravity.CENTER_VERTICAL);
        samples.addView(privacy);
        brand.addView(samples);
        LinearLayout.LayoutParams brandLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        brandLp.setMargins(0, 0, 0, dp(24)); brand.setLayoutParams(brandLp);
        root.addView(brand);

        TextView ask = text("你要做什么？", 22, cOnSurface, true);
        ask.setPadding(0, 0, 0, dp(16)); root.addView(ask);

        // 证件照大卡（主功能，横跨整行）
        LinearLayout hero = new LinearLayout(this);
        hero.setOrientation(LinearLayout.HORIZONTAL);
        hero.setGravity(Gravity.CENTER_VERTICAL);
        hero.setBackground(rounded(cSurfaceCard, 28));
        hero.setPadding(dp(24), dp(24), dp(24), dp(24));
        hero.setContentDescription("证件照");
        hero.addView(iconCircle("▣", 0xFF1565C0, 72, 36));
        LinearLayout heroTexts = new LinearLayout(this);
        heroTexts.setOrientation(LinearLayout.VERTICAL);
        heroTexts.setPadding(dp(20), 0, 0, 0);
        heroTexts.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        heroTexts.addView(text("证件照", 24, cOnSurface, true));
        heroTexts.addView(text("一寸到护照 · 红白蓝底", 14, cOnSurfaceVariant, false));
        hero.addView(heroTexts);
        hero.addView(text("›", 32, cOnSurfaceVariant, true));
        hero.setOnClickListener(v -> { mode = 0; bgIndex = 1; presetNote = ""; showMake(); });
        LinearLayout.LayoutParams heroLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        heroLp.setMargins(0, 0, 0, dp(12)); hero.setLayoutParams(heroLp);
        root.addView(hero);

        // 常用用途：日常证件一排 + 常用尺寸一排，点入预选尺寸与推荐底色
        TextView usesTitle = text("常用用途", 18, cOnSurface, true);
        usesTitle.setPadding(0, dp(12), 0, dp(12)); root.addView(usesTitle);
        // {字徽, 名称, 尺寸小字, 无障碍全称}；sizeIdx 对应 IdPhotoLayout.SIZES，bg 为推荐底色
        String[][] uses = {
            {"身", "身份证", "358×441", "身份证/社保卡"},
            {"驾", "驾驶证", "260×378", "驾驶证"},
            {"简", "简历照片", "295×413", "简历照片"},
            {"护", "护照/港澳", "390×567", "护照/港澳通行证"},
            {"一", "一寸", "295×413", "一寸"},
            {"二", "二寸", "413×579", "二寸"},
            {"小", "小二寸", "413×531", "小二寸"},
        };
        int[] useSizeIdx = {3, 5, 0, 4, 0, 1, 2};
        int[] useBg = {1, 1, 2, 1, 2, 2, 2}; // 身份证/驾驶证/护照白，简历/一寸/二寸/小二寸蓝
        int[] useColors = {0xFF1565C0, 0xFF00838F, 0xFF6A1B9A, 0xFF283593,
                           0xFF2E7D32, 0xFFEF6C00, 0xFFAD1457};
        String[] bgNames = {"透明", "白色", "蓝色", "红色"};
        int[][] useRows = {{0, 1, 2, 3}, {4, 5, 6}};
        for (int[] idxs : useRows) {
            LinearLayout urow = new LinearLayout(this);
            urow.setOrientation(LinearLayout.HORIZONTAL);
            for (int j = 0; j < idxs.length; j++) {
                final int i = idxs[j];
                LinearLayout cardV = new LinearLayout(this);
                cardV.setOrientation(LinearLayout.VERTICAL);
                cardV.setGravity(Gravity.CENTER_HORIZONTAL);
                cardV.setBackground(rounded(cSurfaceCard, 24));
                cardV.setPadding(dp(6), dp(16), dp(6), dp(14));
                cardV.setContentDescription(uses[i][3] + " " + uses[i][2]);
                cardV.addView(iconCircle(uses[i][0], useColors[i], 48, 22));
                TextView name = text(uses[i][1], 14, cOnSurface, true);
                name.setGravity(Gravity.CENTER);
                name.setSingleLine(true);
                name.setPadding(0, dp(10), 0, dp(2));
                cardV.addView(name);
                TextView dim = text(uses[i][2], 11, cOnSurfaceVariant, false);
                dim.setGravity(Gravity.CENTER);
                dim.setSingleLine(true);
                cardV.addView(dim);
                cardV.setOnClickListener(v -> {
                    mode = 0; idIndex = useSizeIdx[i]; bgIndex = useBg[i];
                    presetNote = "已预选「" + uses[i][3] + " " + uses[i][2] + "」+ "
                        + bgNames[useBg[i]] + "底，选一张照片即可（底色可改）。";
                    showMake();
                });
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                lp.setMargins(0, 0, j == idxs.length - 1 ? 0 : dp(10), dp(10));
                cardV.setLayoutParams(lp);
                urow.addView(cardV);
            }
            root.addView(urow);
        }

        // 小卡三张：换底色 / 抠图透明底 / 6寸排版
        String[][] cards = {
            {"◐", "换底色", "红白蓝一键换"},
            {"✂", "抠图透明底", "只要人物 PNG"},
            {"▦", "6寸排版", "多张排一版"},
        };
        int[] circleColors = {0xFFD32F2F, 0xFF7B1FA2, 0xFF2E7D32};
        int[] presetBg = {2, 0, 1};
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        for (int i = 0; i < 3; i++) {
            final int idx = i + 1; final int preset = presetBg[i];
            LinearLayout cardV = new LinearLayout(this);
            cardV.setOrientation(LinearLayout.VERTICAL);
            cardV.setGravity(Gravity.CENTER_HORIZONTAL);
            cardV.setBackground(rounded(cSurfaceCard, 28));
            cardV.setPadding(dp(8), dp(22), dp(8), dp(20));
            cardV.setContentDescription(cards[i][1]);
            if (i == 0) {
                // 换底色：红白蓝三色渐变圆底
                TextView g = iconCircle(cards[i][0], 0xFFD32F2F, 60, 30);
                GradientDrawable tri = new GradientDrawable(
                    GradientDrawable.Orientation.LEFT_RIGHT,
                    new int[]{0xFFD32F2F, 0xFFFFFFFF, 0xFF438EDB});
                tri.setShape(GradientDrawable.OVAL);
                g.setBackground(tri); g.setTextColor(0xFF37474F);
                cardV.addView(g);
            } else {
                cardV.addView(iconCircle(cards[i][0], circleColors[i], 60, 30));
            }
            TextView name = text(cards[i][1], 16, cOnSurface, true);
            name.setGravity(Gravity.CENTER);
            name.setSingleLine(true);
            name.setPadding(0, dp(14), 0, dp(4));
            cardV.addView(name);
            TextView desc = text(cards[i][2], 12, cOnSurfaceVariant, false);
            desc.setGravity(Gravity.CENTER);
            desc.setSingleLine(true);
            cardV.addView(desc);
            cardV.setOnClickListener(v -> { mode = idx; bgIndex = preset; presetNote = ""; showMake(); });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
            lp.setMargins(0, 0, i == 2 ? 0 : dp(12), 0);
            cardV.setLayoutParams(lp);
            row.addView(cardV);
        }
        root.addView(row);
        sv.addView(root);
        frame.addView(sv);
        setContentView(frame);
    }

    /** 第二层：制作页。只做这一件事，不出现模型名与边缘开关。 */
    private void showMake() {
        onHome = false;
        FrameLayout frame = new FrameLayout(this);
        frame.setBackgroundColor(cSurface);
        ScrollView sv = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(20), dp(24), dp(20), dp(148));

        LinearLayout titleRow = new LinearLayout(this);
        titleRow.setOrientation(LinearLayout.HORIZONTAL);
        titleRow.setGravity(Gravity.CENTER_VERTICAL);
        Button back = iconBtn("←", "返回主页");
        back.setTextSize(20);
        back.setOnClickListener(v -> showHome());
        titleRow.addView(back);
        TextView title = text(MODE_TITLES[mode], 26, cOnSurface, true);
        title.setPadding(dp(12), 0, 0, 0);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        titleRow.addView(title);
        Button gear = iconBtn("⚙", "设置");
        gear.setTextSize(20);
        gear.setOnClickListener(v -> showSettings());
        titleRow.addView(gear);
        root.addView(titleRow);
        LinearLayout spacer = new LinearLayout(this);
        spacer.setLayoutParams(new LinearLayout.LayoutParams(1, dp(16)));
        root.addView(spacer);

        LinearLayout statusCard = card();
        status = text(original == null
                ? (presetNote.isEmpty() ? "选一张照片，自动抠图。" : presetNote)
                : "已选图，可换底色或直接保存。",
            15, cOnSurface, false);
        statusCard.addView(status);
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setIndeterminate(true);
        progress.setIndeterminateTintList(ColorStateList.valueOf(cPrimary));
        progress.setProgressTintList(ColorStateList.valueOf(cPrimary));
        progress.setVisibility(View.GONE);
        LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        plp.setMargins(0, dp(12), 0, 0); progress.setLayoutParams(plp);
        statusCard.addView(progress);
        cancelBtn = tonalBtn("取消当前任务", v -> cancelWork());
        cancelBtn.setVisibility(View.GONE);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.setMargins(0, dp(12), 0, 0); cancelBtn.setLayoutParams(clp);
        statusCard.addView(cancelBtn);
        if (!modelInstalled(currentModel().fileName())) {
            Button dl = filledBtn("↓ 下载抠图组件（首次）", v -> downloadModel(currentModel()));
            LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(52));
            dlp.setMargins(0, dp(12), 0, 0); dl.setLayoutParams(dlp);
            statusCard.addView(dl);
            status.setText("首次使用先下载抠图组件，之后离线可用。");
        }
        root.addView(statusCard);

        LinearLayout prevCard = card();
        LinearLayout pickRow = new LinearLayout(this);
        Button pick = filledBtn("▣ 相册选图", v -> {
            Intent i = new Intent(MediaStore.ACTION_PICK_IMAGES);
            i.setType("image/*");
            startActivityForResult(i, REQ_PICK);
        });
        Button cam = tonalBtn("◎ 拍照", v -> startActivityForResult(
            new Intent(MediaStore.ACTION_IMAGE_CAPTURE), REQ_CAMERA));
        Button redo = tonalBtn("↻ 重抠", v -> runCutout());
        Button[] pickBtns = {pick, cam, redo};
        float[] pickW = {1.35f, 1f, 0.85f};
        for (int i = 0; i < pickBtns.length; i++) {
            Button b = pickBtns[i];
            b.setSingleLine(true); b.setTextSize(14);
            b.setPadding(dp(6), 0, dp(6), 0);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(48), pickW[i]);
            lp.setMargins(0, 0, i == 2 ? 0 : dp(8), dp(4)); b.setLayoutParams(lp); pickRow.addView(b);
        }
        prevCard.addView(pickRow);
        preview = new ImageView(this);
        preview.setAdjustViewBounds(true);
        preview.setBackground(checkerboard());
        preview.setMinimumHeight(dp(220));
        LinearLayout.LayoutParams ivlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        ivlp.setMargins(0, dp(12), 0, dp(12)); preview.setLayoutParams(ivlp);
        prevCard.addView(preview);
        preview.setOnTouchListener(new View.OnTouchListener(){
            float lx,ly,ld; boolean pinch;
            public boolean onTouch(View v,MotionEvent e){
                if(!((mode==0||mode==3)&&cutout!=null&&alphaBox!=null)) return false;
                v.getParent().requestDisallowInterceptTouchEvent(true);
                if(e.getActionMasked()==MotionEvent.ACTION_DOWN){lx=e.getX();ly=e.getY();pinch=false;}
                else if(e.getActionMasked()==MotionEvent.ACTION_POINTER_DOWN&&e.getPointerCount()==2){
                    pinch=true; ld=(float)Math.hypot(e.getX(0)-e.getX(1),e.getY(0)-e.getY(1));}
                else if(e.getActionMasked()==MotionEvent.ACTION_MOVE){
                    IdPhotoLayout.Size sz=IdPhotoLayout.SIZES[idIndex];
                    int[] c=currentCrop(sz);
                    if(!manualCrop){manualCrop=true;manCx=c[0]+c[2]/2.0;manCy=c[1]+c[3]/2.0;manCropH=c[3];}
                    double scale=(double)c[3]/Math.max(1,v.getHeight());
                    if(pinch&&e.getPointerCount()==2){
                        float d=(float)Math.hypot(e.getX(0)-e.getX(1),e.getY(0)-e.getY(1));
                        if(ld>0&&d>0) manCropH=Math.max(80,Math.min(cutout.getHeight(),manCropH*ld/d));
                        ld=d;
                    }else{
                        manCx-=(e.getX()-lx)*scale; manCy-=(e.getY()-ly)*scale; lx=e.getX(); ly=e.getY();
                    }
                    refreshPreview();
                }
                return true;
            }
        });
        viewChips = new Button[]{chip("抠图"), chip("原图")};
        for (int i = 0; i < viewChips.length; i++) {
            final int idx = i;
            viewChips[i].setOnClickListener(v -> { viewIndex = idx; styleChips(viewChips, idx); refreshPreview(); });
        }
        styleChips(viewChips, viewIndex);
        prevCard.addView(chipRow(viewChips));
        prevCard.addView(note("底色"));
        bgChips = new Button[]{chip("透明"), chip("白色"), chip("蓝色"), chip("红色")};
        for (int i = 0; i < bgChips.length; i++) {
            final int idx = i;
            bgChips[i].setOnClickListener(v -> { bgIndex = idx; styleChips(bgChips, idx); refreshPreview(); });
        }
        styleChips(bgChips, bgIndex);
        int[] dotColors = {0xFFBDBDBD, Color.WHITE, Color.rgb(67, 142, 219), Color.rgb(255, 0, 0)};
        for (int i = 0; i < bgChips.length; i++) {
            GradientDrawable dot = new GradientDrawable();
            dot.setShape(GradientDrawable.OVAL); dot.setColor(dotColors[i]);
            dot.setStroke(dp(1), cOutline); dot.setSize(dp(14), dp(14));
            bgChips[i].setCompoundDrawablesWithIntrinsicBounds(dot, null, null, null);
            bgChips[i].setCompoundDrawablePadding(dp(5));
        }
        prevCard.addView(equalRow(bgChips));
        root.addView(prevCard);

        if (mode == 0 || mode == 3) {
            LinearLayout idCard = card();
            idCard.addView(cardTitle("证件照尺寸"));
            idCard.addView(note("自动按人脸规范裁切 · 预览可拖动/双指缩放微调"));
            idChips = new Button[IdPhotoLayout.SIZES.length];
            for (int i = 0; i < idChips.length; i++) {
                String[] idShort = {"一寸", "二寸", "小二寸", "身份证/社保卡", "护照/港澳", "驾驶证"};
                idChips[i] = chip(idShort[i] + "\n" + IdPhotoLayout.SIZES[i].w + "×" + IdPhotoLayout.SIZES[i].h);
                final int idx = i;
                idChips[i].setOnClickListener(v -> {
                    idIndex = idx; manualCrop=false; styleChips(idChips, idx); refreshPreview();
                    if (idx == IdPhotoLayout.ID_CARD_INDEX || idx == IdPhotoLayout.DRIVING_INDEX) {
                        bgIndex = 1; styleChips(bgChips, 1); refreshPreview();
                        setStatus(idShort[idx] + "建议白底，已自动选白色（可改）。");
                    }
                });
            }
            styleChips(idChips, idIndex);
            int[][] idRows = {{0, 1, 2}, {3, 4, 5}}; // 两行等宽 3+3
            for (int[] idxs : idRows) {
                LinearLayout r = new LinearLayout(this);
                r.setOrientation(LinearLayout.HORIZONTAL);
                for (int j = 0; j < idxs.length; j++) {
                    Button b = idChips[idxs[j]];
                    b.setSingleLine(false); b.setTextSize(12);
                    b.setLineSpacing(0, 1.3f); b.setIncludeFontPadding(true);
                    b.setGravity(Gravity.CENTER);
                    b.setPadding(dp(2), dp(6), dp(2), dp(6));
                    LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(56), 1f);
                    lp.setMargins(0, 0, j == idxs.length - 1 ? 0 : dp(6), dp(8));
                    b.setLayoutParams(lp); r.addView(b);
                }
                idCard.addView(r);
            }
            root.addView(idCard);
        }

        sv.addView(root);
        frame.addView(sv);

        LinearLayout bottom = new LinearLayout(this);
        bottom.setOrientation(LinearLayout.HORIZONTAL);
        bottom.setGravity(Gravity.CENTER_VERTICAL);
        bottom.setBackgroundColor(cSurfaceCard);
        bottom.setPadding(dp(20), dp(14), dp(20), dp(20));
        FrameLayout.LayoutParams blp = new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM);
        bottom.setLayoutParams(blp);
        Button saveOrig = tonalBtn("↓ 原图", v -> saveOriginal());
        String mainLabel = mode == 0 ? "↓ 生成证件照并保存"
            : mode == 3 ? "↓ 生成6寸排版并保存"
            : mode == 2 ? "↓ 保存透明 PNG" : "↓ 保存 PNG";
        saveBtn = filledBtn(mainLabel, v -> {
            if (mode == 0) makeIdPhoto(false);
            else if (mode == 3) makeIdPhoto(true);
            else saveCurrent();
        });
        saveOrig.setSingleLine(true); saveBtn.setSingleLine(true);
        LinearLayout.LayoutParams s1 = new LinearLayout.LayoutParams(0, dp(52), 1f);
        s1.setMargins(0, 0, dp(12), 0); saveOrig.setLayoutParams(s1);
        saveBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(52), 1.6f));
        saveBtn.setPadding(dp(8), 0, dp(8), 0); saveOrig.setPadding(dp(8), 0, dp(8), 0);
        bottom.addView(saveOrig); bottom.addView(saveBtn);
        frame.addView(bottom);
        setContentView(frame);
        refreshPreview();
    }

    @Override public void onBackPressed() {
        if (!onHome) showHome(); else super.onBackPressed();
    }

    private BitmapDrawable checkerboard() {
        int c = dp(12); Bitmap b = Bitmap.createBitmap(c * 2, c * 2, Bitmap.Config.ARGB_8888);
        Canvas cv = new Canvas(b); Paint p = new Paint();
        p.setColor(dark ? 0xFF2B2930 : Color.WHITE); cv.drawRect(0, 0, c * 2, c * 2, p);
        p.setColor(dark ? 0xFF1D1B20 : 0xFFE6E0E9);
        cv.drawRect(0, 0, c, c, p); cv.drawRect(c, c, c * 2, c * 2, p);
        BitmapDrawable d = new BitmapDrawable(getResources(), b);
        d.setTileModeXY(android.graphics.Shader.TileMode.REPEAT, android.graphics.Shader.TileMode.REPEAT);
        return d;
    }

    // ---------- 状态 ----------
    private void setStatus(String t) {
        ui.post(() -> { stageStartMs = 0; ui.removeCallbacks(ticker); if (status != null) status.setText(t); });
    }
    private void setStage(String t) {
        ui.post(() -> {
            stageText = t; stageStartMs = System.currentTimeMillis();
            if (status != null) status.setText(t);
            if (progress != null) { progress.setIndeterminate(true); progress.setVisibility(View.VISIBLE); }
            if (cancelBtn != null) cancelBtn.setVisibility(View.VISIBLE);
            ui.removeCallbacks(ticker); ui.postDelayed(ticker, 1000);
        });
    }
    private void endStage(String t) {
        ui.post(() -> {
            stageStartMs = 0; ui.removeCallbacks(ticker);
            if (status != null) status.setText(t);
            if (progress != null) progress.setVisibility(View.GONE);
            if (cancelBtn != null) cancelBtn.setVisibility(View.GONE);
        });
    }
    private void toast(String t) { ui.post(() -> Toast.makeText(this, t, Toast.LENGTH_LONG).show()); }
    private void cancelWork() {
        workGen.incrementAndGet(); // 正在算的结果作废，排队任务跳过
        if (activeConn != null) { try { activeConn.disconnect(); } catch (Exception ignored) {} }
        endStage("已取消。重新选图或点「重新抠图」即可。");
    }

    private Models.Model currentModel() { return Models.ALL[modelIndex]; }
    private ModelStore.VitVariant currentVit() { return ModelStore.vitVariant(vitVariant); }
    /** 推理本地缓存（ORT 需要真实文件路径）：只留当前分割+当前边缘模型。 */
    private File cacheDir() {
        File ext = getExternalFilesDir(null);
        File d = ext != null ? new File(ext, "models-cache") : new File(getFilesDir(), "models-cache");
        d.mkdirs(); return d;
    }
    /** v1.6 旧目录（Android/data 受限，打开文件夹失效的根源）与更早的私有目录。 */
    private File androidDataModelsDir() {
        File ext = getExternalFilesDir(null);
        return ext != null ? new File(ext, "models") : new File(getFilesDir(), "models");
    }
    private File oldModelsDir() { return new File(getFilesDir(), "models"); }
    private File[] legacyDirs() { return new File[]{androidDataModelsDir(), oldModelsDir()}; }
    private File legacyFile(String name) {
        for (File d : legacyDirs()) { File f = new File(d, name); if (f.isFile() && f.length() > 0) return f; }
        return null;
    }
    private File modelFile(Models.Model m) { return new File(cacheDir(), m.fileName()); }
    private File vitFile() { return new File(cacheDir(), currentVit().fileName()); }

    // ---------- SAF 模型文件夹 ----------
    private Uri safTreeDocUri() {
        return DocumentsContract.buildDocumentUriUsingTree(safTreeUri,
            DocumentsContract.getTreeDocumentId(safTreeUri));
    }
    private volatile String lastSafError = "";
    private String safPathText() {
        if (safTreeUri == null) return "未选择（模型暂存 App 目录，文件管理器打不开）";
        return ModelStore.pathFromDocumentId(DocumentsContract.getTreeDocumentId(safTreeUri));
    }
    /** 当前模型实际所在路径：已选 SAF 用 SAF 路径，未选如实报旧目录真实路径。 */
    private String currentModelsPathText() {
        if (safTreeUri != null) return safPathText();
        File leg = null;
        for (ModelStore.Entry e : ModelStore.catalog()) {
            File f = legacyFile(e.fileName);
            if (f != null) { leg = f.getParentFile(); break; }
        }
        return (leg != null ? leg : androidDataModelsDir()).getAbsolutePath();
    }
    /** 本地（缓存+旧目录）已有模型 name->bytes，迁移/打开前同步用。 */
    private Map<String, Long> localModelSizes() {
        Map<String, Long> out = new HashMap<>();
        for (ModelStore.Entry e : ModelStore.catalog()) {
            File c = new File(cacheDir(), e.fileName);
            if (c.isFile() && c.length() > 0) out.put(e.fileName, c.length());
            File leg = legacyFile(e.fileName);
            if (leg != null) out.put(e.fileName, Math.max(out.getOrDefault(e.fileName, 0L), leg.length()));
        }
        return out;
    }
    private File localModelFile(String name) {
        File c = new File(cacheDir(), name);
        File leg = legacyFile(name);
        if (leg != null && (!c.isFile() || leg.length() > c.length())) return leg;
        return c.isFile() && c.length() > 0 ? c : leg;
    }
    /** SAF 目录清单 name -> [documentId, size]；未授权/失败返回空。 */
    private Map<String, String[]> safChildren() {
        Map<String, String[]> out = new HashMap<>();
        if (safTreeUri == null) return out;
        try {
            Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(safTreeUri,
                DocumentsContract.getTreeDocumentId(safTreeUri));
            try (Cursor c = getContentResolver().query(children, new String[]{
                    DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                    DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                    DocumentsContract.Document.COLUMN_SIZE}, null, null, null)) {
                if (c != null) while (c.moveToNext()) {
                    String name = c.getString(1);
                    if (name != null) out.put(name, new String[]{c.getString(0),
                        String.valueOf(c.isNull(2) ? 0 : c.getLong(2))});
                }
            }
        } catch (Exception e) { lastSafError = String.valueOf(e.getMessage()); }
        return out;
    }
    private Uri safChildUri(String docId) {
        return DocumentsContract.buildDocumentUriUsingTree(safTreeUri, docId);
    }
    private boolean modelInstalled(String fileName) {
        File cache = new File(cacheDir(), fileName);
        if (cache.isFile() && cache.length() > 0) return true;
        if (legacyFile(fileName) != null) return true;
        String[] saf = safChildren().get(fileName);
        return saf != null && Long.parseLong(saf[1]) > 0;
    }
    private java.util.List<ModelStore.Entry> scanEntries() {
        Map<String, String[]> saf = safChildren();
        java.util.List<ModelStore.Entry> out = new java.util.ArrayList<>();
        for (ModelStore.Entry e : ModelStore.catalog()) {
            long bytes = 0;
            String[] s = saf.get(e.fileName);
            if (s != null) bytes = Math.max(bytes, Long.parseLong(s[1]));
            File cache = new File(cacheDir(), e.fileName);
            if (cache.isFile()) bytes = Math.max(bytes, cache.length());
            File leg = legacyFile(e.fileName);
            if (leg != null) bytes = Math.max(bytes, leg.length());
            e.installed = bytes > 0; e.actualBytes = bytes;
            if (e.legacy && !e.installed) continue;
            out.add(e);
        }
        return out;
    }
    private String totalInstalledText() {
        long total = 0;
        for (ModelStore.Entry e : scanEntries()) if (e.installed) total += e.actualBytes;
        File[] fs = cacheDir().listFiles();
        if (fs != null) for (File f : fs) if (f.getName().endsWith(".part")) total += f.length();
        return String.format("已安装模型共占 %.0f MB", total / 1048576.0);
    }
    /** 确保推理本地缓存就绪：SAF 有而缓存缺/大小不一致时拷贝同步（工作线程调用）。 */
    private File ensureLocal(String fileName) throws Exception {
        File cache = new File(cacheDir(), fileName);
        String[] saf = safChildren().get(fileName);
        long safBytes = saf != null ? Long.parseLong(saf[1]) : 0;
        if (cache.isFile() && cache.length() > 0
                && !ModelStore.needsCacheSync(safBytes, cache.length())) return cache;
        if (saf != null && safBytes > 0) {
            setStage("同步模型到本地缓存 " + fileName + "（" + safBytes / 1048576 + " MB）…");
            File tmp = new File(cacheDir(), fileName + ".sync");
            try (InputStream in = getContentResolver().openInputStream(safChildUri(saf[0]));
                 OutputStream out = new FileOutputStream(tmp)) {
                if (in == null) throw new Exception("模型文件夹读取失败");
                byte[] buf = new byte[1 << 16]; int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            }
            if (tmp.length() != safBytes) { tmp.delete(); throw new Exception("模型同步大小校验失败"); }
            if (cache.exists()) cache.delete();
            if (!tmp.renameTo(cache)) { tmp.delete(); throw new Exception("模型缓存写入失败"); }
            pruneCache(fileName);
            return cache;
        }
        File leg = legacyFile(fileName);
        if (leg != null) return leg;
        return cache; // 不存在，调用方按未下载处理
    }
    /** 缓存只留当前分割 + 当前边缘模型，防 SAF+缓存双份占满。 */
    private void pruneCache(String keepName) {
        boolean keepVit = ModelStore.isVitFile(keepName);
        File[] fs = cacheDir().listFiles();
        if (fs == null) return;
        for (File f : fs) {
            String n = f.getName();
            if (n.equals(keepName) || n.endsWith(".part")) continue;
            if (keepVit == ModelStore.isVitFile(n)) f.delete();
        }
    }
    /** 下载完成/迁移时把本地文件写入 SAF 文件夹并校验大小。 */
    private void exportToSaf(File src) throws Exception {
        if (safTreeUri == null) return;
        Map<String, String[]> saf = safChildren();
        String[] exist = saf.get(src.getName());
        Uri doc;
        if (exist != null && Long.parseLong(exist[1]) == src.length()) return;
        if (exist != null) {
            try { DocumentsContract.deleteDocument(getContentResolver(), safChildUri(exist[0])); }
            catch (Exception ignored) {}
        }
        doc = DocumentsContract.createDocument(getContentResolver(), safTreeDocUri(),
            "application/octet-stream", src.getName());
        if (doc == null) throw new Exception("模型文件夹创建文件失败");
        try (InputStream in = new FileInputStream(src);
             OutputStream out = getContentResolver().openOutputStream(doc, "wt")) {
            if (out == null) throw new Exception("模型文件夹写入失败");
            byte[] buf = new byte[1 << 16]; int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        }
        String[] after = safChildren().get(src.getName());
        if (after == null || Long.parseLong(after[1]) != src.length())
            throw new Exception("写入模型文件夹后大小校验失败");
    }
    /** 把本地全部模型（推理缓存 + 旧目录）同步进 SAF 文件夹并校验大小。
     *  v1.9 根因修复：旧版只迁旧目录，未选文件夹时下载进缓存的模型从不进 SAF，
     *  打开选定文件夹是空的。返回 {同步个数, 字节}；单个失败保留本地文件。 */
    private long[] syncLocalToSaf() {
        long moved = 0, bytes = 0;
        if (safTreeUri == null) return new long[]{0, 0};
        Map<String, String[]> saf = safChildren();
        Map<String, Long> safSizes = new HashMap<>();
        for (Map.Entry<String, String[]> en : saf.entrySet())
            safSizes.put(en.getKey(), Long.parseLong(en.getValue()[1]));
        for (String name : ModelStore.planCopy(localModelSizes(), safSizes)) {
            File src = localModelFile(name);
            if (src == null) continue;
            try {
                exportToSaf(src);
                moved++; bytes += src.length();
                for (File d : legacyDirs()) new File(d, name).delete(); // 旧目录清掉，缓存保留当前推理副本
            } catch (Exception e) { lastSafError = name + " 同步失败：" + e.getMessage(); }
        }
        return new long[]{moved, bytes};
    }
    private void migrateModelsAsync() {
        downloadExec.execute(() -> {
            if (safTreeUri == null) {
                int moved = ModelStore.migrate(oldModelsDir(), androidDataModelsDir());
                if (moved > 0) ui.post(this::refreshModelList);
                return;
            }
            long[] r = syncLocalToSaf();
            ui.post(() -> {
                refreshModelList();
                if (showSettingsRefresh != null) showSettingsRefresh[0].run();
            });
            if (r[0] > 0) setStatus("已把 " + r[0] + " 个模型（" + r[1] / 1048576 + " MB）同步到 "
                + safPathText() + "。");
        });
    }
    /** 统一模型列表：一行一模型，名称+大小+状态，右侧下载/删除图标按钮。 */
    private void refreshModelList() {
        if (modelList == null) return;
        modelList.removeAllViews();
        for (ModelStore.Entry e : scanEntries()) {
            if (!e.segmentation || e.id.equals("isnet-general-use")) continue; // 主界面只剩 Lite+BiRefNet
            final boolean inUse = e.segmentation && e.id.equals(currentModel().id);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(dp(14), dp(10), dp(8), dp(10));
            GradientDrawable bg = rounded(inUse ? cPrimaryContainer : cSurface, 16);
            bg.setStroke(dp(1), inUse ? cPrimaryContainer : cOutline);
            row.setBackground(bg);
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rlp.setMargins(0, 0, 0, dp(8)); row.setLayoutParams(rlp);

            LinearLayout texts = new LinearLayout(this);
            texts.setOrientation(LinearLayout.VERTICAL);
            texts.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            int titleColor = inUse ? cOnPrimaryContainer : cOnSurface;
            int subColor = inUse ? cOnPrimaryContainer : cOnSurfaceVariant;
            texts.addView(text(e.label, 15, titleColor, inUse));
            String state = e.installed ? (inUse ? "使用中" : "已下载") : "未下载";
            texts.addView(text(e.sizeText() + " · " + state, 13, subColor, false));
            row.addView(texts);

            if (!e.installed) {
                Button dl = iconBtn("↓", "下载 " + e.label);
                dl.setOnClickListener(v -> {
                    for (Models.Model m : Models.ALL) if (m.id.equals(e.id)) downloadModel(m);
                });
                row.addView(dl);
            }
            if (e.segmentation) {
                row.setOnClickListener(v -> {
                    for (int i = 0; i < Models.ALL.length; i++)
                        if (Models.ALL[i].id.equals(e.id)) modelIndex = i;
                    refreshModelList();
                    if (original != null && e.installed) runCutout();
                    else if (!e.installed) setStatus("模型「" + e.label + "」未下载，点 ↓ 下载。");
                });
            }
            modelList.addView(row);
        }
        if (modelTotal != null) modelTotal.setText(totalInstalledText());
        refreshVitList();
    }
    /** 主界面边缘模型 3 行：点行切换（已下载立即重算），未下载点 ↓ 下载下完自动启用。 */
    private void refreshVitList() {
        if (vitListMain == null) return;
        vitListMain.removeAllViews();
        if (vitNote != null) vitNote.setText("勾选才下载 · 当前 " + currentVit().variant);
        for (int i = 0; i < ModelStore.VIT_VARIANTS.length; i++) {
            final ModelStore.VitVariant vv = ModelStore.VIT_VARIANTS[i];
            boolean installed = modelInstalled(vv.fileName());
            boolean selected = vv.variant.equals(vitVariant);
            boolean downloadingThis = vv.variant.equals(vitDownloadingVariant);
            String state = downloadingThis ? "下载中 " + Math.max(0, vitDownloadPct) + "%"
                : installed ? (selected ? "使用中" : "已下载") : "未下载";
            LinearLayout row = modelRow(vv.variant,
                vv.desc + " · " + vv.sizeText() + " · " + state, selected);
            vitSubs[i] = (TextView) ((LinearLayout) row.getChildAt(0)).getChildAt(1);
            if (!installed && !downloadingThis) {
                Button dl = iconBtn("↓", "下载 " + vv.variant);
                dl.setOnClickListener(v -> { selectVitVariant(vv, false); downloadVitmatte(vv); });
                row.addView(dl);
            }
            row.setOnClickListener(v -> selectVitVariant(vv, true));
            vitListMain.addView(row);
        }
    }
    private Button iconBtn(String glyph, String desc) {
        Button b = new Button(this);
        b.setText(glyph); b.setTextSize(17); b.setAllCaps(false);
        b.setContentDescription(desc);
        b.setTextColor(cOnPrimaryContainer);
        b.setBackground(rounded(cPrimaryContainer, 14));
        b.setMinWidth(dp(48)); b.setMinimumWidth(dp(48));
        b.setPadding(dp(8), dp(6), dp(8), dp(6));
        return b;
    }
    private void confirmDelete(ModelStore.Entry e) { confirmDelete(e, null); }
    private void confirmDelete(ModelStore.Entry e, Runnable after) {
        if (downloading) { toast("正在下载，下载完再删"); return; }
        new AlertDialog.Builder(this)
            .setTitle("删除模型？")
            .setMessage(e.label + "（" + e.sizeText() + "）\n删后需要重新下载才能再用。")
            .setNegativeButton("取消", null)
            .setPositiveButton("删除", (d, w) -> { deleteModel(e); if (after != null) ui.postDelayed(after, 300); })
            .show();
    }
    private void deleteModel(ModelStore.Entry e) {
        // 删正在用的：先关 session 并切 ISNet（删 ISNet 本身则切到其他已下载，没有就提示下载）
        boolean wasCurrent = e.segmentation && e.id.equals(currentModel().id);
        if (wasCurrent) {
            workGen.incrementAndGet();
            try { if (session != null) session.close(); } catch (Exception ignored) {}
            session = null; sessionModelId = null;
        }
        boolean isVit = ModelStore.isVitFile(e.fileName);
        if (isVit && e.id.equals(currentVit().id())) {
            try { if (vitSession != null) vitSession.close(); } catch (Exception ignored) {}
            vitSession = null; vitAlphaSrc = null; vitSessionVariant = null;
            vitOn = false;
            if (vitSw != null) { suppress = true; vitSw.setChecked(false); suppress = false; }
            getSharedPreferences("koutu", MODE_PRIVATE).edit().putBoolean("vitOn", false).apply();
        }
        String err = null;
        try {
            String[] saf = safChildren().get(e.fileName);
            if (saf != null && !DocumentsContract.deleteDocument(getContentResolver(), safChildUri(saf[0])))
                err = "模型文件夹中删除失败：" + e.fileName;
        } catch (Exception ex) { err = "模型文件夹中删除失败：" + ex.getMessage(); }
        if (err == null) err = ModelStore.delete(cacheDir(), e);
        for (File d : legacyDirs()) if (err == null) err = ModelStore.delete(d, e);
        if (err != null) { endStage("删除失败：" + err); refreshModelList(); return; }
        if (wasCurrent) {
            int next = -1;
            for (int i : new int[]{1, 2})
                if (modelInstalled(Models.ALL[i].fileName())) { next = i; break; } // Lite 优先
            if (next >= 0) {
                modelIndex = next;
                endStage("已删除 " + e.label + "，已切换到 " + Models.ALL[next].label + "。");
                if (original != null) runCutout();
            } else {
                modelIndex = 1;
                endStage("已删除 " + e.label + "。当前没有已下载的主模型，在设置主模型区点 ↓ 下载。");
            }
        } else {
            endStage("已删除 " + e.label + "（" + e.sizeText() + "）。");
            if (isVit) applyPipeline();
        }
        refreshModelList();
    }

    // ---------- 设置：只做模型存放管理（文件夹/已安装/删除/指引） ----------
    private void showSettings() {
        ScrollView sv = new ScrollView(this);
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(16), dp(20), dp(16));
        box.setBackgroundColor(cSurface);
        sv.addView(box);
        box.addView(cardTitle("⚙ 设置"));

        // 第三层：后台。主模型/边缘模型/开关全收这里，默认推荐组合已调好。
        box.addView(cardTitle("主模型"));
        box.addView(note("默认 BiRefNet-Lite · 点行切换 · ↓下载"));
        modelList = new LinearLayout(this);
        modelList.setOrientation(LinearLayout.VERTICAL);
        box.addView(modelList);
        modelTotal = note("");
        box.addView(modelTotal);

        box.addView(cardTitle("边缘处理"));
        boolean vitInstalled0 = modelInstalled(currentVit().fileName());
        vitSw = switchRow(box, "✦ ViTMatte 精修发丝",
            "勾选才下载 · 当前 " + currentVit().variant, vitOn && vitInstalled0);
        vitNote = (TextView) vitSw.getTag();
        vitListMain = new LinearLayout(this);
        vitListMain.setOrientation(LinearLayout.VERTICAL);
        vitListMain.setPadding(dp(4), 0, 0, dp(4));
        box.addView(vitListMain);
        deconSw = switchRow(box, "◐ 去边缘色污染", "换底色时边缘不发灰", deconOn);
        postSw = switchRow(box, "▦ 蒙版后处理",
            "清背景小噪点 · 硬边物体用 · 人像关", postOn);
        alphaSw = switchRow(box, "≈ Alpha Matting 精修",
            "效果最好 · 较慢 · 与 ViTMatte 二选一", alphaOn);
        onlyMaskSw = switchRow(box, "▩ 只输出蒙版", "黑白蒙版图 · 当遮罩用", onlyMaskOn);
        vitSw.setOnCheckedChangeListener((b, on) -> {
            if (suppress) return;
            vitOn = on;
            if (on && alphaOn) {
                alphaOn = false;
                suppress = true; alphaSw.setChecked(false); suppress = false;
                setStatus("ViTMatte 与 Alpha Matting 二选一，已自动关掉后者。");
            }
            getSharedPreferences("koutu", MODE_PRIVATE).edit().putBoolean("vitOn", on).apply();
            if (on && !modelInstalled(currentVit().fileName())) {
                setStatus("ViTMatte 已勾选，开始下载 " + currentVit().variant
                    + "（" + currentVit().sizeText() + "），下完自动精修。");
                downloadVitmatte(currentVit());
            }
            applyPipeline();
        });
        alphaSw.setOnCheckedChangeListener((b, on) -> {
            if (suppress) return;
            alphaOn = on;
            if (on && vitOn) {
                vitOn = false;
                suppress = true; vitSw.setChecked(false); suppress = false;
                getSharedPreferences("koutu", MODE_PRIVATE).edit().putBoolean("vitOn", false).apply();
                setStatus("Alpha Matting 与 ViTMatte 二选一，已自动关掉后者。");
            }
            applyPipeline();
        });
        deconSw.setOnCheckedChangeListener((b, on) -> { deconOn = on; applyPipeline(); });
        postSw.setOnCheckedChangeListener((b, on) -> {
            if (suppress) return;
            postOn = on;
            getSharedPreferences("koutu", MODE_PRIVATE).edit().putBoolean("postOn", on).apply();
            applyPipeline();
        });
        onlyMaskSw.setOnCheckedChangeListener((b, on) -> { onlyMaskOn = on; refreshPreview(); });
        refreshModelList();


        box.addView(cardTitle("模型文件夹"));
        box.addView(note(safTreeUri == null
            ? "未选择。点「选择文件夹」，建议在 Download 里新建 红白蓝证件照/models 后选中它；"
              + "选好后模型都放那里，文件管理器可直接打开，也可手动放模型进去。"
            : "模型都放在这里，文件管理器可直接打开："));
        TextView pathView = text("", 13, cOnSurface, false);
        settingsPathView = pathView;
        pathView.setTextIsSelectable(true);
        pathView.setPadding(0, 0, 0, dp(10));
        box.addView(pathView);
        LinearLayout btnRow = new LinearLayout(this);
        Button choose = tonalBtn(safTreeUri == null ? "选择文件夹" : "更换文件夹", v -> chooseModelsFolder());
        Button open = tonalBtn("打开文件夹", v -> openModelsFolder());
        Button copy = tonalBtn("复制路径", v -> {
            ClipboardManager cm = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
            cm.setPrimaryClip(ClipData.newPlainText("models", currentModelsPathText()));
            toast(safTreeUri == null
                ? "已复制当前模型实际路径（未选文件夹，文件管理器可能打不开）：" + currentModelsPathText()
                : "路径已复制：" + currentModelsPathText());
        });
        Button[] sbtns = {choose, open, copy};
        for (int i = 0; i < sbtns.length; i++) {
            sbtns[i].setSingleLine(true); sbtns[i].setTextSize(13);
            sbtns[i].setPadding(dp(4), 0, dp(4), 0);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(44), 1f);
            lp.setMargins(0, 0, i == 2 ? 0 : dp(6), dp(10));
            sbtns[i].setLayoutParams(lp); btnRow.addView(sbtns[i]);
        }
        box.addView(btnRow);

        // 已安装模型管理（遗留模型含 small-composition 在此删除）
        box.addView(cardTitle("已安装模型"));
        box.addView(note("含分割/ViTMatte/旧模型，点 🗑 删除"));
        LinearLayout list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        box.addView(list);
        TextView total = note("");
        box.addView(total);
        Button refresh = tonalBtn("刷新识别", v -> { showSettingsRefresh[0].run(); refreshModelList(); toast("已重新扫描模型"); });
        box.addView(refresh);

        Runnable[] refill = new Runnable[1];
        showSettingsRefresh = refill;
        refill[0] = () -> {
            if (settingsPathView != null) {
                if (safTreeUri == null) {
                    settingsPathView.setText("未选择文件夹。当前模型实际在："
                        + currentModelsPathText() + "（App 目录，文件管理器打不开）");
                } else {
                    Map<String, String[]> kids = safChildren();
                    int n = ModelStore.countModelFiles(kids.keySet());
                    long b = 0;
                    for (Map.Entry<String, String[]> en : kids.entrySet())
                        if (en.getKey().endsWith(".onnx")) b += Long.parseLong(en.getValue()[1]);
                    settingsPathView.setText(safPathText() + "\n文件夹内 " + n
                        + " 个模型文件，共 " + b / 1048576 + " MB"
                        + (lastSafError.isEmpty() ? "" : "\n读取提示：" + lastSafError));
                }
            }
            // 已安装列表
            list.removeAllViews();
            for (ModelStore.Entry e : scanEntries()) {
                if (!e.installed) continue;
                LinearLayout row = modelRow(e.label,
                    e.fileName + " · " + e.sizeText() + " · 已安装", false);
                Button del = iconBtn("🗑", "删除 " + e.label);
                del.setOnClickListener(v -> confirmDelete(e, refill[0]));
                row.addView(del);
                list.addView(row);
            }
            total.setText(totalInstalledText());
        };
        refill[0].run();

        box.addView(cardTitle("手动放入模型指引"));
        box.addView(text("网上下载的模型改成下面文件名，放进上面模型文件夹，"
            + "回 App 点「刷新识别」即可用：\n"
            + "· ISNet → isnet-general-use.onnx\n"
            + "· BiRefNet-Lite → birefnet-general-lite.onnx\n"
            + "· BiRefNet → birefnet-general.onnx\n"
            + "· ViTMatte → vitmatte-small-distinctions-646.onnx / vitmatte-base-distinctions-646.onnx",
            13, cOnSurfaceVariant, false));
        new AlertDialog.Builder(this).setView(sv)
            .setPositiveButton("关闭", null).show();
    }
    private Runnable[] showSettingsRefresh;
    private TextView settingsPathView;
    private LinearLayout modelRow(String title, String sub, boolean selected) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(dp(12), dp(8), dp(6), dp(8));
        GradientDrawable bg = rounded(selected ? cPrimaryContainer : cSurfaceCard, 14);
        bg.setStroke(dp(1), selected ? cPrimaryContainer : cOutline);
        row.setBackground(bg);
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rlp.setMargins(0, 0, 0, dp(6)); row.setLayoutParams(rlp);
        LinearLayout texts = new LinearLayout(this);
        texts.setOrientation(LinearLayout.VERTICAL);
        texts.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        texts.addView(text(title, 14, selected ? cOnPrimaryContainer : cOnSurface, selected));
        texts.addView(text(sub, 12, selected ? cOnPrimaryContainer : cOnSurfaceVariant, false));
        row.addView(texts);
        return row;
    }
    /** 启用 ViTMatte 开关（与 Alpha Matting 互斥）并同步副标题/pref，不触发监听。 */
    private void enableVit() {
        if (vitNote != null) vitNote.setText("勾选才下载 · 当前 " + currentVit().variant);
        vitOn = true; alphaOn = false;
        suppress = true;
        if (alphaSw != null && alphaSw.isChecked()) alphaSw.setChecked(false);
        if (vitSw != null && !vitSw.isChecked()) vitSw.setChecked(true);
        suppress = false;
        getSharedPreferences("koutu", MODE_PRIVATE).edit().putBoolean("vitOn", true).apply();
    }
    /** 切换 ViTMatte checkpoint：自动启用开关；已下载立即重算，未下载等勾选/↓下载完自动启用重算。 */
    private void selectVitVariant(ModelStore.VitVariant vv, boolean recompute) {
        if (!vv.variant.equals(vitVariant)) {
            vitVariant = vv.variant;
            getSharedPreferences("koutu", MODE_PRIVATE).edit().putString("vitVariant", vitVariant).apply();
            workGen.incrementAndGet(); // 在途旧 checkpoint 结果作废，防缓存污染
            try { if (vitSession != null) vitSession.close(); } catch (Exception ignored) {}
            vitSession = null; vitAlphaSrc = null; vitAlphaVariant = null; vitSessionVariant = null;
        }
        enableVit();
        refreshVitList();
        if (showSettingsRefresh != null) showSettingsRefresh[0].run();
        if (!modelInstalled(vv.fileName())) {
            setStatus("已选 ViTMatte " + vv.variant + "（未下载），点 ↓ 下载，下完自动启用精修。");
            return;
        }
        setStatus("ViTMatte 已切换为 " + vv.variant + "，正在精修…");
        if (recompute) applyPipeline();
    }
    private void chooseModelsFolder() {
        try {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
            i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
                | Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
            i.putExtra(DocumentsContract.EXTRA_INITIAL_URI,
                DocumentsContract.buildDocumentUri("com.android.externalstorage.documents", "primary:Download"));
            startActivityForResult(i, REQ_TREE);
        } catch (Exception e) {
            toast("打不开文件夹选择器：" + e.getMessage());
        }
    }
    private void openModelsFolder() {
        if (safTreeUri == null) {
            toast("还没选模型文件夹。先选一个（如 Download/红白蓝证件照/models），"
                + "模型会同步过去，之后打开就能看到 .onnx 文件。当前模型在 "
                + currentModelsPathText());
            chooseModelsFolder();
            return;
        }
        // 打开前先把本地模型同步进 SAF（v1.9：空文件夹根因），再直达该目录
        toast("正在打开 " + safPathText() + " …");
        downloadExec.execute(() -> {
            long[] r = syncLocalToSaf();
            int n = ModelStore.countModelFiles(safChildren().keySet());
            ui.post(() -> {
                if (showSettingsRefresh != null) showSettingsRefresh[0].run();
                if (r[0] > 0) toast("已先同步 " + r[0] + " 个模型到该文件夹");
                if (n == 0) {
                    toast("该文件夹里还没有模型文件（本地也没有可同步的）。"
                        + "下载模型或手动放 .onnx 进去后点刷新识别。路径：" + safPathText());
                }
                launchFolderView(n);
            });
        });
    }
    private void launchFolderView(int modelCount) {
        Uri dir = safTreeDocUri();
        Intent view = new Intent(Intent.ACTION_VIEW);
        view.setDataAndType(dir, DocumentsContract.Document.MIME_TYPE_DIR);
        view.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
            | Intent.FLAG_GRANT_WRITE_URI_PERMISSION
            | Intent.FLAG_GRANT_PREFIX_URI_PERMISSION);
        view.setClipData(ClipData.newUri(getContentResolver(), "models", dir));
        try {
            if (view.resolveActivity(getPackageManager()) == null)
                throw new Exception("没有能打开该目录的文件管理器");
            startActivity(view);
            setStatus("已打开模型文件夹 " + safPathText() + "（" + modelCount + " 个模型文件）。");
            return;
        } catch (Exception e1) {
            // 回退：系统文件夹选择器定位到该目录，文件可见（选它即重新授权同一目录）
            try {
                Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
                pick.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
                    | Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                    | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
                pick.putExtra(DocumentsContract.EXTRA_INITIAL_URI, dir);
                startActivityForResult(pick, REQ_TREE);
                toast("文件管理器直达失败（" + e1.getMessage() + "），已用系统选择器打开该文件夹，"
                    + "里面应能看到 " + modelCount + " 个 .onnx；点「使用此文件夹」即可。");
                return;
            } catch (Exception e2) {
                ClipboardManager cm = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
                cm.setPrimaryClip(ClipData.newPlainText("models", safPathText()));
                toast("打开失败：" + e1.getMessage() + "；选择器也失败：" + e2.getMessage()
                    + "。路径已复制，请在文件管理器手动进入：" + safPathText());
            }
        }
    }

    // ---------- 下载（独立队列，不阻塞推理/保存） ----------
    private void downloadModel(Models.Model m) {
        if (downloading) { toast("正在下载，进度看上方状态卡"); return; }
        File dst = modelFile(m);
        if (modelInstalled(m.fileName())) { refreshModelList(); if (original != null) runCutout(); return; }
        downloading = true;
        downloadExec.execute(() -> {
            try {
                downloadFile(m.url(), dst, m.sizeBytes, m.label);
                if (m.md5 != null && !m.md5.equalsIgnoreCase(digest(dst, "MD5")))
                    throw new Exception("MD5 校验失败，删 App 数据后重下");
                exportToSaf(dst); pruneCache(dst.getName());
                endStage(m.label + " 下载完成" + (m.md5 != null ? "，校验通过" : "") + "。");
                ui.post(this::refreshModelList);
                if (original != null) runCutout();
            } catch (Exception e) {
                endStage("下载失败：" + e.getMessage() + "。再点下载会断点续传。");
            } finally { downloading = false; activeConn = null; }
        });
    }
    private void downloadVitmatte(ModelStore.VitVariant vv) {
        if (downloading) { toast("正在下载，进度看上方状态卡"); return; }
        File dst = new File(cacheDir(), vv.fileName());
        if (modelInstalled(vv.fileName())) { enableVit(); refreshModelList(); applyPipeline(); return; }
        downloading = true;
        vitDownloadingVariant = vv.variant; vitDownloadPct = 0;
        ui.post(this::refreshVitList);
        downloadExec.execute(() -> {
            try {
                downloadFile(vv.url(), dst, vv.sizeBytes, "ViTMatte " + vv.variant);
                if (vv.variant.equals("small-distinctions-646")
                        && !VIT_SHA256.equalsIgnoreCase(digest(dst, "SHA-256"))) {
                    dst.delete(); throw new Exception("SHA256 校验失败，已删除，请重下");
                }
                exportToSaf(dst); pruneCache(dst.getName());
                endStage("ViTMatte " + vv.variant + " 下载完成，正在精修…");
                ui.post(() -> { enableVit(); refreshModelList(); });
                if (showSettingsRefresh != null) ui.post(() -> showSettingsRefresh[0].run());
                applyPipeline();
            } catch (Exception e) {
                endStage("ViTMatte 下载失败：" + e.getMessage() + "。再点下载会断点续传。");
            } finally {
                downloading = false; activeConn = null;
                vitDownloadingVariant = null; vitDownloadPct = -1;
                ui.post(this::refreshVitList);
            }
        });
    }
    private void downloadFile(String url0, File dst, long total, String label) throws Exception {
        File part = new File(dst.getParent(), dst.getName() + ".part");
        long have = part.exists() ? part.length() : 0;
        if (have > total) { part.delete(); have = 0; }
        setStage("下载 " + label + "…");
        ui.post(() -> { if (progress != null) { progress.setIndeterminate(false); progress.setMax(100); } });
        String url = url0;
        HttpURLConnection conn = null;
        for (int hop = 0; hop < 6; hop++) {
            conn = (HttpURLConnection) new URL(url).openConnection();
            activeConn = conn;
            conn.setConnectTimeout(20000); conn.setReadTimeout(60000);
            conn.setInstanceFollowRedirects(false);
            if (have > 0) conn.setRequestProperty("Range", "bytes=" + have + "-");
            int code = conn.getResponseCode();
            if (code >= 300 && code < 400) { url = conn.getHeaderField("Location"); conn.disconnect(); continue; }
            if (code == 200) have = 0;
            else if (code != 206) throw new Exception("HTTP " + code);
            break;
        }
        try (InputStream in = conn.getInputStream();
             FileOutputStream out = new FileOutputStream(part, have > 0)) {
            byte[] buf = new byte[1 << 16]; int n; long done = have; long lastUi = 0;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n); done += n;
                if (done - lastUi > (1 << 20)) {
                    lastUi = done;
                    final int pct = (int) (done * 100 / total); final long d = done;
                    ui.post(() -> { if (progress != null) progress.setProgress(pct);
                        stageText = "下载 " + label + " " + pct + "%（" + d / 1048576 + "/" + total / 1048576 + " MB）";
                        if (status != null) status.setText(stageText);
                        if (vitDownloadingVariant != null) {
                            vitDownloadPct = pct;
                            for (int i = 0; i < ModelStore.VIT_VARIANTS.length; i++)
                                if (ModelStore.VIT_VARIANTS[i].variant.equals(vitDownloadingVariant)
                                        && vitSubs[i] != null)
                                    vitSubs[i].setText(ModelStore.VIT_VARIANTS[i].desc + " · "
                                        + ModelStore.VIT_VARIANTS[i].sizeText() + " · 下载中 " + pct + "%");
                        } });
                }
            }
        }
        if (part.length() != total)
            throw new Exception("下载中断（" + part.length() / 1048576 + "/" + total / 1048576 + " MB）");
        if (dst.exists()) dst.delete();
        if (!part.renameTo(dst)) throw new Exception("保存模型文件失败");
    }
    private static String digest(File f, String algo) throws Exception {
        MessageDigest md = MessageDigest.getInstance(algo);
        try (InputStream in = new FileInputStream(f)) {
            byte[] buf = new byte[1 << 16]; int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        StringBuilder sb = new StringBuilder();
        for (byte b : md.digest()) sb.append(String.format(Locale.US, "%02x", b));
        return sb.toString();
    }

    // ---------- 选图 ----------
    private void loadImage(Uri uri) {
        final int gen = workGen.incrementAndGet();
        setStage("读取图片…");
        workExec.execute(() -> {
            try {
                BitmapFactory.Options o = new BitmapFactory.Options(); o.inJustDecodeBounds = true;
                try (InputStream in = getContentResolver().openInputStream(uri)) { BitmapFactory.decodeStream(in, null, o); }
                int sample = 1;
                while (Math.max(o.outWidth, o.outHeight) / sample > 2048) sample *= 2;
                BitmapFactory.Options o2 = new BitmapFactory.Options(); o2.inSampleSize = sample;
                Bitmap bmp;
                try (InputStream in = getContentResolver().openInputStream(uri)) { bmp = BitmapFactory.decodeStream(in, null, o2); }
                if (bmp == null) throw new Exception("图片解码失败");
                try (InputStream in = getContentResolver().openInputStream(uri)) {
                    int ori = new ExifInterface(in).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
                    Matrix mx = new Matrix();
                    if (ori == ExifInterface.ORIENTATION_ROTATE_90) mx.postRotate(90);
                    else if (ori == ExifInterface.ORIENTATION_ROTATE_180) mx.postRotate(180);
                    else if (ori == ExifInterface.ORIENTATION_ROTATE_270) mx.postRotate(270);
                    if (!mx.isIdentity()) bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), mx, true);
                } catch (Exception ignored) {}
                if (gen != workGen.get()) return;
                original = bmp; manualCrop=false; faceMidX=-1; cutout = null; baseAlpha = null; finalAlpha = null; maskBmp = null;
                postAlphaSrc = null; vitAlphaSrc = null; originalUri = uri;
                ui.post(this::refreshPreview);
                runCutout();
            } catch (Exception e) { if (gen == workGen.get()) endStage("选图失败：" + e.getMessage()); }
        });
    }
    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null) return;
        if (req == REQ_TREE && data.getData() != null) {
            Uri tree = data.getData();
            try {
                getContentResolver().takePersistableUriPermission(tree,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
                safTreeUri = tree;
                getSharedPreferences("koutu", MODE_PRIVATE).edit()
                    .putString("safTreeUri", tree.toString()).apply();
                setStatus("模型文件夹已设为 " + safPathText() + "，正在同步已有模型…");
                migrateModelsAsync();
                refreshModelList();
                if (showSettingsRefresh != null) showSettingsRefresh[0].run();
            } catch (Exception e) {
                toast("文件夹授权失败：" + e.getMessage());
            }
        }
        else if (req == REQ_PICK && data.getData() != null) loadImage(data.getData());
        else if (req == REQ_CAMERA && data.getExtras() != null) {
            Bitmap bmp = (Bitmap) data.getExtras().get("data");
            if (bmp != null) {
                workGen.incrementAndGet();
                original = bmp; manualCrop=false; faceMidX=-1; cutout = null; baseAlpha = null; finalAlpha = null; maskBmp = null;
                postAlphaSrc = null; vitAlphaSrc = null; originalUri = null;
                refreshPreview(); runCutout();
            }
        }
    }

    // ---------- 推理（XNNPACK 优先：无 NNAPI 编译等待） ----------
    private OrtSession createSession(String path, String[] providers) throws Exception {
        if (env == null) env = OrtEnvironment.getEnvironment();
        Exception last = null;
        for (String t : providers) {
            try {
                OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
                // XNNPACK 有独立线程池，ORT intra 设1防争抢（官方推荐）；CPU 时用半数核
                opts.setIntraOpNumThreads(t.equals("XNNPACK") ? 1
                    : Math.max(2, Runtime.getRuntime().availableProcessors() / 2));
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                if (t.equals("XNNPACK")) {
                    Method mm = OrtSession.SessionOptions.class.getMethod("addXnnpack", java.util.Map.class);
                    mm.invoke(opts, Collections.singletonMap("intra_op_num_threads",
                        String.valueOf(Runtime.getRuntime().availableProcessors())));
                }
                OrtSession s = env.createSession(path, opts);
                if (path.contains("vitmatte")) vitProviderUsed = t; else providerUsed = t;
                return s;
            } catch (Throwable e) { last = e instanceof Exception ? (Exception) e : new Exception(e); }
        }
        throw last != null ? last : new Exception("模型加载失败");
    }
    private OrtSession getSession(Models.Model m) throws Exception {
        if (session != null && m.id.equals(sessionModelId)) return session;
        if (session != null) { try { session.close(); } catch (Exception ignored) {} session = null; }
        session = createSession(ensureLocal(m.fileName()).getAbsolutePath(), new String[]{"XNNPACK", "CPU"});
        sessionModelId = m.id;
        return session;
    }
    private OrtSession getVitSession() throws Exception {
        if (vitSession != null && !currentVit().variant.equals(vitSessionVariant)) {
            try { vitSession.close(); } catch (Exception ignored) {}
            vitSession = null;
        }
        if (vitSession == null) {
            vitSession = createSession(ensureLocal(currentVit().fileName()).getAbsolutePath(),
                new String[]{"XNNPACK", "CPU"});
            vitSessionVariant = currentVit().variant;
        }
        return vitSession;
    }

    private void runCutout() {
        if (original == null) { setStatus("先选一张图。"); return; }
        Models.Model m = currentModel();
        if (!modelInstalled(m.fileName())) {
            setStatus("抠图组件未下载，点上方「下载抠图组件」或去 ⚙ 设置下载。");
            return;
        }
        // 勾选才下载：抠图不自动下载 ViTMatte，未下载时 buildCutout 跳过并提示
        final int gen = workGen.incrementAndGet();
        final Bitmap src = original;
        setStage("抠图中 · " + m.label + "…");
        workExec.execute(() -> {
            if (gen != workGen.get()) return; // 过期任务直接跳过，不排队
            long t0 = System.currentTimeMillis();
            try {
                if (session == null || !m.id.equals(sessionModelId))
                    setStage("加载模型 " + m.label + "（首次稍慢）…");
                int[] alpha = inferAlpha(m, src);
                if (gen != workGen.get()) return;
                baseAlpha = alpha; postAlphaSrc = null; vitAlphaSrc = null;
                long segMs = System.currentTimeMillis() - t0;
                setStage("边缘处理中…");
                String extra = buildCutout(src);
                if (gen != workGen.get()) return;
                ui.post(this::refreshPreview);
                endStage("完成 · " + m.label + "（" + providerUsed + " " + segMs + "ms）" + extra
                    + "，总 " + (System.currentTimeMillis() - t0) + "ms。点底部保存即可。");
            } catch (Throwable e) {
                try { if (session != null) session.close(); } catch (Exception ignored) {}
                session = null; sessionModelId = null;
                if (gen == workGen.get())
                    endStage("抠图失败（" + m.label + "）：" + e.getMessage() + "。建议换 BiRefNet-Lite 再试。");
            }
        });
    }

    private int[] inferAlpha(Models.Model m, Bitmap src) throws Exception {
        int size = m.input;
        Bitmap small = Bitmap.createScaledBitmap(src, size, size, true);
        int[] px = new int[size * size];
        small.getPixels(px, 0, size, 0, 0, size, size);
        int max = 1;
        for (int p : px) max = Math.max(max, Math.max(Color.red(p), Math.max(Color.green(p), Color.blue(p))));
        float[] data = new float[3 * size * size];
        for (int i = 0; i < px.length; i++) {
            data[i] = (Color.red(px[i]) / (float) max - m.mean[0]) / m.std[0];
            data[size * size + i] = (Color.green(px[i]) / (float) max - m.mean[1]) / m.std[1];
            data[2 * size * size + i] = (Color.blue(px[i]) / (float) max - m.mean[2]) / m.std[2];
        }
        OrtSession sess = getSession(m);
        String inputName = sess.getInputNames().iterator().next();
        float[] pred;
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), new long[]{1, 3, size, size});
             OrtSession.Result res = sess.run(Collections.singletonMap(inputName, tensor))) {
            float[][][][] arr = (float[][][][]) res.get(0).getValue();
            pred = flatten(arr[0][0]);
        }
        // v2.4.0 根因修复：BiRefNet 输出是 logits，rembg 先 sigmoid 再 min-max。
        // 旧版直接对 logits 做 min-max，个别异常大 logit（如鼻子）把人物 alpha
        // 整体压低成鬼影；ISNet 图内已 sigmoid，不重复。
        if (m.sigmoid) for (int i = 0; i < pred.length; i++)
            pred[i] = (float) (1.0 / (1.0 + Math.exp(-pred[i])));
        float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
        for (float f : pred) { mn = Math.min(mn, f); mx = Math.max(mx, f); }
        float range = Math.max(mx - mn, 1e-6f);
        int[] maskPx = new int[size * size];
        for (int i = 0; i < pred.length; i++)
            maskPx[i] = Color.argb(Math.round((pred[i] - mn) / range * 255f), 255, 255, 255);
        Bitmap maskSmall = Bitmap.createBitmap(maskPx, size, size, Bitmap.Config.ARGB_8888);
        Bitmap mask = Bitmap.createScaledBitmap(maskSmall, src.getWidth(), src.getHeight(), true);
        int[] mPx = new int[src.getWidth() * src.getHeight()];
        mask.getPixels(mPx, 0, src.getWidth(), 0, 0, src.getWidth(), src.getHeight());
        int[] alpha = new int[mPx.length];
        for (int i = 0; i < mPx.length; i++) alpha[i] = Color.alpha(mPx[i]);
        return alpha;
    }

    /** 流水线：post -> ViTMatte/AlphaMatting -> decontaminate。work 线程调用。 */
    private String buildCutout(Bitmap src) {
        int w = src.getWidth(), h = src.getHeight();
        int[] alpha = baseAlpha;
        StringBuilder note = new StringBuilder();
        if (postOn) {
            if (postAlphaSrc != baseAlpha) {
                postAlphaCache = EdgeRefine.postProcessMask(baseAlpha, w, h);
                postAlphaSrc = baseAlpha;
            }
            alpha = postAlphaCache;
        }
        boolean alphaMatted = false;
        int[] preRefine = alpha;
        if (vitOn) {
            if (!modelInstalled(currentVit().fileName())) {
                note.append("；ViTMatte 未下载已跳过（勾选开关才下载）");
            } else {
                long t = System.currentTimeMillis();
                try {
                    if (!ModelStore.vitCacheValid(vitAlphaSrc == alpha, vitAlphaVariant, vitVariant)) {
                        setStage("ViTMatte 精修发丝中（" + vitVariant + "）…");
                        vitAlphaCache = vitmatteAlpha(src, alpha);
                        vitAlphaSrc = alpha; vitAlphaVariant = vitVariant;
                    }
                    if (EdgeRefine.alphaCollapsed(preRefine, vitAlphaCache)) {
                        vitAlphaSrc = null; vitAlphaVariant = null;
                        note.append("；ViTMatte 结果异常（alpha 骤降）已回退原蒙版");
                    } else {
                        alpha = vitAlphaCache;
                        note.append("；ViTMatte ").append(System.currentTimeMillis() - t).append("ms");
                    }
                } catch (Throwable e) {
                    try { if (vitSession != null) vitSession.close(); } catch (Exception ignored) {}
                    vitSession = null; vitAlphaSrc = null; vitAlphaVariant = null;
                    note.append("；ViTMatte 失败已回退");
                }
            }
        } else if (alphaOn) {
            long t = System.currentTimeMillis();
            try {
                setStage("Alpha Matting 精修中（效果最好，腐蚀 40 优先）…");
                int[] srcPx0 = new int[w * h];
                src.getPixels(srcPx0, 0, w, 0, 0, w, h);
                // 自适应：腐蚀40不收敛/骤降自动降20->10重试，240/10不变
                int[] refined = EdgeRefine.alphaMattingAdaptive(srcPx0, w, h, alpha, AM_FG, AM_BG);
                alpha = refined;
                alphaMatted = true;
                note.append("；Alpha Matting 腐蚀").append(EdgeRefine.lastErodeUsed)
                    .append(EdgeRefine.lastAmAttempts > 1
                        ? "（重试" + EdgeRefine.lastAmAttempts + "次）" : "")
                    .append(" ").append(System.currentTimeMillis() - t).append("ms");
            } catch (Throwable e) {
                note.append("；Alpha Matting 失败已回退");
            }
        }
        int[] srcPx = new int[w * h];
        src.getPixels(srcPx, 0, w, 0, 0, w, h);
        int[] outPx;
        if (alphaMatted || deconOn) {
            outPx = EdgeRefine.decontaminate(srcPx, w, h, alpha);
            // 去色校验：前景区亮度被整体抬高 >60 视为发散发白，回退原图 RGB
            double bOrig = 0, bDec = 0; long cnt = 0;
            for (int i = 0; i < outPx.length; i++) if (alpha[i] > 200) {
                bOrig += ((srcPx[i] >> 16 & 255) + (srcPx[i] >> 8 & 255) + (srcPx[i] & 255)) / 3.0;
                bDec += ((outPx[i] >> 16 & 255) + (outPx[i] >> 8 & 255) + (outPx[i] & 255)) / 3.0;
                cnt++;
            }
            if (cnt > 0 && Math.abs(bDec / cnt - bOrig / cnt) > 25) {
                outPx = new int[w * h];
                for (int i = 0; i < outPx.length; i++) outPx[i] = (alpha[i] << 24) | (srcPx[i] & 0xFFFFFF);
                note.append("；去边缘色污染结果异常已回退原色");
            }
        } else {
            outPx = new int[w * h];
            for (int i = 0; i < outPx.length; i++) outPx[i] = (alpha[i] << 24) | (srcPx[i] & 0xFFFFFF);
        }
        finalAlpha = alpha;
        cutout = Bitmap.createBitmap(outPx, w, h, Bitmap.Config.ARGB_8888);
        int[] mPx = new int[w * h];
        for (int i = 0; i < mPx.length; i++) mPx[i] = Color.rgb(alpha[i], alpha[i], alpha[i]);
        maskBmp = Bitmap.createBitmap(mPx, w, h, Bitmap.Config.ARGB_8888);
        alphaBox = computeAlphaBox(alpha, w, h);
        detectFace(src);
        return note.toString();
    }

    private void detectFace(Bitmap src){
        faceMidX=-1;
        try{
            int w=src.getWidth()&~1, h=src.getHeight()&~1;
            Bitmap rgb=Bitmap.createBitmap(w,h,Bitmap.Config.RGB_565);
            new Canvas(rgb).drawBitmap(src,0,0,null);
            FaceDetector.Face[] faces=new FaceDetector.Face[1];
            int n=new FaceDetector(w,h,1).findFaces(rgb,faces);
            if(n>0 && faces[0].confidence()>0.3f){
                PointF mid=new PointF(); faces[0].getMidPoint(mid);
                faceMidX=mid.x; faceMidY=mid.y; faceEyeDist=faces[0].eyesDistance();
            }
            rgb.recycle();
        }catch(Throwable ignored){}
    }
    private int[] currentCrop(IdPhotoLayout.Size sz){
        int W=cutout.getWidth(), H=cutout.getHeight();
        if(manualCrop) return IdPhotoLayout.cropFromCenter(W,H,manCx,manCy,manCropH,sz.w,sz.h);
        if(faceMidX>=0 && faceEyeDist>0) return IdPhotoLayout.computeCropFace(W,H,faceMidX,faceMidY,faceEyeDist,sz.w,sz.h);
        int[] b=alphaBox;
        return IdPhotoLayout.computeCropNorm(W,H,b[0],b[1],b[2],b[3],sz.w,sz.h);
    }
    private Bitmap idPreviewBitmap(){
        IdPhotoLayout.Size sz=IdPhotoLayout.SIZES[idIndex];
        int[] c=currentCrop(sz);
        Bitmap cropped=Bitmap.createBitmap(cutout,c[0],c[1],c[2],c[3]);
        Bitmap scaled=Bitmap.createScaledBitmap(cropped,sz.w,sz.h,true);
        int color=bgColor()==Color.TRANSPARENT?Color.WHITE:bgColor();
        return composite(scaled,color);
    }
    private void applyPipeline() {
        if (original == null || baseAlpha == null) return;
        final int gen = workGen.incrementAndGet();
        final Bitmap src = original;
        setStage("边缘处理中…");
        workExec.execute(() -> {
            if (gen != workGen.get()) return;
            long t0 = System.currentTimeMillis();
            try {
                String extra = buildCutout(src);
                if (gen != workGen.get()) return;
                ui.post(this::refreshPreview);
                endStage("边缘处理完成" + extra + "，总 " + (System.currentTimeMillis() - t0) + "ms。");
            } catch (Throwable e) {
                if (gen == workGen.get()) endStage("边缘处理失败：" + e.getMessage());
            }
        });
    }

    private int[] vitmatteAlpha(Bitmap src, int[] base) throws Exception {
        final int S = 1024;
        int w = src.getWidth(), h = src.getHeight();
        int[] trimap = EdgeRefine.trimap(base, w, h);
        Bitmap imgSmall = Bitmap.createScaledBitmap(src, S, S, true);
        int[] imgPx = new int[S * S];
        imgSmall.getPixels(imgPx, 0, S, 0, 0, S, S);
        float[] data = new float[4 * S * S];
        for (int y = 0; y < S; y++) {
            int ty = Math.min(h - 1, y * h / S);
            for (int x = 0; x < S; x++) {
                int i = y * S + x, p = imgPx[i];
                data[i] = Color.red(p) / 255f;
                data[S * S + i] = Color.green(p) / 255f;
                data[2 * S * S + i] = Color.blue(p) / 255f;
                data[3 * S * S + i] = trimap[ty * w + Math.min(w - 1, x * w / S)] / 255f;
            }
        }
        OrtSession sess = getVitSession();
        float[] pred;
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), new long[]{1, 4, S, S});
             OrtSession.Result res = sess.run(Collections.singletonMap("pixel_values", tensor))) {
            pred = flatten(((float[][][][]) res.get(0).getValue())[0][0]);
        }
        int[] maskPx = new int[S * S];
        for (int i = 0; i < pred.length; i++) {
            float v = Math.max(0f, Math.min(1f, pred[i]));
            maskPx[i] = Color.argb((int) (v * 255f), 255, 255, 255);
        }
        Bitmap mask = Bitmap.createScaledBitmap(
            Bitmap.createBitmap(maskPx, S, S, Bitmap.Config.ARGB_8888), w, h, true);
        int[] mPx = new int[w * h];
        mask.getPixels(mPx, 0, w, 0, 0, w, h);
        int[] alpha = new int[mPx.length];
        for (int i = 0; i < mPx.length; i++) alpha[i] = Color.alpha(mPx[i]);
        return alpha;
    }
    private static float[] flatten(float[][] a) {
        float[] out = new float[a.length * a[0].length];
        for (int i = 0; i < a.length; i++) System.arraycopy(a[i], 0, out, i * a[0].length, a[0].length);
        return out;
    }
    private int[] computeAlphaBox(int[] alpha, int w, int h) {
        int minX = w, minY = h, maxX = -1, maxY = -1;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            if (alpha[y * w + x] > 128) {
                if (x < minX) minX = x; if (x > maxX) maxX = x;
                if (y < minY) minY = y; if (y > maxY) maxY = y;
            }
        }
        if (maxX < 0) return new int[]{0, 0, w, h};
        return new int[]{minX, minY, maxX - minX + 1, maxY - minY + 1};
    }

    // ---------- 预览（底色用背景色实现，不在主线程合成大图） ----------
    private int bgColor() {
        switch (bgIndex) {
            case 1: return Color.WHITE;
            case 2: return Color.rgb(67, 142, 219);
            case 3: return Color.rgb(255, 0, 0);
            default: return Color.TRANSPARENT;
        }
    }
    private void refreshPreview() {
        if (preview == null) return; // 主页无预览（设置后台切换开关时）
        if (viewIndex == 1) {
            preview.setBackgroundColor(cSurfaceCard);
            if (original != null) preview.setImageBitmap(original);
        } else if (onlyMaskOn && maskBmp != null) {
            preview.setBackgroundColor(Color.BLACK);
            preview.setImageBitmap(maskBmp);
        } else if (cutout != null && (mode==0||mode==3) && alphaBox!=null) {
            preview.setBackgroundColor(cSurfaceCard);
            preview.setImageBitmap(idPreviewBitmap());
        } else if (cutout != null) {
            if (bgIndex == 0) preview.setBackground(checkerboard());
            else preview.setBackgroundColor(bgColor());
            preview.setImageBitmap(cutout);
        } else if (original != null) {
            preview.setBackgroundColor(cSurfaceCard);
            preview.setImageBitmap(original);
        }
    }
    private Bitmap composite(Bitmap cut, int color) {
        if (color == Color.TRANSPARENT) return cut;
        Bitmap out = Bitmap.createBitmap(cut.getWidth(), cut.getHeight(), Bitmap.Config.ARGB_8888);
        Canvas cv = new Canvas(out); cv.drawColor(color); cv.drawBitmap(cut, 0, 0, null);
        return out;
    }

    // ---------- 保存（独立队列 + 快照 + IS_PENDING，失败删残留并明确报错） ----------
    private interface BitmapWriter { void write(OutputStream out) throws Exception; }

    private void saveToGallery(String baseName, String mime, String ext, BitmapWriter writer, String desc) {
        setStage("保存中 · " + desc + "…");
        saveExec.execute(() -> {
            Uri uri = null;
            try {
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Images.Media.DISPLAY_NAME,
                    baseName + "_" + System.currentTimeMillis() + ext);
                cv.put(MediaStore.Images.Media.MIME_TYPE, mime);
                cv.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/LinKoutu");
                cv.put(MediaStore.Images.Media.IS_PENDING, 1);
                uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
                if (uri == null) throw new Exception("相册拒绝写入（MediaStore insert 返回空）");
                OutputStream out = getContentResolver().openOutputStream(uri, "w");
                if (out == null) throw new Exception("相册文件打开失败");
                try (OutputStream o = out) { writer.write(o); o.flush(); }
                ContentValues done = new ContentValues();
                done.put(MediaStore.Images.Media.IS_PENDING, 0);
                if (getContentResolver().update(uri, done, null, null) < 1)
                    throw new Exception("相册发布失败（IS_PENDING 更新 0 行）");
                endStage("已保存到相册 Pictures/LinKoutu · " + desc + "。");
                toast("已保存到相册");
            } catch (Throwable e) {
                if (uri != null) try { getContentResolver().delete(uri, null, null); } catch (Exception ignored) {}
                endStage("保存失败：" + e.getMessage() + "。再点一次保存重试；若一直失败，检查存储空间。");
                toast("保存失败，再点一次重试");
            }
        });
    }
    private void savePngSnapshot(Bitmap bmp, String baseName, String desc) {
        // 快照：bmp 引用在点击瞬间固定，后续重算生成新 Bitmap 不影响本次保存
        saveToGallery(baseName, "image/png", ".png", out -> {
            if (!bmp.compress(Bitmap.CompressFormat.PNG, 100, out))
                throw new Exception("PNG 编码失败");
        }, desc + " " + bmp.getWidth() + "×" + bmp.getHeight());
    }
    private void saveCurrent() {
        final Bitmap cut = cutout, mask = maskBmp;
        final boolean onlyMask = onlyMaskOn;
        final int color = bgColor();
        if (cut == null) { toast("先选图抠图，再保存"); return; }
        if (onlyMask && mask != null) { savePngSnapshot(mask, "mask", "蒙版"); return; }
        // 合成在保存线程做，不卡主线程
        saveToGallery("koutu", "image/png", ".png", out -> {
            Bitmap bmp = composite(cut, color);
            if (!bmp.compress(Bitmap.CompressFormat.PNG, 100, out))
                throw new Exception("PNG 编码失败");
        }, "抠图 " + cut.getWidth() + "×" + cut.getHeight());
    }
    private void saveOriginal() {
        final Uri uri = originalUri;
        final Bitmap orig = original;
        if (orig == null) { toast("先选图"); return; }
        if (uri == null) {
            savePngSnapshot(orig, "yuantu_paizhao", "拍照原图（缩略图尺寸）");
            return;
        }
        String mime = getContentResolver().getType(uri);
        if (mime == null) mime = "image/jpeg";
        String ext = mime.contains("png") ? ".png" : mime.contains("webp") ? ".webp" : ".jpg";
        saveToGallery("yuantu", mime, ext, out -> {
            try (InputStream in = getContentResolver().openInputStream(uri)) {
                if (in == null) throw new Exception("原图读取失败（权限已失效，请重新选图）");
                byte[] buf = new byte[1 << 16]; int n; long bytes = 0;
                while ((n = in.read(buf)) > 0) { out.write(buf, 0, n); bytes += n; }
                if (bytes == 0) throw new Exception("原图为空文件");
            }
        }, "未压缩原图");
    }

    // ---------- 证件照 ----------
    private void makeIdPhoto(boolean sheet) {
        final Bitmap cut = cutout;
        final int[] box = alphaBox;
        if (cut == null || box == null) { toast("先抠图（证件照建议 BiRefNet-Lite）"); return; }
        final IdPhotoLayout.Size sz = IdPhotoLayout.SIZES[idIndex];
        final int color = bgColor() == Color.TRANSPARENT ? Color.WHITE : bgColor();
        setStage(sheet ? "生成 6 寸排版中…" : "生成证件照中…");
        workExec.execute(() -> {
            try {
                int[] crop = currentCrop(sz);
                Bitmap cropped = Bitmap.createBitmap(cut, crop[0], crop[1], crop[2], crop[3]);
                Bitmap scaled = Bitmap.createScaledBitmap(cropped, sz.w, sz.h, true);
                Bitmap single = composite(scaled, color);
                if (!sheet) {
                    ui.post(() -> { preview.setBackgroundColor(color); preview.setImageBitmap(single); });
                    savePngSnapshot(single, "zhengjianzhao_" + sz.w + "x" + sz.h, sz.label);
                } else {
                    int[] g = IdPhotoLayout.grid(sz.w, sz.h);
                    Bitmap sheetBmp = Bitmap.createBitmap(IdPhotoLayout.SHEET_W, IdPhotoLayout.SHEET_H, Bitmap.Config.ARGB_8888);
                    Canvas cv = new Canvas(sheetBmp); cv.drawColor(Color.WHITE);
                    Bitmap photo = g[3] == 1 ? rotate90(single) : single;
                    int gap = 12;
                    int usedW = g[0] * photo.getWidth() + (g[0] - 1) * gap;
                    int usedH = g[1] * photo.getHeight() + (g[1] - 1) * gap;
                    int ox = (IdPhotoLayout.SHEET_W - usedW) / 2, oy = (IdPhotoLayout.SHEET_H - usedH) / 2;
                    Paint border = new Paint(); border.setStyle(Paint.Style.STROKE); border.setColor(Color.LTGRAY);
                    for (int r = 0; r < g[1]; r++) for (int c = 0; c < g[0]; c++) {
                        int x = ox + c * (photo.getWidth() + gap), y = oy + r * (photo.getHeight() + gap);
                        cv.drawBitmap(photo, x, y, null);
                        cv.drawRect(x, y, x + photo.getWidth() - 1, y + photo.getHeight() - 1, border);
                    }
                    ui.post(() -> { preview.setBackgroundColor(Color.WHITE); preview.setImageBitmap(sheetBmp); });
                    savePngSnapshot(sheetBmp, "zhengjianzhao_6cun_" + g[2] + "zhang",
                        "6寸排版 " + sz.label + " 共" + g[2] + "张");
                }
            } catch (Throwable e) {
                endStage("证件照生成失败：" + e.getMessage());
            }
        });
    }
    private Bitmap rotate90(Bitmap b) {
        Matrix m = new Matrix(); m.postRotate(90);
        return Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), m, true);
    }

    @Override public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level >= TRIM_MEMORY_RUNNING_LOW) { // 内存紧张释放模型session,下次用时重建,防OOM闪退
            workGen.incrementAndGet();
            try { if (session != null) session.close(); } catch (Exception ignored) {}
            try { if (vitSession != null) vitSession.close(); } catch (Exception ignored) {}
            session = null; sessionModelId = null; vitSession = null; vitSessionVariant = null;
        }
    }
    @Override protected void onDestroy() {
        super.onDestroy();
        workGen.incrementAndGet();
        try { if (session != null) session.close(); } catch (Exception ignored) {}
        try { if (vitSession != null) vitSession.close(); } catch (Exception ignored) {}
    }
}
