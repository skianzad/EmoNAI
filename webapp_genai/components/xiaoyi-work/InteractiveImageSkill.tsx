"use client";

import { useEffect, useRef, useState } from "react";
import { useLang } from "@/lib/i18n";
import { buildInteractiveEmbed, buildInteractiveHtml, type InteractiveExportOptions, type InteractiveExportScene } from "./interactiveExport";
import { SkillFrame } from "./SkillFrame";
import { VISUAL_SKILLS } from "./skills";

type Props = {
  onBack: () => void;
};

type SceneId = "chef" | "beach";
type PropKind = "cucumber" | "splash";

/**
 * Product demo:
 * 1) Nano Banana / AI edit generates real keyframes (knife up ↔ knife down)
 * 2) Physics engine owns the action — on frame switch, props launch
 */
const SCENES: Record<
  SceneId,
  {
    en: string;
    zh: string;
    editA: string;
    editB: string;
    editALabel: { en: string; zh: string };
    editBLabel: { en: string; zh: string };
    headline: { en: string; zh: string };
    prop: PropKind;
    actionEn: string;
    actionZh: string;
    physicsUp: { en: string; zh: string };
    physicsDown: { en: string; zh: string };
    impact: { x: number; y: number };
  }
> = {
  chef: {
    en: "Book a chef",
    zh: "预订厨师",
    // Real Nano Banana keyframes — same scene, knife pose differs
    editA: "/xiaoyi-work/interactive/chef_knife_up.jpg",
    editB: "/xiaoyi-work/interactive/chef_knife_down.jpg",
    editALabel: { en: "Edit A · knife up (source)", zh: "编辑 A · 刀抬起（原图）" },
    editBLabel: { en: "Edit B · knife down (Nano Banana)", zh: "编辑 B · 刀落下（Nano Banana）" },
    headline: { en: "Book a chef", zh: "预订厨师" },
    prop: "cucumber",
    actionEn: "Trigger chop",
    actionZh: "触发砍切",
    physicsUp: { en: "Keyframe: knife up", zh: "关键帧：刀抬起" },
    physicsDown: { en: "Keyframe: knife down + cucumbers", zh: "关键帧：刀落下 + 黄瓜" },
    impact: { x: 0.36, y: 0.56 },
  },
  beach: {
    en: "Book a beach house",
    zh: "预订海滩别墅",
    editA: "/xiaoyi-work/interactive/IMG_3009.jpg",
    editB: "/xiaoyi-work/interactive/IMG_3010.jpg",
    editALabel: { en: "Edit A · toss up", zh: "编辑 A · 抛起" },
    editBLabel: { en: "Edit B · catch", zh: "编辑 B · 接住" },
    headline: { en: "Book a beach house", zh: "预订海滩别墅" },
    prop: "splash",
    actionEn: "Trigger toss",
    actionZh: "触发抛接",
    physicsUp: { en: "Keyframe: toss up", zh: "关键帧：抛起" },
    physicsDown: { en: "Keyframe: catch + splash", zh: "关键帧：接住 + 水花" },
    impact: { x: 0.48, y: 0.62 },
  },
};

type Particle = {
  id: number;
  kind: PropKind;
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  rot: number;
  spin: number;
  life: number;
};

const G = 1750;
const BOUNCE = 0.5;

function drawSplash(ctx: CanvasRenderingContext2D, p: Particle) {
  ctx.save();
  ctx.translate(p.x, p.y);
  ctx.rotate(p.rot);
  ctx.globalAlpha = Math.max(0, Math.min(1, p.life * 0.95));
  ctx.beginPath();
  ctx.ellipse(0, 0, p.r * 0.55, p.r * 0.95, 0, 0, Math.PI * 2);
  const g = ctx.createRadialGradient(-p.r * 0.15, -p.r * 0.3, 1, 0, 0, p.r);
  g.addColorStop(0, "rgba(255,255,255,0.95)");
  g.addColorStop(0.35, "rgba(125,211,252,0.9)");
  g.addColorStop(1, "rgba(14,116,144,0.55)");
  ctx.fillStyle = g;
  ctx.fill();
  ctx.restore();
}

export function InteractiveImageSkill({ onBack }: Props) {
  const { lang } = useLang();
  const zh = lang === "zh";
  const skill = VISUAL_SKILLS.find((item) => item.id === "interactive-image")!;
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const particlesRef = useRef<Particle[]>([]);
  const frameRef = useRef(0); // 0 = edit A, 1 = edit B
  const nextId = useRef(1);
  const sizeRef = useRef({ w: 720, h: 900 });
  const cukeImgRef = useRef<HTMLImageElement | null>(null);
  const [scene, setScene] = useState<SceneId>("chef");
  const sceneRef = useRef(scene);
  sceneRef.current = scene;
  const [playing, setPlaying] = useState(true);
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const [chopPhase, setChopPhase] = useState<"up" | "down">("up");
  const [hits, setHits] = useState(0);
  const [auto, setAuto] = useState(true);
  const busyRef = useRef(false);
  const [ctaHref, setCtaHref] = useState("https://");
  const [exporting, setExporting] = useState(false);
  const [exportNote, setExportNote] = useState("");

  function exportInput(): [InteractiveExportScene, InteractiveExportOptions] {
    const cfg = SCENES[scene];
    const headline = zh ? cfg.headline.zh : cfg.headline.en;
    const href = ctaHref.trim() === "https://" ? "" : ctaHref.trim();
    return [
      {
        editA: cfg.editA,
        editB: cfg.editB,
        prop: cfg.prop,
        impact: cfg.impact,
        holdMs: scene === "beach" ? 520 : 420,
        intervalMs: scene === "beach" ? 2200 : 1600,
        sprite: cfg.prop === "cucumber" ? "/xiaoyi-work/interactive/cucumber_sprite.png" : undefined,
      },
      {
        title: headline,
        headline: "",
        ctaLabel: href ? (zh ? "立即预订" : "Book now") : "",
        ctaHref: href,
        autoLoop: auto,
        hint: zh ? "点按图片互动" : "Tap the image",
      },
    ];
  }

  async function runExport(kind: "download" | "copy" | "preview") {
    if (exporting) return;
    setExporting(true);
    setExportNote(zh ? "正在打包图片与脚本…" : "Packing images and script…");
    try {
      const [sceneInput, options] = exportInput();
      if (kind === "copy") {
        const snippet = await buildInteractiveEmbed(sceneInput, options);
        await navigator.clipboard.writeText(snippet);
        setExportNote(
          zh
            ? `已复制嵌入代码（${Math.round(snippet.length / 1024)} KB），粘贴到网页 HTML 中即可。`
            : `Embed code copied (${Math.round(snippet.length / 1024)} KB) — paste it into your page's HTML.`
        );
        return;
      }
      const html = await buildInteractiveHtml(sceneInput, options);
      const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
      if (kind === "preview") {
        window.open(url, "_blank", "noopener");
        setExportNote(zh ? "已在新标签页打开预览。" : "Preview opened in a new tab.");
      } else {
        const link = document.createElement("a");
        link.href = url;
        link.download = `interactive-${scene}.html`;
        link.click();
        setExportNote(
          zh
            ? `已下载 interactive-${scene}.html（${Math.round(html.length / 1024)} KB，图片已内嵌）。`
            : `Downloaded interactive-${scene}.html (${Math.round(html.length / 1024)} KB, images inlined).`
        );
      }
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (error) {
      setExportNote(error instanceof Error ? error.message : String(error));
    } finally {
      setExporting(false);
    }
  }

  function spawnBurst(force = 1) {
    const { w, h } = sizeRef.current;
    const cfg = SCENES[sceneRef.current];
    const ox = cfg.impact.x * w;
    const oy = cfg.impact.y * h;
    const kind = cfg.prop;

    if (kind === "splash") {
      const count = 14 + Math.floor(Math.random() * 8);
      for (let i = 0; i < count; i += 1) {
        const angle = -Math.PI * 0.95 + Math.random() * Math.PI * 0.9;
        const speed = (280 + Math.random() * 620) * force;
        particlesRef.current.push({
          id: nextId.current++,
          kind,
          x: ox + (Math.random() - 0.5) * 40,
          y: oy + (Math.random() - 0.5) * 18,
          vx: Math.cos(angle) * speed,
          vy: Math.sin(angle) * speed - 80,
          r: 4 + Math.random() * 9,
          rot: Math.random() * Math.PI,
          spin: (Math.random() - 0.5) * 8,
          life: 0.85 + Math.random() * 0.35,
        });
      }
      return;
    }

    const count = 6 + Math.floor(Math.random() * 5);
    for (let i = 0; i < count; i += 1) {
      const angle = -Math.PI * 0.9 + Math.random() * Math.PI * 0.75;
      const speed = (460 + Math.random() * 540) * force;
      particlesRef.current.push({
        id: nextId.current++,
        kind,
        x: ox + (Math.random() - 0.5) * 28,
        y: oy + (Math.random() - 0.5) * 14,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        r: 16 + Math.random() * 14,
        rot: Math.random() * Math.PI,
        spin: (Math.random() - 0.5) * 12,
        life: 1,
      });
    }
  }

  function triggerAction() {
    if (busyRef.current) return;
    busyRef.current = true;
    setHits((n) => n + 1);
    frameRef.current = 1;
    setChopPhase("down");
    spawnBurst(1);
    const hold = sceneRef.current === "beach" ? 520 : 420;
    window.setTimeout(() => {
      frameRef.current = 0;
      setChopPhase("up");
      busyRef.current = false;
    }, hold);
  }

  useEffect(() => {
    particlesRef.current = [];
    frameRef.current = 0;
    busyRef.current = false;
    setChopPhase("up");
  }, [scene]);

  useEffect(() => {
    if (!auto || !playing) return;
    const id = window.setInterval(() => triggerAction(), scene === "beach" ? 2200 : 1600);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [auto, playing, scene]);

  useEffect(() => {
    const stageEl = stageRef.current;
    const canvasEl = canvasRef.current;
    if (!stageEl || !canvasEl) return;
    const ctx = canvasEl.getContext("2d");
    if (!ctx) return;
    const stage = stageEl;
    const canvas = canvasEl;
    const drawCtx = ctx;

    const cache: Record<string, HTMLImageElement> = {};
    function load(src: string) {
      if (cache[src]) return cache[src];
      const img = new Image();
      img.src = src;
      cache[src] = img;
      return img;
    }
    load(SCENES.chef.editA);
    load(SCENES.chef.editB);
    load(SCENES.beach.editA);
    load(SCENES.beach.editB);
    const cuke = load("/xiaoyi-work/interactive/cucumber_sprite.png");
    cukeImgRef.current = cuke;

    function resize() {
      const rect = stage.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = rect.width;
      const h = rect.height;
      sizeRef.current = { w, h };
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      drawCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(stage);

    let raf = 0;
    let last = performance.now();

    function step(now: number) {
      raf = requestAnimationFrame(step);
      const dt = Math.min(0.033, (now - last) / 1000);
      last = now;
      if (playingRef.current) simulate(dt);
      draw();
    }

    function simulate(dt: number) {
      const { w, h } = sizeRef.current;
      const floor = h - 8;
      const next: Particle[] = [];
      for (const p of particlesRef.current) {
        const isSplash = p.kind === "splash";
        p.vy += (isSplash ? G * 0.85 : G) * dt;
        p.vx *= isSplash ? 0.992 : 0.998;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.rot += p.spin * dt;
        p.spin *= 0.995;
        p.life -= dt * (isSplash ? 0.55 : 0.12);

        if (p.x < p.r) {
          p.x = p.r;
          p.vx = Math.abs(p.vx) * BOUNCE;
        } else if (p.x > w - p.r) {
          p.x = w - p.r;
          p.vx = -Math.abs(p.vx) * BOUNCE;
        }
        if (p.y > floor - p.r) {
          p.y = floor - p.r;
          p.vy = -Math.abs(p.vy) * (isSplash ? 0.28 : BOUNCE);
          p.vx *= isSplash ? 0.7 : 0.85;
          if (isSplash) p.life -= 0.2;
          else if (Math.abs(p.vy) < 40) p.life -= 0.08;
        }
        if (p.life > 0.05) next.push(p);
      }
      particlesRef.current = next;
    }

    function drawParticle(p: Particle) {
      if (p.kind === "splash") {
        drawSplash(drawCtx, p);
        return;
      }
      const img = cukeImgRef.current;
      drawCtx.save();
      drawCtx.translate(p.x, p.y);
      drawCtx.rotate(p.rot);
      drawCtx.globalAlpha = Math.max(0, Math.min(1, p.life));
      if (img?.complete && img.naturalWidth) {
        const size = p.r * 2.2;
        drawCtx.drawImage(img, -size / 2, -size / 2, size, size);
      } else {
        drawCtx.beginPath();
        drawCtx.ellipse(0, 0, p.r * 1.1, p.r * 0.7, 0, 0, Math.PI * 2);
        drawCtx.fillStyle = "#22c55e";
        drawCtx.fill();
      }
      drawCtx.restore();
    }

    function draw() {
      const { w, h } = sizeRef.current;
      drawCtx.clearRect(0, 0, w, h);
      const cfg = SCENES[sceneRef.current];
      const src = frameRef.current === 0 ? cfg.editA : cfg.editB;
      const img = load(src);
      if (img.complete && img.naturalWidth) {
        const scale = Math.max(w / img.naturalWidth, h / img.naturalHeight);
        const dw = img.naturalWidth * scale;
        const dh = img.naturalHeight * scale;
        drawCtx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
      } else {
        drawCtx.fillStyle = "#1e293b";
        drawCtx.fillRect(0, 0, w, h);
      }
      for (const p of particlesRef.current) drawParticle(p);
    }

    canvas.addEventListener("pointerdown", triggerAction);
    raf = requestAnimationFrame(step);

    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      canvas.removeEventListener("pointerdown", triggerAction);
    };
  }, [zh]);

  const current = SCENES[scene];
  const hitLabel =
    scene === "chef"
      ? zh
        ? `砍切 · ${hits}`
        : `Chops · ${hits}`
      : zh
        ? `抛接 · ${hits}`
        : `Tosses · ${hits}`;

  return (
    <SkillFrame skill={skill} onBack={onBack} wide>
      <div className="xws-interactive">
        <div className="xws-card-hero xwi-physics">
          <div className="xwi-pipeline">
            <div className="xwi-step">
              <span>1</span>
              <div>
                <strong>{zh ? "Nano Banana 编辑关键帧" : "Nano Banana edit keyframes"}</strong>
                <em>
                  {scene === "chef"
                    ? zh
                      ? "同一张图 → 生成刀落下"
                      : "same photo → generate knife-down"
                    : zh
                      ? "抛起 / 接住两张图"
                      : "toss up / catch frames"}
                </em>
              </div>
            </div>
            <div className="xwi-step-arrow" aria-hidden>
              →
            </div>
            <div className="xwi-step">
              <span>2</span>
              <div>
                <strong>{zh ? "物理引擎切换并弹出" : "Physics swaps + launches"}</strong>
                <em>
                  {scene === "chef"
                    ? zh
                      ? "在 A/B 间切换 + 黄瓜切片弹出"
                      : "switch A/B + cucumber slices jump"
                    : zh
                      ? "切换关键帧 + 水花"
                      : "switch frames + splash"}
                </em>
              </div>
            </div>
          </div>

          <div className="xwi-toolbar">
            <p className="xws-lead">
              {scene === "chef"
                ? zh
                  ? "用 Nano Banana 从原图生成「刀落下」关键帧，再在两张图之间切换；落下瞬间黄瓜切片由物理弹出。"
                  : "Nano Banana generates the knife-down keyframe from the source. We switch between the two photos; on down, cucumber slices launch via physics."
                : zh
                  ? "抛接切换关键帧，溅起水花——不是黄瓜。"
                  : "Toss swaps keyframes and sprays splash — not cucumbers."}
            </p>
            <div className="xwi-actions">
              <button type="button" className={scene === "chef" ? "on" : ""} onClick={() => setScene("chef")}>
                {zh ? SCENES.chef.zh : SCENES.chef.en}
              </button>
              <button type="button" className={scene === "beach" ? "on" : ""} onClick={() => setScene("beach")}>
                {zh ? SCENES.beach.zh : SCENES.beach.en}
              </button>
              <button type="button" onClick={() => triggerAction()}>
                {zh ? current.actionZh : current.actionEn}
              </button>
              <button type="button" className={auto ? "on" : ""} onClick={() => setAuto((v) => !v)}>
                {zh ? "自动循环" : "Auto loop"}
              </button>
              <button type="button" onClick={() => setPlaying((v) => !v)}>
                {playing ? (zh ? "暂停" : "Pause") : zh ? "继续" : "Resume"}
              </button>
              <span className="xwi-hits">{hitLabel}</span>
            </div>
          </div>

          <div className="xwi-export">
            <div className="xwi-export-copy">
              <strong>{zh ? "导出为 HTML" : "Export as HTML"}</strong>
              <em>
                {zh
                  ? "单个文件，图片与物理脚本已内嵌，可直接放到任何网站。"
                  : "One self-contained file — images and physics inlined — drop it into any website."}
              </em>
            </div>
            <label className="xwi-export-link">
              <span>{zh ? "按钮链接（可选）" : "Button link (optional)"}</span>
              <input value={ctaHref} onChange={(event) => setCtaHref(event.target.value)} placeholder="https://" />
            </label>
            <div className="xwi-export-actions">
              <button type="button" className="primary" disabled={exporting} onClick={() => runExport("download")}>
                {zh ? "下载 HTML" : "Download HTML"}
              </button>
              <button type="button" disabled={exporting} onClick={() => runExport("copy")}>
                {zh ? "复制嵌入代码" : "Copy embed code"}
              </button>
              <button type="button" disabled={exporting} onClick={() => runExport("preview")}>
                {zh ? "预览" : "Preview"}
              </button>
            </div>
            {exportNote && <p className="xwi-export-note">{exportNote}</p>}
          </div>

          <div className="xwi-edit-row">
            <div className={`xwi-edit-card${chopPhase === "up" ? " on" : ""}`}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={current.editA} alt="" />
              <p>{zh ? current.editALabel.zh : current.editALabel.en}</p>
            </div>
            <div className={`xwi-edit-card${chopPhase === "down" ? " on" : ""}`}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={current.editB} alt="" />
              <p>{zh ? current.editBLabel.zh : current.editBLabel.en}</p>
            </div>
            <div className="xwi-stage xwi-stage-physics xwi-stage-play" ref={stageRef}>
              <canvas ref={canvasRef} aria-label={zh ? current.headline.zh : current.headline.en} />
              <div className="xwi-phase-pill">
                {chopPhase === "up"
                  ? zh
                    ? current.physicsUp.zh
                    : current.physicsUp.en
                  : zh
                    ? current.physicsDown.zh
                    : current.physicsDown.en}
              </div>
            </div>
          </div>
        </div>
      </div>
    </SkillFrame>
  );
}
