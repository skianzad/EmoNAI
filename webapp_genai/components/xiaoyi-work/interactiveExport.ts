export type InteractiveExportScene = {
  editA: string;
  editB: string;
  prop: "cucumber" | "splash";
  impact: { x: number; y: number };
  holdMs: number;
  intervalMs: number;
  sprite?: string;
};

export type InteractiveExportOptions = {
  title: string;
  headline: string;
  ctaLabel: string;
  ctaHref: string;
  autoLoop: boolean;
  hint: string;
};

type Embedded = {
  a: string;
  b: string;
  sprite: string;
  width: number;
  height: number;
};

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not load ${src}`));
    img.src = src;
  });
}

async function toDataUrl(src: string, maxSide: number, type: "image/jpeg" | "image/png") {
  const img = await loadImage(src);
  const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  canvas.getContext("2d")!.drawImage(img, 0, 0, canvas.width, canvas.height);
  return { url: canvas.toDataURL(type, 0.86), width: canvas.width, height: canvas.height };
}

async function embedAssets(scene: InteractiveExportScene): Promise<Embedded> {
  const [a, b, sprite] = await Promise.all([
    toDataUrl(scene.editA, 1280, "image/jpeg"),
    toDataUrl(scene.editB, 1280, "image/jpeg"),
    scene.sprite ? toDataUrl(scene.sprite, 192, "image/png") : Promise.resolve(null),
  ]);
  return { a: a.url, b: b.url, sprite: sprite?.url ?? "", width: a.width, height: a.height };
}

function escapeHtml(text: string) {
  return text.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]!);
}

function safeJson(value: unknown) {
  return JSON.stringify(value).replace(/</g, "\\u003c");
}

// Vanilla runtime shipped inside the export: swaps keyframes on tap / loop and launches physics props.
const RUNTIME = `(function (root, cfg) {
  var canvas = root.querySelector("canvas");
  var ctx = canvas.getContext("2d");
  var imgs = [new Image(), new Image()];
  imgs[0].src = cfg.a;
  imgs[1].src = cfg.b;
  var sprite = null;
  if (cfg.sprite) { sprite = new Image(); sprite.src = cfg.sprite; }
  var parts = [], frame = 0, busy = false, w = 1, h = 1, visible = true, last = performance.now();
  var G = 1750, BOUNCE = 0.5;
  var still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function resize() {
    var r = root.getBoundingClientRect();
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = r.width; h = r.height;
    canvas.width = Math.max(1, Math.floor(w * dpr));
    canvas.height = Math.max(1, Math.floor(h * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function burst() {
    var k = Math.max(0.5, w / 600);
    var ox = cfg.impact.x * w, oy = cfg.impact.y * h, i, a, s;
    if (cfg.prop === "splash") {
      var n = 14 + Math.floor(Math.random() * 8);
      for (i = 0; i < n; i++) {
        a = -Math.PI * 0.95 + Math.random() * Math.PI * 0.9;
        s = (280 + Math.random() * 620) * k;
        parts.push({ x: ox + (Math.random() - 0.5) * 40 * k, y: oy + (Math.random() - 0.5) * 18 * k, vx: Math.cos(a) * s, vy: Math.sin(a) * s - 80, r: (4 + Math.random() * 9) * k, rot: Math.random() * Math.PI, spin: (Math.random() - 0.5) * 8, life: 0.85 + Math.random() * 0.35 });
      }
      return;
    }
    var m = 6 + Math.floor(Math.random() * 5);
    for (i = 0; i < m; i++) {
      a = -Math.PI * 0.9 + Math.random() * Math.PI * 0.75;
      s = (460 + Math.random() * 540) * k;
      parts.push({ x: ox + (Math.random() - 0.5) * 28 * k, y: oy + (Math.random() - 0.5) * 14 * k, vx: Math.cos(a) * s, vy: Math.sin(a) * s, r: (16 + Math.random() * 14) * k, rot: Math.random() * Math.PI, spin: (Math.random() - 0.5) * 12, life: 1 });
    }
  }

  function trigger() {
    if (busy) return;
    busy = true;
    frame = 1;
    burst();
    setTimeout(function () { frame = 0; busy = false; }, cfg.holdMs);
  }

  function simulate(dt) {
    var floor = h - 8, next = [], splash = cfg.prop === "splash";
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i];
      p.vy += (splash ? G * 0.85 : G) * dt;
      p.vx *= splash ? 0.992 : 0.998;
      p.x += p.vx * dt; p.y += p.vy * dt;
      p.rot += p.spin * dt; p.spin *= 0.995;
      p.life -= dt * (splash ? 0.55 : 0.12);
      if (p.x < p.r) { p.x = p.r; p.vx = Math.abs(p.vx) * BOUNCE; }
      else if (p.x > w - p.r) { p.x = w - p.r; p.vx = -Math.abs(p.vx) * BOUNCE; }
      if (p.y > floor - p.r) {
        p.y = floor - p.r;
        p.vy = -Math.abs(p.vy) * (splash ? 0.28 : BOUNCE);
        p.vx *= splash ? 0.7 : 0.85;
        if (splash) p.life -= 0.2; else if (Math.abs(p.vy) < 40) p.life -= 0.08;
      }
      if (p.life > 0.05) next.push(p);
    }
    parts = next;
  }

  function drawPart(p) {
    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.rotate(p.rot);
    ctx.globalAlpha = Math.max(0, Math.min(1, cfg.prop === "splash" ? p.life * 0.95 : p.life));
    if (cfg.prop === "splash") {
      ctx.beginPath();
      ctx.ellipse(0, 0, p.r * 0.55, p.r * 0.95, 0, 0, Math.PI * 2);
      var g = ctx.createRadialGradient(-p.r * 0.15, -p.r * 0.3, 1, 0, 0, p.r);
      g.addColorStop(0, "rgba(255,255,255,0.95)");
      g.addColorStop(0.35, "rgba(125,211,252,0.9)");
      g.addColorStop(1, "rgba(14,116,144,0.55)");
      ctx.fillStyle = g;
      ctx.fill();
    } else if (sprite && sprite.complete && sprite.naturalWidth) {
      var size = p.r * 2.2;
      ctx.drawImage(sprite, -size / 2, -size / 2, size, size);
    } else {
      ctx.beginPath();
      ctx.ellipse(0, 0, p.r * 1.1, p.r * 0.7, 0, 0, Math.PI * 2);
      ctx.fillStyle = "#22c55e";
      ctx.fill();
    }
    ctx.restore();
  }

  function draw() {
    ctx.clearRect(0, 0, w, h);
    var img = imgs[frame];
    if (img.complete && img.naturalWidth) {
      var s = Math.max(w / img.naturalWidth, h / img.naturalHeight);
      var dw = img.naturalWidth * s, dh = img.naturalHeight * s;
      ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
    }
    for (var i = 0; i < parts.length; i++) drawPart(parts[i]);
  }

  function step(now) {
    requestAnimationFrame(step);
    var dt = Math.min(0.033, (now - last) / 1000);
    last = now;
    if (!visible) return;
    simulate(dt);
    draw();
  }

  resize();
  if (window.ResizeObserver) new ResizeObserver(resize).observe(root);
  else window.addEventListener("resize", resize);
  if (window.IntersectionObserver) {
    new IntersectionObserver(function (entries) { visible = entries[0].isIntersecting; }).observe(root);
  }
  canvas.addEventListener("pointerdown", trigger);
  root.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); trigger(); }
  });
  if (cfg.autoLoop && !still) setInterval(function () { if (visible) trigger(); }, cfg.intervalMs);
  requestAnimationFrame(step);
})`;

function widgetMarkup(id: string, embedded: Embedded, scene: InteractiveExportScene, options: InteractiveExportOptions) {
  const config = {
    a: embedded.a,
    b: embedded.b,
    sprite: scene.prop === "cucumber" ? embedded.sprite : "",
    prop: scene.prop,
    impact: scene.impact,
    holdMs: scene.holdMs,
    intervalMs: scene.intervalMs,
    autoLoop: options.autoLoop,
  };
  const cta = options.ctaLabel.trim()
    ? `<a class="xii-cta" href="${escapeHtml(options.ctaHref.trim() || "#")}">${escapeHtml(options.ctaLabel.trim())}</a>`
    : "";
  const headline = options.headline.trim() ? `<h2 class="xii-headline">${escapeHtml(options.headline.trim())}</h2>` : "";
  const hint = options.hint.trim() ? `<span class="xii-hint">${escapeHtml(options.hint.trim())}</span>` : "";
  return `<div class="xii-widget" id="${id}" tabindex="0" role="img" aria-label="${escapeHtml(options.headline || options.title)}" title="${escapeHtml(options.title)}" style="aspect-ratio:${embedded.width} / ${embedded.height};width:min(100%, 720px, calc(80vh * ${embedded.width} / ${embedded.height}))">
  <canvas></canvas>
  <div class="xii-overlay">${headline}${cta}</div>
  ${hint}
</div>
<style>
.xii-widget{position:relative;margin:0 auto;border-radius:18px;overflow:hidden;background:#0f172a;cursor:pointer;touch-action:manipulation;outline:none;font-family:Inter,system-ui,-apple-system,"PingFang SC",sans-serif}
.xii-widget:focus-visible{box-shadow:0 0 0 3px #3b82f6}
.xii-widget canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.xii-overlay{position:absolute;left:0;right:0;bottom:0;padding:28px 24px 22px;display:flex;align-items:flex-end;justify-content:space-between;gap:12px;background:linear-gradient(to top,rgba(15,23,42,.72),rgba(15,23,42,0));pointer-events:none}
.xii-overlay:empty{display:none}
.xii-headline{margin:0;color:#fff;font-size:clamp(20px,4vw,32px);font-weight:700;letter-spacing:-.01em}
.xii-cta{pointer-events:auto;flex:0 0 auto;padding:11px 18px;border-radius:999px;background:#fff;color:#0f172a;font-weight:600;font-size:14px;text-decoration:none}
.xii-hint{position:absolute;top:14px;left:14px;padding:6px 10px;border-radius:999px;background:rgba(15,23,42,.55);color:#fff;font-size:12px;font-weight:600;pointer-events:none}
</style>
<script>${RUNTIME}(document.getElementById("${id}"), ${safeJson(config)});</script>`;
}

/** Self-contained snippet (markup + style + script, images inlined) to paste into any web page. */
export async function buildInteractiveEmbed(scene: InteractiveExportScene, options: InteractiveExportOptions) {
  const embedded = await embedAssets(scene);
  const id = `xii-${Math.random().toString(36).slice(2, 8)}`;
  return widgetMarkup(id, embedded, scene, options);
}

/** Full standalone HTML page wrapping the same widget. */
export async function buildInteractiveHtml(scene: InteractiveExportScene, options: InteractiveExportOptions) {
  const widget = await buildInteractiveEmbed(scene, options);
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${escapeHtml(options.title)}</title>
<style>html,body{margin:0;background:#f8fafc}body{min-height:100vh;display:grid;place-items:center;padding:24px;box-sizing:border-box}</style>
</head>
<body>
${widget}
</body>
</html>
`;
}
