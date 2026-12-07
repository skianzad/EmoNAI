import type { Island } from "@/data/edits";
import { uid } from "@/lib/uid";

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not read the photo"));
    image.src = src;
  });
}

function readPixels(image: HTMLImageElement, width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(image, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height).data;
}

function maskFromBits(mask: Uint8Array, width: number, height: number, area: number): Island | null {
  if (area < 24) return null;
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = width;
  maskCanvas.height = height;
  const mctx = maskCanvas.getContext("2d");
  if (!mctx) return null;
  const out = mctx.createImageData(width, height);
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i]) continue;
    const o = i * 4;
    out.data[o] = 255;
    out.data[o + 1] = 255;
    out.data[o + 2] = 255;
    out.data[o + 3] = 255;
  }
  mctx.putImageData(out, 0, 0);
  const url = maskCanvas.toDataURL("image/png");
  return {
    id: uid(),
    label: "Recovered from generation",
    mask: url,
    fullMask: url,
    color: "#3d7ee8",
    area,
  };
}

const WAND_COLORS = ["#e15b4c", "#3d7ee8", "#2f9d62", "#e0a23a", "#8b6ad6", "#db2777"];

/**
 * Classic magic-wand: flood-fill similar pixels around the click on one image.
 */
export async function wandFloodIsland(options: {
  src: string;
  x: number;
  y: number;
  tolerance?: number;
  colorIndex?: number;
  label?: string;
}): Promise<Island | null> {
  const { src, x, y, tolerance = 36, colorIndex = 0, label = "Wand selection" } = options;
  const image = await loadImage(src);
  const width = image.naturalWidth;
  const height = image.naturalHeight;
  if (!width || !height) return null;
  const data = readPixels(image, width, height);
  if (!data) return null;
  const sx = Math.max(0, Math.min(width - 1, Math.round(x)));
  const sy = Math.max(0, Math.min(height - 1, Math.round(y)));
  const island = growByColor(data, width, height, sx, sy, tolerance);
  if (!island) return null;
  return {
    ...island,
    label,
    color: WAND_COLORS[Math.abs(colorIndex) % WAND_COLORS.length],
  };
}

/**
 * Recover a region from the full generated (`alt`) image that is missing /
 * different on the working preview (`base`) via difference-growing around the click.
 * Returns null when no generation diff is found (caller can flood-fill instead).
 */
export async function wandRecoverFromAlt(options: {
  baseSrc: string;
  altSrc: string;
  x: number;
  y: number;
  tolerance?: number;
}): Promise<Island | null> {
  const { baseSrc, altSrc, x, y, tolerance = 28 } = options;
  const [base, alt] = await Promise.all([loadImage(baseSrc), loadImage(altSrc)]);
  const width = base.naturalWidth;
  const height = base.naturalHeight;
  if (!width || !height) return null;

  const baseData = readPixels(base, width, height);
  const altData = readPixels(alt, width, height);
  if (!baseData || !altData) return null;

  const sx = Math.max(0, Math.min(width - 1, Math.round(x)));
  const sy = Math.max(0, Math.min(height - 1, Math.round(y)));

  const diffIsland = growByDifference(baseData, altData, width, height, sx, sy, tolerance);
  if (!diffIsland) return null;
  return { ...diffIsland, label: "Recovered from generation", color: "#3d7ee8" };
}

function growByDifference(
  baseData: Uint8ClampedArray,
  altData: Uint8ClampedArray,
  width: number,
  height: number,
  sx: number,
  sy: number,
  tolerance: number
) {
  const visited = new Uint8Array(width * height);
  const mask = new Uint8Array(width * height);
  const stack = [sx, sy];
  let area = 0;
  const thresh = Math.max(12, Math.floor(tolerance * 0.7));

  // If the click itself is not a diff, search a small neighborhood for a seed.
  let startX = sx;
  let startY = sy;
  {
    const o = (sy * width + sx) * 4;
    const seedDiff =
      Math.abs(altData[o] - baseData[o]) +
      Math.abs(altData[o + 1] - baseData[o + 1]) +
      Math.abs(altData[o + 2] - baseData[o + 2]);
    if (seedDiff < thresh) {
      let found = false;
      for (let r = 1; r <= 12 && !found; r += 1) {
        for (let dy = -r; dy <= r && !found; dy += 1) {
          for (let dx = -r; dx <= r; dx += 1) {
            const nx = sx + dx;
            const ny = sy + dy;
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
            const no = (ny * width + nx) * 4;
            const d =
              Math.abs(altData[no] - baseData[no]) +
              Math.abs(altData[no + 1] - baseData[no + 1]) +
              Math.abs(altData[no + 2] - baseData[no + 2]);
            if (d >= thresh) {
              startX = nx;
              startY = ny;
              found = true;
              break;
            }
          }
        }
      }
      if (!found) return null;
    }
  }

  stack.length = 0;
  stack.push(startX, startY);

  while (stack.length) {
    const cy = stack.pop() as number;
    const cx = stack.pop() as number;
    if (cx < 0 || cy < 0 || cx >= width || cy >= height) continue;
    const i = cy * width + cx;
    if (visited[i]) continue;
    visited[i] = 1;
    const o = i * 4;
    const dr = Math.abs(altData[o] - baseData[o]);
    const dg = Math.abs(altData[o + 1] - baseData[o + 1]);
    const db = Math.abs(altData[o + 2] - baseData[o + 2]);
    if (dr + dg + db < thresh) continue;
    mask[i] = 1;
    area += 1;
    stack.push(cx + 1, cy, cx - 1, cy, cx, cy + 1, cx, cy - 1);
  }

  return maskFromBits(mask, width, height, area);
}

function growByColor(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  sx: number,
  sy: number,
  tolerance: number
) {
  const seed = (sy * width + sx) * 4;
  const sr = data[seed];
  const sg = data[seed + 1];
  const sb = data[seed + 2];
  const visited = new Uint8Array(width * height);
  const mask = new Uint8Array(width * height);
  const stack = [sx, sy];
  let area = 0;
  const limit = tolerance * 3;

  while (stack.length) {
    const cy = stack.pop() as number;
    const cx = stack.pop() as number;
    if (cx < 0 || cy < 0 || cx >= width || cy >= height) continue;
    const i = cy * width + cx;
    if (visited[i]) continue;
    visited[i] = 1;
    const o = i * 4;
    const dr = Math.abs(data[o] - sr);
    const dg = Math.abs(data[o + 1] - sg);
    const db = Math.abs(data[o + 2] - sb);
    if (dr + dg + db > limit) continue;
    mask[i] = 1;
    area += 1;
    stack.push(cx + 1, cy, cx - 1, cy, cx, cy + 1, cx, cy - 1);
  }

  return maskFromBits(mask, width, height, area);
}

/** Paint `altSrc` through `maskSrc` onto `layerSrc` so recovered wand regions show. */
export async function stampAltThroughMask(layerSrc: string, altSrc: string, maskSrc: string) {
  const [base, alt, mask] = await Promise.all([loadImage(layerSrc), loadImage(altSrc), loadImage(maskSrc)]);
  const width = base.naturalWidth;
  const height = base.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return layerSrc;
  ctx.drawImage(base, 0, 0, width, height);

  const cut = document.createElement("canvas");
  cut.width = width;
  cut.height = height;
  const cutCtx = cut.getContext("2d");
  if (!cutCtx) return layerSrc;
  cutCtx.drawImage(alt, 0, 0, width, height);
  cutCtx.globalCompositeOperation = "destination-in";
  cutCtx.drawImage(mask, 0, 0, width, height);
  ctx.drawImage(cut, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.92);
}

/** Full generated frame kept as the layer image; islands clip what shows on top. */
export async function layerImageFromAlt(altSrc: string) {
  const alt = await loadImage(altSrc);
  const canvas = document.createElement("canvas");
  canvas.width = alt.naturalWidth;
  canvas.height = alt.naturalHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) return altSrc;
  ctx.drawImage(alt, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.92);
}
