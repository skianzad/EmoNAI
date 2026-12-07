import type { Island } from "@/data/edits";

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not read the mask"));
    image.src = src;
  });
}

async function readAlpha(src: string, width: number, height: number) {
  const image = await loadImage(src);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return new Uint8Array(width * height);
  ctx.drawImage(image, 0, 0, width, height);
  const pixels = ctx.getImageData(0, 0, width, height).data;
  const alpha = new Uint8Array(width * height);
  for (let i = 0; i < alpha.length; i += 1) alpha[i] = pixels[i * 4 + 3] > 40 ? 1 : 0;
  return alpha;
}

function dilate(mask: Uint8Array, width: number, height: number, radius: number) {
  const next = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let on = 0;
      for (let dy = -radius; dy <= radius && !on; dy += 1) {
        for (let dx = -radius; dx <= radius; dx += 1) {
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          if (mask[ny * width + nx]) {
            on = 1;
            break;
          }
        }
      }
      next[y * width + x] = on;
    }
  }
  return next;
}

function centroid(mask: Uint8Array, width: number) {
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i]) continue;
    sx += i % width;
    sy += Math.floor(i / width);
    n += 1;
  }
  if (!n) return null;
  return { x: sx / n, y: sy / n, area: n };
}

/** Prefer a real object-sized island — skip huge whole-frame washes (phone AiEdit). */
export function pickBiggestIsland(islands: Island[]) {
  if (!islands.length) return null;
  const ranked = [...islands].sort((a, b) => (b.area || 0) - (a.area || 0));
  if (ranked.length >= 2 && (ranked[0].area || 0) > (ranked[1].area || 0) * 2.2) {
    return ranked[1];
  }
  return ranked[0];
}

/**
 * For “add scarf” under a bag prompt: pick the change island that sits on/near
 * the parent handbag mask — not a random railing wash elsewhere in the frame.
 */
export async function pickAddIsland(islands: Island[], anchors: Island[]) {
  if (!islands.length) return null;
  if (!anchors.length) return pickBiggestIsland(islands);

  const probe = await loadImage(islands[0].mask);
  const width = probe.naturalWidth;
  const height = probe.naturalHeight;
  if (!width || !height) return pickBiggestIsland(islands);

  let anchor = new Uint8Array(width * height);
  for (const item of anchors) {
    const alpha = await readAlpha(item.mask, width, height);
    for (let i = 0; i < anchor.length; i += 1) if (alpha[i]) anchor[i] = 1;
  }
  // Grow the bag so a scarf on the handles still counts as “on the bag”.
  anchor = dilate(anchor, width, height, 28);
  const anchorCenter = centroid(anchor, width);

  type Scored = { island: Island; overlap: number; near: number; area: number };
  const scored: Scored[] = [];
  for (const island of islands) {
    const alpha = await readAlpha(island.mask, width, height);
    let overlap = 0;
    for (let i = 0; i < alpha.length; i += 1) if (alpha[i] && anchor[i]) overlap += 1;
    const center = centroid(alpha, width);
    const near =
      center && anchorCenter
        ? Math.hypot(center.x - anchorCenter.x, center.y - anchorCenter.y)
        : Number.POSITIVE_INFINITY;
    scored.push({ island, overlap, near, area: island.area || overlap });
  }

  const onAnchor = scored
    .filter((item) => item.overlap >= Math.max(40, item.area * 0.04))
    .sort((a, b) => b.overlap - a.overlap || b.area - a.area);
  if (onAnchor.length) return onAnchor[0].island;

  // No pixel overlap — pick the change closest to the bag (scarf on handles).
  const nearby = [...scored].sort((a, b) => a.near - b.near || b.area - a.area);
  if (nearby[0] && Number.isFinite(nearby[0].near) && nearby[0].near < Math.max(width, height) * 0.22) {
    return nearby[0].island;
  }

  return pickBiggestIsland(islands);
}
