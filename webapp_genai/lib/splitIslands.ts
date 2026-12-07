import type { Island } from "@/data/edits";
import { uid } from "./uid";

const colors = ["#e15b4c", "#3d7ee8", "#2f9d62", "#e0a23a", "#8b6ad6"];

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not read the edited photo"));
    image.src = src;
  });
}

function solidify(changed: Uint8Array, width: number, height: number) {
  // Light cleanup only — heavy dilate used to glue scarf+bag into one island.
  const step = 3;
  const smallWidth = Math.ceil(width / step);
  const smallHeight = Math.ceil(height / step);
  const small = new Uint8Array(smallWidth * smallHeight);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (changed[y * width + x]) small[Math.floor(y / step) * smallWidth + Math.floor(x / step)] = 1;
    }
  }
  const grown = dilate(small, smallWidth, smallHeight, 1);
  fillHoles(grown, smallWidth, smallHeight);
  const shrunk = erode(grown, smallWidth, smallHeight, 1);
  changed.fill(0);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (shrunk[Math.floor(y / step) * smallWidth + Math.floor(x / step)]) changed[y * width + x] = 1;
    }
  }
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

function erode(mask: Uint8Array, width: number, height: number, radius: number) {
  const next = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let on = 1;
      for (let dy = -radius; dy <= radius && on; dy += 1) {
        for (let dx = -radius; dx <= radius; dx += 1) {
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height || !mask[ny * width + nx]) {
            on = 0;
            break;
          }
        }
      }
      next[y * width + x] = on;
    }
  }
  return next;
}

function fillHoles(mask: Uint8Array, width: number, height: number) {
  const seen = new Uint8Array(mask.length);
  const stack: number[] = [];
  const push = (index: number) => {
    if (index < 0 || index >= mask.length || mask[index] || seen[index]) return;
    seen[index] = 1;
    stack.push(index);
  };
  for (let x = 0; x < width; x += 1) {
    push(x);
    push((height - 1) * width + x);
  }
  for (let y = 0; y < height; y += 1) {
    push(y * width);
    push(y * width + width - 1);
  }
  while (stack.length) {
    const point = stack.pop() as number;
    const x = point % width;
    if (x > 0) push(point - 1);
    if (x < width - 1) push(point + 1);
    push(point - width);
    push(point + width);
  }
  for (let index = 0; index < mask.length; index += 1) {
    if (!mask[index] && !seen[index]) mask[index] = 1;
  }
}

function maskUrl(labels: Int32Array, id: number, width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  const image = ctx.createImageData(width, height);
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] === id) image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  return canvas.toDataURL("image/png");
}

/**
 * Split a large change blob by color on the edited photo so scarf ≠ bag
 * when they touch but look different.
 */
function splitBlobByColor(
  labels: Int32Array,
  blobId: number,
  after: Uint8ClampedArray,
  width: number,
  height: number,
  minArea: number
) {
  const indexes: number[] = [];
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] === blobId) indexes.push(i);
  }
  if (indexes.length < minArea * 2) return null;

  // Two seeds: darkest and most saturated-looking pixels (often scarf vs bag).
  let seedA = indexes[0];
  let seedB = indexes[0];
  let bestDark = 1e9;
  let bestSat = -1;
  for (const i of indexes) {
    const o = i * 4;
    const r = after[o];
    const g = after[o + 1];
    const b = after[o + 2];
    const lum = r * 0.3 + g * 0.59 + b * 0.11;
    const sat = Math.max(r, g, b) - Math.min(r, g, b);
    if (lum < bestDark) {
      bestDark = lum;
      seedA = i;
    }
    if (sat > bestSat) {
      bestSat = sat;
      seedB = i;
    }
  }
  if (seedA === seedB) {
    // Fall back to farthest pixels in the blob.
    let best = -1;
    const ax = seedA % width;
    const ay = Math.floor(seedA / width);
    for (const i of indexes) {
      const dx = (i % width) - ax;
      const dy = Math.floor(i / width) - ay;
      const d = dx * dx + dy * dy;
      if (d > best) {
        best = d;
        seedB = i;
      }
    }
  }

  const colorOf = (i: number) => {
    const o = i * 4;
    return [after[o], after[o + 1], after[o + 2]] as const;
  };
  const near = (a: readonly number[], b: readonly number[], limit: number) =>
    Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]) <= limit;

  const group = new Int32Array(labels.length);
  const flood = (seed: number, tag: number, limit: number) => {
    const target = colorOf(seed);
    const stack = [seed];
    let area = 0;
    while (stack.length) {
      const point = stack.pop() as number;
      if (labels[point] !== blobId || group[point]) continue;
      if (!near(colorOf(point), target, limit)) continue;
      group[point] = tag;
      area += 1;
      const x = point % width;
      if (x > 0) stack.push(point - 1);
      if (x < width - 1) stack.push(point + 1);
      if (point >= width) stack.push(point - width);
      if (point + width < labels.length) stack.push(point + width);
    }
    return area;
  };

  let areaA = flood(seedA, 1, 72);
  let areaB = flood(seedB, 2, 72);
  // Assign leftovers to nearest seed color.
  const ca = colorOf(seedA);
  const cb = colorOf(seedB);
  for (const i of indexes) {
    if (group[i]) continue;
    const c = colorOf(i);
    const da = Math.abs(c[0] - ca[0]) + Math.abs(c[1] - ca[1]) + Math.abs(c[2] - ca[2]);
    const db = Math.abs(c[0] - cb[0]) + Math.abs(c[1] - cb[1]) + Math.abs(c[2] - cb[2]);
    group[i] = da <= db ? 1 : 2;
    if (da <= db) areaA += 1;
    else areaB += 1;
  }

  if (areaA < minArea || areaB < minArea) return null;
  // Require a real split (neither side owns almost everything).
  const ratio = Math.min(areaA, areaB) / Math.max(areaA, areaB);
  if (ratio < 0.12) return null;

  return [
    { mask: group, id: 1, area: areaA },
    { mask: group, id: 2, area: areaB },
  ];
}

function islandLabel(prompt: string | undefined, index: number, total: number) {
  const clean = (prompt || "").trim();
  if (!clean) return `Island ${index + 1}`;
  if (total === 1) {
    const short = clean.replace(/^(please\s+)?(add|put|place|insert|make|create)\s+/i, "").slice(0, 28);
    return short || `Island ${index + 1}`;
  }
  return `${clean.slice(0, 18)} ${index + 1}`;
}

export async function splitIslands(
  originalSrc: string,
  editedSrc: string,
  options?: { prompt?: string }
): Promise<{ edited: string; islands: Island[] }> {
  const [original, editedImage] = await Promise.all([loadImage(originalSrc), loadImage(editedSrc)]);
  const width = original.naturalWidth;
  const height = original.naturalHeight;
  const beforeCanvas = document.createElement("canvas");
  beforeCanvas.width = width;
  beforeCanvas.height = height;
  const beforeCtx = beforeCanvas.getContext("2d");
  const afterCanvas = document.createElement("canvas");
  afterCanvas.width = width;
  afterCanvas.height = height;
  const afterCtx = afterCanvas.getContext("2d");
  if (!beforeCtx || !afterCtx) throw new Error("Could not read the edited photo");
  beforeCtx.drawImage(original, 0, 0, width, height);
  afterCtx.drawImage(editedImage, 0, 0, width, height);
  const before = beforeCtx.getImageData(0, 0, width, height).data;
  const after = afterCtx.getImageData(0, 0, width, height).data;
  const changed = new Uint8Array(width * height);

  // Slightly higher threshold so global re-lighting noise does not become islands.
  for (let i = 0; i < changed.length; i++) {
    const offset = i * 4;
    const delta = Math.max(
      Math.abs(before[offset] - after[offset]),
      Math.abs(before[offset + 1] - after[offset + 1]),
      Math.abs(before[offset + 2] - after[offset + 2])
    );
    if (delta > 34) changed[i] = 1;
  }
  solidify(changed, width, height);

  const labels = new Int32Array(changed.length);
  {
    const stack: number[] = [];
    const raw = new Int32Array(changed.length);
    let rawNext = 0;
    const rawAreas: number[] = [];
    for (let start = 0; start < changed.length; start += 1) {
      if (!changed[start] || raw[start]) continue;
      rawNext += 1;
      let area = 0;
      raw[start] = rawNext;
      stack.push(start);
      while (stack.length) {
        const point = stack.pop() as number;
        area += 1;
        const x = point % width;
        const neighbors = [point - 1, point + 1, point - width, point + width];
        if (x === 0) neighbors[0] = -1;
        if (x === width - 1) neighbors[1] = -1;
        for (const neighbor of neighbors) {
          if (neighbor < 0 || neighbor >= changed.length || !changed[neighbor] || raw[neighbor]) continue;
          raw[neighbor] = rawNext;
          stack.push(neighbor);
        }
      }
      rawAreas[rawNext] = area;
    }
    const keptIds = rawAreas
      .map((area, id) => ({ id, area }))
      .filter((item) => item.area >= 280)
      .sort((a, b) => b.area - a.area)
      .slice(0, 8);
    const remap = new Map<number, number>();
    keptIds.forEach((item, index) => remap.set(item.id, index + 1));
    for (let i = 0; i < raw.length; i += 1) {
      const mapped = remap.get(raw[i]);
      if (mapped) labels[i] = mapped;
    }
  }

  type Piece = { labels: Int32Array; id: number; area: number };
  const pieces: Piece[] = [];
  const blobIds = new Set<number>();
  for (let i = 0; i < labels.length; i += 1) if (labels[i]) blobIds.add(labels[i]);

  for (const blobId of [...blobIds].sort((a, b) => a - b)) {
    let area = 0;
    for (let i = 0; i < labels.length; i += 1) if (labels[i] === blobId) area += 1;
    const split =
      area >= 1800 ? splitBlobByColor(labels, blobId, after, width, height, 220) : null;
    if (split) {
      for (const part of split) {
        pieces.push({ labels: part.mask, id: part.id, area: part.area });
      }
    } else {
      pieces.push({ labels, id: blobId, area });
    }
  }

  pieces.sort((a, b) => b.area - a.area);
  const kept = pieces.slice(0, 8);
  const aligned = afterCanvas.toDataURL("image/jpeg", 0.86);

  if (kept.length === 0) {
    // Prefer no fake full-frame island when the edit was too subtle / noisy.
    return { edited: aligned, islands: [] };
  }

  return {
    edited: aligned,
    islands: kept.map((item, index) => {
      const mask = maskUrl(item.labels, item.id, width, height);
      return {
        id: uid(),
        label: islandLabel(options?.prompt, index, kept.length),
        mask,
        fullMask: mask,
        color: colors[index % colors.length],
        area: item.area,
      };
    }),
  };
}

/** Pixel changes that sit outside the removed objects and the other segments. */
export async function diffOutside(originalSrc: string, editedSrc: string, covered: string[]) {
  const [original, editedImage] = await Promise.all([loadImage(originalSrc), loadImage(editedSrc)]);
  const width = original.naturalWidth;
  const height = original.naturalHeight;
  const beforeCanvas = document.createElement("canvas");
  beforeCanvas.width = width;
  beforeCanvas.height = height;
  const afterCanvas = document.createElement("canvas");
  afterCanvas.width = width;
  afterCanvas.height = height;
  const beforeCtx = beforeCanvas.getContext("2d");
  const afterCtx = afterCanvas.getContext("2d");
  if (!beforeCtx || !afterCtx) return [];
  beforeCtx.drawImage(original, 0, 0, width, height);
  afterCtx.drawImage(editedImage, 0, 0, width, height);
  const before = beforeCtx.getImageData(0, 0, width, height).data;
  const after = afterCtx.getImageData(0, 0, width, height).data;
  const changed = new Uint8Array(width * height);
  for (let i = 0; i < changed.length; i += 1) {
    const offset = i * 4;
    const delta = Math.max(
      Math.abs(before[offset] - after[offset]),
      Math.abs(before[offset + 1] - after[offset + 1]),
      Math.abs(before[offset + 2] - after[offset + 2])
    );
    if (delta > 28) changed[i] = 1;
  }
  for (const mask of covered) {
    const alpha = await maskAlpha(mask, width, height);
    for (let i = 0; i < changed.length; i += 1) {
      if (alpha[i]) changed[i] = 0;
    }
  }
  // Same cleanup as splitIslands so the new-object mask is a solid region.
  solidify(changed, width, height);

  const labels = new Int32Array(changed.length);
  const areas: number[] = [];
  let next = 0;
  const stack: number[] = [];
  for (let start = 0; start < changed.length; start += 1) {
    if (!changed[start] || labels[start]) continue;
    next += 1;
    let area = 0;
    labels[start] = next;
    stack.push(start);
    while (stack.length) {
      const point = stack.pop() as number;
      area += 1;
      const x = point % width;
      const neighbors = [point - 1, point + 1, point - width, point + width];
      if (x === 0) neighbors[0] = -1;
      if (x === width - 1) neighbors[1] = -1;
      for (const neighbor of neighbors) {
        if (neighbor < 0 || neighbor >= changed.length || !changed[neighbor] || labels[neighbor]) continue;
        labels[neighbor] = next;
        stack.push(neighbor);
      }
    }
    areas[next] = area;
  }

  return areas
    .map((area, id) => ({ id, area }))
    .filter((item) => item.area >= 24)
    .sort((a, b) => b.area - a.area)
    .slice(0, 8)
    .map((item, index) => ({
      id: uid(),
      label: `Outside ${index + 1}`,
      mask: maskUrl(labels, item.id, width, height),
      color: "#d7c15a",
      area: item.area,
    }));
}

async function maskAlpha(src: string, width: number, height: number) {
  const image = await loadImage(src);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const alpha = new Uint8Array(width * height);
  if (!ctx) return alpha;
  ctx.drawImage(image, 0, 0, width, height);
  const pixels = ctx.getImageData(0, 0, width, height).data;
  for (let i = 0; i < alpha.length; i += 1) alpha[i] = pixels[i * 4 + 3] > 24 ? 1 : 0;
  return alpha;
}
