"use client";

import Link from "next/link";
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { handbag, type Island } from "@/data/edits";
import { editorChoices, type EditorId } from "@/data/editors";
import {
  branchEndingAt,
  insertAfterBranch,
  moveVersion,
  shownLayers,
  type DropPlace,
  type Layer,
} from "@/data/versions";
import { callEditor } from "@/lib/callEditor";
import { renderComposite } from "@/lib/composite";
import { cutIslands } from "@/lib/cut";
import { eraseIslands, restoreIslands } from "@/lib/erase";
import { useLang } from "@/lib/i18n";
import { keepInsideLasso } from "@/lib/lasso";
import { fitEdited } from "@/lib/localEdit";
import { pickAddIsland } from "@/lib/pickAddIsland";
import { fitImage, readDataUrl } from "@/lib/shrink";
import { splitIslands } from "@/lib/splitIslands";
import { uid } from "@/lib/uid";
import { TOOL_LABELS, type WorkLayer, type WorkTool } from "./types";
import "./xiaoyi-work.css";

/** Same add detection as phone AiEditApp — drives the additive island path. */
function isAddPrompt(prompt: string) {
  return /\b(add|insert|place|put|include|bring in)\b/i.test(prompt);
}

function nameFromPrompt(prompt: string, fallback: string) {
  const lower = prompt.toLowerCase();
  const names = [
    "scarf",
    "handbag",
    "bag",
    "curtain",
    "sofa",
    "couch",
    "chair",
    "lamp",
    "rug",
    "plant",
    "table",
    "cushion",
    "pillow",
    "hat",
    "glasses",
    "necklace",
  ];
  for (const name of names) {
    if (lower.includes(name)) return name[0].toUpperCase() + name.slice(1);
  }
  const stripped = prompt.replace(/^(please\s+)?(add|insert|place|put|include|bring in)\s+(a|an|the)\s+/i, "").trim();
  return stripped.slice(0, 28) || fallback;
}

type EditorChoice = { id: EditorId; name: string; ready?: boolean };
type DragRef = { rowId: string; kind: "prompt" | "mask"; id: string };
type Point = { x: number; y: number };
type ChatLine = { id: string; role: "user" | "assistant"; text: string };
type Snapshot = {
  original: string;
  layers: WorkLayer[];
  enabled: Record<string, boolean>;
  selectedIds: string[];
  activeId: string;
  altImage: string | null;
};

function UndoIcon() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M9 14 4 9l5-5" />
      <path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11" />
    </svg>
  );
}

function RedoIcon() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M15 14 20 9l-5-5" />
      <path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13" />
    </svg>
  );
}

function SelectIcon() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden>
      <rect
        x="4.5"
        y="5.5"
        width="15"
        height="13"
        rx="1.5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeDasharray="3 2.2"
      />
    </svg>
  );
}

function LassoIcon() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden>
      <path
        d="M9 15.2c-2.4-1.2-3.2-4.6-1.4-7 1.8-2.4 5.4-3 8-1.2 2.4 1.6 3 4.8 1.4 7.2-1.2 1.8-3.4 2.4-5.2 1.6"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      <path
        d="M12 16.2c.6 1.6.4 3.2-.6 4.6"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
      />
    </svg>
  );
}

function EraserIcon() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden>
      <path
        d="M16.8 4.6 7.4 14l2.6 2.6 9.4-9.4a1.8 1.8 0 0 0 0-2.6l-0.2-0.2a1.8 1.8 0 0 0-2.4 0Z"
        fill="currentColor"
        opacity="0.22"
      />
      <path
        d="M16.8 4.6 4.9 16.5a2 2 0 0 0 0 2.8l1.8 1.8h6.2l8.3-8.3a1.8 1.8 0 0 0 0-2.6l-1.8-1.8a1.8 1.8 0 0 0-2.6 0Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path d="M4 21h16" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
      <path d="M9.8 16.8 13.2 13.4" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
    </svg>
  );
}

function WandIcon() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" aria-hidden>
      <path d="M5 19 15.5 8.5" />
      <path d="M13.8 6.8 17.2 10.2" />
      <path d="M15.2 4.2v2.2M18.8 7.8h2.2M16.6 6.2l1.5-1.5" />
    </svg>
  );
}

const TOOL_ICONS: Record<WorkTool, ReactNode> = {
  select: <SelectIcon />,
  brush: <span aria-hidden>✎</span>,
  lasso: <LassoIcon />,
  scissors: <span aria-hidden>✂</span>,
  eraser: <EraserIcon />,
  wand: <WandIcon />,
};

const SWATCHES = [
  "#2563eb",
  "#38bdf8",
  "#14b8a6",
  "#22c55e",
  "#eab308",
  "#f97316",
  "#ef4444",
  "#db2777",
  "#f472b6",
  "#7c3aed",
  "#78350f",
  "#9ca3af",
  "#111827",
  "#ffffff",
];

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not read the photo"));
    image.src = src;
  });
}

function toPaintLayers(layers: WorkLayer[]): (Layer & { fullFrame?: boolean })[] {
  return layers
    .filter((layer) => layer.kind === "prompt" && layer.image)
    .map((layer) => ({
      id: layer.id,
      parentId: layer.parentId,
      prompt: layer.prompt,
      visible: layer.visible,
      edited: layer.image as string,
      islands: layer.islands,
      fullFrame: layer.fullFrame,
    }));
}

function seedLayers(): WorkLayer[] {
  return handbag.layers.map((layer) => ({
    id: layer.id,
    parentId: null,
    kind: "prompt" as const,
    name: layer.prompt.slice(0, 28) || "Prompt",
    prompt: layer.prompt,
    visible: true,
    image: handbag.edited,
    islands: layer.islands,
    opacity: 100,
  }));
}

function treeRows(layers: WorkLayer[]) {
  const rows: { layer: WorkLayer; depth: number; mask?: Island }[] = [];
  const prompts = layers.filter((layer) => layer.kind === "prompt" || layer.kind === "draw");

  function walk(layer: WorkLayer, depth: number) {
    rows.push({ layer, depth });
    for (const island of layer.islands) {
      rows.push({
        layer: {
          id: `mask:${island.id}`,
          parentId: layer.id,
          kind: "mask",
          name: island.label,
          prompt: "",
          visible: true,
          image: island.mask,
          islands: [island],
          opacity: 100,
        },
        depth: depth + 1,
        mask: island,
      });
    }
    for (const child of prompts.filter((item) => item.parentId === layer.id)) {
      walk(child, depth + 1);
    }
  }

  for (const root of prompts.filter((layer) => layer.parentId === null)) {
    walk(root, 0);
  }
  return rows;
}

function addGuidedPrompt(text: string, keepNames: string[]) {
  const scarfOnBag = /\bscarf\b/i.test(text) && /\b(bag|handbag|purse)\b/i.test(keepNames.join(" ") + " " + text);
  return [
    "This is the exact same photograph — keep the identical camera, framing, crop, perspective, and aspect ratio.",
    "Do not zoom, pan, reframe, or change the viewpoint. Lighting and shadows stay the same.",
    keepNames.length ? `Keep these existing objects unchanged: ${keepNames.join(", ")}.` : "",
    scarfOnBag || /\bscarf\b/i.test(text)
      ? "Only apply this edit: add a scarf tied onto the handbag that is already on the table — drape it on the bag handles, not floating in the air."
      : `Only apply this edit: ${text}`,
    "Change only the new section needed for that edit; leave every other pixel looking like the original photo.",
    "Return the edited photograph at the same size and framing.",
  ]
    .filter(Boolean)
    .join(" ");
}

type AppProps = {
  onBack?: () => void;
  /** Prefer brush when launched as Sketch-to-Image skill. */
  initialTool?: WorkTool;
  /** Brush / Draw→image only when the skill actually uses GenAI sketch editing. */
  sketchEnabled?: boolean;
  title?: { en: string; zh: string };
};

type CanvasView = { scale: number; x: number; y: number };
const FITTED_VIEW: CanvasView = { scale: 1, x: 0, y: 0 };
const ZOOM_MIN = 0.5;
const ZOOM_MAX = 8;

export function XiaoyiWorkApp({ onBack, initialTool = "select", sketchEnabled = false, title }: AppProps) {
  const { t, lang } = useLang();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const packRef = useRef<{ width: number; height: number; preview: string } | null>(null);
  /** Cached base bitmap + island tints — phone Photo.tsx style sync redraw (no async white flash). */
  const previewImageRef = useRef<HTMLImageElement | null>(null);
  const tintCanvasesRef = useRef<{ id: string; canvas: HTMLCanvasElement; selected: boolean }[]>([]);
  const strokeRef = useRef<Point[]>([]);
  const boxRef = useRef<{ x: number; y: number; x2: number; y2: number } | null>(null);
  const drawingRef = useRef(false);
  const sketchRef = useRef<HTMLCanvasElement | null>(null);
  const toolRef = useRef<WorkTool>(initialTool);
  const brushSizeRef = useRef(18);
  const viewRef = useRef<CanvasView>(FITTED_VIEW);
  const [view, setView] = useState<CanvasView>(FITTED_VIEW);

  const [original, setOriginal] = useState<string>(handbag.original);
  const [layers, setLayers] = useState<WorkLayer[]>(seedLayers);
  const [enabled, setEnabled] = useState<Record<string, boolean>>(() => {
    const flags: Record<string, boolean> = {};
    for (const layer of handbag.layers) {
      for (const island of layer.islands) flags[island.id] = true;
    }
    return flags;
  });
  const [activeId, setActiveId] = useState(handbag.layers[0].id);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [tool, setTool] = useState<WorkTool>(initialTool);
  const [brushSize, setBrushSize] = useState(18);
  /** Default blue like phone accent — white strokes looked like a white background fill. */
  const [color, setColor] = useState("#2563eb");
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [editors, setEditors] = useState<EditorChoice[]>(
    editorChoices.map((editor) => ({ ...editor, ready: false }))
  );
  const [editorId, setEditorId] = useState<EditorId>("seedream_5_pro");
  /** Second / uncropped generation used by magic wand recovery. */
  const [altImage, setAltImage] = useState<string | null>(handbag.edited);
  const [preview, setPreview] = useState<string | null>(null);
  const [chat, setChat] = useState<ChatLine[]>([
    {
      id: "welcome",
      role: "assistant",
      text: sketchEnabled
        ? lang === "zh"
          ? "用画笔勾勒想法，再点「草图生成」。图层是提示与遮罩；橡皮擦除，还原刷回。"
          : "Brush a sketch, then Draw → image. Layers are prompts and masks; eraser removes mask, restore paints it back."
        : lang === "zh"
          ? "在右侧写提示做 GenAI 编辑。用套索、剪刀、橡皮与还原处理遮罩层。"
          : "Write a prompt on the right for GenAI edits. Use lasso, scissors, eraser, and restore on mask layers.",
    },
  ]);
  const undoStack = useRef<Snapshot[]>([]);
  const redoStack = useRef<Snapshot[]>([]);
  const [history, setHistory] = useState({ undo: false, redo: false });
  const stateRef = useRef({
    original,
    layers,
    enabled,
    selectedIds,
    activeId,
    altImage: null as string | null,
  });

  const active = layers.find((layer) => layer.id === activeId) ?? null;
  const rows = useMemo(() => treeRows(layers), [layers]);
  const [drag, setDrag] = useState<DragRef | null>(null);
  const [dropOver, setDropOver] = useState<{ rowId: string; place: DropPlace } | null>(null);

  /** Phone Versions drag: prompts nest/reorder; masks move between prompts. */
  function handleDrop(from: DragRef, to: DragRef & { parentId: string | null }, place: DropPlace) {
    if (from.kind === "prompt") {
      // Dropping a prompt on a mask targets the mask's prompt.
      const overId = to.kind === "mask" ? to.parentId : to.id;
      if (!overId || overId === from.id) return;
      remember();
      setLayers((current) => moveVersion(current, from.id, overId, to.kind === "mask" ? "inside" : place));
      return;
    }

    const island = layers.flatMap((layer) => layer.islands).find((item) => item.id === from.id);
    if (!island) return;
    const targetLayerId = to.kind === "mask" ? to.parentId : to.id;
    if (!targetLayerId) return;
    remember();
    setLayers((current) => {
      const stripped = current.map((layer) => ({
        ...layer,
        islands: layer.islands.filter((item) => item.id !== island.id),
      }));
      return stripped.map((layer) => {
        if (layer.id !== targetLayerId) return layer;
        const islands = layer.islands.slice();
        if (to.kind === "mask") {
          const index = islands.findIndex((item) => item.id === to.id);
          const at = index < 0 ? islands.length : place === "before" ? index : index + 1;
          islands.splice(at, 0, island);
        } else {
          islands.push(island);
        }
        return { ...layer, islands };
      });
    });
    setActiveId(targetLayerId);
    setSelectedIds([island.id]);
  }
  const editorName = editors.find((item) => item.id === editorId)?.name ?? "Seedream";
  toolRef.current = tool;
  brushSizeRef.current = brushSize;
  stateRef.current = { original, layers, enabled, selectedIds, activeId, altImage };

  /** Synchronous canvas paint from cached bitmaps — matches phone Editor/Photo behavior. */
  function syncRedraw(opts?: {
    stroke?: Point[];
    ring?: Point | null;
    box?: { x: number; y: number; x2: number; y2: number } | null;
  }) {
    const canvas = canvasRef.current;
    const pack = packRef.current;
    const base = previewImageRef.current;
    if (!canvas || !pack || !base) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, pack.width, pack.height);
    ctx.drawImage(base, 0, 0);

    if (sketchRef.current) {
      ctx.drawImage(sketchRef.current, 0, 0);
    }

    const stroke = opts?.stroke;
    const ring = opts?.ring;
    const box = opts?.box ?? boxRef.current;
    const currentTool = toolRef.current;
    const size = brushSizeRef.current;

    // Soft fills go under the region tints so drag overlays don't wash out mask colors.
    if (box && currentTool === "select") {
      const left = Math.min(box.x, box.x2);
      const top = Math.min(box.y, box.y2);
      const bw = Math.abs(box.x2 - box.x);
      const bh = Math.abs(box.y2 - box.y);
      ctx.fillStyle = "rgba(61, 126, 232, 0.1)";
      ctx.fillRect(left, top, bw, bh);
    }

    if (stroke && stroke.length > 1 && currentTool === "lasso") {
      ctx.beginPath();
      ctx.moveTo(stroke[0].x, stroke[0].y);
      for (const point of stroke.slice(1)) ctx.lineTo(point.x, point.y);
      ctx.closePath();
      ctx.fillStyle = "rgba(61, 126, 232, 0.12)";
      ctx.fill();
    }

    // Phone Photo: tint only selected masks — drawn above fills so colors stay visible while dragging.
    for (const tint of tintCanvasesRef.current) {
      if (!tint.selected) continue;
      ctx.globalAlpha = 0.45;
      ctx.drawImage(tint.canvas, 0, 0);
    }
    ctx.globalAlpha = 1;

    // Tool outlines / brushes stay on top of everything.
    if (box && currentTool === "select") {
      const left = Math.min(box.x, box.x2);
      const top = Math.min(box.y, box.y2);
      const bw = Math.abs(box.x2 - box.x);
      const bh = Math.abs(box.y2 - box.y);
      ctx.strokeStyle = "#3d7ee8";
      ctx.lineWidth = 3;
      ctx.setLineDash([]);
      ctx.strokeRect(left, top, bw, bh);
    }

    if (stroke && stroke.length > 1) {
      if (currentTool === "lasso") {
        ctx.beginPath();
        ctx.moveTo(stroke[0].x, stroke[0].y);
        for (const point of stroke.slice(1)) ctx.lineTo(point.x, point.y);
        ctx.closePath();
        ctx.strokeStyle = "#3d7ee8";
        ctx.lineWidth = 3;
        ctx.stroke();
      } else if (currentTool === "scissors") {
        ctx.beginPath();
        ctx.moveTo(stroke[0].x, stroke[0].y);
        for (const point of stroke.slice(1)) ctx.lineTo(point.x, point.y);
        ctx.strokeStyle = "#af52de";
        ctx.lineWidth = 2;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      } else if (currentTool === "eraser") {
        ctx.beginPath();
        ctx.moveTo(stroke[0].x, stroke[0].y);
        for (const point of stroke.slice(1)) ctx.lineTo(point.x, point.y);
        ctx.strokeStyle = "rgba(236, 72, 153, 0.5)";
        ctx.lineWidth = Math.max(size, 2);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();
      } else if (currentTool === "wand") {
        ctx.beginPath();
        ctx.moveTo(stroke[0].x, stroke[0].y);
        for (const point of stroke.slice(1)) ctx.lineTo(point.x, point.y);
        ctx.strokeStyle = "rgba(61, 126, 232, 0.55)";
        ctx.lineWidth = Math.max(size, 2);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();
      }
    }

    if (ring && (currentTool === "eraser" || currentTool === "wand")) {
      const restore = currentTool === "wand";
      ctx.beginPath();
      ctx.arc(ring.x, ring.y, Math.max(size / 2, 1), 0, Math.PI * 2);
      ctx.fillStyle = restore ? "rgba(61, 126, 232, 0.18)" : "rgba(236, 72, 153, 0.16)";
      ctx.fill();
      ctx.strokeStyle = restore ? "#3d7ee8" : "#ec4899";
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.stroke();
    }

    ctx.restore();
  }

  function islandsHitInBox(box: { x: number; y: number; x2: number; y2: number }) {
    const left = Math.max(0, Math.min(box.x, box.x2));
    const right = Math.max(left, Math.max(box.x, box.x2));
    const top = Math.max(0, Math.min(box.y, box.y2));
    const bottom = Math.max(top, Math.max(box.y, box.y2));
    const hits: string[] = [];
    for (const tint of tintCanvasesRef.current) {
      const ctx = tint.canvas.getContext("2d");
      if (!ctx) continue;
      const w = Math.max(1, Math.floor(right - left));
      const h = Math.max(1, Math.floor(bottom - top));
      const sample = ctx.getImageData(Math.floor(left), Math.floor(top), w, h).data;
      for (let i = 3; i < sample.length; i += 16) {
        if (sample[i] > 40) {
          hits.push(tint.id);
          break;
        }
      }
    }
    return hits;
  }

  function shot(): Snapshot {
    const current = stateRef.current;
    return {
      original: current.original,
      layers: structuredClone(current.layers),
      enabled: { ...current.enabled },
      selectedIds: [...current.selectedIds],
      activeId: current.activeId,
      altImage: current.altImage,
    };
  }

  function markHistory() {
    setHistory({
      undo: undoStack.current.length > 0,
      redo: redoStack.current.length > 0,
    });
  }

  function remember() {
    undoStack.current.push(shot());
    if (undoStack.current.length > 40) undoStack.current.shift();
    redoStack.current = [];
    markHistory();
  }

  function restore(entry: Snapshot) {
    setOriginal(entry.original);
    setLayers(entry.layers);
    setEnabled(entry.enabled);
    setSelectedIds(entry.selectedIds);
    setActiveId(entry.activeId);
    setAltImage(entry.altImage);
    sketchRef.current = null;
  }

  function undo() {
    const entry = undoStack.current.pop();
    if (!entry) return;
    redoStack.current.push(shot());
    restore(entry);
    markHistory();
  }

  function redo() {
    const entry = redoStack.current.pop();
    if (!entry) return;
    undoStack.current.push(shot());
    restore(entry);
    markHistory();
  }

  function deleteSelectedIslands() {
    if (selectedIds.length === 0 || busy) return;
    const remove = new Set(selectedIds);
    remember();
    setLayers((current) =>
      current.map((layer) => {
        if (!layer.islands.some((island) => remove.has(island.id))) return layer;
        return {
          ...layer,
          islands: layer.islands.filter((island) => !remove.has(island.id)),
        };
      })
    );
    setSelectedIds([]);
    setStatus(t.removedRegions(remove.size));
  }

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const typing = event.target instanceof HTMLElement && event.target.closest("textarea, input");
      if (typing) return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z") {
        event.preventDefault();
        if (event.shiftKey) redo();
        else undo();
        return;
      }
      if ((event.key === "Delete" || event.key === "Backspace") && selectedIds.length > 0 && !busy) {
        event.preventDefault();
        deleteSelectedIslands();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  useEffect(() => {
    fetch("/api/editors")
      .then((response) => response.json())
      .then((list: EditorChoice[]) => {
        if (!Array.isArray(list)) return;
        setEditors(list);
        setEditorId((current) => {
          if (list.some((item) => item.id === current && item.ready)) return current;
          const preferred = list.find((item) => item.id === "seedream_5_pro" && item.ready);
          return (preferred ?? list.find((item) => item.ready))?.id as EditorId ?? current;
        });
      })
      .catch(() => setStatus(t.couldNotLoadEditors));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep cafe demo prompts in sync with phone Editor i18n.
  useEffect(() => {
    if (original !== handbag.original) return;
    const prompts: Record<string, string> = {
      cafe: t.demoPromptBag,
      "cafe-people": t.demoPromptPeople,
    };
    setLayers((current) =>
      current.map((layer) =>
        prompts[layer.id]
          ? { ...layer, prompt: prompts[layer.id], name: prompts[layer.id].slice(0, 28) }
          : layer
      )
    );
  }, [lang, t, original]);

  useEffect(() => {
    let cancelled = false;
    async function paint() {
      // Phone Editor: only roots + ancestors of the active prompt.
      const paintLayers = toPaintLayers(shownLayers(layers, activeId || layers[0]?.id || ""));
      let src = original;
      if (
        paintLayers.some(
          (layer) => layer.visible && (layer.fullFrame || layer.islands.length)
        )
      ) {
        src = await renderComposite(original, paintLayers, enabled, 0);
      }
      if (cancelled) return;
      setPreview(src);
      const canvas = canvasRef.current;
      if (!canvas) return;
      const image = await loadImage(src);
      if (cancelled) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      previewImageRef.current = image;
      packRef.current = { width: canvas.width, height: canvas.height, preview: src };

      const tints: { id: string; canvas: HTMLCanvasElement; selected: boolean }[] = [];
      if (active?.kind === "prompt") {
        for (const island of active.islands) {
          if (enabled[island.id] === false) continue;
          const mask = await loadImage(island.mask);
          if (cancelled) return;
          const tint = document.createElement("canvas");
          tint.width = canvas.width;
          tint.height = canvas.height;
          const tctx = tint.getContext("2d");
          if (!tctx) continue;
          tctx.drawImage(mask, 0, 0, canvas.width, canvas.height);
          tctx.globalCompositeOperation = "source-in";
          tctx.fillStyle = island.color || "#3d7ee8";
          tctx.fillRect(0, 0, canvas.width, canvas.height);
          tints.push({
            id: island.id,
            canvas: tint,
            selected: selectedIds.includes(island.id),
          });
        }
      }
      tintCanvasesRef.current = tints;
      syncRedraw();
    }
    void paint();
    return () => {
      cancelled = true;
    };
  }, [original, layers, enabled, active, activeId, selectedIds]);

  useEffect(() => {
    viewRef.current = FITTED_VIEW;
    setView(FITTED_VIEW);
  }, [original]);

  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const canvas = el;

    function clampView(next: CanvasView): CanvasView {
      const scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, next.scale));
      if (scale <= 1) return { scale, x: 0, y: 0 };
      const minX = canvas.offsetWidth * (1 - scale);
      const minY = canvas.offsetHeight * (1 - scale);
      return {
        scale,
        x: Math.min(0, Math.max(minX, next.x)),
        y: Math.min(0, Math.max(minY, next.y)),
      };
    }

    function applyZoom(clientX: number, clientY: number, nextScale: number) {
      const current = viewRef.current;
      const scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, nextScale));
      if (scale <= 1) {
        viewRef.current = { scale, x: 0, y: 0 };
        setView(viewRef.current);
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const ratio = scale / current.scale;
      const next = clampView({
        scale,
        x: current.x + (clientX - rect.left) * (1 - ratio),
        y: current.y + (clientY - rect.top) * (1 - ratio),
      });
      viewRef.current = next;
      setView(next);
    }

    function pan(dx: number, dy: number) {
      const current = viewRef.current;
      if (current.scale <= 1) return;
      const next = clampView({
        scale: current.scale,
        x: current.x - dx,
        y: current.y - dy,
      });
      viewRef.current = next;
      setView(next);
    }

    let pinchScale = 1;
    let gesturing = false;
    const fingers = new Map<number, { x: number; y: number }>();

    function onWheel(event: WheelEvent) {
      event.preventDefault();
      // Shift+wheel pans when zoomed; otherwise wheel zooms toward the cursor.
      if (event.shiftKey && viewRef.current.scale > 1) {
        pan(event.deltaX || event.deltaY, event.deltaY);
        return;
      }
      if (gesturing) return;
      const next = viewRef.current.scale * Math.exp(-event.deltaY * 0.01);
      applyZoom(event.clientX, event.clientY, next);
    }

    function onGestureStart(event: Event) {
      event.preventDefault();
      gesturing = true;
      pinchScale = viewRef.current.scale;
    }
    function onGestureChange(event: Event) {
      event.preventDefault();
      const gesture = event as Event & { scale: number; clientX: number; clientY: number };
      applyZoom(gesture.clientX, gesture.clientY, pinchScale * gesture.scale);
    }
    function onGestureEnd() {
      gesturing = false;
    }
    function onTouchStart(event: TouchEvent) {
      if (event.touches.length < 2) return;
      event.preventDefault();
      fingers.clear();
      for (const touch of Array.from(event.touches)) {
        fingers.set(touch.identifier, { x: touch.clientX, y: touch.clientY });
      }
    }
    function onTouchMove(event: TouchEvent) {
      if (event.touches.length < 2) return;
      event.preventDefault();
      const first = event.touches[0];
      const second = event.touches[1];
      const prevFirst = fingers.get(first.identifier);
      const prevSecond = fingers.get(second.identifier);
      if (prevFirst && prevSecond) {
        const dx = (first.clientX - prevFirst.x + (second.clientX - prevSecond.x)) / 2;
        const dy = (first.clientY - prevFirst.y + (second.clientY - prevSecond.y)) / 2;
        pan(-dx, -dy);
      }
      fingers.set(first.identifier, { x: first.clientX, y: first.clientY });
      fingers.set(second.identifier, { x: second.clientX, y: second.clientY });
    }
    function onTouchEnd() {
      fingers.clear();
    }

    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("gesturestart", onGestureStart);
    canvas.addEventListener("gesturechange", onGestureChange);
    canvas.addEventListener("gestureend", onGestureEnd);
    canvas.addEventListener("touchstart", onTouchStart, { passive: false });
    canvas.addEventListener("touchmove", onTouchMove, { passive: false });
    canvas.addEventListener("touchend", onTouchEnd);
    canvas.addEventListener("touchcancel", onTouchEnd);
    return () => {
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("gesturestart", onGestureStart);
      canvas.removeEventListener("gesturechange", onGestureChange);
      canvas.removeEventListener("gestureend", onGestureEnd);
      canvas.removeEventListener("touchstart", onTouchStart);
      canvas.removeEventListener("touchmove", onTouchMove);
      canvas.removeEventListener("touchend", onTouchEnd);
      canvas.removeEventListener("touchcancel", onTouchEnd);
    };
  }, []);

  function canvasPoint(event: { clientX: number; clientY: number }): Point | null {
    const canvas = canvasRef.current;
    const pack = packRef.current;
    if (!canvas || !pack) return null;
    // getBoundingClientRect includes the CSS zoom transform, same as phone Photo.tsx.
    const rect = canvas.getBoundingClientRect();
    const scale = Math.min(rect.width / pack.width, rect.height / pack.height);
    const drawnW = pack.width * scale;
    const drawnH = pack.height * scale;
    return {
      x: Math.floor((event.clientX - rect.left - (rect.width - drawnW) / 2) / scale),
      y: Math.floor((event.clientY - rect.top - (rect.height - drawnH) / 2) / scale),
    };
  }

  function zoomBy(factor: number) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const current = viewRef.current;
    const scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, current.scale * factor));
    if (scale <= 1) {
      viewRef.current = { scale, x: 0, y: 0 };
      setView(viewRef.current);
      return;
    }
    const ratio = scale / current.scale;
    const next = {
      scale,
      x: current.x + (cx - rect.left) * (1 - ratio),
      y: current.y + (cy - rect.top) * (1 - ratio),
    };
    if (scale > 1) {
      const minX = canvas.offsetWidth * (1 - scale);
      const minY = canvas.offsetHeight * (1 - scale);
      next.x = Math.min(0, Math.max(minX, next.x));
      next.y = Math.min(0, Math.max(minY, next.y));
    }
    viewRef.current = next;
    setView(next);
  }

  function resetZoom() {
    viewRef.current = FITTED_VIEW;
    setView(FITTED_VIEW);
  }

  function ensureSketch(width: number, height: number) {
    if (!sketchRef.current) {
      const sheet = document.createElement("canvas");
      sheet.width = width;
      sheet.height = height;
      // Transparent plate — never fill white (that caused the “white background” pen look).
      const ctx = sheet.getContext("2d");
      ctx?.clearRect(0, 0, width, height);
      sketchRef.current = sheet;
    } else if (sketchRef.current.width !== width || sketchRef.current.height !== height) {
      const next = document.createElement("canvas");
      next.width = width;
      next.height = height;
      const ctx = next.getContext("2d");
      ctx?.clearRect(0, 0, width, height);
      ctx?.drawImage(sketchRef.current, 0, 0);
      sketchRef.current = next;
    }
    return sketchRef.current;
  }

  async function onPointerDown(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (busy) return;
    const point = canvasPoint(event);
    const pack = packRef.current;
    if (!point || !pack) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    strokeRef.current = [point];
    boxRef.current = null;

    if (tool === "select") {
      // Drag a blue box (phone “box” mode). Tap also hit-tests a mask.
      drawingRef.current = true;
      boxRef.current = { x: point.x, y: point.y, x2: point.x, y2: point.y };
      syncRedraw({ box: boxRef.current });
      return;
    }

    drawingRef.current = true;

    if (tool === "brush") {
      const sketch = ensureSketch(pack.width, pack.height);
      const ctx = sketch.getContext("2d");
      if (!ctx) return;
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = brushSize;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.arc(point.x, point.y, brushSize / 2, 0, Math.PI * 2);
      ctx.fill();
      syncRedraw();
      return;
    }

    if (tool === "eraser" || tool === "wand") {
      syncRedraw({ stroke: strokeRef.current, ring: point });
    } else if (tool === "lasso" || tool === "scissors") {
      syncRedraw({ stroke: strokeRef.current });
    }
  }

  function onPointerMove(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return;
    const point = canvasPoint(event);
    const pack = packRef.current;
    if (!point || !pack) return;

    if (tool === "select" && boxRef.current) {
      boxRef.current = { ...boxRef.current, x2: point.x, y2: point.y };
      syncRedraw({ box: boxRef.current });
      return;
    }

    const prev = strokeRef.current[strokeRef.current.length - 1];
    strokeRef.current.push(point);

    if (tool === "brush") {
      const sketch = ensureSketch(pack.width, pack.height);
      const ctx = sketch.getContext("2d");
      if (!ctx || !prev) return;
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = color;
      ctx.lineWidth = brushSize;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(prev.x, prev.y);
      ctx.lineTo(point.x, point.y);
      ctx.stroke();
      syncRedraw();
      return;
    }

    if (tool === "lasso" || tool === "scissors" || tool === "eraser" || tool === "wand") {
      syncRedraw({
        stroke: strokeRef.current,
        ring: tool === "eraser" || tool === "wand" ? point : null,
      });
    }
  }

  async function onPointerUp(event?: ReactPointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    const points = strokeRef.current;
    strokeRef.current = [];

    if (tool === "select") {
      const box = boxRef.current;
      boxRef.current = null;
      syncRedraw();
      if (!box) return;
      const w = Math.abs(box.x2 - box.x);
      const h = Math.abs(box.y2 - box.y);
      // Tiny drag → tap select on a mask under the pointer.
      if (w < 4 && h < 4) {
        const point = event ? canvasPoint(event) : { x: box.x, y: box.y };
        if (!point || !active || active.kind !== "prompt") {
          setSelectedIds([]);
          return;
        }
        for (let i = tintCanvasesRef.current.length - 1; i >= 0; i -= 1) {
          const tint = tintCanvasesRef.current[i];
          const ctx = tint.canvas.getContext("2d");
          if (!ctx) continue;
          const alpha = ctx.getImageData(point.x, point.y, 1, 1).data[3];
          if (alpha > 40) {
            setSelectedIds([tint.id]);
            return;
          }
        }
        setSelectedIds([]);
        return;
      }
      setSelectedIds(islandsHitInBox(box));
      return;
    }

    syncRedraw();
    if (!active || active.kind !== "prompt" || points.length === 0) return;

    if (tool === "eraser") {
      remember();
      // Phone Editor uses eraserSize / 2 as the mask punch radius.
      const islands = await eraseIslands(active.islands, points, brushSize / 2, selectedIds);
      setLayers((current) =>
        current.map((layer) => (layer.id === active.id ? { ...layer, islands } : layer))
      );
      setStatus(lang === "zh" ? "已擦除遮罩。" : "Erased from mask.");
      return;
    }

    if (tool === "wand") {
      remember();
      const islands = await restoreIslands(active.islands, points, brushSize / 2, selectedIds);
      setLayers((current) =>
        current.map((layer) => (layer.id === active.id ? { ...layer, islands } : layer))
      );
      setStatus(lang === "zh" ? "已还原遮罩。" : "Restored mask.");
      return;
    }

    if (tool === "lasso") {
      const islands = await keepInsideLasso(active.islands, points, selectedIds);
      if (!islands) {
        setStatus(t.drawLasso);
        return;
      }
      remember();
      setLayers((current) =>
        current.map((layer) => (layer.id === active.id ? { ...layer, islands } : layer))
      );
      setSelectedIds([]);
      setStatus(t.keptLasso);
      return;
    }

    if (tool === "scissors") {
      const islands = await cutIslands(active.islands, points, selectedIds);
      if (!islands) {
        setStatus(t.drawCut);
        return;
      }
      remember();
      const before = active.islands.length;
      setEnabled((current) => {
        const next = { ...current };
        for (const island of islands) {
          if (!(island.id in next)) next[island.id] = true;
        }
        return next;
      });
      setLayers((current) =>
        current.map((layer) => (layer.id === active.id ? { ...layer, islands } : layer))
      );
      setSelectedIds([]);
      setStatus(t.cutInto(islands.length - before + 1));
    }
  }

  async function uploadPhoto(file: File) {
    try {
      const fitted = await fitImage(file);
      const url = await readDataUrl(fitted);
      remember();
      setOriginal(url);
      setLayers([]);
      setActiveId("");
      setSelectedIds([]);
      setAltImage(null);
      sketchRef.current = null;
      setStatus(fitted === file ? "" : t.compressed(Math.round(fitted.size / 1024)));
    } catch (error) {
      setStatus(error instanceof Error ? error.message : t.couldNotReadPhoto);
    }
  }

  async function uploadAlt(file: File) {
    try {
      const fitted = await fitImage(file);
      const url = await readDataUrl(fitted);
      setAltImage(url);
      setStatus(lang === "zh" ? "已加载第二张生成图（魔棒源）。" : "Alternate generation loaded for magic wand.");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : t.couldNotReadPhoto);
    }
  }

  function toggleIsland(islandId: string) {
    remember();
    setEnabled((current) => ({ ...current, [islandId]: current[islandId] === false }));
  }

  function toggleLayer(id: string) {
    remember();
    setLayers((current) =>
      current.map((layer) => (layer.id === id ? { ...layer, visible: !layer.visible } : layer))
    );
  }

  function addPromptLayer() {
    const text = prompt.trim();
    if (!text) return;
    remember();
    const id = uid();
    const layer: WorkLayer = {
      id,
      parentId: null,
      kind: "prompt",
      name: text.slice(0, 28),
      prompt: text,
      visible: true,
      image: null,
      islands: [],
      opacity: 100,
    };
    setLayers((current) => [...current, layer]);
    setActiveId(id);
    setChat((lines) => [...lines, { id: uid(), role: "user", text }]);
  }

  async function runPrompt() {
    const text = (prompt.trim() || active?.prompt || "").trim();
    if (!text) {
      setStatus(lang === "zh" ? "先写一个提示。" : "Write a prompt first.");
      return;
    }
    if (busy) return;
    setBusy(true);
    setStatus(t.running(editorName));
    setChat((lines) => [...lines, { id: uid(), role: "user", text }]);
    try {
      const adding = isAddPrompt(text);
      // Phone Editor followUp: nest under the active prompt; source = that branch only.
      const parent =
        active?.kind === "prompt"
          ? active
          : layers.find((layer) => layer.kind === "prompt" && layer.parentId === null) ?? null;
      const paintAll = toPaintLayers(layers);
      const branch = parent ? branchEndingAt(paintAll, parent.id) : [];
      const source =
        branch.length > 0 ? await renderComposite(original, branch, enabled, 0) : original;

      const keepNames = branch
        .flatMap((layer) => layer.islands.map((island) => island.label))
        .filter(Boolean);
      // Prefer real object words for the model (“handbag”) over “Handbag moved”.
      const keepObjects = [
        ...new Set(
          keepNames
            .map((label) => {
              const hit = ["handbag", "bag", "chair", "table", "people", "person"].find((word) =>
                label.toLowerCase().includes(word)
              );
              return hit ?? label;
            })
            .concat(adding && /\bscarf\b/i.test(text) ? ["handbag"] : [])
        ),
      ];
      const guided = adding ? addGuidedPrompt(text, keepObjects) : text;

      const raw = await callEditor(editorId, guided, source);
      const edited = await fitEdited(source, raw);
      const next = await splitIslands(source, edited, { prompt: text });

      let islands = next.islands;
      if (adding) {
        // Prefer the change that sits on the parent bag — not a railing wash.
        const anchors = parent?.islands ?? [];
        const chosen = await pickAddIsland(next.islands, anchors);
        if (!chosen) {
          throw new Error(lang === "zh" ? "没有找到新的改动。" : "Could not find the new edit.");
        }
        islands = [
          {
            ...chosen,
            label: nameFromPrompt(text, chosen.label),
            fullMask: chosen.fullMask ?? chosen.mask,
          },
        ];
      }

      remember();
      setAltImage(edited);
      const layerName = adding ? nameFromPrompt(text, text.slice(0, 28)) : text.slice(0, 28);
      const childId = uid();

      if (parent) {
        // Phone Editor: child under the open prompt — never wipe the bag-move layer.
        const child: WorkLayer = {
          id: childId,
          parentId: parent.id,
          kind: "prompt",
          name: layerName,
          prompt: text,
          visible: true,
          image: edited,
          islands,
          opacity: 100,
        };
        setLayers((current) => insertAfterBranch(current, parent.id, child));
        setActiveId(childId);
      } else {
        setLayers((current) => [
          ...current,
          {
            id: childId,
            parentId: null,
            kind: "prompt",
            name: layerName,
            prompt: text,
            visible: true,
            image: edited,
            islands,
            opacity: 100,
          },
        ]);
        setActiveId(childId);
      }

      setEnabled((current) => ({
        ...current,
        ...Object.fromEntries(islands.map((island) => [island.id, true])),
      }));
      setSelectedIds(islands.map((island) => island.id));
      setPrompt("");
      setStatus("");
      setChat((lines) => [
        ...lines,
        {
          id: uid(),
          role: "assistant",
          text:
            lang === "zh"
              ? adding
                ? `已在「${parent?.name ?? "提示"}」下添加「${layerName}」。`
                : `已生成 ${islands.length} 个遮罩层（子提示）。`
              : adding
                ? `Added “${layerName}” under “${parent?.name ?? "prompt"}”.`
                : `Generated ${islands.length} mask layer(s) as a subprompt.`,
        },
      ]);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : t.editFailed);
    } finally {
      setBusy(false);
    }
  }

  async function drawToImage() {
    const pack = packRef.current;
    const sketch = sketchRef.current;
    if (!pack || !sketch) {
      setStatus(lang === "zh" ? "先在画布上画草图。" : "Sketch on the canvas first.");
      return;
    }
    const idea =
      prompt.trim() ||
      (lang === "zh"
        ? "根据我的草图生成一张清晰的照片级图像，保留构图。"
        : "Turn my sketch into a clear photographic image, keeping the composition.");
    if (busy) return;
    setBusy(true);
    setStatus(t.running(editorName));
    setChat((lines) => [
      ...lines,
      { id: uid(), role: "user", text: lang === "zh" ? `画图 → 图像：${idea}` : `Draw → image: ${idea}` },
    ]);
    try {
      // Composite sketch over current preview for the model.
      const base = await loadImage(preview ?? original);
      const sheet = document.createElement("canvas");
      sheet.width = pack.width;
      sheet.height = pack.height;
      const ctx = sheet.getContext("2d");
      if (!ctx) throw new Error(t.editFailed);
      ctx.drawImage(base, 0, 0);
      ctx.drawImage(sketch, 0, 0);
      const sketchUrl = sheet.toDataURL("image/png");
      const image = await callEditor(editorId, idea, sketchUrl);
      const next = await splitIslands(preview ?? original, image, { prompt: idea });
      remember();
      setAltImage(image);
      const id = uid();
      setLayers((current) => [
        ...current,
        {
          id,
          parentId: activeId || null,
          kind: "prompt",
          name: lang === "zh" ? "草图生成" : "Draw → image",
          prompt: idea,
          visible: true,
          image: next.edited,
          islands: next.islands,
          opacity: 100,
        },
      ]);
      setEnabled((current) => ({
        ...current,
        ...Object.fromEntries(next.islands.map((island) => [island.id, true])),
      }));
      setActiveId(id);
      sketchRef.current = null;
      setStatus("");
      setChat((lines) => [
        ...lines,
        {
          id: uid(),
          role: "assistant",
          text:
            lang === "zh"
              ? "已根据草图生成图像，并拆成可编辑遮罩层。"
              : "Image generated from your sketch and split into editable mask layers.",
        },
      ]);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : t.editFailed);
    } finally {
      setBusy(false);
    }
  }

  function clearSketch() {
    sketchRef.current = null;
    syncRedraw();
  }

  return (
    <div className="xw">
      <header className="xw-top">
        <div className="xw-brand-row">
          <span className="xwh-mark" aria-hidden>
            ✦
          </span>
          <div className="xw-brand">
            <p>小艺Work · Skill</p>
            <h1>
              {title
                ? lang === "zh"
                  ? title.zh
                  : title.en
                : lang === "zh"
                  ? "图层 · 遮罩 · 提示"
                  : "Layers · masks · prompts"}
            </h1>
          </div>
        </div>
        <div className="xw-top-actions">
          {onBack ? (
            <button type="button" className="back" onClick={onBack}>
              {lang === "zh" ? "返回小艺Work" : "Back to Xiaoyi Work"}
            </button>
          ) : (
            <Link className="back" href="/phone">
              {lang === "zh" ? "手机方案" : "Phone demos"}
            </Link>
          )}
          <label className="file">
            {t.upload}
            <input
              type="file"
              accept="image/*"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void uploadPhoto(file);
                event.target.value = "";
              }}
            />
          </label>
          <label className="file">
            {lang === "zh" ? "第二张图" : "Alt image"}
            <input
              type="file"
              accept="image/*"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void uploadAlt(file);
                event.target.value = "";
              }}
            />
          </label>
          <select
            value={editorId}
            onChange={(event) => setEditorId(event.target.value as EditorId)}
            aria-label={t.editor}
          >
            {editors.map((editor) => (
              <option key={editor.id} value={editor.id}>
                {editor.ready === false ? t.noKey(editor.name) : editor.name}
              </option>
            ))}
          </select>
        </div>
      </header>

      <div className="xw-body">
        <aside className="xw-panel" aria-label={lang === "zh" ? "提示" : "Prompts"}>
          <div className="xw-panel-head">
            <h2>
              {sketchEnabled
                ? lang === "zh"
                  ? "提示 / 草图生成"
                  : "Prompt / Sketch"
                : lang === "zh"
                  ? "提示"
                  : "Prompt"}
            </h2>
          </div>
          <div className="xw-prompt-box">
            <textarea
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder={
                active?.prompt ||
                (lang === "zh" ? "描述要改的内容…" : "Describe the edit…")
              }
            />
            {sketchEnabled ? (
              <div className="xw-swatches">
                {SWATCHES.map((swatch) => (
                  <button
                    key={swatch}
                    type="button"
                    className={color === swatch ? "on" : ""}
                    style={{ background: swatch }}
                    aria-label={swatch}
                    onClick={() => {
                      setColor(swatch);
                      setTool("brush");
                    }}
                  />
                ))}
              </div>
            ) : null}
            <div className="row">
              <button type="button" className="primary" disabled={busy} onClick={() => void runPrompt()}>
                {lang === "zh" ? "运行提示" : "Run prompt"}
              </button>
              {sketchEnabled ? (
                <>
                  <button type="button" disabled={busy} onClick={() => void drawToImage()}>
                    {lang === "zh" ? "草图生成" : "Draw → image"}
                  </button>
                  <button type="button" disabled={busy} onClick={clearSketch}>
                    {lang === "zh" ? "清草图" : "Clear sketch"}
                  </button>
                </>
              ) : null}
            </div>
          </div>
          <div className="xw-chat">
            {chat.map((line) => (
              <div key={line.id} className={`bubble${line.role === "user" ? " user" : ""}`}>
                {line.text}
              </div>
            ))}
          </div>
          <p className="xw-status">
            {status ||
              (altImage
                ? lang === "zh"
                  ? "魔棒源：已就绪"
                  : "Wand source: ready"
                : lang === "zh"
                  ? "魔棒源：未设置"
                  : "Wand source: none")}
          </p>
        </aside>

        <section className="xw-stage">
          <div className="xw-toolbar">
            <div className="xw-tools" role="toolbar" aria-label={lang === "zh" ? "工具" : "Tools"}>
              {(
                [
                  "select",
                  ...(sketchEnabled ? (["brush"] as const) : []),
                  "lasso",
                  "scissors",
                  "eraser",
                  "wand",
                ] as WorkTool[]
              ).map((id) => (
                <button
                  key={id}
                  type="button"
                  className={tool === id ? "on" : ""}
                  aria-pressed={tool === id}
                  title={TOOL_LABELS[id][lang === "zh" ? "zh" : "en"]}
                  onClick={() => setTool(id)}
                >
                  {TOOL_ICONS[id]}
                </button>
              ))}
            </div>
            {(tool === "eraser" || tool === "wand" || tool === "brush") && (
              <div
                className="xw-size-control"
                role="group"
                aria-label={lang === "zh" ? "笔刷大小" : "Brush size"}
              >
                <span className="xw-size-label">{lang === "zh" ? "大小" : "Size"}</span>
                <span className="xw-size-preview" aria-hidden>
                  <span
                    className="xw-size-dot"
                    style={{
                      width: Math.max(6, brushSize * 0.55),
                      height: Math.max(6, brushSize * 0.55),
                      background: tool === "eraser" ? "#ec4899" : tool === "wand" ? "#3d7ee8" : color,
                    }}
                  />
                </span>
                <input
                  type="range"
                  min={4}
                  max={64}
                  value={brushSize}
                  onChange={(event) => setBrushSize(Number(event.target.value))}
                  aria-label={lang === "zh" ? "笔刷大小" : "Brush size"}
                />
                <span className="xw-size-value">{brushSize}</span>
              </div>
            )}
            <div className="xw-zoom" role="group" aria-label={lang === "zh" ? "缩放" : "Zoom"}>
              <button
                type="button"
                disabled={view.scale <= ZOOM_MIN + 0.01}
                onClick={() => zoomBy(1 / 1.25)}
                aria-label={lang === "zh" ? "缩小" : "Zoom out"}
                title={lang === "zh" ? "缩小" : "Zoom out"}
              >
                −
              </button>
              <button
                type="button"
                className="xw-zoom-pct"
                onClick={resetZoom}
                aria-label={lang === "zh" ? "重置缩放" : "Reset zoom"}
                title={lang === "zh" ? "重置缩放" : "Reset zoom"}
              >
                {Math.round(view.scale * 100)}%
              </button>
              <button
                type="button"
                disabled={view.scale >= ZOOM_MAX - 0.01}
                onClick={() => zoomBy(1.25)}
                aria-label={lang === "zh" ? "放大" : "Zoom in"}
                title={lang === "zh" ? "放大" : "Zoom in"}
              >
                +
              </button>
            </div>
            <div className="xw-hist" role="group" aria-label={lang === "zh" ? "历史" : "History"}>
              <button type="button" disabled={!history.undo} onClick={undo} aria-label={t.undo} title={t.undo}>
                <UndoIcon />
              </button>
              <button type="button" disabled={!history.redo} onClick={redo} aria-label={t.redo} title={t.redo}>
                <RedoIcon />
              </button>
            </div>
          </div>

          <div className={`xw-canvas-wrap${view.scale > 1 ? " is-zoomed" : ""}`}>
            <canvas
              ref={canvasRef}
              style={{
                transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})`,
                transformOrigin: "0 0",
              }}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={(event) => void onPointerUp(event)}
              onPointerCancel={() => {
                drawingRef.current = false;
                strokeRef.current = [];
                boxRef.current = null;
                syncRedraw();
              }}
            />
            {active?.kind === "prompt" && active.islands.length > 0 ? (
              <div className="xw-region-legend" aria-label={lang === "zh" ? "区域颜色" : "Region colors"}>
                <p className="xw-region-legend-title">
                  {lang === "zh" ? "区域颜色" : "Region colors"}
                </p>
                <ul>
                  {active.islands.map((island) => {
                    const on = selectedIds.includes(island.id);
                    const visible = enabled[island.id] !== false;
                    return (
                      <li key={island.id}>
                        <button
                          type="button"
                          className={`xw-region-chip${on ? " on" : ""}${visible ? "" : " off"}`}
                          onClick={() => {
                            setSelectedIds((ids) => (ids.includes(island.id) ? [] : [island.id]));
                            setActiveId(active.id);
                          }}
                        >
                          <span
                            className="xw-region-swatch"
                            style={{ background: island.color || "#3d7ee8" }}
                            aria-hidden
                          />
                          <span className="xw-region-label">{island.label}</span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ) : null}
          </div>
        </section>

        <aside className="xw-panel right" aria-label={lang === "zh" ? "图层" : "Layers"}>
          <div className="xw-panel-head">
            <h2>{lang === "zh" ? "图层" : "Layers"}</h2>
            <button type="button" className="xw-eye on" onClick={addPromptLayer} title={t.addPrompt}>
              +
            </button>
          </div>
          <ul className="xw-layers">
            {rows.length === 0 ? (
              <li className="xw-empty">{lang === "zh" ? "还没有图层" : "No layers yet"}</li>
            ) : (
              rows.map(({ layer, depth, mask }) => {
                const isMask = layer.kind === "mask";
                const on = isMask
                  ? selectedIds.includes(mask!.id)
                  : layer.id === activeId;
                const visible = isMask ? enabled[mask!.id] !== false : layer.visible;
                const place = dropOver?.rowId === layer.id ? dropOver.place : null;
                return (
                  <li
                    key={layer.id}
                    className={`xw-layer${on ? " on" : ""}${isMask ? " mask" : ""}${
                      drag?.rowId === layer.id ? " dragging" : ""
                    }${place ? ` over-${place}` : ""}`}
                    style={{ marginLeft: depth * 12 }}
                    draggable={!busy}
                    onDragStart={(event) => {
                      event.dataTransfer.effectAllowed = "move";
                      event.dataTransfer.setData("text/plain", layer.id);
                      setDrag({
                        rowId: layer.id,
                        kind: isMask ? "mask" : "prompt",
                        id: isMask && mask ? mask.id : layer.id,
                      });
                    }}
                    onDragOver={(event) => {
                      if (!drag || drag.rowId === layer.id) return;
                      event.preventDefault();
                      const rect = event.currentTarget.getBoundingClientRect();
                      const ratio = (event.clientY - rect.top) / Math.max(rect.height, 1);
                      const next: DropPlace =
                        ratio < 0.28 ? "before" : ratio > 0.72 ? "after" : "inside";
                      if (dropOver?.rowId !== layer.id || dropOver.place !== next) {
                        setDropOver({ rowId: layer.id, place: next });
                      }
                    }}
                    onDragLeave={() => {
                      if (dropOver?.rowId === layer.id) setDropOver(null);
                    }}
                    onDrop={(event) => {
                      event.preventDefault();
                      const target = dropOver;
                      setDropOver(null);
                      setDrag(null);
                      if (!drag || !target) return;
                      handleDrop(drag, {
                        rowId: layer.id,
                        kind: isMask ? "mask" : "prompt",
                        id: isMask && mask ? mask.id : layer.id,
                        parentId: isMask ? layer.parentId : null,
                      }, target.place);
                    }}
                    onDragEnd={() => {
                      setDrag(null);
                      setDropOver(null);
                    }}
                    onClick={() => {
                      if (isMask && mask) {
                        const parent = layers.find((item) => item.islands.some((island) => island.id === mask.id));
                        if (parent) setActiveId(parent.id);
                        setSelectedIds((ids) => (ids.includes(mask.id) ? [] : [mask.id]));
                      } else {
                        setActiveId(layer.id);
                      }
                    }}
                  >
                    <button
                      type="button"
                      className={`xw-eye${visible ? " on" : ""}`}
                      aria-label={visible ? t.hideVersion : t.showVersion}
                      onClick={(event) => {
                        event.stopPropagation();
                        if (isMask && mask) toggleIsland(mask.id);
                        else toggleLayer(layer.id);
                      }}
                    >
                      {visible ? "◉" : "○"}
                    </button>
                    {isMask && mask ? (
                      <span
                        className="xw-layer-swatch"
                        style={{ background: mask.color || "#3d7ee8" }}
                        title={mask.color}
                        aria-hidden
                      />
                    ) : (
                      /* eslint-disable-next-line @next/next/no-img-element */
                      <img className="thumb" src={layer.image ?? original} alt="" />
                    )}
                    <div className="meta">
                      <strong>{layer.name}</strong>
                      <span>
                        {isMask
                          ? lang === "zh"
                            ? "遮罩"
                            : "Mask"
                          : layer.kind === "draw"
                            ? lang === "zh"
                              ? "草图"
                              : "Draw"
                            : lang === "zh"
                              ? "提示"
                              : "Prompt"}
                      </span>
                    </div>
                  </li>
                );
              })
            )}
          </ul>
        </aside>
      </div>
    </div>
  );
}
