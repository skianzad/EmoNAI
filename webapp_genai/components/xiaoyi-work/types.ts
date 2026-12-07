import type { Island } from "@/data/edits";

/** Prompt edit, mask island, or freehand draw-to-image sketch. */
export type WorkLayerKind = "prompt" | "mask" | "draw";

export type WorkLayer = {
  id: string;
  parentId: string | null;
  kind: WorkLayerKind;
  name: string;
  prompt: string;
  visible: boolean;
  /** Full edited image for prompt layers; sketch data URL for draw layers. */
  image: string | null;
  /** Mask islands belonging to a prompt layer (also mirrored as child mask rows). */
  islands: Island[];
  /** Opacity 0–100 for Adobe-style preview. */
  opacity: number;
  /**
   * Phone AiEdit “add” approve: paint the full generated photo (not island punch),
   * so “add scarf” keeps bag+scarf instead of floating scarf on the original.
   */
  fullFrame?: boolean;
};

export type WorkTool =
  | "select"
  | "brush"
  | "lasso"
  | "scissors"
  | "eraser"
  | "wand";

export const TOOL_LABELS: Record<WorkTool, { en: string; zh: string }> = {
  select: { en: "Box select", zh: "框选" },
  brush: { en: "Brush / draw", zh: "画笔" },
  lasso: { en: "Lasso", zh: "套索" },
  scissors: { en: "Scissors", zh: "剪刀" },
  eraser: { en: "Eraser", zh: "橡皮" },
  wand: { en: "Restore", zh: "还原" },
};
