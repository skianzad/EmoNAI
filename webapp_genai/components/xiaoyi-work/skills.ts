export type VisualSkillId =
  | "image-editing"
  | "rapid-creation"
  | "sketch-to-image"
  | "visual-understanding"
  | "interactive-image";

export type VisualSkill = {
  id: VisualSkillId;
  /** Accent for the skills-panel icon tile. */
  tint: string;
  slash: string;
  en: { name: string; blurb: string };
  zh: { name: string; blurb: string };
};

/** Five Visual AI Skills offered inside Xiaoyi Work without reshaping its shell. */
export const VISUAL_SKILLS: VisualSkill[] = [
  {
    id: "image-editing",
    tint: "#3b82f6",
    slash: "/edit",
    en: {
      name: "Image Editing",
      blurb: "Intelligent post-image editing with layers, masks, and edit islands.",
    },
    zh: {
      name: "图像编辑",
      blurb: "智能后期：图层、遮罩与 Edit Islands。",
    },
  },
  {
    id: "rapid-creation",
    tint: "#8b5cf6",
    slash: "/create",
    en: {
      name: "Rapid Creation",
      blurb: "Sketch layouts or grow PPT / phone UI from natural-language intent, then generate with AI.",
    },
    zh: {
      name: "快速创作",
      blurb: "草图排版，或用自然语言意图生长 PPT / 手机界面，再用 AI 生成。",
    },
  },
  {
    id: "sketch-to-image",
    tint: "#f97316",
    slash: "/sketch",
    en: {
      name: "Sketch-to-Image",
      blurb: "Interactive sketching that becomes a generated image.",
    },
    zh: {
      name: "草图生成图像",
      blurb: "交互式勾勒，一键变成图像。",
    },
  },
  {
    id: "visual-understanding",
    tint: "#10b981",
    slash: "/vision",
    en: {
      name: "Visual Understanding",
      blurb: "Sky replace and living-room home decoration understanding.",
    },
    zh: {
      name: "视觉理解",
      blurb: "天空替换与客厅家居装饰理解。",
    },
  },
  {
    id: "interactive-image",
    tint: "#ec4899",
    slash: "/interactive",
    en: {
      name: "Interactive Image",
      blurb: "Nano Banana keyframes (knife up/down) swap on chop; physics launches cucumber slices.",
    },
    zh: {
      name: "交互图像",
      blurb: "Nano Banana 关键帧（刀上/刀下）切换砍切；物理引擎弹出黄瓜切片。",
    },
  },
];
