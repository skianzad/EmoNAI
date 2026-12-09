"use client";

import { useState } from "react";
import { useLang } from "@/lib/i18n";
import { SkillFrame } from "./SkillFrame";
import { VISUAL_SKILLS } from "./skills";

type Props = {
  onBack: () => void;
};

type Mode = "sketch" | "intent";

const MODES: { id: Mode; en: string; zh: string; hintEn: string; hintZh: string }[] = [
  {
    id: "sketch",
    en: "Sketch",
    zh: "草图",
    hintEn: "Layouts, symbols, and AI generate — your original Fast Preview.",
    hintZh: "版式、符号与 AI 生成——原来的快速预览。",
  },
  {
    id: "intent",
    en: "Intent canvas",
    zh: "意图画布",
    hintEn: "Type intent in natural language; the slide or phone UI grows as you speak.",
    hintZh: "用自然语言说意图，幻灯片或手机界面边写边长。",
  },
];

export function RapidCreationSkill({ onBack }: Props) {
  const { lang } = useLang();
  const zh = lang === "zh";
  const skill = VISUAL_SKILLS.find((item) => item.id === "rapid-creation")!;
  const [mode, setMode] = useState<Mode>("sketch");
  const current = MODES.find((item) => item.id === mode)!;

  return (
    <SkillFrame skill={skill} onBack={onBack} wide>
      <div className="xws-rapid">
        <div className="xws-rapid-tabs" role="tablist" aria-label={zh ? "创作方式" : "Creation mode"}>
          {MODES.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={mode === item.id}
              className={mode === item.id ? "on" : ""}
              onClick={() => setMode(item.id)}
            >
              {zh ? item.zh : item.en}
            </button>
          ))}
          <p className="xws-rapid-hint">{zh ? current.hintZh : current.hintEn}</p>
        </div>
        <div className="xws-frame-wrap xws-rapid-frame">
          {mode === "sketch" ? (
            <iframe
              key="sketch"
              className="xws-frame"
              title={zh ? "草图快速预览" : "Sketch Fast Preview"}
              src="/sd/index.html?desktop=1"
            />
          ) : (
            <iframe
              key="intent"
              className="xws-frame"
              title={zh ? "意图画布" : "Intent canvas"}
              src="/intent-slide/index.html?scene=ppt"
            />
          )}
        </div>
      </div>
    </SkillFrame>
  );
}
