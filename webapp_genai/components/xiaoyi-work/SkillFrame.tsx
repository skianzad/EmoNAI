"use client";

import type { ReactNode } from "react";
import { useLang } from "@/lib/i18n";
import type { VisualSkill } from "./skills";

type Props = {
  skill: VisualSkill;
  onBack: () => void;
  children: ReactNode;
  /** Optional wide layout for iframe / canvas skills. */
  wide?: boolean;
};

export function SkillFrame({ skill, onBack, children, wide }: Props) {
  const { lang } = useLang();
  const copy = lang === "zh" ? skill.zh : skill.en;

  return (
    <div className={`xws${wide ? " xws-wide" : ""}`}>
      <header className="xws-bar">
        <div className="xws-brand-row">
          <span className="xwh-mark" aria-hidden>
            ✦
          </span>
          <div>
            <p>{lang === "zh" ? "小艺Work · 视觉 AI 技能" : "Xiaoyi Work · Visual AI Skill"}</p>
            <h1>{copy.name}</h1>
          </div>
        </div>
        <p className="xws-blurb">{copy.blurb}</p>
        <button type="button" className="xws-back" onClick={onBack}>
          {lang === "zh" ? "返回小艺Work" : "Back to Xiaoyi Work"}
        </button>
      </header>
      <div className="xws-body">{children}</div>
    </div>
  );
}
