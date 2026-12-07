"use client";

import { useState } from "react";
import { InteractiveImageSkill } from "./InteractiveImageSkill";
import { SkillFrame } from "./SkillFrame";
import { VISUAL_SKILLS, type VisualSkillId } from "./skills";
import { VisualUnderstandingSkill } from "./VisualUnderstandingSkill";
import { XiaoyiWorkApp } from "./XiaoyiWorkApp";
import { XiaoyiWorkHome } from "./XiaoyiWorkHome";
import "./xiaoyi-work.css";

export function XiaoyiWorkShell() {
  const [skillId, setSkillId] = useState<VisualSkillId | null>(null);
  const skill = VISUAL_SKILLS.find((item) => item.id === skillId) ?? null;

  function back() {
    setSkillId(null);
  }

  if (!skillId || !skill) {
    return <XiaoyiWorkHome onOpenSkill={setSkillId} />;
  }

  if (skillId === "image-editing") {
    return (
      <XiaoyiWorkApp
        onBack={back}
        initialTool="select"
        sketchEnabled={false}
        title={{ en: skill.en.name, zh: skill.zh.name }}
      />
    );
  }

  if (skillId === "sketch-to-image") {
    return (
      <XiaoyiWorkApp
        onBack={back}
        initialTool="brush"
        sketchEnabled
        title={{ en: skill.en.name, zh: skill.zh.name }}
      />
    );
  }

  if (skillId === "interactive-image") {
    return <InteractiveImageSkill onBack={back} />;
  }

  if (skillId === "rapid-creation") {
    return (
      <SkillFrame skill={skill} onBack={back} wide>
        <div className="xws-frame-wrap">
          <iframe className="xws-frame" title={skill.en.name} src="/sd/index.html?desktop=1" />
        </div>
      </SkillFrame>
    );
  }

  if (skillId === "visual-understanding") {
    return <VisualUnderstandingSkill onBack={back} />;
  }

  return <XiaoyiWorkHome onOpenSkill={setSkillId} />;
}
