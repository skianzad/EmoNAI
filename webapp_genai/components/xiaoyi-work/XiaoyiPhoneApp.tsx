"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { AiEditApp } from "@/components/ai-edit/AiEditApp";
import { Editor } from "@/components/Editor";
import { Phone } from "@/components/Phone";
import { RefsDemo } from "@/components/RefsDemo";
import { useLang } from "@/lib/i18n";
import "@/app/color-map/color-map.css";
import "./xiaoyi-phone.css";

type DemoId = "tree" | "islands" | "controls" | "sketch" | "refs";

const DEMOS: { id: DemoId; zh: string; en: string; blurbZh: string; blurbEn: string }[] = [
  {
    id: "controls",
    zh: "结构化控制",
    en: "Prompt controls",
    blurbZh: "换天空、调人群、改风格",
    blurbEn: "Sky, crowd, style axes",
  },
  {
    id: "islands",
    zh: "Edit Islands",
    en: "Edit islands",
    blurbZh: "每次改动一块可撤销区域",
    blurbEn: "Keep, move, or undo each change",
  },
  {
    id: "tree",
    zh: "Version Tree",
    en: "Version tree",
    blurbZh: "提示分支与历史版本",
    blurbEn: "Prompt branches and history",
  },
  {
    id: "sketch",
    zh: "快速预览",
    en: "Fast preview",
    blurbZh: "Sketch Director 符号预览",
    blurbEn: "Sketch Director symbols",
  },
  {
    id: "refs",
    zh: "参考图",
    en: "References",
    blurbZh: "Supporting references（占位）",
    blurbEn: "Supporting references (placeholder)",
  },
];

export function XiaoyiPhoneApp() {
  const { lang, t } = useLang();
  const zh = lang === "zh";
  const [view, setView] = useState<"home" | "skills" | DemoId>("home");
  const [sketchOn, setSketchOn] = useState(false);

  useEffect(() => {
    if (view !== "sketch") return;
    const frame = document.querySelector<HTMLIFrameElement>(".xph-sd-frame");
    frame?.contentWindow?.postMessage({ type: "lang", lang }, window.location.origin);
  }, [lang, view, sketchOn]);

  function openDemo(id: DemoId) {
    if (id === "sketch") setSketchOn(true);
    setView(id);
  }

  return (
    <div className="xph-page">
      <div className="xph-chrome">
        <Link className="xph-back-desk" href="/">
          {zh ? "← 小艺Work 桌面" : "← Xiaoyi Work desktop"}
        </Link>
        <LangMini zh={zh} />
      </div>

      <Phone>
        {view === "home" ? (
          <XiaoyiPhoneHome zh={zh} onOpenSkills={() => setView("skills")} />
        ) : null}

        {view === "skills" ? (
          <div className="xph-skills">
            <header className="xph-skills-bar">
              <button type="button" onClick={() => setView("home")} aria-label={zh ? "返回" : "Back"}>
                ‹
              </button>
              <strong>{zh ? "技能市场" : "Skill market"}</strong>
              <span />
            </header>
            <p className="xph-skills-lead">
              {zh ? "手机端 GenAI 方案演示" : "Phone GenAI approach demos"}
            </p>
            <div className="xph-skills-list">
              {DEMOS.map((demo) => (
                <button key={demo.id} type="button" className="xph-skills-row" onClick={() => openDemo(demo.id)}>
                  <span className="xph-skills-copy">
                    <strong>{zh ? demo.zh : demo.en}</strong>
                    <em>{zh ? demo.blurbZh : demo.blurbEn}</em>
                  </span>
                  <span aria-hidden>›</span>
                </button>
              ))}
            </div>
          </div>
        ) : null}

        {view !== "home" && view !== "skills" ? (
          <div className="xph-demo">
            <header className="xph-skills-bar">
              <button type="button" onClick={() => setView("skills")} aria-label={zh ? "返回" : "Back"}>
                ‹
              </button>
              <strong>{zh ? DEMOS.find((d) => d.id === view)?.zh : DEMOS.find((d) => d.id === view)?.en}</strong>
              <button type="button" className="xph-demo-home" onClick={() => setView("home")}>
                {zh ? "主页" : "Home"}
              </button>
            </header>
            <div className="xph-demo-body">
              {view === "tree" ? <Editor /> : null}
              {view === "islands" ? <AiEditApp pack="islands" /> : null}
              {view === "controls" ? <AiEditApp pack="controls" /> : null}
              {view === "refs" ? <RefsDemo /> : null}
              {view === "sketch" ? (
                sketchOn ? (
                  <iframe
                    className="xph-sd-frame"
                    title={t.approachSketch}
                    src="/sd/index.html"
                    onLoad={(event) => {
                      event.currentTarget.contentWindow?.postMessage(
                        { type: "lang", lang },
                        window.location.origin
                      );
                    }}
                  />
                ) : (
                  <p className="xph-wait">{t.approachSketch}</p>
                )
              ) : null}
            </div>
          </div>
        ) : null}
      </Phone>
    </div>
  );
}

function LangMini({ zh }: { zh: boolean }) {
  const { setLang } = useLang();
  return (
    <div className="xph-lang" role="group" aria-label={zh ? "语言" : "Language"}>
      <button type="button" className={zh ? "on" : ""} onClick={() => setLang("zh")}>
        中文
      </button>
      <button type="button" className={!zh ? "on" : ""} onClick={() => setLang("en")}>
        EN
      </button>
    </div>
  );
}

function XiaoyiPhoneHome({ zh, onOpenSkills }: { zh: boolean; onOpenSkills: () => void }) {
  return (
    <div className="xph-home">
      <header className="xph-top">
        <div className="xph-top-left">
          <button type="button" className="xph-menu" aria-label={zh ? "菜单" : "Menu"}>
            <span />
            <span />
            <span />
          </button>
          <div>
            <div className="xph-brand">
              <strong>小艺Work</strong>
              <em>Beta</em>
            </div>
            <button type="button" className="xph-model">
              Auto-Model <span aria-hidden>▾</span>
            </button>
          </div>
        </div>
        <div className="xph-top-actions">
          <button type="button" aria-label="New chat">
            ⊕
          </button>
          <button type="button" aria-label="Chats">
            💬
          </button>
          <button type="button" aria-label="Apps">
            ∷
          </button>
        </div>
      </header>

      <div className="xph-scroll">
        <div className="xph-hero" aria-hidden>
          <div className="xph-orb">
            <i />
            <i />
          </div>
          <div className="xph-laptop" />
          <span className="xph-glow" />
        </div>

        <h1>{zh ? "今天要完成什么任务呢?" : "What will you finish today?"}</h1>
        <p className="xph-rec">{zh ? "为你推荐" : "Recommended for you"}</p>

        <div className="xph-recs">
          <button type="button" className="xph-rec-row" onClick={onOpenSkills}>
            <span className="xph-rec-ico blue" aria-hidden>
              📄
            </span>
            <span>{zh ? "处理日常工作" : "Handle daily work"}</span>
            <em>›</em>
          </button>
          <button type="button" className="xph-rec-row" onClick={onOpenSkills}>
            <span className="xph-rec-ico red" aria-hidden>
              📈
            </span>
            <span>{zh ? "创意设计与开发" : "Creative design & development"}</span>
            <em>›</em>
          </button>
          <button type="button" className="xph-rec-row" onClick={onOpenSkills}>
            <span className="xph-rec-ico green" aria-hidden>
              ⊞
            </span>
            <span>{zh ? "金融理财分析" : "Finance & analysis"}</span>
            <em>›</em>
          </button>
        </div>
      </div>

      <div className="xph-dock">
        <div className="xph-shortcuts">
          <button type="button">
            <span aria-hidden>☁</span>
            {zh ? "云电脑" : "Cloud PC"}
          </button>
          <button type="button" onClick={onOpenSkills}>
            <span aria-hidden>▣</span>
            {zh ? "技能市场" : "Skills"}
          </button>
          <button type="button">
            <span aria-hidden>◇</span>
            {zh ? "灵感广场" : "Inspiration"}
          </button>
          <button type="button">
            <span aria-hidden>⏱</span>
            {zh ? "定时任务" : "Scheduled"}
          </button>
        </div>
        <div className="xph-composer">
          <button type="button" className="xph-mic" aria-label={zh ? "语音" : "Voice"}>
            🎙
          </button>
          <input
            type="text"
            readOnly
            placeholder={zh ? "发消息或按住说话" : "Message or hold to talk"}
          />
          <button type="button" className="xph-add" aria-label={zh ? "添加" : "Add"} onClick={onOpenSkills}>
            +
          </button>
        </div>
      </div>
    </div>
  );
}
