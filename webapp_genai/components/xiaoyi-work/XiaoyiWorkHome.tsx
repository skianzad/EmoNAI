"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { useLang } from "@/lib/i18n";
import { VISUAL_SKILLS, type VisualSkillId } from "./skills";
import "./xiaoyi-work.css";

type Props = {
  onOpenSkill: (id: VisualSkillId) => void;
};

const PILLS_ZH = ["文档生成", "PDF生成", "PPT制作", "金融服务", "数据分析", "视频生成"];
const PILLS_EN = ["Documents", "PDF", "PPT", "Finance", "Analytics", "Video"];

const TASKS_ZH = [
  { title: "最近工作总结", time: "1小时前" },
  { title: "整理今日待办", time: "1天前" },
];

const TASKS_EN = [
  { title: "Recent work summary", time: "1h ago" },
  { title: "Organize today's to-do", time: "1d ago" },
];

const SPACES_ZH = [
  { name: "内容创作", items: ["产品发布营销方案"] },
  { name: "数据分析", items: ["用户行为路径分析报告"] },
  { name: "用户收集反馈", items: ["新应用体验满意度调查"] },
];

const SPACES_EN = [
  { name: "Content", items: ["Product launch plan"] },
  { name: "Analytics", items: ["User path analysis"] },
  { name: "Feedback", items: ["App satisfaction survey"] },
];

function IconClip() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden>
      <path
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        d="M8.5 12.5l6.2-6.2a2.6 2.6 0 113.7 3.7l-7.4 7.4a4 4 0 11-5.7-5.7l7-7"
      />
    </svg>
  );
}

function IconSkill() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden>
      <circle cx="12" cy="12" r="8.2" fill="none" stroke="currentColor" strokeWidth="1.8" />
      <path
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        d="M9.2 15.2V8.8L12 12l2.8-3.2v6.4"
      />
    </svg>
  );
}

function IconPlug() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden>
      <path
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        d="M9 7.5V4M15 7.5V4M8 9.5h8v3.2a4 4 0 01-4 4h0a4 4 0 01-4-4V9.5zM12 16.7V20"
      />
    </svg>
  );
}

function IconPerson() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden>
      <circle cx="12" cy="9" r="3.2" fill="none" stroke="currentColor" strokeWidth="1.8" />
      <path
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        d="M6.5 19c1.4-2.6 3.2-3.8 5.5-3.8s4.1 1.2 5.5 3.8"
      />
    </svg>
  );
}

function IconSearch() {
  return (
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden>
      <circle cx="11" cy="11" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.8" />
      <path d="M16.2 16.2 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

function IconGrid() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden>
      <rect x="4" y="4" width="6.5" height="6.5" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.7" />
      <rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.7" />
      <rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.7" />
      <rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.7" />
    </svg>
  );
}

function IconExternal() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden>
      <path
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
        d="M14 5h5v5M19 5l-9 9M10 5H6a1 1 0 00-1 1v12a1 1 0 001 1h12a1 1 0 001-1v-4"
      />
    </svg>
  );
}

const SKILL_GLYPHS: Record<string, string> = {
  "image-editing": "✎",
  "rapid-creation": "▦",
  "sketch-to-image": "✎",
  "visual-understanding": "◉",
  "interactive-image": "✦",
};

function PhoneGlyph() {
  return (
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden>
      <rect
        x="7"
        y="2.5"
        width="10"
        height="19"
        rx="2.5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
      />
      <circle cx="12" cy="18.2" r="0.9" fill="currentColor" />
    </svg>
  );
}

export function XiaoyiWorkHome({ onOpenSkill }: Props) {
  const { lang } = useLang();
  const zh = lang === "zh";
  const pills = zh ? PILLS_ZH : PILLS_EN;
  const tasks = zh ? TASKS_ZH : TASKS_EN;
  const spaces = zh ? SPACES_ZH : SPACES_EN;
  const [menuOpen, setMenuOpen] = useState(false);
  const [flyout, setFlyout] = useState<"skills" | "connectors" | "experts" | null>(null);
  const [skillQuery, setSkillQuery] = useState("");
  const [note, setNote] = useState("");
  const menuRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const filteredSkills = VISUAL_SKILLS.filter((skill) => {
    const copy = zh ? skill.zh : skill.en;
    const q = skillQuery.trim().toLowerCase();
    if (!q) return true;
    return (
      copy.name.toLowerCase().includes(q) ||
      copy.blurb.toLowerCase().includes(q) ||
      skill.slash.toLowerCase().includes(q)
    );
  });

  useEffect(() => {
    if (!menuOpen) return;
    function onDoc(event: MouseEvent) {
      if (!menuRef.current?.contains(event.target as Node)) {
        setMenuOpen(false);
        setFlyout(null);
      }
    }
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMenuOpen(false);
        setFlyout(null);
      }
    }
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  function openSkill(id: VisualSkillId) {
    setMenuOpen(false);
    setFlyout(null);
    onOpenSkill(id);
  }

  return (
    <div className="xwh">
      <aside className="xwh-rail" aria-label={zh ? "侧边栏" : "Sidebar"}>
        <div className="xwh-rail-top">
          <div className="xwh-logo">
            <span className="xwh-mark" aria-hidden>
              ✦
            </span>
            <div>
              <strong>小艺Work</strong>
              <em>Beta</em>
            </div>
          </div>
          <div className="xwh-rail-icons">
            <button type="button" aria-label={zh ? "书架" : "Library"}>
              ▤
            </button>
            <button type="button" aria-label={zh ? "搜索" : "Search"}>
              ⌕
            </button>
          </div>
        </div>

        <button
          type="button"
          className="xwh-new"
          onClick={() => {
            setMenuOpen(true);
            setFlyout("skills");
          }}
        >
          <span aria-hidden>+</span>
          {zh ? "新建任务" : "New task"}
        </button>

        <nav className="xwh-nav">
          <button
            type="button"
            onClick={() => {
              setMenuOpen(true);
              setFlyout("skills");
            }}
          >
            {zh ? "技能连接器" : "Skill connectors"}
          </button>
          <button type="button">{zh ? "专家·专家团" : "Experts"}</button>
          <button type="button">{zh ? "定时任务" : "Scheduled"}</button>
          <button type="button">{zh ? "文件·云空间" : "Files · cloud"}</button>
        </nav>

        <div className="xwh-section">
          <p className="xwh-section-label">{zh ? `本地任务 (${tasks.length})` : `Local tasks (${tasks.length})`}</p>
          <ul>
            {tasks.map((task) => (
              <li key={task.title}>
                <button type="button">
                  <strong>{task.title}</strong>
                  <span>{task.time}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="xwh-section grow">
          <p className="xwh-section-label">{zh ? "空间" : "Spaces"}</p>
          {spaces.map((space) => (
            <div key={space.name} className="xwh-space">
              <p>{space.name}</p>
              <ul>
                {space.items.map((item) => (
                  <li key={item}>
                    <button type="button">{item}</button>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="xwh-profile">
          <span className="xwh-avatar" aria-hidden>
            小
          </span>
          <div>
            <strong>小艺Work</strong>
            <Link href="/phone">{zh ? "手机方案演示" : "Phone demos"}</Link>
          </div>
        </div>
      </aside>

      <main className="xwh-main">
        <div className="xwh-topbar">
          <Link
            href="/phone"
            className="xwh-phone-link"
            aria-label={zh ? "打开手机方案" : "Open phone demos"}
            title={zh ? "手机方案" : "Phone demos"}
          >
            <PhoneGlyph />
            <span>{zh ? "手机" : "Phone"}</span>
          </Link>
          <button type="button" className="xwh-vip">
            {zh ? "订阅会员" : "Subscribe"}
          </button>
        </div>

        <div className="xwh-hero">
          <div className="xwh-hero-art" aria-hidden>
            <div className="xwh-bot">
              <span className="xwh-bot-doc xwh-bot-doc-a" />
              <span className="xwh-bot-doc xwh-bot-doc-b" />
              <span className="xwh-bot-doc xwh-bot-doc-c" />
              <div className="xwh-bot-head">
                <i />
                <i />
              </div>
              <div className="xwh-bot-body" />
              <div className="xwh-bot-laptop" />
            </div>
          </div>
          <h1>{zh ? "轻松工作，就用小艺Work" : "Work easily with Xiaoyi Work"}</h1>
          <div className="xwh-pills">
            {pills.map((pill) => (
              <button key={pill} type="button">
                {pill}
              </button>
            ))}
          </div>

          <div className="xwh-composer">
            <textarea
              rows={3}
              placeholder={
                zh
                  ? "今天帮你做些什么？ @ 引用工作空间文件, / 调用技能"
                  : "What can I help with today? @ workspace files, / skills"
              }
              defaultValue=""
            />
            <div className="xwh-composer-bar">
              <div className="xwh-composer-left" ref={menuRef}>
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*,.pdf,.doc,.docx,.ppt,.pptx"
                  hidden
                  onChange={() => {
                    setNote(
                      zh
                        ? "文件已附上。可用「技能 → 图像编辑」继续处理图片。"
                        : "File attached. Use Skills → Image Editing for photos."
                    );
                    setMenuOpen(false);
                  }}
                />
                <button
                  type="button"
                  className={`xwh-plus${menuOpen ? " on" : ""}`}
                  aria-label={zh ? "添加" : "Add"}
                  aria-expanded={menuOpen}
                  aria-haspopup="menu"
                  onClick={() => {
                    setMenuOpen((open) => !open);
                    setFlyout(null);
                  }}
                >
                  +
                </button>

                {menuOpen ? (
                  <div className="xwh-plus-pop" role="presentation">
                    <div className="xwh-plus-menu" role="menu">
                      <button
                        type="button"
                        role="menuitem"
                        className="xwh-plus-item"
                        onClick={() => fileRef.current?.click()}
                      >
                        <span className="xwh-plus-ico">
                          <IconClip />
                        </span>
                        <span className="xwh-plus-label">{zh ? "添加文件" : "Add files"}</span>
                      </button>

                      <button
                        type="button"
                        role="menuitem"
                        className={`xwh-plus-item${flyout === "skills" ? " on" : ""}`}
                        aria-haspopup="menu"
                        aria-expanded={flyout === "skills"}
                        onMouseEnter={() => setFlyout("skills")}
                        onFocus={() => setFlyout("skills")}
                        onClick={() => setFlyout("skills")}
                      >
                        <span className="xwh-plus-ico">
                          <IconSkill />
                        </span>
                        <span className="xwh-plus-label">{zh ? "技能" : "Skills"}</span>
                        <span className="xwh-plus-chev" aria-hidden>
                          ›
                        </span>
                      </button>

                      <button
                        type="button"
                        role="menuitem"
                        className={`xwh-plus-item${flyout === "connectors" ? " on" : ""}`}
                        onMouseEnter={() => setFlyout("connectors")}
                        onClick={() => setFlyout("connectors")}
                      >
                        <span className="xwh-plus-ico">
                          <IconPlug />
                        </span>
                        <span className="xwh-plus-label">{zh ? "连接器" : "Connectors"}</span>
                        <span className="xwh-plus-chev" aria-hidden>
                          ›
                        </span>
                      </button>

                      <button
                        type="button"
                        role="menuitem"
                        className={`xwh-plus-item${flyout === "experts" ? " on" : ""}`}
                        onMouseEnter={() => setFlyout("experts")}
                        onClick={() => setFlyout("experts")}
                      >
                        <span className="xwh-plus-ico">
                          <IconPerson />
                        </span>
                        <span className="xwh-plus-label">{zh ? "专家" : "Experts"}</span>
                        <span className="xwh-plus-chev" aria-hidden>
                          ›
                        </span>
                      </button>
                    </div>

                    {flyout === "skills" ? (
                      <div className="xwh-plus-submenu xwh-plus-submenu-skills" role="menu">
                        <label className="xwh-skill-search">
                          <IconSearch />
                          <input
                            type="search"
                            value={skillQuery}
                            onChange={(event) => setSkillQuery(event.target.value)}
                            placeholder={zh ? "搜索技能" : "Search skills"}
                            autoComplete="off"
                          />
                        </label>
                        <div className="xwh-skill-list">
                          {filteredSkills.map((skill) => {
                            const copy = zh ? skill.zh : skill.en;
                            return (
                              <button
                                key={skill.id}
                                type="button"
                                role="menuitem"
                                className="xwh-skill-row"
                                onClick={() => openSkill(skill.id)}
                              >
                                <span
                                  className="xwh-skill-badge"
                                  style={{ background: `${skill.tint}18`, color: skill.tint }}
                                  aria-hidden
                                >
                                  {SKILL_GLYPHS[skill.id] ?? "✦"}
                                </span>
                                <span className="xwh-skill-copy">
                                  <strong>{copy.name}</strong>
                                  <em>{copy.blurb}</em>
                                </span>
                                <code className="xwh-skill-slash">{skill.slash}</code>
                              </button>
                            );
                          })}
                          {filteredSkills.length === 0 ? (
                            <p className="xwh-plus-note">
                              {zh ? "没有匹配的技能。" : "No matching skills."}
                            </p>
                          ) : null}
                        </div>
                        <div className="xwh-skill-foot">
                          <button type="button" className="xwh-skill-foot-item">
                            <IconGrid />
                            <span>{zh ? "更多技能" : "More skills"}</span>
                          </button>
                          <button type="button" className="xwh-skill-foot-item">
                            <IconExternal />
                            <span>{zh ? "管理技能" : "Manage skills"}</span>
                          </button>
                        </div>
                      </div>
                    ) : null}

                    {flyout === "connectors" ? (
                      <div className="xwh-plus-submenu" role="menu">
                        <p className="xwh-plus-note">
                          {zh
                            ? "连接外部应用与数据源（演示占位）。"
                            : "Connect external apps and data sources (demo placeholder)."}
                        </p>
                      </div>
                    ) : null}

                    {flyout === "experts" ? (
                      <div className="xwh-plus-submenu" role="menu">
                        <p className="xwh-plus-note">
                          {zh
                            ? "访问专项 AI 专家或智能体（演示占位）。"
                            : "Access specialized AI experts or agents (demo placeholder)."}
                        </p>
                      </div>
                    ) : null}
                  </div>
                ) : null}
              </div>
              <div className="xwh-composer-right">
                <button type="button" className="xwh-chip">
                  {zh ? "默认权限" : "Default permissions"}
                </button>
                <button type="button" className="xwh-chip">
                  Auto Model
                </button>
                <button type="button" className="xwh-send" aria-label={zh ? "发送" : "Send"}>
                  ↑
                </button>
              </div>
            </div>
            {note ? <p className="xwh-note">{note}</p> : null}
          </div>

          <div className="xwh-foot-chips">
            <button type="button">{zh ? "本地" : "Local"}</button>
            <button type="button">{zh ? "选择工作空间" : "Select workspace"}</button>
          </div>
        </div>
      </main>
    </div>
  );
}
