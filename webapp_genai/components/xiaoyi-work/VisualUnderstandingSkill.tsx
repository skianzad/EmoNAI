"use client";

import { useEffect, useMemo, useState } from "react";
import { loadSegments, resetRoomEdits } from "@/lib/faceSegments";
import { renderLocal, type SegmentObject } from "@/lib/localEdit";
import { useLang } from "@/lib/i18n";
import { DESERT, SKY_MASK, SKY_PRESETS, replaceSky } from "@/lib/skyReplace";
import { SkillFrame } from "./SkillFrame";
import { VISUAL_SKILLS } from "./skills";

const HOME = "/scenes/living/armchair.jpg";
const HOME_COLORS = ["#c4a484", "#8b5a2b", "#d6d3d1", "#4b5563", "#059669", "#2563eb", "#f59e0b", "#ffffff"];

type Scene = "sky" | "home";

type Props = {
  onBack: () => void;
};

export function VisualUnderstandingSkill({ onBack }: Props) {
  const { lang } = useLang();
  const zh = lang === "zh";
  const skill = VISUAL_SKILLS.find((item) => item.id === "visual-understanding")!;
  const [scene, setScene] = useState<Scene>("sky");
  const [skyId, setSkyId] = useState("blue");
  const [skyZoom, setSkyZoom] = useState(1.2);
  const [skyPreview, setSkyPreview] = useState(DESERT);
  const [homeObjects, setHomeObjects] = useState<SegmentObject[]>([]);
  const [homeBackground, setHomeBackground] = useState<string | null>(null);
  const [homePreview, setHomePreview] = useState(HOME);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  const selected = useMemo(
    () => homeObjects.find((object) => object.id === selectedId) ?? null,
    [homeObjects, selectedId]
  );

  useEffect(() => {
    let cancel = false;
    setBusy(true);
    const preset = SKY_PRESETS.find((item) => item.id === skyId);
    replaceSky(DESERT, SKY_MASK, preset?.src || null, skyZoom)
      .then((url) => {
        if (!cancel) setSkyPreview(url);
      })
      .catch((error) => {
        if (!cancel) setStatus(error instanceof Error ? error.message : "Sky failed");
      })
      .finally(() => {
        if (!cancel) setBusy(false);
      });
    return () => {
      cancel = true;
    };
  }, [skyId, skyZoom]);

  useEffect(() => {
    let cancel = false;
    (async () => {
      setBusy(true);
      try {
        const saved = await loadSegments("room");
        if (cancel) return;
        if (saved?.objects.length) {
          const next = resetRoomEdits(saved.objects);
          setHomeObjects(next);
          setHomeBackground(saved.background);
          setSelectedId(next.find((object) => !object.hidden)?.id ?? next[0]?.id ?? null);
          setStatus(zh ? `已加载 ${next.length} 个家居物体` : `Loaded ${next.length} home objects`);
        } else {
          setHomeObjects([]);
          setHomePreview(HOME);
          setStatus(zh ? "未找到客厅分区缓存。" : "No living-room segment cache found.");
        }
      } catch (error) {
        if (!cancel) setStatus(error instanceof Error ? error.message : "Load failed");
      } finally {
        if (!cancel) setBusy(false);
      }
    })();
    return () => {
      cancel = true;
    };
  }, [zh]);

  useEffect(() => {
    if (scene !== "home" || homeObjects.length === 0) return;
    let cancel = false;
    setBusy(true);
    renderLocal(HOME, homeObjects, 0, homeBackground)
      .then((url) => {
        if (!cancel) setHomePreview(url);
      })
      .catch((error) => {
        if (!cancel) setStatus(error instanceof Error ? error.message : "Render failed");
      })
      .finally(() => {
        if (!cancel) setBusy(false);
      });
    return () => {
      cancel = true;
    };
  }, [scene, homeObjects, homeBackground]);

  function patchHome(id: string, change: Partial<SegmentObject>) {
    setHomeObjects((current) => current.map((object) => (object.id === id ? { ...object, ...change } : object)));
  }

  const preview = scene === "sky" ? skyPreview : homePreview;

  return (
    <SkillFrame skill={skill} onBack={onBack} wide>
      <div className="xws-embed xvu">
        <div className="xws-embed-card xvu-card">
          <div className="xvu-head">
            <div className="xvu-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                className={scene === "sky" ? "on" : ""}
                aria-selected={scene === "sky"}
                onClick={() => setScene("sky")}
              >
                {zh ? "天空" : "Sky"}
              </button>
              <button
                type="button"
                role="tab"
                className={scene === "home" ? "on" : ""}
                aria-selected={scene === "home"}
                onClick={() => setScene("home")}
              >
                {zh ? "家居装饰" : "Home decoration"}
              </button>
            </div>
            <p className="xvu-status">{busy ? (zh ? "更新中…" : "Updating…") : status}</p>
          </div>

          <div className="xvu-body">
            <div className="xvu-stage">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={preview} alt="" />
            </div>

            <aside className="xvu-side">
              {scene === "sky" ? (
                <>
                  <h2>{zh ? "替换天空" : "Replace sky"}</h2>
                  <p className="xvu-help">
                    {zh
                      ? "视觉理解先认出天空区域，再换上不同天气与时段。"
                      : "Vision finds the sky region, then you swap weather and time of day."}
                  </p>
                  <div className="xvu-skies">
                    {SKY_PRESETS.map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        className={skyId === preset.id ? "on" : ""}
                        onClick={() => setSkyId(preset.id)}
                      >
                        {preset.src ? (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img src={preset.src} alt="" />
                        ) : (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img src={DESERT} alt="" />
                        )}
                        <span>{zh ? preset.zh : preset.label}</span>
                      </button>
                    ))}
                  </div>
                  <label className="xvu-zoom">
                    <span>{zh ? "云层缩放" : "Cloud zoom"}</span>
                    <input
                      type="range"
                      min={1}
                      max={2.2}
                      step={0.05}
                      value={skyZoom}
                      onChange={(event) => setSkyZoom(Number(event.target.value))}
                    />
                    <em>{skyZoom.toFixed(2)}×</em>
                  </label>
                </>
              ) : (
                <>
                  <h2>{zh ? "家居物体" : "Home objects"}</h2>
                  <p className="xvu-help">
                    {zh
                      ? "理解客厅里的沙发、椅、灯、植物等，再改颜色或隐藏。"
                      : "Understand sofa, chairs, lamp, plants — then recolor or hide them."}
                  </p>
                  <ul className="xvu-objects">
                    {homeObjects
                      .filter((object) => !object.suggested)
                      .map((object) => (
                        <li key={object.id}>
                          <button
                            type="button"
                            className={selectedId === object.id ? "on" : ""}
                            onClick={() => setSelectedId(object.id)}
                          >
                            <strong>{object.name}</strong>
                            <span>
                              {object.hidden
                                ? zh
                                  ? "隐藏"
                                  : "Hidden"
                                : `${object.scale}%`}
                            </span>
                          </button>
                        </li>
                      ))}
                  </ul>
                  {selected ? (
                    <div className="xvu-edit">
                      <div className="xvu-edit-title">
                        <strong>{selected.name}</strong>
                        <button
                          type="button"
                          className="xvu-toggle"
                          onClick={() => patchHome(selected.id, { hidden: !selected.hidden })}
                        >
                          {selected.hidden
                            ? zh
                              ? "显示"
                              : "Show"
                            : zh
                              ? "隐藏"
                              : "Hide"}
                        </button>
                      </div>

                      <label className="xvu-slider">
                        <span>{zh ? "大小" : "Size"}</span>
                        <input
                          type="range"
                          min={40}
                          max={180}
                          step={5}
                          value={selected.scale}
                          disabled={Boolean(selected.hidden)}
                          onChange={(event) =>
                            patchHome(selected.id, { scale: Number(event.target.value) })
                          }
                        />
                        <em>{selected.scale}%</em>
                      </label>

                      <div className="xvu-color-block">
                        <div className="xvu-color-row">
                          <span>{zh ? "颜色" : "Color"}</span>
                          <input
                            type="color"
                            value={selected.tint && /^#[0-9a-fA-F]{6}$/.test(selected.tint) ? selected.tint : "#c4a484"}
                            disabled={Boolean(selected.hidden)}
                            aria-label={zh ? "自定义颜色" : "Custom color"}
                            onChange={(event) =>
                              patchHome(selected.id, {
                                tint: event.target.value.toUpperCase(),
                                cover: selected.cover ?? 0.55,
                              })
                            }
                          />
                          <button
                            type="button"
                            className={`xvu-reset${!selected.tint ? " on" : ""}`}
                            disabled={Boolean(selected.hidden)}
                            onClick={() => patchHome(selected.id, { tint: null, shade: 0 })}
                          >
                            {zh ? "原色" : "Original"}
                          </button>
                        </div>
                        <div className="xvu-swatches">
                          {HOME_COLORS.map((color) => (
                            <button
                              key={color}
                              type="button"
                              className={selected.tint === color ? "on" : ""}
                              style={{ background: color }}
                              disabled={Boolean(selected.hidden)}
                              aria-label={color}
                              onClick={() =>
                                patchHome(selected.id, {
                                  tint: color,
                                  cover: selected.cover ?? 0.55,
                                })
                              }
                            />
                          ))}
                        </div>
                      </div>

                      <label className="xvu-slider">
                        <span>{zh ? "着色强度" : "Color strength"}</span>
                        <input
                          type="range"
                          min={10}
                          max={100}
                          step={5}
                          value={Math.round((selected.cover ?? 0.55) * 100)}
                          disabled={Boolean(selected.hidden) || !selected.tint}
                          onChange={(event) =>
                            patchHome(selected.id, { cover: Number(event.target.value) / 100 })
                          }
                        />
                        <em>{Math.round((selected.cover ?? 0.55) * 100)}%</em>
                      </label>

                      <label className="xvu-slider">
                        <span>{zh ? "明暗" : "Shade"}</span>
                        <input
                          type="range"
                          min={-100}
                          max={100}
                          step={5}
                          value={Math.round((selected.shade || 0) * 100)}
                          disabled={Boolean(selected.hidden) || !selected.tint}
                          onChange={(event) =>
                            patchHome(selected.id, { shade: Number(event.target.value) / 100 })
                          }
                        />
                        <em>{Math.round((selected.shade || 0) * 100)}</em>
                      </label>
                    </div>
                  ) : null}
                </>
              )}
            </aside>
          </div>
        </div>
      </div>
    </SkillFrame>
  );
}
