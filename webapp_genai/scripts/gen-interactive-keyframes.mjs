import { readFileSync, writeFileSync, existsSync } from "fs";
import { resolve, dirname } from "path";
import { fileURLToPath } from "url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const envPath = resolve(root, "genai_image_editing/.env");
const env = Object.fromEntries(
  readFileSync(envPath, "utf8")
    .split("\n")
    .filter((line) => line && !line.startsWith("#") && line.includes("="))
    .map((line) => {
      const i = line.indexOf("=");
      return [line.slice(0, i).trim(), line.slice(i + 1).trim().replace(/^["']|["']$/g, "")];
    })
);

const apiKey = env.GEMINI_API_KEY;
const model = env.GEMINI_IMAGE_MODEL || "gemini-3.1-flash-image";
const fallback = env.GEMINI_IMAGE_FALLBACK_MODEL || "gemini-2.5-flash-image";
if (!apiKey) throw new Error("GEMINI_API_KEY missing");

const outDir = resolve(root, "public/xiaoyi-work/interactive");

function loadJpeg(path) {
  const buf = readFileSync(path);
  return { mime: "image/jpeg", data: buf.toString("base64"), bytes: buf };
}

async function nanoBanana(prompt, imageB64, mime, models = [model, fallback]) {
  let lastErr;
  for (const m of models) {
    for (const imageFirst of [true, false]) {
      for (const modalities of [["IMAGE"], ["TEXT", "IMAGE"]]) {
        try {
          const media = { inline_data: { mime_type: mime, data: imageB64 } };
          const parts = imageFirst ? [media, { text: prompt }] : [{ text: prompt }, media];
          const res = await fetch(
            `https://generativelanguage.googleapis.com/v1beta/models/${m}:generateContent?key=${apiKey}`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                contents: [{ parts }],
                generationConfig: { responseModalities: modalities, temperature: 0.4 },
              }),
              signal: AbortSignal.timeout(120_000),
            }
          );
          const text = await res.text();
          if (!res.ok) throw new Error(`${m} ${res.status}: ${text.slice(0, 200)}`);
          const json = JSON.parse(text);
          const outParts = json.candidates?.[0]?.content?.parts || [];
          for (const part of outParts) {
            const inline = part.inlineData || part.inline_data;
            if (inline?.data) {
              return {
                mime: inline.mimeType || inline.mime_type || "image/png",
                data: inline.data,
                model: m,
              };
            }
          }
          const finish = json.candidates?.[0]?.finishReason || json.promptFeedback?.blockReason || "no image";
          throw new Error(`${m} ${finish}`);
        } catch (err) {
          lastErr = err;
          console.warn("  retry:", err.message?.slice(0, 120));
        }
      }
    }
  }
  throw lastErr || new Error("Nano Banana failed");
}

function saveData(path, mime, data) {
  writeFileSync(path, Buffer.from(data, "base64"));
  console.log("saved", path, mime, Math.round(Buffer.byteLength(data, "base64") / 1024), "KB");
}

const fullUp = loadJpeg(resolve(outDir, "chef_knife_up.jpg"));
const regionUp = loadJpeg(resolve(outDir, "chef_knife_region_up.jpg"));

const fullPrompt = [
  "Edit this Airbnb-style kitchen ad photo.",
  "Keep the same man, kitchen, composition, lighting, text overlays, and collage style.",
  "ONLY change his right hand and chef knife pose:",
  "move the knife DOWN so the blade tip points into the cutting board / cucumber, mid-chop, wrist angled downward.",
  "Do not add a second knife. Do not draw cartoon overlays of the knife.",
  "Keep the floating cucumber collage props as they are.",
  "Return the full edited photograph.",
].join(" ");

const squarePrompt = [
  "Edit only this square crop of a chef chopping.",
  "Same man, same kitchen lighting and style.",
  "Change the knife pose to KNIFE DOWN: blade angled down into the board as if chopping,",
  "hand and wrist rotated for a downward chop. One knife only, photorealistic, no text.",
  "Return the edited square photograph.",
].join(" ");

const cukePrompt = [
  "Generate a single photorealistic cucumber round slice on a pure white background,",
  "top-down view, bright green skin ring, pale seeded interior, soft studio light,",
  "no shadow on background, no text, centered, square crop.",
].join(" ");

console.log("1) Nano Banana: full frame knife DOWN…");
const fullDown = await nanoBanana(fullPrompt, fullUp.data, fullUp.mime);
saveData(resolve(outDir, "chef_knife_down.png"), fullDown.mime, fullDown.data);

console.log("2) Nano Banana: square knife DOWN…");
const sqDown = await nanoBanana(squarePrompt, regionUp.data, regionUp.mime);
saveData(resolve(outDir, "chef_knife_region_down.png"), sqDown.mime, sqDown.data);

console.log("3) Nano Banana: cucumber slice prop…");
const cuke = await nanoBanana(
  cukePrompt,
  // tiny 1x1 white seed so image-edit models still accept; prefer text-only style via same API
  Buffer.from(
    // minimal JPEG
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAn/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIQAxAAAAGfAP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAQUCf//EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQMBAT8Bf//EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQIBAT8Bf//Z",
    "base64"
  ).toString("base64"),
  "image/jpeg",
  [model, fallback]
).catch(async (err) => {
  console.warn("cuke with seed failed, text-only…", err.message?.slice(0, 80));
  // text-only generateContent
  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${apiKey}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        contents: [{ parts: [{ text: cukePrompt }] }],
        generationConfig: { responseModalities: ["IMAGE"], temperature: 0.6 },
      }),
    }
  );
  const json = await res.json();
  if (!res.ok) throw new Error(JSON.stringify(json).slice(0, 200));
  const part = (json.candidates?.[0]?.content?.parts || []).find((p) => p.inlineData || p.inline_data);
  const inline = part?.inlineData || part?.inline_data;
  if (!inline?.data) throw new Error("no cuke");
  return { mime: inline.mimeType || inline.mime_type || "image/png", data: inline.data, model };
});
saveData(resolve(outDir, "cucumber_slice.png"), cuke.mime, cuke.data);

console.log("done via", fullDown.model);
