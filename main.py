import argparse
import subprocess
import tempfile
import os
import sys
import re
import json
from dataclasses import dataclass
from typing import Dict, List, Iterable
from pathlib import Path

import requests
from faster_whisper import WhisperModel

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
VIDEO_EXTS_DEFAULT = [".mp4", ".mov", ".mkv", ".m4v", ".webm"]

@dataclass
class Segment:
    start: float
    end: float
    text: str

@dataclass
class Transcript:
    language: str
    segments: List[Segment]
    text: str

def run_ffmpeg_extract_audio(video_path: str, out_wav: str, sample_rate: int = 16000) -> None:
    cmd = ["ffmpeg","-y","-i", video_path, "-vn","-ac","1","-ar",str(sample_rate),"-f","wav", out_wav]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

def transcribe(audio_path: str, size: str, compute: str) -> Transcript:
    model = WhisperModel(size, device="auto", compute_type=compute)
    seg_iter, info = model.transcribe(audio_path, vad_filter=True)
    segs = []
    all_parts = []
    for s in seg_iter:
        t = s.text.strip()
        segs.append(Segment(float(s.start), float(s.end), t))
        all_parts.append(t)
    return Transcript(language=getattr(info, "language", "unknown"),
                      segments=segs,
                      text=" ".join(all_parts).strip())

JUDGE_TEMPLATE = """You are a strict short-form content judge for TikTok/Reels/Shorts.
Decide if the clip below is a good stand-alone short for a cold audience.

Return ONLY valid JSON with this schema:
{
  "is_short_worthy": true|false,
  "category": "content|ad|filler|other",
  "score": 0-100,                        // performance prediction
  "verdict": "viral-ready|above average|needs work|unlikely",
  "reasons": ["3-6 concise bullets"],
  "improvement_ideas": ["up to 5 small, surgical edits"]
}

Signal guide (be decisive):
- HOOK in first 0-3s (pattern interrupt, curiosity gap, bold specificity)
- CLARITY (understandable without prior context)
- DENSITY (new reward every ~2–4s; minimal filler)
- NOVELTY/EMOTION/UTILITY
- AVOID disallowed/flag-bait
- ADS/FILLER should be marked as not short-worthy unless unusually compelling.

FIRST_30_SECONDS:
{first30}

FULL_TRANSCRIPT (may be truncated):
{full_text}
"""

def render_segments(segments: List[Segment]) -> str:
    return "\n".join([f"[{s.start:.2f}–{s.end:.2f}] {s.text}" for s in segments])

def call_ollama(prompt: str, model: str, temperature: float = 0.2, max_tokens: int = 700) -> dict:
    data = {
        "model": model,
        "prompt": prompt,
        "options": {"temperature": temperature, "num_predict": max_tokens},
        "stream": False,
        "format": "json"
    }
    r = requests.post(OLLAMA_URL, json=data, timeout=180)
    r.raise_for_status()
    txt = r.json().get("response", "").strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        import re
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m: raise
        return json.loads(m.group(0))

def label(score: float) -> str:
    if score >= 80: return "viral-ready"
    if score >= 60: return "above average"
    if score >= 40: return "needs work"
    return "unlikely"

def iter_videos(folder: Path, extensions: List[str]) -> Iterable[Path]:
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in [e.lower() for e in extensions]:
            yield p

def main():
    ap = argparse.ArgumentParser(description="Transcribe all videos in a folder and write an aggregated LLM-judged report.")
    ap.add_argument("folder", help="Folder of video clips")
    ap.add_argument("--per-file-transcripts", action="store_true", help="Also write <video>.transcript.txt for each clip")
    ap.add_argument("--aggregate-file", default="shorts_report.txt", help="Single text report filename (written to the folder)")
    ap.add_argument("--whisper-size", default="base")
    ap.add_argument("--whisper-compute", default="auto")
    ap.add_argument("--model", default="llama3.1:8b", help="Ollama model for judgement")
    ap.add_argument("--no-judge", action="store_true", help="Skip LLM judgement (transcribe only)")
    ap.add_argument("--extensions", default=",".join(VIDEO_EXTS_DEFAULT))
    ap.add_argument("--max-transcript-chars", type=int, default=4000)
    args = ap.parse_args()

    folder = Path(args.folder).resolve()
    if not folder.exists() or not folder.is_dir():
        print(f"Folder not found: {folder}", file=sys.stderr); sys.exit(2)

    exts = [e.strip() for e in args.extensions.split(",") if e.strip()]
    results = []

    for vid in iter_videos(folder, exts):
        print(f"-> {vid.name}")
        try:
            with tempfile.TemporaryDirectory() as td:
                wav = Path(td)/"mono16k.wav"
                run_ffmpeg_extract_audio(str(vid), str(wav), sample_rate=16000)
                tr = transcribe(str(wav), size=args.whisper_size, compute=args.whisper_compute)

            # Save per-file transcript if requested
            transcript_path = ""
            if args.per_file_transcripts:
                transcript_path = str(vid.with_suffix(".transcript.txt"))
                with open(transcript_path, "w", encoding="utf-8") as tf:
                    tf.write(tr.text)

            judge = None
            if not args.no-judge:
                first30 = [s for s in tr.segments if s.end <= 30.0]
                prompt = JUDGE_TEMPLATE.format(
                    first30=render_segments(first30) or "(no content in first 30s)",
                    full_text=tr.text[:args.max_transcript_chars]
                )
                try:
                    judge = call_ollama(prompt, model=args.model, temperature=0.15, max_tokens=800)
                except Exception as e:
                    judge = {"error": str(e)}

            results.append({
                "file": vid.name,
                "language": tr.language,
                "transcript_path": transcript_path,
                "transcript_chars": len(tr.text),
                "judge": judge
            })

        except subprocess.CalledProcessError as e:
            results.append({"file": vid.name, "error": f"FFmpeg error {e}"})
        except Exception as e:
            results.append({"file": vid.name, "error": str(e)})

    # Write single aggregate file
    agg_path = folder / args.aggregate_file
    with open(agg_path, "w", encoding="utf-8") as f:
        f.write("Shorts Aggregate Report\n")
        f.write(f"Folder: {folder}\n")
        f.write(f"Model: {args.model}   Whisper: {args.whisper_size}/{args.whisper_compute}\n\n")
        for r in results:
            f.write(f"=== {r['file']} ===\n")
            if "error" in r:
                f.write(f"ERROR: {r['error']}\n\n"); continue
            f.write(f"Language: {r['language']}  Transcript length: {r['transcript_chars']} chars\n")
            if r.get("transcript_path"):
                f.write(f"Transcript file: {r['transcript_path']}\n")
            if r["judge"] is None:
                f.write("Judgement: (skipped)\n\n"); continue
            if isinstance(r["judge"], dict) and r["judge"].get("error"):
                f.write(f"Judgement ERROR: {r['judge']['error']}\n\n"); continue

            j = r["judge"]
            is_short = j.get("is_short_worthy")
            cat = j.get("category","")
            score = j.get("score", 0.0)
            verdict = j.get("verdict") or label(float(score) if isinstance(score,(int,float)) else 0.0)
            reasons = j.get("reasons", [])
            ideas = j.get("improvement_ideas", [])

            f.write(f"Short-worthy: {is_short}   Category: {cat}\n")
            f.write(f"Score: {score}   Verdict: {verdict}\n")
            if reasons:
                f.write("Reasons:\n")
                for r2 in reasons:
                    f.write(f" - {r2}\n")
            if ideas:
                f.write("Improvements:\n")
                for i2 in ideas:
                    f.write(f" - {i2}\n")
            f.write("\n")

    # Also write a machine-readable JSON alongside the aggregate
    json_path = folder / (Path(args.aggregate_file).stem + ".json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(results, jf, ensure_ascii=False, indent=2)

    print(f"\nWrote:\n - {agg_path}\n - {json_path}\nDone.")

if __name__ == "__main__":
    main()
