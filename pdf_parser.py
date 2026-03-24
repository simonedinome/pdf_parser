"""
PDF → TXT Chunker for RAG
Provider: Google Gemini 2.5 Flash via Files API
Environment: GitHub Codespaces

Usage:
    python pdf_parser.py --input document.pdf [--output ./output]

Requirements:
    pip install google-genai
    export GOOGLE_API_KEY=your_key_here
"""

import os
import re
import sys
import json
import time
import argparse
import pathlib
import datetime

from google import genai
from google.genai import types as gtypes


# ── CONFIG ────────────────────────────────────────────────────

MODEL = "gemini-2.5-flash"
CHUNK_SEPARATOR = "=" * 80


# ── SYSTEM PROMPT ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise technical writer and document digitizer.

Your ONLY task is to extract and transcribe content EXACTLY as it appears in the document.

STRICT RULES — violation is not permitted:
1. Never infer, assume, or add information not explicitly visible in the document.
2. Never paraphrase or summarize unless the chunk type is explicitly "summary".
3. If text in an image or screenshot is partially illegible, write the legible part and mark the illegible part as [ILLEGGIBILE].
4. If you are uncertain about a word or value, write your best reading and append [INCERTO].
5. Tables must be reproduced with their exact values — no rounding, no omissions.
6. Screenshots and UI images must have their visible text transcribed verbatim, including button labels, field names, error messages, and any instructional text.
7. Do not add context, explanations, or commentary that is not present in the original document.
8. Preserve the original language of each section exactly as written."""


USER_PROMPT = """Analyze this PDF document in full — every page, every image, every table, every screenshot.

Return ONLY a valid JSON object with no markdown, no backticks, no preamble.

JSON structure:

{
  "title": "Document title as it appears on the cover or first page",
  "language": "it | en | mixed",
  "total_pages": <integer>,
  "chunks": [
    {
      "id": <integer, sequential from 1>,
      "page": <page number where this chunk starts>,
      "type": "text | table | image | screenshot | heading | list",
      "title": "Short descriptive title (max 10 words) that identifies this chunk content",
      "content": "Full verbatim transcription of the chunk content",
      "has_uncertainty": <true | false>,
      "uncertainty_notes": "Brief note on what was uncertain or illegible, empty string if none"
    }
  ]
}

CHUNKING RULES:
- Each chunk must be semantically self-contained (a reader should understand it without the surrounding chunks).
- Split by semantic unit: one heading + its body text = one chunk; one table = one chunk; one screenshot with its caption = one chunk.
- Do NOT merge unrelated sections into one chunk.
- Do NOT split a single coherent section across multiple chunks unless it exceeds ~800 words.
- For screenshots or UI images: transcribe ALL visible text — labels, instructions, button text, field names, values shown.
- For tables: reproduce every row and column using pipe-separated format: | Col1 | Col2 | Col3 |
- Include ALL pages. Do not skip pages that appear blank or decorative — mark them as type "text" with content "Pagina vuota" or "Empty page"."""


# ── LOGGER ────────────────────────────────────────────────────

LOG_LINES: list[str] = []

def log(level: str, message: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{level.upper()}] {message}"
    LOG_LINES.append(line)
    if level in ("error", "warning"):
        print(f"\n{'❌' if level == 'error' else '⚠️ '} {message}", file=sys.stderr)

def progress(pct: int, message: str) -> None:
    bar_len = 30
    filled = int(bar_len * pct / 100)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"\r[{bar}] {pct:3d}%  {message}", end="", flush=True)
    if pct == 100:
        print()
    log("info", f"{pct}% — {message}")


# ── HELPERS ───────────────────────────────────────────────────

def clean_json_response(raw: str) -> str:
    """Remove markdown fences that models sometimes add despite instructions."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def build_txt_output(data: dict) -> str:
    """
    Serialize parsed JSON into a .txt file optimized for RAG chunking.
    Chunks are separated by a fixed separator string easy to split on.
    Each chunk header carries metadata so the retriever has context.
    """
    lines: list[str] = []

    # Document header
    lines.append(f"DOCUMENTO: {data.get('title', 'N/D')}")
    lines.append(f"LINGUA: {data.get('language', 'N/D').upper()}")
    lines.append(f"PAGINE TOTALI: {data.get('total_pages', 'N/D')}")
    lines.append(f"DATA ELABORAZIONE: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"MODELLO: {MODEL}")
    lines.append("")
    lines.append(CHUNK_SEPARATOR)
    lines.append("")

    for chunk in data.get("chunks", []):
        chunk_id    = chunk.get("id", "?")
        chunk_type  = chunk.get("type", "text").upper()
        chunk_page  = chunk.get("page", "?")
        chunk_title = chunk.get("title", "")
        content     = chunk.get("content", "").strip()
        has_unc     = chunk.get("has_uncertainty", False)
        unc_notes   = chunk.get("uncertainty_notes", "")

        lines.append(f"## [{chunk_id}] {chunk_title}")
        lines.append(f"TIPO: {chunk_type}")
        lines.append(f"PAGINA: {chunk_page}")
        if has_unc and unc_notes:
            lines.append(f"NOTE INCERTEZZA: {unc_notes}")
        lines.append("")
        lines.append(content)
        lines.append("")
        lines.append(CHUNK_SEPARATOR)
        lines.append("")

    return "\n".join(lines)


# ── MAIN ──────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse a PDF into RAG-ready .txt chunks using Gemini 2.5 Flash"
    )
    parser.add_argument("--input",  required=True, help="Path to input PDF file")
    parser.add_argument("--output", default="./output", help="Output directory (default: ./output)")
    args = parser.parse_args()

    pdf_path = pathlib.Path(args.input).resolve()
    if not pdf_path.exists():
        print(f"❌ File non trovato: {pdf_path}")
        sys.exit(1)
    if pdf_path.suffix.lower() != ".pdf":
        print(f"❌ Il file deve essere un PDF: {pdf_path}")
        sys.exit(1)

    output_dir = pathlib.Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = pdf_path.stem

    # ── API key ──────────────────────────────────────────────

    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        api_key = input("Inserisci la tua GOOGLE_API_KEY: ").strip()
    if not api_key:
        print("❌ API key mancante.")
        sys.exit(1)

    log("info", f"Modello: {MODEL}")
    log("info", f"Input: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    log("info", f"Output dir: {output_dir}")

    client = genai.Client(api_key=api_key)

    # ── Upload PDF ───────────────────────────────────────────

    progress(5, "Upload PDF su Google Files API...")

    pdf_file = client.files.upload(
        file=pdf_path,
        config=gtypes.UploadFileConfig(
            display_name=pdf_path.name,
            mime_type="application/pdf",
        ),
    )
    log("info", f"File caricato: {pdf_file.name} | URI: {pdf_file.uri}")

    progress(15, "Attesa elaborazione file...")

    while pdf_file.state.name == "PROCESSING":
        time.sleep(3)
        pdf_file = client.files.get(name=pdf_file.name)

    if pdf_file.state.name == "FAILED":
        log("error", f"Files API processing fallito: {pdf_file.state}")
        sys.exit(1)

    log("info", "File pronto su Files API")

    # ── Gemini call ──────────────────────────────────────────

    progress(25, "Invio richiesta a Gemini...")

    t_start = time.time()

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            gtypes.Content(parts=[
                gtypes.Part(file_data=gtypes.FileData(
                    file_uri=pdf_file.uri,
                    mime_type="application/pdf",
                )),
                gtypes.Part(text=USER_PROMPT),
            ]),
        ],
        config=gtypes.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
        ),
    )

    t_api = time.time() - t_start
    raw_json      = response.text
    input_tokens  = response.usage_metadata.prompt_token_count
    output_tokens = response.usage_metadata.candidates_token_count
    real_cost     = (input_tokens / 1_000_000 * 0.30) + (output_tokens / 1_000_000 * 2.50)

    log("info", f"Risposta ricevuta in {t_api:.1f}s | input: {input_tokens:,} tok | output: {output_tokens:,} tok | costo: ${real_cost:.4f}")

    # Cleanup file remoto
    client.files.delete(name=pdf_file.name)
    log("info", "File rimosso da Google Files API")

    progress(60, "Risposta ricevuta — parsing JSON...")

    # ── JSON parsing ─────────────────────────────────────────

    cleaned = clean_json_response(raw_json)

    raw_path = output_dir / f"{stem}_raw.json"
    raw_path.write_text(raw_json, encoding="utf-8")
    log("info", f"JSON grezzo salvato: {raw_path}")

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        log("error", f"JSON non valido: {e}")
        print(f"\n❌ Il modello non ha restituito JSON valido.")
        print(f"   JSON grezzo salvato in: {raw_path}")
        print(f"   Errore: {e}")
        sys.exit(1)

    n_chunks      = len(data.get("chunks", []))
    n_uncertain   = sum(1 for c in data.get("chunks", []) if c.get("has_uncertainty"))
    log("info", f"Chunk estratti: {n_chunks} | Con incertezze: {n_uncertain}")

    progress(80, "JSON valido — generazione .txt...")

    # ── Write .txt ───────────────────────────────────────────

    txt_content = build_txt_output(data)
    txt_path    = output_dir / f"{stem}_chunks.txt"
    txt_path.write_text(txt_content, encoding="utf-8")
    log("info", f"chunks.txt generato: {txt_path}")

    progress(93, "Scrittura log...")

    # ── Write log ────────────────────────────────────────────

    log_header  = f"LOG ELABORAZIONE — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    log_header += "=" * 60 + "\n\n"
    log_path    = output_dir / f"{stem}_log.txt"
    log_path.write_text(log_header + "\n".join(LOG_LINES), encoding="utf-8")

    progress(100, "Completato!")

    # ── Summary ──────────────────────────────────────────────

    print("\n" + "=" * 50)
    print("📋 RIEPILOGO")
    print("=" * 50)
    print(f"  📄 Input:              {pdf_path.name}")
    print(f"  🤖 Modello:            {MODEL}")
    print(f"  🌐 Lingua rilevata:    {data.get('language', 'N/D').upper()}")
    print(f"  📑 Pagine totali:      {data.get('total_pages', 'N/D')}")
    print(f"  🧩 Chunk estratti:     {n_chunks}")
    print(f"  ⚠️  Chunk con incertezze: {n_uncertain}")
    print(f"  📊 Token input:        {input_tokens:,}")
    print(f"  📊 Token output:       {output_tokens:,}")
    print(f"  💰 Costo reale:        ${real_cost:.4f} USD")
    print(f"  ⏱  Durata API:         {t_api:.1f}s")
    print("=" * 50)
    print(f"\n📁 Output:")
    print(f"   {txt_path}")
    print(f"   {raw_path}")
    print(f"   {log_path}")


if __name__ == "__main__":
    main()
