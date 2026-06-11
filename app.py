from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from flask import Flask, jsonify, render_template, request
from ollama import Client

app = Flask(__name__)
BASE_URL = "http://localhost:11434"
CONFIG_PATH = Path(__file__).parent / "retrieval_config.json"


def load_config() -> Dict[str, Any]:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"source_weights": [], "bonus_terms": []}

GERMAN_MONTHS = {
    1: "Januar", 2: "Februar", 3: "März", 4: "April",
    5: "Mai", 6: "Juni", 7: "Juli", 8: "August",
    9: "September", 10: "Oktober", 11: "November", 12: "Dezember",
}

STOPWORDS = {
    "der", "die", "das", "und", "oder", "ist", "sind", "war", "waren",
    "ein", "eine", "einer", "einem", "einen", "mit", "für", "von",
    "zu", "im", "in", "auf", "am", "an", "als", "auch", "es", "gab",
    "welche", "was", "wie", "diesen", "monat", "dem", "den", "des",
    "bei", "nach", "vor", "bis", "seit", "über", "unter", "durch",
    "haben", "hat", "hatte", "werden", "wird", "wurde", "nicht", "noch",
    "aber", "wenn", "dann", "dass", "weil", "denn", "nur", "schon",
}


# ── Datum-Auflösung ────────────────────────────────────────────────────────────

def resolve_relative_dates(question: str) -> str:
    """Ersetzt relative Zeitangaben durch konkrete Daten, damit Suche und LLM
    wissen, welcher Zeitraum gemeint ist."""
    today = date.today()
    month = GERMAN_MONTHS[today.month]
    replacements = {
        "diesen Monat": f"im {month} {today.year}",
        "diesem Monat": f"im {month} {today.year}",
        "dieses Jahr":  f"im Jahr {today.year}",
        "heute":        today.strftime("%d.%m.%Y"),
        "this month":   f"in {today.strftime('%B')} {today.year}",
    }
    resolved = question
    for old, new in replacements.items():
        resolved = resolved.replace(old, new)
    return resolved


# ── Websuche ───────────────────────────────────────────────────────────────────

def build_search_query(question: str) -> str:
    q = question.strip()
    if "windows 11" in q.lower():
        return f"{q} Microsoft Windows 11 latest changes update release notes"
    return q


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    with DDGS() as ddgs:
        for item in ddgs.text(
            query, region="de-de", safesearch="moderate", max_results=max_results
        ):
            url = item.get("href") or item.get("url") or ""
            if not url:
                continue
            results.append({
                "title": item.get("title", ""),
                "url": url,
                "snippet": item.get("body", ""),
            })
    return results


def fetch_page_text(url: str, max_chars: int = 12000) -> str:
    """Lädt eine Webseite und extrahiert bereinigten sichtbaren Text.
    12 000 Zeichen statt 2 500 – die Chunk-Selektion filtert danach."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; local-ai-websearch/1.0)"}
    try:
        response = requests.get(url, headers=headers, timeout=12)
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"[Fehler beim Abrufen der Seite: {exc}]"

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = re.sub(r"\s{2,}", " ", "\n".join(lines))
    return cleaned[:max_chars]


# ── Chunking & Relevanz ────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Zerlegt Text in überlappende Blöcke. overlap verhindert, dass
    relevante Informationen an Chunk-Grenzen zerrissen werden."""
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def tokenize(text: str) -> List[str]:
    return [
        w.lower()
        for w in re.findall(r"[a-zA-ZäöüÄÖÜß0-9\-]+", text)
        if len(w) > 2
    ]


def source_weight(url: str, config: Dict[str, Any]) -> int:
    """URL-Gewichtung aus retrieval_config.json – erstes passendes Pattern gewinnt."""
    u = url.lower()
    for pattern, weight in config.get("source_weights", []):
        if pattern in u:
            return weight
    return 0


def score_chunk(
    question: str, chunk: str, source_url: str = "", config: Dict[str, Any] = None
) -> int:
    """Keyword-Überschneidung + Quellen-Bonus + Begriff-Bonus aus Config."""
    cfg = config or {}
    question_terms = [t for t in tokenize(question) if t not in STOPWORDS]
    chunk_terms = Counter(tokenize(chunk))
    score = sum(chunk_terms.get(t, 0) for t in question_terms)
    score += source_weight(source_url, cfg)
    chunk_lower = chunk.lower()
    for term, weight in cfg.get("bonus_terms", []):
        if term.lower() in chunk_lower:
            score += weight
    return score


def normalize_for_dedupe(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9äöüß ]", "", text)
    return text[:500]


def dedupe_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Entfernt nahezu identische Chunks (häufig bei syndiziertem Content)."""
    seen: set = set()
    unique = []
    for chunk in chunks:
        fp = normalize_for_dedupe(chunk["text"])
        if fp not in seen:
            seen.add(fp)
            unique.append(chunk)
    return unique


def build_optimized_context(
    question: str,
    search_results: List[Dict[str, str]],
    max_total_chunks: int = 8,
    max_chunks_per_source: int = 2,
    config: Dict[str, Any] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Statt ganze Webseiten zu senden: lade mehr Text, zerlege in Chunks,
    bewerte Relevanz, dedupliziere und sende nur die besten Abschnitte.
    Gibt (context_string, retrieval_stats) zurück.
    """
    cfg = config or {}
    all_chunks: List[Dict[str, Any]] = []

    for result in search_results:
        page_text = fetch_page_text(result["url"])
        raw_chunks = chunk_text(page_text)

        scored = []
        for chunk in raw_chunks:
            s = score_chunk(question, chunk, source_url=result["url"], config=cfg)
            if s > 0:
                scored.append({
                    "score": s,
                    "title": result["title"],
                    "url": result["url"],
                    "text": chunk,
                })

        scored.sort(key=lambda x: x["score"], reverse=True)
        all_chunks.extend(scored[:max_chunks_per_source])

    total_before_dedupe = len(all_chunks)
    all_chunks = dedupe_chunks(all_chunks)
    total_after_dedupe = len(all_chunks)

    all_chunks.sort(key=lambda x: x["score"], reverse=True)
    selected = all_chunks[:max_total_chunks]

    context_parts = []
    for i, chunk in enumerate(selected, start=1):
        context_parts.append(
            f"[Quelle {i}]\n"
            f"Titel: {chunk['title']}\n"
            f"URL: {chunk['url']}\n"
            f"Relevanzscore: {chunk['score']}\n\n"
            f"Auszug:\n{chunk['text']}"
        )

    retrieval_stats = {
        "total_chunks_found":  total_before_dedupe,
        "chunks_after_dedupe": total_after_dedupe,
        "chunks_selected":     len(selected),
        "top_scores":          [c["score"] for c in selected],
    }

    return "\n\n".join(context_parts), retrieval_stats


# ── Ollama ─────────────────────────────────────────────────────────────────────

def _attr(obj: Any, key: str, default: Any = None) -> Any:
    """Holt einen Wert aus Pydantic-Objekt oder Dict (SDK-Kompatibilität)."""
    try:
        val = getattr(obj, key, None)
        if val is not None:
            return val
    except Exception:
        pass
    if hasattr(obj, "get"):
        return obj.get(key, default)
    return default


def ask_ollama(
    question: str,
    context: str,
    model: str,
    num_ctx: int = 8192,
    temperature: float = 0.2,
    num_predict: int = -1,
) -> Tuple[str, Dict[str, Any], str]:
    """Sendet Frage + Webkontext an Ollama. Gibt (antwort, statistik, prompt) zurück."""
    prompt = (
        "Du bist ein präziser deutschsprachiger Assistent.\n\n"
        "Beantworte die Frage ausschließlich anhand der folgenden Webquellen.\n"
        "Wenn die Quellen nicht ausreichen, sage das klar.\n"
        "Antworte auf Deutsch.\n"
        "Nenne am Ende die verwendeten Quellen mit Titel und URL.\n\n"
        f"Frage:\n{question}\n\n"
        f"Webquellen:\n{context}"
    )

    options: Dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }

    client = Client(host=BASE_URL)
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options=options,
            stream=False,
        )

        message = _attr(response, "message") or {}
        content = _attr(message, "content") or ""

        if not content.strip():
            content = "[Das Modell hat eine leere Antwort zurückgegeben.]"

        eval_count    = _attr(response, "eval_count") or 0
        eval_duration = _attr(response, "eval_duration") or 0
        tps = round(eval_count / (eval_duration / 1e9), 1) if eval_duration else None

        stats: Dict[str, Any] = {
            "model":              model,
            "num_ctx":            num_ctx,
            "temperature":        temperature,
            "num_predict":        num_predict,
            "prompt_eval_count":  _attr(response, "prompt_eval_count"),
            "eval_count":         eval_count,
            "eval_duration_ns":   eval_duration,
            "tokens_per_second":  tps,
            "total_duration_s":   round((_attr(response, "total_duration") or 0) / 1e9, 2),
            "load_duration_s":    round((_attr(response, "load_duration") or 0) / 1e9, 2),
            "done_reason":        _attr(response, "done_reason"),
            "prompt_chars":       len(prompt),
        }

        return content, stats, prompt

    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()


# ── Flask-Routen ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/models")
def get_models():
    try:
        client = Client(host=BASE_URL)
        result = client.list()
        models = sorted(m.model for m in result.models)
        return jsonify({"models": models})
    except Exception as exc:
        return jsonify({"error": str(exc), "models": []}), 500


@app.route("/api/query", methods=["POST"])
def query():
    data = request.get_json() or {}
    question         = (data.get("question") or "").strip()
    model            = (data.get("model") or "gemma4:12b").strip()
    max_results      = max(1, min(10, int(data.get("max_results") or 5)))
    num_ctx          = max(512, int(data.get("num_ctx") or 8192))
    temperature      = max(0.0, min(2.0, float(data.get("temperature") if data.get("temperature") is not None else 0.2)))
    num_predict      = int(data.get("num_predict") if data.get("num_predict") is not None else -1)
    max_total_chunks = max(1, min(20, int(data.get("max_total_chunks") or 8)))

    if not question:
        return jsonify({"error": "Keine Frage eingegeben."}), 400

    try:
        resolved_question = resolve_relative_dates(question)
        search_query      = build_search_query(resolved_question)
        sources           = web_search(search_query, max_results=max_results)

        if not sources:
            return jsonify({"error": "Keine Suchergebnisse gefunden."}), 400

        cfg = load_config()
        context, retrieval_stats = build_optimized_context(
            resolved_question, sources, max_total_chunks=max_total_chunks, config=cfg
        )

        if not context.strip():
            return jsonify({"error": "Kein verwertbarer Webseiteninhalt geladen."}), 400

        answer, stats, llm_prompt = ask_ollama(
            resolved_question, context, model, num_ctx, temperature, num_predict
        )

        stats["retrieval"] = retrieval_stats

        return jsonify({
            "search_query":      search_query,
            "resolved_question": resolved_question,
            "llm_prompt":        llm_prompt,
            "answer":            answer,
            "stats":             stats,
            "sources":           sources,
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/retrieval-config", methods=["GET"])
def get_retrieval_config():
    return jsonify(load_config())


@app.route("/api/retrieval-config", methods=["POST"])
def save_retrieval_config():
    data = request.get_json() or {}
    # Basisvalidierung: beide Schlüssel müssen Listen sein
    if not isinstance(data.get("source_weights"), list) or \
       not isinstance(data.get("bonus_terms"), list):
        return jsonify({"error": "Ungültiges Format."}), 400
    CONFIG_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
