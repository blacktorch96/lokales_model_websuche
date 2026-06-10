from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from flask import Flask, jsonify, render_template, request
from ollama import Client

app = Flask(__name__)
BASE_URL = "http://localhost:11434"


def build_search_query(question: str) -> str:
    q = question.strip()
    if "windows 11" in q.lower():
        return f"{q} Microsoft Windows 11 latest changes update release notes"
    return q


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    with DDGS() as ddgs:
        for item in ddgs.text(
            query,
            region="de-de",
            safesearch="moderate",
            max_results=max_results,
        ):
            url = item.get("href") or item.get("url") or ""
            if not url:
                continue
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": url,
                    "snippet": item.get("body", ""),
                }
            )
    return results


def fetch_page_text(url: str, max_chars: int = 2500) -> str:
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


def build_context(search_results: List[Dict[str, str]]) -> str:
    parts = []
    for i, result in enumerate(search_results, start=1):
        page_text = fetch_page_text(result["url"])
        parts.append(
            f"Quelle {i}\n"
            f"Titel: {result['title']}\n"
            f"URL: {result['url']}\n"
            f"Suchausschnitt: {result['snippet']}\n\n"
            f"Seiteninhalt:\n{page_text}"
        )
    return "\n\n".join(parts)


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

    # num_predict=-1 bedeutet: kein Limit (Ollama-Standard)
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

        # Inhalt kompatibel mit älteren (dict) und neueren (pydantic) SDK-Versionen
        message = _attr(response, "message") or {}
        content = _attr(message, "content") or ""

        if not content.strip():
            content = "[Das Modell hat eine leere Antwort zurückgegeben.]"

        eval_count = _attr(response, "eval_count") or 0
        eval_duration = _attr(response, "eval_duration") or 0
        tps = round(eval_count / (eval_duration / 1e9), 1) if eval_duration else None

        stats: Dict[str, Any] = {
            "model": model,
            "num_ctx": num_ctx,
            "temperature": temperature,
            "num_predict": num_predict,
            "prompt_eval_count": _attr(response, "prompt_eval_count"),
            "eval_count": eval_count,
            "eval_duration_ns": eval_duration,
            "tokens_per_second": tps,
            "total_duration_s": round((_attr(response, "total_duration") or 0) / 1e9, 2),
            "load_duration_s": round((_attr(response, "load_duration") or 0) / 1e9, 2),
            "done_reason": _attr(response, "done_reason"),
            "prompt_chars": len(prompt),
        }

        return content, stats, prompt

    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()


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
    question = (data.get("question") or "").strip()
    model = (data.get("model") or "gemma4:12b").strip()
    max_results = max(1, min(10, int(data.get("max_results") or 3)))
    num_ctx = max(512, int(data.get("num_ctx") or 8192))
    temperature = max(0.0, min(2.0, float(data.get("temperature") if data.get("temperature") is not None else 0.2)))
    num_predict = int(data.get("num_predict") if data.get("num_predict") is not None else -1)

    if not question:
        return jsonify({"error": "Keine Frage eingegeben."}), 400

    try:
        search_query = build_search_query(question)
        sources = web_search(search_query, max_results=max_results)

        if not sources:
            return jsonify({"error": "Keine Suchergebnisse gefunden."}), 400

        context = build_context(sources)

        if not context.strip():
            return jsonify({"error": "Kein verwertbarer Webseiteninhalt geladen."}), 400

        answer, stats, llm_prompt = ask_ollama(
            question, context, model, num_ctx, temperature, num_predict
        )

        return jsonify(
            {
                "search_query": search_query,
                "llm_prompt": llm_prompt,
                "answer": answer,
                "stats": stats,
                "sources": sources,
            }
        )

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
