from __future__ import annotations

import re
import textwrap
from typing import List, Dict, Any

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from ollama import Client


MODEL = "gemma4:12b"
BASE_URL = "http://localhost:11434"


def build_search_query(question: str) -> str:
    """
    Verbessert kurze/deutsche Suchfragen für Websuche.
    Entfernt Fragewörter nicht komplett, sondern ergänzt klare Suchbegriffe.
    """
    q = question.strip()

    # Für Windows-Fragen gezielt robuster machen
    if "windows 11" in q.lower():
        return f"{q} Microsoft Windows 11 latest changes update release notes"

    return q


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """
    Führt eine Websuche über DDGS aus.
    region='de-de' verbessert deutsche Suchergebnisse.
    """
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
    """
    Lädt eine Webseite und extrahiert sichtbaren Text.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; local-ai-websearch/1.0)"
    }

    try:
        response = requests.get(url, headers=headers, timeout=12)
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"[Fehler beim Abrufen der Seite: {exc}]"

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]

    cleaned_text = "\n".join(lines)

    # Mehrfach-Leerzeichen reduzieren
    cleaned_text = re.sub(r"\s{2,}", " ", cleaned_text)

    return cleaned_text[:max_chars]


def build_context(search_results: List[Dict[str, str]]) -> str:
    """
    Baut aus Suchergebnissen und Webseiteninhalten einen Quellenkontext.
    """
    context_parts = []

    for index, result in enumerate(search_results, start=1):
        page_text = fetch_page_text(result["url"])

        context_parts.append(
            f"""
Quelle {index}
Titel: {result["title"]}
URL: {result["url"]}
Suchausschnitt: {result["snippet"]}

Seiteninhalt:
{page_text}
"""
        )

    return "\n\n".join(context_parts)


def ask_ollama(question: str, context: str) -> str:
    """
    Sendet Frage + Webkontext an Ollama.
    Nutzt try/finally, damit die Verbindung sauber geschlossen wird.
    """
    client = Client(host=BASE_URL)

    prompt = f"""
Du bist ein präziser deutschsprachiger Assistent.

Beantworte die Frage ausschließlich anhand der folgenden Webquellen.
Wenn die Quellen nicht ausreichen, sage das klar.
Antworte auf Deutsch.
Nenne am Ende die verwendeten Quellen mit Titel und URL.

Frage:
{question}

Webquellen:
{context}
"""

    try:
        response: Dict[str, Any] = client.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            options={
                "temperature": 0.2,
                "num_ctx": 8192,
            },
            stream=False,
        )

        if True:
            print("\nDEBUG Ollama:")
            print("done:", response.get("done"))
            print("done_reason:", response.get("done_reason"))
            print("total_duration:", response.get("total_duration"))
            print("load_duration:", response.get("load_duration"))
            print("prompt_eval_count:", response.get("prompt_eval_count"))
            print("eval_count:", response.get("eval_count"))
            print("message:", response.get("message"))

        message = response.get("message", {})
        content = message.get("content", "")

        if not content.strip():
            return "[Das Modell hat eine leere Antwort zurückgegeben.]"

        return content

    finally:
        # Funktioniert mit neueren ollama-python-Versionen.
        # Falls deine Version close() noch nicht kennt, wird der Fehler ignoriert.
        close_method = getattr(client, "close", None)
        if callable(close_method):
            close_method()


def main() -> None:
    question = input("Frage: ").strip()

    if not question:
        print("Keine Frage eingegeben.")
        return

    search_query = build_search_query(question)

    print("\nSuchquery:")
    print(search_query)

    print("\nSuche im Web...\n")
    results = web_search(search_query, max_results=1)

    if not results:
        print("Keine Suchergebnisse gefunden.")
        return

    print("Gefundene Quellen:")
    for result in results:
        print(f"- {result['title']}")
        print(f"  {result['url']}")

    print("\nLade Webseiten und erstelle Kontext...\n")
    context = build_context(results)

    if not context.strip():
        print("Kein verwertbarer Webseiteninhalt geladen.")
        return

    print("Frage lokales Modell...\n")
    print(f"Prompt-Länge Zeichen: {len(context)}")
    answer = ask_ollama(question, context)

    print("=" * 80)
    print(textwrap.fill(answer, width=100))
    print("=" * 80)


if __name__ == "__main__":
    main()