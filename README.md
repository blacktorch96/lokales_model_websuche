# Lokale KI Websuche

Lernprojekt zur programmatischen Nutzung von lokalen LLMs. Eine Frage wird per DuckDuckGo-Suche mit aktuellem Webinhalt angereichert und dann an ein lokales Sprachmodell via Ollama geschickt. Die Web-Oberfläche macht jeden Schritt der Pipeline sichtbar.

## Was das Projekt zeigt

- Wie ein **Retrieval-Augmented Generation (RAG)**-Ablauf in der Praxis aussieht
- Wie ein **Prompt** aus Webinhalten zusammengebaut wird und wie groß er wirklich ist
- Welche **Ollama-Parameter** (`temperature`, `num_ctx`, `num_predict`) was bewirken
- Was die **Token-Statistiken** der API bedeuten (`prompt_eval_count`, `eval_count`, `tokens/s`, `done_reason`)

## Pipeline

```
Nutzerfrage
    │
    ▼
build_search_query()       → optimiert die Frage für eine Websuchmaschine
    │
    ▼
web_search() via DDGS      → DuckDuckGo liefert Titel, URL, Snippet
    │
    ▼
fetch_page_text()          → lädt jede Seite, extrahiert sichtbaren Text
    │
    ▼
build_context()            → fasst alle Quellen zu einem Kontext-Block zusammen
    │
    ▼
ask_ollama()               → baut den finalen Prompt und sendet ihn an Ollama
    │
    ▼
Antwort + Statistik
```

## Voraussetzungen

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (Paketmanager)
- [Ollama](https://ollama.com/) lokal installiert und gestartet (`http://localhost:11434`)
- Mindestens ein Modell geladen, z. B.:
  ```
  ollama pull gemma4:12b
  ```

## Installation

```bash
uv sync
```

## Starten

```bash
# Flask-Weboberfläche (empfohlen)
uv run python app.py
```

Dann im Browser: `http://localhost:5000`

```bash
# Alternativ: CLI-Version (ohne UI)
uv run python websearch_ollama.py
```

## Oberfläche

| Panel | Inhalt |
|---|---|
| **1 – Suchquery** | Die an DuckDuckGo gesendete Suchanfrage |
| **Quellen** | Gefundene Seiten mit verlinkter URL |
| **2 – Prompt an LLM** | Vollständiger Prompt inkl. aller Webinhalte — zeigt, was das Modell wirklich bekommt |
| **3 – Antwort** | Ausgabe des Modells |
| **4 – Statistik** | Token-Zahlen, Laufzeiten und gesetzte Parameter (Hover zeigt den API-Feldnamen) |

### Einstellbare Parameter

| Feld | API-Name | Bedeutung |
|---|---|---|
| Modell | `model` | Welches Ollama-Modell verwendet wird |
| Suchergebnisse | — | Anzahl der Webseiten, die in den Kontext fließen |
| Kontextlänge | `num_ctx` | Maximales Tokenfenster des Modells; bei Überschreitung wird der Prompt abgeschnitten |
| Temperature | `temperature` | 0 = deterministisch/faktisch, 2 = sehr kreativ/variabel |
| Max. Tokens | `num_predict` | Maximale Ausgabelänge; `-1` = kein Limit. Wenn überschritten: `done_reason: length` |

## Projektstruktur

```
app.py                  Flask-Backend + gesamte Pipeline-Logik
templates/
  index.html            Web-Oberfläche (kein JS-Framework, reines HTML/CSS/JS)
websearch_ollama.py     Original-CLI-Version
pyproject.toml          Abhängigkeiten (uv)
```

## Abhängigkeiten

| Paket | Zweck |
|---|---|
| `ollama` | Python-Client für die Ollama-REST-API |
| `ddgs` | DuckDuckGo-Suche ohne API-Key |
| `requests` + `beautifulsoup4` | Webseiten laden und Text extrahieren |
| `flask` | Web-Server für die Oberfläche |
