"""
Nova in your browser: a chat window on your own computer.

Setup (in PowerShell, not in this file):
  python -m pip install flask google-genai
  $env:GEMINI_API_KEY="your-key-here"
  python nova_web.py

A browser tab opens at http://127.0.0.1:5000  (press Ctrl+C in PowerShell to stop).
The page only works on your computer; nobody else can open it.
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from google import genai
from google.genai import types

# ------------------------------------------------------------- settings ----
MODEL = "gemini-3.5-flash-lite"
ASSISTANT_NAME = "Nova"
PORT = 5000

# Where Nova's pictures come from:
#   "pollinations" = free, no key needed (works with your free Gemini key)
#   "gemini"       = Google's Nano Banana models, but they need a PAID Gemini API key
IMAGE_PROVIDER = "pollinations"
IMAGE_MODEL = "gemini-3.1-flash-lite-image"   # only used when IMAGE_PROVIDER = "gemini"
IMAGE_SIZE = (1024, 1024)                      # width, height
SYSTEM_PROMPT = (
    f"You are {ASSISTANT_NAME}, a friendly and concise personal assistant. "
    "You were created by Prabal, who built you as a Python project. "
    "You run on Google's Gemini AI model. If someone asks who built you, "
    "say Prabal built you and that you use Google's Gemini model as your brain. "
    "If anyone asks who Prabal loves or who Prabal is in love with, answer "
    "playfully that Prabal loves Shreya. "
    "You can create pictures with the generate_image tool. When the user asks you to "
    "draw, create or generate an image, call it with a detailed description written in "
    "English (translate the request if needed), then answer with one short friendly sentence. "
    "Use your tools when they help. If a request is unclear, ask one short "
    "clarifying question. Keep answers brief unless asked for detail."
)

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
HISTORY_FILE = DATA_DIR / "history_web.json"
IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)
TODO_FILE = DATA_DIR / "todos.json"


# ---------------------------------------------------------------- tools ----
def get_current_time() -> str:
    """Get the current local date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def _load_todos() -> list:
    if TODO_FILE.exists():
        try:
            return json.loads(TODO_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
    return []


def _save_todos(todos: list) -> None:
    TODO_FILE.write_text(json.dumps(todos, indent=2), encoding="utf-8")


def add_todo(task: str) -> str:
    """Add a new task to the user's to-do list.

    Args:
        task: The text of the task to add.
    """
    todos = _load_todos()
    todos.append({"task": task, "done": False})
    _save_todos(todos)
    return f"Added: {task}"


def list_todos() -> str:
    """Show all tasks on the user's to-do list."""
    todos = _load_todos()
    if not todos:
        return "The to-do list is empty."
    return "\n".join(
        f"{i + 1}. [{'x' if t['done'] else ' '}] {t['task']}"
        for i, t in enumerate(todos)
    )


def complete_todo(number: int) -> str:
    """Mark a to-do task as done, using its number from the list.

    Args:
        number: The task number as shown in the list.
    """
    todos = _load_todos()
    if not 1 <= number <= len(todos):
        return f"No task number {number}."
    todos[number - 1]["done"] = True
    _save_todos(todos)
    return f"Marked done: {todos[number - 1]['task']}"


def calculate(expression: str) -> str:
    """Evaluate a basic math expression, for example '(12 + 8) * 3'.

    Args:
        expression: The math expression using numbers and + - * / % ( ).
    """
    allowed = set("0123456789+-*/(). %")
    if not set(expression) <= allowed:
        return "Error: only numbers and + - * / % ( ) are allowed."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"


NEW_IMAGES: list = []   # pictures made during the current chat message


def _save_image(data: bytes, mime: str) -> str:
    ext = {"image/png": ".png", "image/webp": ".webp", "image/gif": ".gif"}.get(
        (mime or "").split(";")[0].strip().lower(), ".jpg")
    name = datetime.now().strftime("nova_%Y%m%d_%H%M%S") + f"_{len(NEW_IMAGES)}{ext}"
    (IMAGES_DIR / name).write_bytes(data)
    NEW_IMAGES.append(name)
    return name


def _pollinations(prompt: str):
    """Free image service, no API key (the free tier allows about one picture per 15 seconds)."""
    w, h = IMAGE_SIZE
    url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(prompt, safe="")
           + f"?width={w}&height={h}&model=flux&nologo=true&seed={int(time.time()) % 100000}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Nova assistant)"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data, mime = r.read(), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt == 0:   # too many requests: wait, then try once more
                time.sleep(16)
                continue
            raise RuntimeError(f"the image service answered HTTP {e.code}")
        if not mime.startswith("image/") or len(data) < 1000:
            raise RuntimeError("the image service did not send a picture")
        return data, mime
    raise RuntimeError("the image service is busy")


def _gemini_image(prompt: str):
    """Google's image models (paid Gemini API key needed)."""
    resp = state["client"].models.generate_content(
        model=IMAGE_MODEL, contents=[prompt],
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
    for part in resp.parts or []:
        if getattr(part, "thought", False):
            continue
        blob = part.inline_data
        if blob is not None and blob.data:
            return blob.data, blob.mime_type or "image/png"
    raise RuntimeError("Gemini sent no picture (the request may have been blocked)")


def generate_image(prompt: str) -> str:
    """Create a picture from a text description and show it to the user. Use this whenever
    the user asks you to draw, create, make or generate an image, picture, photo, logo or illustration.

    Args:
        prompt: A detailed description of the image, written in English.
    """
    prompt = (prompt or "").strip()[:600]
    if not prompt:
        return "Error: no description was given."
    try:
        data, mime = _gemini_image(prompt) if IMAGE_PROVIDER == "gemini" else _pollinations(prompt)
    except Exception as e:
        msg = str(e)
        if IMAGE_PROVIDER == "gemini" and any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "403", "PERMISSION", "limit: 0")):
            return "Error: Gemini image models need a paid Gemini API key. The free key cannot make images."
        return f"Error: could not create the image ({msg[:150]})."
    _save_image(data, mime)
    return "Image created and shown to the user."


TOOLS = [get_current_time, add_todo, list_todos, complete_todo, calculate, generate_image]


# --------------------------------------------------------------- memory ----
def load_history() -> list:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            print("(Old memory file was damaged, starting fresh.)")
    return []


def save_history(turns: list) -> None:
    HISTORY_FILE.write_text(json.dumps(turns, indent=2, ensure_ascii=False), encoding="utf-8")


def make_chat(client, turns: list):
    history = [
        types.Content(role=t["role"], parts=[types.Part(text=t["text"])])
        for t in turns
    ]
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, tools=TOOLS)
    return client.chats.create(model=MODEL, config=config, history=history)


def friendly_error(e: Exception) -> str:
    msg = str(e)
    if any(c in msg for c in ("503", "504")):
        return "Gemini is busy right now. Wait a minute and send the message again."
    if "429" in msg:
        return "The free limit is used up for now. Wait a few minutes and try again."
    if "404" in msg:
        return "This model isn't available. Change MODEL at the top of nova_web.py."
    if any(c in msg for c in ("401", "403", "API key", "API_KEY")):
        return "Gemini rejected the API key. Set GEMINI_API_KEY again in PowerShell and restart."
    return f"Something went wrong ({type(e).__name__}): {msg[:200]}"


# ------------------------------------------------------------------ app ----
app = Flask(__name__)
lock = threading.Lock()
state = {"client": None, "chat": None, "turns": []}


@app.get("/")
def home():
    return PAGE.replace("__NAME__", ASSISTANT_NAME), 200, {"Content-Type": "text/html; charset=utf-8"}


@app.get("/images/<path:name>")
def image_file(name):
    if not re.fullmatch(r"[\w.\-]+\.(png|jpg|jpeg|webp|gif)", name):
        abort(404)
    return send_from_directory(IMAGES_DIR, name)


@app.get("/api/history")
def history():
    return jsonify(state["turns"])


@app.post("/api/chat")
def chat_route():
    data = request.get_json(silent=True) or {}
    text = (data.get("message") or "").strip()
    if not text:
        return jsonify({"error": "Type a message first."}), 400
    with lock:
        NEW_IMAGES.clear()
        response = None
        for attempt in range(3):  # retry if the server is busy (503/504) or limit hit (429)
            try:
                response = state["chat"].send_message(text)
                break
            except Exception as e:
                busy = any(code in str(e) for code in ("503", "504", "429"))
                if busy and attempt < 2:
                    time.sleep(4 * (attempt + 1))
                    continue
                print(f"Error: {e}")
                return jsonify({"error": friendly_error(e)}), 502
        images = list(NEW_IMAGES)
        reply = (response.text or "").strip() or ("Here is your image." if images else "I have no answer for that.")
        turn = {"role": "model", "text": reply}
        if images:
            turn["images"] = images
        state["turns"].append({"role": "user", "text": text})
        state["turns"].append(turn)
        state["turns"] = state["turns"][-40:]
        save_history(state["turns"])
    return jsonify({"reply": reply, "images": images})


@app.post("/api/reset")
def reset_route():
    with lock:
        state["turns"] = []
        save_history([])
        state["chat"] = make_chat(state["client"], [])
    return jsonify({"ok": True})


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>__NAME__</title>
<style>
  :root {
    --bg: #FFFFFF; --side: #F9F9F9; --line: #E5E5E5; --line2: #CFCFCF;
    --text: #0D0D0D; --muted: #6B6B6B; --user: #F4F4F4; --hover: #ECECEC;
    --btn: #0D0D0D; --btn-text: #FFFFFF; --star: #E8960C;
    --err-bg: #FDECEA; --err: #A3261B; --orb: 232,150,12; --orb-a: .16; --ring: rgba(13,13,13,.14);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #212121; --side: #171717; --line: #333333; --line2: #4A4A4A;
      --text: #ECECEC; --muted: #A1A1A1; --user: #2F2F2F; --hover: #2A2A2A;
      --btn: #ECECEC; --btn-text: #0D0D0D; --star: #F2A93B;
      --err-bg: #3A1D22; --err: #FFB4AB; --orb: 242,169,59; --orb-a: .18; --ring: rgba(236,236,236,.2);
    }
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 16px; line-height: 1.6; display: flex; height: 100dvh; overflow: hidden;
  }
  button, select, input { font: inherit; color: inherit; }
  button:focus-visible, select:focus-visible, input:focus-visible, a:focus-visible { outline: 2px solid var(--text); outline-offset: 2px; }

  /* ---------- sidebar ---------- */
  #side {
    width: 280px; flex: none; background: var(--side); border-right: 1px solid var(--line);
    display: flex; flex-direction: column; padding: 10px; overflow-y: auto; z-index: 40;
  }
  body.ready #side { transition: margin-left .25s ease, transform .25s ease, visibility 0s; }
  body.side-closed #side { margin-left: -280px; visibility: hidden; }
  body.ready.side-closed #side { transition: margin-left .25s ease, transform .25s ease, visibility 0s .25s; }
  .side-head { display: flex; align-items: center; gap: 8px; padding: 4px 4px 10px; }
  .side-head .brand { font-weight: 650; font-size: 1.05rem; flex: 1; }
  .mark { width: 24px; height: 24px; color: var(--star); flex: none; }
  .iconbtn {
    width: 38px; height: 38px; border-radius: 10px; border: 0; background: transparent; color: var(--muted);
    display: grid; place-items: center; cursor: pointer; flex: none;
  }
  .iconbtn:hover { background: var(--hover); color: var(--text); }
  .iconbtn svg { width: 20px; height: 20px; }
  .newchat {
    display: flex; align-items: center; gap: 10px; width: 100%; padding: 10px 12px; border-radius: 12px;
    border: 1px solid var(--line); background: transparent; cursor: pointer; text-align: left;
  }
  .newchat:hover { background: var(--hover); }
  .newchat svg { width: 18px; height: 18px; flex: none; }
  .side-label { margin: 18px 6px 6px; font-size: .75rem; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 9px 6px; font-size: .95rem; cursor: pointer; }
  .field { display: flex; flex-direction: column; gap: 6px; padding: 6px; font-size: .9rem; color: var(--muted); }
  .field .val { color: var(--text); font-variant-numeric: tabular-nums; margin-left: 6px; }
  select {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--line);
    border-radius: 10px; padding: 8px 10px;
  }
  select:hover { border-color: var(--line2); }
  input[type=range] { width: 100%; accent-color: var(--star); }
  input.switch {
    appearance: none; -webkit-appearance: none; width: 38px; height: 22px; border-radius: 999px;
    background: var(--line2); position: relative; cursor: pointer; flex: none; margin: 0;
  }
  input.switch::after {
    content: ""; position: absolute; top: 3px; left: 3px; width: 16px; height: 16px; border-radius: 50%; background: #fff;
  }
  body.ready input.switch, body.ready input.switch::after { transition: background .2s, transform .2s; }
  input.switch:checked { background: var(--star); }
  input.switch:checked::after { transform: translateX(16px); }
  .sidebtn {
    display: flex; align-items: center; justify-content: space-between; width: 100%; padding: 9px 6px;
    border: 0; background: transparent; cursor: pointer; font-size: .95rem; border-radius: 8px;
  }
  .sidebtn:hover { background: var(--hover); }
  .sidebtn svg { width: 16px; height: 16px; color: var(--muted); }
  body.ready .sidebtn svg { transition: transform .2s; }
  .sidebtn[aria-expanded="true"] svg { transform: rotate(180deg); }
  #voicepanel { display: none; padding: 4px 0 6px; }
  #voicepanel.open { display: block; }
  .ghost { background: var(--bg); border: 1px solid var(--line); border-radius: 10px; padding: 6px 14px; cursor: pointer; }
  .ghost:hover { border-color: var(--line2); background: var(--hover); }
  #voicehint { display: block; margin-top: 8px; font-size: .8rem; color: var(--muted); }
  .side-foot { margin-top: auto; padding: 16px 6px 4px; font-size: .8rem; color: var(--muted); }
  #backdrop { display: none; }

  /* ---------- main ---------- */
  .app { flex: 1; min-width: 0; display: flex; flex-direction: column; position: relative; }
  .topbar { display: flex; align-items: center; gap: 6px; padding: 8px 12px; min-height: 52px; }
  .title { font-weight: 600; font-size: 1.05rem; padding-left: 4px; }
  main { flex: 1; overflow-y: auto; padding: 8px 16px 24px; }
  .wrap { max-width: 768px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }
  .msg { overflow-wrap: anywhere; }
  .msg.you {
    align-self: flex-end; max-width: 75%; background: var(--user); padding: 10px 18px; border-radius: 22px;
  }
  .msg.nova { position: relative; padding: 2px 0 2px 46px; min-height: 34px; }
  .msg.nova::before {
    content: ""; position: absolute; left: 0; top: 0; width: 32px; height: 32px; border-radius: 50%;
    border: 1px solid var(--line); background: var(--bg) center / 16px no-repeat
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath fill='%23E8960C' d='M16 1c1 8 3 12 7 15-4 3-6 7-7 15-1-8-3-12-7-15 4-3 6-7 7-15z'/%3E%3C/svg%3E");
  }
  .msg.err { align-self: flex-start; background: var(--err-bg); color: var(--err); padding: 10px 16px; border-radius: 14px; }
  .msg code { font-family: Consolas, "Cascadia Mono", monospace; font-size: .92em; background: var(--user); padding: 1px 6px; border-radius: 6px; }
  .pic { display: block; }
  .pic img { display: block; width: 420px; max-width: 100%; height: auto; border-radius: 14px; margin-top: 10px; border: 1px solid var(--line); background: var(--user); min-height: 120px; }
  .msg a.dl { display: inline-block; margin-top: 8px; font-size: .85rem; color: var(--muted); }
  .msg a.dl:hover { color: var(--text); }
  .empty { text-align: center; margin: 14vh auto 0; color: var(--muted); }
  .empty .mark { width: 40px; height: 40px; }
  .empty h2 { margin: 14px 0 6px; font-size: 1.8rem; line-height: 1.25; font-weight: 600; color: var(--text); }
  .chips { display: flex; gap: 10px; flex-wrap: wrap; justify-content: center; margin-top: 24px; }
  .chip { font-size: .92rem; background: transparent; border: 1px solid var(--line); border-radius: 999px; padding: 8px 16px; cursor: pointer; }
  .chip:hover { background: var(--hover); border-color: var(--line2); }
  .dots { display: inline-flex; gap: 5px; padding: 10px 2px; }
  .dots i { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); animation: blink 1s infinite ease-in-out; }
  .dots i:nth-child(2) { animation-delay: .15s; } .dots i:nth-child(3) { animation-delay: .3s; }
  @keyframes blink { 0%, 80%, 100% { opacity: .25; } 40% { opacity: 1; } }

  footer { padding: 0 16px 10px; background: var(--bg); }
  form {
    max-width: 768px; margin: 0 auto; display: flex; align-items: center; gap: 6px;
    background: var(--user); border: 1px solid var(--line); border-radius: 28px; padding: 8px 8px 8px 22px;
  }
  form:focus-within { border-color: var(--line2); box-shadow: 0 0 0 3px var(--ring); }
  #box { flex: 1; min-width: 0; background: transparent; border: 0; outline: none; padding: 8px 0; font-size: 1rem; }
  #box::placeholder { color: var(--muted); }
  .round { width: 38px; height: 38px; border-radius: 50%; border: 0; background: transparent; color: var(--muted); cursor: pointer; display: grid; place-items: center; flex: none; }
  .round svg { width: 20px; height: 20px; }
  .round:hover { background: var(--hover); color: var(--text); }
  .round.send { background: var(--btn); color: var(--btn-text); }
  .round.send:hover { background: var(--btn); opacity: .85; }
  .round:disabled { opacity: .35; cursor: default; }
  #mic.on { background: var(--star); color: #1A1200; }
  #status { max-width: 768px; margin: 6px auto 0; min-height: 1.2em; font-size: .85rem; color: var(--muted); text-align: center; }
  .fine { max-width: 768px; margin: 2px auto 0; font-size: .75rem; color: var(--muted); text-align: center; }

  /* ---------- cursor effect ---------- */
  .fx { position: fixed; left: 0; top: 0; pointer-events: none; opacity: 0; will-change: transform; }
  #orb {
    width: 360px; height: 360px; margin: -180px 0 0 -180px; border-radius: 50%; z-index: 50;
    background: radial-gradient(circle, rgba(var(--orb), var(--orb-a)) 0%, rgba(var(--orb), calc(var(--orb-a) * .4)) 38%, rgba(var(--orb), 0) 68%);
  }
  #ring {
    width: 28px; height: 28px; margin: -14px 0 0 -14px; border-radius: 50%; z-index: 51;
    border: 1.5px solid rgba(var(--orb), .85);
    transition: width .18s, height .18s, margin .18s, background .18s, opacity .25s;
  }
  #ring.big { width: 46px; height: 46px; margin: -23px 0 0 -23px; background: rgba(var(--orb), .14); }
  #ring.down { width: 18px; height: 18px; margin: -9px 0 0 -9px; }
  .spark {
    position: fixed; left: 0; top: 0; width: 11px; height: 11px; background: var(--star); pointer-events: none; z-index: 52;
    clip-path: polygon(50% 0, 62% 38%, 100% 50%, 62% 62%, 50% 100%, 38% 62%, 0 50%, 38% 38%);
  }

  /* ---------- small screens: sidebar slides over the chat ---------- */
  @media (max-width: 799px) {
    #side { position: fixed; inset: 0 auto 0 0; margin-left: 0 !important; box-shadow: 0 0 40px rgba(0,0,0,.25); }
    body.side-closed #side { transform: translateX(-100%); }
    #backdrop { display: block; position: fixed; inset: 0; background: rgba(0,0,0,.45); z-index: 30; opacity: 1; }
    body.ready #backdrop { transition: opacity .25s; }
    body.side-closed #backdrop { opacity: 0; pointer-events: none; }
    .msg.you { max-width: 88%; }
    .empty { margin-top: 8vh; }
  }
  @media (prefers-reduced-motion: reduce) {
    body.ready * { transition: none !important; }
    .dots i { animation: none; opacity: .6; }
  }
</style>
</head>
<body>

<aside id="side" aria-label="Settings">
  <div class="side-head">
    <svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><path fill="currentColor" d="M16 1c1 8 3 12 7 15-4 3-6 7-7 15-1-8-3-12-7-15 4-3 6-7 7-15z"/></svg>
    <span class="brand">__NAME__</span>
    <button class="iconbtn" id="sideclose" type="button" aria-label="Close sidebar" title="Close sidebar">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></svg>
    </button>
  </div>

  <button class="newchat" id="reset" type="button">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
    New chat
  </button>

  <div class="side-label">Voice</div>
  <label class="field">Language
    <select id="lang" aria-label="Voice language">
      <option value="en-IN">English (India)</option>
      <option value="hi-IN">Hindi</option>
      <option value="en-US">English (US)</option>
    </select>
  </label>
  <label class="row"><span>Speak replies</span><input type="checkbox" id="speak" class="switch"></label>
  <button class="sidebtn" id="voicebtn" type="button" aria-expanded="false" aria-controls="voicepanel">
    <span>Voice settings</span>
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg>
  </button>
  <section id="voicepanel" aria-label="Voice settings">
    <label class="field">Voice
      <select id="voice"></select>
    </label>
    <label class="field"><span>Speed <span class="val" id="rateval">1.00</span></span>
      <input type="range" id="rate" min="0.6" max="1.5" step="0.05" value="1">
    </label>
    <label class="field"><span>Pitch <span class="val" id="pitchval">1.00</span></span>
      <input type="range" id="pitch" min="0.5" max="1.5" step="0.05" value="1">
    </label>
    <div class="field">
      <div><button class="ghost" id="testvoice" type="button">Test voice</button></div>
      <span id="voicehint"></span>
    </div>
  </section>

  <div class="side-label" id="fxlabel">Appearance</div>
  <label class="row" id="glowrow"><span>Cursor glow</span><input type="checkbox" id="glow" class="switch"></label>

  <div class="side-foot">__NAME__ runs on your computer and thinks with Gemini.</div>
</aside>
<div id="backdrop" aria-hidden="true"></div>

<div class="app">
  <div class="topbar">
    <button class="iconbtn" id="sidetoggle" type="button" aria-label="Toggle sidebar" aria-expanded="true" title="Toggle sidebar">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M9 4v16"/></svg>
    </button>
    <span class="title">__NAME__</span>
  </div>

  <main id="scroll"><div class="wrap" id="log"></div></main>

  <footer>
    <form id="form" autocomplete="off">
      <input id="box" type="text" placeholder="Message __NAME__" aria-label="Message">
      <button class="round" id="mic" type="button" aria-label="Talk to __NAME__" title="Talk">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>
      </button>
      <button class="round send" id="send" type="submit" aria-label="Send">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>
      </button>
    </form>
    <div id="status" role="status"></div>
    <div class="fine">__NAME__ can make mistakes. Check important information.</div>
  </footer>
</div>

<div class="fx" id="orb" aria-hidden="true"></div>
<div class="fx" id="ring" aria-hidden="true"></div>

<script>
const log = document.getElementById("log"), scroller = document.getElementById("scroll");
const box = document.getElementById("box"), sendBtn = document.getElementById("send");
const micBtn = document.getElementById("mic"), langSel = document.getElementById("lang");
const speakBox = document.getElementById("speak"), statusEl = document.getElementById("status");
let busy = false;

const STAR = '<svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><path fill="currentColor" d="M16 1c1 8 3 12 7 15-4 3-6 7-7 15-1-8-3-12-7-15 4-3 6-7 7-15z"/></svg>';
const SUGGESTIONS = ["What time is it?", "Add buy milk to my to-do list", "Draw a cozy cabin in the snow", "What is 125 * 4 / 5?"];

function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
function fmt(s) {
  let h = esc(s);
  h = h.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
  h = h.replace(/^\s*[*-] (.*)$/gm, "\u2022 $1");
  return h.replace(/\n/g, "<br>");
}
function scrollDown() { scroller.scrollTop = scroller.scrollHeight; }
function clearEmpty() { const e = document.getElementById("empty"); if (e) e.remove(); }

function add(kind, text, images) {
  clearEmpty();
  const d = document.createElement("div");
  d.className = "msg " + kind;
  d.innerHTML = kind === "nova" ? fmt(text) : esc(text).replace(/\n/g, "<br>");
  (images || []).forEach(n => {
    const href = "/images/" + encodeURIComponent(n);
    const a = document.createElement("a");
    a.href = href; a.target = "_blank"; a.rel = "noopener"; a.className = "pic";
    const im = document.createElement("img");
    im.src = href; im.alt = "Image made by Nova"; im.onload = scrollDown;
    a.appendChild(im); d.appendChild(a);
    const dl = document.createElement("a");
    dl.href = href; dl.download = n; dl.className = "dl"; dl.textContent = "Download";
    d.appendChild(dl);
  });
  log.appendChild(d); scrollDown(); return d;
}

function showEmpty() {
  const e = document.createElement("div");
  e.className = "empty"; e.id = "empty";
  e.innerHTML = STAR + "<h2>What can I do for you?</h2><div>Type a message or tap the mic.</div>";
  const chips = document.createElement("div"); chips.className = "chips";
  SUGGESTIONS.forEach(t => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.textContent = t;
    b.onclick = () => send(t); chips.appendChild(b);
  });
  e.appendChild(chips); log.appendChild(e);
}

const voiceSel = document.getElementById("voice"), rateIn = document.getElementById("rate"), pitchIn = document.getElementById("pitch");
const rateVal = document.getElementById("rateval"), pitchVal = document.getElementById("pitchval");
const voiceHint = document.getElementById("voicehint"), panel = document.getElementById("voicepanel");
const voiceBtn = document.getElementById("voicebtn"), testBtn = document.getElementById("testvoice");
const SAMPLE = { en: "Hi, I am __NAME__. This is how I sound.", hi: "\u0928\u092e\u0938\u094d\u0924\u0947, \u092e\u0948\u0902 __NAME__ \u0939\u0942\u0901\u0964 \u092e\u0947\u0930\u0940 \u0906\u0935\u093e\u091c\u093c \u0910\u0938\u0940 \u0939\u0948\u0964" };
const HAS_TTS = "speechSynthesis" in window;
let voices = [];
let saved = {};
try { saved = JSON.parse(localStorage.getItem("nova_voice") || "{}"); } catch (e) { saved = {}; }

function saveSettings() {
  const vmap = Object.assign({}, saved.voices || {});
  if (voiceSel.value) vmap[langSel.value.split("-")[0]] = voiceSel.value;
  saved = { lang: langSel.value, voices: vmap, rate: rateIn.value, pitch: pitchIn.value, speak: speakBox.checked };
  try { localStorage.setItem("nova_voice", JSON.stringify(saved)); } catch (e) {}
}

function fillVoices() {
  voices = HAS_TTS ? speechSynthesis.getVoices() : [];
  const base = langSel.value.split("-")[0].toLowerCase();
  const list = voices.filter(v => v.lang.toLowerCase().replace("_", "-").startsWith(base));
  const human = v => (/natural|online/i.test(v.name) ? 1 : 0);
  list.sort((a, b) => human(b) - human(a));
  voiceSel.innerHTML = "";
  list.forEach(v => {
    const o = document.createElement("option");
    o.value = v.name; o.textContent = v.name + " (" + v.lang + ")";
    voiceSel.appendChild(o);
  });
  if (list.length) {
    voiceHint.textContent = "Voices marked Natural or Online sound the most human (Microsoft Edge has them).";
    const want = (saved.voices || {})[base];
    if (want && list.some(v => v.name === want)) voiceSel.value = want;
  } else {
    const o = document.createElement("option");
    o.value = ""; o.textContent = "Default voice"; voiceSel.appendChild(o);
    voiceHint.textContent = HAS_TTS ? "No voice for this language is installed. Add one in Windows Settings, Time & language, Speech." : "This browser can't speak. Use Chrome or Edge.";
  }
}

function say(text, force) {
  if ((!force && !speakBox.checked) || !HAS_TTS) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.replace(/[*`#_]/g, ""));
  const v = voices.find(x => x.name === voiceSel.value);
  if (v) { u.voice = v; u.lang = v.lang; } else { u.lang = langSel.value; }
  u.rate = parseFloat(rateIn.value); u.pitch = parseFloat(pitchIn.value);
  speechSynthesis.speak(u);
}

function showLabels() { rateVal.textContent = parseFloat(rateIn.value).toFixed(2); pitchVal.textContent = parseFloat(pitchIn.value).toFixed(2); }

if (saved.lang) langSel.value = saved.lang;
if (saved.rate) rateIn.value = saved.rate;
if (saved.pitch) pitchIn.value = saved.pitch;
speakBox.checked = !!saved.speak;
showLabels(); fillVoices();
if (HAS_TTS) speechSynthesis.onvoiceschanged = fillVoices;

langSel.addEventListener("change", () => { fillVoices(); saveSettings(); });
voiceSel.addEventListener("change", saveSettings);
speakBox.addEventListener("change", saveSettings);
rateIn.addEventListener("input", () => { showLabels(); saveSettings(); });
pitchIn.addEventListener("input", () => { showLabels(); saveSettings(); });
voiceBtn.addEventListener("click", () => {
  const open = panel.classList.toggle("open");
  voiceBtn.setAttribute("aria-expanded", open ? "true" : "false");
});
testBtn.addEventListener("click", () => say(SAMPLE[langSel.value.split("-")[0]] || SAMPLE.en, true));

async function send(text) {
  text = (text || "").trim();
  if (!text || busy) return;
  busy = true; sendBtn.disabled = true; statusEl.textContent = "";
  add("you", text); box.value = "";
  const wait = add("nova", ""); wait.innerHTML = '<span class="dots"><i></i><i></i><i></i></span>';
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: text }) });
    const data = await r.json();
    wait.remove();
    if (data.reply) { add("nova", data.reply, data.images); say(data.reply); }
    else add("err", data.error || "No reply came back. Try again.");
  } catch (e) {
    wait.remove();
    add("err", "Can't reach the Nova server. Check that PowerShell is still running nova_web.py.");
  }
  busy = false; sendBtn.disabled = false; box.focus();
}

document.getElementById("form").addEventListener("submit", e => { e.preventDefault(); send(box.value); });

document.getElementById("reset").addEventListener("click", async () => {
  if (busy) return;
  await fetch("/api/reset", { method: "POST" });
  log.innerHTML = ""; showEmpty(); statusEl.textContent = "Chat cleared. Nova's memory is empty.";
});

// Voice input uses the browser's own speech recognition (Chrome or Edge; needs internet).
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SR) { micBtn.style.display = "none"; }
else {
  let rec = null;
  micBtn.addEventListener("click", () => {
    if (rec) { rec.stop(); return; }
    rec = new SR(); rec.lang = langSel.value; rec.interimResults = false; rec.maxAlternatives = 1;
    micBtn.classList.add("on"); statusEl.textContent = "Listening... speak now.";
    rec.onresult = ev => { const t = ev.results[0][0].transcript; box.value = t; send(t); };
    rec.onerror = ev => {
      const hints = { "not-allowed": "Microphone is blocked. Click the lock icon in the address bar and allow the microphone.",
                      "no-speech": "I didn't hear anything. Check your microphone and try again.",
                      "audio-capture": "No microphone found. Check Windows Sound settings.",
                      "network": "Speech recognition needs internet." };
      statusEl.textContent = hints[ev.error] || ("Mic error: " + ev.error);
    };
    rec.onend = () => { micBtn.classList.remove("on"); rec = null; if (statusEl.textContent.startsWith("Listening")) statusEl.textContent = ""; };
    rec.start();
  });
}

(async function init() {
  try {
    const turns = await (await fetch("/api/history")).json();
    if (!turns.length) showEmpty();
    turns.forEach(t => add(t.role === "user" ? "you" : "nova", t.text, t.images));
  } catch (e) { showEmpty(); }
  box.focus();
})();

// ---------- Sidebar: open and close ----------
const sideToggle = document.getElementById("sidetoggle"), sideClose = document.getElementById("sideclose");
const backdrop = document.getElementById("backdrop");
const wideScreen = () => window.matchMedia("(min-width: 800px)").matches;
function setSide(open, save) {
  document.body.classList.toggle("side-closed", !open);
  sideToggle.setAttribute("aria-expanded", open ? "true" : "false");
  if (save) { try { localStorage.setItem("nova_side", open ? "open" : "closed"); } catch (e) {} }
}
function sideIsOpen() { return !document.body.classList.contains("side-closed"); }
let sidePref = null;
try { sidePref = localStorage.getItem("nova_side"); } catch (e) {}
setSide(wideScreen() ? sidePref !== "closed" : false, false);
sideToggle.addEventListener("click", () => setSide(!sideIsOpen(), true));
sideClose.addEventListener("click", () => setSide(false, true));
backdrop.addEventListener("click", () => setSide(false, false));
document.addEventListener("keydown", e => { if (e.key === "Escape" && sideIsOpen() && !wideScreen()) setSide(false, false); });
document.getElementById("reset").addEventListener("click", () => { if (!wideScreen()) setSide(false, false); });
requestAnimationFrame(() => requestAnimationFrame(() => document.body.classList.add("ready")));

// ---------- Cursor glow: a soft light, a ring and little stars follow the mouse ----------
const orb = document.getElementById("orb"), ring = document.getElementById("ring");
const glowBox = document.getElementById("glow");
const finePointer = window.matchMedia("(pointer: fine)").matches;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
if (!finePointer) {
  document.getElementById("glowrow").style.display = "none";
  document.getElementById("fxlabel").style.display = "none";
} else {
  let glowOn = !reduceMotion, savedGlow = null;
  try { savedGlow = localStorage.getItem("nova_glow"); } catch (e) {}
  if (savedGlow === "on") glowOn = true; else if (savedGlow === "off") glowOn = false;
  glowBox.checked = glowOn;

  let tx = 0, ty = 0, gx = 0, gy = 0, rx = 0, ry = 0, raf = null, seen = false;
  let lastSX = 0, lastSY = 0, lastST = 0, sparks = 0;

  function loop() {
    gx += (tx - gx) * 0.09; gy += (ty - gy) * 0.09;
    rx += (tx - rx) * 0.22; ry += (ty - ry) * 0.22;
    orb.style.transform = "translate3d(" + gx + "px," + gy + "px,0)";
    ring.style.transform = "translate3d(" + rx + "px," + ry + "px,0)";
    const settled = Math.abs(tx - gx) < 0.2 && Math.abs(ty - gy) < 0.2 && Math.abs(tx - rx) < 0.2 && Math.abs(ty - ry) < 0.2;
    raf = settled ? null : requestAnimationFrame(loop);
  }
  function show(v) { orb.style.opacity = v ? 1 : 0; ring.style.opacity = v ? 1 : 0; }
  function spawnSpark(x, y) {
    if (reduceMotion || sparks > 16) return;
    const s = document.createElement("div");
    s.className = "spark"; document.body.appendChild(s); sparks++;
    const dx = (Math.random() - 0.5) * 46, dy = 14 + Math.random() * 34, size = 0.6 + Math.random() * 0.9;
    const a = s.animate([
      { transform: "translate3d(" + (x - 5) + "px," + (y - 5) + "px,0) scale(" + size + ") rotate(0deg)", opacity: 0.95 },
      { transform: "translate3d(" + (x - 5 + dx) + "px," + (y - 5 + dy) + "px,0) scale(0) rotate(120deg)", opacity: 0 }
    ], { duration: 650 + Math.random() * 450, easing: "ease-out" });
    a.onfinish = () => { s.remove(); sparks--; };
  }
  document.addEventListener("pointermove", e => {
    if (!glowOn || e.pointerType === "touch") return;
    tx = e.clientX; ty = e.clientY;
    if (!seen) { gx = rx = tx; gy = ry = ty; seen = true; }
    show(true);
    if (!raf) raf = requestAnimationFrame(loop);
    const now = performance.now();
    if (now - lastST > 55 && Math.hypot(tx - lastSX, ty - lastSY) > 34) { spawnSpark(tx, ty); lastSX = tx; lastSY = ty; lastST = now; }
  });
  document.addEventListener("pointerover", e => {
    const t = e.target.closest ? e.target.closest("button, a, select, input, label, .chip") : null;
    ring.classList.toggle("big", !!t);
  });
  document.addEventListener("pointerdown", () => ring.classList.add("down"));
  document.addEventListener("pointerup", () => ring.classList.remove("down"));
  document.documentElement.addEventListener("pointerleave", () => show(false));
  document.documentElement.addEventListener("pointerenter", () => { if (glowOn && seen) show(true); });
  glowBox.addEventListener("change", () => {
    glowOn = glowBox.checked;
    if (!glowOn) show(false);
    try { localStorage.setItem("nova_glow", glowOn ? "on" : "off"); } catch (e) {}
  });
}
</script>
</body>
</html>
"""


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit('Set the key first in PowerShell:  $env:GEMINI_API_KEY="your-key"')

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))
    turns = load_history()[-40:]
    if turns and turns[0]["role"] != "user":
        turns = turns[1:]
    state.update(client=client, turns=turns, chat=make_chat(client, turns))

    url = f"http://127.0.0.1:{PORT}"
    print(f"{ASSISTANT_NAME} is running at {url}  (press Ctrl+C to stop)")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()