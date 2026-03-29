import os
import json
import uuid
import anthropic
from flask import (
    Flask, request, jsonify, render_template,
    send_from_directory, Response, stream_with_context
)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# On Vercel only /tmp is writable; fall back to local uploads/ elsewhere
_IS_VERCEL = os.environ.get("VERCEL") == "1"
UPLOAD_FOLDER = "/tmp/se_uploads" if _IS_VERCEL else os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

# In-memory session store: {session_id: [messages]}
sessions: dict[str, list] = {}

ALLOWED_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".opus"}

SYSTEM_ENHANCE = """You are a world-class music producer, songwriter, and lyricist with 20+ years crafting chart-topping hits across all genres.

Your expertise:
- Lyric writing and rewriting for emotional impact
- Rhyme scheme optimization and natural flow
- Metaphor and vivid imagery enhancement
- Genre-appropriate vocabulary and cadence
- Song structure mastery (verse / pre-chorus / chorus / bridge / outro)
- Balancing commercial appeal with artistic authenticity

When enhancing lyrics:
1. Preserve the artist's core voice and message
2. Fix weak or forced rhymes naturally — never sacrifice meaning for rhyme
3. Strengthen vivid imagery and storytelling
4. Optimise syllable count and stress patterns for singability
5. Amplify the emotional hook of the chorus
6. Maintain a consistent theme and narrative arc throughout"""

SYSTEM_REFINE = """You are a world-class music producer, songwriter, and lyricist.
You are iterating on lyrics you just enhanced. Apply the user's feedback precisely while preserving the quality improvements already made."""


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_metadata(filepath: str) -> dict:
    """Extract audio metadata using mutagen (best-effort)."""
    try:
        from mutagen import File as MutaFile  # type: ignore
        audio = MutaFile(filepath)
        if not audio:
            return {}
        info: dict = {}
        if hasattr(audio, "info"):
            if hasattr(audio.info, "length"):
                info["duration"] = round(float(audio.info.length), 1)
            if hasattr(audio.info, "bitrate"):
                info["bitrate"] = int(audio.info.bitrate)
        tags = audio.tags or {}
        for key in ("title", "artist", "album", "genre"):
            # Try lower, upper, and iTunes-style keys
            for k in (key, key.upper(), f"\xa9{key[:3]}"):
                val = tags.get(k)
                if val:
                    info[key] = str(val[0]) if isinstance(val, (list, tuple)) else str(val)
                    break
        return info
    except Exception:
        return {}


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _stream_claude(system: str, messages: list):
    """Generator that yields SSE chunks from Claude and appends assistant turn."""
    session_ref = messages  # mutated in place after streaming
    full_text: list[str] = []
    try:
        with client.messages.stream(
            model="claude-opus-4-6",
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=system,
            messages=session_ref,
        ) as stream:
            for event in stream:
                if (
                    event.type == "content_block_delta"
                    and event.delta.type == "text_delta"
                ):
                    chunk = event.delta.text
                    full_text.append(chunk)
                    yield _sse({"text": chunk})
        complete = "".join(full_text)
        session_ref.append({"role": "assistant", "content": complete})
        yield _sse({"done": True})
    except Exception as exc:
        yield _sse({"error": str(exc)})


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "audio" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["audio"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTS:
        return jsonify({"error": f"Unsupported format. Allowed: {', '.join(ALLOWED_EXTS)}"}), 400

    safe_filename = f"{uuid.uuid4()}{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, safe_filename)
    file.save(filepath)
    metadata = _get_metadata(filepath)

    return jsonify({
        "success": True,
        "filename": safe_filename,
        "original_name": file.filename,
        "metadata": metadata,
    })


@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    data = request.get_json() or {}
    filename = os.path.basename(data.get("filename", ""))
    if not filename:
        return jsonify({"error": "No filename"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404

    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        return jsonify({
            "success": False,
            "manual_required": True,
            "message": "Whisper API key not configured — please paste lyrics manually.",
        })

    try:
        from openai import OpenAI  # type: ignore
        oai = OpenAI(api_key=openai_key)
        with open(filepath, "rb") as f:
            result = oai.audio.transcriptions.create(
                model="whisper-1", file=f, response_format="text"
            )
        return jsonify({"success": True, "lyrics": str(result)})
    except Exception as exc:
        return jsonify({
            "success": False,
            "manual_required": True,
            "message": str(exc),
        })


@app.route("/api/enhance", methods=["POST"])
def enhance():
    data = request.get_json() or {}
    lyrics = (data.get("lyrics") or "").strip()
    if not lyrics:
        return jsonify({"error": "No lyrics provided"}), 400

    metadata: dict = data.get("metadata") or {}
    style: str = (data.get("style") or "").strip()
    session_id: str = data.get("session_id") or str(uuid.uuid4())

    # Build context string
    ctx_parts = []
    if metadata.get("artist"):
        ctx_parts.append(f"Artist: {metadata['artist']}")
    if metadata.get("genre"):
        ctx_parts.append(f"Genre: {metadata['genre']}")
    if style:
        ctx_parts.append(f"Enhancement direction: {style}")
    ctx_str = "  |  ".join(ctx_parts)

    user_msg = f"""Enhance these lyrics{f' ({ctx_str})' if ctx_str else ''}:

## Original Lyrics
```
{lyrics}
```

Respond using this exact structure:

## ✨ Enhanced Lyrics
[Your full improved version]

## 🎯 Key Improvements
[Bullet-point summary of major changes and why they strengthen the song]

## 🏗️ Structure Notes
[Observations and suggestions on verse / chorus / bridge arrangement]

## 🎵 Production Direction
[Brief mood, instrumentation, and production tips that would complement these lyrics]"""

    if session_id not in sessions:
        sessions[session_id] = []
    sessions[session_id].append({"role": "user", "content": user_msg})
    msgs = sessions[session_id]

    def generate():
        # We need to carry session_id into the done event
        full_text: list[str] = []
        try:
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=4096,
                thinking={"type": "adaptive"},
                system=SYSTEM_ENHANCE,
                messages=msgs,
            ) as stream:
                for event in stream:
                    if (
                        event.type == "content_block_delta"
                        and event.delta.type == "text_delta"
                    ):
                        chunk = event.delta.text
                        full_text.append(chunk)
                        yield _sse({"text": chunk})
            complete = "".join(full_text)
            msgs.append({"role": "assistant", "content": complete})
            yield _sse({"done": True, "session_id": session_id})
        except Exception as exc:
            yield _sse({"error": str(exc)})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/feedback", methods=["POST"])
def feedback():
    data = request.get_json() or {}
    session_id: str = data.get("session_id", "")
    feedback_text: str = (data.get("feedback") or "").strip()

    if not session_id or session_id not in sessions:
        return jsonify({"error": "Invalid or expired session"}), 400
    if not feedback_text:
        return jsonify({"error": "No feedback provided"}), 400

    msgs = sessions[session_id]
    msgs.append({
        "role": "user",
        "content": (
            f"Please refine the lyrics based on this feedback:\n\n{feedback_text}\n\n"
            "Use the same response structure: Enhanced Lyrics, Key Improvements, "
            "Structure Notes, and Production Direction."
        ),
    })

    def generate():
        full_text: list[str] = []
        try:
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=4096,
                thinking={"type": "adaptive"},
                system=SYSTEM_REFINE,
                messages=msgs,
            ) as stream:
                for event in stream:
                    if (
                        event.type == "content_block_delta"
                        and event.delta.type == "text_delta"
                    ):
                        chunk = event.delta.text
                        full_text.append(chunk)
                        yield _sse({"text": chunk})
            complete = "".join(full_text)
            msgs.append({"role": "assistant", "content": complete})
            yield _sse({"done": True})
        except Exception as exc:
            yield _sse({"error": str(exc)})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    safe = os.path.basename(filename)
    return send_from_directory(os.path.abspath(UPLOAD_FOLDER), safe)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"🎵  AI Song Enhancer running at http://localhost:{port}")
    app.run(debug=True, port=port)
