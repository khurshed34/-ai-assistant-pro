
import os
import io
import time
import random
import sqlite3
import logging
import asyncio
import mimetypes

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from google import genai
from google.genai import types

# =====================================================
# SETTINGS
# =====================================================

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ADMIN_ID = int(os.getenv("ADMIN_ID", "0") or "0")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL", "gemini-3.6-flash"
)
TTS_MODEL = os.getenv(
    "GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview"
)

DB_NAME = "ai_bot.sqlite3"
MAX_HISTORY = 12
MAX_MEDIA_SIZE = 15 * 1024 * 1024

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is missing")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=GEMINI_API_KEY)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

log = logging.getLogger("AI_ASSISTANT_PRO")

SYSTEM_PROMPT = """
You are AI Assistant PRO, an intelligent multilingual assistant.

LANGUAGE:
- Detect the language of every new user message.
- Reply in exactly the same language.
- Support Tajik, Russian, English, Persian, Uzbek,
  Turkish, Arabic and other languages.
- Understand spelling mistakes and informal writing.

CAPABILITIES:
- Answer questions clearly and accurately.
- Explain science, mathematics, history and technology.
- Help with football, programming and education.
- Translate and improve text.
- Analyze images.
- Understand audio messages.
- Give detailed answers when needed.

QUALITY:
- Never invent facts or sources.
- Admit uncertainty.
- Use clear formatting.
- Do not claim guaranteed accuracy.
- Be friendly and respectful.
"""

# =====================================================
# DATABASE
# =====================================================

def db_connect():
    return sqlite3.connect(DB_NAME, timeout=30)


def init_db():
    with db_connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                username TEXT DEFAULT '',
                first_name TEXT DEFAULT '',
                voice_enabled INTEGER DEFAULT 0,
                joined_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.commit()


def register_user(user):
    with db_connect() as db:
        db.execute("""
            INSERT INTO users (user_id, username, first_name)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                username=excluded.username,
                first_name=excluded.first_name
        """, (
            user.id,
            user.username or "",
            user.first_name or "",
        ))
        db.commit()


def save_message(user_id, role, content):
    with db_connect() as db:
        db.execute(
            "INSERT INTO messages (user_id, role, content) VALUES (?, ?, ?)",
            (user_id, role, str(content)[:12000]),
        )
        db.commit()


def load_history(user_id):
    with db_connect() as db:
        rows = db.execute("""
            SELECT role, content
            FROM messages
            WHERE user_id=?
            ORDER BY id DESC
            LIMIT ?
        """, (user_id, MAX_HISTORY)).fetchall()

    rows.reverse()

    history = []

    for role, content in rows:
        history.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=content)],
            )
        )

    return history


def clear_history(user_id):
    with db_connect() as db:
        db.execute(
            "DELETE FROM messages WHERE user_id=?",
            (user_id,),
        )
        db.commit()


def set_voice_mode(user_id, enabled):
    with db_connect() as db:
        db.execute(
            "UPDATE users SET voice_enabled=? WHERE user_id=?",
            (int(enabled), user_id),
        )
        db.commit()


def voice_mode_enabled(user_id):
    with db_connect() as db:
        row = db.execute(
            "SELECT voice_enabled FROM users WHERE user_id=?",
            (user_id,),
        ).fetchone()

    return bool(row and row[0])


# =====================================================
# RETRY SYSTEM
# =====================================================

def is_temporary_error(error):
    code = getattr(error, "code", None)

    if code in (408, 429, 500, 502, 503, 504):
        return True

    name = type(error).__name__.lower()
    message = str(error).lower()

    indicators = (
        "timeout",
        "temporarily unavailable",
        "service unavailable",
        "overloaded",
        "resource_exhausted",
        "connection reset",
        "deadline exceeded",
        "internal server error",
        "bad gateway",
        "503",
        "429",
        "502",
        "504",
    )

    return (
        "timeout" in name
        or any(word in message for word in indicators)
    )


def retry_call(function, *args, attempts=3, **kwargs):
    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            return function(*args, **kwargs)

        except Exception as error:
            last_error = error

            if not is_temporary_error(error):
                raise

            if attempt == attempts:
                break

            delay = min(3 * (2 ** (attempt - 1)), 20)
            delay += random.uniform(0, 2)

            log.warning(
                "Temporary API error. Attempt %s/%s. "
                "Retrying in %.1f seconds.",
                attempt,
                attempts,
                delay,
            )

            time.sleep(delay)

    raise last_error


# =====================================================
# GEMINI TEXT / IMAGE
# =====================================================

def generate_with_model(model, contents):
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.35,
        max_output_tokens=3500,
    )

    response = retry_call(
        client.models.generate_content,
        model=model,
        contents=contents,
        config=config,
    )

    answer = response.text

    if not answer:
        raise RuntimeError("Empty Gemini response")

    return answer.strip()


def gemini_generate(contents):
    try:
        log.info("Using primary model: %s", MODEL)

        return generate_with_model(MODEL, contents)

    except Exception:
        log.exception("Primary Gemini model failed")

        if FALLBACK_MODEL == MODEL:
            raise

        log.warning(
            "Switching to fallback model: %s",
            FALLBACK_MODEL,
        )

        return generate_with_model(
            FALLBACK_MODEL,
            contents,
        )


async def ask_gemini(contents):
    return await asyncio.to_thread(
        gemini_generate,
        contents,
    )


# =====================================================
# GOOGLE SEARCH
# =====================================================

def gemini_search(question):
    def request():
        return client.interactions.create(
            model=MODEL,
            input=(
                SYSTEM_PROMPT
                + "\nSearch the web for the user's question. "
                "Use Google Search. Answer in the same language. "
                "Do not invent sources.\n\n"
                + question
            ),
            tools=[{"type": "google_search"}],
        )

    try:
        interaction = retry_call(request)

    except Exception:
        log.exception("Primary search model failed")

        interaction = retry_call(
            lambda: client.interactions.create(
                model=FALLBACK_MODEL,
                input=(
                    SYSTEM_PROMPT
                    + "\nSearch the web. Answer in the user's language.\n"
                    + question
                ),
                tools=[{"type": "google_search"}],
            )
        )

    answer = getattr(interaction, "output_text", None) or ""
    sources = []

    for step in (getattr(interaction, "steps", None) or []):
        if getattr(step, "type", None) != "model_output":
            continue

        for block in (getattr(step, "content", None) or []):
            for citation in (
                getattr(block, "annotations", None) or []
            ):
                if getattr(citation, "type", None) == "url_citation":
                    url = getattr(citation, "url", None)
                    title = getattr(citation, "title", None) or "Source"

                    if url and url not in [
                        item[1] for item in sources
                    ]:
                        sources.append((title, url))

    if sources:
        answer += "\n\nSources:\n"
        answer += "\n".join(
            f"• {title}: {url}"
            for title, url in sources[:6]
        )

    if not answer.strip():
        raise RuntimeError("Search returned empty response")

    return answer.strip()


async def ask_search(question):
    return await asyncio.to_thread(
        gemini_search,
        question,
    )


# =====================================================
# TEXT TO SPEECH
# =====================================================

def synthesize_speech(text):
    response = retry_call(
        client.models.generate_content,
        model=TTS_MODEL,
        contents=text[:3500],
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Aoede"
                    )
                )
            ),
        ),
    )

    for part in (response.parts or []):
        inline = getattr(part, "inline_data", None)

        if inline and inline.data:
            return inline.data

    raise RuntimeError("TTS returned no audio")


# =====================================================
# TELEGRAM HELPERS
# =====================================================

async def typing(update):
    if update.effective_chat:
        await update.effective_chat.send_action(
            ChatAction.TYPING
        )


async def send_long_text(message, text):
    text = str(text).strip() or "Ҷавоб дастрас нест."

    for offset in range(0, len(text), 3900):
        await message.reply_text(
            text[offset:offset + 3900]
        )


async def send_answer(message, user_id, answer):
    await send_long_text(message, answer)

    if not voice_mode_enabled(user_id):
        return

    try:
        audio_bytes = await asyncio.to_thread(
            synthesize_speech,
            answer,
        )

        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = "AI-Assistant-PRO.wav"

        await message.reply_audio(
            audio=audio_file,
            filename="AI-Assistant-PRO.wav",
            title="AI Assistant PRO",
        )

    except Exception:
        log.exception("TTS failed")

        await message.reply_text(
            "🔊 Ҷавоби матнӣ фиристода шуд, "
            "аммо сохтани овоз ҳоло муваффақ нашуд."
        )


# =====================================================
# COMMANDS
# =====================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    register_user(user)

    await update.message.reply_text(
        "🤖 Салом! Ман AI Assistant PRO ҳастам.\n\n"
        "🧠 Зеҳни сунъии бисёрзабона\n"
        "🌍 Ҷавоб бо забони худат\n"
        "🖼️ Таҳлили сурат\n"
        "🎤 Фаҳмидани паёми овозӣ\n"
        "🔊 Ҷавоби овозӣ\n"
        "🌐 Ҷустуҷӯи интернетӣ\n"
        "💻 Барномасозӣ ва код\n"
        "📚 Илм ва маълумот\n\n"
        "Фармонҳо:\n"
        "/voice — фаъол кардани овоз\n"
        "/text — танҳо матн\n"
        "/search — ҷустуҷӯи интернетӣ\n"
        "/reset — тоза кардани хотира\n"
        "/id — Telegram ID\n"
        "/help — маълумот"
    )


async def help_command(update, context):
    await update.message.reply_text(
        "🤖 AI Assistant PRO\n\n"
        "Саволро бо ҳар забон навис.\n\n"
        "🌐 Ҷустуҷӯ:\n"
        "/search саволи худро навис\n\n"
        "🖼️ Сурат фирист — таҳлил мекунам.\n"
        "🎤 Овоз фирист — мешунавам.\n\n"
        "/voice — ҷавоби овозӣ\n"
        "/text — ҷавоби матнӣ\n"
        "/reset — тоза кардани хотира"
    )


async def my_id(update, context):
    await update.message.reply_text(
        f"Telegram ID: {update.effective_user.id}"
    )


async def reset_command(update, context):
    clear_history(update.effective_user.id)

    await update.message.reply_text(
        "🧹 Хотираи суҳбати шумо тоза шуд."
    )


async def voice_command(update, context):
    register_user(update.effective_user)

    set_voice_mode(update.effective_user.id, True)

    await update.message.reply_text(
        "🔊 Ҷавоби овозӣ фаъол шуд."
    )


async def text_command(update, context):
    register_user(update.effective_user)

    set_voice_mode(update.effective_user.id, False)

    await update.message.reply_text(
        "✍️ Ҳолати танҳо матнӣ фаъол шуд."
    )


# =====================================================
# SEARCH COMMAND
# =====================================================

async def search_command(update, context):
    user = update.effective_user
    register_user(user)

    question = " ".join(context.args).strip()

    if not question:
        await update.message.reply_text(
            "Мисол:\n/search Хабарҳои охирини футбол"
        )
        return

    await typing(update)

    try:
        answer = await ask_search(question)

        save_message(
            user.id,
            "user",
            "[Search] " + question,
        )

        save_message(user.id, "model", answer)

        await send_answer(
            update.message,
            user.id,
            answer,
        )

    except Exception:
        log.exception("Search failed")

        await update.message.reply_text(
            "❌ Ҷустуҷӯи интернетӣ ҳоло дастрас нест. "
            "Каме дертар кӯшиш кунед."
        )


# =====================================================
# ADMIN PANEL
# =====================================================

def is_admin(user_id):
    return ADMIN_ID != 0 and user_id == ADMIN_ID


async def admin_command(update, context):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text(
            "⛔ Дастрасӣ иҷозат дода нашуд."
        )
        return

    await update.message.reply_text(
        "👨‍💻 ADMIN PANEL\n\n"
        "/stats — омор\n"
        "/broadcast матн — ирсоли паём"
    )


async def stats_command(update, context):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text(
            "⛔ Дастрасӣ иҷозат дода нашуд."
        )
        return

    with db_connect() as db:
        users = db.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0]

        messages = db.execute(
            "SELECT COUNT(*) FROM messages"
        ).fetchone()[0]

        voice_users = db.execute(
            "SELECT COUNT(*) FROM users WHERE voice_enabled=1"
        ).fetchone()[0]

    await update.message.reply_text(
        "📊 AI ASSISTANT PRO — STATISTICS\n\n"
        f"👥 Истифодабарандагон: {users}\n"
        f"💬 Паёмҳо: {messages}\n"
        f"🔊 Овози фаъол: {voice_users}"
    )


async def broadcast_command(update, context):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text(
            "⛔ Дастрасӣ иҷозат дода нашуд."
        )
        return

    text = " ".join(context.args).strip()

    if not text:
        await update.message.reply_text(
            "Истифода:\n/broadcast Салом!"
        )
        return

    with db_connect() as db:
        rows = db.execute(
            "SELECT user_id FROM users"
        ).fetchall()

    sent = 0
    failed = 0

    status = await update.message.reply_text(
        "📢 Ирсоли паём оғоз шуд..."
    )

    for (user_id,) in rows:
        try:
            await context.bot.send_message(
                chat_id=user_id,
                text=text,
            )
            sent += 1

        except Exception:
            failed += 1

        await asyncio.sleep(0.05)

    await status.edit_text(
        f"📢 Ирсол анҷом ёфт.\n\n"
        f"✅ Расид: {sent}\n"
        f"❌ Нарасид: {failed}"
    )


# =====================================================
# TEXT HANDLER
# =====================================================

async def text_handler(update, context):
    user = update.effective_user
    message = update.message
    question = (message.text or "").strip()

    if not question:
        return

    register_user(user)
    await typing(update)

    current = types.Content(
        role="user",
        parts=[
            types.Part.from_text(text=question)
        ],
    )

    try:
        history = load_history(user.id)

        answer = await ask_gemini(
            history + [current]
        )

        save_message(user.id, "user", question)
        save_message(user.id, "model", answer)

        await send_answer(
            message,
            user.id,
            answer,
        )

    except Exception:
        log.exception("Text request failed")

        await message.reply_text(
            "❌ Ҳоло сервери AI ҷавоб дода натавонист.\n"
            "Лутфан каме дертар такрор кунед."
        )


# =====================================================
# PHOTO HANDLER
# =====================================================

async def photo_handler(update, context):
    user = update.effective_user
    message = update.message

    register_user(user)

    try:
        photo = message.photo[-1]

        if photo.file_size and photo.file_size > MAX_MEDIA_SIZE:
            await message.reply_text(
                "Сурат хеле калон аст."
            )
            return

        telegram_file = await context.bot.get_file(
            photo.file_id
        )

        buffer = io.BytesIO()

        await telegram_file.download_to_memory(
            out=buffer
        )

        image_bytes = buffer.getvalue()

        caption = (
            message.caption or "Ин суратро таҳлил кун."
        ).strip()

        current = types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=caption),
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/jpeg",
                ),
            ],
        )

        await typing(update)

        history = load_history(user.id)

        answer = await ask_gemini(
            history + [current]
        )

        save_message(
            user.id,
            "user",
            "[Сурат] " + caption,
        )

        save_message(user.id, "model", answer)

        await send_answer(
            message,
            user.id,
            answer,
        )

    except Exception:
        log.exception("Photo processing failed")

        await message.reply_text(
            "❌ Суратро таҳлил карда натавонистам. "
            "Каме дертар такрор кунед."
        )


# =====================================================
# VOICE / AUDIO HANDLER
# =====================================================

async def audio_handler(update, context):
    user = update.effective_user
    message = update.message

    register_user(user)

    try:
        media = message.voice or message.audio

        if not media:
            return

        if media.file_size and media.file_size > MAX_MEDIA_SIZE:
            await message.reply_text(
                "Файли овозӣ хеле калон аст."
            )
            return

        telegram_file = await context.bot.get_file(
            media.file_id
        )

        buffer = io.BytesIO()

        await telegram_file.download_to_memory(
            out=buffer
        )

        audio_bytes = buffer.getvalue()

        mime_type = mimetypes.guess_type(
            telegram_file.file_path or ""
        )[0] or "audio/ogg"

        prompt = (
            "Listen to this audio. Transcribe and understand "
            "the speaker. Respond helpfully to what was said. "
            "Reply in the same language as the speaker. "
            "If unclear, explain that."
        )

        current = types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=mime_type,
                ),
            ],
        )

        await typing(update)

        history = load_history(user.id)

        answer = await ask_gemini(
            history + [current]
        )

        save_message(
            user.id,
            "user",
            "[Паёми овозӣ]",
        )

        save_message(user.id, "model", answer)

        await send_answer(
            message,
            user.id,
            answer,
        )

    except Exception:
        log.exception("Audio processing failed")

        await message.reply_text(
            "❌ Овозро коркард карда натавонистам. "
            "Метавонед саволро ҳамчун матн фиристед."
        )


# =====================================================
# ERROR HANDLER
# =====================================================

async def error_handler(update, context):
    log.error(
        "Telegram update error: %s",
        context.error,
        exc_info=context.error,
    )


# =====================================================
# MAIN
# =====================================================

def main():
    init_db()

    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .build()
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("id", my_id))
    app.add_handler(CommandHandler("reset", reset_command))

    app.add_handler(CommandHandler("voice", voice_command))
    app.add_handler(CommandHandler("text", text_command))

    app.add_handler(CommandHandler("search", search_command))

    app.add_handler(CommandHandler("admin", admin_command))
    app.add_handler(CommandHandler("stats", stats_command))
    app.add_handler(CommandHandler("broadcast", broadcast_command))

    app.add_handler(
        MessageHandler(filters.PHOTO, photo_handler)
    )

    app.add_handler(
        MessageHandler(
            filters.VOICE | filters.AUDIO,
            audio_handler,
        )
    )

    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            text_handler,
        )
    )

    app.add_error_handler(error_handler)

    log.info(
        "AI Assistant PRO started. Primary: %s | Fallback: %s",
        MODEL,
        FALLBACK_MODEL,
    )

    app.run_polling(
        drop_pending_updates=True
    )


if __name__ == "__main__":
    main()
