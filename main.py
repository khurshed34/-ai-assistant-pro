
import os
import io
import time
import random
import sqlite3
import logging
import asyncio
import mimetypes

from collections import defaultdict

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

# ==========================================
# CONFIG
# ==========================================

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ADMIN_ID = int(os.getenv("ADMIN_ID", "0") or "0")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", MODEL)

FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL", "gemini-3.6-flash"
)

TTS_MODEL = os.getenv(
    "GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview"
)

DB_NAME = "ai_bot.sqlite3"
MAX_HISTORY = 6
MAX_MEDIA_SIZE = 15 * 1024 * 1024

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is missing")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

log = logging.getLogger("AI_ASSISTANT_PRO")

client = genai.Client(api_key=GEMINI_API_KEY)

user_locks = defaultdict(asyncio.Lock)
gemini_semaphore = asyncio.Semaphore(5)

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

# ==========================================
# DATABASE
# ==========================================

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

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_user
            ON messages(user_id, id)
        """)

        db.commit()


def register_user(user):
    if not user:
        return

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


def save_message(user_id, role, content):
    with db_connect() as db:
        db.execute(
            """
            INSERT INTO messages (user_id, role, content)
            VALUES (?, ?, ?)
            """,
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

    return [
        types.Content(
            role=role,
            parts=[types.Part.from_text(text=content)],
        )
        for role, content in rows
    ]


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


# ==========================================
# RETRY
# ==========================================

def is_temporary_error(error):
    code = getattr(error, "code", None)
    name = type(error).__name__.lower()
    msg = str(error).lower()

    if code in (408, 429, 500, 502, 503, 504):
        return True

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
        or any(word in msg for word in indicators)
    )


def retry_call(function, *args, attempts=2, **kwargs):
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

            delay = 2 + random.uniform(0, 2)

            log.warning(
                "Temporary API error. Attempt %s/%s. Retry in %.1f sec",
                attempt,
                attempts,
                delay,
            )

            time.sleep(delay)

    raise last_error


# ==========================================
# GEMINI FAST + FULL
# ==========================================

def generate_with_model(model, contents, fast=False):

    if fast:
        instruction = """
        Give a quick, short and useful answer.
        Use exactly the same language as the user.
        Maximum 2-4 short sentences.
        Answer the main question directly.
        Do not invent facts.
        """
        token_limit = 220

    else:
        instruction = """
        Give a complete, detailed and helpful answer.
        Use exactly the same language as the user.
        Explain important details.
        Give examples when useful.
        Do not invent facts.
        """

        token_limit = 2500

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT + "\n" + instruction,
        temperature=0.35,
        max_output_tokens=token_limit,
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


def gemini_generate(contents, fast=False):

    selected_model = FAST_MODEL if fast else MODEL

    try:
        return generate_with_model(
            selected_model,
            contents,
            fast=fast,
        )

    except Exception:
        log.exception("Primary model failed")

        if FALLBACK_MODEL == selected_model:
            raise

        log.warning(
            "Trying fallback model: %s",
            FALLBACK_MODEL,
        )

        return generate_with_model(
            FALLBACK_MODEL,
            contents,
            fast=fast,
        )


async def ask_gemini(contents, fast=False):

    started = time.monotonic()

    async with gemini_semaphore:
        answer = await asyncio.to_thread(
            gemini_generate,
            contents,
            fast,
        )

    elapsed = time.monotonic() - started

    log.info(
        "Gemini %s answer completed in %.2f seconds",
        "FAST" if fast else "FULL",
        elapsed,
    )

    return answer


# ==========================================
# GOOGLE SEARCH
# ==========================================

def gemini_search(question):

    def request(model):
        return client.interactions.create(
            model=model,
            input=(
                SYSTEM_PROMPT
                + "\nSearch the web using Google Search. "
                + "Answer in the same language. "
                + "Do not invent sources.\n\n"
                + question
            ),
            tools=[{"type": "google_search"}],
        )

    try:
        interaction = retry_call(request, MODEL)

    except Exception:
        log.exception("Primary search failed")
        interaction = retry_call(request, FALLBACK_MODEL)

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

                    if url and url not in [x[1] for x in sources]:
                        sources.append((title, url))

    if sources:
        answer += "\n\nSources:\n"
        answer += "\n".join(
            f"• {title}: {url}"
            for title, url in sources[:6]
        )

    if not answer.strip():
        raise RuntimeError("Empty search response")

    return answer.strip()


async def ask_search(question):
    async with gemini_semaphore:
        return await asyncio.to_thread(
            gemini_search,
            question,
        )


# ==========================================
# TEXT TO SPEECH
# ==========================================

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


# ==========================================
# TELEGRAM HELPERS
# ==========================================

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
        await message.reply_text("🔊 Овоз тайёр мешавад...")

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
            "🔊 Матн фиристода шуд, аммо овоз ҳоло дастрас нест."
        )


async def create_waiting_message(message):
    return await message.reply_text(
        "⏳ Лутфан каме сабр кунед...\n\n"
        "🤖 Саволи шумо коркард шуда истодааст.\n"
        "📨 Ҷавоб ҳозир фиристода мешавад!"
    )


# ==========================================
# COMMANDS
# ==========================================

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
        "/voice — фаъол кардани овоз\n"
        "/text — танҳо матн\n"
        "/search савол — ҷустуҷӯи интернет\n"
        "/reset — тоза кардани хотира\n"
        "/id — Telegram ID\n"
        "/help — маълумот"
    )


async def help_command(update, context):
    await update.message.reply_text(
        "🤖 AI Assistant PRO\n\n"
        "Саволро бо ҳар забон навис.\n"
        "/search савол — ҷустуҷӯи интернет\n"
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
        "🧹 Хотираи суҳбат тоза шуд."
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
        "✍️ Ҳолати матнӣ фаъол шуд."
    )


# ==========================================
# SEARCH COMMAND
# ==========================================

async def search_command(update, context):
    user = update.effective_user
    register_user(user)

    question = " ".join(context.args).strip()

    if not question:
        await update.message.reply_text(
            "Мисол:\n/search Хабарҳои охирини футбол"
        )
        return

    status = await create_waiting_message(update.message)

    try:
        answer = await ask_search(question)

        save_message(user.id, "user", "[Search] " + question)
        save_message(user.id, "model", answer)

        await status.edit_text("✅ Ҷустуҷӯ анҷом ёфт!")

        await send_answer(
            update.message,
            user.id,
            answer,
        )

    except Exception:
        log.exception("Search failed")

        await status.edit_text(
            "❌ Ҷустуҷӯ ҳоло дастрас нест. Баъдтар кӯшиш кунед."
        )


# ==========================================
# ADMIN
# ==========================================

def is_admin(user_id):
    return ADMIN_ID != 0 and user_id == ADMIN_ID


async def admin_command(update, context):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text("⛔ Дастрасӣ манъ аст.")
        return

    await update.message.reply_text(
        "👨‍💻 ADMIN PANEL\n\n"
        "/stats — омор\n"
        "/broadcast матн — ирсоли паём"
    )


async def stats_command(update, context):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text("⛔ Дастрасӣ манъ аст.")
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
        "📊 AI ASSISTANT PRO\n\n"
        f"👥 Истифодабарандагон: {users}\n"
        f"💬 Паёмҳо: {messages}\n"
        f"🔊 Овози фаъол: {voice_users}"
    )


async def broadcast_command(update, context):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text("⛔ Дастрасӣ манъ аст.")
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
        "📢 Ирсол оғоз шуд..."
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


# ==========================================
# TEXT HANDLER - FAST + FULL + WAITING
# ==========================================

async def text_handler(update, context):
    user = update.effective_user
    message = update.message
    question = (message.text or "").strip()

    if not question:
        return

    register_user(user)

    async with user_locks[user.id]:

        status = await create_waiting_message(message)

        current = types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=question)
            ],
        )

        try:
            history = load_history(user.id)
            contents = history + [current]

            # 1. FAST ANSWER

            quick_answer = None

            try:
                quick_answer = await ask_gemini(
                    contents,
                    fast=True,
                )

                await status.edit_text(
                    "⚡ Ҷавоби зуд омода шуд!\n\n"
                    "📚 Ҷавоби пурра тайёр шуда истодааст..."
                )

                await send_long_text(
                    message,
                    "⚡ ҶАВОБИ ЗУД:\n\n" + quick_answer,
                )

            except Exception:
                log.exception("Fast answer failed")

                await status.edit_text(
                    "⏳ Ҷавоби пурра тайёр шуда истодааст..."
                )

            # 2. FULL ANSWER

            await typing(update)

            full_answer = await ask_gemini(
                contents,
                fast=False,
            )

            # Save conversation

            save_message(
                user.id,
                "user",
                question,
            )

            save_message(
                user.id,
                "model",
                full_answer,
            )

            # Update waiting message

            await status.edit_text(
                "✅ Ҷавоб омода шуд!\n\n"
                "📨 Ҷавоби пурра фиристода мешавад."
            )

            # Send complete answer

            await send_answer(
                message,
                user.id,
                full_answer,
            )

        except Exception:
            log.exception("Text request failed")

            try:
                await status.edit_text(
                    "❌ Сервери AI ҳоло ҷавоб дода натавонист.\n"
                    "Каме дертар кӯшиш кунед."
                )
            except Exception:
                await message.reply_text(
                    "❌ Сервери AI ҳоло ҷавоб дода натавонист."
                )


# ==========================================
# PHOTO HANDLER
# ==========================================

async def photo_handler(update, context):
    user = update.effective_user
    message = update.message

    register_user(user)

    async with user_locks[user.id]:
        status = await create_waiting_message(message)

        try:
            photo = message.photo[-1]

            telegram_file = await context.bot.get_file(
                photo.file_id
            )

            buffer = io.BytesIO()

            await telegram_file.download_to_memory(
                out=buffer
            )

            image_bytes = buffer.getvalue()

            if len(image_bytes) > MAX_MEDIA_SIZE:
                await status.edit_text(
                    "❌ Сурат хеле калон аст."
                )
                return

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

            history = load_history(user.id)

            answer = await ask_gemini(
                history + [current],
                fast=False,
            )

            save_message(
                user.id,
                "user",
                "[Сурат] " + caption,
            )

            save_message(user.id, "model", answer)

            await status.edit_text(
                "✅ Таҳлили сурат анҷом ёфт!"
            )

            await send_answer(
                message,
                user.id,
                answer,
            )

        except Exception:
            log.exception("Photo processing failed")

            await status.edit_text(
                "❌ Суратро таҳлил карда натавонистам."
            )


# ==========================================
# AUDIO HANDLER
# ==========================================

async def audio_handler(update, context):
    user = update.effective_user
    message = update.message

    register_user(user)

    async with user_locks[user.id]:
        status = await create_waiting_message(message)

        try:
            media = message.voice or message.audio

            if not media:
                return

            telegram_file = await context.bot.get_file(
                media.file_id
            )

            buffer = io.BytesIO()

            await telegram_file.download_to_memory(
                out=buffer
            )

            audio_bytes = buffer.getvalue()

            if len(audio_bytes) > MAX_MEDIA_SIZE:
                await status.edit_text(
                    "❌ Файли овозӣ хеле калон аст."
                )
                return

            mime_type = (
                mimetypes.guess_type(
                    telegram_file.file_path or ""
                )[0] or "audio/ogg"
            )

            prompt = (
                "Listen to this audio. Transcribe and understand "
                "the speaker. Respond helpfully in the same language."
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

            history = load_history(user.id)

            answer = await ask_gemini(
                history + [current],
                fast=False,
            )

            save_message(
                user.id,
                "user",
                "[Паёми овозӣ]",
            )

            save_message(user.id, "model", answer)

            await status.edit_text(
                "✅ Овоз коркард шуд!"
            )

            await send_answer(
                message,
                user.id,
                answer,
            )

        except Exception:
            log.exception("Audio processing failed")

            await status.edit_text(
                "❌ Овозро коркард карда натавонистам."
            )


# ==========================================
# ERROR HANDLER
# ==========================================

async def error_handler(update, context):
    log.error(
        "Telegram update error: %s",
        context.error,
        exc_info=context.error,
    )


# ==========================================
# MAIN
# ==========================================

def main():
    init_db()

    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .concurrent_updates(8)
        .connect_timeout(30)
        .read_timeout(60)
        .write_timeout(40)
        .pool_timeout(30)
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

    log.info("================================")
    log.info("AI ASSISTANT PRO STARTED")
    log.info("Primary: %s", MODEL)
    log.info("Fast model: %s", FAST_MODEL)
    log.info("Fallback: %s", FALLBACK_MODEL)
    log.info("Concurrent updates: 8")
    log.info("History: %s", MAX_HISTORY)
    log.info("Fast + Full Answer: ENABLED")
    log.info("Waiting message: ENABLED")
    log.info("Polling active")
    log.info("================================")

    app.run_polling(
        poll_interval=0.5,
        timeout=30,
        drop_pending_updates=False,
        bootstrap_retries=-1,
    )


if __name__ == "__main__":
    main()
