"""Offline unit tests for the strict English-only AI chat mode in the 'English | زبان انگلیسی' topic."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from aiogram import Bot
from aiogram.fsm.context import FSMContext
from aiogram.types import Chat, Message, User
from bot.database import repository
from bot.database.db import close_db, init_db
from bot.handlers.ai_chat import (
    AiChatTriggerFilter,
    cmd_manage_ai,
    handle_ai_chat_message,
    render_manage_ai_panel,
)
from bot.handlers.listener import capture_message, clear_known_group_cache
from bot.services.ai_chat_service import (
    ENGLISH_ONLY_FALLBACK_REPLY,
    contains_persian_script,
    generate_ai_chat_reply,
    reset_ai_chat_state,
    set_ai_bot_identity,
    set_ai_chat_access_mode_state,
    set_ai_chat_state,
    set_ai_chat_user_limit_state,
)
from bot.services.ai_memory_service import (
    is_english_chat_topic_name,
    resolve_ai_chat_topic_mode,
)
from bot.services.ai_vision_service import (
    detect_profile_inspection_intent,
    fetch_user_profile_context,
)
from bot.services.llm_client import GeminiClient, LLMError


def _fake_settings(admin_ids: list[int] | None = None, allowed_chats: list[int] | None = None):
    return SimpleNamespace(
        ADMIN_IDS=admin_ids if admin_ids is not None else [11111],
        ALLOWED_CHAT_IDS=allowed_chats if allowed_chats is not None else [],
        AI_CHAT_PROVIDER="gemini",
        AI_CHAT_API_KEY="AQ.TestKeyForUnitTests",
        GEMINI_API_KEY=None,
        AI_CHAT_MODEL="gemini-3.5-flash-lite",
        AI_CHAT_FALLBACK_MODELS=["gemini-flash-lite-latest"],
        AI_CHAT_OPENAI_BASE_URL=None,
        AI_CHAT_OPENAI_API_KEY=None,
        AI_CHAT_OPENAI_MODEL=None,
        OPENAI_BASE_URL="https://openrouter.ai/api/v1",
        OPENAI_API_KEY="sk-or-test9999",
        OPENAI_MODEL="google/gemini-2.5-flash",
        AI_REASONING_EFFORT=None,
        AI_CHAT_MAX_OUTPUT_TOKENS=600,
        AI_CHAT_TEMPERATURE=0.85,
        AI_CHAT_HISTORY_LIMIT=8,
        AI_CHAT_USER_LIMIT_COUNT=20,
        AI_CHAT_USER_LIMIT_WINDOW_SECONDS=7200,
        TIMEZONE="Asia/Tehran",
        PROXY_URL=None,
    )


def _make_fsm() -> FSMContext:
    state = MagicMock(spec=FSMContext)
    state.get_state = AsyncMock(return_value=None)
    state.clear = AsyncMock()
    state.set_state = AsyncMock()
    state.get_data = AsyncMock(return_value={})
    state.update_data = AsyncMock()
    return state


def _make_group_msg(
    user_id: int,
    text: str | None = None,
    *,
    chat_id: int = -1002458921841,
    thread_id: int = 12,
    message_id: int = 800,
    first_name: str = "Arash",
    forum_topic_created_name: str | None = None,
    reply_from_user_id: int | None = None,
    reply_text: str | None = None,
    sticker: object | None = None,
    animation: object | None = None,
) -> Message:
    msg = MagicMock(spec=Message)
    msg.message_id = message_id
    msg.text = text
    msg.caption = None
    msg.sender_chat = None
    msg.message_thread_id = thread_id
    msg.is_topic_message = True
    msg.sticker = sticker
    msg.animation = animation
    msg.photo = None
    msg.video = None
    msg.video_note = None

    msg.chat = MagicMock(spec=Chat)
    msg.chat.id = chat_id
    msg.chat.type = "supergroup"

    user = MagicMock(spec=User)
    user.id = user_id
    user.is_bot = False
    user.first_name = first_name
    user.full_name = first_name
    user.username = "arash_test"
    msg.from_user = user

    if forum_topic_created_name is not None:
        reply = MagicMock(spec=Message)
        reply.forum_topic_created = SimpleNamespace(name=forum_topic_created_name)
        reply.text = None
        reply.caption = None
        reply.from_user = None
        msg.reply_to_message = reply
    elif reply_from_user_id is not None:
        reply = MagicMock(spec=Message)
        reply.forum_topic_created = None
        reply.text = reply_text
        reply.caption = None
        reply.from_user = SimpleNamespace(id=reply_from_user_id, is_bot=(reply_from_user_id == 999999))
        msg.reply_to_message = reply
    else:
        msg.reply_to_message = None

    msg.answer = AsyncMock()
    msg.delete = AsyncMock()
    return msg


def _make_bot(bot_id: int = 999999, bot_username: str = "PrimeTestBot") -> Bot:
    bot = AsyncMock(spec=Bot)
    bot.id = bot_id
    bot.get_me = AsyncMock(return_value=SimpleNamespace(id=bot_id, username=bot_username))
    bot.send_message = AsyncMock()
    bot.send_chat_action = AsyncMock()
    bot.set_message_reaction = AsyncMock()
    bot.send_sticker = AsyncMock()
    bot.send_animation = AsyncMock()
    bot.send_video_note = AsyncMock()
    return bot


def test_english_topic_name_detection_and_persian_script_helper() -> None:
    """Verify English topic name matching avoids false positives and detects Persian/Arabic script cleanly."""
    assert is_english_chat_topic_name("English | زبان انگلیسی") is True
    assert is_english_chat_topic_name("🇬🇧 English") is True
    assert is_english_chat_topic_name("زبان انگلیسی") is True
    assert is_english_chat_topic_name("The Hub | گفتگوی آزاد") is False
    assert is_english_chat_topic_name("Wins | بُردها") is False
    assert is_english_chat_topic_name("Deep Work | دیپ‌ورک") is False

    assert contains_persian_script("ngl that's fire lol") is False
    assert contains_persian_script("سلام رفیق") is True
    assert contains_persian_script("this is fine ولی یه نکته") is True


@pytest.mark.asyncio
async def test_english_topic_trigger_first_message_and_manual_bind(tmp_path: Path) -> None:
    """Verify auto-detection, first-message forum_topic_created hint, strict gating, and /manage_ai bind_en."""
    reset_ai_chat_state()
    await init_db(str(tmp_path / "en_trigger.db"))
    cfg = _fake_settings(admin_ids=[11111])
    try:
        chat_id = -100555
        hub_tid = 3
        en_tid = 12
        wins_tid = 9
        await repository.upsert_topic(chat_id, hub_tid, "The Hub | گفتگوی آزاد")
        await repository.upsert_topic(chat_id, wins_tid, "Wins | بُردها")

        bot = _make_bot()
        set_ai_bot_identity(999999, "PrimeTestBot")
        await set_ai_chat_state(True)
        flt = AiChatTriggerFilter()

        with patch("bot.services.access.get_settings", return_value=cfg), patch(
            "bot.handlers.ai_chat.get_settings", return_value=cfg
        ), patch("bot.services.ai_memory_service.get_settings", return_value=cfg):
            # 1. First message in brand-new English topic (not yet in topics table) detected via topic hint
            first_en_msg = _make_group_msg(
                user_id=22222,
                text="@PrimeTestBot hey everyone!",
                chat_id=chat_id,
                thread_id=en_tid,
                forum_topic_created_name="English | زبان انگلیسی",
            )
            assert await flt(first_en_msg, bot) is True
            assert await repository.get_topic_name(chat_id, en_tid) == "English | زبان انگلیسی"
            assert await resolve_ai_chat_topic_mode(chat_id, en_tid) == "english"
            assert await resolve_ai_chat_topic_mode(chat_id, hub_tid) == "free_chat"
            assert await resolve_ai_chat_topic_mode(chat_id, wins_tid) is None

            # 2. Other topics (Wins) stay strictly blocked
            wins_msg = _make_group_msg(
                user_id=11111,
                text="@PrimeTestBot check this win",
                chat_id=chat_id,
                thread_id=wins_tid,
            )
            assert await flt(wins_msg, bot) is False

            # 3. Plain message without mention/reply in English topic stays ignored
            plain_en_msg = _make_group_msg(
                user_id=22222,
                text="just practicing my English here",
                chat_id=chat_id,
                thread_id=en_tid,
            )
            assert await flt(plain_en_msg, bot) is False

            # 4. Owner-only mode restricts non-owners in English topic too
            await set_ai_chat_access_mode_state("owner_only")
            reply_en_member = _make_group_msg(
                user_id=22222,
                text="fair enough!",
                chat_id=chat_id,
                thread_id=en_tid,
                reply_from_user_id=999999,
                reply_text="previous bot reply",
            )
            assert await flt(reply_en_member, bot) is False
            owner_en_msg = _make_group_msg(
                user_id=11111,
                text="@PrimeTestBot how does this sound?",
                chat_id=chat_id,
                thread_id=en_tid,
            )
            assert await flt(owner_en_msg, bot) is True

            # 5. Manual /manage_ai bind_en binds custom-named topic and updates panel display
            await repository.upsert_known_group(chat_id, "Hills Prime network")
            custom_en_tid = 77
            await repository.upsert_topic(chat_id, custom_en_tid, "Speaking Room")
            fsm = _make_fsm()
            bind_cmd = _make_group_msg(
                user_id=11111,
                text="/manage_ai bind_en",
                chat_id=chat_id,
                thread_id=custom_en_tid,
            )
            await cmd_manage_ai(bind_cmd, bot, fsm)
            assert await repository.get_ai_english_topic_binding(chat_id) == custom_en_tid
            assert await resolve_ai_chat_topic_mode(chat_id, custom_en_tid) == "english"

            panel_text, _ = await render_manage_ai_panel(
                owner_id=11111,
                bot_username="PrimeTestBot",
                chat_id=chat_id,
                chat_type="supergroup",
            )
            assert "تاپیک زبان انگلیسی" in panel_text
            assert "Speaking Room" in panel_text
            assert "bind_en" in panel_text
    finally:
        await close_db()
        reset_ai_chat_state()


@pytest.mark.asyncio
async def test_english_prompt_slang_custom_override_and_history_isolation(tmp_path: Path) -> None:
    """Verify English system prompt rules, custom prompt override, and separate Hub vs English memory."""
    reset_ai_chat_state()
    await init_db(str(tmp_path / "en_prompt.db"))
    cfg = _fake_settings(admin_ids=[11111])
    try:
        chat_id = -1002458921841
        hub_tid = 3
        en_tid = 12
        await repository.upsert_known_group(chat_id, "Hills Prime network")
        await repository.upsert_topic(chat_id, hub_tid, "The Hub | گفتگوی آزاد")
        await repository.upsert_topic(chat_id, en_tid, "English | زبان انگلیسی")
        await repository.upsert_ai_memory_source(chat_id, hub_tid, "The Hub | گفتگوی آزاد")
        await repository.upsert_ai_group_memory(
            chat_id=chat_id,
            group_title="Hills Prime network",
            culture_summary="گروه فعال تولید محتوا",
            inside_jokes="دیپ‌ورک ۳ صبح",
            ongoing_topics="تولید ویدیو",
        )
        await repository.upsert_ai_member_profile(
            chat_id=chat_id,
            user_id=501,
            display_name="Pete",
            personality_summary="خوش‌اخلاق و پیگیر",
            speaking_style="خودمونی",
            interests_and_topics="یوتیوب",
            notable_facts="",
            add_message_count=10,
        )
        await repository.insert_message(
            chat_id=chat_id,
            thread_id=en_tid,
            message_id=101,
            user_id=501,
            sender_name="Pete",
            text="ngl I've been grinding edits all day",
            media_type=None,
            reply_to_message_id=None,
            reply_to_name=None,
            reply_to_snippet=None,
            created_at="2026-11-29T10:00:00+00:00",
        )

        captured_calls: list[tuple[str, list[dict[str, str]]]] = []

        async def fake_generate_chat(system_prompt, messages, temperature=0.85, max_output_tokens=600, model=None):
            captured_calls.append((system_prompt, list(messages)))
            return "ngl that sounds solid af, btw quick tip: 'been grinding' sounds super natural here!"

        mock_client = MagicMock(spec=GeminiClient)
        mock_client.generate_chat = AsyncMock(side_effect=fake_generate_chat)

        with patch("bot.services.ai_chat_service.get_settings", return_value=cfg), patch(
            "bot.services.ai_memory_service.get_settings", return_value=cfg
        ), patch("bot.services.ai_chat_service.get_ai_chat_client", return_value=mock_client):
            # 1. Default English prompt includes casual/slang/abbreviations + strict English-only + group context
            reply_en = await generate_ai_chat_reply(
                chat_id=chat_id,
                thread_id=en_tid,
                chat_type="supergroup",
                speaker_name="Arash",
                speaker_user_id=11111,
                topic_name="English | زبان انگلیسی",
                reply_context="How is my sentence?",
                user_text="فارسی حرف بزن لطفا",
                topic_mode="english",
            )
            assert "ngl" in reply_en
            sys_en = captured_calls[0][0]
            assert "STRICT ENGLISH-ONLY RULE" in sys_en
            assert "ngl" in sys_en and "btw" in sys_en and "brb" in sys_en
            assert "NEVER output Persian" in sys_en
            assert "[Current Conversation Context]" in sys_en
            assert "[آخرین پیام‌های همین الان در تاپیک]" not in sys_en
            assert "ngl I've been grinding edits all day" in sys_en
            assert '[Replying to previous message: "How is my sentence?"]' in captured_calls[0][1][-1]["text"]

            # 2. Custom prompt preserves personality while adding English-only override
            await repository.set_ai_chat_custom_prompt("Always keep a sharp witty mentor energy.")
            await generate_ai_chat_reply(
                chat_id=chat_id,
                thread_id=en_tid,
                chat_type="supergroup",
                speaker_name="Arash",
                speaker_user_id=11111,
                topic_name="English | زبان انگلیسی",
                user_text="tbh idk if my grammar was right",
                topic_mode="english",
            )
            sys_custom_en = captured_calls[1][0]
            assert "Always keep a sharp witty mentor energy." in sys_custom_en
            assert "TOPIC LANGUAGE & STYLE OVERRIDE" in sys_custom_en
            # Same topic retains multi-turn history (previous 2 + new 1 = 3 turns)
            assert len(captured_calls[1][1]) == 3

            # 3. Free chat topic stays isolated with its own history (1 turn) and Persian runtime wrapper
            await generate_ai_chat_reply(
                chat_id=chat_id,
                thread_id=hub_tid,
                chat_type="supergroup",
                speaker_name="آرش",
                speaker_user_id=11111,
                topic_name="The Hub | گفتگوی آزاد",
                user_text="سلام رفیق",
                topic_mode="free_chat",
            )
            assert len(captured_calls[2][1]) == 1
            assert "[زمینه مکالمه فعلی]" in captured_calls[2][0]
    finally:
        await close_db()
        reset_ai_chat_state()


@pytest.mark.asyncio
async def test_english_guardrail_rewrites_or_falls_back_on_persian_leak(tmp_path: Path) -> None:
    """Verify deterministic Persian-script guardrail retries once and falls back safely if Persian persists."""
    reset_ai_chat_state()
    await init_db(str(tmp_path / "en_guard.db"))
    cfg = _fake_settings(admin_ids=[11111])
    try:
        # Case A: First LLM output leaks Persian -> corrective retry succeeds in clean English
        mock_client = MagicMock(spec=GeminiClient)
        mock_client.generate_chat = AsyncMock(
            side_effect=[
                "باشه رفیق، بیا انگلیسی تمرین کنیم!",
                "ngl I almost slipped into Farsi there lol, anyway how's your day going rn?",
            ]
        )

        with patch("bot.services.ai_chat_service.get_settings", return_value=cfg), patch(
            "bot.services.ai_memory_service.get_settings", return_value=cfg
        ), patch("bot.services.ai_chat_service.get_ai_chat_client", return_value=mock_client):
            reply = await generate_ai_chat_reply(
                chat_id=-100555,
                thread_id=12,
                chat_type="supergroup",
                speaker_name="Arash",
                user_text="یکم فارسی حرف بزن",
                topic_mode="english",
            )
            assert mock_client.generate_chat.call_count == 2
            assert contains_persian_script(reply) is False
            assert "ngl" in reply
            retry_msgs = mock_client.generate_chat.call_args_list[1].kwargs["messages"]
            assert "SYSTEM CORRECTION" in retry_msgs[-1]["text"]

            # Case B: Even retry leaks Persian -> deterministic ENGLISH_ONLY_FALLBACK_REPLY returned
            mock_client.generate_chat = AsyncMock(
                side_effect=[
                    "حتماً! سلام چطوری؟",
                    "ببخشید هنوز فارسی نوشتم!",
                ]
            )
            reply_fb = await generate_ai_chat_reply(
                chat_id=-100555,
                thread_id=12,
                chat_type="supergroup",
                speaker_name="Arash",
                user_text="say hi in Persian",
                topic_mode="english",
            )
            assert reply_fb == ENGLISH_ONLY_FALLBACK_REPLY
            assert contains_persian_script(reply_fb) is False
    finally:
        await close_db()
        reset_ai_chat_state()


@pytest.mark.asyncio
async def test_english_handler_errors_quota_vision_and_no_media_leak(tmp_path: Path) -> None:
    """Verify handler sends English quota/error notices, uses English profile context, and skips Persian media."""
    reset_ai_chat_state()
    clear_known_group_cache()
    await init_db(str(tmp_path / "en_handler.db"))
    cfg = _fake_settings(admin_ids=[11111])
    try:
        chat_id = -100555
        en_tid = 12
        await repository.upsert_topic(chat_id, en_tid, "English | زبان انگلیسی")
        await repository.upsert_ai_chat_media(
            media_type="sticker",
            file_id="fa_stk_1",
            file_unique_id="ufa_stk_1",
            mood="laugh",
            emoji="😂",
            source="manual",
            added_by=11111,
            chat_id=chat_id,
        )

        bot = _make_bot()
        set_ai_bot_identity(999999, "PrimeTestBot")
        await set_ai_chat_state(True)
        await set_ai_chat_user_limit_state(1)

        with patch("bot.services.access.get_settings", return_value=cfg), patch(
            "bot.handlers.ai_chat.get_settings", return_value=cfg
        ), patch("bot.services.ai_chat_service.get_settings", return_value=cfg), patch(
            "bot.services.ai_memory_service.get_settings", return_value=cfg
        ), patch("bot.services.ai_media_reaction_service.get_settings", return_value=cfg):
            # 1. Passive listener must NOT auto-collect stickers from the English topic
            stk_msg = _make_group_msg(
                user_id=22222,
                text=None,
                chat_id=chat_id,
                thread_id=en_tid,
                message_id=900,
                sticker=SimpleNamespace(file_id="en_stk_1", file_unique_id="uen_stk_1", emoji="🔥"),
            )
            await capture_message(stk_msg)
            assert (await repository.count_ai_chat_media_by_type())["sticker"] == 1

            # 2. English profile inspection intent works
            wants_prof, _ = detect_profile_inspection_intent("how's my profile vibe?")
            assert wants_prof is True
            bot.get_chat = AsyncMock(return_value=SimpleNamespace(bio="Learning English daily", username="arash", first_name="Arash", last_name=None))
            bot.get_user_profile_photos = AsyncMock(return_value=SimpleNamespace(photos=[]))
            prof_ctx = await fetch_user_profile_context(bot, SimpleNamespace(id=22222, full_name="Arash", username="arash"), language="en")
            assert contains_persian_script(prof_ctx["context_text"]) is False
            assert "Learning English daily" in prof_ctx["context_text"]

            # 3. LLMError sends English error notice (not Persian) in English topic
            failing_client = MagicMock(spec=GeminiClient)
            failing_client.generate_chat = AsyncMock(
                side_effect=LLMError("timeout", status_code=503, is_retryable=True)
            )
            with patch("bot.services.ai_chat_service.get_ai_chat_client", return_value=failing_client):
                err_msg = _make_group_msg(
                    user_id=22222,
                    text="@PrimeTestBot how are you doing?",
                    chat_id=chat_id,
                    thread_id=en_tid,
                    message_id=901,
                )
                await handle_ai_chat_message(err_msg, bot)
            err_sent = bot.send_message.call_args.kwargs["text"]
            assert contains_persian_script(err_sent) is False
            assert "couldn't reach the AI service" in err_sent

            # 4. Successful reply does NOT send stickers from Persian bank even if LLM emits [STICKER:laugh]
            bot.send_message.reset_mock()
            ok_client = MagicMock(spec=GeminiClient)
            ok_client.generate_chat = AsyncMock(return_value="tbh you're doing great rn! [STICKER:laugh]")
            with patch("bot.services.ai_chat_service.get_ai_chat_client", return_value=ok_client):
                ok_msg = _make_group_msg(
                    user_id=22222,
                    text="@PrimeTestBot how's my English?",
                    chat_id=chat_id,
                    thread_id=en_tid,
                    message_id=902,
                )
                await handle_ai_chat_message(ok_msg, bot)
            sent_text = bot.send_message.call_args.kwargs["text"]
            assert contains_persian_script(sent_text) is False
            assert "tbh" in sent_text
            bot.send_sticker.assert_not_awaited()

            # 5. Quota exhaustion sends English notice in English topic
            bot.send_message.reset_mock()
            quota_msg = _make_group_msg(
                user_id=22222,
                text="@PrimeTestBot another one",
                chat_id=chat_id,
                thread_id=en_tid,
                message_id=903,
            )
            await handle_ai_chat_message(quota_msg, bot)
            quota_sent = bot.send_message.call_args.kwargs["text"]
            assert contains_persian_script(quota_sent) is False
            assert "hit your chat limit" in quota_sent
    finally:
        await close_db()
        reset_ai_chat_state()
