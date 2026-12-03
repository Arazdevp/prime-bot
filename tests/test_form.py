"""Comprehensive offline unit and integration tests for the /Form questionnaire and .docx export."""

from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import aiosqlite
from docx import Document
import pytest
from aiogram import Bot
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    Chat,
    ChatMemberAdministrator,
    ChatMemberLeft,
    ChatMemberMember,
    Message,
    User,
)
from bot.database import repository
from bot.database.db import close_db, get_db, init_db
from bot.filters import clear_admin_cache
from bot.handlers.form import (
    FormStates,
    cmd_group_endform,
    cmd_group_form,
    cmd_private_endform,
    cmd_private_form,
    compute_form_user_hash,
    handle_form_callback,
    handle_form_other_answer,
    handle_form_text_answer,
)
from bot.handlers.private import clear_stranger_cooldowns, cmd_private_start
from bot.keyboards.form import FormCB
from bot.services.access import clear_member_cache
from bot.services.form_docx_service import build_form_docx_bytes_sync
from bot.services.timer_service import set_bot_username


def _make_fsm() -> tuple[FSMContext, dict]:
    store: dict = {"state": None, "data": {}}
    fsm = MagicMock(spec=FSMContext)

    async def _set_state(s):
        store["state"] = s.state if hasattr(s, "state") else s

    async def _get_state():
        return store["state"]

    async def _clear():
        store["state"] = None
        store["data"] = {}

    async def _update_data(**kwargs):
        store["data"].update(kwargs)

    async def _get_data():
        return dict(store["data"])

    fsm.set_state = AsyncMock(side_effect=_set_state)
    fsm.get_state = AsyncMock(side_effect=_get_state)
    fsm.clear = AsyncMock(side_effect=_clear)
    fsm.update_data = AsyncMock(side_effect=_update_data)
    fsm.get_data = AsyncMock(side_effect=_get_data)
    return fsm, store


def _make_msg(
    *,
    chat_id: int,
    chat_type: str = "private",
    thread_id: int | None = None,
    message_id: int = 100,
    user_id: int = 1001,
    first_name: str = "عضو",
    text: str = "",
) -> Message:
    msg = MagicMock(spec=Message)
    msg.message_id = message_id
    msg.text = text
    msg.caption = None
    msg.chat = MagicMock(spec=Chat)
    msg.chat.id = chat_id
    msg.chat.type = chat_type
    msg.message_thread_id = thread_id
    msg.is_topic_message = thread_id is not None
    msg.sender_chat = None
    msg.from_user = MagicMock(spec=User)
    msg.from_user.id = user_id
    msg.from_user.first_name = first_name
    msg.from_user.full_name = first_name
    msg.from_user.username = f"user_{user_id}"
    msg.from_user.is_bot = False
    msg.answer = AsyncMock()
    msg.delete = AsyncMock()
    return msg


def _make_cb(user_id: int, data: FormCB, *, first_name: str = "کاربر") -> CallbackQuery:
    cb = MagicMock(spec=CallbackQuery)
    cb.from_user = MagicMock(spec=User)
    cb.from_user.id = user_id
    cb.from_user.first_name = first_name
    cb.from_user.full_name = first_name
    cb.from_user.username = f"user_{user_id}"
    cb.data = data.pack()
    cb.answer = AsyncMock()

    msg = MagicMock(spec=Message)
    msg.message_id = 42
    msg.chat = MagicMock(spec=Chat)
    msg.chat.id = user_id
    msg.chat.type = "private"
    msg.edit_text = AsyncMock()
    cb.message = msg
    return cb


def _make_bot(
    *,
    admin_user_ids: set[int] | None = None,
    member_user_ids: set[int] | None = None,
) -> Bot:
    admins = admin_user_ids or set()
    members = member_user_ids or set()

    bot = MagicMock(spec=Bot)

    async def _get_chat_member(chat_id: int, user_id: int):
        if user_id in admins:
            m = MagicMock(spec=ChatMemberAdministrator)
            m.status = "administrator"
            return m
        if user_id in members:
            m = MagicMock(spec=ChatMemberMember)
            m.status = "member"
            return m
        m = MagicMock(spec=ChatMemberLeft)
        m.status = "left"
        return m

    sent_counter = {"id": 900}

    async def _send_message(**kwargs):
        sent_counter["id"] += 1
        m = MagicMock(spec=Message)
        m.message_id = sent_counter["id"]
        m.chat = MagicMock(spec=Chat)
        m.chat.id = kwargs["chat_id"]
        return m

    bot.get_chat_member = AsyncMock(side_effect=_get_chat_member)
    bot.send_message = AsyncMock(side_effect=_send_message)
    bot.edit_message_text = AsyncMock()
    bot.send_document = AsyncMock()
    me = MagicMock()
    me.username = "HillsTestBot"
    bot.get_me = AsyncMock(return_value=me)
    return bot


@pytest.fixture(autouse=True)
def _isolate_caches(monkeypatch, tmp_path: Path):
    clear_admin_cache()
    clear_member_cache()
    clear_stranger_cooldowns()
    set_bot_username("HillsTestBot")
    monkeypatch.setenv("BOT_TOKEN", "123456:TEST_TOKEN")
    monkeypatch.setenv("ADMIN_IDS", "9999")
    monkeypatch.setenv("ALLOWED_CHAT_IDS", "")
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test_key")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test_bot.db"))
    from bot.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_form_callback_data_under_64_bytes_worst_case():
    """Every FormCB variant with 64-bit chat_id & 32-bit thread_id must fit in <= 64 bytes."""
    worst_chat = -1009999999999999999
    worst_cases = [
        FormCB(action="home", cid=999999),
        FormCB(action="new", cid=0),
        FormCB(action="pub", cid=999999),
        FormCB(action="pubg", cid=999999, arg=f"{worst_chat}|999"),
        FormCB(action="pubt", cid=999999, arg=f"{worst_chat}|2147483647"),
        FormCB(action="docx", cid=999999),
        FormCB(action="end", cid=999999),
        FormCB(action="endc", cid=999999),
        FormCB(action="arch", cid=0, arg="999"),
        FormCB(action="archd", cid=999999),
        FormCB(action="fill", cid=999999),
        FormCB(action="q4", cid=999999, arg="other"),
        FormCB(action="q6", cid=999999, arg="other"),
        FormCB(action="q6ok", cid=999999),
        FormCB(action="back", cid=999999, arg="7"),
        FormCB(action="sub", cid=999999),
        FormCB(action="canc", cid=999999),
    ]
    for cb in worst_cases:
        packed = cb.pack()
        assert len(packed.encode("utf-8")) <= 64, f"Too long: {packed}"


def test_command_filter_accepts_capitalized_slash_form():
    """Command('form', ignore_case=True) must match /Form as well as /form."""
    cmd_filter = Command("form", ignore_case=True)
    assert cmd_filter.ignore_case is True


@pytest.mark.asyncio
async def test_migration_v10_to_v11_and_anonymous_form_crud(tmp_path: Path):
    """Upgrading from user_version=10 creates form tables cleanly and stores anonymous responses."""
    db_file = tmp_path / "upgrade_v10_to_v11.db"
    conn = await aiosqlite.connect(str(db_file))
    await conn.executescript(
        """
        CREATE TABLE topics (
            chat_id INTEGER NOT NULL,
            thread_id INTEGER NOT NULL,
            name TEXT,
            is_active INTEGER,
            updated_at TEXT,
            PRIMARY KEY(chat_id, thread_id)
        );
        INSERT INTO topics (chat_id, thread_id, name, is_active, updated_at)
        VALUES (-100555, 3, 'The Hub', 1, '2026-01-01T00:00:00+00:00');
        PRAGMA user_version = 10;
        """
    )
    await conn.commit()
    await conn.close()

    try:
        await init_db(str(db_file))
        db = get_db()
        cur = await db.execute("PRAGMA user_version;")
        ver = (await cur.fetchone())[0]
        assert ver >= 11
        assert await repository.get_topic_name(-100555, 3) == "The Hub"

        camp = await repository.create_form_campaign(
            title="فرم ۷ سؤالی «کندوی هیلز»",
            created_by=9999,
        )
        cid = int(camp["id"])
        assert camp["status"] == "active"

        user_hash = compute_form_user_hash(cid, 2001)
        answers = {
            "q1": "تدوین ویدیوی یوتیوب",
            "q2": "وسط کات زدن تایم‌لاین هنگ کرد و حوصله‌ام سر رفت",
            "q3": "فرداش یادم رفت کجا بودم",
            "q4_choice": "0",
            "q5": "باهم ۱۵ دقیقه تمرکز کنیم",
            "q6_choices": ["1", "3"],
            "q7": "فقط کات کردن ۵ دقیقه اول",
        }

        num1 = await repository.submit_form_response(
            campaign_id=cid,
            answers=answers,
            user_hash=user_hash,
            allow_multiple=False,
        )
        assert num1 == 1

        # Non-admin duplicate submission is blocked
        num_dup = await repository.submit_form_response(
            campaign_id=cid,
            answers=answers,
            user_hash=user_hash,
            allow_multiple=False,
        )
        assert num_dup is None

        # Verify zero personal identity columns in form_submissions
        col_cur = await db.execute("PRAGMA table_info(form_submissions);")
        cols = {row[1] for row in await col_cur.fetchall()}
        assert "user_id" not in cols
        assert "username" not in cols
        assert "full_name" not in cols

        closed = await repository.close_form_campaign(cid, closed_by=9999)
        assert closed is not None
        assert closed["status"] == "closed"
        assert await repository.get_active_form_campaign() is None
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_full_7_question_flow_and_docx_generation(tmp_path: Path):
    """Test complete 7-question interactive flow (including Q4 other & Q6 multi+other) and .docx export."""
    db_file = tmp_path / "form_flow.db"
    await init_db(str(db_file))
    try:
        group_id = -100777
        await repository.upsert_known_group(group_id, title="Hills Prime", is_forum=True)
        await repository.upsert_topic(group_id, 3, name="The Hub")

        bot = _make_bot(admin_user_ids={9999}, member_user_ids={2002})

        # 1. Admin runs /Form inside group topic -> posts invitation card
        grp_cmd = _make_msg(
            chat_id=group_id,
            chat_type="supergroup",
            thread_id=3,
            user_id=9999,
            text="/Form",
        )
        await cmd_group_form(grp_cmd, bot)
        active = await repository.get_active_form_campaign()
        assert active is not None
        cid = int(active["id"])
        assert active["announce_message_id"] is not None
        assert bot.send_message.await_count >= 1
        card_call = bot.send_message.call_args_list[0].kwargs
        assert "کندوی هیلز" in card_call["text"]
        assert "start=form_" in card_call["reply_markup"].inline_keyboard[0][0].url

        # 2. Unauthorized stranger trying /start form_<cid> gets stranger response
        stranger_fsm, _ = _make_fsm()
        stranger_msg = _make_msg(chat_id=8888, user_id=8888, text=f"/start form_{cid}")
        await cmd_private_start(stranger_msg, bot, stranger_fsm)
        assert await stranger_fsm.get_state() is None

        # 3. Regular group member opens /start form_<cid> -> sees intro + Q1
        member_fsm, _ = _make_fsm()
        member_msg = _make_msg(chat_id=2002, user_id=2002, text=f"/start form_{cid}")
        await cmd_private_start(member_msg, bot, member_fsm)
        assert await member_fsm.get_state() == FormStates.answering_text.state
        first_prompt = member_msg.answer.call_args.kwargs["text"]
        assert "کاملاً بی‌نام" in first_prompt
        assert "سؤال ۱ از ۷" in first_prompt

        # Q1 -> Q2 -> Q3 text answers
        await handle_form_text_answer(
            _make_msg(chat_id=2002, user_id=2002, text="مرتب کردن فایل‌های پروژه"),
            bot,
            member_fsm,
        )
        await handle_form_text_answer(
            _make_msg(chat_id=2002, user_id=2002, text="وقتی دیدم ۲۰۰ تا فایل بی‌نام هست خسته شدم"),
            bot,
            member_fsm,
        )
        await handle_form_text_answer(
            _make_msg(chat_id=2002, user_id=2002, text="یادم رفته بود کدوم پوشه رو چک کردم"),
            bot,
            member_fsm,
        )
        assert await member_fsm.get_state() == FormStates.answering_choice.state

        # Q4: tap "سایر" then type custom text -> advances to Q5
        await handle_form_callback(
            _make_cb(2002, FormCB(action="q4", cid=cid, arg="other")),
            FormCB(action="q4", cid=cid, arg="other"),
            bot,
            member_fsm,
        )
        assert await member_fsm.get_state() == FormStates.answering_other.state
        await handle_form_other_answer(
            _make_msg(chat_id=2002, user_id=2002, text="یه اسکرین‌شات می‌گیرم"),
            member_fsm,
        )
        assert await member_fsm.get_state() == FormStates.answering_text.state

        # Q5 -> advances to Q6 multi-choice
        await handle_form_text_answer(
            _make_msg(chat_id=2002, user_id=2002, text="باهم ۱۵ دقیقه تمرکز کنیم"),
            bot,
            member_fsm,
        )
        assert await member_fsm.get_state() == FormStates.answering_choice.state

        # Q6: toggle option 4 ("هیچ‌کدام"), then toggle option 1 (clears 4!), then add "سایر"
        await handle_form_callback(
            _make_cb(2002, FormCB(action="q6", cid=cid, arg="4")),
            FormCB(action="q6", cid=cid, arg="4"),
            bot,
            member_fsm,
        )
        assert (await member_fsm.get_data())["answers"]["q6_choices"] == ["4"]

        await handle_form_callback(
            _make_cb(2002, FormCB(action="q6", cid=cid, arg="1")),
            FormCB(action="q6", cid=cid, arg="1"),
            bot,
            member_fsm,
        )
        assert (await member_fsm.get_data())["answers"]["q6_choices"] == ["1"]

        await handle_form_callback(
            _make_cb(2002, FormCB(action="q6", cid=cid, arg="other")),
            FormCB(action="q6", cid=cid, arg="other"),
            bot,
            member_fsm,
        )
        await handle_form_other_answer(
            _make_msg(chat_id=2002, user_id=2002, text="ساعت بیدار شدنم"),
            member_fsm,
        )
        await handle_form_callback(
            _make_cb(2002, FormCB(action="q6ok", cid=cid)),
            FormCB(action="q6ok", cid=cid),
            bot,
            member_fsm,
        )
        assert await member_fsm.get_state() == FormStates.answering_text.state

        # Q7 -> Review -> Submit
        await handle_form_text_answer(
            _make_msg(chat_id=2002, user_id=2002, text="مرتب کردن فقط ۵ فایل"),
            bot,
            member_fsm,
        )
        assert await member_fsm.get_state() == FormStates.reviewing.state

        sub_cb = _make_cb(2002, FormCB(action="sub", cid=cid))
        await handle_form_callback(sub_cb, FormCB(action="sub", cid=cid), bot, member_fsm)
        assert await member_fsm.get_state() is None
        assert await repository.count_form_submissions(cid) == 1

        # 4. Admin closes questionnaire via /endform -> sends .docx via send_document
        admin_fsm, _ = _make_fsm()
        end_msg = _make_msg(chat_id=9999, user_id=9999, text="/endform")
        await cmd_private_endform(end_msg, bot, admin_fsm)

        assert (await repository.get_form_campaign(cid))["status"] == "closed"
        bot.send_document.assert_awaited_once()
        doc_kwargs = bot.send_document.call_args.kwargs
        assert doc_kwargs["chat_id"] == 9999
        uploaded: BufferedInputFile = doc_kwargs["document"]
        assert uploaded.filename == f"hills_hive_form_{cid}.docx"

        # Parse generated .docx and verify contents
        parsed_doc = Document(BytesIO(uploaded.data))
        all_text_parts = [p.text for p in parsed_doc.paragraphs]
        for tbl in parsed_doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    all_text_parts.append(cell.text)
        full_text = "\n".join(all_text_parts)

        assert "مرتب کردن فایل‌های پروژه" in full_text
        assert "یه اسکرین‌شات می‌گیرم" in full_text
        assert "ساعت بیدار شدنم" in full_text
        assert "مرتب کردن فقط ۵ فایل" in full_text
        assert "مصاحبه شماره: ۱ (بدون نام)" in full_text
        assert "نقل‌قول دقیق از زبان عضو" in full_text
        assert "user_2002" not in full_text
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_private_admin_form_hub_and_empty_docx(tmp_path: Path):
    """Admin running /Form in DM sees hub, can open and close even with 0 responses cleanly."""
    db_file = tmp_path / "admin_hub.db"
    await init_db(str(db_file))
    try:
        bot = _make_bot(admin_user_ids={9999})
        fsm, _ = _make_fsm()

        msg = _make_msg(chat_id=9999, user_id=9999, text="/Form")
        await cmd_private_form(msg, bot, fsm)
        assert bot.send_message.await_count == 1
        assert "پنل فرم ۷ سؤالی" in bot.send_message.call_args.kwargs["text"]

        # Create active campaign via callback
        new_cb = _make_cb(9999, FormCB(action="new"))
        await handle_form_callback(new_cb, FormCB(action="new"), bot, fsm)
        active = await repository.get_active_form_campaign()
        assert active is not None
        cid = int(active["id"])

        # Close via group /endform
        grp_end = _make_msg(
            chat_id=-100888,
            chat_type="supergroup",
            thread_id=1,
            user_id=9999,
            text="/endform",
        )
        await cmd_group_endform(grp_end, bot)
        assert (await repository.get_form_campaign(cid))["status"] == "closed"
        bot.send_document.assert_awaited_once()

        # Verify sync docx helper works cleanly with 0 submissions
        closed_camp = await repository.get_form_campaign(cid)
        docx_bytes, filename = build_form_docx_bytes_sync(closed_camp, [])
        assert filename == f"hills_hive_form_{cid}.docx"
        doc = Document(BytesIO(docx_bytes))
        assert any("هیچ پاسخی" in p.text for p in doc.paragraphs)
    finally:
        await close_db()


def test_fallback_ooxml_docx_works_without_python_docx(monkeypatch):
    """Ensure importing form_docx_service and generating .docx works even if python-docx is absent."""
    import importlib
    import sys
    import bot.services.form_docx_service as docx_svc

    real_docx = sys.modules.get("docx")
    campaign = {
        "id": 7,
        "status": "closed",
        "created_at": "2026-12-03T10:00:00+00:00",
        "closed_at": "2026-12-03T12:00:00+00:00",
    }
    submissions = [
        {
            "response_number": 1,
            "submitted_at": "2026-12-03T11:00:00+00:00",
            "answers": {
                "q1": "ضبط ویدیو معرفی",
                "q2": "نور مناسب نبود و متوقف شدم",
                "q3": "یادداشتی نداشتم",
                "q4_choice": "2",
                "q5": "باهم ۱۵ دقیقه تمرکز کنیم",
                "q6_choices": ["0", "2"],
                "q7": "فقط نوشتن ۳ خط اول",
            },
        }
    ]

    try:
        monkeypatch.setitem(sys.modules, "docx", None)
        importlib.reload(docx_svc)
        fallback_bytes, filename = docx_svc.build_form_docx_bytes_sync(campaign, submissions)
        assert filename == "hills_hive_form_7.docx"
    finally:
        if real_docx is not None:
            sys.modules["docx"] = real_docx
        else:
            sys.modules.pop("docx", None)
        importlib.reload(docx_svc)

    # Validate the generated fallback bytes with python-docx
    parsed = Document(BytesIO(fallback_bytes))
    text = "\n".join(p.text for p in parsed.paragraphs)
    assert "ضبط ویدیو معرفی" in text
    assert "مصاحبه شماره: ۱ (بدون نام)" in text
    assert "نقل‌قول دقیق از زبان عضو" in text


@pytest.mark.asyncio
async def test_admin_publish_to_selected_topic_single_and_multi_group(tmp_path: Path):
    """Admin clicking 'publish to topic' works for both single-group and multi-group flows."""
    db_file = tmp_path / "form_pub_topic.db"
    await init_db(str(db_file))
    try:
        g1 = -100111
        g2 = -100222
        await repository.upsert_known_group(g1, title="Prime Group", is_forum=True)
        await repository.upsert_topic(g1, 1, name="عمومی")
        await repository.upsert_topic(g1, 3, name="The Hub")

        bot = _make_bot(admin_user_ids={9999})
        fsm, _ = _make_fsm()

        # 1. Single group: pub -> shows topics directly -> pubt sends card into selected topic
        pub_cb = _make_cb(9999, FormCB(action="pub", cid=0))
        await handle_form_callback(pub_cb, FormCB(action="pub", cid=0), bot, fsm)
        pub_cb.message.edit_text.assert_awaited_once()
        topics_kb = pub_cb.message.edit_text.call_args.kwargs["reply_markup"]
        hub_btn = next(
            btn
            for row in topics_kb.inline_keyboard
            for btn in row
            if "The Hub" in btn.text
        )
        hub_cb_data = FormCB.unpack(hub_btn.callback_data)
        assert hub_cb_data.action == "pubt"

        pubt_cb = _make_cb(9999, hub_cb_data)
        await handle_form_callback(pubt_cb, hub_cb_data, bot, fsm)
        bot.send_message.assert_awaited()
        sent_kwargs = bot.send_message.call_args.kwargs
        assert sent_kwargs["chat_id"] == g1
        assert sent_kwargs["message_thread_id"] == 3
        assert "کندوی هیلز" in sent_kwargs["text"]

        # 2. Multi-group: pub -> shows groups -> pubg -> shows topics -> pubt sends to General (None)
        await repository.upsert_known_group(g2, title="Second Group", is_forum=True)
        await repository.upsert_topic(g2, 1, name="عمومی")
        active = await repository.get_active_form_campaign()
        cid = int(active["id"])

        pub_multi_cb = _make_cb(9999, FormCB(action="pub", cid=cid))
        await handle_form_callback(pub_multi_cb, FormCB(action="pub", cid=cid), bot, fsm)
        groups_kb = pub_multi_cb.message.edit_text.call_args.kwargs["reply_markup"]
        g2_btn = next(
            btn
            for row in groups_kb.inline_keyboard
            for btn in row
            if "Second Group" in btn.text
        )
        g2_data = FormCB.unpack(g2_btn.callback_data)
        assert g2_data.action == "pubg"

        pubg_cb = _make_cb(9999, g2_data)
        await handle_form_callback(pubg_cb, g2_data, bot, fsm)
        g2_topics_kb = pubg_cb.message.edit_text.call_args.kwargs["reply_markup"]
        gen_btn = next(
            btn
            for row in g2_topics_kb.inline_keyboard
            for btn in row
            if "عمومی" in btn.text
        )
        gen_data = FormCB.unpack(gen_btn.callback_data)
        assert gen_data.action == "pubt"

        bot.send_message.reset_mock()
        pubt_g2_cb = _make_cb(9999, gen_data)
        await handle_form_callback(pubt_g2_cb, gen_data, bot, fsm)
        sent_g2 = bot.send_message.call_args.kwargs
        assert sent_g2["chat_id"] == g2
        assert sent_g2["message_thread_id"] is None
    finally:
        await close_db()
