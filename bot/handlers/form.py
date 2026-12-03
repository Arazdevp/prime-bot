"""Interactive /Form 7-question Hills Hive questionnaire, campaign management, and .docx export."""

import hashlib
import logging
from typing import Any
from aiogram import Bot, Router
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import BufferedInputFile, CallbackQuery, InlineKeyboardMarkup, Message
from bot.config import get_settings
from bot.database import repository
from bot.filters import AdminFilter, ForumGroupFilter, PrivateChatFilter
from bot.handlers.admin import try_delete_command
from bot.handlers.panel import _get_today_start_utc_iso, safe_answer_callback, safe_edit_message
from bot.handlers.private import handle_stranger_contact
from bot.keyboards.form import (
    FORM_ARCHIVE_PAGE_SIZE,
    FormCB,
    build_form_admin_hub_kb,
    build_form_archive_kb,
    build_form_end_confirm_kb,
    build_form_groups_kb,
    build_form_invitation_kb,
    build_form_other_input_kb,
    build_form_post_submit_admin_kb,
    build_form_q4_kb,
    build_form_q6_kb,
    build_form_review_kb,
    build_form_text_question_kb,
    build_form_topics_kb,
)
from bot.keyboards.panel import paginate
from bot.services.access import (
    UserRole,
    can_manage_deeptalk,
    get_manageable_groups,
    is_active_group_member,
    is_user_in_specific_group,
    resolve_user_role,
)
from bot.services.form_docx_service import generate_form_docx
from bot.services.timer_service import ensure_bot_username
from bot.texts.form_texts import (
    FORM_TITLE,
    QUESTION_BY_NUMBER,
    format_form_invitation_card,
    format_question_prompt_html,
    format_review_summary_html,
)
from bot.utils.general_topic import resolve_thread_id, to_send_thread_id
from bot.utils.html_utils import escape_html
from bot.utils.timer_parser import to_persian_digits

logger = logging.getLogger(__name__)

router = Router(name="form_router")


class FormStates(StatesGroup):
    """FSM states for the interactive 7-question Hills Hive questionnaire."""

    answering_text = State()
    answering_choice = State()
    answering_other = State()
    reviewing = State()


def compute_form_user_hash(campaign_id: int, user_id: int) -> str:
    """Return an irreversible SHA-256 participation hash decoupled from anonymous answers."""
    token = get_settings().BOT_TOKEN
    payload = f"{int(campaign_id)}:{int(user_id)}:{token}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


async def _is_form_admin(bot: Bot, user_id: int) -> bool:
    """Return True if user_id is a global admin or group admin."""
    role, _ = await resolve_user_role(bot, user_id)
    return role != UserRole.STRANGER


async def _is_form_respondent_allowed(
    bot: Bot,
    user_id: int,
    *,
    target_chat_id: int | None = None,
) -> bool:
    """Return True if user_id is an admin, DeepTalk admin, or active allowed-group member."""
    if await _is_form_admin(bot, user_id):
        return True
    if await can_manage_deeptalk(user_id):
        return True
    if target_chat_id is not None:
        if await is_user_in_specific_group(bot, int(target_chat_id), user_id):
            return True
    return await is_active_group_member(bot, user_id)


async def _safe_send_html(
    bot: Bot,
    chat_id: int,
    text: str,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
    thread_id: int | None = None,
) -> Message | None:
    """Best-effort HTML message sender."""
    try:
        kwargs: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "reply_markup": reply_markup,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if thread_id is not None:
            kwargs["message_thread_id"] = to_send_thread_id(thread_id)
        return await bot.send_message(**kwargs)
    except Exception as exc:
        logger.warning("Failed sending form HTML message to %s: %s", chat_id, exc)
        return None


async def _render_admin_form_hub(bot: Bot) -> tuple[str, InlineKeyboardMarkup]:
    """Render the Admin Form Control Panel text and inline keyboard."""
    active = await repository.get_active_form_campaign()
    archived_count = await repository.count_form_campaigns(status="closed")

    if active is None:
        text = (
            f"📋 <b>پنل {escape_html(FORM_TITLE)}</b>\n\n"
            "⚪️ وضعیت فعلی: <b>هیچ پرسشنامه‌ای در حال اجرا نیست.</b>\n\n"
            "می‌تونی همینجا فرم رو باز کنی، توی یکی از تاپیک‌های گروه منتشرش کنی، "
            "یا مستقیم پاسخ‌ها رو ثبت کنی و در پایان فایل ورد بگیری 👇"
        )
        return text, build_form_admin_hub_kb(None, archived_count=archived_count)

    cid = int(active["id"])
    count = await repository.count_form_submissions(cid)
    bot_username = await ensure_bot_username(bot)

    publish_line = "هنوز در گروه منتشر نشده (دسترسی با لینک یا /form)"
    if active.get("target_chat_id") is not None:
        grp = await repository.get_known_group(int(active["target_chat_id"]))
        grp_title = (grp or {}).get("title") or f"گروه {active['target_chat_id']}"
        tid = active.get("target_thread_id")
        topic_name = (
            await repository.get_topic_name(int(active["target_chat_id"]), int(tid))
            if tid is not None
            else None
        )
        topic_label = topic_name or ("عمومی" if tid == 1 else f"تاپیک {tid}")
        publish_line = f"<b>{escape_html(str(grp_title))}</b> — «{escape_html(str(topic_label))}»"

    link_line = (
        f"\n🔗 <b>لینک مستقیم فرم:</b> <code>https://t.me/{escape_html(bot_username)}?start=form_{cid}</code>"
        if bot_username
        else ""
    )

    text = (
        f"📋 <b>پنل {escape_html(FORM_TITLE)}</b>\n\n"
        f"🟢 وضعیت: <b>فعال (دوره #{to_persian_digits(cid)})</b>\n"
        f"📊 پاسخ‌های ثبت‌شده (بی‌نام): <b>{to_persian_digits(count)} نفر</b>\n"
        f"📢 انتشار در گروه: {publish_line}"
        f"{link_line}\n\n"
        "<i>هر زمان خواستی می‌تونی با دکمه زیر یا دستور <code>/endform</code> پرسشنامه رو به پایان برسونی و فایل ورد رو تحویل بگیری.</i>"
    )
    return text, build_form_admin_hub_kb(active, archived_count=archived_count)


async def _refresh_group_announcement_card(bot: Bot, campaign: dict[str, Any], *, is_closed: bool) -> None:
    """Best-effort update of the published group topic invitation card."""
    chat_id = campaign.get("target_chat_id")
    msg_id = campaign.get("announce_message_id")
    if chat_id is None or msg_id is None:
        return

    cid = int(campaign["id"])
    count = await repository.count_form_submissions(cid)
    text = format_form_invitation_card(cid, count, is_closed=is_closed)
    kb = None if is_closed else build_form_invitation_kb(cid, await ensure_bot_username(bot))

    try:
        await bot.edit_message_text(
            chat_id=int(chat_id),
            message_id=int(msg_id),
            text=text,
            reply_markup=kb,
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
    except TelegramBadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            logger.debug("Could not edit group form card %s/%s: %s", chat_id, msg_id, exc)
    except Exception as exc:
        logger.debug("Failed refreshing group form card %s/%s: %s", chat_id, msg_id, exc)


async def _publish_campaign_to_topic(
    bot: Bot,
    campaign: dict[str, Any],
    *,
    chat_id: int,
    thread_id: int,
) -> Message | None:
    """Publish the Form Invitation Card to a specific supergroup topic and save its ID."""
    cid = int(campaign["id"])
    count = await repository.count_form_submissions(cid)
    bot_username = await ensure_bot_username(bot)
    text = format_form_invitation_card(cid, count, is_closed=False)
    kb = build_form_invitation_kb(cid, bot_username)

    sent = await _safe_send_html(
        bot,
        chat_id,
        text,
        reply_markup=kb,
        thread_id=thread_id,
    )
    if sent is not None:
        await repository.update_form_campaign_announcement(
            cid,
            target_chat_id=chat_id,
            target_thread_id=thread_id,
            announce_message_id=sent.message_id,
        )
    return sent


async def _send_campaign_docx_to_user(
    bot: Bot,
    *,
    recipient_chat_id: int,
    campaign: dict[str, Any],
    is_final: bool,
) -> bool:
    """Build and send the RTL Word (.docx) report for campaign to recipient_chat_id."""
    cid = int(campaign["id"])
    submissions = await repository.list_form_submissions(cid)
    docx_bytes, filename = await generate_form_docx(campaign, submissions, save_to_disk=True)
    count_fa = to_persian_digits(len(submissions))

    if is_final:
        caption = (
            f"🏁 <b>{escape_html(FORM_TITLE)} به پایان رسید!</b>\n\n"
            f"📊 مجموع پاسخ‌های بی‌نام ثبت‌شده: <b>{count_fa} نفر</b>\n"
            "📄 فایل ورد شامل آمار گزینه‌ها، پاسخ‌های کامل و قالب آماده یادداشت مصاحبه (گام ۱) پیوست شد."
        )
    else:
        caption = (
            f"📥 <b>پیش‌نمایش خروجی {escape_html(FORM_TITLE)}</b> (دوره #{to_persian_digits(cid)})\n"
            f"📊 پاسخ‌های ثبت‌شده تا الان: <b>{count_fa} نفر</b>\n"
            "<i>پرسشنامه همچنان فعال است.</i>"
        )

    doc_file = BufferedInputFile(docx_bytes, filename=filename)
    try:
        await bot.send_document(
            chat_id=recipient_chat_id,
            document=doc_file,
            caption=caption,
            parse_mode="HTML",
        )
        return True
    except TelegramForbiddenError:
        return False
    except Exception as exc:
        logger.error("Failed sending form docx to %s: %s", recipient_chat_id, exc, exc_info=True)
        return False


async def _close_active_campaign_and_export(
    bot: Bot,
    *,
    campaign_id: int,
    closed_by: int,
    recipient_chat_id: int,
) -> tuple[dict[str, Any] | None, bool]:
    """Close campaign_id, update its group card, and send the final .docx report."""
    closed = await repository.close_form_campaign(campaign_id, closed_by=closed_by)
    if closed is None:
        return None, False
    await _refresh_group_announcement_card(bot, closed, is_closed=True)
    sent_ok = await _send_campaign_docx_to_user(
        bot,
        recipient_chat_id=recipient_chat_id,
        campaign=closed,
        is_final=True,
    )
    return closed, sent_ok


def _build_question_payload(
    campaign_id: int,
    q_num: int,
    answers: dict[str, Any],
    *,
    include_intro: bool = False,
    awaiting_other: bool = False,
) -> tuple[str, InlineKeyboardMarkup, State]:
    """Build (html_text, inline_keyboard, target_fsm_state) for question q_num."""
    q = QUESTION_BY_NUMBER[q_num]
    text = format_question_prompt_html(
        q_num,
        answers,
        include_intro=include_intro,
        awaiting_other=awaiting_other,
    )

    if awaiting_other:
        return text, build_form_other_input_kb(campaign_id, q_num), FormStates.answering_other

    if q.kind == "single_choice_other":
        kb = build_form_q4_kb(campaign_id, selected_choice=answers.get("q4_choice"))
        return text, kb, FormStates.answering_choice

    if q.kind == "multi_choice_other":
        kb = build_form_q6_kb(
            campaign_id,
            selected_indices=answers.get("q6_choices") or [],
            other_text=answers.get("q6_other"),
        )
        return text, kb, FormStates.answering_choice

    kb = build_form_text_question_kb(campaign_id, q_num)
    return text, kb, FormStates.answering_text


async def _show_question_via_message(
    message: Message,
    state: FSMContext,
    *,
    campaign_id: int,
    q_num: int,
    answers: dict[str, Any],
    include_intro: bool = False,
    awaiting_other: bool = False,
) -> None:
    """Send a new question message in DM and update FSM state."""
    text, kb, next_state = _build_question_payload(
        campaign_id,
        q_num,
        answers,
        include_intro=include_intro,
        awaiting_other=awaiting_other,
    )
    await state.set_state(next_state)
    await state.update_data(
        campaign_id=campaign_id,
        q_num=q_num,
        answers=answers,
    )
    await message.answer(
        text=text,
        reply_markup=kb,
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


async def _show_question_via_callback(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    campaign_id: int,
    q_num: int,
    answers: dict[str, Any],
    include_intro: bool = False,
    awaiting_other: bool = False,
) -> None:
    """Edit the current callback message into question q_num and update FSM state."""
    text, kb, next_state = _build_question_payload(
        campaign_id,
        q_num,
        answers,
        include_intro=include_intro,
        awaiting_other=awaiting_other,
    )
    await state.set_state(next_state)
    await state.update_data(
        campaign_id=campaign_id,
        q_num=q_num,
        answers=answers,
    )
    await safe_edit_message(callback, text, reply_markup=kb)


async def _show_review_via_message(
    message: Message,
    state: FSMContext,
    *,
    campaign_id: int,
    answers: dict[str, Any],
) -> None:
    """Send the pre-submission review card after Q7."""
    await state.set_state(FormStates.reviewing)
    await state.update_data(campaign_id=campaign_id, q_num=7, answers=answers)
    await message.answer(
        text=format_review_summary_html(answers),
        reply_markup=build_form_review_kb(campaign_id),
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


async def _show_review_via_callback(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    campaign_id: int,
    answers: dict[str, Any],
) -> None:
    """Edit the current callback message into the pre-submission review card."""
    await state.set_state(FormStates.reviewing)
    await state.update_data(campaign_id=campaign_id, q_num=7, answers=answers)
    await safe_edit_message(
        callback,
        format_review_summary_html(answers),
        reply_markup=build_form_review_kb(campaign_id),
    )


async def start_form_for_user(
    *,
    bot: Bot,
    state: FSMContext,
    campaign: dict[str, Any],
    user_id: int,
    is_admin: bool,
    message: Message | None = None,
    callback: CallbackQuery | None = None,
) -> None:
    """Validate eligibility and launch Question 1 for a user in private chat."""
    cid = int(campaign["id"])
    if campaign.get("status") != "active":
        closed_msg = "🔒 مهلت این پرسشنامه به پایان رسیده است. ممنون از توجهت! 🙏"
        if callback is not None:
            await safe_edit_message(callback, closed_msg)
        elif message is not None:
            await _safe_send_html(bot, message.chat.id, closed_msg)
        return

    if not is_admin:
        user_hash = compute_form_user_hash(cid, user_id)
        if await repository.has_user_submitted_form(cid, user_hash):
            dup_msg = (
                "✅ شما قبلاً پاسخ خود را برای این پرسشنامه ثبت کرده‌اید.\n"
                "ممنون از مشارکت بی‌نام و ارزشمندتان! 🙏"
            )
            if callback is not None:
                await safe_edit_message(callback, dup_msg)
            elif message is not None:
                await _safe_send_html(bot, message.chat.id, dup_msg)
            return

    answers: dict[str, Any] = {}
    if callback is not None:
        await _show_question_via_callback(
            callback,
            state,
            campaign_id=cid,
            q_num=1,
            answers=answers,
            include_intro=True,
        )
    elif message is not None:
        await _show_question_via_message(
            message,
            state,
            campaign_id=cid,
            q_num=1,
            answers=answers,
            include_intro=True,
        )


async def start_form_from_deeplink(
    message: Message,
    bot: Bot,
    state: FSMContext,
    *,
    campaign_id: int | None = None,
) -> None:
    """Entry point called from private.py when user opens '/start form' or '/start form_<id>'."""
    user = message.from_user
    if user is None:
        return

    is_admin = await _is_form_admin(bot, user.id)
    campaign: dict[str, Any] | None
    if campaign_id is not None:
        campaign = await repository.get_form_campaign(campaign_id)
    else:
        campaign = await repository.get_active_form_campaign()

    if campaign is None:
        if is_admin:
            text, kb = await _render_admin_form_hub(bot)
            await _safe_send_html(bot, message.chat.id, text, reply_markup=kb)
            return
        if await _is_form_respondent_allowed(bot, user.id):
            await _safe_send_html(
                bot,
                message.chat.id,
                "⚠️ این پرسشنامه پیدا نشد یا در حال حاضر فرم فعالی باز نیست.",
            )
            return
        await handle_stranger_contact(message, bot, is_start=True)
        return

    allowed = await _is_form_respondent_allowed(
        bot,
        user.id,
        target_chat_id=campaign.get("target_chat_id"),
    )
    if not allowed:
        await handle_stranger_contact(message, bot, is_start=True)
        return

    await repository.set_bot_user_dm_started(
        user.id,
        True,
        username=user.username,
        full_name=user.full_name,
    )
    await start_form_for_user(
        bot=bot,
        state=state,
        campaign=campaign,
        user_id=user.id,
        is_admin=is_admin,
        message=message,
    )


# ---------------------------------------------------------------------------
# Group & Private /Form and /endform Commands
# ---------------------------------------------------------------------------


@router.message(Command("form", ignore_case=True), ForumGroupFilter(), AdminFilter())
async def cmd_group_form(message: Message, bot: Bot) -> None:
    """Admin command /Form inside a forum supergroup topic: opens/posts the form invitation card."""
    if not message.chat:
        return
    await try_delete_command(message)

    actor_id = message.from_user.id if message.from_user else 0
    chat_id = message.chat.id
    thread_id = resolve_thread_id(message)

    campaign = await repository.get_active_form_campaign()
    if campaign is None:
        campaign = await repository.create_form_campaign(
            title=FORM_TITLE,
            created_by=actor_id,
            target_chat_id=chat_id,
            target_thread_id=thread_id,
        )

    sent = await _publish_campaign_to_topic(bot, campaign, chat_id=chat_id, thread_id=thread_id)
    if sent is None:
        return

    if message.from_user and not (message.sender_chat and message.sender_chat.id == chat_id):
        try:
            text, kb = await _render_admin_form_hub(bot)
            await bot.send_message(
                chat_id=message.from_user.id,
                text=text,
                reply_markup=kb,
                parse_mode="HTML",
                disable_web_page_preview=True,
            )
        except Exception:
            pass


@router.message(Command("endform", "close_form", ignore_case=True), ForumGroupFilter(), AdminFilter())
async def cmd_group_endform(message: Message, bot: Bot) -> None:
    """Admin command /endform inside a forum supergroup: closes active form and DMs the .docx."""
    if not message.chat:
        return
    await try_delete_command(message)

    active = await repository.get_active_form_campaign()
    if active is None:
        await _safe_send_html(
            bot,
            message.chat.id,
            "⚠️ در حال حاضر پرسشنامه فعالی برای بستن وجود ندارد.",
            thread_id=resolve_thread_id(message),
        )
        return

    actor_id = message.from_user.id if message.from_user else 0
    settings = get_settings()
    recipient_id = actor_id if actor_id else (settings.ADMIN_IDS[0] if settings.ADMIN_IDS else 0)

    closed, sent_ok = await _close_active_campaign_and_export(
        bot,
        campaign_id=int(active["id"]),
        closed_by=actor_id,
        recipient_chat_id=recipient_id,
    )
    if closed is None:
        return

    if not sent_ok and recipient_id:
        await _safe_send_html(
            bot,
            message.chat.id,
            "🔒 پرسشنامه به پایان رسید، اما برای دریافت فایل ورد لطفاً ابتدا ربات را در پیوی استارت کنید و از <code>/form</code> آرشیو را دانلود کنید.",
            thread_id=resolve_thread_id(message),
        )


@router.message(Command("form", ignore_case=True), PrivateChatFilter())
async def cmd_private_form(message: Message, bot: Bot, state: FSMContext) -> None:
    """Private chat /Form command: Admin Hub for admins, questionnaire flow for active members."""
    user = message.from_user
    if user is None:
        return

    await state.clear()
    if await _is_form_admin(bot, user.id):
        await repository.set_bot_user_dm_started(
            user.id,
            True,
            username=user.username,
            full_name=user.full_name,
        )
        text, kb = await _render_admin_form_hub(bot)
        await _safe_send_html(bot, message.chat.id, text, reply_markup=kb)
        return

    if await _is_form_respondent_allowed(bot, user.id):
        await repository.set_bot_user_dm_started(
            user.id,
            True,
            username=user.username,
            full_name=user.full_name,
        )
        active = await repository.get_active_form_campaign()
        if active is None:
            await _safe_send_html(
                bot,
                message.chat.id,
                "📋 در حال حاضر پرسشنامه فعالی برای تکمیل وجود ندارد.\nهر وقت ادمین فرم جدیدی باز کند از طریق گروه یا همینجا اطلاع می‌دهم.",
            )
            return
        await start_form_for_user(
            bot=bot,
            state=state,
            campaign=active,
            user_id=user.id,
            is_admin=False,
            message=message,
        )
        return

    await handle_stranger_contact(message, bot, is_start=False)


@router.message(Command("endform", "close_form", ignore_case=True), PrivateChatFilter())
async def cmd_private_endform(message: Message, bot: Bot, state: FSMContext) -> None:
    """Private chat /endform command for admins: closes active campaign and sends .docx."""
    user = message.from_user
    if user is None:
        return

    if not await _is_form_admin(bot, user.id):
        if await _is_form_respondent_allowed(bot, user.id):
            await _safe_send_html(bot, message.chat.id, "⛔ فقط ادمین‌ها می‌توانند پرسشنامه را ببندند.")
            return
        await handle_stranger_contact(message, bot, is_start=False)
        return

    await state.clear()
    active = await repository.get_active_form_campaign()
    if active is None:
        await _safe_send_html(
            bot,
            message.chat.id,
            "⚠️ در حال حاضر هیچ پرسشنامه فعالی باز نیست.\nبرای شروع یا دیدن آرشیو از <code>/form</code> استفاده کن.",
        )
        return

    await _close_active_campaign_and_export(
        bot,
        campaign_id=int(active["id"]),
        closed_by=user.id,
        recipient_chat_id=message.chat.id,
    )


@router.message(Command("cancel", ignore_case=True), PrivateChatFilter(), StateFilter(FormStates))
async def cmd_form_cancel(message: Message, state: FSMContext) -> None:
    """Cancel an in-progress questionnaire session cleanly."""
    await state.clear()
    await message.answer(
        "❌ تکمیل فرم پرسشنامه لغو شد.\nهر وقت خواستی دوباره <code>/form</code> رو بزن.",
        parse_mode="HTML",
    )


# ---------------------------------------------------------------------------
# Private FSM Input Handlers
# ---------------------------------------------------------------------------


@router.message(PrivateChatFilter(), StateFilter(FormStates.answering_text))
async def handle_form_text_answer(message: Message, bot: Bot, state: FSMContext) -> None:
    """Capture text answers for Q1, Q2, Q3, Q5, and Q7."""
    user = message.from_user
    if user is None:
        return

    raw_text = (message.text or "").strip()
    if not raw_text:
        await message.answer(
            "✍️ لطفاً پاسخ خودت را به صورت <b>متن</b> تایپ و ارسال کن.",
            parse_mode="HTML",
        )
        return

    data = await state.get_data()
    cid = data.get("campaign_id")
    q_num = data.get("q_num")
    answers = dict(data.get("answers") or {})

    if not isinstance(cid, int) or not isinstance(q_num, int) or q_num not in QUESTION_BY_NUMBER:
        await state.clear()
        await message.answer("⚠️ نشست فرم معتبر نیست. لطفاً دوباره <code>/form</code> را بزن.", parse_mode="HTML")
        return

    q = QUESTION_BY_NUMBER[q_num]
    if len(raw_text) > q.max_length:
        await message.answer(
            f"⚠️ پاسخ شما کمی طولانی است (حداکثر {to_persian_digits(q.max_length)} کاراکتر). لطفاً کمی کوتاه‌تر ارسال کن.",
            parse_mode="HTML",
        )
        return

    answers[q.key] = raw_text

    if q_num < 7:
        await _show_question_via_message(
            message,
            state,
            campaign_id=cid,
            q_num=q_num + 1,
            answers=answers,
        )
        return

    await _show_review_via_message(message, state, campaign_id=cid, answers=answers)


@router.message(PrivateChatFilter(), StateFilter(FormStates.answering_other))
async def handle_form_other_answer(message: Message, state: FSMContext) -> None:
    """Capture custom 'سایر' text for Question 4 or Question 6."""
    raw_text = (message.text or "").strip()
    if not raw_text:
        await message.answer(
            "✍️ لطفاً توضیح گزینهٔ <b>«سایر»</b> را به صورت متن ارسال کن.",
            parse_mode="HTML",
        )
        return

    data = await state.get_data()
    cid = data.get("campaign_id")
    q_num = data.get("q_num")
    answers = dict(data.get("answers") or {})

    if not isinstance(cid, int) or q_num not in (4, 6):
        await state.clear()
        await message.answer("⚠️ نشست فرم معتبر نیست. لطفاً دوباره <code>/form</code> را بزن.", parse_mode="HTML")
        return

    q = QUESTION_BY_NUMBER[q_num]
    if len(raw_text) > q.max_length:
        await message.answer(
            f"⚠️ متن ارسالی حداکثر می‌تواند {to_persian_digits(q.max_length)} کاراکتر باشد.",
            parse_mode="HTML",
        )
        return

    if q_num == 4:
        answers["q4_choice"] = "other"
        answers["q4_other"] = raw_text
        await _show_question_via_message(
            message,
            state,
            campaign_id=cid,
            q_num=5,
            answers=answers,
        )
        return

    # q_num == 6: add custom "other" and clear exclusive option (index 4) if present
    excl = str(q.exclusive_option_index) if q.exclusive_option_index is not None else None
    current_choices = [str(x) for x in (answers.get("q6_choices") or []) if str(x) != excl]
    answers["q6_choices"] = current_choices
    answers["q6_other"] = raw_text
    await _show_question_via_message(
        message,
        state,
        campaign_id=cid,
        q_num=6,
        answers=answers,
    )


@router.message(PrivateChatFilter(), StateFilter(FormStates.answering_choice, FormStates.reviewing))
async def handle_form_unexpected_text_in_choice(message: Message, state: FSMContext) -> None:
    """Politely remind the user to use inline buttons when on a choice or review screen."""
    data = await state.get_data()
    current_state = await state.get_state()
    if current_state == FormStates.reviewing.state:
        await message.answer(
            "👇 لطفاً از دکمه‌های زیر کارت مرور، گزینهٔ <b>«✅ ثبت نهایی پاسخ»</b> را بزن (یا «❌ انصراف»).",
            parse_mode="HTML",
        )
        return
    q_num = data.get("q_num", 4)
    await message.answer(
        f"👇 برای سؤال {to_persian_digits(q_num)} لطفاً از دکمه‌های شیشه‌ای بالا انتخاب کن.",
        parse_mode="HTML",
    )


# ---------------------------------------------------------------------------
# Inline Callback Handlers (Admin Hub + Interactive Questionnaire)
# ---------------------------------------------------------------------------


_ADMIN_ACTIONS = {"home", "new", "pub", "pubg", "pubt", "docx", "end", "endc", "arch", "archd"}


@router.callback_query(FormCB.filter(), PrivateChatFilter())
async def handle_form_callback(
    callback: CallbackQuery,
    callback_data: FormCB,
    bot: Bot,
    state: FSMContext,
) -> None:
    """Route all FormCB inline callbacks in private chat."""
    user = callback.from_user
    if user is None:
        return

    action = callback_data.action
    cid = callback_data.cid
    arg = callback_data.arg

    if action == "noop":
        await safe_answer_callback(callback)
        return

    is_admin = await _is_form_admin(bot, user.id)
    if action in _ADMIN_ACTIONS and not is_admin:
        await safe_answer_callback(callback, "⛔ فقط ادمین‌ها به این بخش دسترسی دارند.", show_alert=True)
        return

    # --- Admin Hub & Publishing ---
    if action == "home":
        await state.clear()
        text, kb = await _render_admin_form_hub(bot)
        await safe_edit_message(callback, text, reply_markup=kb)
        await safe_answer_callback(callback)
        return

    if action == "new":
        await state.clear()
        active = await repository.get_active_form_campaign()
        if active is None:
            await repository.create_form_campaign(title=FORM_TITLE, created_by=user.id)
        text, kb = await _render_admin_form_hub(bot)
        await safe_edit_message(callback, text, reply_markup=kb)
        await safe_answer_callback(callback, "✅ پرسشنامه فعال شد!")
        return

    if action == "pub":
        active = await repository.get_active_form_campaign()
        if active is None:
            active = await repository.create_form_campaign(title=FORM_TITLE, created_by=user.id)
        active_cid = int(active["id"])
        groups = await get_manageable_groups(bot, user.id)
        if not groups:
            await safe_answer_callback(
                callback,
                "⚠️ هیچ گروه فعالی برای انتشار پیدا نشد.",
                show_alert=True,
            )
            return
        if len(groups) == 1:
            chat_id = int(groups[0]["chat_id"])
            topics = await repository.list_topics_with_counts_today(
                chat_id,
                _get_today_start_utc_iso(),
            )
            if not topics:
                topics = [{"thread_id": 1, "name": "عمومی"}]
            title = escape_html(str(groups[0].get("title") or f"گروه {chat_id}"))
            await safe_edit_message(
                callback,
                f"📢 <b>انتخاب تاپیک مقصد در گروه «{title}»</b>\n\nمی‌خوای کارت دعوت پرسشنامه توی کدوم تاپیک ارسال بشه؟ 👇",
                reply_markup=build_form_topics_kb(chat_id, topics, active_cid, page=0),
            )
            await safe_answer_callback(callback)
            return

        await safe_edit_message(
            callback,
            "📢 <b>انتخاب گروه مقصد</b>\n\nمی‌خوای کارت پرسشنامه در کدوم گروه منتشر بشه؟ 👇",
            reply_markup=build_form_groups_kb(groups, active_cid),
        )
        await safe_answer_callback(callback)
        return

    if action == "pubg":
        if "|" in arg:
            chat_str, page_str = arg.split("|", 1)
            chat_id = int(chat_str)
            page = int(page_str)
        else:
            chat_id = int(arg)
            page = 0
        grp = await repository.get_known_group(chat_id)
        title = escape_html(str((grp or {}).get("title") or f"گروه {chat_id}"))
        topics = await repository.list_topics_with_counts_today(
            chat_id,
            _get_today_start_utc_iso(),
        )
        if not topics:
            topics = [{"thread_id": 1, "name": "عمومی"}]
        await safe_edit_message(
            callback,
            f"📢 <b>انتخاب تاپیک مقصد در گروه «{title}»</b>\n\nمی‌خوای کارت دعوت پرسشنامه توی کدوم تاپیک ارسال بشه؟ 👇",
            reply_markup=build_form_topics_kb(chat_id, topics, cid, page=page),
        )
        await safe_answer_callback(callback)
        return

    if action == "pubt":
        if "|" not in arg:
            await safe_answer_callback(callback, "⚠️ تاپیک نامعتبر است.", show_alert=True)
            return
        chat_str, thread_str = arg.split("|", 1)
        chat_id = int(chat_str)
        thread_id = int(thread_str)
        campaign = await repository.get_form_campaign(cid) or await repository.get_active_form_campaign()
        if campaign is None or campaign.get("status") != "active":
            await safe_answer_callback(callback, "⚠️ پرسشنامه فعالی پیدا نشد.", show_alert=True)
            return
        sent = await _publish_campaign_to_topic(bot, campaign, chat_id=chat_id, thread_id=thread_id)
        if sent is None:
            await safe_answer_callback(callback, "❌ ارسال به تاپیک ناموفق بود.", show_alert=True)
            return
        text, kb = await _render_admin_form_hub(bot)
        await safe_edit_message(callback, text, reply_markup=kb)
        await safe_answer_callback(callback, "✅ کارت فرم در تاپیک گروه منتشر شد!")
        return

    if action == "docx":
        campaign = await repository.get_form_campaign(cid) if cid else await repository.get_active_form_campaign()
        if campaign is None:
            await safe_answer_callback(callback, "⚠️ پرسشنامه‌ای پیدا نشد.", show_alert=True)
            return
        await safe_answer_callback(callback, "⏳ در حال ساخت فایل ورد...")
        chat_target = callback.message.chat.id if callback.message else user.id
        await _send_campaign_docx_to_user(
            bot,
            recipient_chat_id=chat_target,
            campaign=campaign,
            is_final=False,
        )
        return

    if action == "end":
        campaign = await repository.get_form_campaign(cid) if cid else await repository.get_active_form_campaign()
        if campaign is None or campaign.get("status") != "active":
            await safe_answer_callback(callback, "⚠️ پرسشنامه فعالی برای پایان دادن وجود ندارد.", show_alert=True)
            return
        count = await repository.count_form_submissions(int(campaign["id"]))
        warn = (
            "⚠️ <i>هنوز هیچ پاسخی ثبت نشده است!</i>\n\n"
            if count == 0
            else f"📊 تعداد پاسخ‌های ثبت‌شده تا الان: <b>{to_persian_digits(count)} نفر</b>\n\n"
        )
        await safe_edit_message(
            callback,
            f"🏁 <b>تایید پایان پرسشنامه</b>\n\n{warn}"
            "آیا مطمئنی می‌خوای این پرسشنامه رو ببندی و فایل ورد نهایی رو دریافت کنی؟",
            reply_markup=build_form_end_confirm_kb(int(campaign["id"])),
        )
        await safe_answer_callback(callback)
        return

    if action == "endc":
        await safe_answer_callback(callback, "⏳ در حال بستن فرم و ساخت فایل ورد...")
        chat_target = callback.message.chat.id if callback.message else user.id
        closed, _ = await _close_active_campaign_and_export(
            bot,
            campaign_id=cid,
            closed_by=user.id,
            recipient_chat_id=chat_target,
        )
        if closed is None:
            text, kb = await _render_admin_form_hub(bot)
            await safe_edit_message(callback, text, reply_markup=kb)
            return
        text, kb = await _render_admin_form_hub(bot)
        await safe_edit_message(callback, text, reply_markup=kb)
        return

    if action == "arch":
        page = int(arg) if arg.isdigit() else 0
        closed_list = await repository.list_form_campaigns(status="closed", limit=100, offset=0)
        if not closed_list:
            await safe_answer_callback(callback, "هنوز فرم پایان‌یافته‌ای وجود ندارد.", show_alert=True)
            return
        page_items, safe_page, total_pages = paginate(closed_list, page, FORM_ARCHIVE_PAGE_SIZE)
        await safe_edit_message(
            callback,
            "📂 <b>آرشیو پرسشنامه‌های پایان‌یافته</b>\n\nبرای دریافت فایل ورد هر دوره روی آن کلیک کن 👇",
            reply_markup=build_form_archive_kb(page_items, page=safe_page, total_pages=total_pages),
        )
        await safe_answer_callback(callback)
        return

    if action == "archd":
        campaign = await repository.get_form_campaign(cid)
        if campaign is None:
            await safe_answer_callback(callback, "⚠️ دوره مورد نظر پیدا نشد.", show_alert=True)
            return
        await safe_answer_callback(callback, "⏳ در حال ارسال فایل ورد...")
        chat_target = callback.message.chat.id if callback.message else user.id
        await _send_campaign_docx_to_user(
            bot,
            recipient_chat_id=chat_target,
            campaign=campaign,
            is_final=True,
        )
        return

    # --- Respondent Interactive Questionnaire Actions ---
    if action == "fill":
        campaign = await repository.get_form_campaign(cid) if cid else await repository.get_active_form_campaign()
        if campaign is None:
            if is_admin:
                campaign = await repository.create_form_campaign(title=FORM_TITLE, created_by=user.id)
            else:
                await safe_answer_callback(callback, "⚠️ پرسشنامه فعالی پیدا نشد.", show_alert=True)
                return
        if not await _is_form_respondent_allowed(
            bot, user.id, target_chat_id=campaign.get("target_chat_id")
        ):
            await safe_answer_callback(callback, "⛔ دسترسی مجاز نیست.", show_alert=True)
            return
        await start_form_for_user(
            bot=bot,
            state=state,
            campaign=campaign,
            user_id=user.id,
            is_admin=is_admin,
            callback=callback,
        )
        await safe_answer_callback(callback)
        return

    if action == "canc":
        await state.clear()
        if is_admin:
            text, kb = await _render_admin_form_hub(bot)
            await safe_edit_message(callback, text, reply_markup=kb)
        else:
            await safe_edit_message(
                callback,
                "❌ تکمیل فرم پرسشنامه لغو شد.\nهر وقت خواستی دوباره <code>/form</code> را بزن.",
            )
        await safe_answer_callback(callback)
        return

    data = await state.get_data()
    state_cid = data.get("campaign_id")
    answers = dict(data.get("answers") or {})
    if state_cid != cid and state_cid is not None:
        cid = int(state_cid)
    if state_cid is None:
        await state.clear()
        await safe_answer_callback(
            callback,
            "⚠️ نشست فرم منقضی شده است؛ لطفاً دوباره /form را بزن.",
            show_alert=True,
        )
        return

    if action == "back":
        target_q = int(arg) if arg.isdigit() else 1
        target_q = max(1, min(7, target_q))
        await _show_question_via_callback(
            callback,
            state,
            campaign_id=cid,
            q_num=target_q,
            answers=answers,
            include_intro=(target_q == 1),
        )
        await safe_answer_callback(callback)
        return

    if action == "q4":
        if arg == "other":
            await _show_question_via_callback(
                callback,
                state,
                campaign_id=cid,
                q_num=4,
                answers=answers,
                awaiting_other=True,
            )
            await safe_answer_callback(callback)
            return

        if not arg.isdigit() or not (0 <= int(arg) < len(QUESTION_BY_NUMBER[4].options)):
            await safe_answer_callback(callback, "⚠️ گزینه نامعتبر است.", show_alert=True)
            return

        answers["q4_choice"] = arg
        answers.pop("q4_other", None)
        await _show_question_via_callback(
            callback,
            state,
            campaign_id=cid,
            q_num=5,
            answers=answers,
        )
        await safe_answer_callback(callback)
        return

    if action == "q6":
        q6 = QUESTION_BY_NUMBER[6]
        if arg == "other":
            await _show_question_via_callback(
                callback,
                state,
                campaign_id=cid,
                q_num=6,
                answers=answers,
                awaiting_other=True,
            )
            await safe_answer_callback(callback)
            return

        if not arg.isdigit() or not (0 <= int(arg) < len(q6.options)):
            await safe_answer_callback(callback, "⚠️ گزینه نامعتبر است.", show_alert=True)
            return

        selected = [str(x) for x in (answers.get("q6_choices") or [])]
        excl = str(q6.exclusive_option_index) if q6.exclusive_option_index is not None else None

        if arg in selected:
            selected.remove(arg)
        else:
            if excl is not None and arg == excl:
                selected = [arg]
                answers.pop("q6_other", None)
            else:
                if excl is not None and excl in selected:
                    selected.remove(excl)
                selected.append(arg)

        answers["q6_choices"] = selected
        await _show_question_via_callback(
            callback,
            state,
            campaign_id=cid,
            q_num=6,
            answers=answers,
        )
        await safe_answer_callback(callback)
        return

    if action == "q6ok":
        selected = answers.get("q6_choices") or []
        other_text = str(answers.get("q6_other") or "").strip()
        if not selected and not other_text:
            await safe_answer_callback(
                callback,
                "⚠️ لطفاً حداقل یک گزینه (یا «هیچ‌کدام برایم مهم نیست») را انتخاب کن.",
                show_alert=True,
            )
            return
        await _show_question_via_callback(
            callback,
            state,
            campaign_id=cid,
            q_num=7,
            answers=answers,
        )
        await safe_answer_callback(callback)
        return

    if action == "sub":
        campaign = await repository.get_form_campaign(cid)
        if campaign is None or campaign.get("status") != "active":
            await state.clear()
            await safe_edit_message(
                callback,
                "🔒 متأسفانه مهلت این پرسشنامه قبل از ثبت نهایی به پایان رسید.",
            )
            await safe_answer_callback(callback)
            return

        user_hash = compute_form_user_hash(cid, user.id)
        resp_num = await repository.submit_form_response(
            campaign_id=cid,
            answers=answers,
            user_hash=user_hash,
            allow_multiple=is_admin,
        )
        await state.clear()

        if resp_num is None:
            await safe_edit_message(
                callback,
                "✅ پاسخ شما قبلاً برای این پرسشنامه ثبت شده است. ممنون از مشارکتت! 🙏",
            )
            await safe_answer_callback(callback)
            return

        await _refresh_group_announcement_card(bot, campaign, is_closed=False)

        if is_admin:
            total = await repository.count_form_submissions(cid)
            await safe_edit_message(
                callback,
                f"✅ <b>پاسخ شماره {to_persian_digits(resp_num)} با موفقیت (بی‌نام) ثبت شد!</b>\n\n"
                f"📊 مجموع پاسخ‌های فعلی دوره #{to_persian_digits(cid)}: <b>{to_persian_digits(total)}</b>\n"
                "می‌تونی پاسخ جدید ثبت کنی یا همین الان پرسشنامه را به پایان برسانی و فایل ورد را بگیری 👇",
                reply_markup=build_form_post_submit_admin_kb(cid),
            )
        else:
            await safe_edit_message(
                callback,
                "✅ <b>پاسخ شما با موفقیت و به صورت کاملاً بی‌نام ثبت شد!</b>\n\n"
                "ممنون که تجربهٔ واقعی‌ات را برای ساخت بخش‌های جدید پلنر هیلز به اشتراک گذاشتی 🙏✨",
            )
        await safe_answer_callback(callback, "✅ با موفقیت ثبت شد!")
        return
