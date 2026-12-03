"""Inline keyboard factories and CallbackData schema for the /Form questionnaire."""

from typing import Any
from aiogram.filters.callback_data import CallbackData
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
from bot.keyboards.panel import paginate
from bot.texts.form_texts import QUESTION_BY_NUMBER
from bot.utils.timer_parser import to_persian_digits

FORM_ARCHIVE_PAGE_SIZE = 5
FORM_TOPICS_PAGE_SIZE = 8


class FormCB(CallbackData, prefix="fm"):
    """Compact CallbackData for all /Form admin & respondent actions (<= 64 bytes)."""

    action: str
    cid: int = 0
    arg: str = ""


def _truncate(text: str, max_len: int = 34) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1] + "…"


def build_form_invitation_kb(campaign_id: int, bot_username: str | None) -> InlineKeyboardMarkup | None:
    """Group topic invitation card keyboard with deep-link into bot private chat."""
    if not bot_username:
        return None
    clean = bot_username.strip().lstrip("@")
    if not clean:
        return None
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📝 شرکت در پرسشنامه (کاملاً بی‌نام)",
                    url=f"https://t.me/{clean}?start=form_{campaign_id}",
                )
            ]
        ]
    )


def build_form_admin_hub_kb(
    active_campaign: dict[str, Any] | None,
    *,
    archived_count: int = 0,
) -> InlineKeyboardMarkup:
    """Admin control panel keyboard for opening, filling, publishing, exporting, or ending /Form."""
    rows: list[list[InlineKeyboardButton]] = []

    if active_campaign is None:
        rows.append(
            [
                InlineKeyboardButton(
                    text="🚀 باز کردن پرسشنامه (همینجا / با لینک)",
                    callback_data=FormCB(action="new", cid=0).pack(),
                )
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    text="📢 باز کردن و ارسال به تاپیک گروه",
                    callback_data=FormCB(action="pub", cid=0).pack(),
                )
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    text="📝 شروع و پر کردن فرم همین الان",
                    callback_data=FormCB(action="fill", cid=0).pack(),
                )
            ]
        )
    else:
        cid = int(active_campaign["id"])
        rows.append(
            [
                InlineKeyboardButton(
                    text="📝 پر کردن فرم (ثبت پاسخ جدید)",
                    callback_data=FormCB(action="fill", cid=cid).pack(),
                )
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    text="📢 ارسال / انتشار کارت در تاپیک گروه",
                    callback_data=FormCB(action="pub", cid=cid).pack(),
                ),
                InlineKeyboardButton(
                    text="🔄 بروزرسانی آمار",
                    callback_data=FormCB(action="home", cid=cid).pack(),
                ),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    text="📥 پیش‌نمایش فایل ورد (تا الان)",
                    callback_data=FormCB(action="docx", cid=cid).pack(),
                )
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    text="🏁 پایان پرسشنامه و دریافت فایل ورد",
                    callback_data=FormCB(action="end", cid=cid).pack(),
                )
            ]
        )

    if archived_count > 0:
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"📂 آرشیو فرم‌های قبلی ({to_persian_digits(archived_count)})",
                    callback_data=FormCB(action="arch", cid=0, arg="0").pack(),
                )
            ]
        )

    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_form_groups_kb(groups: list[dict[str, Any]], campaign_id: int) -> InlineKeyboardMarkup:
    """Group selector keyboard for publishing the form invitation card."""
    rows: list[list[InlineKeyboardButton]] = []
    for g in groups:
        chat_id = int(g["chat_id"])
        title = _truncate(str(g.get("title") or f"گروه {chat_id}"), 36)
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"🏢 {title}",
                    callback_data=FormCB(action="pubg", cid=campaign_id, arg=str(chat_id)).pack(),
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="🔙 بازگشت",
                callback_data=FormCB(action="home", cid=campaign_id).pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_form_topics_kb(
    chat_id: int,
    topics: list[dict[str, Any]],
    campaign_id: int,
    *,
    page: int = 0,
) -> InlineKeyboardMarkup:
    """Paginated topic selector keyboard for publishing the form card."""
    page_items, safe_page, total_pages = paginate(topics, page, FORM_TOPICS_PAGE_SIZE)
    rows: list[list[InlineKeyboardButton]] = []

    for topic in page_items:
        tid = int(topic["thread_id"])
        name = _truncate(str(topic.get("name") or f"تاپیک {tid}"), 34)
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"📌 {name}",
                    callback_data=FormCB(
                        action="pubt",
                        cid=campaign_id,
                        arg=f"{chat_id}|{tid}",
                    ).pack(),
                )
            ]
        )

    if total_pages > 1:
        nav: list[InlineKeyboardButton] = []
        if safe_page > 0:
            nav.append(
                InlineKeyboardButton(
                    text="⬅️ قبلی",
                    callback_data=FormCB(
                        action="pubg",
                        cid=campaign_id,
                        arg=f"{chat_id}|{safe_page - 1}",
                    ).pack(),
                )
            )
        nav.append(
            InlineKeyboardButton(
                text=f"صفحه {to_persian_digits(safe_page + 1)}/{to_persian_digits(total_pages)}",
                callback_data=FormCB(action="noop", cid=campaign_id).pack(),
            )
        )
        if safe_page < total_pages - 1:
            nav.append(
                InlineKeyboardButton(
                    text="بعدی ➡️",
                    callback_data=FormCB(
                        action="pubg",
                        cid=campaign_id,
                        arg=f"{chat_id}|{safe_page + 1}",
                    ).pack(),
                )
            )
        rows.append(nav)

    rows.append(
        [
            InlineKeyboardButton(
                text="🔙 بازگشت",
                callback_data=FormCB(action="home", cid=campaign_id).pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_form_end_confirm_kb(campaign_id: int) -> InlineKeyboardMarkup:
    """Confirmation keyboard before closing the active form campaign."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ بله، پایان بده و فایل ورد را بفرست",
                    callback_data=FormCB(action="endc", cid=campaign_id).pack(),
                )
            ],
            [
                InlineKeyboardButton(
                    text="🔙 انصراف و بازگشت",
                    callback_data=FormCB(action="home", cid=campaign_id).pack(),
                )
            ],
        ]
    )


def build_form_archive_kb(
    campaigns: list[dict[str, Any]],
    *,
    page: int,
    total_pages: int,
) -> InlineKeyboardMarkup:
    """Paginated archive of closed form campaigns with one-tap .docx download."""
    rows: list[list[InlineKeyboardButton]] = []
    for camp in campaigns:
        cid = int(camp["id"])
        cnt = int(camp.get("response_count", 0))
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"📄 دوره #{to_persian_digits(cid)} — {to_persian_digits(cnt)} پاسخ (دریافت ورد)",
                    callback_data=FormCB(action="archd", cid=cid).pack(),
                )
            ]
        )

    if total_pages > 1:
        nav: list[InlineKeyboardButton] = []
        if page > 0:
            nav.append(
                InlineKeyboardButton(
                    text="⬅️ قبلی",
                    callback_data=FormCB(action="arch", cid=0, arg=str(page - 1)).pack(),
                )
            )
        nav.append(
            InlineKeyboardButton(
                text=f"صفحه {to_persian_digits(page + 1)}/{to_persian_digits(total_pages)}",
                callback_data=FormCB(action="noop").pack(),
            )
        )
        if page < total_pages - 1:
            nav.append(
                InlineKeyboardButton(
                    text="بعدی ➡️",
                    callback_data=FormCB(action="arch", cid=0, arg=str(page + 1)).pack(),
                )
            )
        rows.append(nav)

    rows.append(
        [
            InlineKeyboardButton(
                text="🔙 بازگشت به پنل فرم",
                callback_data=FormCB(action="home").pack(),
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_form_text_question_kb(campaign_id: int, q_num: int) -> InlineKeyboardMarkup:
    """Navigation keyboard shown beneath text questions (Q1, Q2, Q3, Q5, Q7)."""
    rows: list[list[InlineKeyboardButton]] = []
    nav: list[InlineKeyboardButton] = []
    if q_num > 1:
        nav.append(
            InlineKeyboardButton(
                text="⬅️ سؤال قبلی",
                callback_data=FormCB(action="back", cid=campaign_id, arg=str(q_num - 1)).pack(),
            )
        )
    nav.append(
        InlineKeyboardButton(
            text="❌ انصراف",
            callback_data=FormCB(action="canc", cid=campaign_id).pack(),
        )
    )
    rows.append(nav)
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_form_q4_kb(campaign_id: int, selected_choice: str | None = None) -> InlineKeyboardMarkup:
    """Single-choice + Other keyboard for Question 4."""
    q4 = QUESTION_BY_NUMBER[4]
    rows: list[list[InlineKeyboardButton]] = []
    for idx, opt in enumerate(q4.options):
        prefix = "✅ " if selected_choice == str(idx) else ""
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{prefix}{opt}",
                    callback_data=FormCB(action="q4", cid=campaign_id, arg=str(idx)).pack(),
                )
            ]
        )

    other_prefix = "✅ " if selected_choice == "other" else "✏️ "
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{other_prefix}سایر (لطفاً بنویسید)",
                callback_data=FormCB(action="q4", cid=campaign_id, arg="other").pack(),
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️ سؤال قبلی",
                callback_data=FormCB(action="back", cid=campaign_id, arg="3").pack(),
            ),
            InlineKeyboardButton(
                text="❌ انصراف",
                callback_data=FormCB(action="canc", cid=campaign_id).pack(),
            ),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_form_q6_kb(
    campaign_id: int,
    selected_indices: list[str] | set[str],
    other_text: str | None = None,
) -> InlineKeyboardMarkup:
    """Multi-select toggle + Other keyboard for Question 6."""
    q6 = QUESTION_BY_NUMBER[6]
    selected_set = {str(x) for x in selected_indices}
    rows: list[list[InlineKeyboardButton]] = []

    for idx, opt in enumerate(q6.options):
        marker = "✅" if str(idx) in selected_set else "⬜"
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{marker} {opt}",
                    callback_data=FormCB(action="q6", cid=campaign_id, arg=str(idx)).pack(),
                )
            ]
        )

    has_other = bool((other_text or "").strip())
    other_label = (
        f"✅ سایر: {_truncate(str(other_text), 26)}"
        if has_other
        else "✏️ سایر (لطفاً بنویسید)"
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=other_label,
                callback_data=FormCB(action="q6", cid=campaign_id, arg="other").pack(),
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="✅ ثبت و ادامه به سؤال ۷",
                callback_data=FormCB(action="q6ok", cid=campaign_id).pack(),
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️ سؤال قبلی",
                callback_data=FormCB(action="back", cid=campaign_id, arg="5").pack(),
            ),
            InlineKeyboardButton(
                text="❌ انصراف",
                callback_data=FormCB(action="canc", cid=campaign_id).pack(),
            ),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_form_other_input_kb(campaign_id: int, q_num: int) -> InlineKeyboardMarkup:
    """Keyboard shown while awaiting custom 'سایر' text input for Q4 or Q6."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🔙 بازگشت به گزینه‌ها",
                    callback_data=FormCB(action="back", cid=campaign_id, arg=str(q_num)).pack(),
                ),
                InlineKeyboardButton(
                    text="❌ انصراف",
                    callback_data=FormCB(action="canc", cid=campaign_id).pack(),
                ),
            ]
        ]
    )


def build_form_review_kb(campaign_id: int) -> InlineKeyboardMarkup:
    """Confirmation keyboard shown after Q7 before final anonymous submission."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ ثبت نهایی پاسخ (بی‌نام)",
                    callback_data=FormCB(action="sub", cid=campaign_id).pack(),
                )
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ ویرایش سؤال ۷",
                    callback_data=FormCB(action="back", cid=campaign_id, arg="7").pack(),
                ),
                InlineKeyboardButton(
                    text="❌ انصراف",
                    callback_data=FormCB(action="canc", cid=campaign_id).pack(),
                ),
            ],
        ]
    )


def build_form_post_submit_admin_kb(campaign_id: int) -> InlineKeyboardMarkup:
    """Quick admin controls shown after an admin finishes submitting a form entry."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📝 ثبت پاسخ جدید",
                    callback_data=FormCB(action="fill", cid=campaign_id).pack(),
                )
            ],
            [
                InlineKeyboardButton(
                    text="🏁 پایان پرسشنامه و دریافت فایل ورد",
                    callback_data=FormCB(action="end", cid=campaign_id).pack(),
                )
            ],
            [
                InlineKeyboardButton(
                    text="🎛 بازگشت به پنل فرم",
                    callback_data=FormCB(action="home", cid=campaign_id).pack(),
                )
            ],
        ]
    )
