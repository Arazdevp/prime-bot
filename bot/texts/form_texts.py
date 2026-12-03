"""Persian texts, question definitions, and Section 2 interview formatters for the Hills Hive 7-question form."""

from dataclasses import dataclass
from typing import Any
from bot.utils.html_utils import escape_html
from bot.utils.timer_parser import to_persian_digits

FORM_TITLE = "فرم ۷ سؤالی «کندوی هیلز»"

FORM_INTRO_TEXT = (
    "سلام! این فرم کاملاً بی‌نام است و برای ساخت بخش‌های جدید پلنر هیلز "
    "از تجربهٔ واقعی شما کمک می‌گیرد. لطفاً بر اساس آخرین باری که یک کارتان "
    "نیمه‌کاره ماند پاسخ بدهید (حدود ۳ دقیقه)."
)


@dataclass(frozen=True)
class FormQuestion:
    """Definition of a single question in the 7-question Hills Hive questionnaire."""

    number: int
    key: str
    kind: str  # "short_text" | "long_text" | "single_choice_other" | "multi_choice_other"
    prompt: str
    type_label: str
    hint: str | None = None
    options: tuple[str, ...] = ()
    has_other: bool = False
    exclusive_option_index: int | None = None
    max_length: int = 1000


FORM_QUESTIONS: tuple[FormQuestion, ...] = (
    FormQuestion(
        number=1,
        key="q1",
        kind="short_text",
        prompt="آخرین کار یا برنامه‌ای که نیمه‌کاره گذاشتی دقیقاً چه بود؟",
        type_label="متن کوتاه",
        hint="راهنما: مثلاً «تدوین ویدیو»، «خواندن ۲۰ صفحه کتاب» یا «مرتب کردن فایل‌ها».",
        max_length=500,
    ),
    FormQuestion(
        number=2,
        key="q2",
        kind="long_text",
        prompt="دقیقاً در چه لحظه‌ای متوقف شدی و چه چیزی باعث شد ادامه ندهی؟",
        type_label="متن بلند",
        hint=None,
        max_length=3500,
    ),
    FormQuestion(
        number=3,
        key="q3",
        kind="long_text",
        prompt="فردای آن روز، از کجا فهمیدی باید دقیقاً چه کار کنی؟",
        type_label="متن بلند",
        hint="اگر نتوانستی ادامه بدهی یا یادت رفت، بنویس چه اتفاقی افتاد.",
        max_length=3500,
    ),
    FormQuestion(
        number=4,
        key="q4",
        kind="single_choice_other",
        prompt="الان برای اینکه کارت روی زمین نماند یا بعداً ادامه‌اش بدهی، خودت چکار می‌کنی؟",
        type_label="چندگزینه‌ای + سایر",
        options=(
            "یک جا یادداشت می‌کنم که از کجا ادامه بدهم",
            "از یک دوست یا هم‌گروهی کمک می‌گیرم",
            "کار را کوچک‌تر می‌کنم تا تمام شود",
            "کار خاصی نمی‌کنم و معمولاً رها می‌شود",
        ),
        has_other=True,
        max_length=500,
    ),
    FormQuestion(
        number=5,
        key="q5",
        kind="short_text",
        prompt="اگر همان لحظهٔ توقف، یکی از اعضای هیلز کنارت بود، چه کمکی ازش می‌خواستی؟",
        type_label="متن کوتاه",
        hint="مثلاً: «فقط ۵ دقیقه نظرت را بگو»، «باهم ۱۵ دقیقه تمرکز کنیم»، یا «هیچی، خودم حلش می‌کنم».",
        max_length=500,
    ),
    FormQuestion(
        number=6,
        key="q6",
        kind="multi_choice_other",
        prompt="اگر قرار باشد در «کندو» یک اتاق کوچک داشته باشی، چه چیزی را اصلاً حاضر نیستی بقیه روی پروفایل یا اتاقت ببینند؟",
        type_label="چندگزینه‌ای (چند انتخاب) + سایر",
        options=(
            "زمان آخرین حضور یا آنلاین بودن",
            "کارهای عقب‌مانده یا ناتمام",
            "جزئیات یا متن یادداشت‌های شخصی",
            "تعداد شکست‌ها یا قطع شدن استریک",
            "هیچ‌کدام برایم مهم نیست",
        ),
        has_other=True,
        exclusive_option_index=4,
        max_length=500,
    ),
    FormQuestion(
        number=7,
        key="q7",
        kind="short_text",
        prompt="در روزهای خیلی شلوغ یا کم‌انرژی، کوچک‌ترین نسخه از همین کار که هنوز حس «انجام دادن» بهت بدهد چیست؟",
        type_label="متن کوتاه",
        hint=None,
        max_length=500,
    ),
)

QUESTION_BY_NUMBER: dict[int, FormQuestion] = {q.number: q for q in FORM_QUESTIONS}


def format_q4_answer(answers: dict[str, Any]) -> str:
    """Format Q4 single-choice (+ optional other) answer as plain Persian text."""
    choice = str(answers.get("q4_choice", "")).strip()
    q4 = QUESTION_BY_NUMBER[4]
    if choice == "other":
        other_text = str(answers.get("q4_other", "")).strip()
        return f"سایر: {other_text}" if other_text else "سایر"
    if choice.isdigit():
        idx = int(choice)
        if 0 <= idx < len(q4.options):
            return q4.options[idx]
    return "پاسخ ثبت نشده"


def format_q6_answer(answers: dict[str, Any]) -> str:
    """Format Q6 multi-choice (+ optional other) answer as plain Persian text."""
    q6 = QUESTION_BY_NUMBER[6]
    raw_choices = answers.get("q6_choices") or []
    parts: list[str] = []
    for raw_idx in raw_choices:
        s = str(raw_idx).strip()
        if s.isdigit():
            idx = int(s)
            if 0 <= idx < len(q6.options):
                parts.append(q6.options[idx])
    other_text = str(answers.get("q6_other", "")).strip()
    if other_text:
        parts.append(f"سایر: {other_text}")
    return " | ".join(parts) if parts else "پاسخ ثبت نشده"


def get_answer_display(q_num: int, answers: dict[str, Any]) -> str:
    """Return plain-text Persian representation of the stored answer for question q_num."""
    if q_num == 4:
        return format_q4_answer(answers)
    if q_num == 6:
        return format_q6_answer(answers)
    key = f"q{q_num}"
    val = str(answers.get(key, "") or "").strip()
    return val if val else "پاسخ ثبت نشده"


def format_form_invitation_card(
    campaign_id: int,
    response_count: int,
    *,
    is_closed: bool = False,
) -> str:
    """Format the group topic invitation / closed status card in Telegram HTML."""
    count_fa = to_persian_digits(response_count)
    if is_closed:
        return (
            f"🔒 <b>{escape_html(FORM_TITLE)} به پایان رسید.</b>\n\n"
            "ممنون از همه بچه‌هایی که تجربهٔ واقعی‌شون رو باهامون به اشتراک گذاشتن! 🙏✨\n"
            f"📊 مجموع پاسخ‌های بی‌نام ثبت‌شده: <b>{count_fa} نفر</b>"
        )
    return (
        f"📋 <b>{escape_html(FORM_TITLE)}</b>\n\n"
        f"{escape_html(FORM_INTRO_TEXT)}\n\n"
        f"📊 پاسخ‌های ثبت‌شده تا این لحظه: <b>{count_fa} نفر</b>\n"
        "🔒 <i>تمام پاسخ‌ها بدون نام و هویت ذخیره می‌شوند.</i>"
    )


def format_question_prompt_html(
    q_num: int,
    answers: dict[str, Any],
    *,
    include_intro: bool = False,
    awaiting_other: bool = False,
) -> str:
    """Build Telegram HTML message for question q_num (1..7)."""
    q = QUESTION_BY_NUMBER[q_num]
    lines: list[str] = []

    if include_intro:
        lines.append(f"📋 <b>{escape_html(FORM_TITLE)}</b>")
        lines.append("")
        lines.append(f"<i>{escape_html(FORM_INTRO_TEXT)}</i>")
        lines.append("───────────────")

    lines.append(
        f"📝 <b>سؤال {to_persian_digits(q.number)} از ۷</b> — <i>({escape_html(q.type_label)})</i>"
    )
    lines.append("")
    lines.append(f"<b>{escape_html(q.prompt)}</b>")

    if q.hint:
        lines.append(f"💡 <i>{escape_html(q.hint)}</i>")

    if awaiting_other:
        lines.append("")
        lines.append("✍️ لطفاً متن گزینهٔ <b>«سایر»</b> را در یک پیام تایپ و ارسال کن:")
        return "\n".join(lines)

    if q.kind in ("short_text", "long_text"):
        existing = str(answers.get(q.key, "") or "").strip()
        if existing:
            lines.append("")
            lines.append(f"📌 <b>پاسخ قبلی شما:</b> {escape_html(existing)}")
        lines.append("")
        lines.append("✍️ پاسخ خودت را همینجا تایپ کن و بفرست:")
    elif q.kind == "single_choice_other":
        lines.append("")
        lines.append("👇 یکی از گزینه‌های زیر را انتخاب کن:")
    elif q.kind == "multi_choice_other":
        selected_text = format_q6_answer(answers)
        if selected_text != "پاسخ ثبت نشده":
            lines.append("")
            lines.append(f"✅ <b>انتخاب‌های فعلی:</b> {escape_html(selected_text)}")
        lines.append("")
        lines.append("👇 می‌توانی چند مورد را انتخاب کنی و در پایان «✅ ثبت و ادامه» را بزنی:")

    return "\n".join(lines)


def format_review_summary_html(answers: dict[str, Any]) -> str:
    """Format the 7-answer pre-submission summary for user confirmation."""
    lines = [
        f"📋 <b>مرور نهایی پاسخ‌های شما ({escape_html(FORM_TITLE)})</b>",
        "🔒 <i>این فرم کاملاً بی‌نام ثبت می‌شود.</i>",
        "",
    ]
    for q in FORM_QUESTIONS:
        ans_display = get_answer_display(q.number, answers)
        lines.append(f"<b>{to_persian_digits(q.number)}. {escape_html(q.prompt)}</b>")
        lines.append(f"↳ {escape_html(ans_display)}")
        lines.append("")
    lines.append("اگر همه چیز درست است، دکمهٔ <b>«✅ ثبت نهایی پاسخ»</b> را بزن 👇")
    return "\n".join(lines)


def build_interview_template_lines(response_number: int, answers: dict[str, Any]) -> list[str]:
    """Map an anonymous 7-question submission onto the Section 2 interview note template."""
    q1 = get_answer_display(1, answers)
    q2 = get_answer_display(2, answers)
    q3 = get_answer_display(3, answers)
    q4 = format_q4_answer(answers)
    q5 = get_answer_display(5, answers)
    q6 = format_q6_answer(answers)
    q7 = get_answer_display(7, answers)

    stop_detail = q2
    if q3 and q3 != "پاسخ ثبت نشده":
        stop_detail = f"{q2} | وضعیت روز بعد: {q3}"

    current_workaround = q4
    if q7 and q7 != "پاسخ ثبت نشده":
        current_workaround = f"{q4} | کوچک‌ترین نسخه: {q7}"

    verbatim_quote = " ".join(q2.split())

    return [
        f"مصاحبه شماره: {to_persian_digits(response_number)} (بدون نام)",
        f"- اتفاق واقعی (آخرین کار نیمه‌تمام): {q1}",
        f"- مشکل و نقطهٔ دقیق توقف: {stop_detail}",
        f"- راه‌حل فعلی عضو (الان چکار می‌کند): {current_workaround}",
        f"- نقل‌قول دقیق از زبان عضو: «{verbatim_quote}»",
        f"- مرز حریم شخصی (چه چیزی را در اتاق/پروفایل نمی‌گذارد): {q6}",
        f"- کمکِ مطلوب از هم‌مسیر: {q5}",
    ]
