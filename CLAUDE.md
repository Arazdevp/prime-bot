# CLAUDE.md — Telegram Forum Daily Summarizer Bot Guide

This file provides architectural context, commands, and operational guidelines for AI coding assistants (such as Claude Code, Cursor, and Cline) working on this codebase.

---

## 1. Project Overview

A production-ready Telegram bot tailored for **Forum Supergroups (topic-enabled groups)**.
Telegram Bot API does not permit querying past message history, so this bot listens to messages **in real time**, stores them in an async SQLite database, and every night at **00:01 Asia/Tehran** (or via manual admin trigger), summarizes each topic's discussions in fluent **Persian** using LLM providers (**9Router** as primary gateway, OpenAI-compatible gateways, or Google Gemini).

- **Repository:** [https://github.com/Arazdevp/prime-bot](https://github.com/Arazdevp/prime-bot)
- **Primary Language:** Python 3.11+
- **Frameworks:** `aiogram 3.x`, `aiosqlite`, `APScheduler`, `pydantic-settings`, `httpx[socks]`, `aiohttp-socks`, `jdatetime`

---

## 2. Common Developer Commands

```bash
# Activate virtual environment
source .venv/bin/activate       # Linux/macOS
.venv\Scripts\activate          # Windows PowerShell

# Install dependencies
pip install -r requirements.txt

# Run the bot
python -m bot.main

# Run test suite
python -m pytest -v

# Syntax verification across all Python files
python -m py_compile $(git ls-files '*.py')   # Linux
python -m py_compile (Get-ChildItem -Recurse -Filter *.py).FullName # Windows
```

---

## 3. Architecture & Core Modules

```
tg-daily-summarizer/
├── bot/
│   ├── main.py              # Lifecycle entrypoint, MemoryStorage, throttle middleware, proxy session, shutdown
│   ├── config.py            # Pydantic Settings with multi-path .env resolution
│   ├── filters.py           # AdminFilter (5-min TTL cache), ForumGroupFilter, PrivateChatFilter
│   ├── database/
│   │   ├── db.py            # aiosqlite connection with PRAGMA WAL, foreign keys, write lock, user_version migrations
│   │   └── repository.py    # All parameterized async queries (messages, topics, settings, bot_users, known_groups)
│   ├── handlers/
│   │   ├── listener.py      # Captures text, captions, replies, topic creation/rename, my_chat_member & live DeepTalk msg counts
│   │   ├── admin.py         # Full Persian group admin command suite (/status, /topics, /mode, etc.)
│   │   ├── timer.py         # Interactive /timer panel (countdown, Jalali calendar, quick shorthand, FSM, snooze/ack)
│   │   ├── deeptalk.py      # Interactive /deeptalk panel (PV + group, owner admin registry, session wizard, check-ins, live controls)
│   │   ├── private.py       # Role-aware private commands (/start, /panel, /help, /about, /cancel), DM timer & DeepTalk PV lists
│   │   └── panel.py         # Inline-keyboard Private Admin Panel (8 screens, FSM min-messages, live run, DM preview)
│   ├── keyboards/
│   │   ├── panel.py         # Compact PanelCB (prefix="pn", <= 64 bytes) & paginated inline keyboard builders
│   │   ├── timer.py         # Compact TimerCB (prefix="tm", <= 64 bytes), Jalali calendar grid & timer keyboards
│   │   └── deeptalk.py      # Compact DeepTalkCB (prefix="dt", <= 64 bytes), announcement/start/end cards & wizard keyboards
│   ├── middlewares/
│   │   └── throttle.py      # PrivateThrottleMiddleware (1 update/sec per user in private chat)
│   ├── texts/
│   │   ├── private_texts.py # Casual Persian message pools & non-repeating pick() helper
│   │   ├── morning_texts.py # 100 unique Hills/Prime morning greetings, day counter & shuffle-bag draw
│   │   └── deeptalk_texts.py # 20 unique DeepTalk check-in templates, shuffle-bag draw & card/PV formatters
│   ├── services/
│   │   ├── access.py        # Private role resolution, DeepTalk admin check, group membership & shared AdminFilter TTL cache
│   │   ├── morning_service.py # Daily 05:01 Hills morning greeting job, catch-up & admin test sender
│   │   ├── timer_service.py # APScheduler DateTrigger scheduling, rehydration, atomic claim & group+DM firing
│   │   ├── deeptalk_service.py # DeepTalk scheduling, live start/end cards, DM reminders, extensions & rehydration
│   │   ├── llm_client.py    # BaseLLMClient, GeminiClient (REST) & OpenAIClient (9Router / OpenAI-compatible)
│   │   ├── summarizer.py    # Transcript formatting, map-reduce chunking, Telegram HTML sanitize
│   │   └── publisher.py     # Safe sender with smart tag-aware splitting, destination override & parse error recovery
│   ├── scheduler/
│   │   └── jobs.py          # APScheduler nightly job (00:01 Tehran), catch-up, dry-run preview, timer sweep, daily cleanup
│   └── utils/
│       ├── general_topic.py # Normalizes General topic (None/1 -> 1; send target -> None)
│       ├── html_utils.py    # escape_html helper for dynamic Telegram HTML values
│       ├── link_parser.py   # Parses Telegram topic/message links and validates group chat IDs
│       ├── noise_filter.py  # Strips greetings, filler, emojis, punctuation, normalizes ي/ك
│       ├── text_split.py    # Tag-aware smart message chunker (<= 4000 chars)
│       ├── timer_parser.py  # Persian/Jalali duration, time, date & shorthand /timer command parser
│       ├── dates.py         # Jalali (jdatetime) & Gregorian helpers in Asia/Tehran
│       ├── retry.py         # Async exponential backoff with jitter on 429/5xx/network errors
│       └── logging_setup.py # Rotating UTF-8 file handler (5MB x 5) & console handler
├── tests/                   # Complete offline unit tests
├── deploy/                  # Linux systemd unit (tg-summarizer.service)
├── .env.example             # Documented template with all environment keys
└── README.md                # Comprehensive Persian documentation
```

---

## 4. Key Implementation Rules

1. **Strict Async:** Never introduce blocking I/O (no `requests`, `time.sleep`, or standard `sqlite3`). Use `asyncio.sleep`, `aiosqlite`, `httpx.AsyncClient`.
2. **Database Concurrency:** All write operations in `bot/database/repository.py` MUST be guarded by `async with get_write_lock():`. All SQL queries MUST be parameterized (never format strings into SQL).
3. **General Topic Normalization:**
   - In Telegram, the General topic thread ID can be `None` or `1`. Always normalize both to `1` using `bot.utils.general_topic.resolve_thread_id`.
   - When sending to General via Telegram Bot API, use `message_thread_id=None` using `bot.utils.general_topic.to_send_thread_id`.
4. **HTML Tag Balance:** Telegram parse mode `HTML` rejects malformed or unclosed tags. `bot/utils/text_split.py` ensures any split inside open tags closes them at the chunk boundary and reopens them in the next chunk.
5. **Map-Reduce Transcript Chunking:** When transcripts exceed `CHUNK_MAX_CHARS` (24,000), lines are chunked cleanly and processed via `SYSTEM_PROMPT_CHUNK` then merged with `SYSTEM_PROMPT_MERGE`.
6. **Languages:**
   - All code, identifiers, comments, and docstrings MUST be in **English**.
   - All user-facing bot messages, admin replies, and AI system prompts MUST be in fluent **Persian**.
7. **Automatic Git Commit & Push:** After completing any feature update, bug fix, or code modification (once verified and passing tests via `pytest`), AI assistants MUST automatically stage all changes (`git add -A`), commit with a concise Conventional Commit message, and immediately push to remote (`git push origin main`). Never leave uncommitted or unpushed changes at the end of a task.

---

## 5. Configuration & Environment (`.env`)

### Telegram Connection:
- `BOT_TOKEN`: Required Telegram bot token from `@BotFather`.
- `PROXY_URL`: If running in Iran or behind a firewall, set `PROXY_URL` (e.g. `socks5://127.0.0.1:10808` or `http://127.0.0.1:7890`). This is automatically passed to both `AiohttpSession` (via `aiohttp-socks`) and `httpx.AsyncClient`.

### AI Providers:
- **9Router (Primary Gateway, local 9Router automatically bypasses `PROXY_URL`):**
  ```ini
  AI_PROVIDER=9router
  NINEROUTER_BASE_URL=http://localhost:20128/v1
  NINEROUTER_API_KEY=sk-...
  NINEROUTER_MODEL=antigravity/gemini-2.5-flash
  AI_CHAT_PROVIDER=9router
  ```
- **Google Gemini (Direct API):**
  ```ini
  AI_PROVIDER=gemini
  GEMINI_API_KEY=AIzaSy...
  GEMINI_MODEL=gemini-2.5-flash
  ```
- **Generic OpenAI-Compatible:**
  ```ini
  AI_PROVIDER=openai
  OPENAI_BASE_URL=https://api.openai.com/v1
  OPENAI_API_KEY=sk-...
  OPENAI_MODEL=gpt-4o-mini
  ```
- Use `/manage_ai 9router` (or `/manage_ai gemini`) in Telegram to switch interactive AI chat providers dynamically.

---

## 6. Troubleshooting Common Issues

- **`TokenValidationError: Token is invalid!`**
  The `.env` file still contains placeholder text like `YOUR_TELEGRAM_BOT_TOKEN_HERE`. Put your real token from `@BotFather`.
- **`ClientConnectorError: Cannot connect to host api.telegram.org:443 ssl:default`**
  Telegram is filtered in your network. Set `PROXY_URL=socks5://127.0.0.1:PORT` (v2ray / clash / sing-box) in `.env`.
- **`RuntimeError: Polling is not started` on shutdown**
  Handled gracefully in `bot/main.py` inside the `finally` block.

---

## 7. Hills & Prime Community Context

This bot powers the **Hills Prime network** community Telegram supergroup (part of the **Hills Project / پروژه هیلز**, founded by **Vitto & Parsa**, also known as «مدرسه تولید محتوای ایران» at `vittoparsa.com` and `panel.vittoparsa.com`).

### Platform & Brand Baseline
- **Domain Focus:** Content creation (YouTube, Instagram, LinkedIn), personal branding, content marketing, structured learning roadmaps, online monetization, and peer accountability.
- **Bot Identity & Defaults:**
  - `OWNER_NAMES` defaults to `آرش و پیت` (`bot/config.py`, `bot/texts/private_texts.py`).
  - `HILLS_START_DATE` defaults to `2026-08-28` (Day 1 of Hills), used by `compute_hills_day` (`bot/texts/morning_texts.py`) for the automated `05:01` Asia/Tehran morning greeting (`bot/services/morning_service.py`) across 100 shuffle-bag templates.

### Hills Prime Network Topic Map (~199 members)
Observed forum supergroup structure and member behavior:
1. **`Announcements | اطلاع رسانی`** (locked) — Official announcements from Hills/Prime management.
2. **`Need to know | نقشه راه`** (locked) — Onboarding rules, pinned references, and roadmap navigation.
3. **`The Hub | گفتگوی آزاد`** — High-volume daily general chat (hundreds of messages/day); primary driver for `CHUNK_MAX_CHARS` map-reduce summarization.
4. **`Muzik | موزیک`** — Members share music tracks and listening recommendations. *(Note: `bot/handlers/listener.py` currently skips media/audio without captions.)*
5. **`Wins | بُردها`** — Members share daily progress and milestone wins.
6. **`General`** (locked) — General/system thread.
7. **`Deep Work | دیپ‌ورک`** — Live co-working / focus session coordination (e.g., members posting session start times).
8. **`خلاصه اخبار`** (closed/locked) — Dedicated read-only aggregate destination for automated bot summaries.
9. **`Q&A | پرسش و پاسخ`** — Member questions and peer solutions.
10. **`Daily dose | آموزش روزانه`** — Daily educational clips and bite-sized lessons.
11. **`Goals & Challenges | چالش‌ها و اهداف`** — Multi-day personal accountability and streak challenges (e.g., `"روزه ۹ از چالش 37 روزه"`).
12. **`Ideaz | ایده ها`** — Member suggestions for improving the Hills platform (e.g., adding personal notes beneath course videos).
13. **`English | زبان انگلیسی`** — English-only practice and peer-correction topic where AI chat runs in strict casual/colloquial English-expert mode (slang + abbreviations allowed, zero Persian output).

### Current Integration Boundaries & Next-Step Context
- **Ephemeral Message Lifecycle:** `run_summary_for_topic` (`bot/scheduler/jobs.py`) deletes source messages and the completed `summaries` row immediately after all summary parts are delivered (`mark_summarized=True`), so the bot currently has no persistent multi-day summary/Q&A/Wins archive.
- **Regular Member Surface:** Non-admin group members currently only access `/timer` in private chat (`bot/handlers/private.py`).

### Web Panel Architecture (`panel.vittoparsa.com`, inspected 2026-11-23)
The web platform is a Next.js Persian SaaS portal (`پنل هیلز`) tightly integrated with Telegram community houses and gamified progression:

- **Navigation & Core Sections:**
  - **`اطلس` (`/members`)**: Searchable member & team directory categorized by role/profession (`سرمایه‌گذار`, `مدیریت`, `کرو`, `استف`, `مادریتورها`, `دستیارها`, `کاپیتان‌ها`, `کوچ‌ها`, `اعضا`) for creator/editor/designer networking.
  - **`داشبورد` (`/dashboard`)**: Daily Quests (`ماموریت‌های امروز`, 3 tasks resetting at `00:00` Tehran for `+30` Clout: 10m course watch, 1 quiz, 1 template), Season Rank progress, Leaderboard position, Weekly Streak with Streak Freeze (`فریز`), closest achievement, and an upcoming **`همراهِ هیلز`** (`به‌زودی`) widget.
  - **`پروژه هیلز` (`/course`)**: Structured curriculum with 3 shelves (per `v1.1.1` release notes):
    1. *Mentorship (10 Chapters):* `Ch.1 Introduction`, `Ch.2 Foundation`, `Ch.3 Mentality`, `Ch.4 YouTube basics`, `Ch.5 Algorithm`, `Ch.6 Discover a niche`, `Ch.7 Branding`, `Ch.8 Making Video`, `Ch.9 Title and Thumbnail`, `Ch.10 مدیریت تیم`.
    2. *Masterclasses (7 active + 5 coming soon):* Active: `فریلنسینگ ۱۰۱`, `ضبط و production`, `فروش و مذاکره`, `ورود به دنیای ادیت`, `پروداکشن مستری و ضبط`, `پرسونال برندینگ`, `اینستاگرام`. Coming soon: `نبوغ و الهام`, `سناریونویسی`, `freelancing content`, `Biohacking`, `روایت و قصه گویی`.
    3. *Mentorship live sessions shelf.*
    - Uses Video.js v10 player with moving security watermark, resume playback, >=70% genuine watch verification, and optional/mandatory **end-of-episode quizzes**.
  - **`وبینارها` (`/webinars`)**: Live Q&A/mentorship webinars and archived recordings.
  - **`کوییز‌ها` (`/quiz`)**: Monthly **Season Rank Quiz** (`رنک‌کوییزِ سیزن`, 20 questions / 15 min, once per season) plus 3 difficulty tiers (`آسون`, `متوسط`, `سخت`) per chapter and masterclass (wrong answers deduct Season Clout).
  - **`تمپلیت‌ها` (`/articles`) & Prompts Library**: 15 downloadable/previewable PDF templates mapped to chapters/masterclasses, plus a categorized AI prompts library (`بخش پرامپت‌ها`, `v1.1.1`) for Claude/GPT workflows.
  - **`نظرسنجی` (`/surveys`) & `اعلان‌ها` (`/notifications`)**: Platform polls (`+15` Clout) and announcement popups.
  - **`با ما کار کن` (`/collaborate`)**: Job/volunteer application posts & form (`ادمین`, `تدوین`, `طراحی`, `تولیدِ محتوا`, `برنامه‌نویسی`, `سایر`), including Captain and Moderator roles.
  - **`اشتراک` (`/membership`)**: Tiers: `دمو` (free, Atlas + Ch.1), `ادونسد` (6,900,000 Toman/year, full access), `پروفشنال` (`به‌زودی`).

- **8 Community House Squads (`/community` & `/leaderboard`):**
  - Hills splits community members across **8 competing Telegram Houses**, each led by a Captain and Moderator: **`Prime`** (~199 TG / ~301 leaderboard members), **`Legacy`**, **`Vanguard`** (`Vangaurd` on leaderboard), **`Davinci`**, **`Vision`**, **`Aventra`**, **`Infinity`**, **`Dynasty`**.
  - Enrollment runs via `/community` after completing personal & Atlas profiles; `/community` explicitly notes Telegram bot presence (*«ربات توی همین گروه می‌بینتت»*).

- **Gamification Mechanics (`کلاوت` / Clout, Ranks, Streaks, Group Scoring):**
  - **Dual Clout System (`/guide/clout-level-rank`):**
    - *Total Clout (permanent Level):* Never resets; Level `L` requires `50 × L × (L − 1)` total Clout.
    - *Season Clout (`SC`, resets every 1st of Jalali month):* Drives monthly Season Ranks — `روکی` (0), `کریتور` (300), `وایرال` (1,200), `آیکون` (2,700), `لجند` (5,000), `گوت` (8,500) — unlocking permanent profile banners/borders. Wrong quiz answers deduct only `SC`.
  - **Clout Sources:** Daily Quests (`30`), Quiz answers (`6`/`10`/`16`), Episode >=70% watch (`20`), Full chapter (`100`), Optional Weekly Challenge (`100`), Webinar registration (`10`), Survey (`15`), Template download (`5`), **Telegram community participation (`3` Clout per interaction, max `5`/day = `15`/day)**, Accepted collaboration (`150`), Streak milestones (`7d: 50`, `30d: 200`, `100d: 600`, `365d: 2000`).
  - **Group Leaderboard Formula (`/guide/leaderboards`):**
    `Group Score = (Sum of Members' Season Clout ÷ Member Count) × Participation`, where `Participation` = fraction of members active >=5 days in the season (`>=2` days during days 1–5). Inactive members directly dilute their House's score (e.g., Prime held Rank #1 at `214` per-capita SC with only `13%` participation on 2026-11-23).
  - **Achievements (`/achievements`):** 29 badges across 6 categories (`یادگیری`, `دقت`, `استمرار`, `مشارکت`, `سیزن`, `داخلِ هیلز` — including `Insider`, `Hired`, `Shipped`, `Captain`, `Mic Drop`).
