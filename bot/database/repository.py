"""Database repository providing parameterized queries for all operations."""

from datetime import datetime, timezone, timedelta
import json
import re
from typing import Any
import aiosqlite
from bot.database.db import get_db, get_write_lock


async def insert_message(
    chat_id: int,
    thread_id: int,
    message_id: int,
    user_id: int | None,
    sender_name: str,
    text: str,
    media_type: str | None,
    reply_to_message_id: int | None,
    reply_to_name: str | None,
    reply_to_snippet: str | None,
    created_at: str,
) -> bool:
    """Insert a new message, ignoring duplicates (UNIQUE constraint on chat_id, message_id)."""
    conn = get_db()
    lock = get_write_lock()
    sql = """
    INSERT OR IGNORE INTO messages (
        chat_id, thread_id, message_id, user_id, sender_name,
        text, media_type, reply_to_message_id, reply_to_name,
        reply_to_snippet, created_at, is_summarized
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0);
    """
    async with lock:
        cursor = await conn.execute(
            sql,
            (
                chat_id,
                thread_id,
                message_id,
                user_id,
                sender_name,
                text,
                media_type,
                reply_to_message_id,
                reply_to_name,
                reply_to_snippet,
                created_at,
            ),
        )
        await conn.commit()
        return cursor.rowcount > 0


async def upsert_topic(
    chat_id: int,
    thread_id: int,
    name: str | None = None,
    is_active: int | None = None,
    updated_at: str | None = None,
) -> None:
    """Upsert topic details. Update name or is_active if specified."""
    conn = get_db()
    lock = get_write_lock()
    if updated_at is None:
        updated_at = datetime.now(timezone.utc).isoformat()

    sql = """
    INSERT INTO topics (chat_id, thread_id, name, is_active, updated_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(chat_id, thread_id) DO UPDATE SET
        name = COALESCE(excluded.name, topics.name),
        is_active = COALESCE(excluded.is_active, topics.is_active),
        updated_at = excluded.updated_at;
    """
    async with lock:
        await conn.execute(
            sql,
            (chat_id, thread_id, name, is_active, updated_at),
        )
        await conn.commit()


async def set_topic_active_status(
    chat_id: int,
    thread_id: int,
    is_active: int,
    name: str | None = None,
) -> None:
    """Set the is_active flag for a specific topic (used by /add_topic and /remove_topic)."""
    conn = get_db()
    lock = get_write_lock()
    updated_at = datetime.now(timezone.utc).isoformat()

    sql = """
    INSERT INTO topics (chat_id, thread_id, name, is_active, updated_at)
    VALUES (?, ?, COALESCE(?, ''), ?, ?)
    ON CONFLICT(chat_id, thread_id) DO UPDATE SET
        is_active = excluded.is_active,
        name = CASE WHEN excluded.name != '' THEN excluded.name ELSE topics.name END,
        updated_at = excluded.updated_at;
    """
    async with lock:
        await conn.execute(
            sql,
            (chat_id, thread_id, name, is_active, updated_at),
        )
        await conn.commit()


async def set_all_topics_active_status(
    chat_id: int,
    is_active: int,
) -> int:
    """Set is_active for all known topics in a group (across topics and messages tables)."""
    conn = get_db()
    lock = get_write_lock()
    updated_at = datetime.now(timezone.utc).isoformat()

    async with lock:
        cursor = await conn.execute(
            """
            SELECT DISTINCT thread_id FROM topics WHERE chat_id = ?
            UNION
            SELECT DISTINCT thread_id FROM messages WHERE chat_id = ?;
            """,
            (chat_id, chat_id),
        )
        rows = await cursor.fetchall()
        thread_ids = [int(r["thread_id"]) for r in rows]

        for tid in thread_ids:
            await conn.execute(
                """
                INSERT INTO topics (chat_id, thread_id, name, is_active, updated_at)
                VALUES (?, ?, NULL, ?, ?)
                ON CONFLICT(chat_id, thread_id) DO UPDATE SET
                    is_active = excluded.is_active,
                    updated_at = excluded.updated_at;
                """,
                (chat_id, tid, is_active, updated_at),
            )
        await conn.commit()
    return len(thread_ids)


async def get_topic_name(chat_id: int, thread_id: int) -> str | None:
    """Get the stored name of a topic."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT name FROM topics WHERE chat_id = ? AND thread_id = ?;",
        (chat_id, thread_id),
    )
    row = await cursor.fetchone()
    if row and row["name"]:
        return str(row["name"])
    return None


async def get_group_settings(chat_id: int) -> dict[str, Any] | None:
    """Read-only lookup of group settings; returns None if not initialized (never writes to DB)."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, mode, destination_mode, destination_thread_id, enabled, min_messages "
        "FROM group_settings WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def ensure_group_settings(chat_id: int, default_min_messages: int | None = None) -> dict[str, Any]:
    """Retrieve group settings or initialize defaults if missing."""
    if default_min_messages is None:
        from bot.config import get_settings
        default_min_messages = get_settings().MIN_MESSAGES_PER_TOPIC

    conn = get_db()
    lock = get_write_lock()
    cursor = await conn.execute(
        "SELECT chat_id, mode, destination_mode, destination_thread_id, enabled, min_messages "
        "FROM group_settings WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    if row is not None:
        return dict(row)

    async with lock:
        # Re-check inside write lock
        cursor = await conn.execute(
            "SELECT chat_id, mode, destination_mode, destination_thread_id, enabled, min_messages "
            "FROM group_settings WHERE chat_id = ?;",
            (chat_id,),
        )
        row = await cursor.fetchone()
        if row is not None:
            return dict(row)

        await conn.execute(
            """
            INSERT INTO group_settings (
                chat_id, mode, destination_mode, destination_thread_id, enabled, min_messages
            ) VALUES (?, 'blacklist', 'per_topic', NULL, 1, ?);
            """,
            (chat_id, default_min_messages),
        )
        await conn.commit()

    return {
        "chat_id": chat_id,
        "mode": "blacklist",
        "destination_mode": "per_topic",
        "destination_thread_id": None,
        "enabled": 1,
        "min_messages": default_min_messages,
    }


async def _ensure_group_settings_row_locked(conn: aiosqlite.Connection, chat_id: int) -> None:
    """Insert default group_settings row if missing (caller MUST hold get_write_lock())."""
    from bot.config import get_settings

    default_min = get_settings().MIN_MESSAGES_PER_TOPIC
    await conn.execute(
        """
        INSERT OR IGNORE INTO group_settings (
            chat_id, mode, destination_mode, destination_thread_id, enabled, min_messages
        ) VALUES (?, 'blacklist', 'per_topic', NULL, 1, ?);
        """,
        (chat_id, default_min),
    )


async def set_group_mode(chat_id: int, mode: str) -> None:
    """Set topic filtering mode ('blacklist' or 'whitelist')."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await _ensure_group_settings_row_locked(conn, chat_id)
        await conn.execute(
            "UPDATE group_settings SET mode = ? WHERE chat_id = ?;",
            (mode, chat_id),
        )
        await conn.commit()


async def set_group_destination(
    chat_id: int,
    destination_mode: str,
    destination_thread_id: int | None,
) -> None:
    """Set destination mode ('per_topic' or 'aggregate') and aggregate thread ID."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await _ensure_group_settings_row_locked(conn, chat_id)
        await conn.execute(
            "UPDATE group_settings SET destination_mode = ?, destination_thread_id = ? WHERE chat_id = ?;",
            (destination_mode, destination_thread_id, chat_id),
        )
        await conn.commit()


async def set_group_enabled(chat_id: int, enabled: int) -> None:
    """Enable or disable summarization for a group."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await _ensure_group_settings_row_locked(conn, chat_id)
        await conn.execute(
            "UPDATE group_settings SET enabled = ? WHERE chat_id = ?;",
            (enabled, chat_id),
        )
        await conn.commit()


async def set_group_min_messages(chat_id: int, min_messages: int) -> None:
    """Set the minimum messages threshold for group summarization."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await _ensure_group_settings_row_locked(conn, chat_id)
        await conn.execute(
            "UPDATE group_settings SET min_messages = ? WHERE chat_id = ?;",
            (min_messages, chat_id),
        )
        await conn.commit()


async def is_topic_monitored(chat_id: int, thread_id: int) -> bool:
    """Check if topic is monitored based on group mode and topic status."""
    settings = await ensure_group_settings(chat_id)
    if settings.get("enabled", 1) == 0:
        return False

    mode = settings.get("mode", "blacklist")
    conn = get_db()
    cursor = await conn.execute(
        "SELECT is_active FROM topics WHERE chat_id = ? AND thread_id = ?;",
        (chat_id, thread_id),
    )
    row = await cursor.fetchone()

    if mode == "whitelist":
        # In whitelist mode, monitored ONLY IF row exists and is_active == 1
        return row is not None and row["is_active"] == 1
    else:
        # In blacklist mode, monitored UNLESS row exists and is_active == 0
        return row is None or row["is_active"] != 0


async def list_topics_with_counts_today(
    chat_id: int,
    today_start_utc: str,
) -> list[dict[str, Any]]:
    """List known topics along with their active status and today's stored message count."""
    settings = await ensure_group_settings(chat_id)
    mode = settings.get("mode", "blacklist")

    conn = get_db()
    sql = """
    SELECT 
        all_threads.thread_id AS thread_id,
        t.name AS raw_name,
        COALESCE(NULLIF(t.name, ''), CASE WHEN all_threads.thread_id = 1 THEN 'عمومی' ELSE 'تاپیک ' || all_threads.thread_id END) AS name,
        t.is_active,
        COUNT(m.id) AS today_count
    FROM (
        SELECT DISTINCT thread_id FROM topics WHERE chat_id = ?
        UNION
        SELECT DISTINCT thread_id FROM messages WHERE chat_id = ?
    ) all_threads
    LEFT JOIN topics t ON t.chat_id = ? AND t.thread_id = all_threads.thread_id
    LEFT JOIN messages m ON m.chat_id = ? AND m.thread_id = all_threads.thread_id AND m.created_at >= ?
    GROUP BY all_threads.thread_id
    ORDER BY all_threads.thread_id ASC;
    """
    cursor = await conn.execute(sql, (chat_id, chat_id, chat_id, chat_id, today_start_utc))
    rows = await cursor.fetchall()

    results: list[dict[str, Any]] = []
    for r in rows:
        tid = r["thread_id"]
        raw_name = (r["raw_name"] or "").strip()
        name = r["name"]
        raw_is_active = r["is_active"]
        has_known_name = (tid == 1) or bool(raw_name and raw_name != f"تاپیک {tid}")

        if mode == "whitelist":
            is_monitored = raw_is_active is not None and raw_is_active == 1
        else:
            is_monitored = raw_is_active is None or raw_is_active != 0

        results.append({
            "thread_id": tid,
            "name": name,
            "has_known_name": has_known_name,
            "is_active": raw_is_active,
            "is_monitored": is_monitored,
            "today_count": r["today_count"],
        })
    return results


async def fetch_unsummarized_messages(
    chat_id: int,
    thread_id: int,
    before: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch unsummarized messages for a topic, optionally created before cutoff, ordered chronologically."""
    conn = get_db()
    if before:
        sql = """
        SELECT 
            id, chat_id, thread_id, message_id, user_id, sender_name,
            text, media_type, reply_to_message_id, reply_to_name,
            reply_to_snippet, created_at, is_summarized
        FROM messages
        WHERE chat_id = ? AND thread_id = ? AND is_summarized = 0 AND created_at < ?
        ORDER BY created_at ASC, message_id ASC;
        """
        cursor = await conn.execute(sql, (chat_id, thread_id, before))
    else:
        sql = """
        SELECT 
            id, chat_id, thread_id, message_id, user_id, sender_name,
            text, media_type, reply_to_message_id, reply_to_name,
            reply_to_snippet, created_at, is_summarized
        FROM messages
        WHERE chat_id = ? AND thread_id = ? AND is_summarized = 0
        ORDER BY created_at ASC, message_id ASC;
        """
        cursor = await conn.execute(sql, (chat_id, thread_id))
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def list_distinct_unsummarized_topics(
    chat_id: int,
    before: str | None = None,
) -> list[int]:
    """List distinct thread IDs having unsummarized messages for a group, optionally before cutoff."""
    conn = get_db()
    if before:
        sql = (
            "SELECT DISTINCT thread_id FROM messages "
            "WHERE chat_id = ? AND is_summarized = 0 AND created_at < ? "
            "ORDER BY thread_id ASC;"
        )
        cursor = await conn.execute(sql, (chat_id, before))
    else:
        sql = (
            "SELECT DISTINCT thread_id FROM messages "
            "WHERE chat_id = ? AND is_summarized = 0 "
            "ORDER BY thread_id ASC;"
        )
        cursor = await conn.execute(sql, (chat_id,))
    rows = await cursor.fetchall()
    return [r["thread_id"] for r in rows]


async def list_enabled_groups() -> list[dict[str, Any]]:
    """List all active groups (not left in known_groups) with enabled=1 in group_settings."""
    conn = get_db()
    cursor = await conn.execute(
        """
        SELECT gs.chat_id, gs.mode, gs.destination_mode, gs.destination_thread_id, gs.enabled, gs.min_messages
        FROM group_settings gs
        LEFT JOIN known_groups kg ON kg.chat_id = gs.chat_id
        WHERE gs.enabled = 1 AND kg.left_at IS NULL;
        """
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def mark_messages_summarized(message_ids: list[int]) -> None:
    """Mark the given message IDs as summarized in batches of 500."""
    if not message_ids:
        return

    conn = get_db()
    lock = get_write_lock()
    async with lock:
        for i in range(0, len(message_ids), 500):
            chunk = message_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            sql = f"UPDATE messages SET is_summarized = 1 WHERE id IN ({placeholders});"
            await conn.execute(sql, chunk)
        await conn.commit()


async def delete_messages_by_ids(message_ids: list[int]) -> int:
    """Delete messages permanently by their database primary IDs in batches of 500 to reclaim disk space."""
    if not message_ids:
        return 0

    conn = get_db()
    lock = get_write_lock()
    total_deleted = 0
    async with lock:
        for i in range(0, len(message_ids), 500):
            chunk = message_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            sql = f"DELETE FROM messages WHERE id IN ({placeholders});"
            cursor = await conn.execute(sql, chunk)
            total_deleted += cursor.rowcount
        await conn.commit()
    return total_deleted


async def delete_old_messages(retention_days: int) -> int:
    """Delete messages older than retention_days (UTC). Returns count of deleted messages."""
    conn = get_db()
    lock = get_write_lock()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    sql = "DELETE FROM messages WHERE created_at < ?;"

    async with lock:
        cursor = await conn.execute(sql, (cutoff,))
        await conn.commit()
        return cursor.rowcount


async def count_today_messages(chat_id: int, today_start_utc: str) -> int:
    """Count messages saved for this chat since today_start_utc."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT COUNT(*) as cnt FROM messages WHERE chat_id = ? AND created_at >= ?;",
        (chat_id, today_start_utc),
    )
    row = await cursor.fetchone()
    return row["cnt"] if row else 0


async def count_unsummarized_messages(chat_id: int) -> int:
    """Count total unsummarized messages for a chat."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT COUNT(*) as cnt FROM messages WHERE chat_id = ? AND is_summarized = 0;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return row["cnt"] if row else 0


# ---------------- Meta Table Operations ----------------


async def get_meta_value(key: str) -> str | None:
    """Retrieve string value for a metadata key."""
    conn = get_db()
    cursor = await conn.execute("SELECT value FROM meta WHERE key = ?;", (key,))
    row = await cursor.fetchone()
    return str(row["value"]) if row and row["value"] is not None else None


async def set_meta_value(key: str, value: str) -> None:
    """Store or update metadata key-value pair."""
    conn = get_db()
    lock = get_write_lock()
    sql = """
    INSERT INTO meta (key, value) VALUES (?, ?)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value;
    """
    async with lock:
        await conn.execute(sql, (key, value))
        await conn.commit()


async def get_last_nightly_run() -> str | None:
    """Get the ISO timestamp of the last executed nightly summary."""
    return await get_meta_value("last_nightly_run")


async def set_last_nightly_run(timestamp_iso: str) -> None:
    """Set the ISO timestamp of the last executed nightly summary."""
    await set_meta_value("last_nightly_run", timestamp_iso)


async def get_ai_chat_enabled() -> bool:
    """Return True if interactive AI chat mode is enabled in meta settings (default False)."""
    val = await get_meta_value("ai_chat_enabled")
    return val == "1"


async def set_ai_chat_enabled(enabled: bool) -> None:
    """Persist interactive AI chat enabled/disabled flag in meta settings."""
    await set_meta_value("ai_chat_enabled", "1" if enabled else "0")


async def get_ai_chat_custom_prompt() -> str | None:
    """Return custom interactive AI chat system prompt if configured, else None."""
    val = await get_meta_value("ai_chat_custom_prompt")
    if val is None:
        return None
    stripped = val.strip()
    return stripped if stripped else None


async def set_ai_chat_custom_prompt(prompt: str | None) -> None:
    """Save or clear the custom interactive AI chat system prompt."""
    clean = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
    if clean is not None:
        await set_meta_value("ai_chat_custom_prompt", clean)
        return
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await conn.execute("DELETE FROM meta WHERE key = ?;", ("ai_chat_custom_prompt",))
        await conn.commit()


async def get_ai_chat_provider() -> str | None:
    """Return persisted AI chat provider override ('9router', 'openai', or 'gemini'), or None if unset."""
    val = await get_meta_value("ai_chat_provider")
    if val is None:
        return None
    cleaned = val.strip().lower()
    if cleaned in ("9router", "ninerouter", "9-router"):
        return "9router"
    return cleaned if cleaned in ("openai", "gemini") else None


async def set_ai_chat_provider(provider: str | None) -> None:
    """Persist AI chat provider override ('9router'/'openai'/'gemini') or clear it when None."""
    if provider is None:
        conn = get_db()
        lock = get_write_lock()
        async with lock:
            await conn.execute("DELETE FROM meta WHERE key = ?;", ("ai_chat_provider",))
            await conn.commit()
        return

    cleaned = provider.strip().lower()
    if cleaned in ("ninerouter", "9-router"):
        cleaned = "9router"
    if cleaned not in ("9router", "openai", "gemini"):
        raise ValueError(f"Unsupported AI chat provider: {provider}")
    await set_meta_value("ai_chat_provider", cleaned)


async def get_ai_chat_access_mode() -> str:
    """Return persisted AI chat access mode ('public' or 'owner_only'; default 'public')."""
    val = await get_meta_value("ai_chat_access_mode")
    if val and val.strip().lower() == "owner_only":
        return "owner_only"
    return "public"


async def set_ai_chat_access_mode(mode: str) -> None:
    """Persist AI chat access mode ('public' or 'owner_only') in meta settings."""
    cleaned = mode.strip().lower()
    if cleaned not in ("public", "owner_only"):
        raise ValueError(f"Unsupported AI chat access mode: {mode}")
    await set_meta_value("ai_chat_access_mode", cleaned)


AI_CHAT_USER_LIMIT_MAX = 10000


async def get_ai_chat_user_limit() -> int | None:
    """Return persisted regular-user AI chat quota limit (-1=unlimited, 0=closed, 1..10000), or None."""
    val = await get_meta_value("ai_chat_user_limit")
    if val is None:
        return None
    try:
        parsed = int(val.strip())
    except (ValueError, AttributeError):
        return None
    if parsed == -1 or (0 <= parsed <= AI_CHAT_USER_LIMIT_MAX):
        return parsed
    return None


async def set_ai_chat_user_limit(limit: int | None) -> None:
    """Persist regular-user AI chat quota limit (-1=unlimited, 0=closed, 1..10000) or clear if None."""
    if limit is None:
        conn = get_db()
        lock = get_write_lock()
        async with lock:
            await conn.execute("DELETE FROM meta WHERE key = ?;", ("ai_chat_user_limit",))
            await conn.commit()
        return

    parsed = int(limit)
    if not (parsed == -1 or 0 <= parsed <= AI_CHAT_USER_LIMIT_MAX):
        raise ValueError(f"AI chat user limit out of range: {limit}")
    await set_meta_value("ai_chat_user_limit", str(parsed))


# ---------------- Summaries Table Operations ----------------


async def get_summary_record(chat_id: int, thread_id: int, day: str) -> dict[str, Any] | None:
    """Retrieve existing summary record for a topic and day."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, thread_id, day, parts_json, sent_count, created_at "
        "FROM summaries WHERE chat_id = ? AND thread_id = ? AND day = ?;",
        (chat_id, thread_id, day),
    )
    row = await cursor.fetchone()
    return dict(row) if row else None


async def save_summary_record(
    chat_id: int,
    thread_id: int,
    day: str,
    parts: list[str],
    sent_count: int = 0,
) -> None:
    """Upsert summary record with parts_json and sent_count."""
    conn = get_db()
    lock = get_write_lock()
    now_utc = datetime.now(timezone.utc).isoformat()
    parts_json = json.dumps(parts, ensure_ascii=False)
    sql = """
    INSERT INTO summaries (chat_id, thread_id, day, parts_json, sent_count, created_at)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(chat_id, thread_id, day) DO UPDATE SET
        parts_json = excluded.parts_json,
        sent_count = excluded.sent_count,
        created_at = excluded.created_at;
    """
    async with lock:
        await conn.execute(sql, (chat_id, thread_id, day, parts_json, sent_count, now_utc))
        await conn.commit()


async def update_summary_sent_count(
    chat_id: int,
    thread_id: int,
    day: str,
    sent_count: int,
) -> None:
    """Update sent_count progress for a summary record."""
    conn = get_db()
    lock = get_write_lock()
    sql = "UPDATE summaries SET sent_count = ? WHERE chat_id = ? AND thread_id = ? AND day = ?;"
    async with lock:
        await conn.execute(sql, (sent_count, chat_id, thread_id, day))
        await conn.commit()


async def delete_summary(chat_id: int, thread_id: int, day: str) -> None:
    """Delete a summary record by topic and day."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await conn.execute(
            "DELETE FROM summaries WHERE chat_id = ? AND thread_id = ? AND day = ?;",
            (chat_id, thread_id, day),
        )
        await conn.commit()


async def delete_old_summaries(retention_days: int) -> int:
    """Delete persisted summary records older than retention_days (UTC)."""
    conn = get_db()
    lock = get_write_lock()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    async with lock:
        cursor = await conn.execute(
            "DELETE FROM summaries WHERE created_at < ?;",
            (cutoff,),
        )
        await conn.commit()
        return cursor.rowcount


# ---------------- Map-Reduce Chunk Cache Operations ----------------


async def get_cached_map_chunk(chat_id: int, thread_id: int, chunk_hash: str) -> str | None:
    """Fetch a previously completed Map chunk summary by deterministic content hash."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT summary_text FROM map_chunk_cache "
        "WHERE chat_id = ? AND thread_id = ? AND chunk_hash = ?;",
        (chat_id, thread_id, chunk_hash),
    )
    row = await cursor.fetchone()
    if row and row["summary_text"]:
        return str(row["summary_text"])
    return None


async def save_cached_map_chunk(
    chat_id: int,
    thread_id: int,
    chunk_hash: str,
    summary_text: str,
) -> None:
    """Persist a completed Map chunk summary so retries resume without re-paying API costs."""
    conn = get_db()
    lock = get_write_lock()
    now_utc = datetime.now(timezone.utc).isoformat()
    sql = """
    INSERT INTO map_chunk_cache (chat_id, thread_id, chunk_hash, summary_text, created_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(chat_id, thread_id, chunk_hash) DO UPDATE SET
        summary_text = excluded.summary_text,
        created_at = excluded.created_at;
    """
    async with lock:
        await conn.execute(sql, (chat_id, thread_id, chunk_hash, summary_text, now_utc))
        await conn.commit()


async def clear_cached_map_chunks(chat_id: int, thread_id: int) -> int:
    """Delete all cached Map chunk summaries for a topic once its final summary is persisted."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        cursor = await conn.execute(
            "DELETE FROM map_chunk_cache WHERE chat_id = ? AND thread_id = ?;",
            (chat_id, thread_id),
        )
        await conn.commit()
        return cursor.rowcount


async def delete_old_cached_map_chunks(retention_days: int) -> int:
    """Delete stale cached Map chunk summaries older than retention_days (UTC)."""
    conn = get_db()
    lock = get_write_lock()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    async with lock:
        cursor = await conn.execute(
            "DELETE FROM map_chunk_cache WHERE created_at < ?;",
            (cutoff,),
        )
        await conn.commit()
        return cursor.rowcount


# ---------------- Bot Users Table Operations ----------------


async def get_bot_user(user_id: int) -> dict[str, Any] | None:
    """Fetch a private-chat user record by Telegram user ID."""
    conn = get_db()
    cursor = await conn.execute(
        """
        SELECT user_id, username, full_name, first_seen, last_seen,
               last_variant_key, attempts_window_start, attempts_count,
               ignored_until, notified, dm_started
        FROM bot_users WHERE user_id = ?;
        """,
        (user_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def upsert_bot_user_seen(
    user_id: int,
    username: str | None,
    full_name: str | None,
    seen_at_iso: str | None = None,
) -> dict[str, Any]:
    """Insert or update a user's basic metadata and last_seen timestamp, returning the full row."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = seen_at_iso or datetime.now(timezone.utc).isoformat()
    sql = """
    INSERT INTO bot_users (
        user_id, username, full_name, first_seen, last_seen,
        last_variant_key, attempts_window_start, attempts_count, ignored_until, notified, dm_started
    ) VALUES (?, ?, ?, ?, ?, NULL, NULL, 0, NULL, 0, 0)
    ON CONFLICT(user_id) DO UPDATE SET
        username = excluded.username,
        full_name = excluded.full_name,
        last_seen = excluded.last_seen;
    """
    async with lock:
        await conn.execute(sql, (user_id, username, full_name, now_iso, now_iso))
        await conn.commit()
        cursor = await conn.execute(
            """
            SELECT user_id, username, full_name, first_seen, last_seen,
                   last_variant_key, attempts_window_start, attempts_count,
                   ignored_until, notified, dm_started
            FROM bot_users WHERE user_id = ?;
            """,
            (user_id,),
        )
        row = await cursor.fetchone()
    return dict(row) if row is not None else {
        "user_id": user_id,
        "username": username,
        "full_name": full_name,
        "first_seen": now_iso,
        "last_seen": now_iso,
        "last_variant_key": None,
        "attempts_window_start": None,
        "attempts_count": 0,
        "ignored_until": None,
        "notified": 0,
        "dm_started": 0,
    }


async def set_bot_user_dm_started(
    user_id: int,
    dm_started: bool,
    *,
    username: str | None = None,
    full_name: str | None = None,
) -> None:
    """Record whether a user has an active private DM session with the bot."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    flag = 1 if dm_started else 0
    sql = """
    INSERT INTO bot_users (
        user_id, username, full_name, first_seen, last_seen,
        last_variant_key, attempts_window_start, attempts_count, ignored_until, notified, dm_started
    ) VALUES (?, ?, ?, ?, ?, NULL, NULL, 0, NULL, 0, ?)
    ON CONFLICT(user_id) DO UPDATE SET
        username = COALESCE(excluded.username, bot_users.username),
        full_name = COALESCE(excluded.full_name, bot_users.full_name),
        last_seen = excluded.last_seen,
        dm_started = excluded.dm_started;
    """
    async with lock:
        await conn.execute(sql, (user_id, username, full_name, now_iso, now_iso, flag))
        await conn.commit()


async def is_bot_user_dm_started(user_id: int) -> bool:
    """Return True if the user is known to have started the bot in private chat."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT dm_started FROM bot_users WHERE user_id = ?;",
        (user_id,),
    )
    row = await cursor.fetchone()
    return bool(row and row["dm_started"] == 1)


async def update_bot_user_stranger_state(
    user_id: int,
    *,
    last_variant_key: str | None,
    attempts_window_start: str | None,
    attempts_count: int,
    ignored_until: str | None,
) -> None:
    """Persist anti-spam attempt window, ignore window, and last variant for a user."""
    conn = get_db()
    lock = get_write_lock()
    sql = """
    UPDATE bot_users
    SET last_variant_key = ?,
        attempts_window_start = ?,
        attempts_count = ?,
        ignored_until = ?
    WHERE user_id = ?;
    """
    async with lock:
        await conn.execute(
            sql,
            (last_variant_key, attempts_window_start, attempts_count, ignored_until, user_id),
        )
        await conn.commit()


async def update_bot_user_last_variant(user_id: int, last_variant_key: str) -> None:
    """Persist only the last_variant_key for a user (used for admin welcome/hint rotation)."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await conn.execute(
            "UPDATE bot_users SET last_variant_key = ? WHERE user_id = ?;",
            (last_variant_key, user_id),
        )
        await conn.commit()


async def mark_bot_user_notified(user_id: int) -> None:
    """Mark a stranger user as already reported to global admins."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await conn.execute(
            "UPDATE bot_users SET notified = 1 WHERE user_id = ?;",
            (user_id,),
        )
        await conn.commit()


# ---------------- Known Groups Table Operations ----------------


async def upsert_known_group(
    chat_id: int,
    title: str | None = None,
    is_forum: bool = True,
    added_at_iso: str | None = None,
) -> None:
    """Register or refresh an active group in known_groups (clears left_at)."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = added_at_iso or datetime.now(timezone.utc).isoformat()
    clean_title = title.strip() if isinstance(title, str) and title.strip() else None
    is_forum_int = 1 if is_forum else 0
    sql = """
    INSERT INTO known_groups (chat_id, title, is_forum, added_at, left_at)
    VALUES (?, ?, ?, ?, NULL)
    ON CONFLICT(chat_id) DO UPDATE SET
        title = COALESCE(excluded.title, known_groups.title),
        is_forum = excluded.is_forum,
        left_at = NULL;
    """
    async with lock:
        await conn.execute(sql, (chat_id, clean_title, is_forum_int, now_iso))
        await conn.commit()


async def mark_known_group_left(
    chat_id: int,
    left_at_iso: str | None = None,
) -> None:
    """Mark a group as left in known_groups."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = left_at_iso or datetime.now(timezone.utc).isoformat()
    async with lock:
        await conn.execute(
            "UPDATE known_groups SET left_at = ? WHERE chat_id = ?;",
            (now_iso, chat_id),
        )
        await conn.commit()


async def get_known_group(chat_id: int) -> dict[str, Any] | None:
    """Retrieve a known_groups entry by chat_id."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, title, is_forum, added_at, left_at FROM known_groups WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def list_active_known_groups() -> list[dict[str, Any]]:
    """List all groups where the bot is currently active (left_at IS NULL)."""
    conn = get_db()
    cursor = await conn.execute(
        """
        SELECT chat_id, title, is_forum, added_at, left_at
        FROM known_groups
        WHERE left_at IS NULL
        ORDER BY added_at ASC, chat_id ASC;
        """
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


# ---------------- Timers Table Operations ----------------

_TIMER_SELECT_COLS = (
    "id, chat_id, thread_id, chat_type, user_id, username, full_name, "
    "note, timer_type, fire_at, created_at, status, fired_at, source_message_id"
)


async def create_timer(
    *,
    chat_id: int,
    thread_id: int,
    chat_type: str,
    user_id: int,
    username: str | None,
    full_name: str,
    note: str | None,
    timer_type: str,
    fire_at_iso: str,
    created_at_iso: str | None = None,
    source_message_id: int | None = None,
) -> dict[str, Any]:
    """Insert a new active timer and return the created row."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = created_at_iso or datetime.now(timezone.utc).isoformat()
    clean_note = note.strip() if isinstance(note, str) and note.strip() else None
    clean_username = username.strip().lstrip("@") if isinstance(username, str) and username.strip() else None
    clean_full_name = (full_name or "").strip() or "کاربر"

    sql = """
    INSERT INTO timers (
        chat_id, thread_id, chat_type, user_id, username, full_name,
        note, timer_type, fire_at, created_at, status, fired_at, source_message_id
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?);
    """
    async with lock:
        cursor = await conn.execute(
            sql,
            (
                chat_id,
                thread_id,
                chat_type,
                user_id,
                clean_username,
                clean_full_name,
                clean_note,
                timer_type,
                fire_at_iso,
                now_iso,
                source_message_id,
            ),
        )
        timer_id = int(cursor.lastrowid)
        await conn.commit()

    return {
        "id": timer_id,
        "chat_id": chat_id,
        "thread_id": thread_id,
        "chat_type": chat_type,
        "user_id": user_id,
        "username": clean_username,
        "full_name": clean_full_name,
        "note": clean_note,
        "timer_type": timer_type,
        "fire_at": fire_at_iso,
        "created_at": now_iso,
        "status": "active",
        "fired_at": None,
        "source_message_id": source_message_id,
    }


async def get_timer(timer_id: int) -> dict[str, Any] | None:
    """Fetch a single timer record by primary ID."""
    conn = get_db()
    cursor = await conn.execute(
        f"SELECT {_TIMER_SELECT_COLS} FROM timers WHERE id = ?;",
        (timer_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def count_active_timers_for_user(user_id: int) -> int:
    """Return total active timers owned by user_id across all chats."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT COUNT(*) AS cnt FROM timers WHERE user_id = ? AND status = 'active';",
        (user_id,),
    )
    row = await cursor.fetchone()
    return int(row["cnt"]) if row else 0


async def list_active_timers_for_user(
    user_id: int,
    chat_id: int | None = None,
) -> list[dict[str, Any]]:
    """List active timers for a user ordered chronologically by fire_at."""
    conn = get_db()
    if chat_id is not None:
        cursor = await conn.execute(
            f"SELECT {_TIMER_SELECT_COLS} FROM timers "
            "WHERE user_id = ? AND chat_id = ? AND status = 'active' "
            "ORDER BY fire_at ASC, id ASC;",
            (user_id, chat_id),
        )
    else:
        cursor = await conn.execute(
            f"SELECT {_TIMER_SELECT_COLS} FROM timers "
            "WHERE user_id = ? AND status = 'active' "
            "ORDER BY fire_at ASC, id ASC;",
            (user_id,),
        )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def list_all_active_timers() -> list[dict[str, Any]]:
    """Return all currently active timers across all users (used for startup rehydration)."""
    conn = get_db()
    cursor = await conn.execute(
        f"SELECT {_TIMER_SELECT_COLS} FROM timers "
        "WHERE status = 'active' ORDER BY fire_at ASC, id ASC;"
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def list_due_active_timers(now_utc_iso: str) -> list[dict[str, Any]]:
    """Return active timers whose fire_at timestamp is at or before now_utc_iso."""
    conn = get_db()
    cursor = await conn.execute(
        f"SELECT {_TIMER_SELECT_COLS} FROM timers "
        "WHERE status = 'active' AND fire_at <= ? ORDER BY fire_at ASC, id ASC;",
        (now_utc_iso,),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def claim_timer_for_firing(
    timer_id: int,
    fired_at_iso: str | None = None,
) -> dict[str, Any] | None:
    """Atomically transition an active timer to 'fired' and return it, or None if already claimed."""
    conn = get_db()
    lock = get_write_lock()
    ts = fired_at_iso or datetime.now(timezone.utc).isoformat()
    async with lock:
        cursor = await conn.execute(
            "UPDATE timers SET status = 'fired', fired_at = ? WHERE id = ? AND status = 'active';",
            (ts, timer_id),
        )
        if cursor.rowcount != 1:
            await conn.commit()
            return None
        fetch = await conn.execute(
            f"SELECT {_TIMER_SELECT_COLS} FROM timers WHERE id = ?;",
            (timer_id,),
        )
        row = await fetch.fetchone()
        await conn.commit()
    return dict(row) if row is not None else None


async def cancel_timer(timer_id: int, user_id: int) -> bool:
    """Cancel an active timer owned by user_id. Returns True if cancelled."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        cursor = await conn.execute(
            "UPDATE timers SET status = 'cancelled' WHERE id = ? AND user_id = ? AND status = 'active';",
            (timer_id, user_id),
        )
        await conn.commit()
        return cursor.rowcount == 1


async def cancel_all_user_timers(
    user_id: int,
    chat_id: int | None = None,
) -> list[int]:
    """Cancel all active timers for user_id (optionally scoped to chat_id) and return their IDs."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        if chat_id is not None:
            cur = await conn.execute(
                "SELECT id FROM timers WHERE user_id = ? AND chat_id = ? AND status = 'active';",
                (user_id, chat_id),
            )
            ids = [int(r["id"]) for r in await cur.fetchall()]
            if ids:
                await conn.execute(
                    "UPDATE timers SET status = 'cancelled' "
                    "WHERE user_id = ? AND chat_id = ? AND status = 'active';",
                    (user_id, chat_id),
                )
        else:
            cur = await conn.execute(
                "SELECT id FROM timers WHERE user_id = ? AND status = 'active';",
                (user_id,),
            )
            ids = [int(r["id"]) for r in await cur.fetchall()]
            if ids:
                await conn.execute(
                    "UPDATE timers SET status = 'cancelled' WHERE user_id = ? AND status = 'active';",
                    (user_id,),
                )
        await conn.commit()
    return ids


async def delete_old_completed_timers(retention_days: int = 30) -> int:
    """Delete fired or cancelled timers older than retention_days."""
    conn = get_db()
    lock = get_write_lock()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    async with lock:
        cursor = await conn.execute(
            "DELETE FROM timers WHERE status IN ('fired', 'cancelled') "
            "AND COALESCE(fired_at, fire_at, created_at) < ?;",
            (cutoff,),
        )
        await conn.commit()
        return cursor.rowcount


# ---------------- Morning Greetings Table Operations ----------------

_MORNING_SELECT_COLS = (
    "chat_id, enabled, thread_id, last_sent_day, deck_json, last_index, updated_at"
)


async def get_morning_config(chat_id: int) -> dict[str, Any] | None:
    """Read-only lookup of morning greeting configuration for a group."""
    conn = get_db()
    cursor = await conn.execute(
        f"SELECT {_MORNING_SELECT_COLS} FROM morning_greetings WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def ensure_morning_config(chat_id: int) -> dict[str, Any]:
    """Retrieve morning greeting configuration for chat_id, inserting disabled defaults if absent."""
    existing = await get_morning_config(chat_id)
    if existing is not None:
        return existing

    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    async with lock:
        cursor = await conn.execute(
            f"SELECT {_MORNING_SELECT_COLS} FROM morning_greetings WHERE chat_id = ?;",
            (chat_id,),
        )
        row = await cursor.fetchone()
        if row is not None:
            return dict(row)

        await conn.execute(
            """
            INSERT INTO morning_greetings (
                chat_id, enabled, thread_id, last_sent_day, deck_json, last_index, updated_at
            ) VALUES (?, 0, NULL, NULL, NULL, NULL, ?);
            """,
            (chat_id, now_iso),
        )
        await conn.commit()

    return {
        "chat_id": chat_id,
        "enabled": 0,
        "thread_id": None,
        "last_sent_day": None,
        "deck_json": None,
        "last_index": None,
        "updated_at": now_iso,
    }


async def set_morning_topic(
    chat_id: int,
    thread_id: int,
    *,
    auto_enable_if_unset: bool = True,
) -> dict[str, Any]:
    """Set target forum topic thread_id for daily morning greetings (auto-enables on first setup if requested)."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    safe_tid = int(thread_id) if thread_id and int(thread_id) > 0 else 1

    async with lock:
        cursor = await conn.execute(
            f"SELECT {_MORNING_SELECT_COLS} FROM morning_greetings WHERE chat_id = ?;",
            (chat_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            new_enabled = 1 if auto_enable_if_unset else 0
            await conn.execute(
                """
                INSERT INTO morning_greetings (
                    chat_id, enabled, thread_id, last_sent_day, deck_json, last_index, updated_at
                ) VALUES (?, ?, ?, NULL, NULL, NULL, ?);
                """,
                (chat_id, new_enabled, safe_tid, now_iso),
            )
        else:
            prev_tid = row["thread_id"]
            prev_enabled = int(row["enabled"])
            new_enabled = 1 if (auto_enable_if_unset and prev_tid is None) else prev_enabled
            await conn.execute(
                """
                UPDATE morning_greetings
                SET thread_id = ?, enabled = ?, updated_at = ?
                WHERE chat_id = ?;
                """,
                (safe_tid, new_enabled, now_iso, chat_id),
            )
        await conn.commit()

        fetch = await conn.execute(
            f"SELECT {_MORNING_SELECT_COLS} FROM morning_greetings WHERE chat_id = ?;",
            (chat_id,),
        )
        updated = await fetch.fetchone()
    return dict(updated)


async def set_morning_enabled(chat_id: int, enabled: int) -> None:
    """Enable or disable daily morning greeting for chat_id."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    flag = 1 if enabled else 0
    async with lock:
        await conn.execute(
            """
            INSERT INTO morning_greetings (
                chat_id, enabled, thread_id, last_sent_day, deck_json, last_index, updated_at
            ) VALUES (?, ?, NULL, NULL, NULL, NULL, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                enabled = excluded.enabled,
                updated_at = excluded.updated_at;
            """,
            (chat_id, flag, now_iso),
        )
        await conn.commit()


async def list_enabled_morning_groups() -> list[dict[str, Any]]:
    """List all active groups with morning greetings enabled and a target topic configured."""
    conn = get_db()
    cursor = await conn.execute(
        """
        SELECT mg.chat_id, mg.enabled, mg.thread_id, mg.last_sent_day,
               mg.deck_json, mg.last_index, mg.updated_at
        FROM morning_greetings mg
        LEFT JOIN known_groups kg ON kg.chat_id = mg.chat_id
        WHERE mg.enabled = 1 AND mg.thread_id IS NOT NULL AND kg.left_at IS NULL
        ORDER BY mg.chat_id ASC;
        """
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def claim_morning_greeting_draw(
    chat_id: int,
    *,
    today_day_str: str,
    is_test: bool = False,
) -> tuple[int, str | None, int] | None:
    """Atomically draw the next non-repeating template index from SQLite shuffle-bag.

    For automatic runs (is_test=False), enforces at-most-once delivery per today_day_str by
    checking and updating last_sent_day inside the write lock. Returns None if already sent today.
    For test runs (is_test=True), draws a fresh index from the deck without modifying last_sent_day.

    Returns (chosen_index, previous_last_sent_day, remaining_in_deck).
    """
    from bot.texts.morning_texts import draw_next_greeting_index

    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()

    async with lock:
        cursor = await conn.execute(
            f"SELECT {_MORNING_SELECT_COLS} FROM morning_greetings WHERE chat_id = ?;",
            (chat_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None

        prev_last_day = row["last_sent_day"]
        if not is_test and prev_last_day == today_day_str:
            return None

        raw_deck = row["deck_json"]
        deck: list[int] | None = None
        if raw_deck:
            try:
                parsed = json.loads(raw_deck)
                if isinstance(parsed, list):
                    deck = parsed
            except Exception:
                deck = None

        last_idx = row["last_index"]
        chosen_idx, remaining_deck = draw_next_greeting_index(
            deck,
            int(last_idx) if last_idx is not None else None,
        )
        new_deck_json = json.dumps(remaining_deck)
        new_last_day = prev_last_day if is_test else today_day_str

        await conn.execute(
            """
            UPDATE morning_greetings
            SET last_sent_day = ?, deck_json = ?, last_index = ?, updated_at = ?
            WHERE chat_id = ?;
            """,
            (new_last_day, new_deck_json, chosen_idx, now_iso, chat_id),
        )
        await conn.commit()

    return chosen_idx, prev_last_day, len(remaining_deck)


async def rollback_morning_last_sent_day(chat_id: int, previous_day: str | None) -> None:
    """Restore last_sent_day if an automatic morning greeting delivery failed."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    async with lock:
        await conn.execute(
            "UPDATE morning_greetings SET last_sent_day = ?, updated_at = ? WHERE chat_id = ?;",
            (previous_day, now_iso, chat_id),
        )
        await conn.commit()


# ---------------- DeepTalk Admins & Settings Operations ----------------

_DEEPTALK_SESSION_COLS = (
    "id, chat_id, thread_id, subject, description, created_by, creator_name, "
    "start_at, end_at, duration_minutes, status, announce_message_id, "
    "start_message_id, end_message_id, checkin_deck_json, last_checkin_idx, "
    "created_at, started_at, ended_at"
)


def _clean_username(username: str | None) -> str | None:
    if not isinstance(username, str):
        return None
    cleaned = username.strip().lstrip("@").strip()
    return cleaned if cleaned else None


async def add_deeptalk_admin(
    *,
    user_id: int,
    username: str | None,
    full_name: str | None,
    added_by: int,
    added_at_iso: str | None = None,
) -> dict[str, Any]:
    """Register or refresh a designated DeepTalk admin."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = added_at_iso or datetime.now(timezone.utc).isoformat()
    clean_u = _clean_username(username)
    clean_name = (full_name or "").strip() or f"کاربر {user_id}"

    sql = """
    INSERT INTO deeptalk_admins (user_id, username, full_name, added_by, added_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(user_id) DO UPDATE SET
        username = COALESCE(excluded.username, deeptalk_admins.username),
        full_name = CASE
            WHEN excluded.full_name != '' AND excluded.full_name != ('کاربر ' || excluded.user_id)
            THEN excluded.full_name
            ELSE COALESCE(deeptalk_admins.full_name, excluded.full_name)
        END,
        added_by = excluded.added_by,
        added_at = excluded.added_at;
    """
    async with lock:
        await conn.execute(sql, (user_id, clean_u, clean_name, added_by, now_iso))
        await conn.commit()
        cursor = await conn.execute(
            "SELECT user_id, username, full_name, added_by, added_at FROM deeptalk_admins WHERE user_id = ?;",
            (user_id,),
        )
        row = await cursor.fetchone()
    return dict(row) if row is not None else {
        "user_id": user_id,
        "username": clean_u,
        "full_name": clean_name,
        "added_by": added_by,
        "added_at": now_iso,
    }


async def remove_deeptalk_admin(user_id: int) -> bool:
    """Remove a designated DeepTalk admin by user_id. Returns True if removed."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        cursor = await conn.execute(
            "DELETE FROM deeptalk_admins WHERE user_id = ?;",
            (user_id,),
        )
        await conn.commit()
        return cursor.rowcount > 0


async def is_deeptalk_admin(user_id: int) -> bool:
    """Return True if user_id is explicitly registered in deeptalk_admins."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT 1 FROM deeptalk_admins WHERE user_id = ? LIMIT 1;",
        (user_id,),
    )
    return (await cursor.fetchone()) is not None


async def list_deeptalk_admins() -> list[dict[str, Any]]:
    """Return all designated DeepTalk admins ordered by added_at ASC."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT user_id, username, full_name, added_by, added_at "
        "FROM deeptalk_admins ORDER BY added_at ASC, user_id ASC;"
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def find_known_user_by_username(username: str) -> dict[str, Any] | None:
    """Look up a user's user_id and display info case-insensitively across known tables."""
    clean_u = _clean_username(username)
    if not clean_u:
        return None

    conn = get_db()
    # 1. Check bot_users (most up-to-date private interactions)
    cur = await conn.execute(
        "SELECT user_id, username, full_name FROM bot_users "
        "WHERE LOWER(LTRIM(username, '@')) = LOWER(?) ORDER BY last_seen DESC LIMIT 1;",
        (clean_u,),
    )
    row = await cur.fetchone()
    if row is not None:
        return {
            "user_id": int(row["user_id"]),
            "username": _clean_username(row["username"]) or clean_u,
            "full_name": row["full_name"] or clean_u,
        }

    # 2. Check deeptalk_participants
    cur = await conn.execute(
        "SELECT user_id, username, full_name FROM deeptalk_participants "
        "WHERE LOWER(LTRIM(username, '@')) = LOWER(?) ORDER BY session_id DESC LIMIT 1;",
        (clean_u,),
    )
    row = await cur.fetchone()
    if row is not None:
        return {
            "user_id": int(row["user_id"]),
            "username": _clean_username(row["username"]) or clean_u,
            "full_name": row["full_name"] or clean_u,
        }

    # 3. Check timers
    cur = await conn.execute(
        "SELECT user_id, username, full_name FROM timers "
        "WHERE LOWER(LTRIM(username, '@')) = LOWER(?) ORDER BY id DESC LIMIT 1;",
        (clean_u,),
    )
    row = await cur.fetchone()
    if row is not None:
        return {
            "user_id": int(row["user_id"]),
            "username": _clean_username(row["username"]) or clean_u,
            "full_name": row["full_name"] or clean_u,
        }

    return None


async def get_deeptalk_settings(chat_id: int) -> dict[str, Any] | None:
    """Fetch per-group DeepTalk configuration if set."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, thread_id, default_duration_minutes, updated_at "
        "FROM deeptalk_settings WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def set_deeptalk_topic(
    chat_id: int,
    thread_id: int,
    default_duration_minutes: int | None = None,
) -> dict[str, Any]:
    """Persist target forum topic thread_id (and optional default duration) for a group's DeepTalks."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    safe_tid = int(thread_id) if thread_id and int(thread_id) > 0 else 1
    dur = max(5, min(360, int(default_duration_minutes))) if default_duration_minutes is not None else 45

    async with lock:
        if default_duration_minutes is not None:
            await conn.execute(
                """
                INSERT INTO deeptalk_settings (chat_id, thread_id, default_duration_minutes, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    thread_id = excluded.thread_id,
                    default_duration_minutes = excluded.default_duration_minutes,
                    updated_at = excluded.updated_at;
                """,
                (chat_id, safe_tid, dur, now_iso),
            )
        else:
            await conn.execute(
                """
                INSERT INTO deeptalk_settings (chat_id, thread_id, default_duration_minutes, updated_at)
                VALUES (?, ?, 45, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    thread_id = excluded.thread_id,
                    updated_at = excluded.updated_at;
                """,
                (chat_id, safe_tid, now_iso),
            )
        await conn.commit()
        cur = await conn.execute(
            "SELECT chat_id, thread_id, default_duration_minutes, updated_at "
            "FROM deeptalk_settings WHERE chat_id = ?;",
            (chat_id,),
        )
        updated = await cur.fetchone()
    return dict(updated)


async def detect_deepwork_topic_id(chat_id: int) -> int | None:
    """Return configured DeepTalk thread_id, or auto-detect a 'Deep Work / دیپ‌ورک' topic if present."""
    cfg = await get_deeptalk_settings(chat_id)
    if cfg and cfg.get("thread_id") is not None:
        return int(cfg["thread_id"])

    conn = get_db()
    cursor = await conn.execute(
        "SELECT thread_id, name FROM topics WHERE chat_id = ? ORDER BY thread_id ASC;",
        (chat_id,),
    )
    rows = await cursor.fetchall()
    keywords = ("deep work", "deepwork", "دیپ‌ورک", "دیپ ورک", "دیپورک", "deeptalk", "دیپ‌تاک", "دیپ تاک")
    for r in rows:
        raw_name = (r["name"] or "").strip().lower()
        normalized = raw_name.replace("\u200c", "")
        for kw in keywords:
            kw_norm = kw.replace("\u200c", "")
            if kw in raw_name or kw_norm in normalized:
                return int(r["thread_id"])
    return None


# ---------------- DeepTalk Sessions & Participants Operations ----------------


async def create_deeptalk_session(
    *,
    chat_id: int,
    thread_id: int,
    subject: str,
    description: str | None,
    created_by: int,
    creator_name: str,
    start_at_iso: str,
    end_at_iso: str,
    duration_minutes: int,
    created_at_iso: str | None = None,
) -> dict[str, Any]:
    """Insert a new scheduled DeepTalk session and return its record."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = created_at_iso or datetime.now(timezone.utc).isoformat()
    clean_subject = subject.strip()
    clean_desc = description.strip() if isinstance(description, str) and description.strip() else None
    clean_creator = (creator_name or "").strip() or "ادمین دیپ‌تاک"
    safe_tid = int(thread_id) if thread_id and int(thread_id) > 0 else 1

    sql = """
    INSERT INTO deeptalk_sessions (
        chat_id, thread_id, subject, description, created_by, creator_name,
        start_at, end_at, duration_minutes, status,
        announce_message_id, start_message_id, end_message_id,
        checkin_deck_json, last_checkin_idx, created_at, started_at, ended_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'scheduled', NULL, NULL, NULL, NULL, NULL, ?, NULL, NULL);
    """
    async with lock:
        cursor = await conn.execute(
            sql,
            (
                chat_id,
                safe_tid,
                clean_subject,
                clean_desc,
                created_by,
                clean_creator,
                start_at_iso,
                end_at_iso,
                int(duration_minutes),
                now_iso,
            ),
        )
        session_id = int(cursor.lastrowid)
        await conn.commit()
        cur = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions WHERE id = ?;",
            (session_id,),
        )
        row = await cur.fetchone()
    return dict(row)


async def get_deeptalk_session(session_id: int) -> dict[str, Any] | None:
    """Fetch a single DeepTalk session by primary ID."""
    conn = get_db()
    cursor = await conn.execute(
        f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions WHERE id = ?;",
        (session_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def update_deeptalk_message_ids(
    session_id: int,
    *,
    announce_message_id: int | None = None,
    start_message_id: int | None = None,
    end_message_id: int | None = None,
) -> None:
    """Store Telegram message IDs for announcement, start, or end cards."""
    conn = get_db()
    lock = get_write_lock()
    updates: list[str] = []
    params: list[Any] = []
    if announce_message_id is not None:
        updates.append("announce_message_id = ?")
        params.append(int(announce_message_id))
    if start_message_id is not None:
        updates.append("start_message_id = ?")
        params.append(int(start_message_id))
    if end_message_id is not None:
        updates.append("end_message_id = ?")
        params.append(int(end_message_id))
    if not updates:
        return
    params.append(session_id)
    sql = f"UPDATE deeptalk_sessions SET {', '.join(updates)} WHERE id = ?;"
    async with lock:
        await conn.execute(sql, tuple(params))
        await conn.commit()


async def list_active_or_scheduled_deeptalks(chat_id: int | None = None) -> list[dict[str, Any]]:
    """List 'live' and 'scheduled' DeepTalk sessions ('live' first, then by start_at ASC)."""
    conn = get_db()
    if chat_id is not None:
        cursor = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions "
            "WHERE chat_id = ? AND status IN ('live', 'scheduled') "
            "ORDER BY CASE WHEN status = 'live' THEN 0 ELSE 1 END ASC, start_at ASC, id ASC;",
            (chat_id,),
        )
    else:
        cursor = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions "
            "WHERE status IN ('live', 'scheduled') "
            "ORDER BY CASE WHEN status = 'live' THEN 0 ELSE 1 END ASC, start_at ASC, id ASC;"
        )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def list_due_deeptalk_starts(now_utc_iso: str) -> list[dict[str, Any]]:
    """Return scheduled DeepTalk sessions whose start_at is at or before now_utc_iso."""
    conn = get_db()
    cursor = await conn.execute(
        f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions "
        "WHERE status = 'scheduled' AND start_at <= ? ORDER BY start_at ASC, id ASC;",
        (now_utc_iso,),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def list_due_deeptalk_ends(now_utc_iso: str) -> list[dict[str, Any]]:
    """Return live DeepTalk sessions whose end_at is at or before now_utc_iso."""
    conn = get_db()
    cursor = await conn.execute(
        f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions "
        "WHERE status = 'live' AND end_at <= ? ORDER BY end_at ASC, id ASC;",
        (now_utc_iso,),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def claim_deeptalk_for_start(
    session_id: int,
    *,
    started_at_iso: str | None = None,
    new_end_at_iso: str | None = None,
) -> dict[str, Any] | None:
    """Atomically transition a 'scheduled' session to 'live', returning the updated row or None."""
    conn = get_db()
    lock = get_write_lock()
    ts = started_at_iso or datetime.now(timezone.utc).isoformat()
    async with lock:
        if new_end_at_iso is not None:
            cursor = await conn.execute(
                "UPDATE deeptalk_sessions SET status = 'live', started_at = ?, end_at = ? "
                "WHERE id = ? AND status = 'scheduled';",
                (ts, new_end_at_iso, session_id),
            )
        else:
            cursor = await conn.execute(
                "UPDATE deeptalk_sessions SET status = 'live', started_at = ? "
                "WHERE id = ? AND status = 'scheduled';",
                (ts, session_id),
            )
        if cursor.rowcount != 1:
            await conn.commit()
            return None
        cur = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions WHERE id = ?;",
            (session_id,),
        )
        row = await cur.fetchone()
        await conn.commit()
    return dict(row) if row is not None else None


async def claim_deeptalk_for_end(
    session_id: int,
    *,
    ended_at_iso: str | None = None,
) -> dict[str, Any] | None:
    """Atomically transition a 'live' session to 'completed', returning the updated row or None."""
    conn = get_db()
    lock = get_write_lock()
    ts = ended_at_iso or datetime.now(timezone.utc).isoformat()
    async with lock:
        cursor = await conn.execute(
            "UPDATE deeptalk_sessions SET status = 'completed', ended_at = ? "
            "WHERE id = ? AND status = 'live';",
            (ts, session_id),
        )
        if cursor.rowcount != 1:
            await conn.commit()
            return None
        cur = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions WHERE id = ?;",
            (session_id,),
        )
        row = await cur.fetchone()
        await conn.commit()
    return dict(row) if row is not None else None


async def extend_deeptalk_session(
    session_id: int,
    extra_minutes: int,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    """Extend a 'live' DeepTalk session's end_at and duration_minutes atomically."""
    if extra_minutes <= 0:
        return None
    conn = get_db()
    lock = get_write_lock()
    current_utc = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)

    async with lock:
        cur = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions WHERE id = ? AND status = 'live';",
            (session_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return None

        raw_end = str(row["end_at"])
        end_dt = datetime.fromisoformat(raw_end)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=timezone.utc)
        else:
            end_dt = end_dt.astimezone(timezone.utc)

        base_dt = max(end_dt, current_utc)
        new_end_dt = (base_dt + timedelta(minutes=extra_minutes)).replace(microsecond=0)
        new_dur = int(row["duration_minutes"]) + int(extra_minutes)

        await conn.execute(
            "UPDATE deeptalk_sessions SET end_at = ?, duration_minutes = ? WHERE id = ? AND status = 'live';",
            (new_end_dt.isoformat(), new_dur, session_id),
        )
        await conn.commit()
        cur2 = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions WHERE id = ?;",
            (session_id,),
        )
        updated = await cur2.fetchone()
    return dict(updated) if updated is not None else None


async def cancel_deeptalk_session(
    session_id: int,
    *,
    ended_at_iso: str | None = None,
) -> dict[str, Any] | None:
    """Atomically cancel a 'scheduled' or 'live' DeepTalk session."""
    conn = get_db()
    lock = get_write_lock()
    ts = ended_at_iso or datetime.now(timezone.utc).isoformat()
    async with lock:
        cursor = await conn.execute(
            "UPDATE deeptalk_sessions SET status = 'cancelled', ended_at = ? "
            "WHERE id = ? AND status IN ('scheduled', 'live');",
            (ts, session_id),
        )
        if cursor.rowcount != 1:
            await conn.commit()
            return None
        cur = await conn.execute(
            f"SELECT {_DEEPTALK_SESSION_COLS} FROM deeptalk_sessions WHERE id = ?;",
            (session_id,),
        )
        row = await cur.fetchone()
        await conn.commit()
    return dict(row) if row is not None else None


async def delete_old_deeptalk_sessions(retention_days: int = 30) -> int:
    """Delete completed or cancelled DeepTalk sessions older than retention_days."""
    conn = get_db()
    lock = get_write_lock()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    async with lock:
        cursor = await conn.execute(
            "DELETE FROM deeptalk_sessions WHERE status IN ('completed', 'cancelled') "
            "AND COALESCE(ended_at, end_at, created_at) < ?;",
            (cutoff,),
        )
        await conn.commit()
        return cursor.rowcount


async def register_deeptalk_participant(
    *,
    session_id: int,
    user_id: int,
    username: str | None,
    full_name: str,
    now_iso: str | None = None,
) -> tuple[bool, int]:
    """Pre-register a user for a DeepTalk session. Returns (newly_registered, total_registered)."""
    conn = get_db()
    lock = get_write_lock()
    ts = now_iso or datetime.now(timezone.utc).isoformat()
    clean_u = _clean_username(username)
    clean_name = (full_name or "").strip() or "کاربر"

    async with lock:
        cur = await conn.execute(
            "SELECT registered FROM deeptalk_participants WHERE session_id = ? AND user_id = ?;",
            (session_id, user_id),
        )
        existing = await cur.fetchone()
        already_reg = bool(existing and int(existing["registered"]) == 1)

        await conn.execute(
            """
            INSERT INTO deeptalk_participants (
                session_id, user_id, username, full_name,
                registered, registered_at, checked_in, checked_in_at, message_count
            ) VALUES (?, ?, ?, ?, 1, ?, 0, NULL, 0)
            ON CONFLICT(session_id, user_id) DO UPDATE SET
                username = excluded.username,
                full_name = excluded.full_name,
                registered = 1,
                registered_at = COALESCE(deeptalk_participants.registered_at, excluded.registered_at);
            """,
            (session_id, user_id, clean_u, clean_name, ts),
        )
        cnt_cur = await conn.execute(
            "SELECT COUNT(*) AS cnt FROM deeptalk_participants WHERE session_id = ? AND registered = 1;",
            (session_id,),
        )
        cnt_row = await cnt_cur.fetchone()
        total = int(cnt_row["cnt"]) if cnt_row else 0
        await conn.commit()

    return (not already_reg), total


async def unregister_deeptalk_participant(
    *,
    session_id: int,
    user_id: int,
) -> tuple[bool, int]:
    """Cancel pre-registration for a user. Returns (was_registered, total_registered)."""
    conn = get_db()
    lock = get_write_lock()

    async with lock:
        cur = await conn.execute(
            "SELECT registered, checked_in, message_count FROM deeptalk_participants "
            "WHERE session_id = ? AND user_id = ?;",
            (session_id, user_id),
        )
        row = await cur.fetchone()
        if row is None or int(row["registered"]) == 0:
            cnt_cur = await conn.execute(
                "SELECT COUNT(*) AS cnt FROM deeptalk_participants WHERE session_id = ? AND registered = 1;",
                (session_id,),
            )
            cnt_row = await cnt_cur.fetchone()
            return False, (int(cnt_row["cnt"]) if cnt_row else 0)

        if int(row["checked_in"]) == 0 and int(row["message_count"]) == 0:
            await conn.execute(
                "DELETE FROM deeptalk_participants WHERE session_id = ? AND user_id = ?;",
                (session_id, user_id),
            )
        else:
            await conn.execute(
                "UPDATE deeptalk_participants SET registered = 0, registered_at = NULL "
                "WHERE session_id = ? AND user_id = ?;",
                (session_id, user_id),
            )

        cnt_cur = await conn.execute(
            "SELECT COUNT(*) AS cnt FROM deeptalk_participants WHERE session_id = ? AND registered = 1;",
            (session_id,),
        )
        cnt_row = await cnt_cur.fetchone()
        total = int(cnt_row["cnt"]) if cnt_row else 0
        await conn.commit()

    return True, total


async def checkin_deeptalk_participant(
    *,
    session_id: int,
    user_id: int,
    username: str | None,
    full_name: str,
    now_iso: str | None = None,
) -> tuple[bool, int] | None:
    """Atomically check in a user to a 'live' DeepTalk silently.

    Returns:
      - None if the session does not exist or is not currently 'live'.
      - (False, total_checked_in) if user already checked in earlier.
      - (True, total_checked_in) on first check-in.
    """
    conn = get_db()
    lock = get_write_lock()
    ts = now_iso or datetime.now(timezone.utc).isoformat()
    clean_u = _clean_username(username)
    clean_name = (full_name or "").strip() or "کاربر"

    async with lock:
        sess_cur = await conn.execute(
            "SELECT status FROM deeptalk_sessions WHERE id = ?;",
            (session_id,),
        )
        sess_row = await sess_cur.fetchone()
        if sess_row is None or str(sess_row["status"]) != "live":
            return None

        part_cur = await conn.execute(
            "SELECT checked_in FROM deeptalk_participants WHERE session_id = ? AND user_id = ?;",
            (session_id, user_id),
        )
        part_row = await part_cur.fetchone()
        if part_row is not None and int(part_row["checked_in"]) == 1:
            await conn.execute(
                "UPDATE deeptalk_participants SET username = ?, full_name = ? "
                "WHERE session_id = ? AND user_id = ?;",
                (clean_u, clean_name, session_id, user_id),
            )
            cnt_cur = await conn.execute(
                "SELECT COUNT(*) AS cnt FROM deeptalk_participants WHERE session_id = ? AND checked_in = 1;",
                (session_id,),
            )
            cnt_row = await cnt_cur.fetchone()
            await conn.commit()
            return False, (int(cnt_row["cnt"]) if cnt_row else 1)

        await conn.execute(
            """
            INSERT INTO deeptalk_participants (
                session_id, user_id, username, full_name,
                registered, registered_at, checked_in, checked_in_at, message_count
            ) VALUES (?, ?, ?, ?, 0, NULL, 1, ?, 0)
            ON CONFLICT(session_id, user_id) DO UPDATE SET
                username = excluded.username,
                full_name = excluded.full_name,
                checked_in = 1,
                checked_in_at = COALESCE(deeptalk_participants.checked_in_at, excluded.checked_in_at);
            """,
            (session_id, user_id, clean_u, clean_name, ts),
        )
        cnt_cur = await conn.execute(
            "SELECT COUNT(*) AS cnt FROM deeptalk_participants WHERE session_id = ? AND checked_in = 1;",
            (session_id,),
        )
        cnt_row = await cnt_cur.fetchone()
        total_checked_in = int(cnt_row["cnt"]) if cnt_row else 1
        await conn.commit()

    return True, total_checked_in


async def increment_deeptalk_message_count(
    *,
    session_id: int,
    user_id: int,
    username: str | None,
    full_name: str,
) -> None:
    """Increment live discussion message count for a participant in an active DeepTalk."""
    conn = get_db()
    lock = get_write_lock()
    clean_u = _clean_username(username)
    clean_name = (full_name or "").strip() or "کاربر"

    async with lock:
        await conn.execute(
            """
            INSERT INTO deeptalk_participants (
                session_id, user_id, username, full_name,
                registered, registered_at, checked_in, checked_in_at, message_count
            ) VALUES (?, ?, ?, ?, 0, NULL, 0, NULL, 1)
            ON CONFLICT(session_id, user_id) DO UPDATE SET
                username = COALESCE(excluded.username, deeptalk_participants.username),
                full_name = excluded.full_name,
                message_count = deeptalk_participants.message_count + 1;
            """,
            (session_id, user_id, clean_u, clean_name),
        )
        await conn.commit()


async def list_deeptalk_participants(session_id: int) -> list[dict[str, Any]]:
    """List all registered or checked-in participants for a DeepTalk session."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT session_id, user_id, username, full_name, registered, registered_at, "
        "checked_in, checked_in_at, message_count "
        "FROM deeptalk_participants "
        "WHERE session_id = ? AND (registered = 1 OR checked_in = 1) "
        "ORDER BY checked_in DESC, COALESCE(checked_in_at, registered_at) ASC, user_id ASC;",
        (session_id,),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def list_registered_deeptalk_participants(session_id: int) -> list[dict[str, Any]]:
    """Return all pre-registered participants (registered = 1) ordered by registered_at ASC."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT user_id, username, full_name, registered_at "
        "FROM deeptalk_participants "
        "WHERE session_id = ? AND registered = 1 "
        "ORDER BY registered_at ASC, user_id ASC;",
        (session_id,),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def list_deeptalk_dm_targets(session_id: int) -> list[dict[str, Any]]:
    """Return pre-registered participants who have started the bot in private chat (dm_started = 1)."""
    conn = get_db()
    cursor = await conn.execute(
        """
        SELECT p.user_id, p.username, p.full_name
        FROM deeptalk_participants p
        INNER JOIN bot_users u ON u.user_id = p.user_id
        WHERE p.session_id = ? AND p.registered = 1 AND u.dm_started = 1
        ORDER BY p.registered_at ASC;
        """,
        (session_id,),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def get_deeptalk_session_stats(session_id: int) -> dict[str, Any]:
    """Compute attendance, first-responder, message count, and top speakers for a DeepTalk session."""
    conn = get_db()
    agg_cur = await conn.execute(
        """
        SELECT
            COALESCE(SUM(CASE WHEN registered = 1 THEN 1 ELSE 0 END), 0) AS registered_count,
            COALESCE(SUM(CASE WHEN checked_in = 1 THEN 1 ELSE 0 END), 0) AS checked_in_count,
            COALESCE(SUM(CASE WHEN registered = 1 AND checked_in = 1 THEN 1 ELSE 0 END), 0) AS on_time_count,
            COALESCE(SUM(CASE WHEN registered = 0 AND checked_in = 1 THEN 1 ELSE 0 END), 0) AS walk_in_count,
            COALESCE(SUM(CASE WHEN registered = 1 AND checked_in = 0 THEN 1 ELSE 0 END), 0) AS missed_count,
            COALESCE(SUM(message_count), 0) AS total_messages
        FROM deeptalk_participants
        WHERE session_id = ?;
        """,
        (session_id,),
    )
    agg = await agg_cur.fetchone()

    first_cur = await conn.execute(
        "SELECT user_id, username, full_name, checked_in_at FROM deeptalk_participants "
        "WHERE session_id = ? AND checked_in = 1 "
        "ORDER BY checked_in_at ASC, user_id ASC LIMIT 1;",
        (session_id,),
    )
    first_row = await first_cur.fetchone()

    top_cur = await conn.execute(
        "SELECT user_id, username, full_name, message_count FROM deeptalk_participants "
        "WHERE session_id = ? AND message_count > 0 "
        "ORDER BY message_count DESC, checked_in DESC, user_id ASC LIMIT 3;",
        (session_id,),
    )
    top_rows = await top_cur.fetchall()

    return {
        "registered_count": int(agg["registered_count"]) if agg else 0,
        "checked_in_count": int(agg["checked_in_count"]) if agg else 0,
        "on_time_count": int(agg["on_time_count"]) if agg else 0,
        "walk_in_count": int(agg["walk_in_count"]) if agg else 0,
        "missed_count": int(agg["missed_count"]) if agg else 0,
        "total_messages": int(agg["total_messages"]) if agg else 0,
        "first_responder": dict(first_row) if first_row is not None else None,
        "top_speakers": [dict(r) for r in top_rows],
    }


# ---------------- AI Chat Live Awareness & Long-Term Memory ----------------


async def fetch_recent_messages_for_topic(
    chat_id: int,
    thread_id: int,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Fetch the latest messages in a topic (regardless of is_summarized) in chronological order."""
    conn = get_db()
    safe_limit = max(1, min(int(limit), 200))
    cursor = await conn.execute(
        """
        SELECT id, chat_id, thread_id, message_id, user_id, sender_name,
               text, media_type, reply_to_message_id, reply_to_name,
               reply_to_snippet, created_at, is_summarized
        FROM messages
        WHERE chat_id = ? AND thread_id = ?
        ORDER BY created_at DESC, message_id DESC
        LIMIT ?;
        """,
        (chat_id, thread_id, safe_limit),
    )
    rows = await cursor.fetchall()
    result = [dict(r) for r in rows]
    result.reverse()
    return result


async def fetch_messages_after_id(
    chat_id: int,
    thread_id: int,
    after_message_id: int = 0,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Fetch topic messages with message_id > after_message_id ordered chronologically."""
    conn = get_db()
    safe_limit = max(1, min(int(limit), 2000))
    cursor = await conn.execute(
        """
        SELECT id, chat_id, thread_id, message_id, user_id, sender_name,
               text, media_type, reply_to_message_id, reply_to_name,
               reply_to_snippet, created_at, is_summarized
        FROM messages
        WHERE chat_id = ? AND thread_id = ? AND message_id > ?
        ORDER BY message_id ASC
        LIMIT ?;
        """,
        (chat_id, thread_id, int(after_message_id), safe_limit),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def count_messages_after_id(
    chat_id: int,
    thread_id: int,
    after_message_id: int = 0,
) -> int:
    """Count stored topic messages with message_id > after_message_id."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT COUNT(*) AS cnt FROM messages WHERE chat_id = ? AND thread_id = ? AND message_id > ?;",
        (chat_id, thread_id, int(after_message_id)),
    )
    row = await cursor.fetchone()
    return int(row["cnt"]) if row else 0


_ENGLISH_TOPIC_WORD_RE = re.compile(r"\benglish\b")


async def find_free_chat_topic(chat_id: int) -> dict[str, Any] | None:
    """Find the group's free-chat / Hub topic row from the topics table."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, thread_id, name, is_active, updated_at FROM topics WHERE chat_id = ?;",
        (chat_id,),
    )
    rows = await cursor.fetchall()
    for r in rows:
        raw_name = str(r["name"] or "")
        norm = raw_name.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").strip().lower()
        if "گفتگوی آزاد" in norm or "گفتگو آزاد" in norm or "the hub" in norm:
            return dict(r)
    return None


async def find_english_chat_topic(chat_id: int) -> dict[str, Any] | None:
    """Find the group's English practice topic row from the topics table."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, thread_id, name, is_active, updated_at FROM topics WHERE chat_id = ?;",
        (chat_id,),
    )
    rows = await cursor.fetchall()
    for r in rows:
        raw_name = str(r["name"] or "")
        norm = re.sub(
            r"\s+",
            " ",
            raw_name.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " "),
        ).strip().lower()
        if "زبان انگلیسی" in norm or "انگلیسی" in norm or _ENGLISH_TOPIC_WORD_RE.search(norm):
            return dict(r)
    return None


async def get_ai_english_topic_binding(chat_id: int) -> int | None:
    """Return manually bound English AI chat thread_id for chat_id, or None if unset."""
    val = await get_meta_value(f"ai_chat_english_topic:{int(chat_id)}")
    if val is None:
        return None
    try:
        parsed = int(val.strip())
    except ValueError:
        return None
    return parsed if parsed > 0 else None


async def set_ai_english_topic_binding(chat_id: int, thread_id: int | None) -> None:
    """Persist or clear manual English AI chat thread_id binding in meta settings."""
    key = f"ai_chat_english_topic:{int(chat_id)}"
    if thread_id is None:
        conn = get_db()
        lock = get_write_lock()
        async with lock:
            await conn.execute("DELETE FROM meta WHERE key = ?;", (key,))
            await conn.commit()
        return
    await set_meta_value(key, str(int(thread_id)))


async def upsert_ai_memory_source(
    chat_id: int,
    thread_id: int,
    topic_name: str | None = None,
) -> dict[str, Any]:
    """Register or update a topic as an AI memory learning source."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_name = topic_name.strip() if isinstance(topic_name, str) and topic_name.strip() else None

    async with lock:
        await conn.execute(
            """
            INSERT INTO ai_chat_memory_sources (
                chat_id, thread_id, topic_name, last_learned_message_id, last_learned_at, created_at
            ) VALUES (?, ?, ?, 0, NULL, ?)
            ON CONFLICT(chat_id, thread_id) DO UPDATE SET
                topic_name = COALESCE(excluded.topic_name, ai_chat_memory_sources.topic_name);
            """,
            (chat_id, thread_id, clean_name, now_iso),
        )
        await conn.commit()
        cursor = await conn.execute(
            "SELECT chat_id, thread_id, topic_name, last_learned_message_id, last_learned_at, created_at "
            "FROM ai_chat_memory_sources WHERE chat_id = ? AND thread_id = ?;",
            (chat_id, thread_id),
        )
        row = await cursor.fetchone()
    return dict(row) if row else {
        "chat_id": chat_id,
        "thread_id": thread_id,
        "topic_name": clean_name,
        "last_learned_message_id": 0,
        "last_learned_at": None,
        "created_at": now_iso,
    }


async def get_ai_memory_source(chat_id: int, thread_id: int) -> dict[str, Any] | None:
    """Fetch a registered AI memory source topic row if present."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, thread_id, topic_name, last_learned_message_id, last_learned_at, created_at "
        "FROM ai_chat_memory_sources WHERE chat_id = ? AND thread_id = ?;",
        (chat_id, thread_id),
    )
    row = await cursor.fetchone()
    return dict(row) if row else None


async def list_ai_memory_sources(chat_id: int | None = None) -> list[dict[str, Any]]:
    """List registered AI memory source topics globally or for a specific group."""
    conn = get_db()
    if chat_id is not None:
        cursor = await conn.execute(
            "SELECT chat_id, thread_id, topic_name, last_learned_message_id, last_learned_at, created_at "
            "FROM ai_chat_memory_sources WHERE chat_id = ? ORDER BY created_at ASC, thread_id ASC;",
            (chat_id,),
        )
    else:
        cursor = await conn.execute(
            "SELECT chat_id, thread_id, topic_name, last_learned_message_id, last_learned_at, created_at "
            "FROM ai_chat_memory_sources ORDER BY created_at ASC, chat_id ASC, thread_id ASC;"
        )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def update_ai_memory_source_progress(
    chat_id: int,
    thread_id: int,
    last_learned_message_id: int,
    topic_name: str | None = None,
) -> None:
    """Advance last_learned_message_id watermark and timestamp for an AI memory source."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_name = topic_name.strip() if isinstance(topic_name, str) and topic_name.strip() else None

    async with lock:
        await conn.execute(
            """
            INSERT INTO ai_chat_memory_sources (
                chat_id, thread_id, topic_name, last_learned_message_id, last_learned_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id, thread_id) DO UPDATE SET
                last_learned_message_id = MAX(ai_chat_memory_sources.last_learned_message_id, excluded.last_learned_message_id),
                last_learned_at = excluded.last_learned_at,
                topic_name = COALESCE(excluded.topic_name, ai_chat_memory_sources.topic_name);
            """,
            (chat_id, thread_id, clean_name, int(last_learned_message_id), now_iso, now_iso),
        )
        await conn.commit()


async def get_ai_group_memory(chat_id: int) -> dict[str, Any] | None:
    """Fetch persisted group culture and ongoing topics memory for chat_id."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, group_title, culture_summary, inside_jokes, ongoing_topics, updated_at "
        "FROM ai_group_memory WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row else None


async def upsert_ai_group_memory(
    chat_id: int,
    group_title: str | None,
    culture_summary: str,
    inside_jokes: str,
    ongoing_topics: str,
) -> None:
    """Insert or update persisted group culture memory for chat_id."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_title = group_title.strip() if isinstance(group_title, str) and group_title.strip() else None

    async with lock:
        await conn.execute(
            """
            INSERT INTO ai_group_memory (
                chat_id, group_title, culture_summary, inside_jokes, ongoing_topics, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                group_title = COALESCE(excluded.group_title, ai_group_memory.group_title),
                culture_summary = excluded.culture_summary,
                inside_jokes = excluded.inside_jokes,
                ongoing_topics = excluded.ongoing_topics,
                updated_at = excluded.updated_at;
            """,
            (
                chat_id,
                clean_title,
                culture_summary.strip(),
                inside_jokes.strip(),
                ongoing_topics.strip(),
                now_iso,
            ),
        )
        await conn.commit()


async def upsert_ai_member_profile(
    chat_id: int,
    user_id: int,
    display_name: str,
    personality_summary: str,
    speaking_style: str | None,
    interests_and_topics: str | None,
    notable_facts: str | None,
    add_message_count: int = 0,
    last_seen_at: str | None = None,
) -> None:
    """Insert or update an evolving AI member personality profile."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_seen = last_seen_at or now_iso

    async with lock:
        await conn.execute(
            """
            INSERT INTO ai_member_profiles (
                chat_id, user_id, display_name, personality_summary,
                speaking_style, interests_and_topics, notable_facts,
                message_count, last_seen_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id, user_id) DO UPDATE SET
                display_name = excluded.display_name,
                personality_summary = excluded.personality_summary,
                speaking_style = COALESCE(excluded.speaking_style, ai_member_profiles.speaking_style),
                interests_and_topics = COALESCE(excluded.interests_and_topics, ai_member_profiles.interests_and_topics),
                notable_facts = COALESCE(excluded.notable_facts, ai_member_profiles.notable_facts),
                message_count = ai_member_profiles.message_count + excluded.message_count,
                last_seen_at = CASE
                    WHEN excluded.last_seen_at > ai_member_profiles.last_seen_at THEN excluded.last_seen_at
                    ELSE ai_member_profiles.last_seen_at
                END,
                updated_at = excluded.updated_at;
            """,
            (
                chat_id,
                int(user_id),
                display_name.strip() or "عضو",
                personality_summary.strip(),
                speaking_style.strip() if speaking_style and speaking_style.strip() else None,
                interests_and_topics.strip() if interests_and_topics and interests_and_topics.strip() else None,
                notable_facts.strip() if notable_facts and notable_facts.strip() else None,
                max(0, int(add_message_count)),
                clean_seen,
                now_iso,
            ),
        )
        await conn.commit()


async def list_ai_member_profiles(
    chat_id: int,
    priority_user_ids: list[int] | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return learned member profiles for chat_id, prioritizing priority_user_ids first."""
    conn = get_db()
    safe_limit = max(1, min(int(limit), 100))
    cursor = await conn.execute(
        """
        SELECT chat_id, user_id, display_name, personality_summary,
               speaking_style, interests_and_topics, notable_facts,
               message_count, last_seen_at, updated_at
        FROM ai_member_profiles
        WHERE chat_id = ?
        ORDER BY message_count DESC, updated_at DESC;
        """,
        (chat_id,),
    )
    all_rows = [dict(r) for r in await cursor.fetchall()]
    if not all_rows:
        return []

    by_uid = {int(r["user_id"]): r for r in all_rows}
    ordered: list[dict[str, Any]] = []
    seen: set[int] = set()

    for uid in priority_user_ids or []:
        if uid in by_uid and uid not in seen:
            ordered.append(by_uid[uid])
            seen.add(uid)
            if len(ordered) >= safe_limit:
                return ordered

    for row in all_rows:
        uid = int(row["user_id"])
        if uid not in seen:
            ordered.append(row)
            seen.add(uid)
            if len(ordered) >= safe_limit:
                break

    return ordered


async def list_ai_member_profiles_page(
    chat_id: int,
    *,
    limit: int = 5,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Return a deterministic page of learned member profiles ordered by activity."""
    conn = get_db()
    safe_limit = max(1, min(int(limit), 50))
    safe_offset = max(0, int(offset))
    cursor = await conn.execute(
        """
        SELECT chat_id, user_id, display_name, personality_summary,
               speaking_style, interests_and_topics, notable_facts,
               message_count, last_seen_at, updated_at
        FROM ai_member_profiles
        WHERE chat_id = ?
        ORDER BY message_count DESC, updated_at DESC, user_id ASC
        LIMIT ? OFFSET ?;
        """,
        (chat_id, safe_limit, safe_offset),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def count_ai_member_profiles(chat_id: int) -> int:
    """Count learned AI member personality profiles stored for chat_id."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT COUNT(*) AS cnt FROM ai_member_profiles WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return int(row["cnt"]) if row else 0


async def clear_ai_chat_long_term_memory(chat_id: int) -> tuple[int, int]:
    """Delete learned member/group memory for chat_id and reset source watermarks."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        c1 = await conn.execute("DELETE FROM ai_member_profiles WHERE chat_id = ?;", (chat_id,))
        c2 = await conn.execute("DELETE FROM ai_group_memory WHERE chat_id = ?;", (chat_id,))
        await conn.execute(
            "UPDATE ai_chat_memory_sources SET last_learned_message_id = 0, last_learned_at = NULL WHERE chat_id = ?;",
            (chat_id,),
        )
        await conn.commit()
    return int(c1.rowcount or 0), int(c2.rowcount or 0)


# ---------------------------------------------------------------------------
# Music Downloader settings & track index
# ---------------------------------------------------------------------------


async def get_music_settings(chat_id: int) -> dict[str, Any] | None:
    """Read-only lookup of per-group music downloader settings."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT chat_id, enabled, thread_id, updated_at FROM music_settings WHERE chat_id = ?;",
        (chat_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def ensure_music_settings(chat_id: int) -> dict[str, Any]:
    """Retrieve music downloader settings for chat_id or initialize defaults (enabled=1, thread_id=None)."""
    existing = await get_music_settings(chat_id)
    if existing is not None:
        return existing

    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    async with lock:
        cursor = await conn.execute(
            "SELECT chat_id, enabled, thread_id, updated_at FROM music_settings WHERE chat_id = ?;",
            (chat_id,),
        )
        row = await cursor.fetchone()
        if row is not None:
            return dict(row)

        await conn.execute(
            """
            INSERT INTO music_settings (chat_id, enabled, thread_id, updated_at)
            VALUES (?, 1, NULL, ?);
            """,
            (chat_id, now_iso),
        )
        await conn.commit()

    return {
        "chat_id": chat_id,
        "enabled": 1,
        "thread_id": None,
        "updated_at": now_iso,
    }


async def set_music_enabled(chat_id: int, enabled: int) -> None:
    """Enable (1) or disable (0) music track indexing for chat_id."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    val = 1 if int(enabled) else 0
    async with lock:
        await conn.execute(
            """
            INSERT INTO music_settings (chat_id, enabled, thread_id, updated_at)
            VALUES (?, ?, NULL, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                enabled = excluded.enabled,
                updated_at = excluded.updated_at;
            """,
            (chat_id, val, now_iso),
        )
        await conn.commit()


async def set_music_topic(
    chat_id: int,
    thread_id: int | None,
    *,
    auto_enable: bool = True,
) -> None:
    """Set (or clear with None) the dedicated music topic thread_id for chat_id."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    async with lock:
        if auto_enable:
            await conn.execute(
                """
                INSERT INTO music_settings (chat_id, enabled, thread_id, updated_at)
                VALUES (?, 1, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    enabled = 1,
                    thread_id = excluded.thread_id,
                    updated_at = excluded.updated_at;
                """,
                (chat_id, thread_id, now_iso),
            )
        else:
            await conn.execute(
                """
                INSERT INTO music_settings (chat_id, enabled, thread_id, updated_at)
                VALUES (?, 1, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    thread_id = excluded.thread_id,
                    updated_at = excluded.updated_at;
                """,
                (chat_id, thread_id, now_iso),
            )
        await conn.commit()


async def insert_music_track(
    *,
    chat_id: int,
    thread_id: int,
    message_id: int,
    file_id: str,
    file_unique_id: str | None = None,
    media_type: str = "audio",
    title: str | None = None,
    performer: str | None = None,
    file_name: str | None = None,
    caption: str | None = None,
    duration: int | None = None,
    file_size: int | None = None,
    mime_type: str | None = None,
    sender_user_id: int | None = None,
    sender_name: str = "کاربر",
    created_at: str | None = None,
) -> int | None:
    """Insert an indexed music track (ignoring duplicates on (chat_id, message_id))."""
    conn = get_db()
    lock = get_write_lock()
    ts = created_at or datetime.now(timezone.utc).isoformat()
    async with lock:
        cursor = await conn.execute(
            """
            INSERT OR IGNORE INTO music_tracks (
                chat_id, thread_id, message_id, file_id, file_unique_id,
                media_type, title, performer, file_name, caption,
                duration, file_size, mime_type, sender_user_id, sender_name,
                created_at, download_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0);
            """,
            (
                chat_id,
                thread_id,
                message_id,
                file_id,
                file_unique_id,
                media_type,
                title,
                performer,
                file_name,
                caption,
                duration,
                file_size,
                mime_type,
                sender_user_id,
                sender_name,
                ts,
            ),
        )
        await conn.commit()
        if cursor.rowcount and cursor.rowcount > 0:
            return int(cursor.lastrowid)
        return None


async def get_music_track_by_id(track_id: int) -> dict[str, Any] | None:
    """Fetch a music track by its primary key id."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT * FROM music_tracks WHERE id = ?;",
        (track_id,),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def get_music_track_by_chat_and_message(
    chat_id: int,
    message_id: int,
) -> dict[str, Any] | None:
    """Fetch a music track by exact (chat_id, message_id)."""
    conn = get_db()
    cursor = await conn.execute(
        "SELECT * FROM music_tracks WHERE chat_id = ? AND message_id = ?;",
        (chat_id, message_id),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def get_music_track_by_message_id_in_chats(
    message_id: int,
    chat_ids: list[int],
) -> dict[str, Any] | None:
    """Fetch the most recent matching music track for message_id across allowed chat_ids."""
    if not chat_ids:
        return None
    conn = get_db()
    placeholders = ",".join("?" for _ in chat_ids)
    cursor = await conn.execute(
        f"""
        SELECT * FROM music_tracks
        WHERE message_id = ? AND chat_id IN ({placeholders})
        ORDER BY id DESC
        LIMIT 1;
        """,
        (message_id, *chat_ids),
    )
    row = await cursor.fetchone()
    return dict(row) if row is not None else None


async def list_recent_music_tracks(
    chat_ids: list[int],
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """List recently indexed music tracks across chat_ids ordered newest first."""
    if not chat_ids:
        return []
    conn = get_db()
    safe_limit = max(1, min(int(limit), 200))
    safe_offset = max(0, int(offset))
    placeholders = ",".join("?" for _ in chat_ids)
    cursor = await conn.execute(
        f"""
        SELECT * FROM music_tracks
        WHERE chat_id IN ({placeholders})
        ORDER BY created_at DESC, id DESC
        LIMIT ? OFFSET ?;
        """,
        (*chat_ids, safe_limit, safe_offset),
    )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def count_music_tracks(
    chat_id: int | None = None,
    chat_ids: list[int] | None = None,
) -> int:
    """Count indexed music tracks for a single chat_id, a list of chat_ids, or all chats."""
    conn = get_db()
    if chat_id is not None:
        cursor = await conn.execute(
            "SELECT COUNT(*) AS cnt FROM music_tracks WHERE chat_id = ?;",
            (chat_id,),
        )
    elif chat_ids is not None:
        if not chat_ids:
            return 0
        placeholders = ",".join("?" for _ in chat_ids)
        cursor = await conn.execute(
            f"SELECT COUNT(*) AS cnt FROM music_tracks WHERE chat_id IN ({placeholders});",
            tuple(chat_ids),
        )
    else:
        cursor = await conn.execute("SELECT COUNT(*) AS cnt FROM music_tracks;")
    row = await cursor.fetchone()
    return int(row["cnt"]) if row else 0


async def increment_music_download_count(track_id: int) -> None:
    """Atomically increment download_count for a track."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await conn.execute(
            "UPDATE music_tracks SET download_count = download_count + 1 WHERE id = ?;",
            (track_id,),
        )
        await conn.commit()


# ---------------------------------------------------------------------------
# AI Chat Media Bank & Auto-Collect Settings
# ---------------------------------------------------------------------------

AI_CHAT_MEDIA_TYPES: tuple[str, ...] = ("sticker", "animation", "video_note")
AI_CHAT_MEDIA_MOODS: tuple[str, ...] = ("laugh", "agree", "disagree", "hype", "general")
AI_CHAT_AUTO_MEDIA_MAX_PER_TYPE = 80


async def get_ai_chat_media_autocollect() -> bool:
    """Return True unless passive sticker/GIF auto-collection is explicitly disabled in meta."""
    val = await get_meta_value("ai_chat_media_autocollect")
    if val is None:
        return True
    cleaned = val.strip().lower()
    if cleaned in ("0", "false", "off", "no", "disabled"):
        return False
    return True


async def set_ai_chat_media_autocollect(enabled: bool) -> None:
    """Persist passive sticker/GIF auto-collection toggle ('1' or '0') in meta."""
    await set_meta_value("ai_chat_media_autocollect", "1" if enabled else "0")


async def get_ai_chat_vision_enabled() -> bool:
    """Return True unless AI chat Vision & profile inspection is explicitly disabled in meta."""
    val = await get_meta_value("ai_chat_vision_enabled")
    if val is None:
        return True
    cleaned = val.strip().lower()
    if cleaned in ("0", "false", "off", "no", "disabled"):
        return False
    return True


async def set_ai_chat_vision_enabled(enabled: bool) -> None:
    """Persist AI chat Vision & profile inspection toggle ('1' or '0') in meta."""
    await set_meta_value("ai_chat_vision_enabled", "1" if enabled else "0")


def _normalize_media_mood(mood: str | None) -> str:
    cleaned = (mood or "general").strip().lower()
    return cleaned if cleaned in AI_CHAT_MEDIA_MOODS else "general"


async def upsert_ai_chat_media(
    *,
    media_type: str,
    file_id: str,
    file_unique_id: str,
    mood: str = "general",
    emoji: str | None = None,
    source: str = "manual",
    added_by: int | None = None,
    chat_id: int | None = None,
) -> tuple[int, bool]:
    """Insert or update an AI chat media entry; returns (row_id, is_new)."""
    if media_type not in AI_CHAT_MEDIA_TYPES:
        raise ValueError(f"Unsupported AI chat media_type: {media_type}")
    clean_fid = str(file_id or "").strip()
    clean_uid = str(file_unique_id or "").strip()
    if not clean_fid or not clean_uid:
        raise ValueError("file_id and file_unique_id must be non-empty")

    norm_mood = _normalize_media_mood(mood)
    clean_emoji = emoji.strip() if isinstance(emoji, str) and emoji.strip() else None
    clean_source = "manual" if str(source).strip().lower() == "manual" else "auto"
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = get_db()
    lock = get_write_lock()
    async with lock:
        cur = await conn.execute(
            "SELECT id, source FROM ai_chat_media WHERE media_type = ? AND file_unique_id = ?;",
            (media_type, clean_uid),
        )
        existing = await cur.fetchone()
        if existing is not None:
            row_id = int(existing["id"])
            if clean_source == "manual":
                await conn.execute(
                    """
                    UPDATE ai_chat_media
                    SET file_id = ?,
                        mood = ?,
                        emoji = COALESCE(?, emoji),
                        source = 'manual',
                        added_by = COALESCE(?, added_by),
                        chat_id = COALESCE(?, chat_id)
                    WHERE id = ?;
                    """,
                    (clean_fid, norm_mood, clean_emoji, added_by, chat_id, row_id),
                )
            else:
                await conn.execute(
                    """
                    UPDATE ai_chat_media
                    SET file_id = ?,
                        emoji = COALESCE(?, emoji)
                    WHERE id = ?;
                    """,
                    (clean_fid, clean_emoji, row_id),
                )
            await conn.commit()
            return row_id, False

        ins = await conn.execute(
            """
            INSERT INTO ai_chat_media (
                media_type, file_id, file_unique_id, mood, emoji, source,
                added_by, chat_id, created_at, use_count, last_used_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL);
            """,
            (
                media_type,
                clean_fid,
                clean_uid,
                norm_mood,
                clean_emoji,
                clean_source,
                added_by,
                chat_id,
                now_iso,
            ),
        )
        row_id = int(ins.lastrowid)

        if clean_source == "auto":
            cnt_cur = await conn.execute(
                "SELECT COUNT(*) AS cnt FROM ai_chat_media WHERE media_type = ? AND source = 'auto';",
                (media_type,),
            )
            cnt_row = await cnt_cur.fetchone()
            auto_count = int(cnt_row["cnt"]) if cnt_row else 0
            overflow = auto_count - AI_CHAT_AUTO_MEDIA_MAX_PER_TYPE
            if overflow > 0:
                await conn.execute(
                    """
                    DELETE FROM ai_chat_media
                    WHERE id IN (
                        SELECT id FROM ai_chat_media
                        WHERE media_type = ? AND source = 'auto'
                        ORDER BY use_count ASC, created_at ASC, id ASC
                        LIMIT ?
                    );
                    """,
                    (media_type, overflow),
                )

        await conn.commit()
        return row_id, True


async def count_ai_chat_media_by_type() -> dict[str, int]:
    """Return total stored AI chat media counts keyed by media_type."""
    counts = {mtype: 0 for mtype in AI_CHAT_MEDIA_TYPES}
    conn = get_db()
    cursor = await conn.execute(
        "SELECT media_type, COUNT(*) AS cnt FROM ai_chat_media GROUP BY media_type;"
    )
    for row in await cursor.fetchall():
        mtype = str(row["media_type"])
        if mtype in counts:
            counts[mtype] = int(row["cnt"] or 0)
    return counts


async def count_ai_chat_media_by_source() -> dict[str, int]:
    """Return total stored AI chat media counts keyed by source ('manual', 'auto')."""
    counts = {"manual": 0, "auto": 0}
    conn = get_db()
    cursor = await conn.execute(
        "SELECT source, COUNT(*) AS cnt FROM ai_chat_media GROUP BY source;"
    )
    for row in await cursor.fetchall():
        src = str(row["source"])
        if src in counts:
            counts[src] = int(row["cnt"] or 0)
    return counts


async def list_ai_chat_media_candidates(
    media_type: str,
    *,
    mood: str | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Fetch candidate AI chat media items preferring manual items and least-recently-used ones."""
    if media_type not in AI_CHAT_MEDIA_TYPES:
        return []
    conn = get_db()
    safe_limit = max(1, min(int(limit), 50))
    order_clause = (
        "ORDER BY CASE WHEN source = 'manual' THEN 0 ELSE 1 END ASC, "
        "use_count ASC, COALESCE(last_used_at, '') ASC, id DESC LIMIT ?;"
    )
    if mood is not None:
        norm_mood = _normalize_media_mood(mood)
        cursor = await conn.execute(
            f"""
            SELECT id, media_type, file_id, file_unique_id, mood, emoji, source,
                   added_by, chat_id, created_at, use_count, last_used_at
            FROM ai_chat_media
            WHERE media_type = ? AND mood = ?
            {order_clause}
            """,
            (media_type, norm_mood, safe_limit),
        )
    else:
        cursor = await conn.execute(
            f"""
            SELECT id, media_type, file_id, file_unique_id, mood, emoji, source,
                   added_by, chat_id, created_at, use_count, last_used_at
            FROM ai_chat_media
            WHERE media_type = ?
            {order_clause}
            """,
            (media_type, safe_limit),
        )
    rows = await cursor.fetchall()
    return [dict(r) for r in rows]


async def mark_ai_chat_media_used(media_id: int) -> None:
    """Increment use_count and update last_used_at for a sent AI chat media item."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    async with lock:
        await conn.execute(
            "UPDATE ai_chat_media SET use_count = use_count + 1, last_used_at = ? WHERE id = ?;",
            (now_iso, int(media_id)),
        )
        await conn.commit()


async def delete_ai_chat_media_by_id(media_id: int) -> bool:
    """Delete a single AI chat media entry by id."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        cur = await conn.execute("DELETE FROM ai_chat_media WHERE id = ?;", (int(media_id),))
        await conn.commit()
        return cur.rowcount > 0


async def clear_ai_chat_media(
    *,
    media_type: str | None = None,
    source: str | None = None,
) -> int:
    """Delete AI chat media entries optionally filtered by media_type and/or source."""
    clauses: list[str] = []
    params: list[Any] = []
    if media_type is not None:
        clauses.append("media_type = ?")
        params.append(media_type)
    if source is not None:
        clauses.append("source = ?")
        params.append(source)

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        cur = await conn.execute(f"DELETE FROM ai_chat_media{where_sql};", tuple(params))
        await conn.commit()
        return int(cur.rowcount or 0)


# ---------------------------------------------------------------------------
# Hills Hive Anonymous Form Campaigns & Submissions
# ---------------------------------------------------------------------------


async def create_form_campaign(
    *,
    title: str,
    created_by: int,
    target_chat_id: int | None = None,
    target_thread_id: int | None = None,
) -> dict[str, Any]:
    """Create and persist a new active form campaign."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    async with lock:
        cur = await conn.execute(
            """
            INSERT INTO form_campaigns (
                title, status, created_by, target_chat_id, target_thread_id,
                announce_message_id, created_at, closed_at, closed_by
            )
            VALUES (?, 'active', ?, ?, ?, NULL, ?, NULL, NULL);
            """,
            (title, int(created_by), target_chat_id, target_thread_id, now_iso),
        )
        campaign_id = int(cur.lastrowid)
        await conn.commit()
        row_cur = await conn.execute(
            "SELECT * FROM form_campaigns WHERE id = ?;",
            (campaign_id,),
        )
        row = await row_cur.fetchone()
    return dict(row) if row else {
        "id": campaign_id,
        "title": title,
        "status": "active",
        "created_by": int(created_by),
        "target_chat_id": target_chat_id,
        "target_thread_id": target_thread_id,
        "announce_message_id": None,
        "created_at": now_iso,
        "closed_at": None,
        "closed_by": None,
    }


async def get_form_campaign(campaign_id: int) -> dict[str, Any] | None:
    """Fetch a single form campaign by ID."""
    conn = get_db()
    cur = await conn.execute(
        "SELECT * FROM form_campaigns WHERE id = ?;",
        (int(campaign_id),),
    )
    row = await cur.fetchone()
    return dict(row) if row else None


async def get_active_form_campaign() -> dict[str, Any] | None:
    """Return the most recently created active form campaign, if any."""
    conn = get_db()
    cur = await conn.execute(
        """
        SELECT * FROM form_campaigns
        WHERE status = 'active'
        ORDER BY id DESC
        LIMIT 1;
        """
    )
    row = await cur.fetchone()
    return dict(row) if row else None


async def list_form_campaigns(
    *,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """List form campaigns ordered newest-first, optionally filtered by status."""
    conn = get_db()
    if status is not None:
        cur = await conn.execute(
            """
            SELECT fc.*, COALESCE(cnt.response_count, 0) AS response_count
            FROM form_campaigns fc
            LEFT JOIN (
                SELECT campaign_id, COUNT(*) AS response_count
                FROM form_submissions
                GROUP BY campaign_id
            ) cnt ON cnt.campaign_id = fc.id
            WHERE fc.status = ?
            ORDER BY fc.id DESC
            LIMIT ? OFFSET ?;
            """,
            (status, int(limit), int(offset)),
        )
    else:
        cur = await conn.execute(
            """
            SELECT fc.*, COALESCE(cnt.response_count, 0) AS response_count
            FROM form_campaigns fc
            LEFT JOIN (
                SELECT campaign_id, COUNT(*) AS response_count
                FROM form_submissions
                GROUP BY campaign_id
            ) cnt ON cnt.campaign_id = fc.id
            ORDER BY fc.id DESC
            LIMIT ? OFFSET ?;
            """,
            (int(limit), int(offset)),
        )
    rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def count_form_campaigns(*, status: str | None = None) -> int:
    """Return total number of form campaigns, optionally filtered by status."""
    conn = get_db()
    if status is not None:
        cur = await conn.execute(
            "SELECT COUNT(*) FROM form_campaigns WHERE status = ?;",
            (status,),
        )
    else:
        cur = await conn.execute("SELECT COUNT(*) FROM form_campaigns;")
    row = await cur.fetchone()
    return int(row[0]) if row else 0


async def update_form_campaign_announcement(
    campaign_id: int,
    *,
    target_chat_id: int,
    target_thread_id: int,
    announce_message_id: int,
) -> None:
    """Persist where the form invitation card was published in a group topic."""
    conn = get_db()
    lock = get_write_lock()
    async with lock:
        await conn.execute(
            """
            UPDATE form_campaigns
            SET target_chat_id = ?, target_thread_id = ?, announce_message_id = ?
            WHERE id = ?;
            """,
            (int(target_chat_id), int(target_thread_id), int(announce_message_id), int(campaign_id)),
        )
        await conn.commit()


async def close_form_campaign(campaign_id: int, *, closed_by: int) -> dict[str, Any] | None:
    """Atomically close an active form campaign and return the updated record, or None if already closed/missing."""
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    async with lock:
        cur = await conn.execute(
            """
            UPDATE form_campaigns
            SET status = 'closed', closed_at = ?, closed_by = ?
            WHERE id = ? AND status = 'active';
            """,
            (now_iso, int(closed_by), int(campaign_id)),
        )
        await conn.commit()
        if cur.rowcount == 0:
            return None
        row_cur = await conn.execute(
            "SELECT * FROM form_campaigns WHERE id = ?;",
            (int(campaign_id),),
        )
        row = await row_cur.fetchone()
    return dict(row) if row else None


async def has_user_submitted_form(campaign_id: int, user_hash: str) -> bool:
    """Return True if user_hash has already submitted a response to campaign_id."""
    conn = get_db()
    cur = await conn.execute(
        """
        SELECT 1 FROM form_participants
        WHERE campaign_id = ? AND user_hash = ?
        LIMIT 1;
        """,
        (int(campaign_id), user_hash),
    )
    return (await cur.fetchone()) is not None


async def submit_form_response(
    *,
    campaign_id: int,
    answers: dict[str, Any],
    user_hash: str,
    allow_multiple: bool = False,
) -> int | None:
    """Atomically record an anonymous form submission and participation hash.

    Returns the sequential 1-based response_number, or None if the campaign is not active
    or the non-admin participant already submitted.
    """
    conn = get_db()
    lock = get_write_lock()
    now_iso = datetime.now(timezone.utc).isoformat()
    answers_json = json.dumps(answers, ensure_ascii=False)

    async with lock:
        c_cur = await conn.execute(
            "SELECT status FROM form_campaigns WHERE id = ?;",
            (int(campaign_id),),
        )
        c_row = await c_cur.fetchone()
        if not c_row or c_row["status"] != "active":
            return None

        if not allow_multiple:
            p_cur = await conn.execute(
                "SELECT 1 FROM form_participants WHERE campaign_id = ? AND user_hash = ? LIMIT 1;",
                (int(campaign_id), user_hash),
            )
            if await p_cur.fetchone() is not None:
                return None

        num_cur = await conn.execute(
            "SELECT COALESCE(MAX(response_number), 0) + 1 FROM form_submissions WHERE campaign_id = ?;",
            (int(campaign_id),),
        )
        num_row = await num_cur.fetchone()
        response_number = int(num_row[0]) if num_row else 1

        await conn.execute(
            """
            INSERT INTO form_submissions (campaign_id, response_number, answers_json, submitted_at)
            VALUES (?, ?, ?, ?);
            """,
            (int(campaign_id), response_number, answers_json, now_iso),
        )
        await conn.execute(
            """
            INSERT INTO form_participants (campaign_id, user_hash, submission_count, last_submitted_at)
            VALUES (?, ?, 1, ?)
            ON CONFLICT(campaign_id, user_hash) DO UPDATE SET
                submission_count = form_participants.submission_count + 1,
                last_submitted_at = excluded.last_submitted_at;
            """,
            (int(campaign_id), user_hash, now_iso),
        )
        await conn.commit()
    return response_number


async def count_form_submissions(campaign_id: int) -> int:
    """Return total number of anonymous submissions recorded for campaign_id."""
    conn = get_db()
    cur = await conn.execute(
        "SELECT COUNT(*) FROM form_submissions WHERE campaign_id = ?;",
        (int(campaign_id),),
    )
    row = await cur.fetchone()
    return int(row[0]) if row else 0


async def list_form_submissions(campaign_id: int) -> list[dict[str, Any]]:
    """Return all anonymous submissions for campaign_id ordered by response_number."""
    conn = get_db()
    cur = await conn.execute(
        """
        SELECT id, campaign_id, response_number, answers_json, submitted_at
        FROM form_submissions
        WHERE campaign_id = ?
        ORDER BY response_number ASC;
        """,
        (int(campaign_id),),
    )
    rows = await cur.fetchall()
    result: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["answers"] = json.loads(item["answers_json"])
        except Exception:
            item["answers"] = {}
        result.append(item)
    return result
