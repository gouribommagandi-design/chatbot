from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import uuid
import base64
import time
import json
from urllib import error, parse, request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
fallback_model_name = os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or None
db_path = Path(os.getenv("CHATBOT_DB_PATH", Path(__file__).parent / "chat_history.db"))
rate_limit_seconds = float(os.getenv("RATE_LIMIT_SECONDS", "3"))
max_history_messages = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))
max_output_tokens = int(os.getenv("MAX_OUTPUT_TOKENS", "300"))
cache_ttl_seconds = int(os.getenv("CACHE_TTL_SECONDS", "86400"))
upload_max_bytes = int(os.getenv("UPLOAD_MAX_BYTES", str(5 * 1024 * 1024)))
admin_token = os.getenv("ADMIN_TOKEN", "").strip()
app_base_url = os.getenv("APP_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
oauth_state_secret = os.getenv("OAUTH_STATE_SECRET", "").strip() or secrets.token_urlsafe(32)

google_client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
google_client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
github_client_id = os.getenv("GITHUB_CLIENT_ID", "").strip()
github_client_secret = os.getenv("GITHUB_CLIENT_SECRET", "").strip()
linkedin_client_id = os.getenv("LINKEDIN_CLIENT_ID", "").strip()
linkedin_client_secret = os.getenv("LINKEDIN_CLIENT_SECRET", "").strip()

SYSTEM_PROMPT = (
    "You are a helpful assistant for students. "
    "Keep replies short (4-8 lines). "
    "Use simple English. "
    "Only give detailed answer when user says: 'explain in detail'."
)
EMPTY_REPLY = "I could not generate a text reply for that. Please rephrase and try again."
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
STATIC_ADMIN = Path(__file__).parent / "static" / "admin.html"

client = genai.Client(api_key=api_key)
config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    max_output_tokens=max_output_tokens,
)

app = FastAPI(title="Realtime Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    name: str = Field(min_length=2, max_length=50)
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)


class UpdateProfileRequest(BaseModel):
    name: str = Field(min_length=2, max_length=50)


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def now_epoch() -> float:
    return datetime.now(timezone.utc).timestamp()


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def ensure_column(table: str, column: str, ddl: str) -> None:
    with get_db() as conn:
        cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
        names = {str(row["name"]) for row in cols}
        if column not in names:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id INTEGER,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS response_cache (
                user_id INTEGER NOT NULL,
                prompt_hash TEXT NOT NULL,
                response_text TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY(user_id, prompt_hash),
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_rate_limits (
                user_id INTEGER PRIMARY KEY,
                last_request_at REAL NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id, id)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_updated ON response_cache(updated_at)")

    ensure_column("conversations", "user_id", "user_id INTEGER")
    ensure_column("users", "email", "email TEXT")
    ensure_column("users", "name", "name TEXT")
    with get_db() as conn:
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conversations_user_updated ON conversations(user_id, updated_at DESC)"
        )
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique ON users(email)")


def normalize_title(text: str) -> str:
    clean = " ".join(text.strip().split())
    return (clean[:60] + "...") if len(clean) > 60 else clean or "New Chat"


def normalize_prompt(text: str) -> str:
    return " ".join(text.strip().lower().split())


def normalize_name(text: str) -> str:
    return " ".join(text.strip().split())[:50]


def normalize_email(text: str) -> str:
    return text.strip().lower()


def normalize_username(text: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", text.strip().lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-._")
    return slug[:30] or "user"


def is_valid_email(text: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text or "") is not None


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False

    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return hmac.compare_digest(actual, expected)


def parse_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    prefix = "Bearer "
    if not authorization.startswith(prefix):
        return None
    token = authorization[len(prefix) :].strip()
    return token or None


def get_user_by_token(token: str) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.email, u.name, u.created_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()

    if not row:
        return None
    raw_name = row["name"]
    name = str(raw_name) if raw_name else str(row["username"])
    raw_email = row["email"]
    email = str(raw_email) if raw_email else ""
    return {
        "id": int(row["id"]),
        "username": str(row["username"]),
        "name": name,
        "email": email,
        "created_at": str(row["created_at"]),
    }


def require_user_from_auth(authorization: str | None) -> dict[str, Any]:
    token = parse_bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="missing bearer token")

    user = get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="invalid token")
    return user


def create_session_token(user_id: int) -> str:
    token = secrets.token_urlsafe(40)
    with get_db() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user_id, now_iso()),
        )
    return token


def generate_unique_username(seed: str) -> str:
    base = normalize_username(seed)
    with get_db() as conn:
        rows = conn.execute(
            "SELECT username FROM users WHERE username = ? OR username LIKE ?",
            (base, f"{base}-%"),
        ).fetchall()
    existing = {str(row["username"]) for row in rows}
    if base not in existing:
        return base
    for _ in range(10_000):
        candidate = f"{base}-{secrets.randbelow(10_000):04d}"
        if candidate not in existing:
            return candidate
    return f"{base}-{secrets.token_hex(3)}"


def create_user(email: str, name: str, password: str) -> int:
    username = generate_unique_username(email.split("@", 1)[0])
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (username, normalize_email(email), normalize_name(name), hash_password(password), now_iso()),
        )
        return int(cur.lastrowid)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, username, email, name, created_at FROM users WHERE email = ?",
            (normalize_email(email),),
        ).fetchone()
    if not row:
        return None
    return {
        "id": int(row["id"]),
        "username": str(row["username"]),
        "name": str(row["name"] or row["username"]),
        "email": str(row["email"] or ""),
        "created_at": str(row["created_at"]),
    }


def get_or_create_oauth_user(email: str, name: str) -> int:
    normalized_email = normalize_email(email)
    existing = get_user_by_email(normalized_email)
    if existing:
        if name and normalize_name(name) != normalize_name(existing["name"]):
            update_user_name(existing["id"], name)
        return int(existing["id"])

    username_seed = normalized_email.split("@", 1)[0] if "@" in normalized_email else (name or "user")
    username = generate_unique_username(username_seed)
    random_password = secrets.token_urlsafe(24)
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                username,
                normalized_email,
                normalize_name(name or username),
                hash_password(random_password),
                now_iso(),
            ),
        )
        return int(cur.lastrowid)


def authenticate_user(email_or_username: str, password: str) -> int | None:
    identifier = email_or_username.strip().lower()
    with get_db() as conn:
        if "@" in identifier:
            row = conn.execute(
                "SELECT id, password_hash FROM users WHERE email = ?",
                (identifier,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, password_hash FROM users WHERE username = ?",
                (identifier,),
            ).fetchone()

    if not row:
        return None
    if not verify_password(password, str(row["password_hash"])):
        return None
    return int(row["id"])


def update_user_name(user_id: int, name: str) -> None:
    with get_db() as conn:
        conn.execute("UPDATE users SET name = ? WHERE id = ?", (normalize_name(name), user_id))


def enforce_user_rate_limit(user_id: int) -> None:
    now_ts = now_epoch()
    with get_db() as conn:
        row = conn.execute(
            "SELECT last_request_at FROM user_rate_limits WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        if row:
            last_ts = float(row["last_request_at"])
            elapsed = now_ts - last_ts
            if elapsed < rate_limit_seconds:
                wait_for = max(1, int(rate_limit_seconds - elapsed + 0.999))
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many requests. Please wait {wait_for} seconds and try again.",
                )
            conn.execute(
                "UPDATE user_rate_limits SET last_request_at = ? WHERE user_id = ?",
                (now_ts, user_id),
            )
            return

        conn.execute(
            "INSERT INTO user_rate_limits (user_id, last_request_at) VALUES (?, ?)",
            (user_id, now_ts),
        )


def get_cached_response(user_id: int, user_message: str) -> str | None:
    prompt = normalize_prompt(user_message)
    if not prompt:
        return None

    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cutoff = now_epoch() - cache_ttl_seconds
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT response_text
            FROM response_cache
            WHERE user_id = ? AND prompt_hash = ? AND updated_at >= ?
            """,
            (user_id, prompt_hash, cutoff),
        ).fetchone()

    if not row:
        return None
    return str(row["response_text"])


def upsert_cached_response(user_id: int, user_message: str, response_text: str) -> None:
    prompt = normalize_prompt(user_message)
    if not prompt or not response_text or response_text == EMPTY_REPLY:
        return

    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    ts = now_epoch()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO response_cache (user_id, prompt_hash, response_text, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, prompt_hash)
            DO UPDATE SET
                response_text = excluded.response_text,
                updated_at = excluded.updated_at
            """,
            (user_id, prompt_hash, response_text, ts),
        )


def conversation_exists_for_user(conversation_id: str, user_id: int) -> bool:
    with get_db() as conn:
        row = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    return row is not None


def create_conversation(user_id: int, title_source: str = "New Chat") -> str:
    conversation_id = str(uuid.uuid4())
    ts = now_iso()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, user_id, normalize_title(title_source), ts, ts),
        )
    return conversation_id


def touch_conversation(conversation_id: str) -> None:
    with get_db() as conn:
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now_iso(), conversation_id),
        )


def maybe_set_title_from_first_user_message(conversation_id: str, text: str) -> None:
    with get_db() as conn:
        count_row = conn.execute(
            "SELECT COUNT(*) AS c FROM messages WHERE conversation_id = ? AND role = 'user'",
            (conversation_id,),
        ).fetchone()
        count = int(count_row["c"]) if count_row else 0

        if count == 0:
            conn.execute(
                "UPDATE conversations SET title = ? WHERE id = ?",
                (normalize_title(text), conversation_id),
            )


def rename_conversation_for_user(conversation_id: str, user_id: int, title: str) -> bool:
    with get_db() as conn:
        changed = conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (normalize_title(title), now_iso(), conversation_id, user_id),
        ).rowcount
    return bool(changed)


def add_message(conversation_id: str, role: str, content: str) -> None:
    with get_db() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, now_iso()),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now_iso(), conversation_id),
        )


def get_conversation_messages(conversation_id: str, user_id: int) -> list[dict[str, str]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT m.role, m.content, m.created_at
            FROM messages m
            JOIN conversations c ON c.id = m.conversation_id
            WHERE m.conversation_id = ? AND c.user_id = ?
            ORDER BY m.id ASC
            """,
            (conversation_id, user_id),
        ).fetchall()

    return [
        {
            "role": str(row["role"]),
            "content": str(row["content"]),
            "created_at": str(row["created_at"]),
        }
        for row in rows
    ]


def list_conversations(user_id: int, limit: int = 100) -> list[dict[str, str]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()

    return [
        {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
        for row in rows
    ]


def to_model_contents(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for msg in messages[-max_history_messages:]:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    return contents


def extract_text(response: Any) -> str:
    chunks: list[str] = []
    candidates = getattr(response, "candidates", None) or []

    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue

        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                chunks.append(text)

    return "".join(chunks).strip()


def friendly_model_error(exc: Exception) -> str:
    raw = str(exc)
    if "UNAVAILABLE" in raw or "503" in raw:
        return "Model is busy right now (high demand). Please retry in 20-60 seconds."

    if "RESOURCE_EXHAUSTED" not in raw and "429" not in raw:
        return raw

    wait_seconds: str | None = None
    retry_match = re.search(r"retry in ([0-9]+(?:\\.[0-9]+)?)s", raw, flags=re.IGNORECASE)
    if retry_match:
        wait_seconds = str(int(float(retry_match.group(1))))
    else:
        delay_match = re.search(r"'retryDelay':\\s*'([0-9]+)s'", raw)
        if delay_match:
            wait_seconds = delay_match.group(1)

    wait_part = f" Please retry after about {wait_seconds} seconds." if wait_seconds else ""
    return (
        "Rate limit reached for your Gemini quota."
        f"{wait_part} You can wait, switch to another Gemini model, or upgrade your quota."
    )


def require_admin_token(x_admin_token: str | None) -> None:
    if not admin_token:
        raise HTTPException(status_code=403, detail="admin access is disabled")
    if not x_admin_token or x_admin_token != admin_token:
        raise HTTPException(status_code=403, detail="invalid admin token")


def generate_with_fallback(contents: list[dict[str, Any]]) -> Any:
    try:
        return client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
    except Exception as primary_exc:
        if "UNAVAILABLE" in str(primary_exc) or "503" in str(primary_exc):
            time.sleep(1.2)
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception:
                pass
        if fallback_model_name and ("RESOURCE_EXHAUSTED" in str(primary_exc) or "429" in str(primary_exc)):
            return client.models.generate_content(
                model=fallback_model_name,
                contents=contents,
                config=config,
            )
        if fallback_model_name and ("UNAVAILABLE" in str(primary_exc) or "503" in str(primary_exc)):
            return client.models.generate_content(
                model=fallback_model_name,
                contents=contents,
                config=config,
            )
        raise


def stream_with_fallback(contents: list[dict[str, Any]]) -> Any:
    try:
        return client.models.generate_content_stream(
            model=model_name,
            contents=contents,
            config=config,
        )
    except Exception as primary_exc:
        if "UNAVAILABLE" in str(primary_exc) or "503" in str(primary_exc):
            time.sleep(1.2)
            try:
                return client.models.generate_content_stream(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception:
                pass
        if fallback_model_name and ("RESOURCE_EXHAUSTED" in str(primary_exc) or "429" in str(primary_exc)):
            return client.models.generate_content_stream(
                model=fallback_model_name,
                contents=contents,
                config=config,
            )
        if fallback_model_name and ("UNAVAILABLE" in str(primary_exc) or "503" in str(primary_exc)):
            return client.models.generate_content_stream(
                model=fallback_model_name,
                contents=contents,
                config=config,
            )
        raise


def b64url_encode(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("utf-8").rstrip("=")


def b64url_decode(text: str) -> str:
    padded = text + "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8")


def create_oauth_state(provider: str, next_path: str) -> str:
    payload = f"{provider}|{int(time.time())}|{next_path}|{secrets.token_urlsafe(8)}"
    sig = hmac.new(oauth_state_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return b64url_encode(f"{payload}|{sig}")


def verify_oauth_state(provider: str, state: str, max_age_seconds: int = 600) -> str:
    try:
        raw = b64url_decode(state)
        parts = raw.split("|")
        if len(parts) != 5:
            raise ValueError("invalid state format")
        state_provider, ts_str, next_path, _nonce, sig = parts
        payload = "|".join(parts[:-1])
        expected_sig = hmac.new(
            oauth_state_secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise ValueError("invalid state signature")
        if state_provider != provider:
            raise ValueError("invalid state provider")
        ts = int(ts_str)
        if int(time.time()) - ts > max_age_seconds:
            raise ValueError("expired state")
        return next_path if next_path.startswith("/") else "/ui"
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid oauth state") from exc


def oauth_provider_config(provider: str) -> dict[str, str]:
    if provider == "google":
        return {
            "client_id": google_client_id,
            "client_secret": google_client_secret,
            "auth_url": "https://accounts.google.com/o/oauth2/v2/auth",
            "token_url": "https://oauth2.googleapis.com/token",
            "userinfo_url": "https://openidconnect.googleapis.com/v1/userinfo",
            "scope": "openid email profile",
        }
    if provider == "github":
        return {
            "client_id": github_client_id,
            "client_secret": github_client_secret,
            "auth_url": "https://github.com/login/oauth/authorize",
            "token_url": "https://github.com/login/oauth/access_token",
            "userinfo_url": "https://api.github.com/user",
            "scope": "read:user user:email",
        }
    if provider == "linkedin":
        return {
            "client_id": linkedin_client_id,
            "client_secret": linkedin_client_secret,
            "auth_url": "https://www.linkedin.com/oauth/v2/authorization",
            "token_url": "https://www.linkedin.com/oauth/v2/accessToken",
            "userinfo_url": "https://api.linkedin.com/v2/userinfo",
            "scope": "openid profile email",
        }
    raise HTTPException(status_code=404, detail="unsupported oauth provider")


def http_post_form(url: str, data: dict[str, str], headers: dict[str, str] | None = None) -> dict[str, Any]:
    body = parse.urlencode(data).encode("utf-8")
    req_headers = {"Content-Type": "application/x-www-form-urlencoded"}
    if headers:
        req_headers.update(headers)
    req = request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise HTTPException(status_code=502, detail=f"oauth token exchange failed: {detail[:200]}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="oauth token exchange failed") from exc


def http_get_json(url: str, headers: dict[str, str] | None = None) -> Any:
    req = request.Request(url, headers=headers or {}, method="GET")
    try:
        with request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise HTTPException(status_code=502, detail=f"oauth userinfo failed: {detail[:200]}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="oauth userinfo failed") from exc


def exchange_code_for_user(provider: str, code: str, redirect_uri: str) -> tuple[str, str]:
    cfg = oauth_provider_config(provider)
    if not cfg["client_id"] or not cfg["client_secret"]:
        raise HTTPException(status_code=400, detail=f"{provider} oauth is not configured")

    token_data = {
        "client_id": cfg["client_id"],
        "client_secret": cfg["client_secret"],
        "code": code,
        "redirect_uri": redirect_uri,
    }
    if provider in {"google", "linkedin"}:
        token_data["grant_type"] = "authorization_code"

    token_headers: dict[str, str] = {}
    if provider == "github":
        token_headers["Accept"] = "application/json"

    token_json = http_post_form(cfg["token_url"], token_data, token_headers)
    access_token = str(token_json.get("access_token") or "").strip()
    if not access_token:
        raise HTTPException(status_code=502, detail=f"{provider} oauth did not return access token")

    headers = {"Authorization": f"Bearer {access_token}"}
    if provider == "github":
        headers["Accept"] = "application/vnd.github+json"
        headers["User-Agent"] = "study-chatbot-oauth"

    user_json = http_get_json(cfg["userinfo_url"], headers=headers)

    if provider == "google":
        email = str(user_json.get("email") or "").strip().lower()
        name = str(user_json.get("name") or email.split("@", 1)[0]).strip()
        if not email:
            raise HTTPException(status_code=502, detail="google oauth did not provide email")
        return email, name

    if provider == "github":
        email = str(user_json.get("email") or "").strip().lower()
        name = str(user_json.get("name") or user_json.get("login") or "GitHub User").strip()
        if not email:
            emails = http_get_json("https://api.github.com/user/emails", headers=headers)
            if isinstance(emails, list):
                primary = next((e for e in emails if e.get("primary") and e.get("verified")), None)
                any_verified = next((e for e in emails if e.get("verified")), None)
                candidate = primary or any_verified
                if candidate:
                    email = str(candidate.get("email") or "").strip().lower()
        if not email:
            raise HTTPException(
                status_code=400,
                detail="github account email is private or unavailable. Make email visible or verified.",
            )
        return email, name

    if provider == "linkedin":
        email = str(user_json.get("email") or "").strip().lower()
        name = str(user_json.get("name") or user_json.get("given_name") or "LinkedIn User").strip()
        if not email:
            raise HTTPException(status_code=400, detail="linkedin oauth did not provide email")
        return email, name

    raise HTTPException(status_code=404, detail="unsupported oauth provider")


def oauth_success_html(token: str, next_path: str) -> HTMLResponse:
    safe_next = next_path if next_path.startswith("/") else "/ui"
    html = f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Logging in...</title></head>
<body>
<script>
  localStorage.setItem('auth_token', {json.dumps(token)});
  localStorage.removeItem('current_user');
  localStorage.removeItem('conversation_id');
  window.location.replace({json.dumps(safe_next)});
</script>
<p>Login successful. Redirecting...</p>
</body>
</html>
"""
    return HTMLResponse(content=html, status_code=200)


init_db()


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "message": "Realtime chatbot backend is running.",
        "model": model_name,
        "fallback_model": fallback_model_name or "",
        "db_path": str(db_path),
        "rate_limit_seconds": str(rate_limit_seconds),
        "max_history_messages": str(max_history_messages),
        "max_output_tokens": str(max_output_tokens),
        "cache_ttl_seconds": str(cache_ttl_seconds),
        "upload_max_bytes": str(upload_max_bytes),
        "admin_enabled": "true" if admin_token else "false",
    }


@app.get("/")
@app.get("/ui")
async def ui() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/admin")
async def admin_ui() -> FileResponse:
    return FileResponse(STATIC_ADMIN)


@app.post("/auth/register")
async def register(req: RegisterRequest) -> dict[str, str]:
    email = normalize_email(req.email)
    name = normalize_name(req.name)
    if not is_valid_email(email):
        raise HTTPException(status_code=400, detail="invalid email format")

    try:
        user_id = create_user(email, name, req.password)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="email already exists") from exc

    token = create_session_token(user_id)
    return {"token": token, "email": email, "name": name}


@app.post("/auth/login")
async def login(req: LoginRequest) -> dict[str, str]:
    email = normalize_email(req.email)
    user_id = authenticate_user(email, req.password)
    if user_id is None:
        raise HTTPException(status_code=401, detail="invalid email or password")

    token = create_session_token(user_id)
    user = get_user_by_token(token)
    return {
        "token": token,
        "email": user["email"] if user else email,
        "name": user["name"] if user else email.split("@", 1)[0],
    }


@app.post("/auth/logout")
async def logout(authorization: str | None = Header(default=None)) -> dict[str, str]:
    token = parse_bearer_token(authorization)
    if token:
        with get_db() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
    return {"status": "ok"}


@app.get("/auth/oauth/{provider}/start")
async def oauth_start(provider: str, next: str = "/ui") -> RedirectResponse:
    cfg = oauth_provider_config(provider)
    if not cfg["client_id"] or not cfg["client_secret"]:
        raise HTTPException(status_code=400, detail=f"{provider} oauth is not configured")

    redirect_uri = f"{app_base_url}/auth/oauth/{provider}/callback"
    state = create_oauth_state(provider, next)
    query = {
        "client_id": cfg["client_id"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": cfg["scope"],
        "state": state,
    }
    return RedirectResponse(url=f"{cfg['auth_url']}?{parse.urlencode(query)}", status_code=302)


@app.get("/auth/oauth/{provider}/callback")
async def oauth_callback(
    provider: str,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> HTMLResponse:
    if error:
        raise HTTPException(status_code=400, detail=f"{provider} oauth failed: {error}")
    if not code or not state:
        raise HTTPException(status_code=400, detail="missing oauth code/state")

    next_path = verify_oauth_state(provider, state)
    redirect_uri = f"{app_base_url}/auth/oauth/{provider}/callback"
    email, name = exchange_code_for_user(provider, code, redirect_uri)
    user_id = get_or_create_oauth_user(email=email, name=name)
    token = create_session_token(user_id)
    return oauth_success_html(token, next_path)


@app.get("/auth/me")
async def me(authorization: str | None = Header(default=None)) -> dict[str, str | int]:
    user = require_user_from_auth(authorization)
    return {
        "id": user["id"],
        "username": user["username"],
        "name": user["name"],
        "email": user["email"],
        "created_at": user["created_at"],
    }


@app.patch("/auth/profile")
async def update_profile(
    req: UpdateProfileRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, str]:
    user = require_user_from_auth(authorization)
    update_user_name(user["id"], req.name)
    return {"status": "ok", "name": normalize_name(req.name)}


@app.get("/admin/stats")
async def admin_stats(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
    require_admin_token(x_admin_token)
    with get_db() as conn:
        users = int(conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"])
        conversations = int(conn.execute("SELECT COUNT(*) AS c FROM conversations").fetchone()["c"])
        messages = int(conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"])
        cached = int(conn.execute("SELECT COUNT(*) AS c FROM response_cache").fetchone()["c"])
        top_users_rows = conn.execute(
            """
            SELECT u.username, COUNT(m.id) AS message_count
            FROM users u
            LEFT JOIN conversations c ON c.user_id = u.id
            LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY u.id
            ORDER BY message_count DESC, u.username ASC
            LIMIT 5
            """
        ).fetchall()

    top_users = [
        {"username": str(row["username"]), "message_count": int(row["message_count"] or 0)}
        for row in top_users_rows
    ]
    return {
        "users": users,
        "conversations": conversations,
        "messages": messages,
        "cached_responses": cached,
        "top_users": top_users,
    }


@app.get("/conversations")
async def conversations(authorization: str | None = Header(default=None)) -> list[dict[str, str]]:
    user = require_user_from_auth(authorization)
    return list_conversations(user["id"])


@app.post("/conversations")
async def create_conversation_endpoint(authorization: str | None = Header(default=None)) -> dict[str, str]:
    user = require_user_from_auth(authorization)
    conversation_id = create_conversation(user["id"])
    return {"conversation_id": conversation_id}


@app.patch("/conversations/{conversation_id}")
async def rename_conversation(
    conversation_id: str,
    req: RenameConversationRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, str]:
    user = require_user_from_auth(authorization)
    changed = rename_conversation_for_user(conversation_id, user["id"], req.title)
    if not changed:
        raise HTTPException(status_code=404, detail="conversation not found")
    return {"status": "ok", "conversation_id": conversation_id, "title": normalize_title(req.title)}


@app.get("/conversations/{conversation_id}/messages")
async def conversation_messages(
    conversation_id: str,
    authorization: str | None = Header(default=None),
) -> list[dict[str, str]]:
    user = require_user_from_auth(authorization)
    if not conversation_exists_for_user(conversation_id, user["id"]):
        raise HTTPException(status_code=404, detail="conversation not found")
    return get_conversation_messages(conversation_id, user["id"])


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    authorization: str | None = Header(default=None),
) -> dict[str, str]:
    user = require_user_from_auth(authorization)
    with get_db() as conn:
        deleted = conn.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user["id"]),
        ).rowcount

    if not deleted:
        raise HTTPException(status_code=404, detail="conversation not found")
    return {"status": "deleted", "conversation_id": conversation_id}


@app.post("/chat")
async def chat(req: ChatRequest, authorization: str | None = Header(default=None)) -> dict[str, str]:
    user = require_user_from_auth(authorization)
    user_message = req.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="message is required")
    enforce_user_rate_limit(user["id"])

    if req.conversation_id and conversation_exists_for_user(req.conversation_id, user["id"]):
        conversation_id = req.conversation_id
    else:
        conversation_id = create_conversation(user["id"], user_message)

    maybe_set_title_from_first_user_message(conversation_id, user_message)
    add_message(conversation_id, "user", user_message)

    cached_reply = get_cached_response(user["id"], user_message)
    if cached_reply:
        add_message(conversation_id, "assistant", cached_reply)
        touch_conversation(conversation_id)
        return {"response": cached_reply, "conversation_id": conversation_id}

    history = to_model_contents(get_conversation_messages(conversation_id, user["id"]))

    try:
        response = generate_with_fallback(history)
        reply = extract_text(response) or EMPTY_REPLY
    except Exception as exc:
        msg = friendly_model_error(exc)
        status = 429 if "Rate limit reached" in msg else 500
        raise HTTPException(status_code=status, detail=msg) from exc

    add_message(conversation_id, "assistant", reply)
    upsert_cached_response(user["id"], user_message, reply)
    touch_conversation(conversation_id)

    return {"response": reply, "conversation_id": conversation_id}


@app.post("/chat/upload")
async def chat_upload(
    file: UploadFile = File(...),
    message: str = Form(default=""),
    conversation_id: str | None = Form(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, str]:
    user = require_user_from_auth(authorization)
    enforce_user_rate_limit(user["id"])

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="uploaded file is empty")
    if len(raw) > upload_max_bytes:
        raise HTTPException(status_code=400, detail=f"file exceeds max size ({upload_max_bytes} bytes)")

    user_message = message.strip() or f"Please analyze this file: {file.filename}"

    if conversation_id and conversation_exists_for_user(conversation_id, user["id"]):
        active_conversation_id = conversation_id
    else:
        active_conversation_id = create_conversation(user["id"], user_message)

    maybe_set_title_from_first_user_message(active_conversation_id, user_message)
    add_message(active_conversation_id, "user", f"{user_message}\n[Uploaded: {file.filename}]")

    history = to_model_contents(get_conversation_messages(active_conversation_id, user["id"]))
    mime = file.content_type or "application/octet-stream"

    if mime.startswith("text/"):
        file_text = raw.decode("utf-8", errors="ignore")
        prompt = f"{user_message}\n\nFile ({file.filename}) content:\n{file_text[:12000]}"
        history.append({"role": "user", "parts": [{"text": prompt}]})
    else:
        history.append(
            {
                "role": "user",
                "parts": [
                    {"text": user_message},
                    {"inline_data": {"mime_type": mime, "data": base64.b64encode(raw).decode("ascii")}},
                ],
            }
        )

    try:
        response = generate_with_fallback(history)
        reply = extract_text(response) or EMPTY_REPLY
    except Exception as exc:
        msg = friendly_model_error(exc)
        status = 429 if "Rate limit reached" in msg else 500
        raise HTTPException(status_code=status, detail=msg) from exc

    add_message(active_conversation_id, "assistant", reply)
    touch_conversation(active_conversation_id)
    return {"response": reply, "conversation_id": active_conversation_id}


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    token = websocket.query_params.get("token")
    if not token:
        await websocket.close(code=4401)
        return

    user = get_user_by_token(token)
    if not user:
        await websocket.close(code=4401)
        return

    await websocket.accept()

    try:
        while True:
            payload = await websocket.receive_json()
            user_message = str(payload.get("message", "")).strip()
            requested_id = str(payload.get("conversation_id", "")).strip() or None

            if not user_message:
                await websocket.send_json({"type": "error", "message": "message is required"})
                continue
            try:
                enforce_user_rate_limit(user["id"])
            except HTTPException as exc:
                await websocket.send_json({"type": "error", "message": str(exc.detail)})
                continue

            if requested_id and conversation_exists_for_user(requested_id, user["id"]):
                conversation_id = requested_id
            else:
                conversation_id = create_conversation(user["id"], user_message)

            await websocket.send_json({"type": "session", "conversation_id": conversation_id})

            maybe_set_title_from_first_user_message(conversation_id, user_message)
            add_message(conversation_id, "user", user_message)

            cached_reply = get_cached_response(user["id"], user_message)
            if cached_reply:
                await websocket.send_json({"type": "start"})
                await websocket.send_json({"type": "token", "content": cached_reply})
                add_message(conversation_id, "assistant", cached_reply)
                touch_conversation(conversation_id)
                await websocket.send_json({"type": "done", "content": cached_reply})
                continue

            history = to_model_contents(get_conversation_messages(conversation_id, user["id"]))
            await websocket.send_json({"type": "start"})

            assistant_chunks: list[str] = []
            try:
                stream = stream_with_fallback(history)
                for chunk in stream:
                    text = extract_text(chunk)
                    if text:
                        assistant_chunks.append(text)
                        await websocket.send_json({"type": "token", "content": text})
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": friendly_model_error(exc)})
                continue

            assistant_reply = "".join(assistant_chunks).strip() or EMPTY_REPLY
            add_message(conversation_id, "assistant", assistant_reply)
            upsert_cached_response(user["id"], user_message, assistant_reply)
            touch_conversation(conversation_id)
            await websocket.send_json({"type": "done", "content": assistant_reply})

    except WebSocketDisconnect:
        return
