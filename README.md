# Realtime Chatbot (FastAPI + Gemini + SQLite + Auth)

## 1) Local run

1. Create `.env` in project root:

GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
GEMINI_FALLBACK_MODEL=gemini-1.5-flash
RATE_LIMIT_SECONDS=3
MAX_HISTORY_MESSAGES=12
MAX_OUTPUT_TOKENS=300
CACHE_TTL_SECONDS=86400
UPLOAD_MAX_BYTES=5242880
ADMIN_TOKEN=your_admin_secret_token
APP_BASE_URL=http://127.0.0.1:8000
OAUTH_STATE_SECRET=your_random_long_secret
GOOGLE_CLIENT_ID=your_google_client_id
GOOGLE_CLIENT_SECRET=your_google_client_secret
GITHUB_CLIENT_ID=your_github_client_id
GITHUB_CLIENT_SECRET=your_github_client_secret
LINKEDIN_CLIENT_ID=your_linkedin_client_id
LINKEDIN_CLIENT_SECRET=your_linkedin_client_secret

2. Install dependencies:

pip install -r requirements.txt

3. Start server:

python -m uvicorn backend:app --reload

4. Open UI:

http://127.0.0.1:8000/ui
http://127.0.0.1:8000/admin

## 2) Features

- Email/password register/login/logout with token auth
- Real-time token streaming over WebSocket
- User-specific conversation history in SQLite (`chat_history.db`)
- Rename and delete conversations from UI
- User profile view/update (`name`)
- Safe fallback when model returns empty output
- Per-user rate limiting to protect quota
- History trimming + max output tokens to reduce usage
- Cached repeated prompts per user to reduce repeated API calls
- File/image upload chat (`/chat/upload`)
- Voice input (speech-to-text) and voice output (browser speech synthesis)
- Admin stats dashboard endpoint and UI panel (token protected)
- Social login buttons in UI (Google/Others) are placeholder until OAuth credentials are configured
- OAuth login support for Google, GitHub, and LinkedIn

## 3) API endpoints

- `GET /` health check
- `GET /ui` web UI
- `GET /admin` admin dashboard page
- `GET /auth/oauth/{provider}/start` start OAuth login (`provider`: `google`, `github`, `linkedin`)
- `GET /auth/oauth/{provider}/callback` OAuth callback handler
- `POST /auth/register` create user with `email`, `name`, `password`
- `POST /auth/login` login with `email`, `password`
- `POST /auth/logout` invalidate current token
- `GET /auth/me` current user details
- `PATCH /auth/profile` update display name
- `GET /conversations` list current user's conversations
- `POST /conversations` create conversation
- `PATCH /conversations/{id}` rename conversation
- `GET /conversations/{id}/messages` conversation messages
- `DELETE /conversations/{id}` delete conversation
- `POST /chat` one-shot reply (Bearer auth required)
- `POST /chat/upload` upload file/image + prompt (Bearer auth required)
- `WS /ws/chat?token=...` streaming chat (auth required)
- `GET /admin/stats` app stats (`X-Admin-Token` required)

## 4) Deploy later

Set env vars on platform:

GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
GEMINI_FALLBACK_MODEL=gemini-1.5-flash
ADMIN_TOKEN=your_admin_secret_token

Start command:

uvicorn backend:app --host 0.0.0.0 --port $PORT
