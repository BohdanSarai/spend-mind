# SpendMind

SpendMind is a Telegram assistant for recording and analyzing personal expenses. Send a purchase description or a receipt photo, review the extracted items, and ask questions about your spending.

## Problem and Solution

Manually entering receipts takes time, and reading a receipt correctly does not guarantee that its totals reconcile. SpendMind turns text and images into editable expense drafts, validates the amounts and line items, and asks for clarification when it cannot interpret the purchase reliably. Confirmed expenses become the source for spending reports.

## Demo

- **Telegram bot**: [SpendMindAssistantBot](https://t.me/SpendMindAssistantBot). Send `/start` to begin.
- **Text expense recognition** — Send a purchase description as ordinary text and review the extracted draft.

  ![Text expense recognition](docs/screenshots/text-expense.png)

- **AI-assisted expense editing** — Clarify a pending draft with AI and review the updated version.

  ![AI-assisted expense editing](docs/screenshots/expense-edit.png)

- **Receipt recognition** — Upload a receipt photo and review the recognized items and totals.

  ![Receipt recognition](docs/screenshots/receipt-expense.png)

- **Natural language expense analytics** — Ask a spending question in plain language and receive an answer based on confirmed expenses.

  ![Natural language expense analytics](docs/screenshots/analytics.png)
- **Demo video** · Space for a walkthrough from recording a purchase to querying confirmed spending.

## Implemented Features

| Surface | What you can do |
| --- | --- |
| Telegram | Send `/start` to begin. Describe purchases and ask spending questions in ordinary text. Upload a receipt photo, review and edit pending drafts with AI, confirm them, or delete a pending draft. Cancel an edit with the inline “Cancel editing” button. Use `/clear_expenses` to request deletion of your expenses after confirmation. The bot uses long polling and accepts private chats. |
| Internal API | Create expenses manually, list and filter them, view details, edit pending drafts, delete expenses, and manage personal categories. When deleting a category in use, you can reassign its items or leave them uncategorized. |
| Financial processing | Record expenses in UAH, USD, or EUR. Confirming a USD or EUR expense uses the National Bank of Ukraine’s historical exchange rate for the expense date in Europe/Kyiv. Confirmed expenses are aggregated in UAH. |
| Product catalogue | After confirmation, eligible expense items can be linked to products in a shared catalogue. The service uses exact normalized names and semantic candidates when resolving product identity. |

Telegram users can edit pending drafts with AI, and the bot displays the revised draft for review. Rejecting a pending draft physically deletes it and its items. The `/clear_expenses` command previews the number of expenses and offers a user-bound, one-time confirmation that expires after 120 seconds. Receipt extraction makes one corrective AI attempt after financial validation or total reconciliation fails; the backend saves a draft only after successful validation. ETags prevent stale draft buttons from acting on a newer version. The application is deployed on Railway. The automated suite contains 371 tests, including PostgreSQL integration tests when configured.

## Technology Stack

Python 3.13, FastAPI, Pydantic, async SQLAlchemy, asyncpg, PostgreSQL with pgvector, Alembic, OpenAI SDK, aiogram, httpx, and Pillow. Local development uses uv and Docker Compose. Tests and code checks use pytest, pytest-asyncio, and Ruff.

## Architecture and Data Flow

```mermaid
flowchart LR
    User["Telegram user"] --> Bot["aiogram bot"]
    Bot -->|"Authenticated REST request"| API["FastAPI routers"]
    API --> Services["Application services"]
    Services --> Repositories["SQLAlchemy repositories"]
    Repositories --> Database[("PostgreSQL + pgvector")]
    Services <-->|"Structured outputs, tool messages, embeddings"| OpenAI["OpenAI API"]
    Services -->|"Historical exchange rates"| NBU["National Bank of Ukraine"]
```

**Recording and reviewing an expense.** The backend classifies ordinary text and routes purchase descriptions to extraction. Receipt photos use the image extraction route. If financial validation or reconciliation fails, one corrective request asks the model to re-read the receipt; no draft is stored until backend validation succeeds. Valid results become `pending` expenses. The user can ask AI to edit the draft in response to a correction, then reviews the updated draft and confirms it. A changed draft receives a new ETag, so buttons from an older version cannot confirm or delete it. Confirmation lets the user catch recognition errors before amounts appear in reports. The backend validates item totals, reconciles applicable discounts, and stores the exchange rate and UAH amount on confirmation. Eligible catalogue links are processed after the confirmation transaction commits.

**Answering a spending question.** The model requests an allowed analytics tool. The backend validates its arguments, queries the current user's confirmed expenses, and renders the financial figures from database results. PostgreSQL performs the aggregation, with date filtering and grouping based on Europe/Kyiv.

**Ownership and idempotency.** The bot derives identity from Telegram's `from_user.id` and sends it with the internal token. The backend authenticates the request, resolves the account, and scopes queries and writes to that account. Registration uses a unique Telegram ID and creates default categories in the same transaction. Confirmation atomically changes `pending` to `confirmed`. Repeating a successful confirmation returns the stored result, including the original exchange rate, without scheduling catalogue work again. ETags protect draft edits and destructive actions against stale buttons. `/clear_expenses` previews the count and requires a one-time confirmation bound to the Telegram user; the confirmation expires after 120 seconds. The backend deletes that user's expenses and their items atomically while preserving the profile, categories, and shared product catalogue.

## AI Integration

- **Structured Outputs** provide typed results for intent classification, expense extraction from text and images, and product catalogue decisions. The backend validates extracted data before writing a draft.
- **Tool Calling** exposes `analyze_expenses` and `list_categories` as read-only operations. The backend supplies trusted user context, validates arguments, and limits tool rounds, calls, result sizes, and execution time. OpenAI has no direct database access. This keeps ownership enforcement and financial calculations under application control.
- **Embeddings and pgvector** support product lookup. The default embedding model is `text-embedding-3-small` with 1,536 dimensions. PostgreSQL ranks candidate products by cosine distance. Similarity selects candidates for review, while identifying details such as brand, fat percentage, and package size guide the identity decision.

## Database Structure

```mermaid
erDiagram
    USERS ||--o{ CATEGORIES : owns
    USERS ||--o{ EXPENSES : records
    USERS ||--o{ MESSAGES : owns
    EXPENSES ||--|{ EXPENSE_ITEMS : contains
    CATEGORIES o|--o{ EXPENSE_ITEMS : categorizes
    PRODUCT_TYPES ||--o{ PRODUCTS : classifies
    PRODUCTS o|--o{ EXPENSE_ITEMS : identifies
```

Expense items keep their original names and can hold a separate cleaned catalogue label. Products and product types use unique normalized names. PostgreSQL stores monetary values as `NUMERIC`, and Alembic manages the schema and pgvector extension. The `messages` table exists in the schema. Dialogue memory is not implemented.

## Local Setup and Launch

Install Python 3.13, uv, and Docker with Docker Compose for local development. The production application is deployed on Railway. Run the following local commands from the repository root.

```bash
cp .env.example .env
cp .env.bot.example .env.bot
uv sync --locked
```

Set a shared `INTERNAL_API_TOKEN` in both files. Set `OPENAI_API_KEY` in `.env` to enable AI features and `TELEGRAM_BOT_TOKEN` in `.env.bot` to run the bot. Keep the Telegram token separate from the internal API token. If port 5432 is in use, set `POSTGRES_PORT` in `.env` before starting PostgreSQL.

```bash
docker compose up -d --wait db
uv run python -m alembic upgrade head
uv run python -m uvicorn spend_mind.main:app --reload
```

The backend exposes liveness at `http://127.0.0.1:8000/health` and Swagger UI at `http://127.0.0.1:8000/docs`. To try an internal expense or category endpoint, register a user and send the internal bearer token and that user's `X-Telegram-User-Id`.

In a second terminal at the repository root, run the bot and send `/start` in a private chat.

```bash
uv run python -m spend_mind.bot
```

## Testing

The suite mocks external APIs and makes no paid OpenAI, Telegram, or NBU requests. It contains 371 automated tests. PostgreSQL integration tests are skipped when their database port variables are unset.

```bash
uv run python -m pytest -p no:cacheprovider
uv run ruff check .
uv run ruff format --check .
```

### Full Suite with PostgreSQL

Run this block from the repository root in Bash. It uses a disposable PostgreSQL container on loopback port 60304, creates the three fixture databases and roles, and applies the migrations. The container uses local trust authentication because the test fixtures connect without passwords. The temporary working directory keeps the app's local `.env` out of the migration and test runs.

```bash
(
  set -e
  repo_root="$(pwd)"
  test_container="spend-mind-pytest-$$"
  test_port=60304
  test_workdir="$(mktemp -d)"

  docker run --rm -d --name "$test_container" \
    -p "127.0.0.1:${test_port}:5432" \
    -e POSTGRES_USER=test_admin -e POSTGRES_DB=expense_check \
    -e POSTGRES_HOST_AUTH_METHOD=trust pgvector/pgvector:0.8.7-pg17-trixie
  trap 'cd "$repo_root"; docker stop "$test_container" >/dev/null; rmdir "$test_workdir"' EXIT

  for attempt in {1..30}; do
    if docker exec "$test_container" pg_isready -h 127.0.0.1 -U test_admin >/dev/null; then
      break
    fi
    sleep 1
  done
  docker exec "$test_container" pg_isready -h 127.0.0.1 -U test_admin

  cd "$test_workdir"
  (
    export POSTGRES_HOST=127.0.0.1 POSTGRES_PORT="$test_port"
    export POSTGRES_USER=test_admin POSTGRES_PASSWORD=unused POSTGRES_DB=expense_check
    uv run --locked --project "$repo_root" python -m alembic -c "$repo_root/alembic.ini" upgrade head
    uv run --locked --project "$repo_root" python -m alembic -c "$repo_root/alembic.ini" check
  )

  docker exec "$test_container" psql -U test_admin -d postgres -v ON_ERROR_STOP=1 \
    -c 'CREATE ROLE expense_check LOGIN' \
    -c 'CREATE ROLE category_check LOGIN' \
    -c 'CREATE ROLE registration_check LOGIN' \
    -c 'CREATE DATABASE category_check TEMPLATE expense_check' \
    -c 'CREATE DATABASE registration_check TEMPLATE expense_check'

  for db in expense_check category_check registration_check; do
    docker exec "$test_container" psql -U test_admin -d "$db" -v ON_ERROR_STOP=1 \
      -c "GRANT ALL ON ALL TABLES IN SCHEMA public TO $db" \
      -c "GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO $db"
  done

  export SPEND_MIND_EXPENSE_TEST_PORT="$test_port"
  export SPEND_MIND_CATEGORY_TEST_PORT="$test_port"
  export SPEND_MIND_REGISTRATION_TEST_PORT="$test_port"
  uv run --locked --project "$repo_root" python -m pytest -p no:cacheprovider \
    -c "$repo_root/pyproject.toml" "$repo_root/tests"
)
```

## Security and Known Limitations

- The internal token is a service credential. Keep backend endpoints private and store credentials in the two local environment files.
- JPEG, PNG, and WebP uploads are validated by file content and limited to 10 MiB and 25 million pixels. Original images are processed in memory. Responses API calls use `store=False`.
- Receipt extraction depends on model interpretation. The backend performs strict financial validation and makes at most one corrective AI attempt; some unclear receipts still require the user to provide clarification.
- Telegram's `/clear_expenses` confirmation is held in process memory and expires after 120 seconds. A bot restart invalidates outstanding confirmation buttons, which must be requested again.
- Catalogue writes use cleaned item labels and backend privacy checks. Those checks are heuristic, so only suitable labels are eligible for sharing.
- Catalogue linking uses in-process background tasks. An interrupted process can leave items unlinked. Unique normalized names protect against exact duplicates. Concurrent requests with different normalized names can still create semantic duplicates.
- Product retrieval uses exact vector search without an approximate vector index, so search cost grows with the catalogue.

## AI-Assisted Development

OpenAI Codex assisted with implementation, automated testing, and bug fixes. The developer controlled the scope, approved architectural changes, and reviewed the resulting changes and verification results.
