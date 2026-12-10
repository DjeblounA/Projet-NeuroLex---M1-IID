import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parent
HISTORY_DB_PATH = ROOT / "data" / "chat_history.sqlite3"


class ChatHistoryStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else HISTORY_DB_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    is_error INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def create_conversation(self) -> str:
        conversation_id = uuid.uuid4().hex
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, "Nouvelle conversation", created_at, created_at),
            )
        return conversation_id

    def list_conversations(self) -> list[dict[str, str]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations
                ORDER BY updated_at DESC, created_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def load_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT role, content, sources_json, is_error
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id
                """,
                (conversation_id,),
            ).fetchall()
        return [
            {
                "role": row["role"],
                "content": row["content"],
                "sources": json.loads(row["sources_json"]),
                "error": bool(row["is_error"]),
            }
            for row in rows
        ]

    def save_message(
        self, conversation_id: str, message: dict[str, Any]
    ) -> None:
        role = message.get("role")
        content = message.get("content")
        sources = message.get("sources", [])
        error = message.get("error", False)
        if role not in {"user", "assistant"}:
            raise ValueError("Le rôle du message doit être user ou assistant.")
        if not isinstance(content, str):
            raise ValueError("Le contenu du message doit être du texte.")
        if not isinstance(sources, list):
            raise ValueError("Les sources du message doivent être une liste.")
        if not isinstance(error, bool):
            raise ValueError("L'indicateur d'erreur doit être booléen.")

        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise KeyError(f"Conversation inconnue : {conversation_id}")

            connection.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, sources_json, is_error, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    json.dumps(sources, ensure_ascii=False),
                    int(error),
                    created_at,
                ),
            )
            title = conversation["title"]
            if role == "user" and title == "Nouvelle conversation":
                title = " ".join(content.split())[:56] or title
            connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, created_at, conversation_id),
            )
