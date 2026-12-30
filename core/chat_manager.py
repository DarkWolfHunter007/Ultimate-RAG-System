import os
import json
import time
from uuid import uuid4
from core.storage import save_json
from typing import Any, Optional


CHAT_FILE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chat_sessions.json")

class ChatManager:

    def __init__(self):
        self.file_path = os.path.abspath(CHAT_FILE_PATH)
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        self.chats: dict[str, dict[str, Any]] = self._load_chats()

    def _load_chats(self) -> dict[str, dict[str, Any]]:
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    chats = json.load(f)
                if not isinstance(chats, dict) or any(
                    not isinstance(c, dict) or not isinstance(c.get("messages"), list)
                    for c in chats.values()
                ):
                    raise ValueError("Invalid chat history")
                return chats
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Cannot read {self.file_path}. Repair or restore it before starting.") from exc
        return {}

    def _commit(self, chats):
        save_json(self.file_path, chats)
        self.chats = chats

    def list_chats(self) -> list[dict[str, Any]]:
        return sorted(
            (
                {
                    "id": cid,
                    "title": data.get("title", "New Chat"),
                    "created_at": data.get("created_at", 0),
                    "updated_at": data["messages"][-1].get("timestamp", data.get("created_at"))
                                  if data.get("messages") else data.get("created_at"),
                    "message_count": len(data.get("messages", []))
                }
                for cid, data in self.chats.items()
            ),
            key=lambda x: x["updated_at"],
            reverse=True,
        )

    def create_chat(self, title: Optional[str] = None) -> dict[str, Any]:
        chat_id = f"chat_{uuid4().hex}"
        if not title:
            title = f"Chat Session #{len(self.chats) + 1}"

        chat_data = {
            "id": chat_id,
            "title": title,
            "created_at": time.time(),
            "messages": []
        }
        self._commit({**self.chats, chat_id: chat_data})
        return chat_data

    def get_chat(self, chat_id: str) -> Optional[dict[str, Any]]:
        return self.chats.get(chat_id)

    def delete_chat(self, chat_id: str) -> bool:
        if chat_id in self.chats:
            self._commit({k: v for k, v in self.chats.items() if k != chat_id})
            return True
        return False

    def add_messages(self, chat_id: str, *messages: dict[str, Any]) -> dict[str, Any]:
        previous = self.chats[chat_id]
        additions = [dict(m, timestamp=time.time()) for m in messages]
        chat = {**previous, "messages": previous["messages"] + additions}
        if not previous["messages"] and additions and additions[0]["role"] == "user":
            text = additions[0]["content"].strip()
            if text:
                chat["title"] = text[:35] + ("..." if len(text) > 35 else "")
        self._commit({**self.chats, chat_id: chat})
        return chat

    def add_message(self, chat_id: str, message: dict[str, Any]) -> dict[str, Any]:
        return self.add_messages(chat_id, message)

    def clear_all(self) -> None:
        self._commit({})
