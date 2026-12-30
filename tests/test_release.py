import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.chat_manager import ChatManager
from core.config_manager import ConfigManager


class ReleaseTests(unittest.TestCase):
    def test_preserve_unreadable_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text('{"incomplete":')
            for module, cls in [("core.chat_manager.CHAT_FILE_PATH", ChatManager),
                                ("core.config_manager.CONFIG_FILE_PATH", ConfigManager)]:
                with patch(module, str(path)), self.assertRaises(RuntimeError):
                    cls()
                self.assertEqual(path.read_text(), '{"incomplete":')

    def test_atomic_conversation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chats.json"
            with patch("core.chat_manager.CHAT_FILE_PATH", str(path)):
                store = ChatManager()
                cid = store.create_chat()["id"]
                pair = [{"role":"user","content":"Question"}, {"role":"assistant","content":"Answer"}]
                with patch("core.storage.os.replace", side_effect=OSError), self.assertRaises(OSError):
                    store.add_messages(cid, *pair)
                self.assertEqual(store.get_chat(cid)["messages"], [])
                self.assertEqual(json.loads(path.read_text())[cid]["messages"], [])
                self.assertEqual(list(path.parent.iterdir()), [path])
                store.add_messages(cid, *pair)
                self.assertEqual(len(ChatManager().get_chat(cid)["messages"]), 2)
