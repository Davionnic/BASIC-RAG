import ast
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_func(name, namespace):
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    exec(compile(mod, str(APP_PATH), "exec"), namespace)
    return namespace[name]


def _load_save_uploaded_pdf():
    return _load_func("save_uploaded_pdf", {"Path": Path})


def _load_build_file_key():
    return _load_func("build_file_key", {"Path": Path, "hashlib": hashlib})


class FastRagUploadTests(unittest.TestCase):
    def test_save_uploaded_pdf_strips_traversal_and_rejects_empty_names(self):
        save_uploaded_pdf = _load_save_uploaded_pdf()
        with tempfile.TemporaryDirectory() as tmp:
            fake = mock.Mock(name="../../evil.pdf")
            fake.name = "../../evil.pdf"
            fake.getvalue.return_value = b"%PDF-1.4"
            saved = Path(save_uploaded_pdf(fake, tmp))
            self.assertEqual(saved.parent.resolve(), Path(tmp).resolve())
            self.assertEqual(saved.name, "evil.pdf")
            self.assertEqual(saved.read_bytes(), b"%PDF-1.4")

            fake_win = mock.Mock()
            fake_win.name = r"sub\nested\doc.pdf"
            fake_win.getvalue.return_value = b"data"
            saved_win = Path(save_uploaded_pdf(fake_win, tmp))
            self.assertEqual(saved_win.parent.resolve(), Path(tmp).resolve())
            self.assertEqual(saved_win.name, "doc.pdf")

            for bad_name in (None, "", "   ", ".", "..", "/", "\\"):
                bad = mock.Mock()
                bad.name = bad_name
                bad.getvalue.return_value = b"x"
                with self.assertRaises(ValueError):
                    save_uploaded_pdf(bad, tmp)

    def test_build_file_key_hashes_content_and_sanitizes_name(self):
        build_file_key = _load_build_file_key()
        k1 = build_file_key("s1", "notes.pdf", b"v1")
        k2 = build_file_key("s1", "notes.pdf", b"v2")
        k3 = build_file_key("s1", r"dir\sub\notes.pdf", b"v1")
        k4 = build_file_key("s1", "  notes.pdf  ", b"v1")
        self.assertNotEqual(k1, k2)
        self.assertEqual(k1, k3)
        self.assertEqual(k1, k4)
        self.assertIn("notes.pdf", k1)
        for bad_name in (None, "", "   ", ".", "..", "/", "\\"):
            with self.assertRaises(ValueError):
                build_file_key("s1", bad_name, b"v1")

    def test_chat_handler_strips_blank_and_avoids_orphan_user_messages(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("cleaned = prompt.strip()", src)
        self.assertLess(
            src.index("streaming_response = active_engine.query(cleaned)"),
            src.index('messages.append({"role": "user", "content": cleaned})'),
        )


if __name__ == "__main__":
    unittest.main()
