import ast
import tempfile
import unittest
from pathlib import Path
from unittest import mock

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_save_uploaded_pdf():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "save_uploaded_pdf"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    namespace = {"Path": Path}
    exec(compile(mod, str(APP_PATH), "exec"), namespace)
    return namespace["save_uploaded_pdf"]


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

            for bad_name in ("", ".", "..", "/", "\\"):
                bad = mock.Mock()
                bad.name = bad_name
                bad.getvalue.return_value = b"x"
                with self.assertRaises(ValueError):
                    save_uploaded_pdf(bad, tmp)


if __name__ == "__main__":
    unittest.main()
