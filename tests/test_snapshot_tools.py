import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.application.snapshot_tools import make_snapshot_registry
from forgemesh.application.tools import ToolOutputLimitError
from forgemesh.inference.contracts import ToolCall
from forgemesh.repository import SnapshotError, export_snapshot, inspect_repository


class TestSnapshotTools(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())) / "source"
        create_fixture(self.repo)
        (self.repo / "src/stats.py").write_text(
            "def total(values):\n    return sum(values)\nsubtotal = 0\n", encoding="utf-8"
        )
        (self.repo / ".env").write_text("FIXTURE_VALUE=total\n", encoding="utf-8")
        (self.repo / "binary.txt").write_bytes(b"total\0example")
        fixture_git(self.repo, "add", "-f", "--", "src/stats.py", ".env", "binary.txt")
        fixture_git(self.repo, "commit", "-qm", "Add snapshot search fixtures")
        self.commit = inspect_repository(self.repo).head
        self.snapshot = self.enterContext(export_snapshot(
            self.repo, self.commit, allowed_paths={"src/stats.py", "README.md"}
        ))
        self.tools = make_snapshot_registry(self.snapshot)

    def dispatch(self, name, args):
        call = ToolCall(type="tool_call", call_id="fixture-1", tool=name, args=args)
        return json.loads(self.tools.dispatch(call.model_dump_json()).result)

    def test_list_read_and_search_return_manifest_provenance(self):
        listing = self.dispatch("list_files", {"limit": 2})
        self.assertEqual(listing["commit"], self.commit)
        self.assertEqual([file["path"] for file in listing["files"]], ["README.md", "src/stats.py"])
        read = self.dispatch("read_file", {"path": "src/stats.py", "start_line": 2, "line_count": 9})
        self.assertEqual((read["start_line"], read["end_line"]), (2, 3))
        self.assertEqual(read["text"], "    return sum(values)\nsubtotal = 0")
        self.assertEqual(read["sha256"], listing["files"][1]["sha256"])
        self.assertEqual(read["commit"], self.commit)

        identifiers = self.dispatch("search_code", {"query": "total", "mode": "identifier", "limit": 10})
        literal = self.dispatch("search_code", {"query": "total", "limit": 10})
        self.assertEqual([item["start_line"] for item in identifiers], [1])
        self.assertEqual([item["start_line"] for item in literal], [1, 3])
        self.assertEqual(identifiers[0]["sha256"], read["sha256"])
        self.assertEqual(identifiers[0]["start_line"], identifiers[0]["end_line"])
        self.assertEqual(len(self.dispatch("list_files", {"limit": 1})["files"]), 1)
        self.assertEqual(len(self.dispatch("search_code", {"query": "total", "limit": 1})), 1)

    def test_traversal_and_excluded_files_are_inaccessible(self):
        # Even materializing an extra file in the workspace does not add it to the manifest.
        (self.snapshot.root / "binary.txt").write_bytes(b"total\0example")
        for path in ("../src/stats.py", ".env", "binary.txt"):
            with self.subTest(path=path), self.assertRaises(SnapshotError):
                self.dispatch("read_file", {"path": path, "start_line": 1, "line_count": 1})
        self.assertTrue(all(
            match["path"] == "src/stats.py" for match in self.dispatch("search_code", {"query": "total", "limit": 10})
        ))

    def test_changed_bytes_and_symlinked_components_are_rejected(self):
        target = self.snapshot.root / "src/stats.py"
        target.write_bytes(target.read_bytes().replace(b"total", b"other"))
        with self.assertRaisesRegex(SnapshotError, "matches its manifest"):
            self.snapshot.read_text("src/stats.py")

        target.unlink()
        target.symlink_to(self.repo / "src/stats.py")
        with self.assertRaisesRegex(SnapshotError, "regular file"):
            self.snapshot.read_text("src/stats.py")

        target.unlink()
        target.parent.rmdir()
        target.parent.symlink_to(self.repo / "src", target_is_directory=True)
        with self.assertRaisesRegex(SnapshotError, "regular file"):
            self.snapshot.read_text("src/stats.py")

    def test_long_search_excerpt_is_rejected_by_the_output_cap(self):
        path = self.repo / "src/stats.py"
        path.write_text("total = " + "x" * 4096, encoding="utf-8")
        fixture_git(self.repo, "commit", "-qam", "Add long line")
        with export_snapshot(self.repo, inspect_repository(self.repo).head, allowed_paths={"src/stats.py"}) as snapshot:
            tools = make_snapshot_registry(snapshot)
            call = ToolCall(type="tool_call", call_id="fixture-1", tool="search_code", args={"query": "total", "limit": 1})
            with self.assertRaises(ToolOutputLimitError):
                tools.dispatch(call.model_dump_json())
