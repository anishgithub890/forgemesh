import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import fixture_git
from examples.day021_repository_inventory import APPROVED_PATHS, create_inventory_fixture
from forgemesh.repository import MAX_FILE_BYTES, SnapshotError, inspect_repository, inventory_repository


class TestRepositoryInventory(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())) / "source"
        self.previous, self.current = create_inventory_fixture(self.repo)

    def test_inventory_records_deterministic_source_metadata(self):
        report = inventory_repository(self.repo, self.current, allowed_paths=APPROVED_PATHS)
        expected = [("src/stats.py", "python"), ("web/helper.js", "javascript"), ("web/index.ts", "typescript")]

        self.assertEqual(report.schema_version, 1)
        self.assertEqual(report.commit, self.current)
        self.assertEqual([(file.path, file.language) for file in report.files], expected)
        for file in report.files:
            contents = (self.repo / file.path).read_bytes()
            self.assertEqual(file.size_bytes, len(contents))
            self.assertEqual(file.sha256, hashlib.sha256(contents).hexdigest())

        (self.repo / "ignored.py").write_text("# Another ignored state\n", encoding="utf-8")
        repeat = inventory_repository(self.repo, self.current, allowed_paths=sorted(APPROVED_PATHS, reverse=True))
        self.assertEqual(report, repeat)
        self.assertFalse(inspect_repository(self.repo).dirty)

    def test_binary_deleted_ignored_and_blocked_paths_are_excluded(self):
        report = inventory_repository(self.repo, self.current, allowed_paths=APPROVED_PATHS)

        self.assertEqual({file.path: file.reason for file in report.excluded}, {
            ".env.fixture.py": "blocked_path",
            "README.md": "unsupported_language",
            "ignored.py": "not_tracked",
            "src/binary.py": "non_text",
            "src/obsolete.py": "not_tracked",
        })

    def test_deleted_source_remains_included_at_its_previous_commit(self):
        previous = inventory_repository(self.repo, self.previous, allowed_paths={"src/obsolete.py"})

        self.assertEqual([file.path for file in previous.files], ["src/obsolete.py"])
        self.assertFalse((self.repo / "src/obsolete.py").exists())
        self.assertEqual(previous.excluded, ())

    def test_oversized_source_and_symlink_are_excluded(self):
        (self.repo / "src/large.py").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
        (self.repo / "src/alias.py").symlink_to("stats.py")
        fixture_git(self.repo, "add", "--", "src/large.py", "src/alias.py")
        fixture_git(self.repo, "commit", "-qm", "Add excluded source entries")
        commit = inspect_repository(self.repo).head
        report = inventory_repository(self.repo, commit, allowed_paths={"src/large.py", "src/alias.py"})

        self.assertEqual(report.files, ())
        self.assertEqual({file.path: file.reason for file in report.excluded}, {
            "src/alias.py": "non_regular_file", "src/large.py": "too_large",
        })

    def test_rejects_noncanonical_paths_and_dirty_checkout(self):
        with self.assertRaisesRegex(SnapshotError, "canonical relative"):
            inventory_repository(self.repo, self.current, allowed_paths={"../src/stats.py"})

        (self.repo / "src/stats.py").write_text("# Worktree-only edit\n", encoding="utf-8")
        with self.assertRaisesRegex(SnapshotError, "dirty"):
            inventory_repository(self.repo, self.current, allowed_paths={"src/stats.py"})
