import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.repository import MAX_FILE_BYTES, SnapshotError, export_snapshot, inspect_repository


class TestRepositorySnapshot(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())) / "source"
        self.commit = create_fixture(self.repo)

    def test_exports_only_selected_bytes_from_the_pinned_commit_and_cleans_up(self):
        source = self.repo / "src/stats.py"
        original = source.read_bytes()
        updated = b"# A newer commit\n"
        source.write_bytes(updated)
        fixture_git(self.repo, "commit", "-qam", "Update statistics")
        (self.repo / ".env").write_text("DEMO_ONLY=1\n", encoding="utf-8")

        with export_snapshot(self.repo, self.commit, allowed_paths={"src/stats.py"}) as snapshot:
            self.assertEqual(snapshot.commit, self.commit)
            self.assertEqual((snapshot.root / "src/stats.py").read_bytes(), original)
            self.assertEqual([path.name for path in snapshot.root.iterdir()], ["src"])
            self.assertEqual(snapshot.files[0].sha256, hashlib.sha256(original).hexdigest())

        self.assertFalse(snapshot.root.exists())
        self.assertEqual(source.read_bytes(), updated)
        self.assertFalse(inspect_repository(self.repo).dirty)

    def test_dirty_worktree_and_untracked_files_are_rejected(self):
        untracked = self.repo / "local-note.txt"
        untracked.write_text("Local-only note\n", encoding="utf-8")
        self.assertTrue(inspect_repository(self.repo).dirty)
        with self.assertRaisesRegex(SnapshotError, "dirty"), export_snapshot(
            self.repo, self.commit, allowed_paths={"src/stats.py"}
        ):
            self.fail("Unexpected snapshot")
        untracked.unlink()

        (self.repo / "src/stats.py").write_text("# Uncommitted work\n", encoding="utf-8")
        with self.assertRaisesRegex(SnapshotError, "dirty"), export_snapshot(
            self.repo, self.commit, allowed_paths={"src/stats.py"}
        ):
            self.fail("Unexpected snapshot")

    def test_selected_symlink_and_gitlink_are_rejected(self):
        pointer = self.repo / "alias.py"
        pointer.symlink_to("src/stats.py")
        fixture_git(self.repo, "add", "--", "alias.py")
        (self.repo / "vendor").mkdir()
        fixture_git(self.repo, "update-index", "--add", "--cacheinfo", f"160000,{self.commit},vendor")
        fixture_git(self.repo, "commit", "-qm", "Add a symlink and gitlink")
        commit = inspect_repository(self.repo).head

        for selected in ("alias.py", "vendor"):
            with self.subTest(selected=selected), self.assertRaisesRegex(SnapshotError, "regular tracked file"):
                with export_snapshot(self.repo, commit, allowed_paths={selected}):
                    self.fail("Unexpected snapshot")

    def test_pinned_commit_and_paths_are_checked(self):
        for revision, name, diagnostic in (
            ("HEAD", "src/stats.py", "full Git commit ID"),
            (self.commit, "../stats.py", "canonical relative"),
            (self.commit, ".env", "blocked"),
            (self.commit, "missing.py", "tracked in the pinned commit"),
        ):
            with self.subTest(revision=revision, name=name), self.assertRaisesRegex(SnapshotError, diagnostic):
                with export_snapshot(self.repo, revision, allowed_paths={name}):
                    self.fail("Unexpected snapshot")

    def test_binary_and_oversized_blob_are_rejected(self):
        (self.repo / "binary.txt").write_bytes(b"hello\0world")
        (self.repo / "large.txt").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
        fixture_git(self.repo, "add", "--", "binary.txt", "large.txt")
        fixture_git(self.repo, "commit", "-qm", "Add rejected fixtures")
        commit = inspect_repository(self.repo).head
        for name, diagnostic in (("binary.txt", "binary data"), ("large.txt", "byte limit")):
            with self.subTest(name=name), self.assertRaisesRegex(SnapshotError, diagnostic):
                with export_snapshot(self.repo, commit, allowed_paths={name}):
                    self.fail("Unexpected snapshot")

    def test_cleanup_runs_when_the_caller_fails(self):
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with export_snapshot(self.repo, self.commit, allowed_paths={"src/stats.py"}) as snapshot:
                raise RuntimeError("fixture failure")
        self.assertFalse(snapshot.root.exists())

    def test_inspection_rejects_external_clean_filters(self):
        fixture_git(self.repo, "config", "filter.fixture.clean", "cat")

        with self.assertRaisesRegex(SnapshotError, "external Git clean filters"):
            inspect_repository(self.repo)
