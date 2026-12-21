import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture
from forgemesh.application.patches import MAX_CHANGED_LINES, MAX_PATCH_BYTES, PatchRejected, propose_patch, validate_patch
from forgemesh.repository import export_snapshot, inspect_repository


class TestPatchProposals(unittest.TestCase):
    path = "src/stats.py"

    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())) / "source"
        self.commit = create_fixture(self.repo)
        self.snapshot = self.enterContext(export_snapshot(
            self.repo, self.commit, allowed_paths={self.path, "README.md"}
        ))
        self.base = self.snapshot.read_text(self.path)
        self.revised = self.base.replace("sum(values)", "sum(values, 0)")

    def test_candidate_is_pinned_and_leaves_source_and_snapshot_unchanged(self):
        candidate = propose_patch(self.snapshot, self.path, self.revised, allowed_paths={self.path})

        self.assertEqual(candidate.base_commit, self.commit)
        self.assertEqual(candidate.base_sha256, hashlib.sha256(self.base.encode()).hexdigest())
        self.assertEqual(candidate.diff_sha256, hashlib.sha256(candidate.diff.encode()).hexdigest())
        self.assertEqual((candidate.hunks, candidate.additions, candidate.deletions), (1, 1, 1))
        self.assertIn("+    return sum(values, 0)\n", candidate.diff)
        self.assertEqual(self.snapshot.read_text(self.path), self.base)
        self.assertEqual((self.repo / self.path).read_text(), self.base)
        self.assertFalse(inspect_repository(self.repo).dirty)

    def test_forbidden_path_is_rejected_in_scope_or_headers(self):
        with self.assertRaisesRegex(PatchRejected, "approved edit scope"):
            propose_patch(self.snapshot, "README.md", "# Edited\n", allowed_paths={self.path})

        candidate = propose_patch(self.snapshot, self.path, self.revised, allowed_paths={self.path})
        outside = candidate.diff.replace(f"a/{self.path}", "a/../outside.py").replace(f"b/{self.path}", "b/../outside.py")
        with self.assertRaisesRegex(PatchRejected, "headers"):
            validate_patch(self.snapshot, self.path, outside, allowed_paths={self.path})

    def test_malformed_or_inapplicable_hunks_are_rejected(self):
        candidate = propose_patch(self.snapshot, self.path, self.revised, allowed_paths={self.path})
        missing_line = candidate.diff.replace("+    return sum(values, 0)\n", "")
        stale_context = candidate.diff.replace(" def total(values):", " def different(values):")
        for bad_diff, diagnostic in ((missing_line, "complete hunks"), (stale_context, "does not apply")):
            with self.subTest(diagnostic=diagnostic), self.assertRaisesRegex(PatchRejected, diagnostic):
                validate_patch(self.snapshot, self.path, bad_diff, allowed_paths={self.path})

    def test_rejects_oversized_change_and_diff(self):
        too_many_lines = self.base + "# added line\n" * (MAX_CHANGED_LINES + 1)
        with self.assertRaisesRegex(PatchRejected, "changed-line limit"):
            propose_patch(self.snapshot, self.path, too_many_lines, allowed_paths={self.path})

        too_many_bytes = self.base + "# " + "x" * MAX_PATCH_BYTES + "\n"
        with self.assertRaisesRegex(PatchRejected, "byte limit"):
            propose_patch(self.snapshot, self.path, too_many_bytes, allowed_paths={self.path})
