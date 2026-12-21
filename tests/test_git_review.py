import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.application.git_review import ReviewIdentity, ReviewRejected, capture_review_base, export_review
from forgemesh.application.patches import propose_patch
from forgemesh.repository import inspect_repository


class TestGitReview(unittest.TestCase):
    path = "src/stats.py"

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.repo = self.directory / "source"
        self.commit = create_fixture(self.repo)
        self.base = self.enterContext(capture_review_base(self.repo, selected_paths={self.path, "README.md"}))
        self.original = self.base.snapshot.read_text(self.path)
        self.candidate = propose_patch(
            self.base.snapshot, self.path, self.original.replace("sum(values)", "sum(values, 0)"),
            allowed_paths={self.path},
        )
        self.reviewed = ReviewIdentity(self.commit, self.candidate.diff_sha256)
        self.destination = self.directory / "review.zip"

    def export(self, *, candidate=None, destination=None):
        return export_review(
            self.base, candidate or self.candidate, self.reviewed,
            destination or self.destination, allowed_paths={self.path},
        )

    def test_export_contains_exact_patch_manifest_and_leaves_source_clean(self):
        archive = self.export()
        with ZipFile(archive) as bundle:
            self.assertEqual(bundle.namelist(), ["manifest.json", "candidate.patch"])
            manifest = json.loads(bundle.read("manifest.json"))
            patch = bundle.read("candidate.patch")

        self.assertEqual(patch, self.candidate.diff.encode())
        self.assertEqual(manifest["reviewed"]["diff_sha256"], hashlib.sha256(patch).hexdigest())
        self.assertEqual(manifest["base"]["commit"], self.commit)
        self.assertEqual([file["path"] for file in manifest["base"]["files"]], ["README.md", self.path])
        self.assertEqual(self.base.snapshot.read_text(self.path), self.original)
        self.assertEqual((self.repo / self.path).read_text(), self.original)
        self.assertEqual(inspect_repository(self.repo).head, self.commit)
        self.assertFalse(inspect_repository(self.repo).dirty)

    def test_new_head_rejects_even_when_source_bytes_are_unchanged(self):
        fixture_git(self.repo, "commit", "--allow-empty", "-qm", "Move HEAD")

        with self.assertRaisesRegex(ReviewRejected, "reviewed base commit"):
            self.export()

        self.assertFalse(self.destination.exists())

    def test_modified_diff_with_old_or_new_hash_cannot_use_reviewed_identity(self):
        diff = self.candidate.diff.replace("sum(values, 0)", "sum(values, 1)")
        for digest in (self.candidate.diff_sha256, hashlib.sha256(diff.encode()).hexdigest()):
            with self.subTest(digest=digest), self.assertRaisesRegex(ReviewRejected, "reviewed hash"):
                self.export(candidate=replace(self.candidate, diff=diff, diff_sha256=digest))
            self.assertFalse(self.destination.exists())

    def test_dirty_checkout_and_changed_snapshot_file_are_refused(self):
        path = self.repo / self.path
        path.write_text("# unpublished change\n", encoding="utf-8")
        with self.assertRaisesRegex(ReviewRejected, "dirty"):
            self.export()
        path.write_text(self.original, encoding="utf-8")
        (self.base.snapshot.root / "README.md").write_text("# drift\n", encoding="utf-8")
        with self.assertRaisesRegex(ReviewRejected, "matches its manifest"):
            self.export()
        self.assertFalse(self.destination.exists())

    def test_archive_cannot_overwrite_existing_output_or_land_in_source(self):
        self.destination.write_bytes(b"keep this")
        with self.assertRaisesRegex(ReviewRejected, "already exists"):
            self.export()
        self.assertEqual(self.destination.read_bytes(), b"keep this")
        with self.assertRaisesRegex(ReviewRejected, "outside the source checkout"):
            self.export(destination=self.repo / "review.zip")
        self.assertFalse(inspect_repository(self.repo).dirty)
