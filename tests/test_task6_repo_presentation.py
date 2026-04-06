from pathlib import Path
import re
import shutil
import subprocess
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"


class Task6RepositoryPresentationTests(unittest.TestCase):
    def _check_ignore(self, repo_relative_path: str) -> bool:
        result = subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", repo_relative_path],
            cwd=REPO_ROOT,
            check=False,
        )
        return result.returncode == 0

    def _ensure_temp_file(self, repo_relative_path: str) -> tuple[bool, Path, list[Path]]:
        path = REPO_ROOT / repo_relative_path
        if path.exists():
            return False, path, []

        created_dirs: list[Path] = []
        parent = path.parent
        while parent != REPO_ROOT and not parent.exists():
            created_dirs.append(parent)
            parent = parent.parent

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("temporary test fixture\n", encoding="utf-8")
        return True, path, created_dirs

    def _remove_created_path(self, path: Path, created_dirs: list[Path]) -> None:
        if path.exists():
            path.unlink()

        for directory in created_dirs:
            if directory.exists():
                shutil.rmtree(directory)

    def test_readme_exposes_bilingual_landing_page_sections(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")

        required_headings = [
            "## 中文说明",
            "## 项目简介",
            "## 研究目标",
            "## 当前进展",
            "## 快速开始",
            "## 仓库结构",
            "## 实验与论文入口",
            "## 课程信息",
            "## English Overview",
            "## Quick Start",
            "## Experiments and Paper",
        ]
        for heading in required_headings:
            self.assertIn(heading, readme)

        required_links = [
            "experiments/baseline/README.md",
            "experiments/qlora/README.md",
            "paper/cvpr_template/",
        ]
        for link in required_links:
            self.assertIn(link, readme)

    def test_chinese_section_appears_before_english_section(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")
        self.assertLess(readme.index("## 中文说明"), readme.index("## English Overview"))

    def test_badges_link_to_expected_local_anchors(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")
        badge_pattern = re.compile(
            r"^\[!\[(?P<label>[^\]]+)\]\((?P<badge_url>[^)]+)\)\]\((?P<target>#[^)]+)\)$",
            re.MULTILINE,
        )

        badge_targets = {match["label"]: match["target"] for match in badge_pattern.finditer(readme)}
        expected_targets = {
            "Chinese": "#中文说明",
            "English": "#english-overview",
            "Quick Start": "#快速开始",
            "Experiments": "#experiments-and-paper",
            "Paper": "#experiments-and-paper",
        }
        for label, target in expected_targets.items():
            self.assertIn(label, badge_targets)
            self.assertEqual(badge_targets[label], target)

    def test_landing_page_avoids_fragile_html_layout_patterns(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")
        forbidden_layout_tags = [r"<table\b", r"<tr\b", r"<td\b", r"<div\b", r"<center\b"]

        for pattern in forbidden_layout_tags:
            self.assertIsNone(re.search(pattern, readme, flags=re.IGNORECASE))

    def test_readme_keeps_stable_summary_boundary(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")
        disallowed_detail_tokens = [
            "max_steps=",
            "max_train_samples=",
            "validation[:128]",
            "167/256",
            "83/128",
        ]

        for token in disallowed_detail_tokens:
            self.assertNotIn(token, readme)

    def test_gitignore_covers_public_repo_risk_paths(self) -> None:
        ignored_paths = [
            ".env",
            ".env.local",
            ".env.production.local",
            ".cache/huggingface/token",
            ".huggingface/hub/models--smolvlm/snapshots/hash/file",
            "huggingface/hub/models--smolvlm/snapshots/hash/file",
            "scratch/model.pt",
            "scratch/model.ckpt",
            "scratch/model.safetensors",
            "scratch/model.bin",
            "scratch/model.pth",
            "scratch/archive.zip",
            "scratch/archive.tar.gz",
            "scratch/archive.tar",
            "scratch/archive.7z",
            "scratch/session.tmp",
            "Desktop.ini",
            "$RECYCLE.BIN/item.txt",
            ".Trash-1000/trashed",
        ]

        for path in ignored_paths:
            self.assertTrue(self._check_ignore(path), msg=f"Expected ignored: {path}")

        allowed_paths = [
            ".env.example",
            ".env.template",
            ".env.sample",
            "docs/sample.zip",
            "docs/generated/check/sample.zip",
            "docs/generated/check/sample.tar.gz",
            "paper/assets/reference.tar.gz",
            "paper/assets/generated/check/reference.tar.gz",
            "tests/fixtures/tiny-model.bin",
            "tests/fixtures/generated/check/tiny-model.bin",
        ]

        created_files: list[tuple[Path, list[Path]]] = []
        try:
            for path in allowed_paths:
                created, file_path, created_dirs = self._ensure_temp_file(path)
                if created:
                    created_files.append((file_path, created_dirs))
                self.assertFalse(self._check_ignore(path), msg=f"Expected tracked: {path}")
        finally:
            for file_path, created_dirs in reversed(created_files):
                self._remove_created_path(file_path, created_dirs)


if __name__ == "__main__":
    unittest.main()
