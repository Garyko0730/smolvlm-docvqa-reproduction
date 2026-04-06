from pathlib import Path
import re
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"


class Task6RepositoryPresentationTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
