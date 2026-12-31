from __future__ import annotations

import json
import re
from pathlib import Path

from tools import clean_topic_markdown as ctm


def _write_topic(repo: Path, rel: str, text: str) -> Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _count_explicit_anchors(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m in re.finditer(r"""<a\s+[^>]*\bid=["']([^"']+)["'][^>]*>\s*</a>""", text, re.IGNORECASE):
        aid = m.group(1)
        counts[aid] = counts.get(aid, 0) + 1
    return counts


def test_dedup_merges_exact_and_core_same_url_and_migrates_anchors(tmp_path: Path) -> None:
    rel = "1.3 LLM合集-语言/test.md"
    content = """# 语言模型

## 目录

1. [Alpha](#alpha)

<!-- ai-compass-weekly-highlight-sync:start weekly_report_20261201.md::item-a1 -->
<a id="weekly-item-68-item-a1"></a>
---

## Alpha – 老版简介

简短说明。

* 官网：https://alpha.example.com/

<!-- ai-compass-weekly-highlight-sync:end weekly_report_20261201.md::item-a1 -->

<!-- ai-compass-weekly-highlight-sync:start weekly_report_20261220.md::item-a2 -->
<a id="weekly-item-70-item-a2"></a>
---

## 新Alpha – 老版简介

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://example.com/alpha.png" alt="Alpha preview" />
</p>
<!-- ai-compass:cover end -->

更加完整的项目介绍，包含核心功能与部署方式，正文显著更长。

* 官网：https://alpha.example.com/

<!-- ai-compass-weekly-highlight-sync:end weekly_report_20261220.md::item-a2 -->

<!-- github-issue-resource: #55 -->
<a id="github-issue-55"></a>

## Beta – 初版描述

短描述。

* 官网：https://beta.example.com/

<!-- github-issue-resource: end #55 -->

<a id="curated-2026-beta"></a>

## Beta – 官方增强版描述

更详细的描述，包含架构、评测与场景说明。

* 官网：https://beta.example.com/
* [社区讨论](https://t.zsxq.com/xe6tt)

**[⬆ 返回README目录](../README.md#目录)**
"""
    md_path = _write_topic(tmp_path, rel, content)

    # Default dry-run leaves file untouched.
    dry = ctm.run_cleaner(tmp_path, files=[rel], apply=False)
    assert dry["apply"] is False
    assert dry["summary"]["merged_groups"] == 2
    assert dry["summary"]["merged_entries_removed"] == 2
    assert md_path.read_text(encoding="utf-8") == content

    # Apply merges duplicates and migrates anchors + source comments without duplication.
    applied = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    assert applied["summary"]["merged_groups"] == 2
    result = md_path.read_text(encoding="utf-8")

    # Winner for Alpha keeps image and strips leading "新".
    assert "## Alpha – 老版简介" in result
    assert "## 新Alpha – 老版简介" not in result
    assert "https://example.com/alpha.png" in result
    assert "<!-- ai-compass-weekly-highlight-sync:route weekly_report_20261201.md::item-a1 -->" in result

    # Winner for Beta keeps longer body and migrates issue anchor + comment.
    assert "## Beta – 官方增强版描述" in result
    assert "## Beta – 初版描述" not in result
    assert "<!-- github-issue-resource: #55 -->" in result

    # Zero duplicate explicit anchors across the entire file.
    anchor_counts = _count_explicit_anchors(result)
    assert anchor_counts["weekly-item-68-item-a1"] == 1
    assert anchor_counts["weekly-item-70-item-a2"] == 1
    assert anchor_counts["github-issue-55"] == 1
    assert anchor_counts["curated-2026-beta"] == 1
    assert all(cnt == 1 for cnt in anchor_counts.values())

    # Second run is idempotent.
    second = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    assert second["summary"]["files_changed"] == 0


def test_generic_heading_collision_after_h1_to_h2_stays_idempotent(tmp_path: Path) -> None:
    rel = "8.3 ML/ml.md"
    content = """# 机器学习

# 4.数学建模

#### 简介

* [竞赛官网](https://contest.example.com/)

## 数学建模

* [教程页面](https://tutorial.example.com/)
"""
    md_path = _write_topic(tmp_path, rel, content)
    first = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    # Numbered H1 group heading with child H2 must stay as H1.
    assert first["summary"]["h1_to_h2_fixes"] == 0
    assert first["summary"]["merged_groups"] == 0
    second = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    assert second["summary"]["files_changed"] == 0
    out = md_path.read_text(encoding="utf-8")
    assert "# 4.数学建模" in out
    assert "## 数学建模" in out


def test_h1_to_h2_only_fixes_misplaced_project_entries(tmp_path: Path) -> None:
    rel = "1.3 LLM合集-语言/h1_rules.md"
    content = """# 专题主标题

# 1.谷歌gemini

#### 简介

父级厂商介绍。

## Gemini Submodel

子模型说明。

# 二、历史章节

#### 简介

中文序号章节应保留。

# 无子节分组

#### 简介

这里有项目介绍。

# openpaper

#### 简介

学术工具介绍。

* 官网：https://openpaper.example.com/

# 空项目分组

# 另一个有子节的分组

## 子条目

子条目说明。
"""
    md_path = _write_topic(tmp_path, rel, content)
    report = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    out = md_path.read_text(encoding="utf-8")

    # Main H1, numbered/Chinese-numeral H1, empty H1, and parent H1 with child H2 stay H1.
    assert out.startswith("# 专题主标题\n")
    assert "# 1.谷歌gemini" in out
    assert "# 二、历史章节" in out
    assert "# 空项目分组" in out
    assert "# 另一个有子节的分组" in out

    # Unnumbered H1 entries with project body subsections and no child H2 are promoted to H2.
    assert "## 无子节分组" in out
    assert "## openpaper" in out
    assert report["summary"]["h1_to_h2_fixes"] == 2
    assert report["files"][0]["h1_to_h2_details"] == ["无子节分组", "openpaper"]

    # Idempotent on rerun.
    rerun = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    assert rerun["summary"]["files_changed"] == 0


def test_same_announcement_url_different_models_are_not_merged(tmp_path: Path) -> None:
    rel = "1.3 LLM合集-语言/models.md"
    content = """# 模型

## Claude Mythos 5.1 – 推理模型

介绍 Mythos。

* 公告：https://vendor.example.com/launch-2026

## Claude Fable 5.1 – 写作模型

介绍 Fable。

* 公告：https://vendor.example.com/launch-2026

## GPT-6 Luna – 轻量版

介绍 Luna。

* 公告：https://openai.example.com/gpt6

## GPT-6 Sol – 旗舰版

介绍 Sol。

* 公告：https://openai.example.com/gpt6

## MAI-Image-2.5-Pro – 图像生成

介绍 Image。

* 公告：https://ms.example.com/mai-release

## MAI-Voice-2-Flash – 语音合成

介绍 Voice。

* 公告：https://ms.example.com/mai-release

## 项目合集

* [DiffCSE](https://github.com/acme/diffcse)

## 项目合集

* [RocketQA](https://github.com/acme/rocketqa)
"""
    md_path = _write_topic(tmp_path, rel, content)
    report = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    assert report["summary"]["merged_groups"] == 0
    assert report["summary"]["merged_entries_removed"] == 0
    out = md_path.read_text(encoding="utf-8")
    for heading in (
        "## Claude Mythos 5.1",
        "## Claude Fable 5.1",
        "## GPT-6 Luna",
        "## GPT-6 Sol",
        "## MAI-Image-2.5-Pro",
        "## MAI-Voice-2-Flash",
    ):
        assert heading in out
    assert out.count("## 项目合集") == 2


def test_xin_prefix_cleanup_and_whitelist_guard(tmp_path: Path) -> None:
    rel = "1.3 LLM合集-语言/xin.md"
    content = """# 测试

## 新GLM-5.1 – 智谱开源模型

内容。

## 新Open Code Review – 代码审查 CLI

内容。

## 新星火X2-Flash – 科大讯飞 MoE 模型

内容。

## 新程Alpha – 明日新程认知模型

内容。

## 新词雷达 – 开源 AI 新词监测工具

内容。

## 新一代视觉模型

内容。

## 新加坡实验室开源项目

内容。
"""
    md_path = _write_topic(tmp_path, rel, content)
    report = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    out = md_path.read_text(encoding="utf-8")

    # Dirty prefixes are stripped with old slugs preserved above headings.
    assert "## GLM-5.1 – 智谱开源模型" in out
    assert "## Open Code Review – 代码审查 CLI" in out
    assert "## 星火X2-Flash – 科大讯飞 MoE 模型" in out
    assert '<a id="新glm-51--智谱开源模型"></a>' in out
    assert '<a id="新open-code-review--代码审查-cli"></a>' in out
    assert '<a id="新星火x2-flash--科大讯飞-moe-模型"></a>' in out

    # Whitelisted Chinese brand/common words remain untouched.
    assert "## 新程Alpha – 明日新程认知模型" in out
    assert "## 新词雷达 – 开源 AI 新词监测工具" in out
    assert "## 新一代视觉模型" in out
    assert "## 新加坡实验室开源项目" in out
    assert report["summary"]["xin_prefixes_cleaned"] == 3

    # Idempotent on rerun.
    rerun = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    assert rerun["summary"]["files_changed"] == 0


def test_url_glue_splitting_protects_code_and_markdown_links(tmp_path: Path) -> None:
    rel = "1.4 多模态/urls.md"
    content = """# 多模态

## 测试条目

访问 https://claude.com/product/tag浏览功能 与 https://huggingface.co/zai-org/GLM-5.2下载权重。

代码保持原样：`https://code.example.com/path说明`

```markdown
https://fence.example.com/path说明
```

![预览](https://example.com/wp-content/uploads/2026/10/未命名.png)

[文档](https://example.com/docs/中文路径)紧贴说明
"""
    md_path = _write_topic(tmp_path, rel, content)
    report = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    out = md_path.read_text(encoding="utf-8")

    assert report["summary"]["url_glue_fixes"] == 2
    assert "https://claude.com/product/tag 浏览功能" in out
    assert "https://huggingface.co/zai-org/GLM-5.2 下载权重" in out
    assert "`https://code.example.com/path说明`" in out
    assert "https://fence.example.com/path说明" in out
    assert "![预览](https://example.com/wp-content/uploads/2026/10/未命名.png)" in out
    assert "[文档](https://example.com/docs/中文路径)紧贴说明" in out

    # Fullwidth punctuation glued after bare URL gets wrapped cleanly.
    fixed_punct, cnt = ctm.split_glued_urls_in_line("GitHub：https://github.com/acme/demo。")
    assert cnt == 1
    assert fixed_punct == "GitHub：[https://github.com/acme/demo](https://github.com/acme/demo)。"
    # Second pass is idempotent.
    fixed_again, cnt2 = ctm.split_glued_urls_in_line(fixed_punct)
    assert cnt2 == 0
    assert fixed_again == fixed_punct


def test_heading_hierarchy_and_blank_line_normalization(tmp_path: Path) -> None:
    rel = "9.学术工具/test.md"
    content = """# 学术工具

# openpaper

#### 简介

介绍内容。




#### 核心功能

功能列表。

```markdown
# fake h1
#### fake h4
```

# 分类章节

## 已有三级标题

### 概览

#### 细节

保持层级不变。
"""
    md_path = _write_topic(tmp_path, rel, content)
    report = ctm.run_cleaner(tmp_path, files=[rel], apply=True)
    out = md_path.read_text(encoding="utf-8")

    assert report["summary"]["h1_to_h2_fixes"] == 1
    assert report["summary"]["h4_to_h3_sections"] == 1
    assert report["summary"]["h4_to_h3_lines"] == 2
    assert report["summary"]["blank_runs_collapsed"] == 1

    assert out.startswith("# 学术工具\n")
    assert "## openpaper" in out
    assert "# 分类章节" in out
    assert "### 简介" in out
    assert "### 核心功能" in out
    assert "# fake h1\n#### fake h4" in out
    assert "### 概览\n\n#### 细节" in out
    assert "\n\n\n\n" not in out


def test_url_fixes_json_replace_and_insert_and_report(tmp_path: Path) -> None:
    rel = "3.2 Agent/demo.md"
    content = """# Demo

<a id="alpha-id"></a>
## Alpha Tool

* 官网：https://dead.example.com/old

## Beta Tool

纯文字说明，暂缺链接。
"""
    md_path = _write_topic(tmp_path, rel, content)
    fixes_path = tmp_path / "fixes.json"
    fixes_path.write_text(
        json.dumps(
            {
                "fixes": [
                    {
                        "repo_path": rel,
                        "old_url": "https://dead.example.com/old",
                        "new_url": "https://live.example.com/new",
                    },
                    {
                        "repo_path": rel,
                        "heading": "Beta Tool",
                        "new_url": "https://github.com/acme/beta-tool",
                    },
                    {
                        "repo_path": rel,
                        "old_url": "https://missing.example.com/",
                        "new_url": "https://other.example.com/",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"

    report = ctm.run_cleaner(
        tmp_path,
        files=[rel],
        apply=True,
        url_fixes_json=fixes_path,
        report_json=report_path,
    )
    out = md_path.read_text(encoding="utf-8")
    assert "https://live.example.com/new" in out
    assert "https://dead.example.com/old" not in out
    assert "* GitHub 仓库：https://github.com/acme/beta-tool" in out
    assert report["summary"]["url_fixes_applied"] == 2
    assert report["summary"]["unmatched_url_fixes"] == 1
    assert report_path.is_file()

    # Re-applying insert is idempotent (no duplicate bullet).
    ctm.run_cleaner(tmp_path, files=[rel], apply=True, url_fixes_json=fixes_path)
    out2 = md_path.read_text(encoding="utf-8")
    assert out2.count("https://github.com/acme/beta-tool") == 1


def test_xin_safe_words_url_token_boundary_crlf_alias_mask_and_check_exit(tmp_path: Path) -> None:
    rel = "1.3 LLM合集-语言/edge.md"
    # Preserve CRLF, protect normal Chinese words starting with 新, avoid prefix URL corruption
    raw_crlf = (
        "# 语言模型\r\n\r\n"
        "## 新体验 – 智能工作台\r\n\r\n"
        "* 官网：https://example.com/a\r\n"
        "* 文档：https://example.com/a/docs\r\n"
        "* 其他：https://example.com/abc\r\n\r\n"
        "## 新开源模型评测\r\n\r\n"
        "| 名称 | 锚点 |\r\n"
        "| --- | --- |\r\n"
        '| A | <a id="table-anchor"></a> |\r\n\r\n'
        "## 新升级工具链\r\n\r\n"
        "内容。\r\n\r\n"
        "## 新特性说明\r\n\r\n"
        "内容。\r\n"
    )
    md_path = tmp_path / rel
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_bytes(raw_crlf.encode("utf-8"))

    # Ordinary Markdown table must NOT be masked as an alias jump table
    mask = ctm._is_alias_span_mask(raw_crlf.splitlines())
    table_idx = next(i for i, ln in enumerate(raw_crlf.splitlines()) if "table-anchor" in ln)
    assert mask[table_idx] is False

    # Normal Chinese words starting with 新 must remain untouched and --check returns 0
    assert ctm.main(["--repo-root", str(tmp_path), "--files", rel, "--check"]) == 0

    # URL token boundary replacement must NOT corrupt https://example.com/a/docs or https://example.com/abc
    fixes = tmp_path / "fixes.json"
    fixes.write_text(
        json.dumps(
            {"fixes": [{"repo_path": rel, "old_url": "https://example.com/a", "new_url": "https://example.com/new"}]}
        ),
        encoding="utf-8",
    )
    # --check must exit 1 when pending changes exist
    assert ctm.main(["--repo-root", str(tmp_path), "--files", rel, "--url-fixes-json", str(fixes), "--check"]) == 1

    ctm.run_cleaner(tmp_path, files=[rel], apply=True, url_fixes_json=fixes)
    after_bytes = md_path.read_bytes()
    assert b"\r\n" in after_bytes  # CRLF preserved!
    after_text = after_bytes.decode("utf-8")
    assert "官网：https://example.com/new\r\n" in after_text
    assert "文档：https://example.com/a/docs\r\n" in after_text
    assert "其他：https://example.com/abc\r\n" in after_text
    assert "## 新体验 – 智能工作台" in after_text
    assert "## 新开源模型评测" in after_text
    assert "## 新升级工具链" in after_text
    assert "## 新特性说明" in after_text
