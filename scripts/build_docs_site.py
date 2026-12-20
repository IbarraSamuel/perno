#!/usr/bin/env python3
"""Stage unified MkDocs documentation across all four Perno repositories.

Reads checked-out copies of `perno`, `perno-tls`, `perno-http`, and `perno-web`
under `--repos-dir` (defaulting to the parent directory of this repository) and
writes a self-contained MkDocs source tree into `--output` (default:
`build/docs-site`), rewriting intra-repo relative links so `mkdocs build
--strict` succeeds with zero warnings and zero broken links.
"""

from __future__ import annotations

import argparse
import posixpath
import re
import shutil
import sys
from pathlib import Path

GITHUB_OWNER = "IbarraSamuel"

REPO_SPECS: list[dict[str, object]] = [
    {
        "name": "perno",
        "siblings": {
            "perno_compute/README.md": "perno-compute.md",
            "perno_gpu/README.md": "perno-gpu.md",
        },
    },
    {
        "name": "perno-tls",
        "siblings": {},
    },
    {
        "name": "perno-http",
        "siblings": {
            "perno_compress/README.md": "perno-compress.md",
            "perno_ws/README.md": "perno-ws.md",
        },
    },
    {
        "name": "perno-web",
        "siblings": {
            "perno_web_mojn/README.md": "perno-web-mojn.md",
        },
    },
]

# Lowercase distinct staged names avoid case-insensitive FS collisions (e.g.
# macOS APFS `SECURITY.md` vs `docs/security.md` in `perno-web`).
ROOT_DOCS = [
    ("README.md", "index.md"),
    ("CHANGELOG.md", "changelog.md"),
    ("CONTRIBUTING.md", "contributing.md"),
    ("SECURITY.md", "security-policy.md"),
]

# Single-pass tokenizer for non-fenced markdown lines:
#  1. Bare inline code span (`...`) -> preserved verbatim.
#  2. Badge link ([![alt](img)](url)) -> rewrites both img and outer url.
#  3. Regular link or image ([label](url), allowing inline `code` in label).
TOKEN_RE = re.compile(
    r"(?P<code>(`+)(?:(?!\2).)*?\2)"
    r"|(?P<badge>\[!\[(?P<balt>[^\]]*)\]\((?P<bimg>[^)\n]+)\)\]\((?P<burl>[^)\n]+)\))"
    r"|(?P<link>(?P<bang>!?)\[(?P<label>(?:`[^`\n]+`|[^\]\n])*)\]\((?P<url>[^)\n]+)\))"
)


def _split_target(raw_target: str) -> tuple[str, str]:
    """Split a markdown link destination into (url, optional_title_suffix)."""
    stripped = raw_target.strip()
    if stripped.startswith("<"):
        end = stripped.find(">")
        if end != -1:
            return stripped[1:end], stripped[end + 1 :]
    parts = stripped.split(None, 1)
    if len(parts) == 2:
        return parts[0], " " + parts[1]
    return stripped, ""


def _normalize_mkdocs_anchor(frag: str) -> str:
    """Align GitHub-style `#anchor` fragments with Python-Markdown `toc` slugs."""
    return re.sub(r"-{2,}", "-", frag)


def _rewrite_link(
    repo_name: str,
    repo_dir: Path,
    src_repo_rel: str,
    staged_map: dict[str, str],
    raw_target: str,
) -> str:
    url, suffix = _split_target(raw_target)
    if not url or url.startswith(("http://", "https://", "mailto:")):
        return raw_target
    if url.startswith("#"):
        return f"#{_normalize_mkdocs_anchor(url[1:])}{suffix}"

    if "#" in url:
        rel_part, frag = url.split("#", 1)
        anchor = "#" + _normalize_mkdocs_anchor(frag)
        gh_anchor = "#" + frag
    else:
        rel_part, anchor, gh_anchor = url, "", ""

    if not rel_part:
        return raw_target

    src_dir = posixpath.dirname(src_repo_rel)
    joined = posixpath.join(src_dir, rel_part) if src_dir else rel_part
    repo_rel = posixpath.normpath(joined)

    # Ignore paths that somehow escape the repository root.
    if repo_rel.startswith(".."):
        return raw_target

    if repo_rel in staged_map:
        return f"{staged_map[repo_rel]}{anchor}{suffix}"

    # Repo-only file or directory (examples/, DESIGN.md, LICENSE, bench/, etc.)
    full_target = repo_dir / Path(repo_rel)
    kind = "tree" if full_target.is_dir() else "blob"
    return f"https://github.com/{GITHUB_OWNER}/{repo_name}/{kind}/main/{repo_rel}{gh_anchor}{suffix}"


def _rewrite_line(
    line: str,
    repo_name: str,
    repo_dir: Path,
    src_repo_rel: str,
    staged_map: dict[str, str],
) -> str:
    def _replace(match: re.Match[str]) -> str:
        if match.group("code") is not None:
            return match.group("code")
        if match.group("badge") is not None:
            balt = match.group("balt")
            bimg = _rewrite_link(
                repo_name, repo_dir, src_repo_rel, staged_map, match.group("bimg")
            )
            burl = _rewrite_link(
                repo_name, repo_dir, src_repo_rel, staged_map, match.group("burl")
            )
            return f"[![{balt}]({bimg})]({burl})"
        bang = match.group("bang")
        label = match.group("label")
        new_url = _rewrite_link(
            repo_name, repo_dir, src_repo_rel, staged_map, match.group("url")
        )
        return f"{bang}[{label}]({new_url})"

    return TOKEN_RE.sub(_replace, line)


def _rewrite_markdown(
    content: str,
    repo_name: str,
    repo_dir: Path,
    src_repo_rel: str,
    staged_map: dict[str, str],
) -> str:
    lines = content.splitlines(keepends=True)
    out_lines: list[str] = []
    fence_char = ""
    fence_len = 0

    for line in lines:
        stripped = line.lstrip()
        if not fence_char:
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                count = len(stripped) - len(stripped.lstrip(ch))
                if count >= 3:
                    fence_char = ch
                    fence_len = count
                    out_lines.append(line)
                    continue
            out_lines.append(
                _rewrite_line(
                    line, repo_name, repo_dir, src_repo_rel, staged_map
                )
            )
        else:
            out_lines.append(line)
            if stripped.startswith(fence_char * fence_len):
                rest = stripped.lstrip(fence_char).strip()
                if not rest:
                    fence_char = ""
                    fence_len = 0

    return "".join(out_lines)


def stage_docs(repos_dir: Path, output_dir: Path, site_index: Path) -> int:
    if not site_index.is_file():
        raise FileNotFoundError(f"Portal landing page not found: {site_index}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(site_index, output_dir / "index.md")
    total_files = 1

    for spec in REPO_SPECS:
        repo_name = str(spec["name"])
        siblings = dict(spec["siblings"])  # type: ignore[arg-type]
        repo_dir = repos_dir / repo_name
        if not repo_dir.is_dir():
            raise FileNotFoundError(
                f"Expected repository checkout for '{repo_name}' at {repo_dir}"
            )

        staged_map: dict[str, str] = {}
        for src_rel, dst_name in ROOT_DOCS:
            src_path = repo_dir / src_rel
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing required doc: {src_path}")
            staged_map[src_rel] = dst_name

        docs_dir = repo_dir / "docs"
        if docs_dir.is_dir():
            for md_path in sorted(docs_dir.glob("*.md")):
                staged_map[f"docs/{md_path.name}"] = md_path.name

        for src_rel, dst_name in siblings.items():
            src_path = repo_dir / src_rel
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing sibling README: {src_path}")
            staged_map[src_rel] = dst_name

        repo_out = output_dir / repo_name
        repo_out.mkdir(parents=True, exist_ok=True)

        for src_rel, dst_name in sorted(staged_map.items()):
            raw = (repo_dir / src_rel).read_text(encoding="utf-8")
            rewritten = _rewrite_markdown(
                raw, repo_name, repo_dir, src_rel, staged_map
            )
            (repo_out / dst_name).write_text(rewritten, encoding="utf-8")
            total_files += 1

    return total_files


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Stage unified Perno MkDocs site from the 4 sibling repos."
    )
    parser.add_argument(
        "--repos-dir",
        type=Path,
        default=repo_root.parent,
        help="Directory containing perno, perno-tls, perno-http, and perno-web checkouts (default: parent of perno).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "build" / "docs-site",
        help="Output staging directory matching mkdocs.yml docs_dir (default: build/docs-site).",
    )
    parser.add_argument(
        "--site-index",
        type=Path,
        default=repo_root / "docs_site" / "index.md",
        help="Portal home page markdown file (default: docs_site/index.md).",
    )
    args = parser.parse_args(argv)

    count = stage_docs(
        args.repos_dir.resolve(),
        args.output.resolve(),
        args.site_index.resolve(),
    )
    print(f"Staged {count} markdown files into {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
