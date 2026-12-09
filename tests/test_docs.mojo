"""CI doc-snippet extractor & compiler (`Gap 11.9`, pure Mojo).

Extracts every fenced `mojo` code block across `docs/*.md` and verifies:
  - Normal fenced `mojo` blocks compile cleanly via `mojo build --Werror`.
  - Blocks preceded by `<!-- doc-test: compile-fail -->` fail to compile cleanly.
  - Blocks preceded by `<!-- doc-test: fragment -->` are counted as syntax fragments.
"""

from std.os import listdir, remove
from std.os.path import exists
from std.subprocess import run
from std.testing import assert_true


def _cleanup_file(path: String):
    if exists(path):
        try:
            remove(path)
        except:
            pass


def _compile_doc_block(
    doc_path: String,
    block_idx: Int,
    code: String,
    expect_fail: Bool,
) raises:
    var src_path = String(t"/tmp/perno_doc_{block_idx}.mojo")
    var out_bin = String(t"/tmp/perno_doc_{block_idx}_bin")
    var marker = "__PERNO_DOC_EXIT__:"
    try:
        with open(src_path, "w") as f:
            f.write(code)
        var cmd = String(
            t"mojo build --Werror -O1 -I . -I perno_compute -I perno_gpu"
            t" {src_path} -o {out_bin} 2>&1; echo \"{marker}$?\""
        )
        var output = run(cmd)
        var parts = output.split(marker)
        assert_true(
            len(parts) >= 2,
            String(
                t"missing exit marker for {doc_path} block #{block_idx}:"
                t" {output}"
            ),
        )
        var code_str = String(parts[len(parts) - 1]).strip()
        if expect_fail:
            assert_true(
                code_str != "0",
                String(
                    t"expected compile-fail for {doc_path} block #{block_idx},"
                    t" but build succeeded"
                ),
            )
            assert_true(
                not exists(out_bin),
                String(
                    t"compile-fail {doc_path} block #{block_idx} produced"
                    t" binary"
                ),
            )
        else:
            assert_true(
                code_str == "0",
                String(
                    t"doc snippet failed to compile ({doc_path} block"
                    t" #{block_idx}, exit {code_str}):\n{output}"
                ),
            )
    finally:
        _cleanup_file(src_path)
        _cleanup_file(out_bin)


def main() raises:
    var entries = listdir("docs")
    var md_files = List[String]()
    for entry in entries:
        if entry.endswith(".md"):
            md_files.append(String("docs/", entry))

    assert_true(len(md_files) >= 6, "expected at least 6 docs/*.md files")

    var compiled_ok = 0
    var compile_fail_ok = 0
    var fragments = 0
    var block_idx = 0

    for doc_path in md_files:
        var content: String
        with open(doc_path, "r") as f:
            content = f.read()

        var lines = content.splitlines()
        var in_mojo = False
        var is_fragment = False
        var is_compile_fail = False
        var pending_fragment = False
        var pending_compile_fail = False
        var buf = String("")

        for raw_line in lines:
            var line = String(raw_line)
            var trimmed = String(line.strip())
            if not in_mojo:
                if trimmed == "<!-- doc-test: fragment -->":
                    pending_fragment = True
                    continue
                if trimmed == "<!-- doc-test: compile-fail -->":
                    pending_compile_fail = True
                    continue
                if trimmed == "```mojo":
                    in_mojo = True
                    is_fragment = pending_fragment
                    is_compile_fail = pending_compile_fail
                    pending_fragment = False
                    pending_compile_fail = False
                    buf = String("")
                else:
                    if trimmed.byte_length() > 0:
                        pending_fragment = False
                        pending_compile_fail = False
            else:
                if trimmed == "```":
                    in_mojo = False
                    block_idx += 1
                    if is_fragment:
                        fragments += 1
                    elif is_compile_fail:
                        _compile_doc_block(doc_path, block_idx, buf, True)
                        compile_fail_ok += 1
                    else:
                        _compile_doc_block(doc_path, block_idx, buf, False)
                        compiled_ok += 1
                else:
                    buf += line
                    buf += "\n"

        assert_true(
            not in_mojo,
            String(t"unclosed ```mojo fence in {doc_path}"),
        )

    assert_true(
        compiled_ok >= 15,
        String(t"expected >= 15 compiled doc blocks, got {compiled_ok}"),
    )
    assert_true(
        compile_fail_ok >= 8,
        String(t"expected >= 8 compile-fail doc blocks, got {compile_fail_ok}"),
    )
    print(
        "test_docs OK: compiled=",
        compiled_ok,
        "compile_fail=",
        compile_fail_ok,
        "fragments=",
        fragments,
    )
