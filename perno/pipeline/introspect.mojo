"""Static compile-time DAG introspection (`GraphStats`, `GraphBuilder`).

Pure structural metadata and Mermaid / Graphviz DOT diagram builders for Perno
compute pipelines. Incurs zero runtime cost unless explicitly invoked.
"""

from std.collections import List


@fieldwise_init
struct GraphStats(
    Copyable, Equatable, Movable, TrivialRegisterPassable, Writable
):
    """Compile-time structural metrics for a pipeline DAG.

    Fields:
        node_count: Total leaf/operation nodes in the pipeline DAG.
        depth: Critical path length (longest sequential chain of nodes).
        max_fanout: Maximum simultaneous parallel branch width.
        group_count: Number of explicit `group(...)` subgraph wrappers.
    """

    var node_count: Int
    var depth: Int
    var max_fanout: Int
    var group_count: Int

    def __init__(
        out self,
        node_count: Int,
        depth: Int,
        max_fanout: Int,
    ):
        self.node_count = node_count
        self.depth = depth
        self.max_fanout = max_fanout
        self.group_count = 0

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "GraphStats(node_count=",
            self.node_count,
            ", depth=",
            self.depth,
            ", max_fanout=",
            self.max_fanout,
            ", group_count=",
            self.group_count,
            ")",
        )


def _escape_dot(label: String) -> String:
    return (
        label.replace("\\", "\\\\")
        .replace('"', "'")
        .replace("\r", "")
        .replace("\n", "\\n")
    )


def _escape_mermaid(label: String) -> String:
    return (
        label.replace("\\", "\\\\")
        .replace('"', "'")
        .replace("\r", "")
        .replace("\n", " ")
        .replace("]", "&#93;")
        .replace("}", "&#125;")
    )


struct GraphBuilder(Movable):
    """Builder accumulating Mermaid flowchart or Graphviz DOT diagram syntax."""

    var is_dot: Bool
    var next_id: Int
    var next_group: Int
    var indent: Int
    var lines: List[String]

    def __init__(out self, is_dot: Bool):
        self.is_dot = is_dot
        self.next_id = 0
        self.next_group = 0
        self.indent = 1
        self.lines = List[String]()
        if is_dot:
            self.lines.append("digraph PernoPipeline {")
            self.lines.append("  rankdir=LR;")
        else:
            self.lines.append("flowchart LR")

    def _pad(self) -> String:
        var out = String("")
        for _ in range(self.indent):
            out += "  "
        return out^

    def add_node(mut self, label: String, entries: List[Int]) -> Int:
        """Emit a labeled stage node and incoming edges from `entries`."""
        var nid = self.next_id
        self.next_id += 1
        if self.is_dot:
            var safe = _escape_dot(label)
            self.lines.append(
                String(self._pad(), "n", nid, ' [label="', safe, '"];')
            )
            for e in entries:
                self.lines.append(
                    String(self._pad(), "n", e, " -> n", nid, ";")
                )
        else:
            var safe = _escape_mermaid(label)
            self.lines.append(String(self._pad(), "n", nid, '["', safe, '"]'))
            for e in entries:
                self.lines.append(String(self._pad(), "n", e, " --> n", nid))
        return nid

    def add_decision_node(mut self, label: String, entries: List[Int]) -> Int:
        """Emit a diamond-shaped conditional decision node (`Branch`)."""
        var nid = self.next_id
        self.next_id += 1
        if self.is_dot:
            var safe = _escape_dot(label)
            self.lines.append(
                String(
                    self._pad(),
                    "n",
                    nid,
                    ' [shape=diamond, label="',
                    safe,
                    '"];',
                )
            )
            for e in entries:
                self.lines.append(
                    String(self._pad(), "n", e, " -> n", nid, ";")
                )
        else:
            var safe = _escape_mermaid(label)
            self.lines.append(String(self._pad(), "n", nid, '{"', safe, '"}'))
            for e in entries:
                self.lines.append(String(self._pad(), "n", e, " --> n", nid))
        return nid

    def add_edge(mut self, src: Int, dst: Int, edge_label: String = String("")):
        """Emit a directed edge from `src` to `dst` with optional label."""
        if self.is_dot:
            if edge_label.byte_length() > 0:
                var safe = _escape_dot(edge_label)
                self.lines.append(
                    String(
                        self._pad(),
                        "n",
                        src,
                        " -> n",
                        dst,
                        ' [label="',
                        safe,
                        '"];',
                    )
                )
            else:
                self.lines.append(
                    String(self._pad(), "n", src, " -> n", dst, ";")
                )
        else:
            if edge_label.byte_length() > 0:
                var safe = _escape_mermaid(edge_label)
                self.lines.append(
                    String(self._pad(), "n", src, " -->|", safe, "| n", dst)
                )
            else:
                self.lines.append(String(self._pad(), "n", src, " --> n", dst))

    def begin_group(mut self, title: String = String("")):
        """Open a visual subgraph/cluster block for an explicit `Group`."""
        var gid = self.next_group
        self.next_group += 1
        var label = title.copy() if title.byte_length() > 0 else String(
            "group ", gid
        )
        if self.is_dot:
            var safe = _escape_dot(label)
            self.lines.append(
                String(self._pad(), "subgraph cluster_", gid, " {")
            )
            self.indent += 1
            self.lines.append(String(self._pad(), 'label="', safe, '";'))
        else:
            var safe = _escape_mermaid(label)
            self.lines.append(
                String(self._pad(), "subgraph g", gid, '["', safe, '"]')
            )
            self.indent += 1

    def end_group(mut self):
        """Close the innermost visual subgraph/cluster block."""
        self.indent -= 1
        if self.is_dot:
            self.lines.append(String(self._pad(), "}"))
        else:
            self.lines.append(String(self._pad(), "end"))

    def finish(mut self) -> String:
        """Finalize and return the rendered diagram text."""
        if self.is_dot:
            self.lines.append("}")
        return "\n".join(self.lines)
