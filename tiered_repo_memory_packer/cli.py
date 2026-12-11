"""CLI for Tiered Repo Memory Packer."""
import argparse
import json
from typing import List, Optional
from .core import PackerConfig, RepoChunk, TieredMemoryPacker, extract_python_chunks


def _demo_chunks() -> List[RepoChunk]:
    auth_src = (
        "class SessionGuard:\n"
        '    """Validates sandbox tokens and enforces tenant isolation."""\n'
        "    def verify_session(self, token: str) -> bool:\n"
        '        if not token.startswith("sess_"):\n'
        "            return False\n"
        "        return len(token) > 12\n\n"
        "    def revoke_session(self, session_id: str) -> None:\n"
        "        self._revoked.add(session_id)\n"
    )
    cache_src = (
        "def lru_evict(entries: dict, limit: int) -> list:\n"
        '    """Evict least-recently-used keys from memory pool."""\n'
        "    ordered = sorted(entries.items(), key=lambda kv: kv[1])\n"
        "    return [k for k, _ in ordered[:max(0, len(entries) - limit)]]\n"
    )
    chunks = []
    chunks.extend(extract_python_chunks("runtime/auth.py", auth_src, last_modified_hours_ago=1.5, git_commit_count=14, callers_count=9))
    chunks.extend(extract_python_chunks("runtime/cache.py", cache_src, last_modified_hours_ago=96.0, git_commit_count=2, callers_count=1))
    return chunks


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pack repository memory chunks into tiered token-budgeted context windows")
    parser.add_argument("--chunks-json", help="Path to JSON file containing chunks and optional query")
    parser.add_argument("--query", default="verify sandbox session token", help="Task query for similarity ranking")
    parser.add_argument("--max-tokens", type=int, default=160, help="Strict token budget")
    args = parser.parse_args(argv)

    query = args.query
    if args.chunks_json:
        with open(args.chunks_json, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        query = raw.get("query", query)
        chunks = [
            RepoChunk(
                path=c["path"],
                symbol_name=c["symbol_name"],
                symbol_kind=c.get("symbol_kind", "function"),
                content=c["content"],
                skeleton=c.get("skeleton", c["content"].splitlines()[0] if c["content"] else ""),
                line_start=int(c.get("line_start", 1)),
                line_end=int(c.get("line_end", 1)),
                last_modified_hours_ago=float(c.get("last_modified_hours_ago", 24.0)),
                git_commit_count=int(c.get("git_commit_count", 1)),
                callers_count=int(c.get("callers_count", 0)),
            )
            for c in raw.get("chunks", [])
        ]
    else:
        chunks = _demo_chunks()

    packer = TieredMemoryPacker(PackerConfig(max_tokens=args.max_tokens))
    window = packer.pack(chunks, query=query)
    print(json.dumps(window.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
