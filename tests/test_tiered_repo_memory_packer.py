import contextlib
import io
import json
import os
import tempfile
import unittest
from tiered_repo_memory_packer import (
    ContextTier,
    PackerConfig,
    PackerError,
    RepoChunk,
    TieredMemoryPacker,
    extract_python_chunks,
)
from tiered_repo_memory_packer.cli import main


class TestTieredRepoMemoryPacker(unittest.TestCase):
    def test_ast_extractor_creates_class_and_function_skeletons(self):
        src = (
            "class AuthRouter:\n"
            "    \"\"\"Routes auth checks.\"\"\"\n"
            "    def check(self, user: str) -> bool:\n"
            "        if user:\n"
            "            return True\n"
            "        return False\n"
        )
        chunks = extract_python_chunks("app/router.py", src, callers_count=5)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].symbol_kind, "class")
        self.assertIn("def check", chunks[0].skeleton)
        self.assertGreaterEqual(chunks[0].ast_complexity, 2)

    def test_strict_token_budget_never_exceeded_and_downgrades_tiers(self):
        long_body = "\n".join(f"    x_{i} = {i} * 2" for i in range(40))
        chunks = [
            RepoChunk("a.py", "fn_a", "function", f"def fn_a():\n{long_body}", "def fn_a():", 1, 41, 1.0, 10, 8),
            RepoChunk("b.py", "fn_b", "function", f"def fn_b():\n{long_body}", "def fn_b():", 1, 41, 2.0, 5, 4),
        ]
        packer = TieredMemoryPacker(PackerConfig(max_tokens=150))
        window = packer.pack(chunks, query="fn_a fn_b", max_tokens=150)
        self.assertLessEqual(window.used_tokens, 150)
        tiers = [i.tier for i in window.items]
        self.assertIn(ContextTier.TIER1_SKELETON, tiers)

    def test_recency_decay_prefers_fresh_file_when_other_signals_equal(self):
        c_fresh = RepoChunk("fresh.py", "handler", "function", "def handler(): pass", "def handler():", 1, 1, 0.5, 1, 1)
        c_stale = RepoChunk("stale.py", "handler", "function", "def handler(): pass", "def handler():", 1, 1, 720.0, 1, 1)
        packer = TieredMemoryPacker(PackerConfig(max_tokens=500))
        window = packer.pack([c_stale, c_fresh], query="handler")
        self.assertEqual(window.items[0].path, "fresh.py")
        self.assertGreater(window.items[0].recency_score, window.items[1].recency_score)

    def test_dense_embedding_similarity_overrides_zero_lexical_overlap(self):
        c1 = RepoChunk("vec1.py", "alpha", "function", "def alpha(): pass", "def alpha():", embedding=(1.0, 0.0, 0.0))
        c2 = RepoChunk("vec2.py", "beta", "function", "def beta(): pass", "def beta():", embedding=(0.0, 1.0, 0.0))
        packer = TieredMemoryPacker(PackerConfig(max_tokens=500, weight_ast=0.1, weight_recency=0.1, weight_similarity=0.8))
        window = packer.pack([c2, c1], query="unrelated", query_embedding=(1.0, 0.0, 0.0))
        self.assertEqual(window.items[0].path, "vec1.py")

    def test_syntax_error_source_falls_back_to_module_chunk(self):
        chunks = extract_python_chunks("broken.py", "def bad(:\n    pass")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].symbol_kind, "module")

    def test_invalid_config_raises_packer_error(self):
        with self.assertRaises(PackerError):
            PackerConfig(max_tokens=0)
        with self.assertRaises(PackerError):
            PackerConfig(weight_ast=0.0, weight_recency=0.0, weight_similarity=0.0)

    def test_cli_demo_and_json_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertLessEqual(out["used_tokens"], 160)

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "chunks.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({
                    "query": "parse config",
                    "chunks": [{"path": "cfg.py", "symbol_name": "load_cfg", "content": "def load_cfg(): return {}"}],
                }, fh)
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--chunks-json", p, "--max-tokens", "200"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["items"][0]["symbol_name"], "load_cfg")
