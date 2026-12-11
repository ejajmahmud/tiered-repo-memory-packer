"""Core hierarchical repository context packer combining AST, git recency, and similarity."""
import ast
import hashlib
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ContextTier(str, Enum):
    TIER0_FULL = "tier0_full"
    TIER1_SKELETON = "tier1_skeleton"
    TIER2_INDEX = "tier2_index"


class PackerError(ValueError):
    """Raised on invalid packer configuration or negative budget inputs."""


_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def estimate_tokens(text: str) -> int:
    """Deterministic subword-aware token estimator (~3.8 chars/token + whitespace words)."""
    if not text:
        return 0
    char_est = math.ceil(len(text) / 3.8)
    word_est = math.ceil(len(text.split()) * 1.3)
    return max(1, (char_est + word_est) // 2)


def _tokenize_code(text: str) -> List[str]:
    tokens: List[str] = []
    for raw in _TOKEN_SPLIT_RE.findall(text):
        for snake in raw.split("_"):
            if not snake:
                continue
            for part in _CAMEL_SPLIT_RE.split(snake):
                low = part.lower()
                if len(low) >= 2:
                    tokens.append(low)
    return tokens


def _hashed_dense_vector(text: str, dims: int = 64) -> Tuple[float, ...]:
    vec = [0.0] * dims
    toks = _tokenize_code(text)
    if not toks:
        return tuple(vec)
    for tok in toks:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return tuple(vec)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, (dot / (na * nb) + 1.0) / 2.0 if dot < 0 else dot / (na * nb)))


@dataclass
class RepoChunk:
    path: str
    symbol_name: str
    symbol_kind: str
    content: str
    skeleton: str
    line_start: int = 1
    line_end: int = 1
    last_modified_hours_ago: float = 24.0
    git_commit_count: int = 1
    callers_count: int = 0
    ast_complexity: int = 1
    embedding: Optional[Tuple[float, ...]] = None

    @property
    def index_line(self) -> str:
        return f"- {self.path}:{self.line_start}-{self.line_end} [{self.symbol_kind}] {self.symbol_name}"


@dataclass(frozen=True)
class PackerConfig:
    max_tokens: int = 4096
    recency_half_life_hours: float = 72.0
    weight_ast: float = 0.35
    weight_recency: float = 0.25
    weight_similarity: float = 0.40
    min_score_threshold: float = 0.05
    allow_tier2_fallback: bool = True

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise PackerError("max_tokens must be positive")
        if self.recency_half_life_hours <= 0:
            raise PackerError("recency_half_life_hours must be positive")
        total_w = self.weight_ast + self.weight_recency + self.weight_similarity
        if total_w <= 0:
            raise PackerError("Sum of scoring weights must be positive")


@dataclass
class PackedItem:
    path: str
    symbol_name: str
    symbol_kind: str
    tier: ContextTier
    score: float
    ast_score: float
    recency_score: float
    similarity_score: float
    tokens: int
    rendered: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "symbol_name": self.symbol_name,
            "symbol_kind": self.symbol_kind,
            "tier": self.tier.value,
            "score": round(self.score, 4),
            "ast_score": round(self.ast_score, 4),
            "recency_score": round(self.recency_score, 4),
            "similarity_score": round(self.similarity_score, 4),
            "tokens": self.tokens,
        }


@dataclass
class PackedContextWindow:
    query: str
    budget_tokens: int
    used_tokens: int
    dropped_count: int
    tier_counts: Dict[str, int]
    items: List[PackedItem]
    rendered_context: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "budget_tokens": self.budget_tokens,
            "used_tokens": self.used_tokens,
            "utilization_pct": round((self.used_tokens / self.budget_tokens) * 100.0, 2),
            "dropped_count": self.dropped_count,
            "tier_counts": self.tier_counts,
            "items": [i.to_dict() for i in self.items],
            "rendered_context": self.rendered_context,
        }


def _node_complexity(node: ast.AST) -> int:
    branches = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
    return 1 + sum(1 for child in ast.walk(node) if isinstance(child, branches))


def extract_python_chunks(
    path: str,
    source: str,
    last_modified_hours_ago: float = 24.0,
    git_commit_count: int = 1,
    callers_count: int = 0,
) -> List[RepoChunk]:
    """Parse Python source into AST-scored symbol chunks with signature/docstring skeletons."""
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        head = "\n".join(lines[:3])
        return [
            RepoChunk(
                path=path,
                symbol_name="<module>",
                symbol_kind="module",
                content=source,
                skeleton=head,
                line_start=1,
                line_end=max(1, len(lines)),
                last_modified_hours_ago=last_modified_hours_ago,
                git_commit_count=git_commit_count,
                callers_count=callers_count,
            )
        ]

    chunks: List[RepoChunk] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            end = getattr(node, "end_lineno", start) or start
            body = "\n".join(lines[start - 1 : end])
            doc = ast.get_docstring(node)
            sig_line = lines[start - 1].strip()
            skel_lines = [sig_line]
            if doc:
                first_doc = doc.strip().splitlines()[0]
                skel_lines.append(f'    """{first_doc}"""')
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        skel_lines.append("    " + lines[child.lineno - 1].strip())
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.append(
                RepoChunk(
                    path=path,
                    symbol_name=node.name,
                    symbol_kind=kind,
                    content=body,
                    skeleton="\n".join(skel_lines),
                    line_start=start,
                    line_end=end,
                    last_modified_hours_ago=last_modified_hours_ago,
                    git_commit_count=git_commit_count,
                    callers_count=callers_count,
                    ast_complexity=_node_complexity(node),
                )
            )

    if not chunks:
        head = "\n".join(lines[: min(4, len(lines))])
        chunks.append(
            RepoChunk(
                path=path,
                symbol_name="<module>",
                symbol_kind="module",
                content=source,
                skeleton=head,
                line_start=1,
                line_end=max(1, len(lines)),
                last_modified_hours_ago=last_modified_hours_ago,
                git_commit_count=git_commit_count,
                callers_count=callers_count,
            )
        )
    return chunks


class TieredMemoryPacker:
    """Scores repository chunks and packs them hierarchically under a strict token budget."""

    def __init__(self, config: Optional[PackerConfig] = None) -> None:
        self.config = config or PackerConfig()

    def _ast_importance(self, chunk: RepoChunk) -> float:
        kind_weights = {
            "class": 0.90,
            "function": 0.80,
            "method": 0.75,
            "module": 0.55,
            "test": 0.35,
        }
        base = kind_weights.get(chunk.symbol_kind.lower(), 0.50)
        if "test" in chunk.path.lower() and chunk.symbol_kind != "class":
            base *= 0.65
        caller_boost = min(0.30, math.log1p(max(0, chunk.callers_count)) * 0.12)
        complexity_boost = min(0.15, math.log1p(max(0, chunk.ast_complexity - 1)) * 0.06)
        return min(1.0, base * 0.65 + caller_boost + complexity_boost)

    def _recency_decay(self, chunk: RepoChunk) -> float:
        age = max(0.0, chunk.last_modified_hours_ago)
        decay = math.exp(-math.log(2.0) * age / self.config.recency_half_life_hours)
        churn_boost = min(0.20, math.log1p(max(0, chunk.git_commit_count)) * 0.05)
        return min(1.0, decay * 0.85 + churn_boost)

    def _similarity(self, chunk: RepoChunk, query: str, query_vec: Tuple[float, ...]) -> float:
        if chunk.embedding is not None and len(chunk.embedding) == len(query_vec):
            dense = _cosine_similarity(chunk.embedding, query_vec)
        else:
            chunk_vec = _hashed_dense_vector(f"{chunk.path} {chunk.symbol_name} {chunk.content}")
            dense = _cosine_similarity(chunk_vec, query_vec)

        q_terms = set(_tokenize_code(query))
        if not q_terms:
            return dense
        c_terms = set(_tokenize_code(f"{chunk.path} {chunk.symbol_name} {chunk.content}"))
        lexical = len(q_terms & c_terms) / len(q_terms)
        return min(1.0, 0.55 * dense + 0.45 * lexical)

    def score_chunk(
        self,
        chunk: RepoChunk,
        query: str,
        query_vec: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[float, float, float, float]:
        qvec = query_vec if query_vec is not None else _hashed_dense_vector(query)
        ast_s = self._ast_importance(chunk)
        rec_s = self._recency_decay(chunk)
        sim_s = self._similarity(chunk, query, qvec)
        w_sum = self.config.weight_ast + self.config.weight_recency + self.config.weight_similarity
        combined = (
            self.config.weight_ast * ast_s
            + self.config.weight_recency * rec_s
            + self.config.weight_similarity * sim_s
        ) / w_sum
        return combined, ast_s, rec_s, sim_s

    def _render_block(self, chunk: RepoChunk, tier: ContextTier) -> str:
        header = f"### {chunk.path}:{chunk.line_start}-{chunk.line_end} ({chunk.symbol_name}) [{tier.value}]"
        if tier == ContextTier.TIER0_FULL:
            return f"{header}\n```\n{chunk.content}\n```"
        if tier == ContextTier.TIER1_SKELETON:
            return f"{header}\n```\n{chunk.skeleton}\n```"
        return chunk.index_line

    def pack(
        self,
        chunks: Sequence[RepoChunk],
        query: str,
        query_embedding: Optional[Tuple[float, ...]] = None,
        max_tokens: Optional[int] = None,
    ) -> PackedContextWindow:
        """Pack repository chunks into Tier0/Tier1/Tier2 blocks within strict token budget."""
        budget = max_tokens if max_tokens is not None else self.config.max_tokens
        if budget <= 0:
            raise PackerError("max_tokens must be positive")

        qvec = query_embedding if query_embedding is not None else _hashed_dense_vector(query)
        scored: List[Tuple[float, float, float, float, RepoChunk]] = []
        for ch in chunks:
            total, a_s, r_s, s_s = self.score_chunk(ch, query, qvec)
            if total >= self.config.min_score_threshold:
                scored.append((total, a_s, r_s, s_s, ch))

        scored.sort(key=lambda row: (row[0], row[4].callers_count, -row[4].line_start), reverse=True)

        remaining = budget
        packed: List[PackedItem] = []
        dropped = 0
        tier_counts = {t.value: 0 for t in ContextTier}

        candidate_tiers = [ContextTier.TIER0_FULL, ContextTier.TIER1_SKELETON]
        if self.config.allow_tier2_fallback:
            candidate_tiers.append(ContextTier.TIER2_INDEX)

        for total, a_s, r_s, s_s, ch in scored:
            chosen: Optional[Tuple[ContextTier, str, int]] = None
            for tier in candidate_tiers:
                rendered = self._render_block(ch, tier)
                tok = estimate_tokens(rendered)
                if tok <= remaining:
                    chosen = (tier, rendered, tok)
                    break
            if chosen is None:
                dropped += 1
                continue
            tier, rendered, tok = chosen
            remaining -= tok
            tier_counts[tier.value] += 1
            packed.append(
                PackedItem(
                    path=ch.path,
                    symbol_name=ch.symbol_name,
                    symbol_kind=ch.symbol_kind,
                    tier=tier,
                    score=total,
                    ast_score=a_s,
                    recency_score=r_s,
                    similarity_score=s_s,
                    tokens=tok,
                    rendered=rendered,
                )
            )

        rendered_context = "\n\n".join(item.rendered for item in packed)
        return PackedContextWindow(
            query=query,
            budget_tokens=budget,
            used_tokens=budget - remaining,
            dropped_count=dropped,
            tier_counts=tier_counts,
            items=packed,
            rendered_context=rendered_context,
        )
