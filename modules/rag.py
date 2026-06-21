"""RAG 检索模块：文本切分、向量化、索引构建与检索。
使用 sklearn TF-IDF 作为轻量级检索方案，无需下载额外模型。
"""

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


class RAGEngine:
    """轻量 RAG 检索引擎。

    使用 TF-IDF 向量化，首次运行时自动构建索引并缓存，
    后续运行直接从缓存加载。
    """

    def __init__(self) -> None:
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._chunks: list[dict[str, object]] = []  # 文本片段列表
        self._tfidf_matrix: Optional[np.ndarray] = None  # TF-IDF 矩阵

    def _get_cache_paths(self) -> tuple[Path, Path, Path]:
        """获取缓存文件路径。"""
        config.INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        chunks_path = config.INDEX_CACHE_DIR / "chunks.pkl"
        vec_path = config.INDEX_CACHE_DIR / "vectorizer.pkl"
        matrix_path = config.INDEX_CACHE_DIR / "tfidf.npy"
        return chunks_path, vec_path, matrix_path

    def _load_documents(self) -> list[dict[str, object]]:
        """从 knowledge_base 目录加载所有 txt 文件，按固定长度切分。"""
        if not config.KNOWLEDGE_BASE_DIR.exists():
            return []

        chunks: list[dict[str, object]] = []
        for txt_file in sorted(config.KNOWLEDGE_BASE_DIR.glob("*.txt")):
            content = txt_file.read_text(encoding="utf-8")
            # 按段落切分（空行分隔）
            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            for para in paragraphs:
                # 对较长段落进一步按固定长度切分
                if len(para) > config.CHUNK_SIZE * 2:
                    sub_chunks = [para[i:i + config.CHUNK_SIZE] for i in range(0, len(para), config.CHUNK_SIZE)]
                else:
                    sub_chunks = [para]
                for sub in sub_chunks:
                    chunks.append({
                        "text": sub,
                        "source": txt_file.name,
                    })
        return chunks

    def build_index(self, force: bool = False) -> None:
        """构建或加载向量索引。

        Args:
            force: 是否强制重建索引
        """
        chunks_path, vec_path, matrix_path = self._get_cache_paths()

        # 尝试从缓存加载
        if not force and chunks_path.exists() and vec_path.exists() and matrix_path.exists():
            with open(chunks_path, "rb") as f:
                self._chunks = pickle.load(f)
            with open(vec_path, "rb") as f:
                self._vectorizer = pickle.load(f)
            self._tfidf_matrix = np.load(matrix_path)
            return

        # 构建新索引
        self._chunks = self._load_documents()
        if not self._chunks:
            self._tfidf_matrix = np.array([])
            return

        texts = [c["text"] for c in self._chunks]
        self._vectorizer = TfidfVectorizer(max_features=500, analyzer="char_wb", ngram_range=(2, 4))
        self._tfidf_matrix = self._vectorizer.fit_transform(texts).toarray()

        # 缓存
        with open(chunks_path, "wb") as f:
            pickle.dump(self._chunks, f)
        with open(vec_path, "wb") as f:
            pickle.dump(self._vectorizer, f)
        np.save(matrix_path, self._tfidf_matrix)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
        """检索与 query 最相关的 top_k 个文本片段。

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            列表，每项包含 text, source, score
        """
        if self._tfidf_matrix is None or len(self._tfidf_matrix) == 0 or self._vectorizer is None:
            return []

        query_vec = self._vectorizer.transform([query]).toarray()
        scores = cosine_similarity(query_vec, self._tfidf_matrix)[0]
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results: list[dict[str, object]] = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "text": self._chunks[idx]["text"],
                    "source": self._chunks[idx]["source"],
                    "score": round(float(scores[idx]), 4),
                })
        return results


# 全局单例
_rag_engine: Optional[RAGEngine] = None


def get_rag_engine() -> RAGEngine:
    """获取 RAG 引擎单例。"""
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine()
        _rag_engine.build_index()
    return _rag_engine


def retrieve_context(query: str, top_k: int = 3) -> tuple[str, list[dict[str, object]]]:
    """检索上下文并返回拼接文本和结果列表。

    Returns:
        (拼接后的上下文字符串, 检索结果列表)
    """
    engine = get_rag_engine()
    results = engine.retrieve(query, top_k)
    if not results:
        return "", []
    context_parts = [f"[来源: {r['source']}]\n{r['text']}" for r in results]
    return "\n\n---\n\n".join(context_parts), results
