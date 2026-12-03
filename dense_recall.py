"""用已算好的查询向量复刻 AstrBot FaissVecDB.retrieve 的稠密检索语义。"""

from __future__ import annotations

from typing import Any

from astrbot.core.db.vec_db.base import Result

DEFAULT_FETCH_K = 20
"""与 FaissVecDB.retrieve 的 fetch_k 默认值一致：带 metadata 过滤时先取这么多候选。"""


async def retrieve_with_vector(
    vec_db: Any,
    vector: Any,
    k: int,
    metadata_filters: dict[str, Any] | None = None,
) -> list[Result]:
    """复用查询向量检索，FAISS 搜索、元数据过滤、排序与截断与 core 保持一致。"""
    scores, indices = await vec_db.embedding_storage.search(
        vector=vector,
        k=DEFAULT_FETCH_K if metadata_filters else k,
    )
    if len(indices[0]) == 0 or indices[0][0] == -1:
        return []
    similarities = 1.0 - (scores[0] / 2.0)
    fetched_docs = await vec_db.document_storage.get_documents(
        metadata_filters=metadata_filters or {},
        ids=indices[0],
        limit=None,
    )
    if not fetched_docs:
        return []
    positions = {doc["id"]: index for index, doc in enumerate(fetched_docs)}
    results: list[Result] = []
    for rank, doc_id in enumerate(indices[0]):
        position = positions.get(doc_id)
        if position is None:
            continue
        results.append(
            Result(similarity=float(similarities[rank]), data=fetched_docs[position])
        )
    return results[:k]
