import math
from collections import defaultdict


def dcg(gains, k=10):
    """Сложить выигрыши первых k документов с дисконтом по позиции."""
    return sum(gain / math.log2(position + 2) for position, gain in enumerate(gains[:k]))


def ndcg_at_k(labels, scores, object_ids=None, k=10):
    """Оценить порядок документов одного запроса

    При равных скорах первым идёт документ с меньшим ObjectId.
    Для train без ObjectId используем исходный порядок строк.
    """
    labels = list(labels)
    scores = [float(score) for score in scores]
    object_ids = (
        list(range(len(labels)))
        if object_ids is None
        else [int(object_id) for object_id in object_ids]
    )

    if k < 1:
        raise ValueError("k must be positive")
    if not len(labels) == len(scores) == len(object_ids):
        raise ValueError("Labels, scores and ObjectId must have equal lengths")
    if any(label not in (0, 1, 2, 3) for label in labels):
        raise ValueError("Expected relevance labels from 0 to 3")
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("Scores must be finite")
    if len(set(object_ids)) != len(object_ids):
        raise ValueError("ObjectId must be unique within a query")

    gains = [2.0**label - 1.0 for label in labels]
    ideal_dcg = dcg(sorted(gains, reverse=True), k)
    if ideal_dcg == 0:
        return 0.0

    order = sorted(range(len(labels)), key=lambda i: (-scores[i], object_ids[i]))
    ranked_gains = [gains[i] for i in order]
    return dcg(ranked_gains, k) / ideal_dcg


def ndcg_per_query(labels, scores, query_ids, object_ids=None, k=10):
    """Вернуть nDCG отдельно для каждого запроса, сохраняя порядок запросов."""
    labels = list(labels)
    scores = list(scores)
    query_ids = list(query_ids)
    object_ids = list(range(len(labels))) if object_ids is None else list(object_ids)
    if not len(labels) == len(scores) == len(query_ids) == len(object_ids):
        raise ValueError("All input columns must have equal lengths")

    groups = defaultdict(list)
    for row, query_id in enumerate(query_ids):
        groups[query_id].append(row)

    result = {}
    for query_id, rows in groups.items():
        result[query_id] = ndcg_at_k(
            [labels[i] for i in rows],
            [scores[i] for i in rows],
            [object_ids[i] for i in rows],
            k=k,
        )
    return result


def mean_ndcg(labels, scores, query_ids, object_ids=None, k=10):
    """Усреднить nDCG по запросам, независимо от числа их кандидатов."""
    values = ndcg_per_query(labels, scores, query_ids, object_ids, k).values()
    if not values:
        raise ValueError("Cannot evaluate an empty set of queries")
    return sum(values) / len(values)


if __name__ == "__main__":
    labels = [3, 2, 0]
    object_ids = [10, 20, 30]
    scores = [0.4, 0.9, 0.1]
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], object_ids[i]))

    print("ObjectId after sorting:", [object_ids[i] for i in order])
    print("Labels after sorting:", [labels[i] for i in order])
    print("Gains after sorting:", [2 ** labels[i] - 1 for i in order])
    print(f"Example nDCG@10 = {ndcg_at_k(labels, scores, object_ids):.6f}")
    print(f"Ideal nDCG@10 = {ndcg_at_k(labels, labels, object_ids):.6f}")
