import json
import re
import math
import random
import numpy as np
import torch


def set_random_seed(seed: int) -> None:
    """Set seeds for `random`, `numpy` and `torch`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_statistics(houses: list) -> dict:
    stats = {}
    if not houses:
        return stats
    numeric_fields = ['price', 'bedrooms', 'bathrooms', 'area']
    for field in numeric_fields:
        values = []
        for h in houses:
            raw = h.get(field)
            if raw is None:
                continue
            try:
                num = float(raw)
                if field in ('bedrooms', 'bathrooms'):
                    num = int(num)
                h[field] = num
                values.append(num)
            except (ValueError, TypeError):
                continue
        if values:
            stats[field] = (min(values), max(values))
    return stats


def normalize_features(houses: list, stats: dict) -> None:
    for h in houses:
        for field, (min_val, max_val) in stats.items():
            val = h.get(field)
            if val is None:
                h[f'{field}_norm'] = 0.0
            else:
                if max_val > min_val:
                    h[f'{field}_norm'] = (val - min_val) / (max_val - min_val)
                else:
                    h[f'{field}_norm'] = 0.0


def parse_natural_language(text: str) -> dict:
    text = text.lower()
    adjust = {
        'price': {'weight': 1, 'size': 1},
        'bedrooms': {'weight': 1, 'size': 1},
        'bathrooms': {'weight': 1, 'size': 1},
        'area': {'weight': 1, 'size': 1},
        'house_type': {'weight': 1},
        'hospital_nearby': {'weight': 1},
        'school_nearby': {'weight': 1}
    }
    if '价格' in text or '预算' in text:
        if any(w in text for w in ['低', '便宜', '降']):
            adjust['price']['weight'] = 0
            adjust['price']['size'] = 0
        elif any(w in text for w in ['高', '贵', '增加']):
            adjust['price']['weight'] = 2
            adjust['price']['size'] = 2
    if '卧室' in text:
        if any(w in text for w in ['多', '增']):
            adjust['bedrooms']['weight'] = 2
            adjust['bedrooms']['size'] = 2
        elif any(w in text for w in ['少']):
            adjust['bedrooms']['weight'] = 0
            adjust['bedrooms']['size'] = 0
    family_match = re.search(r"(\d+)口人", text)
    if family_match:
        adjust['bedrooms']['weight'] = 2
        adjust['bedrooms']['size'] = 2 if int(family_match.group(1)) > 0 else 1
    if '卫生间' in text or '浴室' in text:
        if any(w in text for w in ['多', '增']):
            adjust['bathrooms']['weight'] = 2
            adjust['bathrooms']['size'] = 2
        elif any(w in text for w in ['少']):
            adjust['bathrooms']['weight'] = 0
            adjust['bathrooms']['size'] = 0
    if '面积' in text or '大小' in text:
        if '大' in text:
            adjust['area']['weight'] = 2
            adjust['area']['size'] = 2
        elif '小' in text:
            adjust['area']['weight'] = 0
            adjust['area']['size'] = 0
    if '别墅' in text:
        adjust['house_type']['weight'] = 2
    if '公寓' in text:
        adjust['house_type']['weight'] = 2
    if '学校' in text or '学区' in text:
        adjust['school_nearby']['weight'] = 2
    if '医院' in text or '医疗' in text:
        adjust['hospital_nearby']['weight'] = 2
    return adjust


def apply_adjustments(criteria: dict, preferences: dict, adjust: dict, save: bool = True) -> None:
    weights = preferences.get('weights', {})
    for key, adj in adjust.items():
        if key in weights and 'weight' in adj:
            if adj['weight'] == 2:
                weights[key] = weights.get(key, 1.0) * 1.25
            elif adj['weight'] == 0:
                weights[key] = weights.get(key, 1.0) * 0.75
        if key in criteria:
            if isinstance(criteria[key], list) and 'size' in adj:
                mi, ma = criteria[key]
                if adj['size'] == 2:
                    criteria[key] = [mi * 1.2, ma * 1.2]
                elif adj['size'] == 0:
                    criteria[key] = [mi * 0.8, ma * 0.8]
            elif isinstance(criteria[key], bool) and 'weight' in adj:
                criteria[key] = adj['weight'] == 2
    preferences['weights'] = weights
    if save:
        with open('user_preferences.json', 'w', encoding='utf-8') as f:
            json.dump(preferences, f, ensure_ascii=False, indent=4)
        with open('updated_criteria.json', 'w', encoding='utf-8') as f:
            json.dump(criteria, f, ensure_ascii=False, indent=4)


def calculate_score(house: dict, criteria: dict, weights: dict) -> float:
    score = 0.0
    for key, weight in weights.items():
        if not weight:
            continue
        if key in ['price', 'bedrooms', 'bathrooms', 'area']:
            value = house.get(key)
            if value is None:
                continue
            if key in criteria and isinstance(criteria[key], list):
                mi, ma = criteria[key]
            else:
                mi = ma = value
            if mi <= value <= ma:
                attr_score = 100.0
            else:
                diff = (mi - value) if value < mi else (value - ma)
                span = ma - mi if ma != mi else (ma if ma != 0 else 1)
                attr_score = max(0.0, 1 - diff / span) * 100.0
            score += attr_score * weight
        elif key == 'house_type':
            desired = criteria.get('house_type')
            actual = house.get('house_type')
            if desired and actual and desired.lower() in str(actual).lower():
                score += 100.0 * weight
            else:
                score += 50.0 * weight
        elif key in ['hospital_nearby', 'school_nearby']:
            if not criteria.get(key, False):
                continue
            dist = house.get(
                'distance_to_nearest_hospital' if key == 'hospital_nearby' else 'distance_to_nearest_school',
                float('inf'))
            max_d = criteria.get(f'{key}_max_distance', 10.0)
            if dist == float('inf'):
                attr_score = 0.0
            else:
                attr_score = max(0.0, 1 - dist / max_d) * 100.0
            score += attr_score * weight
    return score


def rank_properties(houses: list, criteria: dict, weights: dict, top_n: int = None) -> list:
    scored = []
    for h in houses:
        s = calculate_score(h, criteria, weights)
        scored.append((h, s))
    scored.sort(key=lambda x: x[1], reverse=True)
    if top_n is not None:
        return scored[:top_n]
    return scored

# New function for re-ranking candidate houses


def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec1 or not vec2:
        return 0.0
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def rerank_candidates(archive: list, criteria: dict, weights: dict,
                      strategy: str = 'weighted', mmr_lambda: float = 0.7) -> list:
    """Rerank archive with selected strategy.

    Parameters
    ----------
    archive : list
        Candidate houses (e.g., Pareto front).
    criteria : dict
        Filtering criteria used to compute scores.
    weights : dict
        User preference weights.
    strategy : str
        'weighted', 'round_robin', or 'mmr'.
    mmr_lambda : float
        Trade-off parameter for MMR when `strategy='mmr'`.
    """
    if not archive:
        return []

    if strategy == 'weighted':
        return [h for h, _ in rank_properties(archive, criteria, weights)]

    if strategy == 'round_robin':
        keys = [k for k, w in weights.items() if w > 0]
        if not keys:
            return [h for h, _ in rank_properties(archive, criteria, weights)]
        lists = {k: [h for h, _ in rank_properties(archive, {k: criteria.get(k)}, {k: 1.0})]
                 for k in keys}
        result: list = []
        idx = 0
        while len(result) < len(archive) and keys:
            key = keys[idx % len(keys)]
            cand_list = lists.get(key, [])
            while cand_list and cand_list[0] in result:
                cand_list.pop(0)
            if cand_list:
                result.append(cand_list.pop(0))
            else:
                keys.remove(key)
                continue
            idx += 1
        for h in archive:
            if h not in result:
                result.append(h)
        return result

    if strategy == 'mmr':
        scored = [(h, calculate_score(h, criteria, weights)) for h in archive]
        selected: list = []
        while scored:
            if not selected:
                best = max(scored, key=lambda x: x[1])[0]
            else:
                mmr_vals = []
                for cand, score in scored:
                    sim = 0.0
                    for s in selected:
                        sim = max(sim, _cosine_similarity(cand.get('embedding', []), s.get('embedding', [])))
                    mmr_vals.append((cand, mmr_lambda * score - (1 - mmr_lambda) * sim))
                best = max(mmr_vals, key=lambda x: x[1])[0]
            selected.append(best)
            scored = [(c, s) for c, s in scored if c is not best]
        return selected

    # fallback
    return [h for h, _ in rank_properties(archive, criteria, weights)]


def compute_igd(reference: list, front: list, optimizer) -> float:
    """Compute Inverted Generational Distance between two fronts."""
    if not reference or not front:
        return float('inf')
    ref_pts = [optimizer.evaluate_objectives(h) for h in reference]
    pts = [optimizer.evaluate_objectives(h) for h in front]

    def dist(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    total = 0.0
    for r in ref_pts:
        total += min(dist(r, p) for p in pts)
    return total / len(ref_pts)
