"""Descriptive retrieval metrics. Exact equal scores form ties; no epsilon rounding.

AP uses one precision-recall threshold per distinct score. Rank metrics take
the exact expectation over uniform permutations within each tie. This is NOT
the expected order-broken AP. No new model inference or statistical test.
"""
import math
from collections import defaultdict


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def average(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def rank_metrics(scores, relevant, grades=None, ks=(1, 5, 10, 20)):
    n = len(scores)
    require(n > 0 and len(relevant) == n, 'scores/relevance lengths')
    require(all(finite_number(v) for v in scores), 'nonfinite/non-numeric score')
    require(all(type(v) is int and v in (0, 1) for v in relevant), 'binary relevance required')
    require(isinstance(ks, (list, tuple)) and len(ks) == len(set(ks)) > 0, 'duplicate/empty cutoffs')
    require(all(type(k) is int and 1 <= k <= n for k in ks), 'cutoff outside gallery')
    if grades is None:
        grades = relevant
    require(len(grades) == n and all(type(g) is int and 0 <= g <= 3 for g in grades), 'invalid grades')
    by_score = defaultdict(list)
    for i, score in enumerate(scores):
        by_score[score].append(i)
    groups = []
    for score in sorted(by_score, reverse=True):
        ids = by_score[score]
        groups.append((len(ids), sum(relevant[i] for i in ids), sum(2 ** grades[i] - 1 for i in ids)))
    positives = sum(relevant)
    above = above_pos = 0
    ap_terms, auc_terms = [], []
    rr = None
    for width, hits, _ in groups:
        ap_terms.append(hits * (above_pos + hits) / (above + width))
        # Negatives below this group, plus half credit for tied negatives.
        neg_below = (n - positives) - (above - above_pos) - (width - hits)
        auc_terms.append(hits * (neg_below + (width - hits) / 2))
        if hits and rr is None:
            # P(first positive at j) = C(width-j,hits-1) / C(width,hits).
            prob, rr_terms = hits / width, []
            for j in range(1, width - hits + 2):
                rr_terms.append(prob / (above + j))
                if j < width - hits + 1:
                    prob *= (width - j - hits + 1) / (width - j)
            rr = math.fsum(rr_terms)
        above += width
        above_pos += hits
    result = {
        'ap_grouped': math.fsum(ap_terms) / positives if positives else None,
        'roc_auc': math.fsum(auc_terms) / (positives * (n - positives)) if 0 < positives < n else None,
        'rr_expected': rr,
    }
    above = 0
    r_hits = []
    for width, hits, _ in groups:
        r_hits.append(min(max(positives - above, 0), width) * hits / width)
        above += width
    result['r_precision_expected'] = math.fsum(r_hits) / positives if positives else None
    ideal_gains = sorted((2 ** g - 1 for g in grades), reverse=True)
    for k in ks:
        above = 0
        positive_terms, dcg_binary, dcg_graded = [], [], []
        no_hit = 1.0
        for width, hits, gain in groups:
            take = min(max(k - above, 0), width)
            positive_terms.append(take * hits / width)
            for j in range(above + 1, above + take + 1):
                discount = 1 / math.log2(j + 1)
                dcg_binary.append(hits / width * discount)
                dcg_graded.append(gain / width * discount)
            if take:
                if take > width - hits:
                    no_hit = 0.0
                else:
                    # Hypergeometric P(no positives), not (1-p)^take.
                    for j in range(take):
                        no_hit *= (width - hits - j) / (width - j)
            above += width
        expected_hits = math.fsum(positive_terms)
        ideal_binary = math.fsum(1 / math.log2(j + 2) for j in range(min(k, positives)))
        ideal_graded = math.fsum(ideal_gains[j] / math.log2(j + 2) for j in range(k))
        result.update({
            f'p@{k}': expected_hits / k,
            f'recall@{k}': expected_hits / positives if positives else None,
            f'hit@{k}_expected': 1 - no_hit if positives else None,
            f'ndcg@{k}_binary': math.fsum(dcg_binary) / ideal_binary if ideal_binary else None,
            f'ndcg@{k}_graded': math.fsum(dcg_graded) / ideal_graded if ideal_graded else None,
        })
    undefined = {name: ('no_positives_or_no_negatives' if name == 'roc_auc' else 'no_relevant_gain')
                 for name, value in result.items() if value is None}
    return {'values': result, 'undefined': undefined, 'n_frames': n, 'n_positive': positives,
            'distinct_scores': len(groups), 'tied_frame_fraction': sum(w for w, _, _ in groups if w > 1) / n}


def task_metrics(scores, grades, task, ks):
    require(task in ('category', 'object_pose'), 'unknown task')
    relevant = [int(g > 0 if task == 'category' else g == 3) for g in grades]
    result = rank_metrics(scores, relevant, grades if task == 'object_pose' else relevant, ks)
    if task == 'object_pose':
        ids = [i for i, g in enumerate(grades) if g > 0]
        auc = rank_metrics([scores[i] for i in ids], [relevant[i] for i in ids], ks=(1,))['values']['roc_auc'] if ids else None
        result['values']['roc_auc_within_category'] = auc
        if auc is None:
            result['undefined']['roc_auc_within_category'] = 'no_pose_positive_or_no_same_category_negative'
    return result


def complete_mean(values):
    """Never present an undefined-dropped average as the complete estimand."""
    values = list(values)
    finite = [v for v in values if v is not None]
    return {'mean': average(finite) if len(finite) == len(values) else None,
            'mean_defined_only_secondary': average(finite),
            'n_defined': len(finite), 'n_total': len(values)}


def aggregates(rows):
    """Equal-instance primary; class/clip means are means of instance means.

    Drawers are merely descriptive available-support means (not adjusted for
    different object support). No CI or independence claim is computed.
    """
    require(bool(rows), 'no rows to aggregate')
    names = set(rows[0]['metrics']['values'])
    require(all(set(r['metrics']['values']) == names for r in rows), 'metric coverage differs')
    by_instance = defaultdict(list)
    by_drawer = defaultdict(list)
    for row in rows:
        by_instance[row['instance_id']].append(row)
        by_drawer[row['drawer_id']].append(row)
    inst = {}
    for ident, members in sorted(by_instance.items()):
        for key in ('category', 'clip_id'):
            require(len({r[key] for r in members}) == 1, 'inconsistent instance metadata')
        inst[ident] = {'category': members[0]['category'], 'clip_id': members[0]['clip_id'],
                       'queries': len(members), 'metrics': {
                           m: complete_mean(r['metrics']['values'][m] for r in members) for m in sorted(names)}}
    output = {'by_instance': inst,
              'macro_instance_primary': {m: complete_mean(r['metrics'][m]['mean'] for r in inst.values()) for m in sorted(names)},
              'query_mean_secondary': {m: complete_mean(r['metrics']['values'][m] for r in rows) for m in sorted(names)}}
    for group in ('category', 'clip_id'):
        grouped = defaultdict(list)
        for row in inst.values():
            grouped[row[group]].append(row)
        output['by_' + group + '_instance_weighted'] = {
            key: {m: complete_mean(r['metrics'][m]['mean'] for r in members) for m in sorted(names)}
            for key, members in sorted(grouped.items())}
        output['macro_' + group + '_secondary'] = {
            m: complete_mean(part[m]['mean'] for part in output['by_' + group + '_instance_weighted'].values())
            for m in sorted(names)}
    output['by_drawer_available_support_secondary'] = {
        drawer: {'queries': len(members), 'instances': len({r['instance_id'] for r in members}),
                 'metrics': {m: complete_mean(r['metrics']['values'][m] for r in members) for m in sorted(names)}}
        for drawer, members in sorted(by_drawer.items())}
    return output
