#!/usr/bin/env python3
"""
Stage 6: pull all the signals together into one verdict per segment. This is the
part I care most about.

By now every segment has three kinds of evidence: the cheap rule score (from the
flags, SNR, speaking rate, repetition and script check), the TTA stability CER,
and where it exists, the LLM-judge's fluency and verdict. I use them to sort each
segment into accept, review or reject. The rule of thumb: drop the hard failures,
only auto-accept when the cheap signals look clean AND the judge (if it ran)
agrees AND TTA is stable, and send anything where the signals disagree to the
human queue, ranked worst-first so review time goes where it actually helps.

At the end I print the tier split plus how closely the rule tracks the judge
(Cohen's kappa and an AUC, with the judge verdict standing in for ground truth).

Run: python src/07_arbitrate.py <quality.jsonl> <tta.jsonl> <out.jsonl>
"""
import sys, os, json
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ACCEPT, REVIEW, REJECT = "accept", "review", "reject"

def quality_score(q):
    """A 0-1 quality score built only from the free local signals, no LLM call.
    This is the thing I calibrate against the judge so I can trust it at scale."""
    f = q.get("anomaly_flags", [])
    if "empty" in f: return 0.0
    if "repetition_loop" in f: return 0.1
    s = 1.0
    if "script_mismatch" in f: s -= 0.5
    if "too_sparse" in f: s -= 0.35
    if "low_snr" in f: s -= 0.2
    cr = q.get("char_rate")
    if cr is not None and (cr < 3 or cr > 25): s -= 0.25   # implausible speaking rate
    sc = q.get("script_consistency")
    if sc is not None: s -= (1 - sc) * 0.3                 # script impurity
    return round(max(0.0, min(1.0, s)), 3)

def arbitrate(q, tta):
    """Decide the tier from the cheap signals + TTA. If a judge verdict happens to
    be there it's allowed to veto, but most segments never need one. I treat
    'incomplete' as harmless, since it's usually just where I cut the utterance."""
    qs = quality_score(q)
    flags = q.get("anomaly_flags", [])
    j = q.get("judge", {})
    judged = bool(j.get("_ok"))
    fl = j.get("fluency") or 0
    halluc = bool(j.get("hallucination")) or ("repetition_loop" in flags)
    tcer = tta.get("tta_mean_cer") if tta else None

    # hard reject
    if "empty" in flags or halluc or qs <= 0.2 or (judged and fl <= 2):
        tier, reason = REJECT, "hard_fail(empty/halluc/low_quality)"
    # unstable under perturbation
    elif tcer is not None and tcer > 0.5:
        tier, reason = REVIEW, f"tta_unstable(cer={tcer})"
    # confident clean -> training-ready
    elif qs >= 0.8 and (tcer is None or tcer <= 0.35) and (not judged or fl >= 4):
        tier, reason = ACCEPT, "clean_signals" + ("+judge" if judged else "") + ("+tta_stable" if tcer is not None else "")
    # clear bad by signals
    elif qs < 0.5:
        tier, reason = REJECT, "low_quality_signals"
    else:
        tier, reason = REVIEW, "borderline"

    # active-learning rank (review worst first): distance from a confident call
    disagree = abs(qs - 0.5) * -1 + 0.5     # closer to 0.5 => more uncertain
    if tcer is not None: disagree += tcer
    return tier, reason, qs, round(disagree, 3)

def main():
    q_f, tta_f, out_f = sys.argv[1], sys.argv[2], sys.argv[3]
    qual = [json.loads(l) for l in open(q_f)]
    tta = {}
    if os.path.exists(tta_f):
        tta = {json.loads(l)["segment_id"]: json.loads(l) for l in open(tta_f)}

    rows, tiers = [], {ACCEPT: 0, REVIEW: 0, REJECT: 0}
    rule_bin, judge_bin, rule_scores_auc = [], [], []   # for kappa / auc (good=1,bad=0)
    for q in qual:
        tier, reason, rs, dis = arbitrate(q, tta.get(q["segment_id"]))
        tiers[tier] += 1
        j = q.get("judge", {})
        q.update({"rule_score": rs, "quality_tier": tier, "arb_reason": reason,
                  "disagreement": dis, "human_review_flag": tier == REVIEW,
                  "tta_mean_cer": (tta.get(q["segment_id"]) or {}).get("tta_mean_cer")})
        rows.append(q)
        if j.get("verdict") in (ACCEPT, REJECT):
            judge_bin.append(1 if j["verdict"] == ACCEPT else 0)
            rule_bin.append(1 if rs >= 0.7 else 0)
            rule_scores_auc.append(rs)

    with open(out_f, "w") as fh:
        for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    print(f"=== STAGE 6 ARBITRATION ({n} segments) ===")
    for t in (ACCEPT, REVIEW, REJECT):
        print(f"  {t:7}: {tiers[t]:5d} ({100*tiers[t]/n:4.1f}%)")
    if len(set(judge_bin)) > 1 and len(set(rule_bin)) > 1:
        k = cohen_kappa_score(rule_bin, judge_bin)
        print(f"\n  Cohen's kappa (rule vs LLM-judge): {k:.3f}")
        try:
            auc = roc_auc_score(judge_bin, rule_scores_auc)
            print(f"  rule_score -> judge-verdict AUC: {auc:.3f}")
        except Exception as e:
            print(f"  AUC n/a: {e}")
    print(f"\n  human-review queue: {tiers[REVIEW]} segments (ranked by disagreement)")
    print(f"  output -> {out_f}")

if __name__ == "__main__":
    main()
