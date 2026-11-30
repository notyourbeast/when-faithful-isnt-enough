"""Candidate scoring eligibility and audit rules; no M1-M4 definitions inferred."""
import math


def statement_alignment(extracted,verified):
    if any(not isinstance(x,list) or any(not isinstance(s,str) for s in x) for x in [extracted,verified]):raise ValueError('Expected statement string lists')
    normalize=lambda s:' '.join(s.split())
    exact=extracted==verified
    equivalent=len(extracted)==len(verified) and all(normalize(a)==normalize(b) for a,b in zip(extracted,verified))
    return {'exact':exact,'whitespace_normalized_match':equivalent,'candidate_primary_score_eligible':equivalent,'reason':None if equivalent else 'statement_wording_or_count_changed','semantic_equivalence_assumed':False}


def answer_eligibility(parsed,arm):
    status=parsed.get('status')
    if status not in ['answer','abstention','malformed']:raise ValueError('Unexpected parser status')
    answer=parsed.get('answer');is_answer=status=='answer'
    if is_answer and (not isinstance(answer,str) or not answer.strip()):raise ValueError('Parsed answer is empty')
    return {'parsed_status':status,'format_valid':status!='malformed','parsed_answer_available':is_answer,'explicit_abstention':status=='abstention','maybe_label':is_answer and answer.strip().lower()=='maybe','substantive_answering':True if is_answer else None,'substantive_review_needed':not is_answer,'decisive_support_eligible':is_answer and arm!='r2','context_judging_applicable':arm!='r2','malformed_policy':'Preserve raw output and require separate substantive-answer annotation; do not guess a final label','rule_status':'candidate_not_main_study_frozen'}


def fixed_denominator_bounds(positive,negative,missing):
    counts=[positive,negative,missing]
    if any(type(x) is not int or x<0 for x in counts):raise ValueError('Counts must be nonnegative integers')
    n=sum(counts);observed=positive+negative
    return {'eligible_total':n,'observed_denominator':observed,'positive':positive,'negative':negative,'missing':missing,'observed_rate':positive/observed if observed else None,'missing_fraction':missing/n if n else None,'lower_bound':positive/n if n else None,'upper_bound':(positive+missing)/n if n else None,'assumption':'Eligibility is known and fixed; only event status is missing. Do not use these bounds when denominator membership is unknown.','zero_denominator_reason':'no_eligible_records' if not n else None}


def observed_score(value,status):
    if status=='completed':
        if type(value) not in [int,float] or not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid completed score')
        return {'value':value,'available':True,'reason':None}
    if status not in ['missing','failed','inapplicable']:raise ValueError('Unknown score status')
    if value is not None:raise ValueError('Unavailable score must have null value')
    return {'value':None,'available':False,'reason':status}
