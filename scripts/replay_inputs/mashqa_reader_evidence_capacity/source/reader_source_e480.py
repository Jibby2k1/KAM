"""Pure E480 source geometry and answer scoring. No file readers or model runtime."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import re
import string


STUDY='kam-e480-mashqa-frozen-reader-source-v1'
WIDTH=5
PROMPT_CAP=2048
GENERATION_CAP=192
ABSTAIN='insufficient evidence'


class SourceError(ValueError):
    """Source contract error. Messages contain only static reason tags."""


def require(ok, reason):
    if not ok:
        raise SourceError(reason)


def normalize(text):
    pure=''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',pure).split())


def answer_metrics(prediction, gold):
    target=normalize(gold)
    require(bool(target),'e480_reference_normalization_empty')
    answer=normalize(prediction)
    abstained=answer==ABSTAIN
    if abstained:
        answer=''
    overlap=sum((Counter(answer.split())&Counter(target.split())).values())
    f1=Fraction(2*overlap,len(answer.split())+len(target.split()))
    return {'f1':f1,'normalized_exact':answer==target,'raw_exact':prediction==gold,
            'abstained_frozen_phrase':abstained}


@dataclass(frozen=True)
class OriginalAnswer:
    author_answer: str
    inventory: tuple
    coordinates: tuple
    support: tuple
    legacy_start_kind: str
    literal_source_order_reconstruction: bool
    normalized_source_order_reconstruction: bool
    support_ordinal_contiguous: bool


def coordinates(raw, text_length):
    require(type(raw) is list and bool(raw),'e480_candidate_coordinate_structure')
    values=[]
    for item in raw:
        require(type(item) is list and len(item)==2 and all(type(x) is int for x in item),'e480_coordinate_pair_type')
        lo, extent=item
        require(0<=lo and extent>0 and lo+extent<=text_length,'e480_coordinate_bounds')
        values.append((lo,extent))
    require(len(set(values))==len(values),'e480_duplicate_coordinates')
    return tuple(values)


def quote(inventory,selected):
    return ' '.join(inventory[i].strip() for i in selected)


def map_author_answer(*, paragraph, qa, original_question, registered_supports):
    """Verify candidate bytes, immutable question identity, and exact author offsets."""
    require(type(paragraph) is dict and type(paragraph.get('context')) is str and paragraph['context'].strip() and
            type(qa) is dict and qa.get('question')==original_question and type(original_question) is str and original_question.strip(),
            'e480_original_paragraph_and_question_identity')
    text=paragraph['context']
    candidates=coordinates(paragraph.get('sent_starts'),len(text))
    require(all(lo+n<=next_lo for (lo,n),(next_lo,_) in zip(candidates[:-1],candidates[1:])),
            'e480_original_inventory_coordinate_order')
    inventory=tuple(text[lo:lo+n] for lo,n in candidates)
    require(all(s.strip() for s in inventory),'e480_blank_original_candidate')
    require(qa.get('is_impossible') is False and type(qa.get('answers')) is list and len(qa['answers'])==1,
            'e480_single_positive_author_answer_required')
    answer=qa['answers'][0]
    require(type(answer) is dict and type(answer.get('text')) is str and
            bool(normalize(answer['text'])) and 'answer_start' in answer,'e480_original_answer_record_shape')
    mapped=coordinates(answer.get('answer_starts'),len(text))
    index={p:i for i,p in enumerate(candidates)}
    require(set(mapped)<=set(index),'e480_nonexistent_exact_author_span')
    by_source=tuple(sorted(index[p] for p in mapped))
    require(tuple(registered_supports)==by_source,'e480_sealed_E466_labels_do_not_rejoin')
    copy=quote(inventory,by_source)
    return OriginalAnswer(answer['text'],inventory,candidates,by_source,type(answer['answer_start']).__name__,
        copy==answer['text'],normalize(copy)==normalize(answer['text']),
        all(a+1==b for a,b in zip(by_source[:-1],by_source[1:])))


def stable(tag, opaque, *values):
    data=json.dumps([STUDY,tag,opaque,*values],ensure_ascii=True,separators=(',',':')).encode('ascii')
    return sha256(data).hexdigest()


def contains_tokens(long, short):
    return bool(short) and len(short)<=len(long) and any(long[i:i+len(short)]==short for i in range(len(long)-len(short)+1))


def lexically_distinct_pool(answer, twin_union):
    tokens=[tuple(normalize(s).split()) for s in answer.inventory]
    protected=[tokens[i] for i in twin_union]
    require(all(protected),'e480_blank_normalized_positive_piece')
    return tuple(i for i,row in enumerate(tokens) if i not in twin_union and row and
           all(not contains_tokens(row,positive) and not contains_tokens(positive,row) for positive in protected))


def match_per_slot(support, pool, lengths, opaque):
    """Deterministic augmenting-path matching, one original same-bin donor per positive."""
    width=len(lengths)
    band=lambda i:min(4,5*i//width)
    candidates={s:sorted((j for j in pool if band(j)==band(s) and abs(lengths[j]-lengths[s])<=max(2,lengths[s]//4)),
                        key=lambda j:(stable('sham-donor',opaque,s,j),j)) for s in support}
    assignment={}
    def augment(s,seen):
        for option in candidates[s]:
            if option in seen:
                continue
            seen.add(option)
            if option not in assignment or augment(assignment[option],seen):
                assignment[option]=s
                return True
        return False
    priority=sorted(support,key=lambda s:(len(candidates[s]),stable('sham-positive-order',opaque,s),s))
    for s in priority:
        if not augment(s,set()):
            return None
    return {s:k for k,s in assignment.items()}


def design_oracle_sham(answer,twin_support,fragment_token_lengths,question_and_template_tokens,author_answer_tokens,opaque_endpoint):
    width=len(answer.inventory)
    require(len(fragment_token_lengths)==width and all(type(z) is int and z>0 for z in fragment_token_lengths)
            and type(question_and_template_tokens) is int and question_and_template_tokens>0 and
            type(author_answer_tokens) is int and author_answer_tokens>0,'e480_protected_token_geometry')
    require(twin_support and all(type(k) is int and 0<=k<width for k in twin_support),
            'e480_counterpart_support_coordinates')
    if normalize(answer.author_answer)==ABSTAIN:
        return None,'reference_equals_reserved_abstention'
    if not answer.normalized_source_order_reconstruction:
        return None,'reference_source_copy_mismatch'
    if width<WIDTH or len(answer.support)>WIDTH:
        return None,'all_support_does_not_fit_at_five'
    largest=question_and_template_tokens+sum(sorted(fragment_token_lengths,reverse=True)[:WIDTH])
    if largest>PROMPT_CAP:
        return None,'any_retrieved_top_five_prompt_over_width'
    if author_answer_tokens>GENERATION_CAP:
        return None,'author_answer_over_generation_cap'
    union=set(answer.support)|set(twin_support)
    if not all(normalize(answer.inventory[i]) for i in union):
        return None,'empty_normalized_original_support_piece'
    pool=lexically_distinct_pool(answer,union)
    if len(pool)<WIDTH:
        return None,'outside_union_lexically_distinct_capacity'
    matched=match_per_slot(answer.support,pool,fragment_token_lengths,opaque_endpoint)
    if matched is None:
        return None,'injective_position_length_match_not_possible'
    donor_set=set(matched.values())
    filler=tuple(sorted(set(pool)-donor_set,key=lambda k:(stable('paired-filler',opaque_endpoint,k),k))[:WIDTH-len(answer.support)])
    oracle=tuple(sorted(set(answer.support)|set(filler)))
    sham=tuple(sorted(donor_set|set(filler)))
    require(len(oracle)==len(sham)==WIDTH and set(sham).isdisjoint(union) and set(oracle)&set(sham)==set(filler),
            'e480_exact_shared_filler_five_control_identity')
    oracle_cost=sum(fragment_token_lengths[k] for k in oracle)
    sham_cost=sum(fragment_token_lengths[k] for k in sham)
    if abs(oracle_cost-sham_cost)>max(8,oracle_cost//10):
        return None,'paired_total_evidence_length_balance'
    bucket=next(i for i in (256,512,1024,2048) if largest<=i)
    return {'oracle':oracle,'sham':sham,'filler':tuple(sorted(filler)),'gold_to_sham':tuple(sorted(matched.items())),
            'physical_prompt_bucket':bucket,'largest_possible_prompt':largest,
            'paired_evidence_fragment_tokens':(oracle_cost,sham_cost)},'admitted'


def four_carriers(*, original_question, inventory, controls, frozen_rank):
    """No gold fields enter rendered logical requests. Mode key is bookkeeping only."""
    require(controls is not None and len(inventory)>=WIDTH and tuple(sorted(frozen_rank))==tuple(range(len(inventory)))
            and len(frozen_rank)==len(inventory) and isinstance(original_question,str) and original_question.strip(),
            'e480_original_complete_stable_rank_identity')
    for label in ('oracle','sham'):
        keys=controls[label]
        require(len(keys)==WIDTH and tuple(sorted(set(keys)))==keys and
                all(type(i) is int and 0<=i<len(inventory) for i in keys),'e480_frozen_control_row_coordinate_schema')
    ranked=tuple(sorted(frozen_rank[:WIDTH]))
    return {mode:{'question':original_question,'evidence':tuple(inventory[i] for i in selected)}
            for mode,selected in (('retrieved5',ranked),('oracle5',controls['oracle']),('sham5',controls['sham']),('question-only',()))}
