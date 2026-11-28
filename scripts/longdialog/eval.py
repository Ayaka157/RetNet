"""Free-generation paired long-dialogue diagnostics. No answer enters the prompt."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from retnet.chat import system_prefix, turn_prefix

ARMS=('full','last-2k-turn-boundary','oracle')
STOPS=('\n用户：','\n助手：','\n用户:','\n助手:')

def validate_rubric(rubric, case_id):
    if not isinstance(rubric,dict) or not all(k in rubric for k in ('required','forbidden','alternatives')):
        raise ValueError(f'{case_id}: rubric requires required, forbidden and alternatives')
    for key in ('required','forbidden','alternatives'):
        value=rubric[key]
        if not isinstance(value,list) or any(not isinstance(x,str) or not x.strip() for x in value):
            raise ValueError(f'{case_id}: rubric {key} must be a list of nonempty strings')
    if not any(rubric[k] for k in ('required','forbidden','alternatives')):
        raise ValueError(f'{case_id}: rubric has no checks')

def validate_cases(cases, require_pairs=False):
    ids=set(); groups=defaultdict(int)
    for c in cases:
        if not isinstance(c,dict): raise ValueError('case must be an object')
        case_id=c.get('id','<missing id>')
        if not isinstance(case_id,str) or not case_id.strip() or not isinstance(c.get('group_id'),str) or not c['group_id'].strip():
            raise ValueError(f'{case_id}: id and group_id must be nonempty strings')
        validate_rubric(c.get('rubric'),case_id)
        if not isinstance(c.get('metadata'),dict): raise ValueError(f'{case_id}: metadata must be an object')
        for field in ('messages','oracle_messages'):
            value=c.get(field)
            if not isinstance(value,list) or not value or any(not isinstance(m,dict) or m.get('role') not in ('system','user','assistant') or not isinstance(m.get('content'),str) or not m['content'].strip() for m in value):
                raise ValueError(f'{case_id}: invalid {field}')
            turns=value[1:] if value[0]['role']=='system' else value
            if len(turns)%2 != 1 or any(m['role'] != ('user' if i%2==0 else 'assistant') for i,m in enumerate(turns)):
                raise ValueError(f'{case_id}: invalid {field} role sequence')
        if not isinstance(c.get('evidence_message_indices'),list): raise ValueError(f'{case_id}: invalid evidence indices')
        if c['id'] in ids: raise ValueError('duplicate case id')
        ids.add(c['id']); groups[c['group_id']]+=1
        msgs=c['messages']
        if not msgs or msgs[-1]['role'] != 'user': raise ValueError('messages must end with user')
        if not c.get('evidence_message_indices') or not c.get('oracle_messages'): raise ValueError('missing oracle evidence')
        oracle=c['oracle_messages']
        if oracle[-1] != msgs[-1]: raise ValueError('oracle must end with the original query')
        cursor=0; selected=[]
        for item in oracle:
            while cursor < len(msgs) and msgs[cursor] != item: cursor+=1
            if cursor == len(msgs): raise ValueError('oracle must be a conversation subsequence')
            selected.append(cursor); cursor+=1
        if any(not isinstance(i,int) or i < 0 or i >= len(msgs)-1 or i not in selected for i in c['evidence_message_indices']):
            raise ValueError('oracle missing declared evidence')
    if require_pairs and any(n != 2 for n in groups.values()): raise ValueError('each group must contain two cases')

def encode_messages(tok, messages):
    msgs=list(messages); ids=[tok.bos_id]; system=None
    if msgs and msgs[0]['role']=='system': system=msgs.pop(0)['content']; ids.extend(tok.encode(system_prefix(system)))
    if len(msgs)%2 != 1: raise ValueError('conversation must have complete pairs and final user')
    for i in range(0,len(msgs),2):
        if msgs[i]['role'] != 'user': raise ValueError('expected user')
        ids.extend(tok.encode(turn_prefix(msgs[i]['content'], first=(i==0 and system is None))))
        if i+1<len(msgs):
            if msgs[i+1]['role'] != 'assistant': raise ValueError('expected assistant')
            ids.extend(tok.encode(msgs[i+1]['content']))
    return ids

def arm_messages(case, tok, arm, budget):
    msgs=case['messages']
    if arm=='oracle': msgs=case['oracle_messages']
    elif arm=='last-2k-turn-boundary':
        system=msgs[:1] if msgs[0]['role']=='system' else []
        history=msgs[len(system):-1]; final=msgs[-1:]
        if len(history)%2: raise ValueError('incomplete turns')
        while history and len(encode_messages(tok,system+history+final)) > budget: history=history[2:]
        msgs=system+history+final
    ids=encode_messages(tok,msgs)
    if len(ids)>budget: raise ValueError(f'{arm} prompt exceeds budget ({len(ids)} > {budget})')
    return msgs,ids

def check_content(text,rubric):
    validate_rubric(rubric,'<rubric>')
    required={x:x in text for x in rubric.get('required',[])}
    forbidden={x:x in text for x in rubric.get('forbidden',[])}
    alternatives=rubric.get('alternatives',[])
    alt_ok=not alternatives or any(x in text for x in alternatives)
    return {'required':required,'forbidden':forbidden,'alternatives':alternatives,'alternatives_passed':alt_ok,
            'passed':all(required.values()) and not any(forbidden.values()) and alt_ok}

def evaluate_case(case,tok,decoder,*,context_tokens,max_new_tokens,short_tokens=2048,model_info=None,decoding=None):
    validate_cases([case])
    if max_new_tokens<=0 or context_tokens<=max_new_tokens: raise ValueError('invalid token budget')
    budget=context_tokens-max_new_tokens; result=[]
    # Prepare all arms first to prevent partial results on overflow.
    prepared=[arm_messages(case,tok,arm,min(short_tokens,budget) if arm==ARMS[1] else budget) for arm in ARMS]
    for arm,(msgs,ids) in zip(ARMS,prepared):
        gen=decoder(ids,max_new_tokens=max_new_tokens)
        raw=list(gen['token_ids']); raw_text=tok.decode(raw,skip_special_tokens=False)
        cuts=[raw_text.find(s) for s in STOPS if s in raw_text]
        cut=min(cuts) if cuts else None
        prediction=raw_text[:cut] if cut is not None else raw_text
        checks=check_content(prediction,case['rubric'])
        result.append({'id':case['id'],'group_id':case['group_id'],'arm':arm,
                       'prompt_tokens':len(ids),'prompt_messages':msgs,'prompt_token_ids':ids,
                       'prediction':prediction,'raw_prediction':raw_text,'raw_token_ids':raw,
                       'checks':checks,'passed':checks['passed'],
                       'stop_reason':'turn_boundary' if cut is not None else gen['stop_reason'],
                       'prompt_truncated':len(msgs)<len(case['messages']),
                       'context_tokens':context_tokens,'max_new_tokens':max_new_tokens,
                       'metadata':case.get('metadata',{}),
                       'model':model_info or {},'decoding':decoding or {}})
    return result

def cluster_delta(rows,arm_a,arm_b,draws):
    by=defaultdict(lambda:defaultdict(list))
    for r in rows: by[r['group_id']][r['arm']].append(float(r['passed']))
    keyed=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if 'id' in r: keyed[r['group_id']][r['arm']].append(r['id'])
    values=[]
    for group in draws:
        a,b=by[group][arm_a],by[group][arm_b]
        if not a or len(a)!=len(b): raise ValueError('unpaired group arms')
        if group in keyed and (sorted(keyed[group][arm_a]) != sorted(keyed[group][arm_b]) or len(set(keyed[group][arm_a])) != len(a)):
            raise ValueError('unpaired case IDs')
        values.append(sum(a)/len(a)-sum(b)/len(b))
    if not values: raise ValueError('no groups')
    return sum(values)/len(values)

def bootstrap(rows,arm_a,arm_b,*,samples=2000,seed=42):
    if samples<1: raise ValueError('samples must be positive')
    groups=sorted({r['group_id'] for r in rows}); rng=random.Random(seed)
    estimate=cluster_delta(rows,arm_a,arm_b,groups)
    vals=sorted(cluster_delta(rows,arm_a,arm_b,[rng.choice(groups) for _ in groups]) for _ in range(samples))
    return {'arm_a':arm_a,'arm_b':arm_b,'difference':estimate,'ci_95':[vals[int(.025*(samples-1))],vals[int(.975*(samples-1))]],'groups':len(groups),'samples':samples,'seed':seed}

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def load_model(model_dir,device,dtype='fp32'):
    if dtype != 'fp32': raise ValueError(f'{dtype} decoding is disabled pending precision verification')
    import torch
    from retnet_hf import RetNetForCausalLM
    # Keep every tensor and activation fp32 until lower-precision recurrence is verified.
    m=RetNetForCausalLM.from_pretrained(str(model_dir),dtype=torch.float32)
    m.config.mode='chunkwise'; m.config.chunk_size=128
    return m.to(device).eval()

def read_cases(path):
    # JSONL records use newline bytes; Unicode U+2028/U+2029 remain string content.
    with Path(path).open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True); p.add_argument('--output',required=True)
    p.add_argument('--model',required=True); p.add_argument('--tokenizer',required=True)
    p.add_argument('--device',default='cpu',help='CPU by default; explicitly select CUDA if desired')
    p.add_argument('--dtype',choices=['fp32'],default='fp32',help='compute dtype; lower precision is not yet validated')
    p.add_argument('--context-tokens',type=int,default=8192); p.add_argument('--max-new-tokens',type=int,default=128)
    p.add_argument('--short-tokens',type=int,default=2048); p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    import torch
    from retnet.tokenizer import BPETokenizer
    cases=read_cases(args.cases)
    validate_cases(cases,require_pairs=True)
    tok=BPETokenizer.load(args.tokenizer); model=load_model(args.model,args.device,args.dtype)
    weights=sorted(Path(args.model).glob('*.safetensors'))
    info={'path':str(Path(args.model).resolve()),'weights_sha256':{f.name:sha256(f) for f in weights},
          'config_sha256':sha256(Path(args.model)/'config.json'),'tokenizer_sha256':sha256(args.tokenizer),'device':args.device,'compute_dtype':str(next(model.parameters()).dtype)}
    decoding={'temperature':0,'top_k':None,'top_p':None,'repetition_penalty':1.0,'no_repeat_ngram_size':0,'seed':args.seed}
    def decode(ids,*,max_new_tokens):
        produced=[]; stopped=False
        def on_token(t):
            nonlocal stopped
            produced.append(t); stopped=any(s in tok.decode(produced,skip_special_tokens=False) for s in STOPS)
            return stopped
        with torch.inference_mode():
            model.generate(torch.tensor([ids],device=args.device),max_new_tokens=max_new_tokens,
                temperature=0,top_k=None,top_p=None,repetition_penalty=1.0,no_repeat_ngram_size=0,
                eos_id=tok.eos_id,device=args.device,on_token=on_token)
        return {'token_ids':produced,'stop_reason':'turn_boundary' if stopped else ('max_new_tokens' if len(produced)==max_new_tokens else 'eos')}
    rows=[]
    for case in cases: rows.extend(evaluate_case(case,tok,decode,context_tokens=args.context_tokens,max_new_tokens=args.max_new_tokens,short_tokens=args.short_tokens,model_info=info,decoding=decoding))
    summary=[bootstrap(rows,'full',arm,seed=args.seed) for arm in ARMS[1:]]
    with Path(args.output).open('x',encoding='utf-8',newline='\n') as f:
        json.dump({'items':rows,'paired_cluster_bootstrap':summary,'cases_sha256':sha256(args.cases)},f,ensure_ascii=False,indent=2)

if __name__=='__main__': main()
