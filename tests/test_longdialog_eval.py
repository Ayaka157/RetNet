import pytest
from scripts.longdialog import eval as ev, build_eval

class Tok:
    bos_id=1
    eos_id=2
    def encode(self,s): return [ord(c)+10 for c in s]
    def decode(self,ids,skip_special_tokens=False): return ''.join(chr(i-10) for i in ids if i >= 10)

def test_cases_are_paired_and_split_by_family():
    datasets = {s: build_eval.build_cases(s, repeats=1, target_length=8000) for s in ('train','dev','final')}
    families = [{c['metadata']['family'] for c in cs} for cs in datasets.values()]
    assert all(not families[i] & families[j] for i in range(3) for j in range(i))
    for cases in datasets.values():
        assert len({c['id'] for c in cases}) == len(cases)
        assert all(c['reference_answer'] and c['oracle_messages'] and c['evidence_message_indices'] for c in cases)
        assert all(sum(x['group_id']==c['group_id'] for x in cases)==2 for c in cases)
        assert all(c['messages'][-1]['role']=='user' for c in cases)

def test_arms_have_same_generation_budget_and_no_gold_prompt():
    case=build_eval.build_cases('dev', repeats=1, target_length=100)[0]
    calls=[]
    def decoder(ids, max_new_tokens):
        calls.append((ids, max_new_tokens))
        return {'token_ids': Tok().encode('未知'), 'stop_reason':'eos'}
    rows=ev.evaluate_case(case, Tok(), decoder, context_tokens=10000, max_new_tokens=17, short_tokens=120)
    assert [x[1] for x in calls]==[17]*3
    assert all(case['reference_answer'] not in Tok().decode(ids) for ids,_ in calls)
    assert all(r['prompt_tokens'] == len(ids) for r,(ids,_) in zip(rows,calls))
    assert rows[1]['prompt_tokens'] <= 120
    assert all(r['prediction']=='未知' for r in rows)

def test_over_budget_is_rejected_instead_of_changing_generation_budget():
    case=build_eval.build_cases('dev', repeats=1, target_length=100)[0]
    with pytest.raises(ValueError, match='budget'):
        ev.evaluate_case(case, Tok(), lambda *a,**k: None, context_tokens=30, max_new_tokens=20, short_tokens=20)

def test_cluster_bootstrap_keeps_repeated_draws():
    rows=[{'group_id':'a','arm':'full','passed':1}, {'group_id':'a','arm':'oracle','passed':0}, {'group_id':'b','arm':'full','passed':0}, {'group_id':'b','arm':'oracle','passed':0}]
    assert ev.cluster_delta(rows, 'full', 'oracle', ['a','a','b']) == pytest.approx(2/3)
    assert ev.cluster_delta(rows, 'full', 'oracle', ['a','b','b']) == pytest.approx(1/3)

def test_duplicate_id_and_unpaired_groups_rejected():
    cases=build_eval.build_cases('dev', repeats=1, target_length=100)
    with pytest.raises(ValueError, match='duplicate'):
        ev.validate_cases([cases[0], cases[0]])
    with pytest.raises(ValueError, match='group'):
        ev.validate_cases([cases[0]], require_pairs=True)

def test_bootstrap_rejects_unmatched_case_ids():
    rows=[{'id':'x','group_id':'a','arm':'full','passed':1}, {'id':'y','group_id':'a','arm':'oracle','passed':0}]
    with pytest.raises(ValueError,match='unpaired'):
        ev.cluster_delta(rows,'full','oracle',['a'])

def test_oracle_must_use_actual_evidence_and_same_query():
    import copy
    case=copy.deepcopy(build_eval.build_cases('dev',1,100)[0])
    case['oracle_messages'][-1]['content']='暗中提示答案'
    with pytest.raises(ValueError,match='oracle'):
        ev.validate_cases([case])

def test_token_target_respects_real_prompt_budget_without_losing_evidence():
    tok=Tok()
    cases=build_eval.build_cases('final', repeats=1, target_tokens=300, tokenizer=tok)
    for case in cases:
        count=len(ev.encode_messages(tok,case['messages']))
        assert count <= 300
        assert count == case['metadata']['prompt_tokens']
        assert case['messages'][0] == case['oracle_messages'][0]
    with pytest.raises(ValueError,match='budget'):
        build_eval.build_cases('final', repeats=1, target_tokens=3, tokenizer=tok)

def test_repeated_identical_fixtures_do_not_create_fake_independent_groups():
    with pytest.raises(ValueError,match='repeats'):
        build_eval.build_cases('dev',repeats=2,target_length=100)

@pytest.mark.parametrize('rubric', [{}, {'required':'ABC','forbidden':[],'alternatives':[]}, {'required':[],'forbidden':[],'alternatives':[]}, {'required':[' '],'forbidden':[],'alternatives':[]}])
def test_bad_rubric_rejected_before_decoding(rubric):
    import copy
    case=copy.deepcopy(build_eval.build_cases('dev',1,100)[0]); case['rubric']=rubric
    calls=[]
    with pytest.raises(ValueError, match=case['id']):
        ev.evaluate_case(case,Tok(),lambda *a,**k: calls.append(1),context_tokens=1000,max_new_tokens=10)
    assert not calls

def test_counterfactual_recent_history_is_identical_at_tight_budget():
    tok=Tok()
    cases=build_eval.build_cases('final',target_tokens=300,tokenizer=tok)
    for first,second in zip(cases[::2],cases[1::2]):
        assert first['group_id']==second['group_id']
        assert first['messages'][1:]==second['messages'][1:]
        assert len(ev.encode_messages(tok,first['messages']))<=300
        assert len(ev.encode_messages(tok,second['messages']))<=300
        arm1=ev.arm_messages(first,tok,ev.ARMS[1],100)[0]
        arm2=ev.arm_messages(second,tok,ev.ARMS[1],100)[0]
        assert arm1==arm2

def test_actual_split_templates_are_distinct():
    sets=[]
    for split in ('train','dev','final'):
        cases=build_eval.build_cases(split,target_length=100)
        sets.append({(c['metadata']['scenario'],c['messages'][-1]['content']) for c in cases})
        assert all(c['metadata']['template_id'] for c in cases)
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))

def test_bf16_is_explicitly_blocked_before_loading():
    with pytest.raises(ValueError,match='bf16'):
        ev.load_model('does-not-exist','cpu',dtype='bf16')

def test_default_loaded_model_retains_fp32_scalar_recurrence(monkeypatch):
    import torch
    from retnet_hf import RetNetForCausalLM
    from retnet_hf.modeling_retnet import RetNetHFConfig, MultiScaleRetention
    class Mini(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.msr=MultiScaleRetention(RetNetHFConfig(d_model=8,num_heads=2,value_dim=8,num_layers=1)); self.config=type('C',(),{})()
            self.msr.gamma.fill_(0.99995)
    monkeypatch.setattr(RetNetForCausalLM,'from_pretrained',lambda *a,**k: Mini())
    model=ev.load_model('unused','cpu')
    q=torch.ones(1,2,1,4); k=torch.zeros_like(q); v=torch.zeros_like(q); state=torch.ones(1,2,4,4)
    _,out=model.msr._recurrent_retention(q,k,v,state)
    assert torch.allclose(out,torch.full_like(out,0.99995),atol=1e-7,rtol=0)

def test_split_distractor_templates_use_distinct_structures():
    patterns=[build_eval.DISTRACTORS[x] for x in ('train','dev','final')]
    assert len({p[0] for p in patterns})==3
    assert len({p[1] for p in patterns})==3

def test_invalid_message_sequence_rejected_before_decoder():
    import copy
    case=copy.deepcopy(build_eval.build_cases('dev',target_length=100)[0])
    case['messages'][1]['role']='user'; case['oracle_messages'][1]['role']='user'
    calls=[]
    with pytest.raises(ValueError,match=case['id']):
        ev.evaluate_case(case,Tok(),lambda *a,**k: calls.append(1),context_tokens=1000,max_new_tokens=10)
    assert not calls

def test_fact_and_topic_groups_use_independent_values():
    for split in ('train','dev','final'):
        cases=build_eval.build_cases(split,target_length=100)
        fact={c['metadata']['expected_state'] for c in cases if c['metadata']['scenario']=='fact'}
        topic={c['metadata']['expected_state'] for c in cases if c['metadata']['scenario']=='topic_return'}
        assert not fact & topic
def test_jsonl_loader_preserves_unicode_line_separator(tmp_path):
    import json
    from scripts.longdialog.eval import read_cases

    row = {'id': 'unicode-line', 'messages': [{'role': 'user', 'content': '第一段\u2028第二段'}]}
    source = tmp_path / 'cases.jsonl'
    source.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
    assert read_cases(source) == [row]

