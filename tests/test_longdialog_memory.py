import pytest

from scripts.longdialog.build_memory import build_record


class TinyTokenizer:
    bos_id, eos_id, pad_id = 1, 2, 0
    def encode(self, text):
        return [ord(c) + 10 for c in text]


def test_current_state_drives_answer_and_preserves_unchanged_values():
    r = build_record('train', 19, 0, 900, TinyTokenizer())
    state = dict(r['initial_state'])
    for change in r['transitions']:
        assert state[change['key']] == change['old']
        state[change['key']] = change['new']
    assert state == r['final_state']
    assert state[r['query_key']] in r['messages'][-1]['content']
    assert r['messages'][r['evidence_indices'][-1]]['role'] == 'user'
    assert state['budget'] == r['initial_state']['budget']
    assert state['name'] != r['initial_state']['name']


def test_unknown_answer_does_not_invent_fact():
    r = build_record('train', 19, 10, 900, TinyTokenizer())
    assert r['query_key'] == 'transport'
    assert r['final_state']['transport'] is None
    assert '没有' in r['messages'][-1]['content'] or '未知' in r['messages'][-1]['content']


def test_determinism_counterfactuals_and_split_separation():
    r = build_record('train', 7, 0, 900, TinyTokenizer())
    assert r == build_record('train', 7, 0, 900, TinyTokenizer())
    counterpart = build_record('train', 7, 1, 900, TinyTokenizer())
    assert r['group_id'] == counterpart['group_id']
    assert r['final_state'] != counterpart['final_state']
    d = build_record('dev', 7, 0, 900, TinyTokenizer())
    e = build_record('final', 7, 0, 900, TinyTokenizer())
    assert len({r['group_id'], d['group_id'], e['group_id']}) == 3
    assert len({r['template_family'], d['template_family'], e['template_family']}) == 3
    assert len({r['initial_state']['name'], d['initial_state']['name'], e['initial_state']['name']}) == 3


def test_token_budget_keeps_complete_evidence_and_answer():
    from scripts.longdialog.data import pack_conversation
    r = build_record('train', 9, 2, 500, TinyTokenizer())
    packed = pack_conversation(r, TinyTokenizer(), 499)
    assert packed['metadata']['valid_positions'] <= 500
    assert not packed['metadata']['prefix_truncated']
    assert all(0 <= i < len(r['messages']) - 2 for i in r['evidence_indices'])
    with pytest.raises(ValueError, match='fit'):
        build_record('train', 9, 2, 10, TinyTokenizer())


def test_budget_correction_and_latest_update_reference():
    r = build_record('train', 3, 4, 900, TinyTokenizer())
    updates = [x for x in r['transitions'] if x['key'] == 'budget']
    assert updates and r['final_state']['budget'] != r['initial_state']['budget']
    assert r['final_state']['budget'] in r['messages'][-1]['content']
    assert r['initial_state']['budget'] not in r['messages'][-1]['content']


def test_split_pools_never_share_updated_budget_or_dates():
    records = {split: [build_record(split, 1, 2*i, 500, TinyTokenizer()) for i in range(20)]
               for split in ('train', 'dev', 'final')}
    for key in ('name', 'destination', 'budget', 'date', 'preference'):
        pools = [{r[s][key] for r in records[split] for s in ('initial_state', 'final_state')}
                 for split in records]
        assert all(not pools[i] & pools[j] for i in range(3) for j in range(i+1, 3)), key


def test_every_known_field_has_changed_and_unchanged_query():
    seen = {k: set() for k in ('name', 'destination', 'budget', 'date', 'preference')}
    for parent in range(24):
        r = build_record('train', 17, parent * 2, 700, TinyTokenizer())
        key = r['query_key']
        if key in seen:
            seen[key].add(r['initial_state'][key] != r['final_state'][key])
            if key == 'preference' and r['initial_state'][key] != r['final_state'][key]:
                assert r['final_state'][key] in r['messages'][-1]['content']
                assert r['initial_state'][key] not in r['messages'][-1]['content']
    assert all(states == {True, False} for states in seen.values())


def test_split_evidence_structures_and_sibling_fillers():
    records = [build_record(split, 42, 16, 2048, TinyTokenizer()) for split in ('train', 'dev', 'final')]
    def pattern(row, idx):
        from scripts.longdialog.build_memory import POOLS
        text = row['messages'][idx]['content']
        prefix = POOLS[row['split']]['lead' if idx == 0 else 'change']
        if text.startswith(prefix):
            text = text[len(prefix):]
        values = {v for state in (row['initial_state'], row['final_state']) for v in state.values() if v}
        for value in sorted(values, key=len, reverse=True):
            text = text.replace(value, '<VALUE>')
        return text
    for idx in (0, 2):
        assert len({pattern(row, idx) for row in records}) == 3
    for split in ('train', 'dev', 'final'):
        for parent in range(8, 20):
            a = build_record(split, 42, 2*parent, 700, TinyTokenizer())
            b = build_record(split, 42, 2*parent+1, 700, TinyTokenizer())
            assert a['messages'][4:-2] == b['messages'][4:-2]
