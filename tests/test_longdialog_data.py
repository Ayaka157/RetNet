import pytest

from scripts.longdialog.data import normalize_record, split_group, pack_conversation


class TinyTokenizer:
    bos_id, eos_id, pad_id = 1, 2, 0
    def encode(self, text):
        return [ord(c) + 10 for c in text]


def record(group='parent', objective='dialogue'):
    return {'id': 'child', 'group_id': group, 'source': 'test', 'objective': objective,
            'messages': [{'role': 'user', 'content': 'evidence'},
                         {'role': 'assistant', 'content': 'first'},
                         {'role': 'user', 'content': 'question'},
                         {'role': 'assistant', 'content': 'answer'}]}


def test_normalize_complete_originals_and_parent_identity():
    raw = {'id': 'translation', 'parent_id': 'parent', 'conversation': [
        {'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'},
        {'role': 'user', 'content': 'c'}, {'role': 'assistant', 'content': 'd'}]}
    item = normalize_record(raw, source='wildchat')
    assert item['group_id'] == 'parent'
    assert len(item['messages']) == 4
    assert split_group(item['group_id'], 42) == split_group('parent', 42)
    share = normalize_record({'id': 's', 'conversations': [
        {'from': 'human', 'value': 'a'}, {'from': 'gpt', 'value': 'b'}]}, source='sharegpt')
    assert [m['role'] for m in share['messages']] == ['user', 'assistant']


def test_pack_preserves_one_conversation_and_shifted_target_codes():
    a = pack_conversation(record(), TinyTokenizer(), 150)
    b = pack_conversation(record('other'), TinyTokenizer(), 150)
    assert a['metadata']['group_id'] == 'parent'
    assert b['metadata']['group_id'] == 'other'
    assert a['metadata']['assistant_turns'] == 2
    ids, codes = a['ids'], a['wcode']
    assert len(ids) == len(codes) == 151
    first_answer = ids.index(ord('f') + 10)
    assert codes[first_answer] == 1
    assert codes[first_answer - 1] == 2
    assert codes[first_answer:][0] == codes[1:][first_answer - 1]
    assert all(code == 0 for code in codes[a['metadata']['valid_positions']:])


def test_overlong_dialogue_only_keeps_complete_first_prefix():
    full = pack_conversation(record(), TinyTokenizer(), 150)
    first_end = full['metadata']['assistant_end_positions'][0]
    short = pack_conversation(record(), TinyTokenizer(), first_end - 1)
    assert short['metadata']['assistant_turns'] == 1
    assert short['ids'][:first_end] == full['ids'][:first_end]
    with pytest.raises(ValueError, match='first'):
        pack_conversation(record(), TinyTokenizer(), first_end - 2)


def test_memory_preserves_evidence_and_answer_or_rejects():
    full = pack_conversation(record(objective='memory'), TinyTokenizer(), 150)
    ends = full['metadata']['assistant_end_positions']
    assert all(c == 2 for c in full['wcode'][1:ends[0]])
    assert 4 in full['wcode'][ends[0]:full['metadata']['valid_positions']]
    with pytest.raises(ValueError, match='memory'):
        pack_conversation(record(objective='memory'), TinyTokenizer(), ends[0] - 1)


def test_export_split_rows_and_refuse_overwrite(tmp_path):
    import json
    import numpy as np
    from scripts.longdialog.prepare import export_records
    input_path = tmp_path / 'input.jsonl'
    items = [record(), {**record('other'), 'id': 'second'}]
    items[1]['messages'][0]['content'] = 'different evidence'
    input_path.write_text(''.join(json.dumps(x) + '\n' for x in items), encoding='utf-8')
    tokenizer_path = tmp_path / 'tokenizer.json'
    tokenizer_path.write_text('tiny', encoding='utf-8')
    out = tmp_path / 'pack'
    manifest = export_records([input_path], out, TinyTokenizer(), tokenizer_path, 150, 42)
    assert manifest['rows'] == 2
    all_metadata = []
    for split in ('train', 'val', 'eval'):
        ids = np.load(out / f'{split}.ids.npy')
        codes = np.load(out / f'{split}.wcode.npy')
        rows = [json.loads(line) for line in (out / f'{split}.rows.jsonl').read_text(encoding='utf-8').splitlines()]
        assert ids.shape == codes.shape == (len(rows), 151)
        assert all(r['split'] == split and split_group(r['group_id'], 42) == split for r in rows)
        all_metadata.extend(rows)
    assert {r['group_id'] for r in all_metadata} == {'parent', 'other'}
    with pytest.raises(FileExistsError):
        export_records([input_path], out, TinyTokenizer(), tokenizer_path, 150, 42)


def test_shareai_pair_list_is_expanded():
    item = normalize_record({'conversation_id': 'original', 'category': 'test',
                             'conversation': [{'human': 'one', 'assistant': 'two'},
                                              {'human': 'three', 'assistant': 'four'}]}, source='shareai')
    assert item['group_id'] == 'original'
    assert [m['content'] for m in item['messages']] == ['one', 'two', 'three', 'four']


@pytest.mark.parametrize('same_identity', [True, False])
def test_conflicting_groups_across_files_fail_without_output(tmp_path, same_identity):
    import json
    from scripts.longdialog.prepare import export_records
    a = record('0')
    b = {**record('70'), 'id': 'child' if same_identity else 'other'}
    if same_identity:
        b['messages'] = [{'role': 'user', 'content': 'different'}, {'role': 'assistant', 'content': 'reply'}]
    paths = [tmp_path / 'a.jsonl', tmp_path / 'b.jsonl']
    for p, item in zip(paths, (a, b)):
        p.write_text(json.dumps(item), encoding='utf-8')
    tok = tmp_path / 'tok'; tok.write_text('x')
    with pytest.raises(ValueError, match='group'):
        export_records(paths, tmp_path / 'out', TinyTokenizer(), tok, 150, 42)
    assert not (tmp_path / 'out').exists()


def test_invalid_config_and_empty_export_fail_before_writing(tmp_path):
    import json
    from scripts.longdialog.prepare import export_records
    inp = tmp_path / 'a'; inp.write_text(json.dumps(record()), encoding='utf-8')
    tok = tmp_path / 'tok'; tok.write_text('x')
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='seq_len'):
        export_records([inp], out, TinyTokenizer(), tok, 0, 42)
    assert not out.exists()
    inp.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='no accepted'):
        export_records([inp], out, TinyTokenizer(), tok, 128, 42)
    assert not out.exists()


def test_duplicate_rows_are_deduplicated_and_export_memory_is_bounded(tmp_path):
    import json
    import tracemalloc
    from scripts.longdialog.prepare import export_records
    inp = tmp_path / 'a'
    with inp.open('w', encoding='utf-8') as f:
        for i in range(200):
            x = record(str(i)); x['id'] = str(i); x['messages'][0]['content'] = str(i)
            f.write(json.dumps(x) + '\n')
        f.write(json.dumps(x) + '\n')
    tok = tmp_path / 'tok'; tok.write_text('x')
    tracemalloc.start()
    try:
        result = export_records([inp], tmp_path / 'out', TinyTokenizer(), tok, 8192, 42)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result['rows'] == 200 and result['duplicates'] == 1
    assert peak < 8_000_000, f'Python allocation peak was {peak}'
