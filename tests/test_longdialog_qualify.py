import json

import pytest

from scripts.longdialog.qualify import compile_inventory


class TinyTokenizer:
    bos_id, eos_id, pad_id = 1, 2, 0

    def encode(self, text):
        return [ord(c) + 10 for c in text]


def _record(ident, group, split):
    return {
        'id': ident, 'group_id': group, 'source': 'fixture', 'objective': 'dialogue',
        'messages': [{'role': 'user', 'content': f'question {ident}'},
                     {'role': 'assistant', 'content': f'answer {ident}'},
                     {'role': 'user', 'content': f'follow up {ident}'},
                     {'role': 'assistant', 'content': f'reply {ident}'}],
        'qualification': 'qualified', 'pilot_split': split,
        'quality_review': {'reason': 'Both complete turns answer the visible requests.'},
        'source_provenance': {'source_snapshot': 'fixture.json', 'row': ident},
        'rights_status': 'fixture-only',
    }


def test_compiler_writes_disjoint_reviewed_groups_and_counts(tmp_path):
    source = tmp_path / 'reviewed.jsonl'
    source.write_text('\n'.join(json.dumps(r) for r in (
        _record('train-1', 'parent-train', 'train'),
        _record('eval-1', 'parent-eval', 'eval'))), encoding='utf-8')
    tok = tmp_path / 'tokenizer.json'
    tok.write_text('fixture tokenizer')
    output = tmp_path / 'qualified'

    manifest = compile_inventory(source, output, TinyTokenizer(), tok, 100)

    train = [json.loads(line) for line in (output / 'qualified_train.jsonl').read_text(encoding='utf-8').splitlines()]
    evaluation = [json.loads(line) for line in (output / 'qualified_eval.jsonl').read_text(encoding='utf-8').splitlines()]
    assert {r['group_id'] for r in train}.isdisjoint({r['group_id'] for r in evaluation})
    assert manifest['counts']['train']['parent_groups'] == 1
    assert manifest['counts']['eval']['parent_groups'] == 1
    assert train[0]['qualified_counts']['supervised_tokens'] > 0


def test_compiler_rejects_parent_leakage(tmp_path):
    source = tmp_path / 'reviewed.jsonl'
    source.write_text('\n'.join(json.dumps(r) for r in (
        _record('same-a', 'same-parent', 'train'),
        _record('same-b', 'same-parent', 'eval'))), encoding='utf-8')
    tok = tmp_path / 'tokenizer.json'
    tok.write_text('fixture tokenizer')

    with pytest.raises(ValueError, match='parent group appears in both'):
        compile_inventory(source, tmp_path / 'qualified', TinyTokenizer(), tok, 100)


def test_compiler_rejects_historical_training_parent_in_heldout(tmp_path):
    source = tmp_path / 'reviewed.jsonl'
    source.write_text('\n'.join(json.dumps(r) for r in (
        _record('train-current', 'fresh-train', 'train'),
        _record('eval-old', 'historic-train-parent', 'eval'))), encoding='utf-8')
    tok = tmp_path / 'tokenizer.json'
    tok.write_text('fixture tokenizer')

    with pytest.raises(ValueError, match='previously appeared in training'):
        compile_inventory(source, tmp_path / 'qualified', TinyTokenizer(), tok, 100,
                          historical_train_groups={'historic-train-parent'})


def test_compiler_requires_review_and_source_rights(tmp_path):
    item = _record('train-1', 'parent-train', 'train')
    item.pop('rights_status')
    source = tmp_path / 'reviewed.jsonl'
    source.write_text(json.dumps(item), encoding='utf-8')
    tok = tmp_path / 'tokenizer.json'
    tok.write_text('fixture tokenizer')

    with pytest.raises(ValueError, match='no reviewed records admitted'):
        compile_inventory(source, tmp_path / 'qualified', TinyTokenizer(), tok, 100)


def test_exact_duplicate_content_cannot_be_split_as_independent_parents(tmp_path):
    one = _record('train-1', 'parent-train', 'train')
    two = _record('eval-1', 'parent-eval', 'eval')
    two['messages'] = one['messages']
    source = tmp_path / 'reviewed.jsonl'
    source.write_text('\n'.join(json.dumps(r) for r in (one, two)), encoding='utf-8')
    tok = tmp_path / 'tokenizer.json'
    tok.write_text('fixture tokenizer')

    with pytest.raises(ValueError, match='exact duplicate content assigned'):
        compile_inventory(source, tmp_path / 'qualified', TinyTokenizer(), tok, 100)
