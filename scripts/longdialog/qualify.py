"""Compile semantically reviewed, provenance-pinned short dialogue records.

This is an inventory gate, not a raw-length filter. Every admitted record must
carry a human review decision, source provenance, rights status and an explicit
parent-level pilot split. The output remains a diagnostic pack unless a later
review establishes broader source and quality coverage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np

from .data import normalize_record, pack_conversation


class QualificationIntegrityError(ValueError):
    """Fatal parent/duplicate leakage that must not become a row rejection."""


def _digest_messages(messages):
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON: {exc}') from exc


def compile_inventory(reviewed_path, output_dir, tokenizer, tokenizer_path,
                      seq_len, *, overwrite=False, historical_train_groups=()):
    """Write reviewed train/eval JSONL and an inventory manifest.

    Input is JSONL of complete records accepted by semantic review, plus:
      - ``pilot_split``: ``train`` or ``eval`` (assigned by parent group)
      - ``quality_review``: nonempty human review rationale
      - ``source_provenance``: source revision/snapshot and original row/id
      - ``rights_status``: recorded source reuse assessment

    Parent grouping and source review are intentionally explicit: this function
    never guesses translation, prefix, or semantic near-duplicate relationships.
    """
    if not isinstance(seq_len, int) or isinstance(seq_len, bool) or seq_len <= 0:
        raise ValueError('seq_len must be a positive integer')
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not overwrite)):
        raise FileExistsError(f'output directory is nonempty: {output}')
    dests = [output / f'qualified_{s}.jsonl' for s in ('train', 'eval')]
    dests += [output / 'manifest.json', output / 'rejected.jsonl']
    if {Path(reviewed_path).resolve(), Path(tokenizer_path).resolve()} & {p.resolve() for p in dests}:
        raise ValueError('input or tokenizer would be overwritten')

    historical_train_groups = {str(group) for group in historical_train_groups}
    entries, rejects = [], []
    seen_id, group_split, content_group = {}, {}, {}
    for line_no, raw in _read_jsonl(reviewed_path):
        try:
            item = normalize_record(raw)
            if raw.get('qualification') not in ('debug-pilot-qualified', 'qualified'):
                raise ValueError('missing accepted qualification verdict')
            split = raw.get('pilot_split')
            if split not in ('train', 'eval'):
                raise ValueError('pilot_split must be train or eval')
            if split == 'eval' and item['group_id'] in historical_train_groups:
                raise QualificationIntegrityError(
                    f'heldout parent previously appeared in training: {item["group_id"]}')
            review = raw.get('quality_review')
            if not isinstance(review, dict) or not str(review.get('reason', '')).strip():
                raise ValueError('quality_review.reason is required')
            provenance = raw.get('source_provenance')
            if not isinstance(provenance, dict) or not provenance.get('source_snapshot'):
                raise ValueError('source_provenance.source_snapshot is required')
            if not raw.get('rights_status'):
                raise ValueError('rights_status is required')
            if re.search(r'screenshot|Temp_Conversations', json.dumps(provenance), re.I):
                raise ValueError('user screenshot conversations are excluded')
            previous_split = group_split.setdefault(item['group_id'], split)
            if previous_split != split:
                raise QualificationIntegrityError(
                    f'parent group appears in both splits: {item["group_id"]}')
            digest = _digest_messages(item['messages'])
            previous_group = content_group.setdefault(digest, item['group_id'])
            if previous_group != item['group_id']:
                raise QualificationIntegrityError(
                    'exact duplicate content assigned to different parent groups')
            previous_digest = seen_id.setdefault((item['source'], item['id']), digest)
            if previous_digest != digest:
                raise QualificationIntegrityError(
                    f'conflicting content for source/id {item["source"]}/{item["id"]}')
            if previous_digest == digest and any(
                    e['record']['source'] == item['source'] and e['record']['id'] == item['id']
                    for e in entries):
                raise QualificationIntegrityError('duplicate source/id record')
            packed = pack_conversation(item, tokenizer, seq_len)
            meta = packed['metadata']
            if meta['prefix_truncated']:
                # Prefixes are permitted only at complete assistant-turn boundaries;
                # retain the explicit fact in the exported audit row.
                pass
            record = {**item,
                      'pilot_split': split,
                      'qualification': raw['qualification'],
                      'quality_review': review,
                      'source_provenance': provenance,
                      'rights_status': raw['rights_status'],
                      'qualified_counts': {
                          'valid_positions': meta['valid_positions'],
                          'supervised_tokens': sum(c in (1, 4) for c in packed['wcode'][:meta['valid_positions']]),
                          'assistant_turns': meta['assistant_turns'],
                          'original_assistant_turns': meta['original_assistant_turns'],
                          'prefix_truncated': meta['prefix_truncated']}}
            entries.append({'record': record, 'group_id': item['group_id'], 'split': split,
                            'counts': record['qualified_counts'], 'digest': digest,
                            'packed': packed})
        except QualificationIntegrityError:
            raise
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            rejects.append({'line': line_no, 'id': raw.get('id'), 'reason': str(exc)})

    if not entries:
        raise ValueError(f'no reviewed records admitted ({len(rejects)} rejected)')
    group_splits = {s: {e['group_id'] for e in entries if e['split'] == s} for s in ('train', 'eval')}
    if not group_splits['train'] or not group_splits['eval']:
        raise ValueError('at least one independent parent group is required in both train and eval')
    if group_splits['train'] & group_splits['eval']:
        raise ValueError('train/eval parent leakage')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'manifest.json').unlink(missing_ok=True)
    counts = {}
    for split in ('train', 'eval'):
        rows = [e for e in entries if e['split'] == split]
        with (output / f'qualified_{split}.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
            for entry in rows:
                stream.write(json.dumps(entry['record'], ensure_ascii=False) + '\n')
        # Separate arrays are directly consumable by build_pilot.py. The heldout
        # split has its own val.* names and is never copied from the train pack.
        pack_dir = output / ('train_pack' if split == 'train' else 'heldout_pack')
        pack_dir.mkdir(exist_ok=True)
        stem = 'train' if split == 'train' else 'val'
        ids = np.asarray([e['packed']['ids'] for e in rows], dtype=np.int32)
        wcode = np.asarray([e['packed']['wcode'] for e in rows], dtype=np.uint8)
        np.save(pack_dir / f'{stem}.ids.npy', ids, allow_pickle=False)
        np.save(pack_dir / f'{stem}.wcode.npy', wcode, allow_pickle=False)
        with (pack_dir / f'{stem}.rows.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
            for entry in rows:
                stream.write(json.dumps({**entry['packed']['metadata'],
                                         'pilot_split': split,
                                         'source_provenance': entry['record']['source_provenance']},
                                        ensure_ascii=False) + '\n')
        lengths = [e['counts']['valid_positions'] for e in rows]
        counts[split] = {
            'rows': len(rows), 'parent_groups': len({e['group_id'] for e in rows}),
            'valid_positions': sum(lengths),
            'supervised_tokens': sum(e['counts']['supervised_tokens'] for e in rows),
            'length_min': min(lengths), 'length_median': statistics.median(lengths),
            'length_max': max(lengths),
            'prefix_truncated_rows': sum(e['counts']['prefix_truncated'] for e in rows)}
        counts[split]['pack_dir'] = str(pack_dir)
        counts[split]['array_shape'] = [len(rows), seq_len + 1]
    with (output / 'rejected.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
        for reject in rejects:
            stream.write(json.dumps(reject, ensure_ascii=False) + '\n')
    manifest = {
        'format': 'reviewed-complete-dialogue-jsonl',
        'reviewed_input': str(Path(reviewed_path)),
        'tokenizer': {'path': str(Path(tokenizer_path)),
                      'sha256': hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest()},
        'seq_len': seq_len, 'rows': len(entries), 'rejected_input_rows': len(rejects),
        'split_rule': 'explicit parent-level pilot_split; all groups checked disjoint',
        'counts': counts,
        'content_digest_group_conflicts': 'fatal',
        'qualification_limit': 'small reviewed diagnostic subset; not broad natural dialogue or 8k/16k evidence'}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviewed-jsonl', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--seq-len', type=int, default=4095)
    parser.add_argument('--historical-train-groups',
                        help='JSONL sidecar with group_id fields previously used for training')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    from retnet.tokenizer import BPETokenizer
    tokenizer = BPETokenizer.load(args.tokenizer)
    historical_groups = []
    if args.historical_train_groups:
        historical_groups = [item['group_id'] for _, item in _read_jsonl(args.historical_train_groups)
                             if item.get('group_id')]
    manifest = compile_inventory(args.reviewed_jsonl, args.output_dir, tokenizer,
                                 args.tokenizer, args.seq_len, overwrite=args.overwrite,
                                 historical_train_groups=historical_groups)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
