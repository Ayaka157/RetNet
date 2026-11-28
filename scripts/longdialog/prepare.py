"""Export JSONL conversations into one-row-per-conversation numpy packs.

Example: python -m scripts.longdialog.prepare --input conversations.jsonl
  --output-dir data_cache/longdialog --tokenizer data_cache/chat_pack_v13/bpe_tokenizer.json
  --seq-len 8192 --split-seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from .data import normalize_record, pack_conversation, split_group


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def export_records(inputs, output_dir, tokenizer, tokenizer_path, seq_len, split_seed,
                   *, source=None, overwrite=False):
    """Two-pass bounded-memory export with on-disk identity and row indexes."""
    if not isinstance(seq_len, int) or isinstance(seq_len, bool) or seq_len <= 0:
        raise ValueError('seq_len must be a positive integer')
    output = Path(output_dir)
    inputs = [Path(p) for p in inputs]
    if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not overwrite)):
        raise FileExistsError(f'output directory is nonempty: {output}')
    destinations = {output / f'{split}.{suffix}' for split in ('train', 'val', 'eval')
                    for suffix in ('ids.npy', 'wcode.npy', 'rows.jsonl')}
    destinations |= {output / 'manifest.json', output / 'rejected.jsonl'}
    if {p.resolve() for p in inputs + [Path(tokenizer_path)]} & {p.resolve() for p in destinations}:
        raise ValueError('input or tokenizer would be overwritten')
    hashes = [{'path': str(p), 'sha256': sha256_file(p)} for p in inputs]
    tokenizer_hash = sha256_file(tokenizer_path)
    counts = {split: 0 for split in ('train', 'val', 'eval')}
    duplicates = rejected = 0
    min_id = max_id = int(tokenizer.pad_id)
    with tempfile.TemporaryDirectory(prefix='retnet-longdialog-') as tmp:
        db = sqlite3.connect(str(Path(tmp) / 'index.sqlite'))
        try:
            db.executescript("""
                CREATE TABLE identity (source TEXT, id TEXT, group_id TEXT, PRIMARY KEY(source,id));
                CREATE TABLE content (digest TEXT PRIMARY KEY, group_id TEXT);
                CREATE TABLE seen (source TEXT, id TEXT, digest TEXT, objective TEXT,
                                   PRIMARY KEY(source,id,digest,objective));
                CREATE TABLE accepted (file_no INTEGER, line_no INTEGER, split TEXT,
                                       PRIMARY KEY(file_no,line_no));
                CREATE TABLE rejects (file_no INTEGER, line_no INTEGER, reason TEXT);
            """)
            for file_no, input_path in enumerate(inputs):
                with input_path.open(encoding='utf-8-sig') as stream:
                    for line_number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        try:
                            item = normalize_record(json.loads(line), source=source)
                        except (ValueError, TypeError, AttributeError, KeyError) as exc:
                            db.execute('INSERT INTO rejects VALUES (?,?,?)', (file_no, line_number, str(exc)))
                            rejected += 1
                            continue
                        digest = hashlib.sha256(json.dumps(item['messages'], ensure_ascii=False,
                            sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
                        group = item['group_id']
                        for table, key, values in (
                            ('identity', 'source=? AND id=?', (item['source'], item['id'])),
                            ('content', 'digest=?', (digest,)),
                        ):
                            previous = db.execute(f'SELECT group_id FROM {table} WHERE {key}', values).fetchone()
                            if previous and previous[0] != group:
                                raise ValueError(f'conflicting group_id for {table} at {input_path}:{line_number}')
                        db.execute('INSERT OR IGNORE INTO identity VALUES (?,?,?)',
                                   (item['source'], item['id'], group))
                        db.execute('INSERT OR IGNORE INTO content VALUES (?,?)', (digest, group))
                        key = (item['source'], item['id'], digest, item['objective'])
                        inserted = db.execute('INSERT OR IGNORE INTO seen VALUES (?,?,?,?)', key).rowcount
                        if not inserted:
                            duplicates += 1
                            continue
                        try:
                            packed = pack_conversation(item, tokenizer, seq_len)
                        except (ValueError, TypeError, AttributeError, KeyError) as exc:
                            db.execute('INSERT INTO rejects VALUES (?,?,?)', (file_no, line_number, str(exc)))
                            rejected += 1
                            continue
                        split = split_group(group, split_seed)
                        db.execute('INSERT INTO accepted VALUES (?,?,?)', (file_no, line_number, split))
                        counts[split] += 1
                        min_id = min(min_id, min(packed['ids']))
                        max_id = max(max_id, max(packed['ids']))
            db.commit()
            if not sum(counts.values()):
                raise ValueError(f'no accepted conversations ({rejected} rejected)')
            if min_id < 0 or max_id > np.iinfo(np.int32).max:
                raise ValueError('token IDs outside supported int32 range')
            dtype = np.int16 if max_id <= np.iinfo(np.int16).max else np.int32
            if any(sha256_file(p) != h['sha256'] for p, h in zip(inputs, hashes)):
                raise ValueError('input changed during first pass')
            output.mkdir(parents=True, exist_ok=True)
            # An interrupted overwrite must not leave a previous success manifest.
            (output / 'manifest.json').unlink(missing_ok=True)
            ids = {}; codes = {}; metadata = {}; offsets = dict.fromkeys(counts, 0)
            try:
                for split, count in counts.items():
                    shape = (count, seq_len + 1)
                    ids[split] = np.lib.format.open_memmap(output / f'{split}.ids.npy', mode='w+', dtype=dtype, shape=shape)
                    codes[split] = np.lib.format.open_memmap(output / f'{split}.wcode.npy', mode='w+', dtype=np.uint8, shape=shape)
                    metadata[split] = (output / f'{split}.rows.jsonl').open('w', encoding='utf-8', newline='\n')
                for file_no, input_path in enumerate(inputs):
                    with input_path.open(encoding='utf-8-sig') as stream:
                        for line_number, line in enumerate(stream, 1):
                            found = db.execute('SELECT split FROM accepted WHERE file_no=? AND line_no=?',
                                               (file_no, line_number)).fetchone()
                            if not found:
                                continue
                            split = found[0]
                            item = normalize_record(json.loads(line), source=source)
                            packed = pack_conversation(item, tokenizer, seq_len)
                            offset = offsets[split]
                            ids[split][offset] = packed['ids']
                            codes[split][offset] = packed['wcode']
                            packed['metadata']['split'] = split
                            metadata[split].write(json.dumps(packed['metadata'], ensure_ascii=False) + '\n')
                            offsets[split] += 1
                if offsets != counts or any(sha256_file(p) != h['sha256'] for p, h in zip(inputs, hashes)):
                    raise ValueError('input changed during second pass')
            finally:
                for stream in metadata.values():
                    stream.close()
                for array in list(ids.values()) + list(codes.values()):
                    array.flush()
            with (output / 'rejected.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
                for file_no, line_no, reason in db.execute('SELECT file_no,line_no,reason FROM rejects'):
                    stream.write(json.dumps({'input': str(inputs[file_no]), 'line': line_no,
                                             'reason': reason}, ensure_ascii=False) + '\n')
        finally:
            db.close()
    manifest = {'inputs': hashes, 'tokenizer': {'path': str(tokenizer_path), 'sha256': tokenizer_hash},
                'seq_len': seq_len, 'split_seed': str(split_seed), 'rows': sum(counts.values()),
                'split_rows': counts, 'rejected': rejected, 'duplicates': duplicates,
                'ids_dtype': np.dtype(dtype).name,
                'split_rule': 'sha256 group: train 98%, val 1%, eval 1%',
                'wcode': {'pad': 0, 'dialogue': 1, 'context': 2, 'lm': 3, 'memory': 4}}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', action='append', required=True, help='JSONL input; repeatable')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--seq-len', type=int, required=True)
    parser.add_argument('--split-seed', required=True)
    parser.add_argument('--source', help='source name if absent in input records')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    from retnet.tokenizer import BPETokenizer
    tokenizer = BPETokenizer.load(args.tokenizer)
    manifest = export_records(args.input, args.output_dir, tokenizer, args.tokenizer,
                              args.seq_len, args.split_seed, source=args.source, overwrite=args.overwrite)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
