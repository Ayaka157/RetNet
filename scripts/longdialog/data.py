"""Conversation-preserving normalization and token-aligned packed rows.

Codes are aligned to token IDs; consumers shift both labels and codes by one.
A row contains exactly one original conversation or its beginning prefix.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from retnet.chat import system_prefix, turn_prefix


def normalize_record(raw, source=None):
    """Normalize WildChat, ShareGPT, or normalized records without copying metadata.

    Callers must supply a common group_id for translated and other duplicates.
    """
    ident = raw.get('id', raw.get('conversation_hash', raw.get('conversation_id')))
    group = raw.get('group_id') or raw.get('parent_id') or ident
    origin = raw.get('source') or source
    if ident is None or group is None or not origin:
        raise ValueError('id, group_id (or parent identity), and source are required')
    original = raw.get('messages', raw.get('conversation', raw.get('conversations')))
    if not isinstance(original, list):
        raise ValueError('messages must be a list')
    aliases = {'human': 'user', 'gpt': 'assistant', 'bot': 'assistant',
               'user': 'user', 'assistant': 'assistant', 'system': 'system'}
    messages = []
    for message in original:
        if isinstance(message, dict) and 'human' in message and 'assistant' in message:
            for role, content in (('user', message['human']), ('assistant', message['assistant'])):
                if not isinstance(content, str) or not content.strip():
                    raise ValueError('unsupported role or empty message')
                messages.append({'role': role, 'content': content})
            continue
        role = aliases.get(str(message.get('role', message.get('from', ''))).lower())
        content = message.get('content', message.get('value'))
        if not role or not isinstance(content, str) or not content.strip():
            raise ValueError('unsupported role or empty message')
        messages.append({'role': role, 'content': content})
    roles = [m['role'] for m in messages]
    if roles and roles[0] == 'system':
        roles = roles[1:]
    if not roles or len(roles) % 2 or roles != ['user', 'assistant'] * (len(roles) // 2):
        raise ValueError('conversation must consist of complete user/assistant turns')
    objective = raw.get('objective', 'dialogue')
    if objective not in ('dialogue', 'memory'):
        raise ValueError('objective must be dialogue or memory')
    return {'id': str(ident), 'group_id': str(group), 'source': str(origin),
            'messages': messages, 'objective': objective}


def split_group(group_id, seed):
    """Stable 98/1/1 train/val/eval assignment on the parent group."""
    digest = hashlib.sha256(json.dumps([str(seed), str(group_id)], ensure_ascii=False,
                                       separators=(',', ':')).encode('utf-8')).digest()
    bucket = int.from_bytes(digest[:8], 'big') % 10000
    return 'train' if bucket < 9800 else ('val' if bucket < 9900 else 'eval')


def pack_conversation(record, tokenizer, seq_len):
    """Pack a normalized conversation; overlong memory examples are rejected."""
    item = normalize_record(record)
    if seq_len < 1:
        raise ValueError('seq_len must be positive')
    width = seq_len + 1
    messages = item['messages']
    ids, codes = [tokenizer.bos_id], [2]
    if messages[0]['role'] == 'system':
        head = tokenizer.encode(system_prefix(messages[0]['content']))
        ids.extend(head); codes.extend([2] * len(head))
        messages = messages[1:]
        has_system = True
    else:
        has_system = False
    total_turns = len(messages) // 2
    ends = []
    for i in range(total_turns):
        prompt = tokenizer.encode(turn_prefix(messages[2*i]['content'], first=i == 0 and not has_system))
        reply = tokenizer.encode(messages[2*i+1]['content'])
        if not reply:
            raise ValueError('assistant reply encoded to no tokens')
        # Reserve EOS only for the actual end of the full conversation.
        full_last = i == total_turns - 1
        extra = len(prompt) + len(reply) + int(full_last)
        if len(ids) + extra > width:
            if item['objective'] == 'memory':
                raise ValueError('memory conversation exceeds row width')
            if not ends:
                raise ValueError('first complete turn exceeds row width')
            break
        ids.extend(prompt); codes.extend([2] * len(prompt))
        code = 1 if item['objective'] == 'dialogue' else (4 if full_last else 2)
        ids.extend(reply); codes.extend([code] * len(reply))
        ends.append(len(ids))
        if full_last:
            ids.append(tokenizer.eos_id); codes.append(code)
    valid = len(ids)
    ids.extend([tokenizer.pad_id] * (width - valid))
    codes.extend([0] * (width - valid))
    return {'ids': ids, 'wcode': codes,
            'metadata': {'id': item['id'], 'group_id': item['group_id'],
                         'source': item['source'], 'objective': item['objective'],
                         'valid_positions': valid, 'assistant_turns': len(ends),
                         'original_assistant_turns': total_turns,
                         'prefix_truncated': len(ends) != total_turns,
                         'assistant_end_positions': ends}}
