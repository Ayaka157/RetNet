"""Generate procedural memory supervision, not natural corpus or a release benchmark.

Each two consecutive indices are counterfactual siblings in one parent group.
Token budget counts the complete packed row, including BOS and EOS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from retnet.chat import turn_prefix

KEYS = ('name', 'destination', 'budget', 'date', 'preference', 'transport')
POOLS = {
    'train': {'names': ('小林', '小周', '小许', '小唐'), 'places': ('青岛', '厦门', '成都', '苏州'),
              'prefs': ('安静的环境', '靠窗座位', '清淡饮食', '步行路线'),
              'lead': '我在安排一次行程。', 'change': '更正一下，',
              'queries': ('我的名字是什么？', '目的地现在定在哪里？', '预算现在是多少？', '计划日期是哪天？', '我偏好什么？', '我打算乘坐什么交通工具？'),
              'answers': ('你叫{value}。', '现在的目的地是{value}。', '目前预算是{value}。', '计划日期是{value}。', '你的偏好是{value}。', '你没有说明交通方式，目前还不知道。'),
              'fillers': (('如何整理行前清单？', '先按证件、物品和预约分组，再逐项确认。'), ('学习时怎么复盘？', '先回忆关键步骤，再检查遗漏并记录疑问。'), ('时间紧张时如何安排任务？', '先区分必须完成的事项，再给每项留出缓冲。'))},
    'dev': {'names': ('阿岚', '阿澄', '阿霁', '阿遥'), 'places': ('大理', '洛阳', '宁波', '桂林'),
            'prefs': ('早晨出发', '少换乘', '选择素食', '避开人群'),
            'lead': '请帮我核对下面的出行安排。', 'change': '先前的信息要修改：',
            'queries': ('你记得我怎么称呼吗？', '最终去哪个地方？', '最终可用经费是多少？', '出发时间定在何日？', '我的安排偏向哪一种？', '我预定了哪种交通方式？'),
            'answers': ('你的称呼是{value}。', '你最终选择了{value}。', '你可用的经费为{value}。', '你定在{value}出发。', '你倾向于{value}。', '对话中没有给出交通方式，所以无法确定。'),
            'fillers': (('怎么检查学习笔记？', '可以对照原材料核实要点，再补充例子。'), ('做计划时如何预留弹性？', '为可能变化的环节留出备用时间。'), ('怎样比较两个方案？', '列出目标和限制，再逐项比较成本。'))},
    'final': {'names': ('闻溪', '书禾', '知夏', '星野'), 'places': ('泉州', '烟台', '扬州', '昆明'),
              'prefs': ('优先公共空间', '行程不要太满', '选择当地小店', '尽量减少排队'),
              'lead': '我们正在确认一份旅行备忘。', 'change': '请以新决定为准：',
              'queries': ('备忘里的姓名是什么？', '最终确定的地点是哪里？', '备忘中的金额上限是多少？', '最终日期是什么？', '备忘记下的喜好是什么？', '备忘里写了什么交通工具？'),
              'answers': ('备忘中的姓名是{value}。', '最后确定的地点是{value}。', '金额上限是{value}。', '最终日期为{value}。', '记下的喜好是{value}。', '备忘没有记录交通工具，无法判断。'),
              'fillers': (('如何把问题拆成小步骤？', '先明确结果，再把依赖关系整理成步骤。'), ('复习一门课程有什么方法？', '用自己的话概括内容，并检查不会的部分。'), ('处理复杂安排时如何开始？', '先列约束，再确定优先顺序。'))},
}


def build_record(split, seed, index, target_tokens, tokenizer):
    """Return a deterministic state-audited trajectory with a complete answer.

    ``index // 2`` identifies a group; sibling parity changes the corrected value.
    ``target_tokens`` is an upper bound on the actual packer row's valid token count.
    """
    if split not in POOLS or index < 0 or target_tokens < 1:
        raise ValueError('invalid split, index or token budget')
    pool = POOLS[split]
    parent, variant = divmod(index, 2)
    rng = random.Random(int.from_bytes(hashlib.sha256(f'{split}:{seed}:{parent}'.encode()).digest(), 'big'))
    places = list(pool['places']); rng.shuffle(places)
    name = pool['names'][parent % len(pool['names'])]
    split_number = ("train", "dev", "final").index(split)
    budget_number = 1000 + parent * 10 + split_number * 3
    budget = f'{budget_number}元'
    year = 2027 + parent // 112
    month = 1 + split_number * 4 + (parent // 28) % 4
    date = f'{year}年{month}月{1 + parent % 28}日'
    initial = {'name': name, 'destination': places[0], 'budget': budget, 'date': date,
               'preference': pool['prefs'][parent % len(pool['prefs'])], 'transport': None}
    state = initial.copy()
    fields = [('name', '姓名'), ('destination', '目的地'), ('budget', '预算'),
              ('date', '日期'), ('preference', '偏好')]
    rng.shuffle(fields)
    query_key = KEYS[parent % len(KEYS)]
    mutable = KEYS[:-1]
    # A 12-parent cycle deliberately asks every known field once after an update
    # and once when unchanged. Unknown queries still update another field.
    if query_key == 'transport':
        update_key = 'destination'
    elif (parent // len(KEYS)) % 2 == 0:
        update_key = query_key
    else:
        update_key = mutable[(mutable.index(query_key) + 1) % len(mutable)]
    label = dict(fields)[update_key]

    def make_core(which):
        state = initial.copy()
        replacements = {
            'name': pool['names'][(parent + 1 + which) % len(pool['names'])],
            'destination': places[1 + which],
            'date': f'{year}年{month}月{1 + (parent + 1 + which) % 28}日',
            'budget': f'{budget_number + 1 + which}元',
            'preference': pool['prefs'][(parent + 1 + which) % len(pool['prefs'])],
        }
        transition = {'key': update_key, 'old': state[update_key], 'new': replacements[update_key]}
        state[update_key] = transition['new']
        if split == 'train':
            details = '；'.join(f'{label}是{initial[key]}' for key, label in fields)
            initial_text = pool['lead'] + details + '。'
            change_text = pool['change'] + f'{label}从{transition["old"]}改为{transition["new"]}，其他信息不变。'
        elif split == 'dev':
            details = '、'.join(f'{label}登记为{initial[key]}' for key, label in fields)
            initial_text = pool['lead'] + '请登记以下内容：' + details + '，以上均为当前安排。'
            change_text = pool['change'] + f'请把{label}记录为{transition["new"]}；原先登记的{transition["old"]}作废，其余记录照旧。'
        else:
            details = ' / '.join(f'{label}：{initial[key]}' for key, label in fields)
            initial_text = pool['lead'] + '备忘清单（' + details + '），请保存这份清单。'
            change_text = pool['change'] + f'备忘中的{label}应写成{transition["new"]}，不要再采用{transition["old"]}；未提及的条目保留。'
        query = pool['queries'][KEYS.index(query_key)]
        answer = pool['answers'][KEYS.index(query_key)].format(value=state[query_key])
        messages = [{'role': 'user', 'content': initial_text}, {'role': 'assistant', 'content': '好的，我记下这些安排。'},
                    {'role': 'user', 'content': change_text}, {'role': 'assistant', 'content': '收到，我会按更正后的信息记。'}]
        end = [{'role': 'user', 'content': query}, {'role': 'assistant', 'content': answer}]
        return state, transition, messages, end

    state, transition, messages, end = make_core(variant)
    _, _, sibling_messages, sibling_end = make_core(1 - variant)

    def size(turns):
        result = 2  # BOS + final EOS
        for i in range(0, len(turns), 2):
            result += len(tokenizer.encode(turn_prefix(turns[i]['content'], first=i == 0)))
            result += len(tokenizer.encode(turns[i+1]['content']))
        return result

    current_size = max(size(messages + end), size(sibling_messages + sibling_end))
    if current_size > target_tokens:
        raise ValueError('required evidence and final answer do not fit token budget')
    # Rotate complete, coherent topical exchanges; stop before exceeding the exact budget.
    fillers = pool['fillers']
    cursor = parent % len(fillers)
    while True:
        question, reply = fillers[cursor % len(fillers)]
        candidate = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': reply}]
        added = len(tokenizer.encode(turn_prefix(question, first=False))) + len(tokenizer.encode(reply))
        if added <= 0:
            raise ValueError('tokenizer encoded filler to no tokens')
        if current_size + added > target_tokens:
            break
        messages.extend(candidate)
        current_size += added
        cursor += 1
    messages.extend(end)
    group = f'procedural-{split}-{seed}-{parent}'
    return {'id': f'{group}-v{variant}', 'group_id': group, 'source': 'procedural-memory',
            'messages': messages, 'objective': 'memory', 'initial_state': initial, 'final_state': state,
            'transitions': [transition], 'query_key': query_key, 'evidence_indices': [0, 2],
            'template_family': f'{split}-planning-v1', 'split': split, 'target_tokens': target_tokens,
            'valid_tokens': size(messages), 'provenance_class': 'procedural diagnostic and targeted supervision',
            'release_benchmark': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=tuple(POOLS), required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--target-tokens', type=int, required=True)
    parser.add_argument('--tokenizer', required=True)
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error('--count must be positive')
    from retnet.tokenizer import BPETokenizer
    tokenizer = BPETokenizer.load(args.tokenizer)
    path = Path(args.output)
    # Exclusive creation avoids silently replacing an existing dataset.
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        try:
            for index in range(args.count):
                row = build_record(args.split, args.seed, index, args.target_tokens, tokenizer)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        except Exception:
            stream.close()
            path.unlink()
            raise
    print(json.dumps({'output': str(path), 'rows': args.count, 'unique_parents': (args.count + 1) // 2,
                      'template_family': f'{args.split}-planning-v1', 'target_tokens': args.target_tokens}))


if __name__ == '__main__':
    main()
