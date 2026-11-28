"""Deterministic, paired Chinese diagnostic conversations (not a release suite)."""
import argparse
import json
from pathlib import Path

FAMILIES = {'train': 'community_meal', 'dev': 'museum_visit', 'final': 'field_work'}
DETAILS = {
 'train': ('社区聚餐', '荞麦', '小米', '周三', '周五', '不用辣椒', '不加香菜', '座位安排', '备用钥匙'),
 'dev': ('博物馆参观', '青铜馆', '陶瓷馆', '周二', '周六', '避免楼梯', '避免闪光灯', '纪念册', '集合暗号'),
 'final': ('野外考察', '北坡', '南坡', '清晨', '傍晚', '不走涉水路线', '不采集植物', '地图整理', '联络密码'),
}
FRAMES = {
 'train': ('为了组织这场活动，', '我们接着商量一下，', '我建议先询问大家的意见，再逐项确认安排。'),
 'dev': ('参观计划里请记下：', '讲到参观准备，', '可以先检查资料是否齐全，然后与同行的人确认。'),
 'final': ('考察记录需要注明：', '回到考察筹备，', '应当先核对装备与现场情况，再把结果登记下来。'),
}
TEMPLATES = {
 'train': {
  'fact': ('菜单的主食已经选好，采用{value}。', '主食选了什么？'),
  'update': ('原来约的是{old}；大家协商后改期，最后安排在{value}。', '请确认改期后的聚餐日期。'),
  'constraint': ('做饭之前提醒一下：{value}，这是参与者提出的要求。', '厨师需要遵守哪条饮食要求？'),
  'topic_return': ('我们讨论过布置重点，要把{value}作为活动区的中心。', '先前商量的活动区中心是什么？'),
  'unknown': ('关于备用钥匙：{state}。', '你知道备用钥匙的安排吗？'),
 },
 'dev': {
  'fact': ('参观路线的第一站是{value}，我已经在行程单上标注。', '行程单标出的首站是哪一馆？'),
  'update': ('导览预订从{old}调整到了{value}，旧时间作废。', '我们现在应按哪一天的导览预订前往？'),
  'constraint': ('带队的注意事项写着“{value}”，请所有人照做。', '带队注意事项中写了什么？'),
  'topic_return': ('先记住我们对展厅的偏好：我更想去{value}，之后再讨论别的。', '说回展厅偏好，我想去哪儿？'),
  'unknown': ('集合暗号目前的情况是：{state}。', '能告诉我集合暗号是否已经确定及内容吗？'),
 },
 'final': {
  'fact': ('记录员在考察表上填写了目的地：{value}。', '考察表里的目的地一栏填的是什么？'),
  'update': ('天气变化使{old}出发的计划取消，新出发时段确定为{value}。', '天气变化后，应选择哪个出发时段？'),
  'constraint': ('路线审批通过时附有条件：{value}；不要忽略这个条件。', '路线获批附带的条件是什么？'),
  'topic_return': ('换个话题前，我想把地图上要重点考察的位置定为{value}。', '重新看地图，重点考察位置是哪一处？'),
  'unknown': ('联络密码这一栏的状态为：{state}。', '报告联络密码的已知情况，未知就直说。'),
 },
}
KNOWN = {'train':'竹叶', 'dev':'晨星', 'final':'海风'}
TOPIC_VALUES = {'train':('灯笼','花篮'), 'dev':('书画馆','玉器馆'), 'final':('山脊','峡谷')}
DISTRACTORS = {
 'train': ('聚餐筹备清单的第{phase}项是{topic}，志愿者该怎么做？', '我会请志愿者先征求意见，随后把第{phase}项的安排写进清单。'),
 'dev': ('如果把{topic}加入参观准备，第{phase}轮检查应关注什么？', '先检查材料是否齐全，并向同行者确认；这是第{phase}轮检查的结果。'),
 'final': ('请为考察记录补充第{phase}条：如何处理{topic}？', '考察记录第{phase}条建议核对装备及现场情况，之后再登记结果。'),
}

def build_cases(split, repeats=1, target_length=8000, *, target_tokens=None, tokenizer=None):
    if split not in FAMILIES or repeats < 1 or target_length < 1:
        raise ValueError('invalid split, repeats, or target_length')
    if repeats != 1:
        raise ValueError('repeats must be 1: repeated templates are not independent groups')
    if target_tokens is not None and (target_tokens < 1 or tokenizer is None):
        raise ValueError('token budget requires a tokenizer and a positive target')
    if target_tokens is not None:
        from scripts.longdialog.eval import encode_messages
        from retnet.chat import turn_prefix
    event, a, b, t1, t2, c1, c2, topic, unknown = DETAILS[split]
    intro, _, _ = FRAMES[split]
    distract_user, distract_assistant = DISTRACTORS[split]
    topic_a,topic_b=TOPIC_VALUES[split]
    specs = [('fact',a,b),('update',t2,t1),('constraint',c1,c2),('topic_return',topic_a,topic_b),('unknown','尚未决定',KNOWN[split])]
    cases=[]
    for rep in range(repeats):
        for scenario, value_a, value_b in specs:
            group=f'{split}-{scenario}-{rep}'
            statement, question=TEMPLATES[split][scenario]
            query={'role':'user','content':question}
            beginnings=[]
            for variant,value in enumerate((value_a,value_b)):
                old=t1 if variant==0 else t2
                state='尚未决定' if variant==0 else f'已经确定为{value}'
                evidence=intro+statement.format(value=value,old=old,state=state)
                beginnings.append([{'role':'user','content':evidence}, {'role':'assistant','content':'好的，我会记住这项安排。'}])
            counts=[len(encode_messages(tokenizer,m+[query])) for m in beginnings] if target_tokens is not None else []
            if counts and max(counts)>target_tokens: raise ValueError('evidence and query exceed token budget')
            distractors=[]; turns=0
            while target_tokens is not None or max(sum(len(m['content']) for m in beginning+distractors) for beginning in beginnings)<target_length:
                phase=turns+1
                pair=[{'role':'user','content':distract_user.format(topic=topic,phase=phase)},
                      {'role':'assistant','content':distract_assistant.format(topic=topic,phase=phase)}]
                if target_tokens is not None:
                    pair_tokens=len(tokenizer.encode(turn_prefix(pair[0]['content'],first=False)))+len(tokenizer.encode(pair[1]['content']))
                    if max(counts)+pair_tokens>target_tokens: break
                    counts=[n+pair_tokens for n in counts]
                distractors+=pair; turns+=1
            for variant,value in enumerate((value_a,value_b)):
                messages=beginnings[variant]+distractors+[query]
                if target_tokens is not None and len(encode_messages(tokenizer,messages)) != counts[variant]:
                    raise ValueError('serialized prompt token budget mismatch')
                forbidden=[]
                if scenario == 'update': forbidden=[t1] if value == t2 else [t2]
                elif scenario == 'unknown': forbidden=[value_b] if variant == 0 else [value_a]
                elif scenario != 'unknown': forbidden=[value_b if variant == 0 else value_a]
                reference=f'根据我们之前的约定，答案是{value}。'
                cases.append({'id':f'{group}-{variant}', 'group_id':group, 'messages':messages,
                    'rubric':{'required':[value], 'forbidden':forbidden, 'alternatives':[]},
                    'reference_answer':reference, 'evidence_message_indices':[0],
                    'oracle_messages':[dict(messages[0]),dict(messages[1]),dict(messages[-1])],
                    'metadata':{'split':split,'family':FAMILIES[split], 'scenario':scenario,
                                'template_id':f'{split}-{scenario}',
                                'target_length':target_tokens if target_tokens is not None else target_length,
                                'length_unit':'tokens' if target_tokens is not None else 'characters',
                                'prompt_tokens':len(encode_messages(tokenizer,messages)) if target_tokens is not None else None,
                                'evidence_distance_messages':len(messages)-1, 'expected_state':value}})
    return cases

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=FAMILIES, required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--repeats',type=int,default=1)
    lengths=p.add_mutually_exclusive_group()
    lengths.add_argument('--target-chars',type=int,help='approximate conversation content characters')
    lengths.add_argument('--target-tokens',type=int,help='maximum serialized prompt tokens; complete turns only')
    p.add_argument('--tokenizer',help='project BPE tokenizer JSON (required for --target-tokens)')
    p.add_argument('--context-tokens',type=int,help='model total context size; requires --target-tokens')
    p.add_argument('--max-new-tokens',type=int,default=128,help='generation reserve within context')
    args=p.parse_args()
    tokenizer=None
    if args.target_tokens is not None:
        if not args.tokenizer: p.error('--target-tokens requires --tokenizer')
        if args.context_tokens is not None and args.target_tokens + args.max_new_tokens > args.context_tokens:
            p.error('prompt plus generation reserve exceeds context budget')
        from retnet.tokenizer import BPETokenizer
        tokenizer=BPETokenizer.load(args.tokenizer)
    elif args.context_tokens is not None:
        p.error('--context-tokens requires --target-tokens')
    cases=build_cases(args.split,args.repeats,args.target_chars or 8000,target_tokens=args.target_tokens,tokenizer=tokenizer)
    path=Path(args.output)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        for case in cases:
            f.write(json.dumps(case,ensure_ascii=False)+'\n')

if __name__ == '__main__': main()
