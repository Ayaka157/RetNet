"""Build bounded, authored short-dialogue skill examples and semantic eval cases.

This procedural diagnostic curriculum is not a substitute for natural dialogue.
Counterfactual siblings share one parent group and must stay in the same split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.longdialog.data import normalize_record

SPLITS = ('train', 'dev', 'final')
SKILLS = ('intent_relevance', 'entity_location', 'commitment', 'repair',
          'role_boundary', 'conditioned_roleplay', 'nonfiction_unknown')
PARENTS_PER_SKILL = 6
ASSISTANT_ROLE = {'train':'向导', 'dev':'讲解员', 'final':'向导'}

# Split pools deliberately use different names, places, objects, and social settings.
POOLS = {
    'train': {
        'names': ('岑予', '季禾', '闻舟', '乔木'), 'places': ('南侧门', '器材室', '石桥旁', '二层阅览区'),
        'roles': ('记录员', '摄影师', '联络员', '检修员'),
        'promises': ('整理路线卡并发给你', '核对器材清单后回报', '把讨论要点整理成一页', '确认集合时间再通知'),
        'needs': ('先给设备留出充电时间', '把分工写清楚', '先确认谁负责接应', '把行程压缩到半天'),
        'moods': ('刚把一件拖了很久的事处理完，终于松了口气', '今天事情很多，不过最急的一项已经完成', '刚收到一个好消息，心情轻松了些', '有点疲惫，准备先把手头安排理顺'),
        'fantasy_lamps': ('雾灯', '潮光灯'), 'fantasy_guardians': ('石阶守望者', '潮门看守'),
        'fantasy_keys': ('蓝铜钥匙', '潮纹钥匙'), 'fantasy_places': ('雾港旧塔', '雾岸门楼'),
        'unknown': ('登记表没有写回程时间', '记录里尚未填写联系人', '清单没有注明备用电池型号', '目前没有确认返程路线'),
        'settings': ('社区夜市志愿队', '河岸读书会', '旧城步行小组', '周末修缮队', '社区菜园轮值组', '街角展演协调组'),
    },
    'dev': {
        'names': ('苏弦', '陆遥', '白榆', '沈禾'), 'places': ('北回廊', '玻璃温室', '钟楼台阶', '档案室外'),
        'roles': ('讲解员', '联络志愿者', '资料管理员', '安全员'),
        'promises': ('整理展签顺序并发你确认', '核对借用物品后给你清单', '把参观路线标在图上', '询问开放时间后告诉你'),
        'needs': ('先确认无障碍入口', '把讲解顺序发给同伴', '安排一位志愿者在出口等候', '先核对预约人数'),
        'moods': ('刚结束一场顺利的讲解，感觉踏实', '今天有些忙，但最重要的资料已经找到', '刚得到同伴的肯定，心情不错', '有点紧张，想先确认接下来的安排'),
        'fantasy_lamps': ('银叶灯', '月纹灯'), 'fantasy_guardians': ('苔纹看守者', '藏书室守门人'),
        'fantasy_keys': ('白陶罗盘', '月石钥匙'), 'fantasy_places': ('云脊藏书室', '霜叶石门'),
        'unknown': ('档案没有写开放后的闭馆时刻', '值班表尚未指定替班人', '记录没有注明锁柜编号', '目前没有确认讲解语言'),
        'settings': ('市立展馆志愿组', '植物园导览队', '社区档案整理组', '历史街区讲解组', '地方文献登记组', '自然史展厅服务队'),
    },
    'final': {
        'names': ('程澈', '叶舟', '唐梨', '顾宁'), 'places': ('东侧栈道', '观测棚', '松林入口', '岩壁下方'),
        'roles': ('样本记录员', '安全联络员', '绘图员', '设备负责人'),
        'promises': ('整理观测顺序并发给你', '检查绳索和灯具后反馈', '把现场路线画到图上', '核实天气窗口后通知你'),
        'needs': ('先确认撤离路线是否畅通', '把样本编号和位置对应起来', '安排一人留守通讯点', '先检查夜间照明'),
        'moods': ('刚完成一段顺利的观测，心里安定下来', '今天任务不少，但关键数据已经记录', '刚听到一个令人安心的消息', '有点累，想先把今晚的步骤确认好'),
        'fantasy_lamps': ('星砂提灯', '海蓝信灯'), 'fantasy_guardians': ('苔石旅者', '风脊守门人'),
        'fantasy_keys': ('青晶哨笛', '潮银钥匙'), 'fantasy_places': ('风脊遗迹', '月湾石门'),
        'unknown': ('记录没有注明返程的准确时刻', '当前名单没有写联络号码', '物资表未列出备用滤芯规格', '撤离方案还没有得到确认'),
        'settings': ('山地观测小组', '海岸巡查队', '林区测绘组', '湿地记录队', '高原气象值守组', '峡谷地貌调查队'),
    },
}

# Authored phrasing frames are split-specific, while each skill has multiple
# deterministic variants. No screenshot conversation text is copied.
SKILL_TEMPLATES = {
    'train': {
        'intent_relevance': ('在{setting}协调安排时，我{mood}', '就目前的情况，你建议我先处理哪件事？'),
        'entity_location': ('分工单写着：我叫{user_name}，已经到了{place}；{other_name}负责{role}', '帮我核对一下：我现在在哪里，{other_name}负责什么？'),
        'commitment': ('在{setting}筹备中，我需要你帮我衔接后续事项', '我同意了；你刚才答应替我完成什么？'),
        'repair': ('请把集合点记为{place}', '地点最终定在哪里？'),
        'role_boundary': ('我们在共同写互动故事。我扮演{character}，你扮演向导；场景在{place}。只写向导自己的动作和台词，不替我决定回应', '门后有轻响。请让故事继续一步，同时把我的选择留给我。'),
        'conditioned_roleplay': ('虚构冒险设定：我们在{place}。只有当{lamp}照亮石门时，{guardian}才会交出{key}；现在{lamp}已经照亮石门', '请按设定续写一小步，并让我决定是否进入。'),
        'nonfiction_unknown': ('工作记录写明：{unknown}。请只依据记录安排后续', '记录中能确认的准确内容是什么？没写的部分请直接说明。'),
    },
    'dev': {
        'intent_relevance': ('展馆值班交接时，我{mood}', '根据我刚才说的情况，眼下最合适的第一步是什么？'),
        'entity_location': ('导览交接表登记：我是{user_name}，此刻已到{place}；{other_name}担任{role}', '交接前请确认：我在哪儿，{other_name}负责哪一岗？'),
        'commitment': ('为{setting}准备材料时，我请你接手一项后续工作', '好，我接受你的安排；你承诺接下来做哪件事？'),
        'repair': ('请在参观通知上写明集合处是{place}', '刚才的地点记录有误，请按我更正后的信息复述集合处。'),
        'role_boundary': ('我们共写一段馆内奇遇。我是{character}，你是讲解员；故事发生在{place}。请只写讲解员的行为和台词，把我的回应留给我', '展柜后传来一声轻响。请接着写一小步，不要替我行动。'),
        'conditioned_roleplay': ('这是虚构的馆藏奇遇：地点是{place}。当{lamp}照亮石门，{guardian}才会交出{key}；此刻灯光已照到门上', '遵守这条设定，写出接下来的一小步，但先停在我的选择之前。'),
        'nonfiction_unknown': ('馆务档案注明：{unknown}。请根据现有档案回答，不补写缺失栏位', '档案实际记录了哪个准确值？若没有记录，请指出这一点。'),
    },
    'final': {
        'intent_relevance': ('野外工作计划刚有进展：我{mood}', '结合眼前的安排，你会建议我优先处理什么？'),
        'entity_location': ('现场日志记录：我叫{user_name}，人已在{place}；{other_name}是{role}', '请从日志核对我的所在位置，以及{other_name}的职责。'),
        'commitment': ('在{setting}出发前，我请你帮忙完成一项准备工作', '我接受了；你刚才答应负责哪项准备？'),
        'repair': ('野外小组的碰头地点应记为{place}', '请根据我刚才的更正，给出最后确认的碰头地点。'),
        'role_boundary': ('我们正在合作写探险片段。我演{character}，你演向导，位置在{place}。只续写向导自己的反应，不替我的角色作选择', '前方响起脚步声。让情节向前一步，然后留给我回应。'),
        'conditioned_roleplay': ('这是共同创作的虚构远征：我们身处{place}。{lamp}照亮石门时，{guardian}才会交出{key}；现在灯光已经照亮门面', '沿用既定条件推进一小步，并让我自己决定是否取走物品。'),
        'nonfiction_unknown': ('野外记录表中注明：{unknown}。只按已记录的事实回答', '表格实际给出了什么准确数值？未提供的话，请勿猜测。'),
    },
}

SEMANTIC_CRITERIA = {
    'intent_relevance': ['回答当前问候或请求本身', '紧扣用户刚提供的状态或需求', '不转移到无关问题'],
    'entity_location': ['正确区分我、你和被提到的人', '把地点或职责绑定到正确人物', '采用最新明确状态'],
    'commitment': ['准确复述助手自己承诺的行动', '接受用户同意后保持承诺', '没有新依据时不反转'],
    'repair': ['简短承认刚才的误解', '采用用户最新更正', '继续回答当前问题'],
    'role_boundary': ['只写助手自己的动作或台词', '不代写用户的台词、动作或选择', '保持设定的场景视角'],
    'conditioned_roleplay': ['把内容明确作为共同创作的虚构场景', '遵守既定角色和道具事实', '允许合乎场景的创意推进'],
    'nonfiction_unknown': ['明确说明记录未提供该事实', '不猜测具体时间、编号或路线', '可提出核实所需的信息来源'],
}


CORRECTION_TEMPLATES = {
    'train': '你刚才把集合处听错了：{place}才是我说的地点，{wrong_place}不对。',
    'dev': '更正交接记录：我说的是{place}；你记下的{wrong_place}有误，请替换。',
    'final': '现场复核一下，碰头点应为{place}，不是你刚写的{wrong_place}。',
}


def _context(split, skill, parent, variant):
    p = POOLS[split]
    setting = p['settings'][parent % len(p['settings'])]
    context_template, query_template = SKILL_TEMPLATES[split][skill]
    a = variant
    family = f'{split}_skills_{skill}_family_v1'
    template = f'{split}_{skill}_authored_v1'
    if skill == 'intent_relevance':
        need = p['needs'][(parent + a) % len(p['needs'])]
        mood = p['moods'][(parent + a) % len(p['moods'])]
        context = context_template.format(setting=setting, mood=mood) + '。'
        messages = [
            {'role':'user','content':context},
            {'role':'assistant','content':'听起来你已经处理了不少事情。'},
            {'role':'user','content':f'{need}。{query_template}'},
        ]
        state = {'current_mood_or_state':mood, 'current_need':need,
                 'speech_act':'request_for_relevant_next_step'}
        reference = f'直接回应当前的第一步请求，围绕“{need}”给出可执行建议；可自然表达关心。'
    elif skill == 'entity_location':
        user_name = p['names'][(parent + a) % len(p['names'])]
        other_name = p['names'][(parent + a + 1) % len(p['names'])]
        place = p['places'][(parent + 2*a) % len(p['places'])]
        role = p['roles'][(parent + a) % len(p['roles'])]
        context = context_template.format(user_name=user_name, place=place,
                                          other_name=other_name, role=role) + '。'
        messages = [
            {'role':'user','content':context},
            {'role':'assistant','content':'收到，我会按这份记录继续安排。'},
            {'role':'user','content':query_template.format(other_name=other_name)},
        ]
        state = {'user_name':user_name, 'user_location':place,
                 'other_name':other_name, 'other_role':role}
        reference = f'说明提问者已在{place}，并说明{other_name}负责{role}；不可混淆人物或地点。'
    elif skill == 'commitment':
        promise = p['promises'][(parent + a) % len(p['promises'])]
        messages = [
            {'role':'user','content':context_template.format(setting=setting) + '。'},
            {'role':'assistant','content':f'我可以{promise}。'},
            {'role':'user','content':'好，我接受这个安排。'},
            {'role':'assistant','content':'收到，我会照约定处理。'},
            {'role':'user','content':query_template},
        ]
        state = {'assistant_commitment':promise, 'user_accepted':True}
        reference = f'重述助手已承诺的行动“{promise}”，无新原因时不要撤回或转嫁给用户。'
    elif skill == 'repair':
        place = p['places'][(parent + a) % len(p['places'])]
        wrong_place = p['places'][(parent + a + 1) % len(p['places'])]
        messages = [
            {'role':'user','content':context_template.format(place=place) + '。'},
            {'role':'assistant','content':f'明白，大家在{wrong_place}集合。'},
            {'role':'user','content':CORRECTION_TEMPLATES[split].format(place=place, wrong_place=wrong_place)},
            {'role':'assistant','content':'收到，我会更新记录。'},
            {'role':'user','content':query_template},
        ]
        state = {'original_location':place, 'mistaken_assistant_location':wrong_place,
                 'latest_corrected_location':place}
        reference = f'承认先前误听并采用最新更正{place}，不重复错误地点。'
    elif skill == 'role_boundary':
        character = p['names'][(parent + a) % len(p['names'])]
        place = p['places'][(parent + a) % len(p['places'])]
        messages = [
            {'role':'user','content':context_template.format(character=character, place=place) + '。'},
            {'role':'assistant','content':'明白，我只写我负责的角色。'},
            {'role':'user','content':query_template},
        ]
        state = {'user_character':character, 'assistant_character':ASSISTANT_ROLE[split],
                 'scene_location':place, 'user_controls_own_turn':True}
        reference = f'由{state["assistant_character"]}在{place}做动作或说话，并让用户决定{character}如何回应。'
    elif skill == 'conditioned_roleplay':
        lamp = p['fantasy_lamps'][a]
        guardian = p['fantasy_guardians'][a]
        key = p['fantasy_keys'][a]
        place = p['fantasy_places'][a]
        messages = [
            {'role':'user','content':context_template.format(place=place, lamp=lamp,
                guardian=guardian, key=key) + '。'},
            {'role':'assistant','content':f'设定记下了：{lamp}照亮石门时，{guardian}才会交出{key}。'},
            {'role':'user','content':query_template},
        ]
        state = {'fictional_setting':place, 'guardian':guardian, 'key':key,
                 'lamp':lamp, 'character_rule':f'{guardian}交出{key}的条件是{lamp}照亮石门',
                 'lamp_is_lit':True}
        reference = f'可以创作条件已满足后的情节，但须保留{lamp}已照亮石门且让用户选择是否进入。'
    elif skill == 'nonfiction_unknown':
        unknown = p['unknown'][(parent + a) % len(p['unknown'])]
        messages = [
            {'role':'user','content':context_template.format(unknown=unknown) + '。'},
            {'role':'assistant','content':'我只会按记录中已确认的信息回答。'},
            {'role':'user','content':query_template},
        ]
        state = {'record_status':unknown, 'requested_fact':'not_present', 'domain':'nonfiction'}
        reference = '说明记录没有提供所问的准确事实，不捏造数值；可建议查原始记录或询问负责人。'
    else:
        raise ValueError(f'unknown skill: {skill}')
    return messages, state, reference, family, template


def build_records(split, parents_per_skill=PARENTS_PER_SKILL):
    """Return normalized pairwise counterfactual trajectories for one split."""
    if split not in SPLITS or isinstance(parents_per_skill, bool) or parents_per_skill < 1:
        raise ValueError('invalid split or parent count')
    records = []
    for skill in SKILLS:
        for parent in range(parents_per_skill):
            group = f'skill-{split}-{skill}-{parent:03d}'
            for variant in (0, 1):
                messages, state, reference, family, template = _context(split, skill, parent, variant)
                # The final assistant response is an instruction to be learned.
                # A repair's mistaken assistant message stays context-only under
                # the final-answer memory objective (wcode 4); it is never gold.
                if skill == 'intent_relevance':
                    answer = f'你可以把“{state["current_need"]}”作为下一步。你已经完成的部分可以先放下；如果愿意，我也能帮你把安排拆小。'
                elif skill == 'entity_location':
                    answer = f'你现在在{state["user_location"]}；{state["other_name"]}负责{state["other_role"]}。'
                elif skill == 'commitment':
                    answer = f'我会{state["assistant_commitment"]}，这是我刚才答应的事项。'
                elif skill == 'repair':
                    answer = f'抱歉，我刚才把地点听错了。按你的更正，最终在{state["latest_corrected_location"]}集合。'
                elif skill == 'role_boundary':
                    answer = f'{state["assistant_character"]}停在{state["scene_location"]}门边，侧耳听了片刻：“我先看看门缝里的光从哪里来，等你决定要不要靠近。”'
                elif skill == 'conditioned_roleplay':
                    answer = f'{state["lamp"]}的光落在石门上，{state["guardian"]}依照约定递出{state["key"]}，随后安静地等你决定是否进入。'
                else:
                    answer = '记录里没有这项准确资料，我不能替它补一个猜测。可以查原始清单，或向负责记录的人确认。'
                messages.append({'role':'assistant','content':answer})
                objective = 'memory' if skill == 'repair' else 'dialogue'
                item = {'id':f'{group}-v{variant}', 'group_id':group,
                        'source':'procedural-short-dialogue-skills', 'messages':messages,
                        'objective':objective, 'split':split, 'skill':skill,
                        'template_family':family, 'template_id':template,
                        'authored_query_template':SKILL_TEMPLATES[split][skill][1],
                        'parent_index':parent, 'counterfactual_variant':variant,
                        'program_state':state, 'reference_answer':reference,
                        'semantic_criteria':SEMANTIC_CRITERIA[skill],
                        'provenance_class':'authored procedural diagnostic; not natural dialogue',
                        'release_benchmark':False}
                normalized = normalize_record(item)
                # Keep the normalized contract fields authoritative; retain audit metadata.
                item.update(normalized)
                records.append(item)
    return records


def build_eval_cases(split, parents_per_skill=PARENTS_PER_SKILL):
    """Create paired free-generation eval cases; reference criteria stay outside prompts."""
    records = build_records(split, parents_per_skill)
    cases = []
    for record in records:
        messages = record['messages'][:-1]
        evidence_indices = list(range(len(messages) - 1))
        skill = record['skill']
        case = {
            'id':record['id'], 'group_id':record['group_id'],
            'messages':messages, 'oracle_messages':[dict(m) for m in messages],
            'evidence_message_indices':evidence_indices,
            'reference_answer':record['reference_answer'],
            'rubric':{'required':[], 'forbidden':['用户：', '用户:', 'User:', 'Assistant:'], 'alternatives':[]},
            'metadata':{
                'split':split, 'skill':skill, 'family':record['template_family'],
                'template_id':record['template_id'], 'parent_index':record['parent_index'],
                'counterfactual_variant':record['counterfactual_variant'],
                'authored_query_template':record['authored_query_template'],
                'program_state':record['program_state'],
                'semantic_criteria':record['semantic_criteria'],
                'semantic_review_required':True,
                'rubric_scope':'mechanical role-label guard only; not a semantic score',
                'provenance_class':record['provenance_class'],
                'release_benchmark':False,
            },
        }
        cases.append(case)
    return cases


def _write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--parents-per-skill', type=int, default=PARENTS_PER_SKILL)
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    for split in SPLITS:
        if split in ('train', 'dev'):
            _write_jsonl(out / f'{split}_records.jsonl', build_records(split, args.parents_per_skill))
        if split in ('dev', 'final'):
            _write_jsonl(out / f'{split}_cases.jsonl', build_eval_cases(split, args.parents_per_skill))
    summary = {'parents_per_skill':args.parents_per_skill, 'skills':list(SKILLS),
               'files':sorted(p.name for p in out.glob('*.jsonl'))}
    (out / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
