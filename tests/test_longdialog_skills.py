from collections import defaultdict
import hashlib

from scripts.longdialog import build_skills
from scripts.longdialog.data import pack_conversation, normalize_record
from scripts.longdialog.eval import validate_cases


class TinyTokenizer:
    bos_id, eos_id, pad_id = 1, 2, 0
    def encode(self, text):
        return [ord(char) + 10 for char in text]


def test_bounded_deterministic_records_cover_skills_and_normalize():
    train = build_skills.build_records('train', parents_per_skill=3)
    assert len(train) == len(build_skills.SKILLS) * 3 * 2
    assert train == build_skills.build_records('train', parents_per_skill=3)
    assert {r['skill'] for r in train} == set(build_skills.SKILLS)
    assert all(normalize_record(r)['messages'] == r['messages'] for r in train)
    assert all(r['provenance_class'].startswith('authored procedural') for r in train)
    assert not any(r['release_benchmark'] for r in train)


def test_counterfactual_groups_and_split_families_entities_are_disjoint():
    sets = {split: build_skills.build_records(split, parents_per_skill=4)
            for split in ('train', 'dev', 'final')}
    families = [{r['template_family'] for r in rows} for rows in sets.values()]
    templates = [{r['template_id'] for r in rows} for rows in sets.values()]
    assert all(not families[i] & families[j] for i in range(3) for j in range(i + 1, 3))
    assert all(not templates[i] & templates[j] for i in range(3) for j in range(i + 1, 3))
    for field in ('names', 'places', 'roles'):
        pools = [set(build_skills.POOLS[s][field]) for s in ('train', 'dev', 'final')]
        assert all(not pools[i] & pools[j] for i in range(3) for j in range(i + 1, 3))
    for rows in sets.values():
        groups = defaultdict(list)
        for row in rows:
            groups[row['group_id']].append(row)
        assert len(groups) == len(build_skills.SKILLS) * 4
        assert all(len(pair) == 2 and pair[0]['program_state'] != pair[1]['program_state']
                   for pair in groups.values())
    for skill in build_skills.SKILLS:
        frames = [context + '\\n' + query
                  for s in ('train', 'dev', 'final')
                  for context, query in [build_skills.SKILL_TEMPLATES[s][skill]]]
        hashes = {hashlib.sha256(frame.encode('utf-8')).hexdigest() for frame in frames}
        assert len(hashes) == 3, skill
    assert all('{setting}' not in m['content'] for rows in sets.values() for row in rows
               for m in row['messages'])


def test_repair_uses_latest_truth_and_mistaken_answer_is_context_only():
    records = [r for r in build_skills.build_records('train', 3) if r['skill'] == 'repair']
    for row in records:
        state = row['program_state']
        assert state['latest_corrected_location'] == state['original_location']
        assert state['mistaken_assistant_location'] != state['latest_corrected_location']
        assert row['objective'] == 'memory'
        assert row['messages'][1]['role'] == 'assistant'
        assert state['mistaken_assistant_location'] in row['messages'][1]['content']
        assert state['mistaken_assistant_location'] not in row['messages'][-1]['content']
        packed = pack_conversation(row, TinyTokenizer(), 4095)
        wrong_ids = TinyTokenizer().encode(state['mistaken_assistant_location'])
        correct_ids = TinyTokenizer().encode(state['latest_corrected_location'])
        wrong_at = next(i for i in range(len(packed['ids']))
                        if packed['ids'][i:i + len(wrong_ids)] == wrong_ids)
        assert set(packed['wcode'][wrong_at:wrong_at + len(wrong_ids)]) == {2}
        correct_spans = [i for i in range(len(packed['ids']))
                         if packed['ids'][i:i + len(correct_ids)] == correct_ids]
        assert correct_spans and any(4 in packed['wcode'][i:i + len(correct_ids)] for i in correct_spans)


def test_eval_cases_match_contract_keep_references_outside_prompts_and_flag_semantics():
    for split in ('dev', 'final'):
        cases = build_skills.build_eval_cases(split, parents_per_skill=3)
        validate_cases(cases, require_pairs=True)
        assert len(cases) == len(build_skills.SKILLS) * 3 * 2
        for case in cases:
            assert case['messages'][-1]['role'] == 'user'
            assert case['oracle_messages'][-1] == case['messages'][-1]
            assert case['reference_answer'] not in '\n'.join(m['content'] for m in case['messages'])
            assert case['metadata']['semantic_review_required'] is True
            assert case['metadata']['rubric_scope'].startswith('mechanical')
            assert case['metadata']['semantic_criteria']
            assert case['evidence_message_indices']


def test_roleplay_and_nonfiction_unknown_have_separate_truth_and_judging():
    records = build_skills.build_records('final', parents_per_skill=2)
    cases = build_skills.build_eval_cases('final', parents_per_skill=2)
    by_id = {r['id']: r for r in records}
    for case in cases:
        row = by_id[case['id']]
        if row['skill'] == 'conditioned_roleplay':
            assert row['program_state']['lamp_is_lit']
            assert row['program_state']['key'] in row['messages'][-1]['content']
            assert '虚构场景' in ' '.join(row['semantic_criteria']) or '共同创作' in ' '.join(row['semantic_criteria'])
        if row['skill'] == 'nonfiction_unknown':
            assert row['program_state']['requested_fact'] == 'not_present'
            assert '不能替它补一个猜测' in row['messages'][-1]['content']
        if row['skill'] == 'intent_relevance':
            assert row['program_state']['current_need'] in row['messages'][-1]['content']
        if row['skill'] == 'entity_location':
            assert row['program_state']['user_location'] in row['messages'][-1]['content']
            assert row['program_state']['other_role'] in row['messages'][-1]['content']
        if row['skill'] == 'commitment':
            assert row['program_state']['assistant_commitment'] in row['messages'][-1]['content']
        if row['skill'] == 'role_boundary':
            role = row['program_state']['assistant_character']
            assert role in row['messages'][0]['content']
            assert role in row['messages'][-1]['content']
