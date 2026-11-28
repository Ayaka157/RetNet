"""Candidate acquisition must preserve identity and avoid false long-chat labels."""
from scripts.longdialog.collect import select_candidate


class Words:
    def encode_batch(self, texts):
        return [list(range(len(text.split()))) for text in texts]


def row(last="second answer"):
    return {
        "conversation_hash": "opaque",
        "language": "Chinese", "model": "gpt-4o", "turn": 2,
        "toxic": False, "redacted": False,
        "hashed_ip": "must-not-propagate", "header": {"secret": "private"},
        "conversation": [
            {"role": "user", "content": "first question", "hashed_ip": "nested-private"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": last},
        ],
    }


def select(value):
    return select_candidate(value, Words(), min_turns=2, min_tokens=1, max_tokens=1000)


def test_candidate_keeps_parent_group_across_prefix_variants_without_private_fields():
    short = row()
    longer = row()
    longer["conversation_hash"] = "different-full-history-hash"
    longer["conversation"] += [{"role": "user", "content": "third question"},
                               {"role": "assistant", "content": "third answer"}]
    a, reason = select(short)
    b, _ = select(longer)
    assert reason == "accepted_candidate"
    assert a["group_id"] == b["group_id"]
    assert a["id"] != b["id"]
    assert set(a["messages"][0]) == {"role", "content"}
    assert "hashed_ip" not in a and "header" not in a
    assert a["qualification"] == "unreviewed_candidate"


def test_single_large_message_is_not_mislabeled_long_conversation():
    value = row("word " * 500)
    result, reason = select(value)
    assert result is None
    assert reason == "single_message_dominated"


def test_incomplete_or_empty_turns_are_rejected_instead_of_joined():
    value = row()
    value["conversation"][-1]["role"] = "user"
    assert select(value) == (None, "incomplete_or_invalid_roles")
    value = row()
    value["conversation"][1]["content"] = "  "
    assert select(value) == (None, "empty_or_nontext_message")
