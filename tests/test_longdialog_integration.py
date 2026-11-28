"""CPU integration: packed target codes -> trained GLA -> reusable HF export."""
import torch

from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig
from scripts.longdialog.data import pack_conversation


class TinyTokenizer:
    bos_id, eos_id, pad_id = 1, 2, 0

    def encode(self, text):
        return [3 + ord(c) % 60 for c in text]


def test_conversation_pack_mixed_objective_optimizer_and_export(tmp_path):
    torch.manual_seed(37)
    base = {
        "id": "one", "group_id": "parent", "source": "integration_fixture",
        "messages": [{"role": "user", "content": "我叫青竹。"},
                     {"role": "assistant", "content": "我记下了。"},
                     {"role": "user", "content": "我的称呼？"},
                     {"role": "assistant", "content": "青竹。"}],
    }
    dialogue = pack_conversation({**base, "objective": "dialogue"}, TinyTokenizer(), 128)
    memory = pack_conversation({**base, "objective": "memory"}, TinyTokenizer(), 128)
    ids = torch.tensor([dialogue["ids"], memory["ids"], dialogue["ids"]])
    codes = torch.tensor([dialogue["wcode"], memory["wcode"], dialogue["wcode"]])
    codes[2] = torch.where(codes[2] != 0, 3, 0)
    cfg = RetNetHFConfig(vocab_size=64, d_model=16, num_layers=1, num_heads=2,
                        value_dim=32, ffn_dim=32, dropout=0, use_growth_ln=False,
                        use_gla=True, gla_rank=2, gla_layers=[0], mode="chunkwise",
                        chunk_size=8, objective_loss_weights={"dialogue": .5, "memory": .25, "lm": .25})
    model = RetNetForCausalLM(cfg).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before = model.embedding.weight.detach().clone()
    for _ in range(2):
        optimizer.zero_grad()
        loss = model(input_ids=ids[:, :-1], labels=ids[:, 1:], wcodes=codes[:, 1:]).loss
        assert torch.isfinite(loss)
        loss.backward()
        assert model.blocks[0].msr.gate.w2.weight.grad.dtype == torch.float32
        assert torch.isfinite(model.blocks[0].msr.gate.w2.weight.grad).all()
        optimizer.step()
    assert not torch.equal(model.embedding.weight, before)
    model.eval()
    with torch.inference_mode():
        expected = model(input_ids=ids[:, :-1], labels=ids[:, 1:], wcodes=codes[:, 1:]).loss
    destination = tmp_path / "export"
    model.save_pretrained(destination)
    restored = RetNetForCausalLM.from_pretrained(destination).eval()
    assert restored.config.objective_loss_weights == {"dialogue": .5, "memory": .25, "lm": .25}
    with torch.inference_mode():
        actual = restored(input_ids=ids[:, :-1], labels=ids[:, 1:], wcodes=codes[:, 1:]).loss
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
