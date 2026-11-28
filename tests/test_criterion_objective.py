"""The retention criterion stays plain LM CE for objective-trained exports."""
import os
import pytest
import torch
import torch.nn.functional as F

from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig
_original_fast_flag = os.environ.get('RETNET_FAST_CHUNKWISE')
from scripts.repair.plan_eval import standard_lm_loss
if _original_fast_flag is None:
    os.environ.pop('RETNET_FAST_CHUNKWISE', None)
else:
    os.environ['RETNET_FAST_CHUNKWISE'] = _original_fast_flag


@pytest.mark.parametrize('weights', [None, {'dialogue': .5, 'memory': .3, 'lm': .2}])
def test_standard_criterion_ignores_training_objective_coefficients(weights):
    torch.manual_seed(37)
    model = RetNetForCausalLM(RetNetHFConfig(
        vocab_size=32, d_model=16, num_layers=1, num_heads=2, value_dim=32,
        ffn_dim=32, dropout=0, use_growth_ln=False, chunk_size=4,
        mode='parallel', objective_loss_weights=weights)).eval()
    ids = torch.randint(3, 32, (2, 8))
    labels = torch.randint(3, 32, (2, 8))
    with torch.no_grad():
        expected = F.cross_entropy(model(input_ids=ids).logits.reshape(-1, 32), labels.flatten())
        actual = standard_lm_loss(model, ids, labels)
    torch.testing.assert_close(actual, expected)
    assert model.config.objective_loss_weights == weights
