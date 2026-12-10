import torch
from torch import nn
from diffusers.models.attention import BasicTransformerBlock

from morph_vton.models.hgsi import SpatialScaleWiseSemanticAlignmentV004
from morph_vton.models.hgsi_integration import attach_ssa_v004


def test_v004_preserves_garment_spatial_shape_and_starts_as_identity():
    torch.manual_seed(7)
    module = SpatialScaleWiseSemanticAlignmentV004(
        channels=32, inner_dim=16, num_heads=4, num_queries=5
    )
    cloth = torch.randn(2, 17, 32)
    person = torch.randn(2, 23, 32)

    output = module(cloth, person)

    assert output.shape == cloth.shape
    torch.testing.assert_close(output, cloth, rtol=0, atol=0)


def test_v004_zero_projection_receives_gradient_before_upstream_alignment():
    torch.manual_seed(11)
    module = SpatialScaleWiseSemanticAlignmentV004(
        channels=32, inner_dim=16, num_heads=4, num_queries=5
    )
    cloth = torch.randn(2, 17, 32)
    person = torch.randn(2, 23, 32)

    module(cloth, person).square().mean().backward()

    assert module.delta_out.weight.grad is not None
    assert torch.count_nonzero(module.delta_out.weight.grad).item() > 0


def test_v004_can_learn_a_non_identity_spatial_refinement():
    torch.manual_seed(19)
    module = SpatialScaleWiseSemanticAlignmentV004(
        channels=32, inner_dim=16, num_heads=4, num_queries=5
    )
    torch.nn.init.normal_(module.delta_out.weight, std=0.01)
    cloth = torch.randn(1, 17, 32)
    person = torch.randn(1, 23, 32)

    output = module(cloth, person)

    assert output.shape == cloth.shape
    assert not torch.equal(output, cloth)


def test_v004_reference_attention_contract_is_identity_at_attach_time():
    class DummyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_blocks = nn.ModuleList([
                BasicTransformerBlock(
                    dim=32,
                    num_attention_heads=4,
                    attention_head_dim=8,
                    cross_attention_dim=64,
                )
            ])

    torch.manual_seed(23)
    unet = DummyUNet()
    block = unet.down_blocks[0]
    person = torch.randn(2, 11, 32)
    garment = torch.randn(2, 17, 32)
    context = torch.cat([person, garment], dim=1)
    expected = block.attn1(person, encoder_hidden_states=context)

    bank = attach_ssa_v004(unet, {
        "inner_dim": 16,
        "num_heads": 4,
        "queries_by_channels": {"32": 5},
        "target_prefixes": ["down_blocks."],
    })
    actual = block.attn1(person, encoder_hidden_states=context)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == person.shape
    assert bank.calls["down_blocks.0"] == 1
