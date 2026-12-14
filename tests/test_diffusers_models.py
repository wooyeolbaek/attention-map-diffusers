"""Small real denoisers, including the multi-stage and KV-cache call paths."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import diffusers

from attention_map_diffusers import AttentionCapture


RELATIONS = ("image->text", "text->image", "text->text", "image->image")


def forward(model, inputs):
    with torch.no_grad():
        return model(**inputs, return_dict=False)[0]


def probabilities(query, key, mask=None):
    scores = query.transpose(1, 2) @ key.transpose(1, 2).transpose(-1, -2)
    scores = scores * query.shape[-1] ** -0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(-1).mean(1, keepdim=True)


@pytest.mark.parametrize("fused", [False, True])
def test_flux1_forward(fused):
    from diffusers.models.transformers import transformer_flux as flux

    model = flux.FluxTransformer2DModel(in_channels=4, num_layers=1, num_single_layers=1,
                                        attention_head_dim=8, num_attention_heads=2,
                                        joint_attention_dim=8, pooled_projection_dim=8,
                                        axes_dims_rope=(2, 2, 4)).eval()
    if fused:
        for module in model.modules():
            if isinstance(module, flux.FluxAttention):
                module.fuse_projections()
    inputs = dict(hidden_states=torch.randn(1, 6, 4), encoder_hidden_states=torch.randn(1, 3, 8),
                  pooled_projections=torch.randn(1, 8), timestep=torch.tensor([0.5]),
                  txt_ids=torch.zeros(3, 3), img_ids=torch.cartesian_prod(torch.arange(1), torch.arange(2), torch.arange(3)))
    with patch.object(flux, "dispatch_attention_fn", wraps=flux.dispatch_attention_fn) as calls:
        expected = forward(model, inputs)
    with AttentionCapture(SimpleNamespace(transformer=model), relations=RELATIONS,
                          timesteps=[0.5], layers=["transformer_blocks.0"], mode="exact") as cap:
        forward(model, dict(inputs, timestep=torch.tensor([0.25])))
        assert not cap.records
        actual = forward(model, inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(cap.records) == 8
    for block, call in zip(("transformer_blocks", "single_transformer_blocks"), calls.call_args_list):
        probs = probabilities(*call.args[:2])
        records = [r for r in cap.records if r.layer_id == f"transformer.{block}.0.attn"]
        assert {r.relation for r in records} == set(RELATIONS)
        for r in records:
            torch.testing.assert_close(r.data, probs[:, :, slice(*r.q_range), slice(*r.k_range)].to(r.data.device))


def test_wan_two_stages_restore_after_exception():
    def stage():
        return diffusers.WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2,
            attention_head_dim=12, in_channels=4, out_channels=4, text_dim=16, freq_dim=16,
            ffn_dim=32, num_layers=1, rope_max_seq_len=32).eval()

    pipe = SimpleNamespace(transformer=stage(), transformer_2=stage())
    processors = [dict(m.attn_processors) for m in vars(pipe).values()]
    inputs = dict(hidden_states=torch.randn(1, 4, 2, 4, 6), encoder_hidden_states=torch.randn(1, 4, 16))
    with pytest.raises(RuntimeError, match="end of run"):
        with AttentionCapture(pipe, relations=["video->text", "video->video"], timesteps="all",
                              query_indices=[0]) as cap:
            for t in (900, 200):
                forward(pipe.transformer if t >= 500 else pipe.transformer_2,
                        dict(inputs, timestep=torch.tensor([t])))
            raise RuntimeError("end of run")
    assert {(r.layer_id.split(".")[0], r.timestep, r.relation) for r in cap.records} == {
        (stage, t, rel) for stage, t in [("transformer", 900), ("transformer_2", 200)]
        for rel in ["video->text", "video->video"]}
    assert all((r.q_shape.frames, r.q_shape.height, r.q_shape.width) == (2, 2, 3) for r in cap.records)
    assert processors == [m.attn_processors for m in vars(pipe).values()]


def test_flux3_rectangular_joint_and_mode_blocks():
    flux = pytest.importorskip("diffusers.models.transformers.transformer_flux3")
    model = flux.Flux3Transformer2DModel(in_channels=4, cond_in_channels=4, num_layers=1,
        num_single_layers=1, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=8,
        timestep_channels=32, axes_dims_rope=[4]*4).eval()
    inputs = dict(hidden_states=torch.randn(1, 6, 4), encoder_hidden_states=torch.randn(1, 4, 8),
                  timestep=torch.tensor([0.75]), txt_ids=torch.zeros(4, 4),
                  img_ids=torch.cartesian_prod(torch.arange(1), torch.arange(2), torch.arange(3), torch.arange(1)) * 0.5)
    expected = forward(model, inputs)
    with AttentionCapture(SimpleNamespace(transformer=model), relations=RELATIONS) as cap:
        actual = forward(model, inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(cap.records) == 6
    assert cap.compute().validate()["status"] == "pass"
    assert all((r.q_shape.height, r.q_shape.width) == (2, 3) for r in cap.records if r.q_shape)


def test_qwen_batch_mask():
    from diffusers.models.transformers import transformer_qwenimage as qwen

    model = qwen.QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4,
        num_layers=1, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=16,
        axes_dims_rope=(8, 4, 4)).eval()
    inputs = dict(hidden_states=torch.randn(2, 6, 16), encoder_hidden_states=torch.randn(2, 4, 16),
                  timestep=torch.ones(2), img_shapes=[[(1, 2, 3)]]*2,
                  encoder_hidden_states_mask=torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool))
    with patch.object(qwen, "dispatch_attention_fn", wraps=qwen.dispatch_attention_fn) as calls:
        expected = forward(model, inputs)
    with AttentionCapture(SimpleNamespace(transformer=model), relations=RELATIONS, mode="exact") as cap:
        actual = forward(model, inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    call = calls.call_args
    probs = probabilities(*call.args[:2], call.kwargs["attn_mask"])
    assert len(cap.records) == 4
    for r in cap.records:
        torch.testing.assert_close(r.data, probs[:, :, slice(*r.q_range), slice(*r.k_range)].to(r.data.device))
        if r.relation.endswith("text"):
            assert r.data[0, ..., 2:].count_nonzero() == 0


def test_qwen21_cache():
    qwen = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")
    model = qwen.QwenImage21Transformer2DModel(patch_size=1, in_channels=4, out_channels=4,
        num_layers=1, attention_head_dim=16, num_attention_heads=2, context_in_dim=8,
        mlp_ratio=2, axes_dims_rope=(4, 6, 6)).eval()
    inputs = dict(hidden_states=torch.randn(1, 8, 4), encoder_hidden_states=torch.randn(1, 3, 8),
                  img_shapes=[[(1, 2, 4)]], img_mask=torch.tensor([[0, 0, 0, 1, 1]]).bool(),
                  encoder_hidden_states_mask=torch.tensor([[1, 1, 0]]).bool())

    def run():
        cache = qwen.QwenImage21KVCache(1)
        return [forward(model, dict(inputs, kv_cache=cache, kv_cache_mode=mode, timestep=torch.tensor([t])))
                for mode, t in [("extract", 0.75), ("cached", 0.25)]]

    expected = run()
    with AttentionCapture(SimpleNamespace(transformer=model), relations=RELATIONS, timesteps="all", mode="exact") as cap:
        actual = run()
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(cap.records) == 5
    for r in cap.records:
        if r.relation.endswith("text"):
            assert r.k_range == (0, 3)
            assert r.data[..., 2].count_nonzero() == 0
        if r.relation == "text->text":
            assert r.metadata["cache_stage"] == "extract"
            assert torch.triu(r.data, diagonal=1).count_nonzero() == 0


@pytest.mark.parametrize("references", [[], [(1, 2), (2, 2)]])
def test_minimax_packed_positions(references, tmp_path):
    from PIL import Image

    mm = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3_image")
    model = mm.MiniMaxH3ImageTransformer2DModel(num_attention_heads=2, attention_head_dim=16,
        hidden_size=24, num_layers=1, num_refiner_layers=1, ffn_dim=32, in_channels=4,
        patch_size=(1, 2, 2), text_dim=8, freq_dim=8, time_embed_hidden_dim=24,
        time_embed_dim=16, rope_freq_dim=2, num_pdd_heads=3).eval()
    grids = references + [(2, 3)]
    coords = [(0, 0, 0), (1, 0, 0), (2, 0, 0)] + [
        (asset + 3, y, x) for asset, (h, w) in enumerate(grids) for y in range(h) for x in range(w)]
    rows = torch.randperm(len(coords))
    positions = torch.zeros(len(coords), 3)
    positions[rows] = torch.tensor(coords).float()
    tags = torch.zeros(len(rows), dtype=torch.long)
    tags[rows[:3]] = 1
    inputs = dict(hidden_states=torch.randn(1, len(rows)-3, 16), encoder_hidden_states=torch.randn(1, 3, 8),
                  position_ids=positions, token_tags=tags, timestep=torch.tensor([0.25]),
                  timestep_indices=torch.zeros_like(tags), image_indices=rows[3:], text_indices=rows[:3],
                  pdd_step_index=0)
    with patch.object(mm, "dispatch_attention_fn", wraps=mm.dispatch_attention_fn) as calls:
        expected = forward(model, inputs)
    with AttentionCapture(SimpleNamespace(transformer=model), relations=RELATIONS, mode="exact") as cap:
        actual = forward(model, inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probs = probabilities(*calls.call_args.args[:2])[:, :, rows][:, :, :, rows]
    records = [r for r in cap.records if "token_refiner" not in r.layer_id]
    assert len(records) == (len(grids)+1)**2
    for r in records:
        torch.testing.assert_close(r.data, probs[:, :, slice(*r.q_range), slice(*r.k_range)].to(r.data.device))
        for asset, grid in [(r.metadata["query_asset"], r.q_shape), (r.metadata["key_asset"], r.k_shape)]:
            if grid:
                i = -1 if asset == "target" else int(asset.split("-")[-1])
                assert (grid.height, grid.width) == grids[i]
    maps = cap.compute()
    assert maps.validate()["status"] == "pass"
    sources = [Image.new("RGB", (w*16, h*16)) for h, w in grids]
    manifest = maps.save(tmp_path, images=sources[-1:], reference_images=sources[:-1])
    for i in range(len(references)):
        assert manifest["relations"][f"text->image/text-to-reference-{i}"]["aggregate"]


def test_flux3_encoder_caption_and_padding(tmp_path):
    from PIL import Image
    from attention_map_diffusers.visualization import VisualizationConfig

    flux = pytest.importorskip("diffusers.models.transformers.transformer_flux3")

    class Encoder(torch.nn.Module):
        def forward(self, input_ids):
            return input_ids

    tokenizer = SimpleNamespace(convert_ids_to_tokens=lambda ids: ["fox", "snow", "<pad>"][:len(ids)])
    pipe = SimpleNamespace(transformer=flux.Flux3Transformer2DModel(in_channels=4, cond_in_channels=4,
        num_layers=0, num_single_layers=1, attention_head_dim=16, num_attention_heads=2,
        joint_attention_dim=8, timestep_channels=32, axes_dims_rope=[4]*4),
        tokenizer=SimpleNamespace(tokenizer=tokenizer), text_encoder=Encoder())
    with AttentionCapture(pipe, relations=["image->text"], mode="exact") as cap:
        pipe.text_encoder(input_ids=torch.tensor([[1, 2, 0]]))
        forward(pipe.transformer, dict(hidden_states=torch.randn(1, 6, 4), encoder_hidden_states=torch.randn(1, 3, 8),
            timestep=torch.ones(1), txt_ids=torch.zeros(3, 4),
            img_ids=torch.cartesian_prod(torch.arange(1), torch.arange(2), torch.arange(3), torch.arange(1)) * 0.5))
    maps = cap.compute()
    assert maps.metadata["encoder_tokens"] == [["fox", "snow", "<pad>"]]
    maps.save(tmp_path, prompts=["expanded fox caption"], images=[Image.new("RGB", (48, 32))],
              visualization_config=VisualizationConfig(save_aggregate=True))
    assert any("snow" in path.name for path in tmp_path.rglob("*.png"))
