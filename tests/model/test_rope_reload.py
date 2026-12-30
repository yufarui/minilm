import torch

from src.config.model_config import MiniLMConfig
from src.model.model import MiniLmForCausalLM


def _reload_and_compare(cfg: MiniLMConfig, tmp_path) -> None:
    torch.manual_seed(0)
    model = MiniLmForCausalLM(cfg).eval()
    input_ids = (torch.arange(1, 33).unsqueeze(0) % cfg.vocab_size).clamp_min(1)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        expected_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        expected_inv_freq = model.model.rotary_emb.inv_freq.detach().clone()

    save_dir = tmp_path / "ckpt"
    model.save_pretrained(save_dir)
    reloaded = MiniLmForCausalLM.from_pretrained(save_dir).eval()

    assert torch.allclose(reloaded.model.rotary_emb.inv_freq.cpu(), expected_inv_freq.cpu())
    assert torch.allclose(
        reloaded.model.rotary_emb.origin_inv_freq.cpu(),
        expected_inv_freq.cpu(),
    )
    with torch.no_grad():
        actual_logits = reloaded(input_ids=input_ids, attention_mask=attention_mask).logits
    assert torch.allclose(actual_logits, expected_logits, atol=1e-5, rtol=1e-5)


def test_from_pretrained_restores_default_rope_inv_freq(tmp_path):
    cfg = MiniLMConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        inference_rope_scaling=False,
        moe_enable=False,
        use_flash_attention=False,
        max_position_embeddings=64,
    )
    _reload_and_compare(cfg, tmp_path)


def test_from_pretrained_restores_yarn_rope_inv_freq(tmp_path):
    cfg = MiniLMConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        inference_rope_scaling=True,
        moe_enable=False,
        use_flash_attention=False,
        max_position_embeddings=64,
    )
    _reload_and_compare(cfg, tmp_path)
