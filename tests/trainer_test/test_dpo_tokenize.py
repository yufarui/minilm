import json
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer
from trl import DPOConfig

from src.config.model_config import MiniLMConfig
from src.dataset.dpo_dataset import DPODataset
from src.model.model import MiniLmForCausalLM
from src.trainer.dpo_tokenize import MiniLMDpoTrainer, tokenize_dpo_text_example
from src.util.path_util import resolve_under_project


def _load_tokenizer():
    tok_path = resolve_under_project(Path("tokenizer/minilm"))
    return AutoTokenizer.from_pretrained(str(tok_path), trust_remote_code=True)


def test_flat_dpo_keeps_completion_when_prompt_ends_with_space():
    tok = _load_tokenizer()
    prompt = "The capital of France is "
    chosen = "Paris" + tok.eos_token
    rejected = "London" + tok.eos_token

    # TRL 原切片会把合并后的回答 token 算进 prompt，chosen 只剩残片。
    prompt_ids = tok(prompt)["input_ids"]
    merged = tok(prompt + chosen)["input_ids"]
    assert merged[: len(prompt_ids)] != prompt_ids
    truncated = tok.decode(merged[len(prompt_ids) :])
    assert "Paris" not in truncated

    row = tokenize_dpo_text_example(tok, prompt, chosen, rejected)
    assert tok.decode(row["chosen_ids"]) == " Paris" + tok.eos_token
    assert tok.decode(row["rejected_ids"]) == " London" + tok.eos_token
    assert "Paris" in tok.decode(row["prompt_ids"] + row["chosen_ids"])
    assert tok.decode(row["prompt_ids"] + row["chosen_ids"]) == prompt + chosen
    assert tok.decode(row["prompt_ids"] + row["rejected_ids"]) == prompt + rejected


def test_chat_dpo_matches_prefix_split_on_recommended_format():
    tok = _load_tokenizer()
    chosen = [
        {"role": "user", "content": "The capital of France is"},
        {"role": "assistant", "content": "Paris"},
    ]
    rejected = [
        {"role": "user", "content": "The capital of France is"},
        {"role": "assistant", "content": "London"},
    ]
    trip = DPODataset._chat_triplet(chosen, rejected, tok)
    chosen_text = trip["chosen"] + tok.eos_token
    rejected_text = trip["rejected"] + tok.eos_token

    prompt_ids = tok(trip["prompt"])["input_ids"]
    full_chosen = tok(trip["prompt"] + chosen_text)["input_ids"]
    assert full_chosen[: len(prompt_ids)] == prompt_ids

    row = tokenize_dpo_text_example(tok, trip["prompt"], chosen_text, rejected_text)
    assert row["prompt_ids"] == prompt_ids
    assert row["chosen_ids"] == full_chosen[len(prompt_ids) :]
    assert tok.decode(row["chosen_ids"]).endswith(tok.eos_token)
    assert "Paris" in tok.decode(row["chosen_ids"])


def test_dpo_trainer_uses_untruncated_flat_completions(tmp_path: Path):
    tok = _load_tokenizer()
    data_path = tmp_path / "dpo.jsonl"
    data_path.write_text(
        json.dumps(
            {
                "prompt": "The capital of France is ",
                "chosen": "Paris",
                "rejected": "London",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = DPODataset(data_path).as_hf_dataset()
    tiny = MiniLMConfig(
        vocab_size=len(tok),
        pad_token_id=0,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        use_flash_attention=False,
        inference_rope_scaling=False,
        moe_enable=False,
    )
    model = MiniLmForCausalLM(tiny)
    ref = MiniLmForCausalLM(tiny)
    args = DPOConfig(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=1,
        max_steps=1,
        report_to=[],
        bf16=False,
        use_cpu=True,
        remove_unused_columns=False,
    )
    trainer = MiniLMDpoTrainer(
        model=model,
        ref_model=ref,
        args=args,
        train_dataset=dataset,
        processing_class=tok,
    )
    row = trainer.train_dataset[0]
    chosen_text = tok.decode(row["chosen_ids"])
    rejected_text = tok.decode(row["rejected_ids"])
    assert "Paris" in chosen_text
    assert "London" in rejected_text
    assert chosen_text.endswith(tok.eos_token)
    # 对照：若仍按独立 prompt 长度切片，Paris 会丢。
    raw = Dataset.from_list(
        [{"prompt": "The capital of France is ", "chosen": "Paris", "rejected": "London"}]
    )
    prompt_ids = tok(raw[0]["prompt"])["input_ids"]
    merged = tok(raw[0]["prompt"] + "Paris" + tok.eos_token)["input_ids"]
    assert "Paris" not in tok.decode(merged[len(prompt_ids) :])
