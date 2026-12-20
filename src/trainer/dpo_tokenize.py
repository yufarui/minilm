"""DPO 文本切分：按字符边界从 prompt+completion 的联合编码中拆出 completion。

TRL 1.0 对字符串样本分别编码 ``prompt`` 与 ``prompt+chosen/rejected``，再用
``len(prompt_ids)`` 切片。本仓库 BBPE tokenizer 会把 prompt 末尾空格与回答首词
合并成一个 token（例如 ``\"is \" + \"Paris\"`` → ``\"ĠParis\"``），此时独立编码的
prompt 不再是拼接序列的前缀，切片会丢掉回答开头甚至整段回答。
"""

from __future__ import annotations

import logging
from typing import Any

from accelerate import PartialState
from datasets import Dataset, IterableDataset
from transformers import PreTrainedTokenizerBase, ProcessorMixin
from trl import DPOTrainer
from trl.data_utils import extract_prompt, is_conversational
from trl.trainer.dpo_config import DPOConfig

logger = logging.getLogger(__name__)


def _as_id_list(ids: Any) -> list[int]:
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return [int(x) for x in ids]


def split_prompt_completion_ids(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    completion: str,
) -> tuple[list[int], list[int]]:
    """联合编码 ``prompt+completion``，把完全落在 prompt 字符区间内的 token 划给 prompt。

    跨越 prompt/completion 边界的 token 归入 completion，这样
    ``prompt_ids + completion_ids`` 仍等于拼接文本的编码，且回答 token 不会被切掉。
    """
    full = prompt + completion
    encoded = tokenizer(
        full,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    input_ids = _as_id_list(encoded["input_ids"])
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise ValueError("DPO 边界切分需要 fast tokenizer 的 offset_mapping")
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()

    cut = len(prompt)
    prompt_ids: list[int] = []
    completion_ids: list[int] = []
    for token_id, span in zip(input_ids, offsets, strict=True):
        end = int(span[1])
        if end <= cut:
            prompt_ids.append(token_id)
        else:
            completion_ids.append(token_id)
    return prompt_ids, completion_ids


def tokenize_dpo_text_example(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    chosen: str,
    rejected: str,
) -> dict[str, list[int]]:
    """把一条字符串偏好样本切成 TRL collator 所需的 prompt/chosen/rejected ids。"""
    chosen_prompt_ids, chosen_ids = split_prompt_completion_ids(tokenizer, prompt, chosen)
    rejected_prompt_ids, rejected_ids = split_prompt_completion_ids(tokenizer, prompt, rejected)
    if chosen_prompt_ids == rejected_prompt_ids:
        prompt_ids = chosen_prompt_ids
    else:
        # chosen/rejected 与 prompt 的 BPE 合并方式不一致时，无法共享同一 prompt 前缀。
        # 回退到独立编码 prompt，至少保持与 TRL 原行为一致。
        logger.warning(
            "DPO chosen/rejected 的 prompt token 前缀不一致，回退到独立 prompt 编码。"
        )
        prompt_ids = _as_id_list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        chosen_full = _as_id_list(
            tokenizer(prompt + chosen, add_special_tokens=True)["input_ids"]
        )
        rejected_full = _as_id_list(
            tokenizer(prompt + rejected, add_special_tokens=True)["input_ids"]
        )
        chosen_ids = chosen_full[len(prompt_ids) :]
        rejected_ids = rejected_full[len(prompt_ids) :]
    return {
        "prompt_ids": prompt_ids,
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
    }


class MiniLMDpoTrainer(DPOTrainer):
    """字符串偏好样本用字符边界切分，避免 BPE 合并截断回答。"""

    def _prepare_dataset(
        self,
        dataset: Dataset | IterableDataset,
        processing_class: PreTrainedTokenizerBase | ProcessorMixin,
        args: DPOConfig,
        dataset_name: str,
    ) -> Dataset | IterableDataset:
        first_example = next(iter(dataset))
        if "prompt" in first_example and is_conversational(first_example):
            return super()._prepare_dataset(
                dataset, processing_class, args, dataset_name
            )
        if isinstance(processing_class, ProcessorMixin) or not getattr(
            processing_class, "is_fast", False
        ):
            return super()._prepare_dataset(
                dataset, processing_class, args, dataset_name
            )

        map_kwargs: dict[str, Any] = {}
        if isinstance(dataset, Dataset):
            map_kwargs["num_proc"] = args.dataset_num_proc

        with PartialState().main_process_first():
            first_example = next(iter(dataset))
            if "prompt" not in first_example:
                if isinstance(dataset, Dataset):
                    map_kwargs["desc"] = f"Extracting prompt from {dataset_name} dataset"
                dataset = dataset.map(extract_prompt, **map_kwargs)

            first_example = next(iter(dataset))
            if is_conversational(first_example):
                return super()._prepare_dataset(
                    dataset, processing_class, args, dataset_name
                )

            if isinstance(dataset, Dataset):
                map_kwargs["desc"] = f"Adding EOS to {dataset_name} dataset"

            def add_eos(example: dict[str, Any], eos_token: str) -> dict[str, Any]:
                if not example["chosen"].endswith(eos_token):
                    example["chosen"] = example["chosen"] + eos_token
                if not example["rejected"].endswith(eos_token):
                    example["rejected"] = example["rejected"] + eos_token
                return example

            dataset = dataset.map(
                add_eos,
                fn_kwargs={"eos_token": processing_class.eos_token},
                **map_kwargs,
            )

            if isinstance(dataset, Dataset):
                map_kwargs["desc"] = f"Tokenizing {dataset_name} dataset"

            def tokenize_fn(
                example: dict[str, Any], processing_class: PreTrainedTokenizerBase
            ) -> dict[str, list[int]]:
                return tokenize_dpo_text_example(
                    processing_class,
                    example["prompt"],
                    example["chosen"],
                    example["rejected"],
                )

            dataset = dataset.map(
                tokenize_fn,
                fn_kwargs={"processing_class": processing_class},
                **map_kwargs,
            )

        return dataset
