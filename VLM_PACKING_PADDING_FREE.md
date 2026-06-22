# VLM packing & padding-free support (LLaVA-style models)

This document records the changes that enable **packing** and **padding-free** training for
vision-language models (VLMs) in `SFTTrainer`, using LLaVA as the reference model.

## Motivation

Previously `SFTTrainer` rejected both packing and padding-free for VLMs:

```python
if self._is_vlm and args.packing:
    raise ValueError("Packing is not supported for vision-language models. ...")
if self._is_vlm and args.padding_free:
    raise ValueError("Padding-free training is yet not supported for vision-language models. ...")
```

VLM batches mix a token sequence (`input_ids`) with modality features (`pixel_values`,
`image_grid_thw`, …) that are **not aligned** to the token sequence. Packing/flattening logic
assumed every column was token-aligned, so it could not handle these feature tensors.

## Core idea: feature columns vs. sequence-aligned columns

We split a processor's output columns into two groups:

- **Sequence-aligned columns** — one value per token, packed/flattened like `input_ids`:
  `{input_ids, labels, completion_mask, assistant_masks, token_type_ids}`.
- **Feature columns** — everything else a processor emits (`pixel_values`, `image_grid_thw`,
  `smiles_input_ids`, …). These carry their own leading "item" dimension (number of images /
  molecules) and are merged into the token stream **inside the model** via `masked_scatter`.

Each modality placeholder token in `input_ids` (e.g. `<image>`) reserves a position the model fills
from a feature column. As long as a feature-bearing document is never truncated mid-sequence, the
token↔feature alignment is preserved through packing.

This works for **LLaVA-style 1D-RoPE models**, which consume `position_ids` under FlashAttention. It
does **not** work for 3D-mRoPE models such as Qwen2-VL.

## Changes by file

### `trl/data_utils.py` — packing feature columns

`_pack_bfd` and `pack_dataset` gained a `feature_columns` parameter:

- Token columns are packed by concatenation up to `seq_length` as before.
- Feature columns are **regrouped per packed row**: each packed row holds the ordered feature values
  of the documents that landed in that row (one extra list level), to be concatenated later by the
  collator. The same non-empty filter and `reorder` permutation are applied to keep rows aligned, and
  `bin_offsets` (documents per packed row) is used to build the regrouped `ListArray`.
- Feature columns are **only supported with the `"bfd"` strategy**. `"bfd_split"` and `"wrapped"` cut
  documents mid-sequence, which would desync features from their placeholder tokens — guarded with an
  explicit `ValueError`, plus an `assert` inside `_pack_bfd`'s split branch.

### `trl/trainer/sft_trainer.py`

**`SEQUENCE_ALIGNED_COLUMNS` / `get_feature_columns()`** — module-level helper to classify processor
output columns (everything not sequence-aligned and not `seq_lengths` is a feature column).

**`DataCollatorForLanguageModeling`** — two new fields:

- `feature_columns` — assembles each feature column. After packing, a row holds a list of its member
  documents' feature tensors; the collator flattens `examples → packed documents → items` into a flat
  list of per-item tensors and pad-stacks them to `[total_items, *max_item_dims]`, preserving the
  order placeholders appear in the flattened sequence. Padding value `0` is safe because padded
  positions are masked by the corresponding attention/mask feature column inside the model.
- `feature_placeholder_ids` — modality placeholder tokens (e.g. `<image>`) are set to `-100` in the
  final `labels` so they are excluded from the loss (their embeddings are overwritten by
  `masked_scatter`). Applied to the padded/flattened labels so it holds for every loss path,
  including chunked cross-entropy.

**Removed the VLM packing / padding-free guards.** Replaced with a comment explaining the supported
path and its constraints (LLaVA-style 1D-RoPE; not Qwen2-VL). The `assistant_only_loss` guard for
VLMs remains.

**`self._pretokenize_vlm`** — new flag: `self._is_vlm and (args.packing or self.padding_free)`. It
selects the pre-tokenized feature-column path instead of the on-the-fly
`DataCollatorForVisionLanguageModeling`:

- Collator selection, `max_length` enforcement, and the "skip dataset preparation" decision were all
  rewired from `self._is_vision_dataset` to `on_the_fly_vision = self._is_vision_dataset and not
  self._pretokenize_vlm`, so the pre-tokenized path uses `DataCollatorForLanguageModeling` and *does*
  run dataset preparation.
- After dataset preparation, the trainer computes `self._feature_columns` and pushes them (plus the
  config-derived `feature_placeholder_ids`, read from `image_token_id` / `image_token_index` /
  `video_token_id` / `smiles_token_index`) onto the collator.
- `_signature_columns` for the pre-tokenized VLM path keeps the token columns, packing metadata, and
  the feature columns so `remove_unused_columns` does not drop them.

**`_tokenize_multimodal()`** — new method run via `dataset.map` for the pre-tokenized VLM path. Runs
the full processor so placeholders are expanded in `input_ids` and modality features are materialized
as feature columns. `attention_mask` is dropped (the collator regenerates it). Supports both
language-modeling (`messages` / text field) and prompt-completion datasets; prompt-completion also
emits a `completion_mask` (modality content lives in the prompt).

**`_prepare_dataset`** — for VLMs, branches to `_tokenize_multimodal`, computes `feature_columns`,
includes them in the packing column selection and in `pack_dataset(..., feature_columns=...)`, and
preserves them through the Liger-kernel column pruning.

## Tests

- `tests/test_data_utils.py`
  - `test_with_feature_column` — feature column regrouped per packed row.
  - `test_feature_column_rejected_for_non_bfd` — `ValueError` for `bfd_split` / `wrapped`.
- `tests/test_sft_trainer.py`
  - `test_padding_free_feature_columns` / `test_packing_feature_columns` — collator assembly.
  - `test_train_vlm_packing` — end-to-end packing on `tiny-LlavaForConditionalGeneration` (CPU/eager).
  - `test_train_vlm_padding_free` — end-to-end padding-free with FlashAttention 2 (correctness path).
  - `test_train_vlm_packing_liger` — VLM + packing + Liger kernels (feature columns survive pruning).

## Constraints / caveats

- Only **LLaVA-style 1D-RoPE** VLMs are supported. 3D-mRoPE models (e.g. Qwen2-VL) are not.
- Feature-bearing documents must not be truncated mid-sequence — use a `max_length` large enough, and
  only the `"bfd"` packing strategy.
- `assistant_only_loss` remains unsupported for VLMs.
