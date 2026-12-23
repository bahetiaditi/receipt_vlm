"""Batch examples for the model and mask everything except the answer.

Each sequence is the chat prefix exactly as at inference (the chat template with
``add_generation_prompt=True``: user turn with the image and the instruction, then the
opening of the assistant turn), followed by the target and the end-of-turn token. Only
the target and the end-of-turn token carry labels; prompt, image and padding tokens are
-100, so the loss teaches the answer and when to stop, never to predict the prompt.

The answer's token ids are tokenized on their own and must equal the last tokens of the
sequence. If a tokenizer ever merged characters across the prefix/answer boundary, that
check fails loudly instead of silently training on shifted labels.
"""

from __future__ import annotations

END_OF_TURN = "<|im_end|>"  # Qwen's end of an assistant turn; generation stops on it
IGNORE = -100


def chat_prefix(processor, prompt: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class Collator:
    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        if self.tokenizer.convert_tokens_to_ids(END_OF_TURN) in (None, self.tokenizer.unk_token_id):
            raise ValueError(f"tokenizer has no {END_OF_TURN} token")

    def answer_ids(self, target: str) -> list[int]:
        return self.tokenizer(target + END_OF_TURN, add_special_tokens=False)["input_ids"]

    def __call__(self, examples) -> dict:
        import torch

        texts = [chat_prefix(self.processor, ex.prompt) + ex.target + END_OF_TURN
                 for ex in examples]  # fmt: skip
        side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"  # answers end each row; padding after them
        try:
            batch = self.processor(text=texts, images=[ex.image for ex in examples],
                                   padding=True, return_tensors="pt")  # fmt: skip
        finally:
            self.tokenizer.padding_side = side
        ids, mask = batch["input_ids"], batch["attention_mask"]
        labels = torch.full_like(ids, IGNORE)
        for i, ex in enumerate(examples):
            answer = self.answer_ids(ex.target)
            end = int(mask[i].sum())
            start = end - len(answer)
            if ids[i, start:end].tolist() != answer:
                raise ValueError(
                    f"{ex.receipt_id}: answer tokens are not the sequence's last tokens "
                    "(tokenizer merged across the prompt boundary?)"
                )
            labels[i, start:end] = ids[i, start:end]
        batch["labels"] = labels
        return batch


def labelled_text(tokenizer, batch, row: int = 0) -> str:
    """The text that carries labels in one row: what the model is trained to write."""
    keep = batch["labels"][row] != IGNORE
    return tokenizer.decode(batch["input_ids"][row][keep], skip_special_tokens=False)
