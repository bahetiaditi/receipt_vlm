"""QLoRA fine-tuning: training examples, the label-masking collator, LoRA setup, the loop.

torch, transformers and peft are imported inside functions or in modules that only the
training path imports, so the base package (and its CPU tests) installs without them.
"""
