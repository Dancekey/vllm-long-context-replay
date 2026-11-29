"""Deterministic token IDs for a fixed synthetic workload."""

import random


VOCAB_LOW = 4000
VOCAB_HIGH = 11999


def shared_prefix_length(prompt_len, ratio, cap):
    return min(int(prompt_len * ratio), cap) // 512 * 512


def materialize(plan, index, variant):
    row = plan["requests"][index]
    seed = plan["seed"]
    length = row["prompt_len"]
    suffix_rng = random.Random(f"suffix:{seed}:{index}")
    first = VOCAB_LOW + index % (VOCAB_HIGH - VOCAB_LOW + 1)
    prompt = [first] + [suffix_rng.randint(VOCAB_LOW, VOCAB_HIGH) for _ in range(length - 1)]
    if variant != "cold" and row["shared_prefix_tokens"]:
        prefix_id = row[f"{variant}_prefix_id"]
        count = row["shared_prefix_tokens"]
        prefix_rng = random.Random(f"prefix:{seed}:{prefix_id}")
        prompt[:count] = [VOCAB_LOW + prefix_id] + [
            prefix_rng.randint(VOCAB_LOW, VOCAB_HIGH) for _ in range(count - 1)
        ]
    return {"prompt": prompt, "max_tokens": row["output_len"]}
