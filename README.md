# Inference Engine

A CPU inference engine for GPT-2 written in Go with only the standard library. It takes token IDs as input and generates new IDs.

## Core features

- Safetensors loading, token and position embeddings, causal multi-head attention, and GELU feed-forward layers.
- A per-request KV cache that reuses previous keys and values during decoding.
- Parallel attention heads and vocabulary logits using Go worker groups.
- Greedy decoding, temperature scaling, top-p sampling, and token streaming.

## Quick start

Install Go 1.26 or newer. From the repository root, run the bundled [tiny model](examples/tiny).

```sh
tiny=examples/tiny
./run.sh generate "$tiny/model.safetensors" "$tiny/config.json" "$tiny/ids.json" "$tiny/tokens.json"
```

The prompt `[0,1]` produces `[1,1,1]`. Replace `generate` with `stream` to receive one ID per line as it is generated.

For GPT-2, put compatible weights and config in `assets/`. Save them as `model.safetensors` and `config.json`. The weights use names such as `wte.weight` and `h.0.attn.c_attn.weight`. The config must include `n_embd`, `n_head`, and `n_layer`.

```sh
work=$(mktemp -d)
echo '[464,3139,286,4881,318]' > "$work/ids.json"
echo '{"count":6}' > "$work/tokens.json"
./run.sh generate assets/model.safetensors assets/config.json "$work/ids.json" "$work/tokens.json"
```

“The capital of France is” generates `[262,3139,286,262,4141,2066]`. For sampling, set a positive `temperature` and optional `top_p` in the token settings and pipe one random draw in `[0,1)` per token to stdin.

Use `inspect`, `embed`, `attn`, `block`, or `logits` to examine intermediate results. See the [CLI](app/main.go) for argument order.

## GPT-2 benchmarks

Generating six tokens took **304–434 ms** with parallel attention and logits, a **1.46× speedup** overall. Token IDs and logits matched the sequential baseline.

- Apple M5 Pro, 15 logical CPUs, Go 1.26.4
- GPT-2 FP32, greedy decoding, KV cache, one request at a time
- 12 attention workers and 14 logits workers
- Median of five warm runs per prompt, excluding 439 ms of model loading

Each pair shows sequential → parallel. Decode throughput covers the five tokens after the first.

| Prompt | Input tokens | First token (ms) | Total (ms) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| The capital of France is | 5 | 170 → 145 | 460 → 304 | 17.3 → 31.4 |
| The quick brown fox jumps over | 6 | 201 → 174 | 494 → 333 | 17.0 → 31.4 |
| Once upon a time, there was a | 8 | 260 → 234 | 561 → 395 | 16.6 → 31.0 |
| The Earth revolves around the | 5 | 177 → 149 | 481 → 315 | 16.5 → 30.1 |
| In the middle of the night, I heard | 9 | 297 → 270 | 604 → 434 | 16.3 → 30.6 |

[MIT License](LICENSE)
