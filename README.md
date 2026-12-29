# Inference Engine

A Go implementation of a GPT-2-style transformer that reads Safetensors weights and generates token IDs using greedy decoding or top-p sampling. It uses only the Go standard library.

## Quick start

Install Go 1.26 or newer. From the repository root, run the included example:

```sh
./run.sh generate examples/tiny/model.safetensors examples/tiny/config.json examples/tiny/ids.json examples/tiny/tokens.json
```

Expected output:

```json
[1,1,1]
```

The prompt is `[0,1]`. The output contains only the three new token IDs. The bundled model has one layer, one attention head, two features per token, and three vocabulary entries. Its hand-picked weights make it useful for checking the math.

## Run each step

Build once and use the same executable for all seven commands:

```sh
go build -o inference-engine ./app
tiny=examples/tiny
./inference-engine inspect "$tiny/model.safetensors"
./inference-engine embed "$tiny/model.safetensors" "$tiny/ids.json"
./inference-engine attn "$tiny/model.safetensors" "$tiny/config.json" 0 "$tiny/input.json"
./inference-engine block "$tiny/model.safetensors" "$tiny/config.json" 0 "$tiny/input.json"
./inference-engine logits "$tiny/model.safetensors" "$tiny/config.json" "$tiny/ids.json"
./inference-engine generate "$tiny/model.safetensors" "$tiny/config.json" "$tiny/ids.json" "$tiny/tokens.json"
./inference-engine stream "$tiny/model.safetensors" "$tiny/config.json" "$tiny/ids.json" "$tiny/tokens.json"
```

| Command | Expected result |
| --- | --- |
| `inspect` | 16 tensor summaries, sorted by name |
| `embed` | `[[1,0],[0,1]]` |
| `attn` | `[[1,0],[0.33024,0.66976]]` |
| `block` | `[[2.84117,-1.15879],[-1.04716,2.72955]]` |
| `logits` | `[-0.999999,0.999999,0.999999]` |
| `generate` | `[1,1,1]` |
| `stream` | Three lines, each containing `1` |

Use `stream` to receive each new token ID as soon as the engine selects it. Both commands accept the same sampling settings.

Floating-point results are rounded here. The last two logits tie, so greedy decoding picks the lower ID, 1.

## Sample instead of decoding greedily

With only `count` in the token settings, `generate` picks the highest-scoring ID. To sample, set a positive `temperature` and optionally `top_p` (default 1). Supply one draw in [0, 1) per new token on standard input:

```sh
printf '0.6\n' | ./run.sh generate examples/tiny/model.safetensors examples/tiny/config.json examples/tiny/ids.json examples/tiny/sample.json
```

The example returns `[2]` because the draw selects the second of the two equally likely leading IDs.

## GPT-2 inference benchmarks

Six-token generation took **304–434 ms** across five prompts, **1.46× faster** overall with parallel attention heads and logits. All token IDs and logits matched the sequential baseline.

- **Hardware** — Apple M5 Pro, 15 logical CPUs, Go 1.26.4
- **Model** — GPT-2 FP32, greedy decoding, KV cache, one request at a time
- **Workers** — 12 for attention, 14 for logits
- **Timing** — Median of five warm runs per prompt, excluding 439 ms for model loading

Each pair shows sequential → parallel. Decode rates estimate the last five tokens per second after the first token.

| Prompt | Input tokens | First token (ms) | Total (ms) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| The capital of France is | 5 | 170 → 145 | 460 → 304 | 17.3 → 31.4 |
| The quick brown fox jumps over | 6 | 201 → 174 | 494 → 333 | 17.0 → 31.4 |
| Once upon a time, there was a | 8 | 260 → 234 | 561 → 395 | 16.6 → 31.0 |
| The Earth revolves around the | 5 | 177 → 149 | 481 → 315 | 16.5 → 30.1 |
| In the middle of the night, I heard | 9 | 297 → 270 | 604 → 434 | 16.3 → 30.6 |

## Inputs

- `model.safetensors` contains the weights. Use `inspect` to see the tensor names and shapes. The loader supports F32 and I32.
- `config.json` supplies `n_embd`, `n_head`, and `n_layer`.
- `ids.json` is a nonempty array of token IDs. Each ID indexes a row of `wte.weight`.
- `input.json` is a matrix with one row per token and `n_embd` columns. The example uses the output of `embed`. The layer argument for `attn` and `block` is zero-based.
- `tokens.json` specifies how many new tokens to generate, for example `{"count":3}`.

To try a different model, use the same tensor names and shapes with its matching config and token IDs. The prompt and generated positions must fit within the rows of `wpe.weight`.
