package main

import (
	"context"
	"fmt"
	"io"
)

func generate(ctx context.Context, tensors map[string]tensor, cfg config, tokenIds []int,
	tokens tokenConfig, draws io.Reader, emit func(int) error) error {
	// initialize kv cache
	cache := initializeCache(cfg.n_layer, cfg.n_head)

	position := 0
	// run the prompt once, then only pass the last token
	input := tokenIds
	for range tokens.Count {
		if err := ctx.Err(); err != nil {
			return err
		}

		output, err := logits(tensors, cfg, input, cache, position)
		if err != nil {
			return fmt.Errorf("Error computing logits: %w", err)
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		id, err := sampleToken(tokens, output.Values, draws)
		if err != nil {
			return err
		}
		if err := emit(id); err != nil {
			return err
		}

		position += len(input)
		input = []int{id}
	}
	return nil
}
