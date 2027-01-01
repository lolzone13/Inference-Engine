package main

import (
	"context"
	"fmt"
	"io"
)

func generate(
	ctx context.Context,
	tensors map[string]tensor,
	cfg config,
	tokenIds []int,
	tokens tokenConfig,
	draws io.Reader,
	emit func(int) error,
) error {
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

type cpuBackend struct {
	tensors map[string]tensor
	cfg     config
	cache   map[int][][]kvCache
}

func (b *cpuBackend) Step(batch []batchItem) []batchResult {
	results := make([]batchResult, len(batch))
	for i, item := range batch {
		token, err := b.advance(item)
		results[i] = batchResult{RequestID: item.RequestID, Token: token, Err: err}
	}
	return results
}

// one pass
func (b *cpuBackend) advance(item batchItem) (int, error) {
	if err := item.ctx.Err(); err != nil {
		return 0, err
	}
	cache := b.cache[item.RequestID]
	if cache == nil {
		cache = initializeCache(b.cfg.n_layer, b.cfg.n_head)
		b.cache[item.RequestID] = cache
	}

	output, err := logits(b.tensors, b.cfg, item.IDs, cache, item.Position)
	if err != nil {
		return 0, fmt.Errorf("Error computing logits: %w", err)
	}
	if err := item.ctx.Err(); err != nil {
		return 0, err
	}
	return sampleToken(item.tokens, output.Values, nil)
}

func (b *cpuBackend) Release(requestID int) {
	delete(b.cache, requestID)
}
