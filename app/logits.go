package main

import (
	"fmt"
	"strconv"
	"sync"
)

const MAX_WORKERS_LOGITS = 14

func logits(
	tensors map[string]tensor,
	cfg config,
	tokenIds []int,
	cache [][]kvCache,
	pos_offset int,
) (tensor, error) {
	if len(tokenIds) == 0 {
		return tensor{}, fmt.Errorf("logits requires at least one token")
	}

	// compute embed
	rows, err := embed(tensors, tokenIds, pos_offset)
	if err != nil {
		return tensor{}, fmt.Errorf("Error embedding output: %w", err)
	}

	// run each block in order
	for i := 0; i < cfg.n_layer; i++ {
		var layerCache []kvCache
		if cache != nil {
			layerCache = cache[i]
		}
		rows, err = block(tensors, cfg, strconv.Itoa(i), rows, layerCache)
		if err != nil {
			return tensor{}, fmt.Errorf("Error computing block %d: %w", i, err)
		}
	}

	// last = layer_norm(the last row of rows, ln_f.weight, ln_f.bias)
	last_row := tensor{
		DType:  "F32",
		Shape:  []int{1, rows.Shape[1]},
		Values: rows.rows()[rows.Shape[0]-1],
	}
	last := last_row.layerNorm().
		scaleAndShift(tensors["ln_f.weight"], tensors["ln_f.bias"])

	// logit[t] = dot(last, row t of wte.weight)
	return computeLogits(last, tensors["wte.weight"]), nil
}

func computeLogits(last, wte tensor) tensor {
	logits := tensor{
		DType:  "F32",
		Values: make([]float32, wte.Shape[0]),
		Shape:  []int{wte.Shape[0]},
	}

	// concurrently assign logits
	var wg sync.WaitGroup
	workers := min(MAX_WORKERS_LOGITS, wte.Shape[0])
	for worker := range workers {
		start_idx := worker * wte.Shape[0] / workers
		end_idx := (worker + 1) * wte.Shape[0] / workers
		wg.Go(func() {
			for t := start_idx; t < end_idx; t++ {
				for i, value := range last.Values {
					logits.Values[t] += value * wte.Values[t*wte.Shape[1]+i]
				}
			}
		})
	}
	wg.Wait()

	return logits
}
