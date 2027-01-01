package main

import (
	"fmt"
	"math"
	"sync"
)

const MAX_WORKERS_ATTENTION = 12

func generateQKV(input tensor) (tensor, tensor, tensor, error) {

	num_row := input.Shape[0]
	num_col := input.Shape[1]
	if num_col%3 != 0 {
		return tensor{}, tensor{}, tensor{}, fmt.Errorf("Incorrect dimensions")
	}

	query := make([][]float32, num_row)
	key := make([][]float32, num_row)
	value := make([][]float32, num_row)

	new_col_size := num_col / 3

	input_rows := input.rows()

	for j := range num_row {
		query[j] = make([]float32, new_col_size)
		key[j] = make([]float32, new_col_size)
		value[j] = make([]float32, new_col_size)
	}

	// fill query
	for i := range new_col_size {
		for j := range num_row {
			query[j][i] = input_rows[j][i]
			key[j][i] = input_rows[j][i+new_col_size]
			value[j][i] = input_rows[j][i+2*new_col_size]
		}
	}

	queryT, err := tensorFromRows(query)
	if err != nil {
		return tensor{}, tensor{}, tensor{}, fmt.Errorf(
			"Processing error: %s\n",
			err,
		)
	}

	keyT, err := tensorFromRows(key)
	if err != nil {
		return tensor{}, tensor{}, tensor{}, fmt.Errorf(
			"Processing error: %s\n",
			err,
		)
	}

	valueT, err := tensorFromRows(value)
	if err != nil {
		return tensor{}, tensor{}, tensor{}, fmt.Errorf(
			"Processing error: %s\n",
			err,
		)
	}
	return queryT, keyT, valueT, nil
}

// Improvement: concurrency speedup
func selfAttention(n_embed int, query, key, values tensor) (tensor, error) {
	num_tokens := query.Shape[0]
	past_tokens := key.Shape[0] - num_tokens
	scores := make([][]float32, num_tokens)

	queryT := query.rows()
	keyT := key.rows()

	sq_embed := float32(math.Sqrt(float64(n_embed)))
	// one score for each token up to and including i
	for i := range num_tokens { // query - this will be just 1 if we consider the latest token only
		scores[i] = make([]float32, past_tokens+i+1)
		for j := range past_tokens + i + 1 { // key over past tokens as well
			for k := range n_embed {
				scores[i][j] += (queryT[i][k] * keyT[j][k]) / sq_embed
			}
		}
	}

	// softmax
	for i := range num_tokens {
		scores[i] = Softmax32(scores[i])
	}

	// weighted Average with rows
	valueT := values.rows()
	res := make([][]float32, num_tokens)

	// for single token decoding i < 1, so it only runs once
	for i, weights := range scores {
		res[i] = weightedAverage(weights, valueT[:len(weights)])
	}

	resT, err := tensorFromRows(res)
	if err != nil {
		return tensor{}, fmt.Errorf(
			"Error computing attention weights: %s\n",
			err,
		)
	}
	return resT, nil

}

func splitQKV(
	query, key, value tensor,
	n_embed, n_head int,
) ([]tensor, []tensor, []tensor, error) {
	if n_head <= 0 || n_embed <= 0 || n_embed%n_head != 0 {
		return nil, nil, nil, fmt.Errorf(
			"Incorrect dimensions of n_embed and n_head",
		)
	}

	n_tokens := query.Shape[0]
	if query.Shape[1] != n_embed {
		return nil, nil, nil, fmt.Errorf("Incorrect embedding width")
	}

	queryR := make([]tensor, n_head)
	keyR := make([]tensor, n_head)
	valueR := make([]tensor, n_head)

	p_head := n_embed / n_head
	for i := range n_head {
		start_idx := i * p_head
		queryR[i] = newTensor(n_tokens, p_head)
		keyR[i] = newTensor(n_tokens, p_head)
		valueR[i] = newTensor(n_tokens, p_head)

		for j := range n_tokens {
			start := j*n_embed + start_idx
			end := start + p_head
			copy(queryR[i].Values[j*p_head:], query.Values[start:end])
			copy(keyR[i].Values[j*p_head:], key.Values[start:end])
			copy(valueR[i].Values[j*p_head:], value.Values[start:end])
		}
	}

	return queryR, keyR, valueR, nil
}

func attention(
	tensors map[string]tensor,
	cfg config,
	layerStr string,
	inputTensor tensor,
	layerCache []kvCache,
) (tensor, error) {
	num_tokens := inputTensor.Shape[0]

	// generate q,k,v
	attn_wt := tensors["h."+layerStr+".attn.c_attn.weight"]
	attn_b := tensors["h."+layerStr+".attn.c_attn.bias"]
	proj_wt := tensors["h."+layerStr+".attn.c_proj.weight"]
	proj_b := tensors["h."+layerStr+".attn.c_proj.bias"]

	// multiply input (T x n_embed) with attn_wt (n_embed x 3 * n_embed) and add
	// bias
	res, err := inputTensor.project(attn_wt, attn_b)
	if err != nil {
		return tensor{}, fmt.Errorf("Error in attention projection: %w", err)
	}

	// (num_tokens x 3n_embed) separate into q, k, v (num_tokens x n_embed)
	query, key, value, err := generateQKV(res)
	if err != nil {
		return tensor{}, fmt.Errorf(
			"Could not generate query, key, value vectors: %s\n",
			err,
		)
	}

	// split q,k,v into n_head heads and run selfAttention in loop
	queryR, keyR, valueR, err := splitQKV(
		query,
		key,
		value,
		cfg.n_embd,
		cfg.n_head,
	)
	if err != nil {
		return tensor{}, fmt.Errorf("Could not split q,k,v vectors: %s\n", err)
	}

	p_head := cfg.n_embd / cfg.n_head
	output_all_heads := newTensor(num_tokens, cfg.n_embd)
	outputRows := output_all_heads.rows()

	// process attention heads concurrently
	var wg sync.WaitGroup
	workers := min(MAX_WORKERS_ATTENTION, cfg.n_head)
	workerErrors := make([]error, workers)
	for worker := range workers {
		start_idx := worker * cfg.n_head / workers
		end_idx := (worker + 1) * cfg.n_head / workers
		wg.Go(func() {
			var err error
			for i := start_idx; i < end_idx; i++ {
				keys, values := keyR[i], valueR[i]

				// cache key and value
				if layerCache != nil {
					layerCache[i].keys = append(
						layerCache[i].keys,
						keyR[i].rows()...)
					layerCache[i].values = append(
						layerCache[i].values,
						valueR[i].rows()...)

					// convert to tensor - perf improvement opportunity here
					keys, err = tensorFromRows(layerCache[i].keys)
					if err != nil {
						workerErrors[worker] = err
						return
					}
					values, err = tensorFromRows(layerCache[i].values)
					if err != nil {
						workerErrors[worker] = err
						return
					}
				}

				// self attention
				scores, err := selfAttention(p_head, queryR[i], keys, values)
				if err != nil {
					workerErrors[worker] = err
					return
				}

				// put the heads side by side for each token
				start := i * p_head
				for j, row := range scores.rows() {
					copy(outputRows[j][start:start+p_head], row)
				}
			}
		})
	}

	wg.Wait()
	for _, err := range workerErrors {
		if err != nil {
			return tensor{}, fmt.Errorf("Failed to compute attention: %w", err)
		}
	}

	// multiply by c_proj.weight and add c_proj.bias
	return output_all_heads.project(proj_wt, proj_b)
}

func weightedAverage(weights []float32, values [][]float32) []float32 {
	sum := make([]float32, len(values[0]))
	for i, weight := range weights {
		for j, val := range values[i] {
			sum[j] += weight * val
		}
	}
	return sum
}
