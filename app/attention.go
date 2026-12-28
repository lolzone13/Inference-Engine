package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

type config struct {
	n_embd      int
	n_head      int
	n_layer     int
	n_positions int
	vocab_size  int
}

func loadConfig(path string) (config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		fmt.Println(err)
		return config{}, err
	}

	// json.Unmarshal needs exported fields
	var cfg struct {
		NEmbd int `json:"n_embd"`
		NHead int `json:"n_head"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return config{}, err
	}

	return config{n_embd: cfg.NEmbd, n_head: cfg.NHead}, nil
}

func loadInput(path string) ([][]float32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		fmt.Println(err)
		return nil, err
	}

	var input [][]float32
	if err := json.Unmarshal(data, &input); err != nil {
		return nil, err
	}

	return input, nil
}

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

	for j := 0; j < num_row; j++ {
		query[j] = make([]float32, new_col_size)
		key[j] = make([]float32, new_col_size)
		value[j] = make([]float32, new_col_size)
	}

	// fill query
	for i := 0; i < new_col_size; i++ {
		for j := 0; j < num_row; j++ {
			query[j][i] = input_rows[j][i]
			key[j][i] = input_rows[j][i+new_col_size]
			value[j][i] = input_rows[j][i+2*new_col_size]
		}
	}

	queryT, err := tensorFromRows(query)
	if err != nil {
		return tensor{}, tensor{}, tensor{}, fmt.Errorf("Processing error: %s\n", err)
	}

	keyT, err := tensorFromRows(key)
	if err != nil {
		return tensor{}, tensor{}, tensor{}, fmt.Errorf("Processing error: %s\n", err)
	}

	valueT, err := tensorFromRows(value)
	if err != nil {
		return tensor{}, tensor{}, tensor{}, fmt.Errorf("Processing error: %s\n", err)
	}
	return queryT, keyT, valueT, nil
}

func selfAttention(n_embed int, query, key, values tensor) (tensor, error) {
	num_tokens := query.Shape[0]
	scores := make([][]float32, num_tokens)

	queryT := query.rows()
	keyT := key.rows()

	sq_embed := float32(math.Sqrt(float64(n_embed)))
	// one score for each token up to and including i
	for i := 0; i < num_tokens; i++ { // query
		scores[i] = make([]float32, i+1)
		for j := 0; j <= i; j++ { // key

			for k := 0; k < n_embed; k++ {
				scores[i][j] += (queryT[i][k] * keyT[j][k]) / sq_embed
			}
		}
	}

	// softmax
	for i := 0; i < num_tokens; i++ {
		scores[i] = Softmax32(scores[i])
	}

	// weighted Average with rows
	valueT := values.rows()
	res := make([][]float32, num_tokens)
	for i, weights := range scores {
		res[i] = weightedAverage(weights, valueT[:i+1])
	}

	resT, err := tensorFromRows(res)
	if err != nil {
		return tensor{}, fmt.Errorf("Error computing attention weights: %s\n", err)
	}
	return resT, nil

}

func splitQKV(query, key, value tensor, n_embed, n_head int) ([]tensor, []tensor, []tensor, error) {
	if n_head <= 0 || n_embed <= 0 || n_embed%n_head != 0 {
		return nil, nil, nil, fmt.Errorf("Incorrect dimensions of n_embed and n_head")
	}

	n_tokens := query.Shape[0]
	if query.Shape[1] != n_embed {
		return nil, nil, nil, fmt.Errorf("Incorrect embedding width")
	}

	queryR := make([]tensor, n_head)
	keyR := make([]tensor, n_head)
	valueR := make([]tensor, n_head)

	p_head := n_embed / n_head
	for i := 0; i < n_head; i++ {
		start_idx := i * p_head
		queryR[i] = newTensor(n_tokens, p_head)
		keyR[i] = newTensor(n_tokens, p_head)
		valueR[i] = newTensor(n_tokens, p_head)

		for j := 0; j < n_tokens; j++ {
			start := j*n_embed + start_idx
			end := start + p_head
			copy(queryR[i].Values[j*p_head:], query.Values[start:end])
			copy(keyR[i].Values[j*p_head:], key.Values[start:end])
			copy(valueR[i].Values[j*p_head:], value.Values[start:end])
		}
	}

	return queryR, keyR, valueR, nil
}

func attention(modelPath, configPath, layerStr, inputPath string) (tensor, error) {
	// load config
	cfg, err := loadConfig(configPath)
	if err != nil {
		return tensor{}, fmt.Errorf("failed to load config file: %s\n", err)
	}

	// load Model
	tensors, err := loadTensors(modelPath)
	if err != nil {
		return tensor{}, fmt.Errorf("Error loading tensors: %s\n", err)
	}

	// load Input
	input, err := loadInput(inputPath)
	if err != nil {
		return tensor{}, fmt.Errorf("Error loading input: %s\n", err)
	}

	num_tokens := len(input)

	// generate q,k,v
	attn_wt := tensors["h."+layerStr+".attn.c_attn.weight"]
	attn_b := tensors["h."+layerStr+".attn.c_attn.bias"]
	proj_wt := tensors["h."+layerStr+".attn.c_proj.weight"]
	proj_b := tensors["h."+layerStr+".attn.c_proj.bias"]

	inputTensor, err := tensorFromRows(input)
	if err != nil {
		return tensor{}, fmt.Errorf("Error loading input: %s\n", err)
	}

	// multiply input (T x n_embed) with attn_wt (n_embed x 3 * n_embed) and add bias
	res, err := inputTensor.project(attn_wt, attn_b)
	if err != nil {
		return tensor{}, fmt.Errorf("Error in attention projection: %w", err)
	}

	// (num_tokens x 3n_embed) separate into q, k, v (num_tokens x n_embed)
	query, key, value, err := generateQKV(res)
	if err != nil {
		return tensor{}, fmt.Errorf("Could not generate query, key, value vectors: %s\n", err)
	}

	// split q,k,v into n_head heads and run selfAttention in loop
	queryR, keyR, valueR, err := splitQKV(query, key, value, cfg.n_embd, cfg.n_head)
	if err != nil {
		return tensor{}, fmt.Errorf("Could not split q,k,v vectors: %s\n", err)
	}

	p_head := cfg.n_embd / cfg.n_head
	output_all_heads := newTensor(num_tokens, cfg.n_embd)
	outputRows := output_all_heads.rows()
	for i := 0; i < cfg.n_head; i++ {
		scores, err := selfAttention(p_head, queryR[i], keyR[i], valueR[i])
		if err != nil {
			return tensor{}, fmt.Errorf("Failed to compute attention: %w", err)
		}

		// put the heads side by side for each token
		start := i * p_head
		for j, row := range scores.rows() {
			copy(outputRows[j][start:start+p_head], row)
		}
	}

	// multiply by c_proj.weight and add c_proj.bias
	return output_all_heads.project(proj_wt, proj_b)
}
