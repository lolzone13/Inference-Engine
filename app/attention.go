package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

type config struct {
	NEmbd       int `json:"n_embd"`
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

	var cfg config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return config{}, err
	}

	return cfg, nil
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

func expandVertical(arr []float32, num int) [][]float32 {
	result := make([][]float32, num)
	for i := 0; i < num; i++ {
		result[i] = arr
	}
	return result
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
		}
	}

	// fill key
	for i := new_col_size; i < 2*new_col_size; i++ {
		for j := 0; j < num_row; j++ {
			key[j][i-new_col_size] = input_rows[j][i]
		}
	}

	// fill value
	for i := 2 * new_col_size; i < 3*new_col_size; i++ {
		for j := 0; j < num_row; j++ {
			value[j][i-2*new_col_size] = input_rows[j][i]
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

	// generate q,k,v
	attn_wt := tensors["h."+layerStr+".attn.c_attn.weight"]
	attn_b := tensors["h."+layerStr+".attn.c_attn.bias"]
	proj_wt := tensors["h."+layerStr+".attn.c_proj.weight"]
	proj_b := tensors["h."+layerStr+".attn.c_proj.bias"]

	num_tokens := len(input)
	inputTensor, err := tensorFromRows(input)
	if err != nil {
		return tensor{}, fmt.Errorf("Error loading input: %s\n", err)
	}

	// multiply input (T x n_embed) with attn_wt (n_embed x 3 * n_embed)
	attn_prod, err := inputTensor.matMul(attn_wt)
	if err != nil {
		return tensor{}, fmt.Errorf("Error in multiplication: %s\n", err)
	}

	// expand bias to once per token and add
	expand_bias, err := tensorFromRows(expandVertical(attn_b.Values, num_tokens))
	if err != nil {
		return tensor{}, fmt.Errorf("Error processing tensor: %s\n", err)
	}

	res, err := attn_prod.addTensor(expand_bias)
	if err != nil {
		return tensor{}, fmt.Errorf("Error processing tensor: %s\n", err)
	}

	// (num_tokens x 3n_embed) separate into q, k, v
	query, key, value, err := generateQKV(res)
	if err != nil {
		return tensor{}, fmt.Errorf("Could not generate query, key, value vectors: %s\n", err)
	}

	scores, err := selfAttention(cfg.NEmbd, query, key, value)
	if err != nil {
		return tensor{}, fmt.Errorf("Failed to compute attention: %s\n", err)
	}

	// multiply by c_proj.weight and add c_proj.bias
	proj_prod, err := scores.matMul(proj_wt)
	if err != nil {
		return tensor{}, fmt.Errorf("Error in projection: %w", err)
	}

	proj_bias, err := tensorFromRows(expandVertical(proj_b.Values, num_tokens))
	if err != nil {
		return tensor{}, fmt.Errorf("Error processing projection bias: %w", err)
	}
	return proj_prod.addTensor(proj_bias)
}
