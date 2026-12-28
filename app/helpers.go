package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

func printJSON(value any) {
	if err := json.NewEncoder(os.Stdout).Encode(value); err != nil {
		fmt.Fprintf(os.Stderr, "Error printing JSON: %s\n", err)
		os.Exit(1)
	}
}

func Softmax32(logits []float32) []float32 {
	if len(logits) == 0 {
		return nil
	}

	// 1. Find the maximum value for numerical stability
	maxVal := logits[0]
	for _, v := range logits[1:] {
		if v > maxVal {
			maxVal = v
		}
	}

	// 2. Compute exp(x - max) using float64 math.Exp and accumulate sum
	probs := make([]float32, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp(float64(v - maxVal))
		probs[i] = float32(e)
		sum += e
	}

	// 3. Normalize so all probabilities sum to 1
	sum32 := float32(sum)
	for i := range probs {
		probs[i] /= sum32
	}

	return probs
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

func computeLogits(last, wte tensor) tensor {
	logits := tensor{
		DType: "F32",
		Values: make([]float32, wte.Shape[0]),
		Shape: []int{wte.Shape[0]},
	}
	for t := 0; t < wte.Shape[0]; t++ {
		for i, value := range last.Values {
			logits.Values[t]+=value * wte.Values[t * wte.Shape[1] + i]
		}
	}

	return logits
}
