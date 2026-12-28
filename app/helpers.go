package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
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

func findMax(arr []float32) (int, float32) {
	idx := 0
	max := arr[0]
	for i, val := range arr {
		if val > max {
			max = val
			idx = i
		} else if val == max && idx > i {
			idx = i
		}
	}

	return idx, max
}

// Pulled this from AI
func Argsort[T cmp.Ordered](s []T) []int {
	indices := make([]int, len(s))
	for i := range indices {
		indices[i] = i
	}

	// Use SortStableFunc to preserve original order for duplicate values
	slices.SortStableFunc(indices, func(i, j int) int {
		return cmp.Compare(s[j], s[i])
	})

	return indices
}

func topPSampling(top_p, temperature float32, logits []float32, r float64) int {
	for i := range logits {
		logits[i] /= temperature
	}

	probabilities := Softmax32(logits)
	order := Argsort(probabilities)

	// keep the smallest set of tokens that reaches top_p
	cum_p := 0.0
	kept := 0
	for _, id := range order {
		if probabilities[id] == 0 {
			break
		}
		cum_p += float64(probabilities[id])
		kept++
		if top_p < 1 && cum_p >= float64(top_p) {
			break
		}
	}

	total := 0.0
	for _, id := range order[:kept] {
		total += float64(probabilities[id]) / cum_p
		if total > r {
			return id
		}
	}
	return order[kept-1]
}
