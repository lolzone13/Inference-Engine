package main

import (
	"cmp"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"
)

func sampleToken(
	cfg tokenConfig,
	logits []float32,
	input io.Reader,
) (int, error) {
	if cfg.Temperature <= 0 {
		id, _ := findMax(logits)
		return id, nil
	}

	var r float64
	if input == nil {
		r = rand.Float64()
	} else if _, err := fmt.Fscan(input, &r); err != nil {
		return 0, fmt.Errorf("Error reading sample: %w", err)
	}
	return topPSampling(cfg.Top_p, cfg.Temperature, logits, r), nil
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
