package main

import (
	"fmt"
	"math"
	"slices"
)

// tensor is one table of numbers from a safetensors file.
type tensor struct {
	DType  string
	Shape  []int
	Values []float32
}

func newTensor(rows, cols int) tensor {
	return tensor{
		DType:  "F32",
		Shape:  []int{rows, cols},
		Values: make([]float32, rows*cols),
	}
}

func (a tensor) addTensor(b tensor) (tensor, error) {
	if !slices.Equal(a.Shape, b.Shape) || len(a.Values) != len(b.Values) {
		return tensor{}, fmt.Errorf("Shape mismatch")
	}

	tensorLength := len(a.Values)
	resultTensor := tensor{
		DType:  "F32",
		Shape:  a.Shape,
		Values: make([]float32, tensorLength),
	}
	for i := 0; i < tensorLength; i++ {
		resultTensor.Values[i] = a.Values[i] + b.Values[i]
	}

	return resultTensor, nil
}

// rows gives us the rows of a 2D tensor without copying the values.
func (a tensor) rows() [][]float32 {
	rows := make([][]float32, a.Shape[0])
	cols := a.Shape[1]
	for i := range rows {
		rows[i] = a.Values[i*cols : (i+1)*cols]
	}
	return rows
}

// Improvement: This can be computed concurrently
func (a tensor) matMul(b tensor) (tensor, error) {
	if len(a.Shape) != 2 || len(b.Shape) != 2 {
		return tensor{}, fmt.Errorf("expected two matrices")
	}

	rowA, rowB := a.Shape[0], b.Shape[0]
	if rowA <= 0 || rowB <= 0 {
		return tensor{}, fmt.Errorf("matrices must have at least one row")
	}

	colA, colB := a.Shape[1], b.Shape[1]
	if colB <= 0 || colA != rowB {
		return tensor{}, fmt.Errorf("invalid matrix dimensions")
	}

	// check if the shape matches the number of values
	if len(a.Values) != rowA*colA || len(b.Values) != rowB*colB {
		return tensor{}, fmt.Errorf("Shape mismatch")
	}

	result := newTensor(rowA, colB)

	// Multiply
	for i := range rowA {
		resultRow := result.Values[i*colB : (i+1)*colB]
		// swapping the inner two loops for perf
		for k := range rowB {
			bRow := b.Values[k*colB : (k+1)*colB]
			for j := range colB {
				resultRow[j] += a.Values[i*colA+k] * bRow[j]
			}
		}
	}
	return result, nil
}

func (a tensor) project(weight, bias tensor) (tensor, error) {
	result, err := a.matMul(weight)
	if err != nil {
		return tensor{}, err
	}

	if len(bias.Shape) != 1 || bias.Shape[0] != result.Shape[1] ||
		len(bias.Values) != result.Shape[1] {
		return tensor{}, fmt.Errorf("Shape mismatch")
	}

	// add the same bias to each token
	for _, row := range result.rows() {
		for j, val := range bias.Values {
			row[j] += val
		}
	}
	return result, nil
}

func (a tensor) layerNorm() tensor {
	r := a.Shape[0]
	c := a.Shape[1]

	res := newTensor(r, c)
	for i := 0; i < r; i++ {
		start, end := i*c, (i+1)*c

		// Improvement: Pretty sure we can compute this in one pass
		// mean
		sum := float32(0)
		for j := start; j < end; j++ {
			sum += a.Values[j]
		}
		mean := sum / float32(c)

		// variance
		variance := float32(0)
		for j := start; j < end; j++ {
			diff := a.Values[j] - mean
			variance += diff * diff
		}
		variance /= float32(c)

		std := float32(math.Sqrt(float64(variance + 0.00001)))
		for j := start; j < end; j++ {
			res.Values[j] = (a.Values[j] - mean) / std
		}
	}
	return res
}

func (a tensor) scaleAndShift(weight, bias tensor) tensor {
	r := a.Shape[0]
	c := a.Shape[1]

	res := newTensor(r, c)
	for i := range r {
		start, end := i*c, (i+1)*c

		for j := start; j < end; j++ {
			res.Values[j] = a.Values[j]*weight.Values[j-start] + bias.Values[j-start]
		}
	}
	return res
}

func (a tensor) gelu() tensor {
	res := newTensor(a.Shape[0], a.Shape[1])
	scale := math.Sqrt(2.0 / math.Pi)
	for i, val := range a.Values {
		x := float64(val)
		res.Values[i] = float32(
			0.5 * x * (1 + math.Tanh(scale*(x+0.044715*x*x*x))),
		)
	}
	return res
}

func tensorFromRows(rows [][]float32) (tensor, error) {
	if len(rows) == 0 {
		return tensor{DType: "F32", Shape: []int{0, 0}}, nil
	}

	cols := len(rows[0])
	values := make([]float32, 0, len(rows)*cols)
	for i, row := range rows {
		if len(row) != cols {
			return tensor{}, fmt.Errorf(
				"row %d has %d columns, expected %d",
				i,
				len(row),
				cols,
			)
		}
		values = append(values, row...)
	}

	return tensor{
		DType:  "F32",
		Shape:  []int{len(rows), cols},
		Values: values,
	}, nil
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
