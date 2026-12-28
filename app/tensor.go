package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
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
	resultTensor := tensor{DType: "F32", Shape: a.Shape, Values: make([]float32, tensorLength)}
	for i := 0; i < tensorLength; i++ {
		resultTensor.Values[i] = a.Values[i] + b.Values[i]
	}

	return resultTensor, nil
}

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
	for i := 0; i < rowA; i++ {
		resultRow := result.Values[i*colB : (i+1)*colB]
		// swapping the inner two loops for perf
		for k := 0; k < rowB; k++ {
			bRow := b.Values[k*colB : (k+1)*colB]
			for j := 0; j < colB; j++ {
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

	if len(bias.Shape) != 1 || bias.Shape[0] != result.Shape[1] || len(bias.Values) != result.Shape[1] {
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

func tensorFromRows(rows [][]float32) (tensor, error) {
	if len(rows) == 0 {
		return tensor{DType: "F32", Shape: []int{0, 0}}, nil
	}

	cols := len(rows[0])
	values := make([]float32, 0, len(rows)*cols)
	for i, row := range rows {
		if len(row) != cols {
			return tensor{}, fmt.Errorf("row %d has %d columns, expected %d", i, len(row), cols)
		}
		values = append(values, row...)
	}

	return tensor{DType: "F32", Shape: []int{len(rows), cols}, Values: values}, nil
}

// rows gives us the rows of a 2D tensor without copying the values.
func (t tensor) rows() [][]float32 {
	rows := make([][]float32, t.Shape[0])
	cols := t.Shape[1]
	for i := range rows {
		rows[i] = t.Values[i*cols : (i+1)*cols]
	}
	return rows
}

// loadTensors reads every tensor in a safetensors file, with all of its numbers.
func loadTensors(path string) (map[string]tensor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var headerLen uint64
	if err := binary.Read(f, binary.LittleEndian, &headerLen); err != nil {
		return nil, err
	}
	headerBytes := make([]byte, headerLen)
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return nil, err
	}
	var header map[string]struct {
		DType       string `json:"dtype"`
		Shape       []int  `json:"shape"`
		DataOffsets [2]int `json:"data_offsets"`
	}
	if err := json.Unmarshal(headerBytes, &header); err != nil {
		return nil, err
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, err
	}

	tensors := make(map[string]tensor)
	for name, info := range header {
		if name == "__metadata__" {
			continue
		}
		raw := data[info.DataOffsets[0]:info.DataOffsets[1]]
		values := make([]float32, len(raw)/4)
		for i := range values {
			bits := binary.LittleEndian.Uint32(raw[i*4:])
			switch info.DType {
			case "F32":
				values[i] = math.Float32frombits(bits)
			case "I32":
				values[i] = float32(int32(bits))
			default:
				return nil, fmt.Errorf("unsupported dtype %s", info.DType)
			}
		}
		tensors[name] = tensor{DType: info.DType, Shape: info.Shape, Values: values}
	}
	return tensors, nil
}
