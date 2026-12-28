package main

import (
	"encoding/json"
	"fmt"
	"os"
)

func embed(modelPath, idsPath string) (tensor, error) {
	tensors, err := loadTensors(modelPath)
	if err != nil {
		return tensor{}, fmt.Errorf("Error loading tensors: %s\n", err)
	}

	// load token IDs
	tokenIds, err := loadTokenIds(idsPath)
	if err != nil {
		return tensor{}, fmt.Errorf("Error loading token ids: %s\n", err)
	}

	// Fetch each encoding
	positionalEncodingTensor := tensors["wpe.weight"]
	tokenEncodingTensor := tensors["wte.weight"]

	peShape := positionalEncodingTensor.Shape
	teShape := tokenEncodingTensor.Shape
	if len(peShape) != 2 || len(teShape) != 2 || len(tokenIds) > peShape[0] {
		return tensor{}, fmt.Errorf("invalid embedding dimensions")
	}

	embeddedRows := tensor{
		DType:  "F32",
		Shape:  []int{len(tokenIds), teShape[1]},
		Values: make([]float32, len(tokenIds)*teShape[1]),
	}
	for i, row := range tokenIds {
		if row < 0 || row >= teShape[0] {
			return tensor{}, fmt.Errorf("invalid token id: %d", row)
		}
		teIndex := teShape[1] * row // find the token encoding in the tensor
		peIndex := peShape[1] * i   // position of the token is needed for positional encoding

		tokenRow := tensor{
			DType:  tokenEncodingTensor.DType,
			Shape:  teShape[1:],
			Values: tokenEncodingTensor.Values[teIndex : teIndex+teShape[1]],
		}
		positionRow := tensor{
			DType:  positionalEncodingTensor.DType,
			Shape:  peShape[1:],
			Values: positionalEncodingTensor.Values[peIndex : peIndex+peShape[1]],
		}
		embedding, err := tokenRow.addTensor(positionRow)
		if err != nil {
			return tensor{}, fmt.Errorf("Error embedding row: %s\n", err)
		}
		copy(embeddedRows.Values[i*teShape[1]:], embedding.Values)
	}
	return embeddedRows, nil
}

func loadTokenIds(path string) ([]int, error) {
	data, err := os.ReadFile(path)
	// if we os.Open returns an error then handle it
	if err != nil {
		fmt.Println(err)
		return nil, err
	}

	var tokenIds []int
	if err := json.Unmarshal(data, &tokenIds); err != nil {
		return nil, err
	}

	return tokenIds, nil
}
