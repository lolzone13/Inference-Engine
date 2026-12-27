package main

import (
	"encoding/json"
	"fmt"
	"os"
)

func addTensors(a, b []float32) ([]float32, error) {
	if len(a) != len(b) {
		return nil, fmt.Errorf("Shape mismatch")
	}

	tensorLength := len(a)
	resultTensor := make([]float32, tensorLength)
	for i := 0; i < tensorLength; i++ {
		resultTensor[i] = a[i] + b[i]
	}

	return resultTensor, nil
}

func embed(modelPath, idsPath string) ([][]float32, error) {
	tensors, err := loadTensors(modelPath)
	if err != nil {
		return nil, fmt.Errorf("Error reading tensors: %s\n", err)

	}

	// load token IDs
	tokenIds, err := loadTokenIds(idsPath)
	if err != nil {
		return nil, fmt.Errorf("Error loading token ids: %s\n", err)
	}

	// Fetch each encoding
	positionalEncodingTensor := tensors["wpe.weight"]
	tokenEncodingTensor := tensors["wte.weight"]

	embeddedRows := make([][]float32, len(tokenIds))
	for i, row := range tokenIds {
		peShape := positionalEncodingTensor.Shape
		teShape := tokenEncodingTensor.Shape
		teIndex := teShape[1] * row // find the token encoding in the tensor
		peIndex := peShape[1] * i // position of the token is needed for positional encoding

		embeddedRows[i], err = addTensors(tokenEncodingTensor.Values[teIndex:teIndex+teShape[1]], positionalEncodingTensor.Values[peIndex:peIndex+peShape[1]])
		if err != nil {
			return nil, fmt.Errorf("Error embedding row: %s\n", err)
		}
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
