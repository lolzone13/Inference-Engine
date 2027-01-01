package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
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

type tokenConfig struct {
	Count       int     `json:"count"`
	Temperature float32 `json:"temperature"`
	Top_p       float32 `json:"top_p"`
}

func loadConfig(path string) (config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return config{}, err
	}

	// json.Unmarshal needs exported fields
	var cfg struct {
		NEmbd  int `json:"n_embd"`
		NHead  int `json:"n_head"`
		NLayer int `json:"n_layer"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return config{}, err
	}

	return config{
		n_embd:  cfg.NEmbd,
		n_head:  cfg.NHead,
		n_layer: cfg.NLayer,
	}, nil
}

func loadInput(path string) (tensor, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return tensor{}, err
	}

	var input [][]float32
	if err := json.Unmarshal(data, &input); err != nil {
		return tensor{}, err
	}

	return tensorFromRows(input)
}

func loadToken(path string) (tokenConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return tokenConfig{}, err
	}
	cfg := tokenConfig{Top_p: 1}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return tokenConfig{}, err
	}
	return cfg, nil
}

func loadModel(
	modelPath, configPath string,
) (map[string]tensor, config, error) {
	tensors, err := loadTensors(modelPath)
	if err != nil {
		return nil, config{}, fmt.Errorf("Error loading tensors: %w", err)
	}
	cfg, err := loadConfig(configPath)
	if err != nil {
		return nil, config{}, fmt.Errorf("Error loading config: %w", err)
	}
	return tensors, cfg, nil
}

func loadLayerInputs(
	modelPath, configPath, inputPath string,
) (map[string]tensor, config, tensor, error) {
	tensors, cfg, err := loadModel(modelPath, configPath)
	if err != nil {
		return nil, config{}, tensor{}, err
	}
	input, err := loadInput(inputPath)
	if err != nil {
		return nil, config{}, tensor{}, fmt.Errorf(
			"Error loading input: %w",
			err,
		)
	}
	return tensors, cfg, input, nil
}

func loadTokenInputs(
	modelPath, configPath, idsPath string,
) (map[string]tensor, config, []int, error) {
	tensors, cfg, err := loadModel(modelPath, configPath)
	if err != nil {
		return nil, config{}, nil, err
	}
	tokenIds, err := loadTokenIds(idsPath)
	if err != nil {
		return nil, config{}, nil, fmt.Errorf(
			"Error loading token IDs: %w",
			err,
		)
	}
	return tensors, cfg, tokenIds, nil
}

func loadTokenIds(path string) ([]int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var tokenIds []int
	if err := json.Unmarshal(data, &tokenIds); err != nil {
		return nil, err
	}

	return tokenIds, nil
}

// loadTensors reads every tensor in a safetensors file, with all of its
// numbers.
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
		tensors[name] = tensor{
			DType:  info.DType,
			Shape:  info.Shape,
			Values: values,
		}
	}
	return tensors, nil
}
