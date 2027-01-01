package main

import "fmt"

func block(
	tensors map[string]tensor,
	cfg config,
	layer string,
	input tensor,
	layerCache []kvCache,
) (tensor, error) {
	// layer norm
	postNorm := input.layerNorm()
	scaledAndShifted := postNorm.scaleAndShift(
		tensors["h."+layer+".ln_1.weight"],
		tensors["h."+layer+".ln_1.bias"],
	)

	// attention
	attention_output, err := attention(
		tensors,
		cfg,
		layer,
		scaledAndShifted,
		layerCache,
	)
	if err != nil {
		return tensor{}, fmt.Errorf("Error computing attention: %w", err)
	}

	// add input + attention
	res1, err := attention_output.addTensor(input)
	if err != nil {
		return tensor{}, fmt.Errorf("attention residual: %w", err)
	}

	// res1 -> ln2 -> MLP + res1 -> res2
	postNorm2 := res1.layerNorm()
	scaledAndShifted2 := postNorm2.scaleAndShift(
		tensors["h."+layer+".ln_2.weight"],
		tensors["h."+layer+".ln_2.bias"],
	)

	// project
	projected, err := scaledAndShifted2.project(
		tensors["h."+layer+".mlp.c_fc.weight"],
		tensors["h."+layer+".mlp.c_fc.bias"],
	)
	if err != nil {
		return tensor{}, fmt.Errorf("MLP c_fc: %w", err)
	}
	// gelu
	postGelu := projected.gelu()

	projected2, err := postGelu.project(
		tensors["h."+layer+".mlp.c_proj.weight"],
		tensors["h."+layer+".mlp.c_proj.bias"],
	)
	if err != nil {
		return tensor{}, fmt.Errorf("MLP c_proj: %w", err)
	}

	res2, err := projected2.addTensor(res1)
	if err != nil {
		return tensor{}, fmt.Errorf("MLP residual: %w", err)
	}
	return res2, nil
}
