package main

import (
	"encoding/json"
	"fmt"
	"os"
)

// Usage: your_program.sh <command> <arg1> <arg2> ...
func main() {
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "usage: your_program.sh <command> [<args>...]\n")
		os.Exit(1)
	}

	switch command := os.Args[1]; command {
	case "inspect":
		summaries, err := inspect(os.Args[2])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error reading tensors: %s\n", err)
			os.Exit(1)
		}

		encoded, err := json.Marshal(summaries)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error encoding output: %s\n", err)
			os.Exit(1)
		}
		fmt.Println(string(encoded))
	case "embed":
		wts, err := embed(os.Args[2], os.Args[3])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error embedding output: %s\n", err)
			os.Exit(1)
		}
		printJSON(wts.rows())

	case "attn":
		if len(os.Args) != 6 {
			fmt.Fprintln(os.Stderr, "usage: your_program.sh attn model.safetensors config.json layer input.json")
			os.Exit(1)
		}

		tensors, err := loadTensors(os.Args[2])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading tensors: %s\n", err)
			os.Exit(1)
		}
		cfg, err := loadConfig(os.Args[3])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading config: %s\n", err)
			os.Exit(1)
		}
		input, err := loadInput(os.Args[5])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading input: %s\n", err)
			os.Exit(1)
		}

		output, err := attention(tensors, cfg, os.Args[4], input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing attention: %s\n", err)
			os.Exit(1)
		}
		printJSON(output.rows())

	case "block":
		// input -> layer norm -> attention + input -> layer norm -> MLP + residual

		tensors, err := loadTensors(os.Args[2])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading tensors: %s\n", err)
			os.Exit(1)
		}
		cfg, err := loadConfig(os.Args[3])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading config: %s\n", err)
			os.Exit(1)
		}
		input, err := loadInput(os.Args[5])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading input: %s\n", err)
			os.Exit(1)
		}

		// layer norm
		layer := os.Args[4]
		postNorm := input.layerNorm()
		scaledAndShifted := postNorm.scaleAndShift(tensors["h."+layer+".ln_1.weight"], tensors["h."+layer+".ln_1.bias"])

		// attention
		attention_output, err := attention(tensors, cfg, layer, scaledAndShifted)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing attention: %s\n", err)
			os.Exit(1)
		}

		// add input + attention
		res1, err := attention_output.addTensor(input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
			os.Exit(1)
		}

		// res1 -> ln2 -> MLP + res1 ->res2
		postNorm2 := res1.layerNorm()
		scaledAndShifted2 := postNorm2.scaleAndShift(tensors["h."+layer+".ln_2.weight"], tensors["h."+layer+".ln_2.bias"])

		// project
		projected, err := scaledAndShifted2.project(tensors["h."+layer+".mlp.c_fc.weight"], tensors["h."+layer+".mlp.c_fc.bias"])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
			os.Exit(1)
		}
		// gelu
		postGelu := projected.gelu()

		projected2, err := postGelu.project(tensors["h."+layer+".mlp.c_proj.weight"], tensors["h."+layer+".mlp.c_proj.bias"])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
			os.Exit(1)
		}

		res2, err := projected2.addTensor(res1)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
			os.Exit(1)
		}
		printJSON(res2.rows())

	default:
		fmt.Fprintf(os.Stderr, "Unknown command %s\n", command)
		os.Exit(1)
	}
}
