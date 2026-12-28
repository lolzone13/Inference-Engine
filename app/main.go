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
		// input -> layer norm -> attention + input = output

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
		attention_output, err := attention(tensors, cfg, os.Args[4], scaledAndShifted)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing attention: %s\n", err)
			os.Exit(1)
		}
		
		// add input + attention
		res, err := attention_output.addTensor(input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
			os.Exit(1)
		}
		printJSON(res.rows())

	default:
		fmt.Fprintf(os.Stderr, "Unknown command %s\n", command)
		os.Exit(1)
	}
}
