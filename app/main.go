package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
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

		tensors, cfg, input, err := loadLayerInputs(os.Args[2], os.Args[3], os.Args[5])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		output, err := attention(tensors, cfg, os.Args[4], input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing attention: %s\n", err)
			os.Exit(1)
		}
		printJSON(output.rows())

	case "block":
		if len(os.Args) != 6 {
			fmt.Fprintln(os.Stderr, "usage: your_program.sh block model.safetensors config.json layer input.json")
			os.Exit(1)
		}

		tensors, cfg, input, err := loadLayerInputs(os.Args[2], os.Args[3], os.Args[5])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		output, err := block(tensors, cfg, os.Args[4], input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
			os.Exit(1)
		}
		printJSON(output.rows())
	case "logits":
		if len(os.Args) != 5 {
			fmt.Fprintln(os.Stderr, "usage: your_program.sh logits model.safetensors config.json ids.json")
			os.Exit(1)
		}

		// take inputs
		tensors, err := loadTensors(os.Args[2])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		cfg, err := loadConfig(os.Args[3])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		// compute embed
		rows, err := embedFromTensors(tensors, os.Args[4])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error embedding output: %s\n", err)
			os.Exit(1)
		}

		if rows.Shape[0] == 0 {
			fmt.Fprintln(os.Stderr, "logits requires at least one token")
			os.Exit(1)
		}

		// for 0 ... n_layer row = block(row)
		for i := 0; i < cfg.n_layer; i++ {
			rows, err = block(tensors, cfg, strconv.Itoa(i), rows)
			if err != nil {
				fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
				os.Exit(1)
			}
		}

		// last = layer_norm(the last row of rows, ln_f.weight, ln_f.bias)
		last_row := tensor{
			DType: "F32",
			Shape: []int{1, rows.Shape[1]},
			Values: rows.rows()[rows.Shape[0]-1],
		}

		last := last_row.layerNorm().scaleAndShift(tensors["ln_f.weight"], tensors["ln_f.bias"])

		// logit[t] = dot(last, row t of wte.weight)
		logits := computeLogits(last, tensors["wte.weight"])
		printJSON(logits.Values)

	default:
		fmt.Fprintf(os.Stderr, "Unknown command %s\n", command)
		os.Exit(1)
	}
}
