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
		if len(os.Args) != 4 {
			fmt.Fprintln(os.Stderr, "usage: your_program.sh embed model.safetensors ids.json")
			os.Exit(1)
		}

		tensors, err := loadTensors(os.Args[2])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		tokenIds, err := loadTokenIds(os.Args[3])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading token IDs: %s\n", err)
			os.Exit(1)
		}
		wts, err := embed(tensors, tokenIds)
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

		tokenIds, err := loadTokenIds(os.Args[4])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading token IDs: %s\n", err)
			os.Exit(1)
		}

		output, err := logits(tensors, cfg, tokenIds)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing logits: %s\n", err)
			os.Exit(1)
		}
		printJSON(output.Values)

	case "generate":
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

		tokenIds, err := loadTokenIds(os.Args[4])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading token IDs: %s\n", err)
			os.Exit(1)
		}

		tokenConfig, err := loadToken(os.Args[5])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading counts: %s\n", err)
			os.Exit(1)
		}

		promptLen := len(tokenIds)
		for range tokenConfig.Count {
			output, err := logits(tensors, cfg, tokenIds)
			if err != nil {
				fmt.Fprintf(os.Stderr, "Error computing logits: %s\n", err)
				os.Exit(1)
			}
			// sample here
			var id int
			if tokenConfig.Temperature > 0 {
				var r float64
				if _, err := fmt.Fscan(os.Stdin, &r); err != nil {
					fmt.Fprintf(os.Stderr, "Error reading sample: %s\n", err)
					os.Exit(1)
				}
				id = topPSampling(tokenConfig.Top_p, tokenConfig.Temperature, output.Values, r)
			} else {
				id, _ = findMax(output.Values)
			}
			tokenIds = append(tokenIds, id)
		}
		printJSON(tokenIds[promptLen:])
	default:
		fmt.Fprintf(os.Stderr, "Unknown command %s\n", command)
		os.Exit(1)
	}
}
