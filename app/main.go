package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
)

// Usage: run.sh <command> <arg1> <arg2> ...
func main() {
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "usage: run.sh <command> [<args>...]\n")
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
			fmt.Fprintln(os.Stderr, "usage: run.sh embed model.safetensors ids.json")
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
		wts, err := embed(tensors, tokenIds, 0)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error embedding output: %s\n", err)
			os.Exit(1)
		}
		printJSON(wts.rows())

	case "attn":
		if len(os.Args) != 6 {
			fmt.Fprintln(os.Stderr, "usage: run.sh attn model.safetensors config.json layer input.json")
			os.Exit(1)
		}

		tensors, cfg, input, err := loadLayerInputs(os.Args[2], os.Args[3], os.Args[5])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		output, err := attention(tensors, cfg, os.Args[4], input, nil)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing attention: %s\n", err)
			os.Exit(1)
		}
		printJSON(output.rows())

	case "block":
		if len(os.Args) != 6 {
			fmt.Fprintln(os.Stderr, "usage: run.sh block model.safetensors config.json layer input.json")
			os.Exit(1)
		}

		tensors, cfg, input, err := loadLayerInputs(os.Args[2], os.Args[3], os.Args[5])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		output, err := block(tensors, cfg, os.Args[4], input, nil)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing block: %s\n", err)
			os.Exit(1)
		}
		printJSON(output.rows())
	case "logits":
		if len(os.Args) != 5 {
			fmt.Fprintln(os.Stderr, "usage: run.sh logits model.safetensors config.json ids.json")
			os.Exit(1)
		}

		// take inputs
		tensors, cfg, tokenIds, err := loadTokenInputs(os.Args[2], os.Args[3], os.Args[4])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		output, err := logits(tensors, cfg, tokenIds, nil, 0)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error computing logits: %s\n", err)
			os.Exit(1)
		}
		printJSON(output.Values)

	case "generate", "stream":
		if len(os.Args) != 6 {
			fmt.Fprintf(os.Stderr, "usage: run.sh %s model.safetensors config.json ids.json tokens.json\n", command)
			os.Exit(1)
		}

		// take inputs
		tensors, cfg, tokenIds, err := loadTokenInputs(os.Args[2], os.Args[3], os.Args[4])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		tokenConfig, err := loadToken(os.Args[5])
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error loading counts: %s\n", err)
			os.Exit(1)
		}

		generated := []int{}
		emit := func(id int) error {
			if command == "stream" {
				// print out streaming stuff
				_, err := fmt.Fprintln(os.Stdout, id)
				return err
			}
			generated = append(generated, id)
			return nil
		}
		if err := generate(context.Background(), tensors, cfg, tokenIds, tokenConfig, os.Stdin, emit); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if command == "generate" {
			printJSON(generated)
		}
	case "serve":
		if len(os.Args) != 5 {
			fmt.Fprintf(os.Stderr, "usage: run.sh serve model.safetensors config.json address\n")
			os.Exit(1)
		}

		// take inputs
		tensors, cfg, err := loadModel(os.Args[2], os.Args[3])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}

		http.HandleFunc("/generate", newSSEHandler(cfg, tensors))
		fmt.Println("server is running on", os.Args[4])
		if err := http.ListenAndServe(os.Args[4], nil); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	default:
		fmt.Fprintf(os.Stderr, "Unknown command %s\n", command)
		os.Exit(1)
	}
}

func printJSON(value any) {
	if err := json.NewEncoder(os.Stdout).Encode(value); err != nil {
		fmt.Fprintf(os.Stderr, "Error printing JSON: %s\n", err)
		os.Exit(1)
	}
}
