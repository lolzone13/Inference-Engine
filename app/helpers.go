package main

import (
	"encoding/json"
	"fmt"
	"os"
)

func printJSON(value any) {
	if err := json.NewEncoder(os.Stdout).Encode(value); err != nil {
		fmt.Fprintf(os.Stderr, "Error printing JSON: %s\n", err)
		os.Exit(1)
	}
}
