package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
)

type responseBody struct {
	Ids         []int   `json:"ids"`
	Count       int     `json:"count"`
	Temperature float32 `json:"temperature"`
	Top_p       float32 `json:"top_p"`
}

func serve(modelPath, configPath, address string) error {
	tensors, cfg, err := loadModel(modelPath, configPath)
	if err != nil {
		return err
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/generate", newSSEHandler(cfg, tensors))
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "web/index.html")
	})
	mux.HandleFunc("GET /tokenizer.json", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "assets/tokenizer.json")
	})

	fmt.Println("server is running on", address)
	return http.ListenAndServe(address, mux)
}

func newSSEHandler(cfg config, tensors map[string]tensor) http.HandlerFunc {

	return func(w http.ResponseWriter, r *http.Request) {
		// validation
		if r.URL.Path != "/generate" {
			http.NotFound(w, r)
			return
		}
		if r.Method != "POST" {
			http.Error(w, "Invalid HTTP method", http.StatusMethodNotAllowed)
			return
		}

		// get tokenIds from request
		r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
		defer r.Body.Close()

		responseBody := responseBody{Top_p: 1}
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields() // Optional: reject unexpected JSON keys

		if err := dec.Decode(&responseBody); err != nil {
			http.Error(w, "Invalid JSON: "+err.Error(), http.StatusBadRequest)
			return
		}

		// check response body valid
		if len(responseBody.Ids) == 0 || responseBody.Count < 0 || responseBody.Count > tensors["wpe.weight"].Shape[0]-len(responseBody.Ids)+1 {
			http.Error(w, "Invalid body", http.StatusBadRequest)
			return
		}
		for _, id := range responseBody.Ids {
			if id < 0 || id >= tensors["wte.weight"].Shape[0] {
				http.Error(w, "Invalid token ID", http.StatusBadRequest)
				return
			}
		}

		fmt.Printf("Processing request from IP: %s, of size %d\n", r.RemoteAddr, r.ContentLength)

		// Set http headers required for SSE
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")

		// local only - maybe from config?
		w.Header().Set("Access-Control-Allow-Origin", "*")

		rc := http.NewResponseController(w)

		// Create the emit command
		emit := func(id int) error {
			if _, err := fmt.Fprintf(w, "data: %d\n\n", id); err != nil {
				return err
			}
			return rc.Flush()
		}
		if err := generate(r.Context(), tensors, cfg, responseBody.Ids, tokenConfig{
			Top_p:       responseBody.Top_p,
			Count:       responseBody.Count,
			Temperature: responseBody.Temperature,
		}, nil, emit); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return
		}

	}
}
