package main

import "sort"

type summary struct {
	Name  string    `json:"name"`
	DType string    `json:"dtype"`
	Shape []int     `json:"shape"`
	First []float32 `json:"first"`
}

func inspect(modelPath string) ([]summary, error) {
	tensors, err := loadTensors(modelPath)
	if err != nil {
		return nil, err
	}

	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)

	summaries := make([]summary, 0, len(names))
	for _, name := range names {
		t := tensors[name]
		first := t.Values[:min(4, len(t.Values))]
		summaries = append(summaries, summary{name, t.DType, t.Shape, first})
	}
	return summaries, nil
}
