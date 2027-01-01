package main

type kvCache struct {
	keys   [][]float32
	values [][]float32
}

func initializeCache(n_layer, n_head int) [][]kvCache {
	cache := make([][]kvCache, n_layer)

	for i := range n_layer {
		cache[i] = make([]kvCache, n_head)
	}

	return cache
}
