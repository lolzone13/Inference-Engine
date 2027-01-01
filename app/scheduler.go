package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"
)

var errQueueFull = errors.New("queue full")

var errWouldBlock = errors.New("client would block")

type batchItem struct {
	RequestID int
	IDs       []int
	Position  int
	ctx       context.Context
	tokens    tokenConfig
}

type batchResult struct {
	RequestID int
	Token     int
	Err       error
}

type backend interface {
	Step(batch []batchItem) []batchResult
	Release(requestID int)
}

type submission struct {
	request  request
	accepted chan error
}

type request struct {
	done                chan error
	pending             *batchResult
	requestId           int
	currentInput        []int
	position            int
	remainingTokenCount int
	tokenConfig         tokenConfig
	ctx                 context.Context
	emit                func(int) error
	timestamp           int64
}

func NewSchedulerRequest(
	ctx context.Context,
	currentInput []int,
	tokens tokenConfig,
	emit func(int) error,
) request {
	return request{
		currentInput:        currentInput,
		position:            0,
		remainingTokenCount: tokens.Count,
		tokenConfig:         tokens,
		ctx:                 ctx,
		emit:                emit,
		timestamp:           time.Now().UnixMilli(),
	}
}

type scheduler struct {
	incomingRequests []*request
	activeRequests   []*request
	// limit waiting and active requests separately
	nextRequestId int
	maxIncoming   int
	maxActive     int
	model         backend
}

func newScheduler(
	tensors map[string]tensor,
	cfg config,
	maxActive int,
) *scheduler {
	return newBoundedScheduler(tensors, cfg, maxActive, -1)
}

func newBoundedScheduler(
	tensors map[string]tensor,
	cfg config,
	maxActive, maxIncoming int,
) *scheduler {
	model := &cpuBackend{
		tensors: tensors,
		cfg:     cfg,
		cache:   make(map[int][][]kvCache),
	}
	s := newSchedulerWithBackend(model, maxActive)
	s.maxIncoming = maxIncoming
	return s
}

func newSchedulerWithBackend(model backend, maxActive int) *scheduler {
	return &scheduler{model: model, maxActive: maxActive, maxIncoming: -1}
}

func (s *scheduler) submit(
	ctx context.Context,
	ids []int,
	count int,
	emit func(int) error,
) error {
	return s.enqueue(NewSchedulerRequest(ctx, ids, tokenConfig{Count: count}, emit))
}

func (s *scheduler) enqueue(request request) error {
	if len(request.currentInput) == 0 || request.remainingTokenCount < 0 {
		return errors.New("invalid prompt or token count")
	}
	if request.remainingTokenCount == 0 {
		return nil
	}

	total := len(s.incomingRequests) + len(s.activeRequests)
	if s.maxIncoming >= 0 && total-s.maxActive >= s.maxIncoming {
		return errQueueFull
	}

	s.nextRequestId++
	request.requestId = s.nextRequestId
	s.incomingRequests = append(s.incomingRequests, &request)
	return nil
}

// Only this goroutine submits requests and advances the scheduler.
func (s *scheduler) run(incoming <-chan submission) {
	for {
		if len(s.activeRequests) == 0 && len(s.incomingRequests) == 0 {
			next := <-incoming
			next.accepted <- s.enqueue(next.request)
		}

		// Admit arrivals between rounds, even while other requests are active.
		for range len(incoming) {
			next := <-incoming
			next.accepted <- s.enqueue(next.request)
		}
		if s.step() == 0 && len(s.activeRequests) > 0 {
			// All remaining clients are blocked.
			time.Sleep(time.Millisecond)
		}
	}
}

func (s *scheduler) step() int {
	// clear out cancelled requests before filling slots
	s.incomingRequests = slices.DeleteFunc(s.incomingRequests, func(req *request) bool {
		return req.ctx.Err() != nil
	})
	s.activeRequests = slices.DeleteFunc(s.activeRequests, func(req *request) bool {
		if req.ctx.Err() == nil {
			return false
		}
		s.cleanup(req.requestId)
		return true
	})

	// fill free slots in arrival order
	slots := s.maxActive - len(s.activeRequests)
	count := min(slots, len(s.incomingRequests))
	if count > 0 {
		s.activeRequests = append(
			s.activeRequests,
			s.incomingRequests[:count]...)
		s.incomingRequests = slices.Delete(s.incomingRequests, 0, count)
	}

	// advance all active requests by 1
	var batch []batchItem
	ready := make(map[int]*request)
	for _, req := range s.activeRequests {
		if req.pending != nil {
			continue
		}
		ready[req.requestId] = req
		batch = append(batch, batchItem{
			RequestID: req.requestId,
			IDs:       req.currentInput,
			Position:  req.position,
			ctx:       req.ctx,
			tokens:    req.tokenConfig,
		})
	}
	if len(batch) > 0 {
		for _, result := range s.model.Step(batch) {
			if req := ready[result.RequestID]; req != nil {
				req.pending = &result
			}
		}
	}

	// deliver in order, retry blocked tokens next round
	delivered := 0
	for _, req := range s.activeRequests {
		result := req.pending
		if result == nil {
			result = &batchResult{Err: errors.New("missing model result")}
		}
		if req.ctx.Err() != nil || result.Err != nil {
			if req.done != nil && result.Err != nil {
				req.done <- result.Err
			}
			req.remainingTokenCount = 0
			continue
		}
		if err := req.emit(result.Token); errors.Is(err, errWouldBlock) {
			continue
		} else if err != nil {
			// log and skip rather than fail all the requests
			fmt.Printf("Failed to process request %d: %s\n", req.requestId, err)
			req.remainingTokenCount = 0
			continue
		}

		// update variables
		req.position += len(req.currentInput)
		req.remainingTokenCount--
		req.currentInput = []int{result.Token}
		req.pending = nil
		delivered++
	}

	// Then if any of them are complete, remove from active list, clear cache
	new_active_requests := make([]*request, 0)
	for _, req := range s.activeRequests {
		if req.remainingTokenCount == 0 {
			s.cleanup(req.requestId)
			continue
		}
		new_active_requests = append(new_active_requests, req)
	}

	s.activeRequests = new_active_requests
	return delivered
}

func (s *scheduler) cancel(requestId int) error {
	for i, val := range s.incomingRequests {
		if val.requestId == requestId {
			s.incomingRequests = slices.Delete(s.incomingRequests, i, i+1)
			return nil
		}
	}
	// Active requests
	for i, val := range s.activeRequests {
		if val.requestId == requestId {
			s.activeRequests = slices.Delete(s.activeRequests, i, i+1)
			s.cleanup(requestId)
			return nil
		}
	}

	return errors.New("request not found")
}

func (s *scheduler) cleanup(requestId int) {
	s.model.Release(requestId)
}
