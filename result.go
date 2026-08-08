package hungarian

import (
	"encoding/json"
	"fmt"
)

// Result is the immutable outcome of a Hungarian algorithm solve.
type Result struct {
	assignments [][2]int
	cost        float64
}

type jsonResult struct {
	Assignments [][2]int `json:"assignments"`
	Cost        float64  `json:"cost"`
}

// Assignments returns row-to-column assignment pairs, sorted by row index.
// Each entry is [rowIndex, columnIndex].
func (r *Result) Assignments() [][2]int {
	return r.assignments
}

// Cost returns the optimal total cost of the assignment.
func (r *Result) Cost() float64 {
	return r.cost
}

// Map returns the assignments as a row -> column map.
func (r *Result) Map() map[int]int {
	m := make(map[int]int, len(r.assignments))
	for _, pair := range r.assignments {
		m[pair[0]] = pair[1]
	}
	return m
}

// Len returns the number of assignments.
func (r *Result) Len() int {
	return len(r.assignments)
}

// String implements fmt.Stringer.
func (r *Result) String() string {
	return fmt.Sprintf("%d assignments, cost: %v", len(r.assignments), r.cost)
}

// MarshalJSON implements json.Marshaler.
func (r *Result) MarshalJSON() ([]byte, error) {
	assignments := r.assignments
	if assignments == nil {
		assignments = [][2]int{}
	}

	return json.Marshal(jsonResult{Assignments: assignments, Cost: r.cost})
}
