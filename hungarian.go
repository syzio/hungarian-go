// Package hungarian implements the Kuhn-Munkres (Hungarian) algorithm for
// the assignment problem.
//
// It solves the problem of optimally assigning workers to jobs given a cost
// matrix, in O(n^3) time. It supports square and rectangular matrices, and
// +/-Inf values to mark forbidden assignments.
package hungarian

import (
	"fmt"
	"math"
)

// Mode selects whether Hungarian.Solve minimizes or maximizes total cost.
type Mode string

const (
	// Minimize finds the assignment with the lowest total cost.
	Minimize Mode = "minimize"

	// Maximize finds the assignment with the highest total cost.
	Maximize Mode = "maximize"
)

// Hungarian solves assignment problems via the Kuhn-Munkres algorithm.
//
// A Hungarian value holds no state between calls to Solve, so it is safe
// for concurrent and repeated use.
type Hungarian struct {
	mode Mode
}

// New returns a Hungarian solver in minimize mode.
func New() *Hungarian {
	return &Hungarian{mode: Minimize}
}

// NewWithMode returns a Hungarian solver using the given mode.
func NewWithMode(mode Mode) (*Hungarian, error) {
	if mode != Minimize && mode != Maximize {
		return nil, fmt.Errorf("%w %q: use hungarian.Minimize or hungarian.Maximize", ErrInvalidMode, mode)
	}

	return &Hungarian{mode: mode}, nil
}

// Solve solves the assignment problem for the given cost matrix.
//
// The matrix may be square or rectangular; extra rows or columns are left
// unassigned. Use math.Inf(1) to mark a cell as a forbidden assignment.
func (h *Hungarian) Solve(matrix [][]float64) (*Result, error) {
	if err := validate(matrix); err != nil {
		return nil, err
	}

	rows := len(matrix)
	if rows == 0 {
		return &Result{assignments: [][2]int{}, cost: 0}, nil
	}
	cols := len(matrix[0])

	// Keep a reference to the original for cost calculation and Inf detection.
	original := matrix

	// Negate before sanitizing, or a forbidden cell becomes the *most*
	// attractive once minimized.
	work := matrix
	if h.mode == Maximize {
		work = negate(work)
	}

	n := max(cols, rows)

	// Replace Inf with a large finite sentinel to avoid NaN in arithmetic.
	work = sanitize(work, rows, cols, n)

	// Pad to square if rectangular.
	if rows != cols {
		work = pad(work, rows, cols, n)
	}

	raw := munkres(work, n)

	// Filter out dummy rows/columns and forbidden (Inf) assignments.
	assignments := make([][2]int, 0, n)
	cost := 0.0
	for _, pair := range raw {
		row, col := pair[0], pair[1]

		if row >= rows || col >= cols {
			continue
		}

		if math.IsInf(original[row][col], 0) {
			continue
		}

		assignments = append(assignments, pair)
		cost += original[row][col]
	}

	return &Result{assignments: assignments, cost: cost}, nil
}

// munkres runs the core Kuhn-Munkres algorithm — O(n^3).
//
// It uses the potential (dual variable) formulation with augmenting paths.
func munkres(matrix [][]float64, n int) [][2]int {
	// Potentials that keep every reduced cost non-negative.
	u := make([]float64, n+1)
	v := make([]float64, n+1)

	// Row assigned to each column (0 = none), and each column's predecessor
	// for backtracking.
	match := make([]int, n+1)
	parent := make([]int, n+1)

	for i := 1; i <= n; i++ {
		slack := make([]float64, n+1)
		visited := make([]bool, n+1)
		for j := range slack {
			slack[j] = math.Inf(1)
		}

		match[0] = i
		col := 0

		for {
			visited[col] = true
			row := match[col]
			delta := math.Inf(1)
			next := 0

			for j := 1; j <= n; j++ {
				if visited[j] {
					continue
				}

				reduced := matrix[row-1][j-1] - u[row] - v[j]

				if reduced < slack[j] {
					slack[j] = reduced
					parent[j] = col
				}

				if slack[j] < delta {
					delta = slack[j]
					next = j
				}
			}

			for j := 0; j <= n; j++ {
				if visited[j] {
					u[match[j]] += delta
					v[j] -= delta
				} else {
					slack[j] -= delta
				}
			}

			col = next
			if match[col] == 0 {
				break
			}
		}

		// Flip the matching along the augmenting path.
		for {
			next := parent[col]
			match[col] = match[next]
			col = next
			if col == 0 {
				break
			}
		}
	}

	result := make([][2]int, n)
	for j := 1; j <= n; j++ {
		result[match[j]-1] = [2]int{match[j] - 1, j - 1}
	}

	return result
}

// sanitize replaces +/-Inf values with a large finite sentinel so arithmetic
// stays valid. Sentinel = (sum of absolute finite values + 1) * max dimension.
//
// Rows without a forbidden cell are passed through unchanged rather than
// copied, since only a few rows typically carry Inf values.
func sanitize(matrix [][]float64, rows, cols, n int) [][]float64 {
	rowHasInf := make([]bool, rows)
	anyInf := false
	sum := 0.0

	for i := range rows {
		for j := range cols {
			if math.IsInf(matrix[i][j], 0) {
				rowHasInf[i] = true
				anyInf = true
			} else {
				sum += math.Abs(matrix[i][j])
			}
		}
	}

	if !anyInf {
		return matrix
	}

	sentinel := (sum + 1) * float64(n)

	sanitized := make([][]float64, rows)
	for i := range rows {
		if !rowHasInf[i] {
			sanitized[i] = matrix[i]
			continue
		}

		row := make([]float64, cols)
		for j := range cols {
			if math.IsInf(matrix[i][j], 0) {
				row[j] = sentinel
			} else {
				row[j] = matrix[i][j]
			}
		}
		sanitized[i] = row
	}

	return sanitized
}

// pad grows a rectangular matrix to n x n with zero-cost dummy cells.
func pad(matrix [][]float64, rows, cols, n int) [][]float64 {
	padded := make([][]float64, n)

	for i := range rows {
		if cols == n {
			padded[i] = matrix[i]
			continue
		}

		row := make([]float64, n)
		copy(row, matrix[i])
		padded[i] = row
	}

	for i := rows; i < n; i++ {
		padded[i] = make([]float64, n)
	}

	return padded
}

// validate checks matrix structure: non-empty rows, consistent row lengths,
// and finite values (+Inf is allowed as a forbidden-cell marker).
func validate(matrix [][]float64) error {
	rows := len(matrix)
	if rows == 0 {
		return nil
	}

	cols := -1
	for i, row := range matrix {
		length := len(row)

		if length == 0 {
			return fmt.Errorf("%w: row %d must not be empty", ErrInvalidMatrix, i)
		}

		if cols == -1 {
			cols = length
		} else if length != cols {
			return fmt.Errorf("%w: row %d must have %d columns, %d given", ErrInvalidMatrix, i, cols, length)
		}

		for j, value := range row {
			if math.IsNaN(value) {
				return fmt.Errorf("%w: the value at [%d][%d] must be finite, NaN given", ErrInvalidMatrix, i, j)
			}
			if math.IsInf(value, -1) {
				return fmt.Errorf("%w: the value at [%d][%d] must be finite, -Inf given", ErrInvalidMatrix, i, j)
			}
		}
	}

	return nil
}

// negate flips the sign of every value, letting the solver always minimize.
func negate(matrix [][]float64) [][]float64 {
	negated := make([][]float64, len(matrix))
	for i, row := range matrix {
		negatedRow := make([]float64, len(row))
		for j, value := range row {
			negatedRow[j] = -value
		}
		negated[i] = negatedRow
	}

	return negated
}
