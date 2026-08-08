package hungarian_test

import (
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"sort"
	"strings"
	"testing"

	"github.com/syzio/hungarian-go"
)

// ---------------------------------------------------------------
// Core algorithm
// ---------------------------------------------------------------

func TestClassic4x4Example(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{82, 83, 69, 92},
		{77, 37, 49, 92},
		{11, 69, 5, 86},
		{8, 9, 98, 23},
	})
	requireNoError(t, err)

	requireCost(t, result, 140)

	m := result.Map()
	if len(m) != 4 {
		t.Fatalf("expected 4 assignments, got %d", len(m))
	}

	keys := make([]int, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	requireIntSlice(t, keys, []int{0, 1, 2, 3})

	cols := make([]int, 0, len(m))
	for _, c := range m {
		cols = append(cols, c)
	}
	sort.Ints(cols)
	requireIntSlice(t, cols, []int{0, 1, 2, 3})
}

func Test1x1Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{42}})
	requireNoError(t, err)

	requireCost(t, result, 42)
	requirePairs(t, result.Assignments(), [][2]int{{0, 0}})
}

func Test2x2Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{1, 2}, {3, 4}})
	requireNoError(t, err)

	requireCost(t, result, 5)
}

func Test3x3Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{10, 5, 13}, {3, 7, 2}, {8, 12, 6}})
	requireNoError(t, err)

	requireCost(t, result, 14)
}

func Test5x5Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{7, 53, 183, 439, 863},
		{497, 383, 563, 79, 973},
		{287, 63, 343, 169, 583},
		{627, 343, 773, 959, 943},
		{767, 473, 103, 699, 303},
	})
	requireNoError(t, err)

	requireCost(t, result, 1075)
	if result.Len() != 5 {
		t.Fatalf("expected 5 assignments, got %d", result.Len())
	}

	m := result.Map()
	cols := make([]int, 0, len(m))
	for _, c := range m {
		cols = append(cols, c)
	}
	sort.Ints(cols)
	requireIntSlice(t, cols, []int{0, 1, 2, 3, 4})
}

func TestAllZeros(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
	requireNoError(t, err)

	requireCost(t, result, 0)
}

func TestIdentityLikeMatrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0, 100, 100}, {100, 0, 100}, {100, 100, 0}})
	requireNoError(t, err)

	requireCost(t, result, 0)
	requireIntMap(t, result.Map(), map[int]int{0: 0, 1: 1, 2: 2})
}

func TestFloatValues(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{1.5, 2.7}, {3.1, 0.8}})
	requireNoError(t, err)

	if math.Abs(result.Cost()-2.3) > 1e-10 {
		t.Fatalf("expected cost ~2.3, got %v", result.Cost())
	}
}

func TestNegativeValues(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{-1, -2}, {-3, -4}})
	requireNoError(t, err)

	requireCost(t, result, -5)
}

// ---------------------------------------------------------------
// Maximization
// ---------------------------------------------------------------

func TestMaximize3x3(t *testing.T) {
	h, err := hungarian.NewWithMode(hungarian.Maximize)
	requireNoError(t, err)

	result, err := h.Solve([][]float64{
		{10, 5, 13},
		{3, 7, 2},
		{8, 12, 6},
	})
	requireNoError(t, err)

	requireCost(t, result, 28)
}

func TestMaximize2x2(t *testing.T) {
	h, err := hungarian.NewWithMode(hungarian.Maximize)
	requireNoError(t, err)

	result, err := h.Solve([][]float64{{1, 2}, {3, 4}})
	requireNoError(t, err)

	requireCost(t, result, 5)
}

func TestMaximizeWithInfForbiddenCell(t *testing.T) {
	// Regression: negating before sanitizing must not turn a forbidden
	// (Inf) cell into the most attractive one once minimized.
	h, err := hungarian.NewWithMode(hungarian.Maximize)
	requireNoError(t, err)

	result, err := h.Solve([][]float64{
		{1, math.Inf(1)},
		{1, 1},
	})
	requireNoError(t, err)

	requireCost(t, result, 2)
	if result.Len() != 2 {
		t.Fatalf("expected Len() 2, got %d", result.Len())
	}
}

// ---------------------------------------------------------------
// Empty matrix
// ---------------------------------------------------------------

func TestEmptyMatrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{})
	requireNoError(t, err)

	requireCost(t, result, 0)
	requirePairs(t, result.Assignments(), [][2]int{})
	requireIntMap(t, result.Map(), map[int]int{})
}

// ---------------------------------------------------------------
// Reuse across calls
// ---------------------------------------------------------------

func TestMultipleSolvesOnSameInstance(t *testing.T) {
	h := hungarian.New()

	r1, err := h.Solve([][]float64{{1, 2}, {3, 4}})
	requireNoError(t, err)
	r2, err := h.Solve([][]float64{{10, 5, 13}, {3, 7, 2}, {8, 12, 6}})
	requireNoError(t, err)
	r3, err := h.Solve([][]float64{{99}})
	requireNoError(t, err)

	requireCost(t, r1, 5)
	requireCost(t, r2, 14)
	requireCost(t, r3, 99)
}

// ---------------------------------------------------------------
// Result object
// ---------------------------------------------------------------

func TestResultMap(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0, 100, 100}, {100, 0, 100}, {100, 100, 0}})
	requireNoError(t, err)

	requireIntMap(t, result.Map(), map[int]int{0: 0, 1: 1, 2: 2})
}

func TestResultLen(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0, 100, 100}, {100, 0, 100}, {100, 100, 0}})
	requireNoError(t, err)

	if result.Len() != 3 {
		t.Fatalf("expected Len() 3, got %d", result.Len())
	}
}

func TestResultIterable(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0, 100}, {100, 0}})
	requireNoError(t, err)

	pairs := make([][2]int, 0)
	for _, pair := range result.Assignments() { //nolint:staticcheck // demonstrates Assignments() is rangeable, not a substitute for append
		pairs = append(pairs, pair)
	}

	requirePairs(t, pairs, result.Assignments())
}

func TestResultStringable(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0, 100, 100}, {100, 0, 100}, {100, 100, 0}})
	requireNoError(t, err)

	if result.String() != "3 assignments, cost: 0" {
		t.Fatalf("unexpected String(): %q", result.String())
	}
}

func TestResultJSONSerializable(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{1, 2}, {3, 4}})
	requireNoError(t, err)

	data, err := json.Marshal(result)
	requireNoError(t, err)

	var decoded map[string]any
	requireNoError(t, json.Unmarshal(data, &decoded))

	if decoded["cost"] != float64(5) {
		t.Fatalf("unexpected cost in JSON: %v", decoded["cost"])
	}
	if _, ok := decoded["assignments"]; !ok {
		t.Fatalf("expected assignments key in JSON")
	}
}

func TestEmptyResultInterfaces(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{})
	requireNoError(t, err)

	if result.Len() != 0 {
		t.Fatalf("expected Len() 0, got %d", result.Len())
	}
	if result.String() != "0 assignments, cost: 0" {
		t.Fatalf("unexpected String(): %q", result.String())
	}

	data, err := json.Marshal(result)
	requireNoError(t, err)
	if string(data) != `{"assignments":[],"cost":0}` {
		t.Fatalf("unexpected JSON: %s", data)
	}
}

func TestAssignmentsSortedByRow(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{82, 83, 69, 92},
		{77, 37, 49, 92},
		{11, 69, 5, 86},
		{8, 9, 98, 23},
	})
	requireNoError(t, err)

	rows := make([]int, 0)
	for _, pair := range result.Assignments() {
		rows = append(rows, pair[0])
	}
	sorted := append([]int(nil), rows...)
	sort.Ints(sorted)

	requireIntSlice(t, rows, sorted)
}

// ---------------------------------------------------------------
// Rectangular matrices
// ---------------------------------------------------------------

func TestTall2x1Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0}, {11}})
	requireNoError(t, err)

	requireCost(t, result, 0)
	requireIntMap(t, result.Map(), map[int]int{0: 0})
}

func TestWide1x2Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{0, 1}})
	requireNoError(t, err)

	requireCost(t, result, 0)
	requireIntMap(t, result.Map(), map[int]int{0: 0})
}

func TestTall3x2Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{5, 10}, {1, 8}, {7, 3}})
	requireNoError(t, err)

	requireCost(t, result, 4)
	if result.Len() != 2 {
		t.Fatalf("expected Len() 2, got %d", result.Len())
	}
}

func TestWide2x3Matrix(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{5, 1, 7}, {10, 8, 3}})
	requireNoError(t, err)

	requireCost(t, result, 4)
	if result.Len() != 2 {
		t.Fatalf("expected Len() 2, got %d", result.Len())
	}
}

// ---------------------------------------------------------------
// Inf (forbidden cells)
// ---------------------------------------------------------------

func TestInfForbiddenCells(t *testing.T) {
	inf := math.Inf(1)
	result, err := hungarian.New().Solve([][]float64{
		{10, 2, inf, 15},
		{15, inf, inf, 2},
		{1, inf, inf, 4},
		{2, inf, inf, 10},
	})
	requireNoError(t, err)

	requireCost(t, result, 5)
	if result.Len() != 3 {
		t.Fatalf("expected Len() 3, got %d", result.Len())
	}
	if math.IsInf(result.Cost(), 0) {
		t.Fatalf("cost must not be infinite")
	}
}

func TestAllInf1x1(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{{math.Inf(1)}})
	requireNoError(t, err)

	requireCost(t, result, 0)
	if result.Len() != 0 {
		t.Fatalf("expected Len() 0, got %d", result.Len())
	}
}

// ---------------------------------------------------------------
// Reference test cases
// ---------------------------------------------------------------

func TestReferenceCase1(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{1, 2, 3, 0, 1},
		{0, 2, 3, 12, 1},
		{3, 0, 1, 13, 1},
		{3, 1, 1, 12, 0},
		{3, 1, 1, 12, 0},
	})
	requireNoError(t, err)

	requireCost(t, result, 1)
}

func TestReferenceCase2(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{0, 2, 0, 0, 1},
		{0, 3, 12, 1, 1},
		{3, 1, 1, 13, 1},
		{3, 1, 1, 12, 0},
		{3, 1, 1, 12, 0},
	})
	requireNoError(t, err)

	requireCost(t, result, 2)
}

func TestReference10x10Case3(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{-3, -3, -3, -3, -2, -2, -2, -2, -99, -99},
		{-3, -3, -3, -3, -5, -5, -5, -5, -2, -99},
		{-2, -2, -2, -2, -5, -5, -5, -5, -3, -99},
		{-2, -2, -2, -2, -5, -5, -5, -5, -99, -3},
		{-3, -3, -3, -3, -2, -2, -2, -2, -99, -5},
		{-4, -4, -4, -4, -3, -3, -3, -3, -1, -99},
		{-4, -4, -4, -4, -3, -3, -3, -3, -99, -1},
		{-4, -4, -4, -4, -1, -1, -1, -1, -99, -99},
		{-1, -1, -1, -1, -3, -3, -3, -3, -6, -99},
		{-3, -3, -3, -3, -1, -1, -1, -1, -99, -6},
	})
	requireNoError(t, err)

	requireCost(t, result, -231)
}

func TestReference10x10Case4(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{-2, -2, -2, -2, -5, -5, -5, -5, -3, -99},
		{-2, -2, -2, -2, -5, -5, -5, -5, -99, -3},
		{-2, -2, -2, -2, -3, -3, -3, -3, -99, -99},
		{-3, -3, -3, -3, -5, -5, -5, -5, -8, -2},
		{-2, -2, -2, -2, -3, -3, -3, -3, -99, -8},
		{-3, -3, -3, -3, -1, -1, -1, -1, -99, -4},
		{-1, -1, -1, -1, -3, -3, -3, -3, -99, -99},
		{-3, -3, -3, -3, -1, -1, -1, -1, -6, -99},
		{-3, -3, -3, -3, -1, -1, -1, -1, -99, -6},
		{-1, -1, -1, -1, -3, -3, -3, -3, -7, -99},
	})
	requireNoError(t, err)

	requireCost(t, result, -227)
}

func TestReference10x10Case5(t *testing.T) {
	result, err := hungarian.New().Solve([][]float64{
		{-5, -5, -5, -5, -3, -3, -3, -3, -6, -2},
		{-2, -2, -2, -2, -3, -3, -3, -3, -99, -6},
		{-3, -3, -3, -3, -2, -2, -2, -2, -99, -99},
		{-2, -2, -2, -2, -3, -3, -3, -3, -11, -5},
		{-3, -3, -3, -3, -2, -2, -2, -2, -99, -11},
		{-3, -3, -3, -3, -4, -4, -4, -4, -1, -7},
		{-4, -4, -4, -4, -1, -1, -1, -1, -3, -99},
		{-3, -3, -3, -3, -4, -4, -4, -4, -9, -1},
		{-1, -1, -1, -1, -4, -4, -4, -4, -99, -9},
		{-4, -4, -4, -4, -1, -1, -1, -1, -10, -3},
	})
	requireNoError(t, err)

	requireCost(t, result, -229)
}

// ---------------------------------------------------------------
// Validation
// ---------------------------------------------------------------

func TestEmptyRowErrors(t *testing.T) {
	_, err := hungarian.New().Solve([][]float64{{}})
	requireInvalidMatrixWithMessage(t, err, "must not be empty")
}

func TestJaggedMatrixErrors(t *testing.T) {
	_, err := hungarian.New().Solve([][]float64{{1, 2, 3}, {4, 5, 6}, {7, 8}})
	requireInvalidMatrixWithMessage(t, err, "row 2 must have 3 columns")
}

func TestNaNValueErrors(t *testing.T) {
	_, err := hungarian.New().Solve([][]float64{{math.NaN(), 1}, {1, 1}})
	requireInvalidMatrixWithMessage(t, err, "NaN")
}

func TestNegativeInfValueErrors(t *testing.T) {
	_, err := hungarian.New().Solve([][]float64{{math.Inf(-1), 1}, {1, 1}})
	requireInvalidMatrixWithMessage(t, err, "-Inf")
}

func TestInvalidModeErrors(t *testing.T) {
	_, err := hungarian.NewWithMode("invalid")
	if !errors.Is(err, hungarian.ErrInvalidMode) {
		t.Fatalf("expected ErrInvalidMode, got %v", err)
	}
}

// ---------------------------------------------------------------
// helpers
// ---------------------------------------------------------------

func requireNoError(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

func requireCost(t *testing.T, result *hungarian.Result, want float64) {
	t.Helper()
	if result.Cost() != want {
		t.Fatalf("expected cost %v, got %v", want, result.Cost())
	}
}

func requirePairs(t *testing.T, got, want [][2]int) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("expected pairs %v, got %v", want, got)
	}
}

func requireIntSlice(t *testing.T, got, want []int) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("expected %v, got %v", want, got)
	}
}

func requireIntMap(t *testing.T, got, want map[int]int) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("expected %v, got %v", want, got)
	}
}

func requireInvalidMatrixWithMessage(t *testing.T, err error, substr string) {
	t.Helper()
	if !errors.Is(err, hungarian.ErrInvalidMatrix) {
		t.Fatalf("expected ErrInvalidMatrix, got %v", err)
	}
	if !strings.Contains(err.Error(), substr) {
		t.Fatalf("expected error to contain %q, got %q", substr, err.Error())
	}
}
