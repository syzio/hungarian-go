package hungarian_test

import (
	"fmt"
	"math"

	"github.com/syzio/hungarian-go"
)

func Example() {
	result, err := hungarian.New().Solve([][]float64{
		{82, 83, 69, 92},
		{77, 37, 49, 92},
		{11, 69, 5, 86},
		{8, 9, 98, 23},
	})
	if err != nil {
		panic(err)
	}

	fmt.Println(result)
	// Output: 4 assignments, cost: 140
}

func ExampleNewWithMode() {
	solver, err := hungarian.NewWithMode(hungarian.Maximize)
	if err != nil {
		panic(err)
	}

	result, err := solver.Solve([][]float64{
		{10, 5, 13},
		{3, 7, 2},
		{8, 12, 6},
	})
	if err != nil {
		panic(err)
	}

	fmt.Println(result.Cost())
	// Output: 28
}

func ExampleHungarian_Solve_forbiddenAssignments() {
	result, err := hungarian.New().Solve([][]float64{
		{10, 2, math.Inf(1), 15},
		{15, math.Inf(1), math.Inf(1), 2},
		{1, math.Inf(1), math.Inf(1), 4},
		{2, math.Inf(1), math.Inf(1), 10},
	})
	if err != nil {
		panic(err)
	}

	fmt.Println(result)
	// Output: 3 assignments, cost: 5
}

func ExampleResult_Map() {
	result, err := hungarian.New().Solve([][]float64{
		{0, 100, 100},
		{100, 0, 100},
		{100, 100, 0},
	})
	if err != nil {
		panic(err)
	}

	m := result.Map()
	fmt.Println(m[0], m[1], m[2])
	// Output: 0 1 2
}
