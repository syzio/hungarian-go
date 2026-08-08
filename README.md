# Hungarian

Kuhn-Munkres (Hungarian) algorithm for the assignment problem in Go. Solves optimal assignment in O(n^3) time.

## Installation

```bash
go get github.com/syzio/hungarian-go
```

## Usage

```go
import "github.com/syzio/hungarian-go"

solver := hungarian.New()

result, err := solver.Solve([][]float64{
    {82, 83, 69, 92},
    {77, 37, 49, 92},
    {11, 69, 5, 86},
    {8, 9, 98, 23},
})

result.Cost()        // 140
result.Assignments() // [][2]int{{0, 2}, {1, 1}, {2, 0}, {3, 3}}
result.Map()          // map[int]int{0: 2, 1: 1, 2: 0, 3: 3}

result.Len()          // 4
json.Marshal(result)  // {"assignments":[[0,2],[1,1],[2,0],[3,3]],"cost":140}
result.String()       // "4 assignments, cost: 140"

for _, pair := range result.Assignments() {
    // pair[0] = row index, pair[1] = column index
}
```

`Result` implements `fmt.Stringer` and `json.Marshaler`.

### Maximization

```go
solver, err := hungarian.NewWithMode(hungarian.Maximize)
```

### Rectangular matrices

Matrices don't need to be square. Extra rows or columns are left unassigned automatically.

### Forbidden assignments

Use `math.Inf(1)` to mark cells that must not be assigned:

```go
result, err := solver.Solve([][]float64{
    {10, 2, math.Inf(1), 15},
    {15, math.Inf(1), math.Inf(1), 2},
    {1, math.Inf(1), math.Inf(1), 4},
    {2, math.Inf(1), math.Inf(1), 10},
})
```

`math.Inf(1)` (+Inf) is the only accepted non-finite value. `math.Inf(-1)` (-Inf) and `math.NaN()` are rejected with an error wrapping `hungarian.ErrInvalidMatrix`.

## Requirements

Go 1.25+

## License

MIT
