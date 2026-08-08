package hungarian

import "errors"

// ErrInvalidMatrix is the sentinel wrapped by errors returned when a matrix
// fails structural validation. Use errors.Is(err, ErrInvalidMatrix) to detect it.
var ErrInvalidMatrix = errors.New("invalid matrix")

// ErrInvalidMode is the sentinel wrapped by errors returned when constructing
// a Hungarian solver with an unknown mode.
var ErrInvalidMode = errors.New("invalid mode")
