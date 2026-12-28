package destination

import (
	"errors"
	"fmt"
	"runtime/debug"

	"github.com/datazip-inc/olake/utils/errs"
)

// codePanicRecovered names a panic recovered on a goroutine of the destination path: a bug, not the data.
const codePanicRecovered = "destination.panic_recovered"

// writeFailure marks an error raised by the writer itself: a record that could not be encoded,
// flushed or committed. It carries no category on purpose: classification takes the innermost
// answer, so each engine's failure classifier checks this marker last, after its vendor rules.
type writeFailure struct{ err error }

func (w writeFailure) Error() string { return w.err.Error() }
func (w writeFailure) Unwrap() error { return w.err }

// WriteFailure marks err as raised by the writer itself.
func WriteFailure(err error) error {
	if err == nil {
		return nil
	}
	return writeFailure{err: err}
}

// IsWriteFailure reports whether err was marked by WriteFailure.
func IsWriteFailure(err error) bool {
	var marker writeFailure
	return errors.As(err, &marker)
}

// RecoverPanic turns a panic into *err, naming goroutineName, the one that panicked, with the stack: it fails the unit and
// not the process. Defer it first thing in every goroutine of a unit: recover works only there.
func RecoverPanic(goroutineName string, err *error) {
	if recovered := recover(); recovered != nil {
		*err = errs.Precondition(errs.InternalError, codePanicRecovered,
			fmt.Errorf("panic in %s: %v\n%s", goroutineName, recovered, debug.Stack()))
	}
}
