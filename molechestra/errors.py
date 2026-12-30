"""Typed exceptions of molechestra.

All of them carry actionable messages (what is missing / what to do). The top
level (cli.py) catches them, logs them and exits with a code != 0. No silent
failures.
"""


class MolechestraError(Exception):
    """Base of every molechestra exception."""

    #: suggested exit code for the process
    exit_code = 1


class PreflightError(MolechestraError):
    """A binary is missing, the conda env is not active, or an input file the
    stage needs is missing. Detected BEFORE anything is touched."""

    exit_code = 2


class StageError(MolechestraError):
    """An external tool returned exit code != 0, or a stage's logic could not
    complete. The message includes the stage + the exact command."""

    exit_code = 3


class ValidationError(MolechestraError):
    """A consistency check failed (charge != 0, prmtop NATOM != inpcrd,
    unexpected residue count, salt concentration out of range, etc.)."""

    exit_code = 4


def with_context(cause: MolechestraError, message: str) -> MolechestraError:
    """A new error with `message` and the SAME class and exit code as `cause`.

    F375: batch and pool add "stopped at X" to whatever failed, and they did
    it by wrapping every MolechestraError in a PreflightError: a StageError (3) or
    a ValidationError (4) came out as exit 2, against the table of
    PROJECT.md §9. Raise it `from cause`, so the traceback keeps the original.
    """
    try:
        new = type(cause)(message)
    except TypeError:             # a subclass with another __init__
        new = MolechestraError(message)
    new.exit_code = cause.exit_code
    return new
