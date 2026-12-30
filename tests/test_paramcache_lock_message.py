"""F280: the timeout message of the library lock printed a literal backslash-n.

The f-string had ``\\\\n`` (an escaped backslash followed by ``n``), so the
user saw ``...locked for more than 0s.\\n  If you are sure...`` on one line
instead of two lines.
"""
import os
from pathlib import Path

import pytest


def test_entry_lock_timeout_message_has_a_real_line_break(tmp_path):
    from molechestra.errors import StageError
    from molechestra.paramcache import _entry_lock

    d = tmp_path / "entry"
    d.mkdir()
    lock = Path(str(d) + ".lock")
    lock.mkdir()
    # held by a live process (this one), so it is not considered abandoned
    (lock / "pid").write_text(str(os.getpid()), encoding="utf-8")

    with pytest.raises(StageError) as exc:
        with _entry_lock(d, timeout=0.0):
            pass
    msg = str(exc.value)
    # (the lock path is removed first: a Windows path may contain "\n...")
    assert "\\n" not in msg.replace(str(lock), ""), \
        f"literal backslash-n in the message: {msg!r}"
    first, second = msg.split("\n", 1)
    assert "locked for more than" in first
    assert second.lstrip().startswith("If you are sure nothing is running")
    assert str(lock) in second
