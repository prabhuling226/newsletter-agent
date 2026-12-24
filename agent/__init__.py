"""Newsletter Agent package."""
import sys
import types
import uuid

if "uuid_utils" not in sys.modules:
    _fake = types.ModuleType("uuid_utils")
    _compat = types.ModuleType("uuid_utils.compat")

    def _uuid7():
        return uuid.uuid4()

    _compat.uuid7 = _uuid7
    _fake.compat = _compat
    sys.modules["uuid_utils"] = _fake
    sys.modules["uuid_utils.compat"] = _compat