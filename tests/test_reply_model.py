"""Request model aliases are validated against the server's model IDs."""

from types import SimpleNamespace

import pytest

from providerone.server.errors import ModelNotFound, RequestError
from providerone.server.http import requested_model

@pytest.mark.parametrize("asked, named", [("alias-a", "alias-a"), ("fake-27b", "fake-27b"), (None, "fake-27b")])
def test_requested_model_names_the_asked_id_or_the_served_one_when_omitted(asked, named):
    cuda = SimpleNamespace(served="fake-27b", model_ids=["fake-27b", "alias-a"])
    body = {} if asked is None else {"model": asked}
    assert requested_model(cuda, body) == named
    assert requested_model(cuda, {"model": None}) == "fake-27b"           # null is an omitted model


def test_an_unknown_or_malformed_model_is_refused():
    for app in (SimpleNamespace(served_name="fake-27b", model_ids=["fake-27b", "alias-a"]),
                SimpleNamespace(served="fake-27b", model_ids=["fake-27b", "alias-a"])):
        with pytest.raises(ModelNotFound, match="`other` does not exist") as found:
            requested_model(app, {"model": "other"})
        assert (found.value.code, found.value.param) == ("model_not_found", "model")
        with pytest.raises(RequestError, match="must be a string") as malformed:
            requested_model(app, {"model": 7})
        assert not isinstance(malformed.value, ModelNotFound)
