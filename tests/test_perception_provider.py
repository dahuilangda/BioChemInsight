from utils import perception_provider


def test_direct_scope_overrides_the_declared_provider_only_while_open():
    perception_provider.set_provider("agent")
    assert perception_provider.provider() == "agent"
    with perception_provider.direct_model_scope():
        assert perception_provider.provider() == "deployment"
        with perception_provider.direct_model_scope():
            assert perception_provider.provider() == "deployment"
        assert perception_provider.provider() == "deployment"
    assert perception_provider.provider() == "agent"
    perception_provider.set_provider("")


def test_direct_scope_closes_after_an_error():
    perception_provider.set_provider("agent")
    try:
        with perception_provider.direct_model_scope():
            raise RuntimeError("model call failed")
    except RuntimeError:
        pass
    assert perception_provider.provider() == "agent"
    perception_provider.set_provider("")
