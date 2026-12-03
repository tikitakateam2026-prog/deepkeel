import pytest

from deepkeel.core.registry import Registry, registry_name


def test_register_and_build_from_config():
    reg = Registry("thing")

    @reg.register("adder")
    class Adder:
        def __init__(self, a, b=1):
            self.total = a + b

    assert reg.build({"name": "adder", "a": 2}).total == 3
    assert reg.build("adder", a=5, b=5).total == 10
    assert registry_name(Adder) == "adder"


def test_unknown_name_suggests_close_match():
    reg = Registry("thing")
    reg.register("linear")(lambda: None)
    with pytest.raises(KeyError, match="Did you mean 'linear'"):
        reg.get("lineer")


def test_duplicate_registration_fails():
    reg = Registry("thing")
    reg.register("x")(type("A", (), {}))
    with pytest.raises(KeyError):
        reg.register("x")(type("B", (), {}))


def test_build_does_not_mutate_config():
    reg = Registry("thing")
    reg.register("f")(lambda **kw: kw)
    cfg = {"name": "f", "a": 1}
    reg.build(cfg)
    assert cfg == {"name": "f", "a": 1}
