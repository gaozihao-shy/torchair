# tests/test_torchair_logging_bootstrap.py
import os
import sys
import importlib
import logging
import pytest

def _purge_torchair_modules():
    """移除所有已加载的 torchair 相关模块，模拟首次导入场景。"""
    for name in list(sys.modules.keys()):
        if name == "torchair" or name.startswith("torchair."):
            sys.modules.pop(name, None)

@pytest.fixture(autouse=True)
def _isolate_env_and_modules(monkeypatch):
    # 隔离环境变量
    monkeypatch.delenv("TORCH_COMPILE_DEBUG", raising=False)
    # 隔离导入缓存
    _purge_torchair_modules()
    yield
    _purge_torchair_modules()


def test_TC001(caplog, monkeypatch):
    """TC-001: TORCH_COMPILE_DEBUG=1 时 logger 级别应为 DEBUG 且能打印 DEBUG 日志"""
    monkeypatch.setenv("TORCH_COMPILE_DEBUG", "1")
    # 捕获 TorchAir 名称空间下的日志
    caplog.set_level(logging.DEBUG, logger="torchair")

    import torchair  
    from torchair.core import utils as u

    assert u.logger.level == logging.DEBUG
    assert u.logger.isEnabledFor(logging.DEBUG)

    u.logger.debug("TC001 DEBUG LOG")
    assert "TC001 DEBUG LOG" in caplog.text


def test_TC002(caplog):
    """TC-002: 未设置环境变量时 logger 级别为 ERROR，能打印 ERROR 日志且不会打印 DEBUG"""
    caplog.set_level(logging.DEBUG, logger="torchair")

    import torchair  
    from torchair.core import utils as u

    assert u.logger.level == logging.ERROR
    assert not u.logger.isEnabledFor(logging.DEBUG)

    u.logger.debug("TC002 DEBUG")   # 不应出现
    u.logger.error("TC002 ERROR")   # 应出现

    assert "TC002 ERROR" in caplog.text
    assert "TC002 DEBUG" not in caplog.text


def test_TC003(caplog, monkeypatch):
    """TC-003: 导入完成后再设置环境变量不应改变现有 logger 级别"""
    caplog.set_level(logging.DEBUG, logger="torchair")

    import torchair  
    from torchair.core import utils as u

    assert u.logger.level == logging.ERROR

    # 导入后再改环境变量，不应改变级别
    monkeypatch.setenv("TORCH_COMPILE_DEBUG", "1")
    assert u.logger.level == logging.ERROR

    # 尝试打印 DEBUG（不应出现）
    u.logger.debug("TC003 DEBUG AFTER IMPORT")
    assert "TC003 DEBUG AFTER IMPORT" not in caplog.text


def test_TC004(caplog, monkeypatch):
    """TC-004: TORCH_COMPILE_DEBUG=1 时，用户将 logger 级别设置为 ERROR，应以用户设置为准"""
    monkeypatch.setenv("TORCH_COMPILE_DEBUG", "1")
    caplog.set_level(logging.DEBUG, logger="torchair")

    import torchair  # noqa: F401
    from torchair.core import utils as u

    # 框架初始化应当把级别设置为 DEBUG
    assert u.logger.level == logging.DEBUG

    # 用户在自己的程序中覆盖为 ERROR
    u.logger.setLevel(logging.ERROR)
    assert u.logger.level == logging.ERROR

    # 仅 ERROR 应出现；DEBUG 不应出现
    u.logger.debug("TC008 DEBUG (should not appear)")
    u.logger.error("TC008 ERROR (should appear)")

    assert "TC008 ERROR (should appear)" in caplog.text
    assert "TC008 DEBUG (should not appear)" not in caplog.text