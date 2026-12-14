"""Deep stage HOME uses a short private socket without loading model weights."""
from pathlib import Path
import os
import tempfile
import pytest
import roboeden_inference_runtime.client as module


def test_long_default_home_starts_and_reuses_a_real_worker(tmp_path,monkeypatch):
    monkeypatch.setenv('HOME',str(tmp_path/('nested-'*18)))
    # Keep this test's fallback private and distinct from production workers.
    with tempfile.TemporaryDirectory(prefix='ipc-') as temporary:
        short=Path(temporary)
        monkeypatch.setattr(module.tempfile,'gettempdir',lambda:str(short))
        client=module.connect_or_start('grasping')
        try:
            assert len(str(client.directory/'worker.sock').encode())<104
            assert client.directory.is_relative_to(short)
            assert client.directory.stat().st_mode & 0o077==0
            status=client.status();assert status['loads']==0
            other=module.connect_or_start('grasping')
            assert other.status()['pid']==status['pid']
            other.close_client()
        finally:
            client.stop();client.close_client()


def test_explicit_overlong_path_fails_without_creating_tree(tmp_path):
    directory=tmp_path/('long'*40)
    with pytest.raises(ValueError,match='socket path too long'):
        module.connect_or_start('grasping',directory=directory)
    assert not directory.exists()


def test_worker_directory_symlink_is_rejected(tmp_path):
    target=tmp_path/'target';target.mkdir();link=tmp_path/'link';link.symlink_to(target)
    with pytest.raises(PermissionError):module.connect_or_start('grasping',directory=link)
