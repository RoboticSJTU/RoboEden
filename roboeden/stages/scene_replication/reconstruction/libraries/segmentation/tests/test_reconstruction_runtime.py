"""Reconstruction-owned persistent inference acceptance."""
import os
from pathlib import Path
import subprocess
import sys
import json
import tempfile
import numpy as np
import pytest
from roboeden_segmentation.runtime import connect_or_start, RemoteError
ROOT = Path(__file__).resolve().parents[7]


@pytest.mark.skipif(os.environ.get('ROBOEDEN_TEST_SAM3')!='1',reason='real CUDA integration')
def test_real_persistent_sam_across_clients_and_processes():
    with tempfile.TemporaryDirectory(prefix='reconstruction-worker-') as directory:
        try:
            from PIL import Image
            options={'config_path':str(ROOT/'roboeden/stages/scene_replication/reconstruction/libraries/config.toml')}
            client=connect_or_start(options=options, directory=directory)
            rgb=np.array(Image.open(ROOT/'roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests/fixtures/blue_cube.png').convert('RGB').resize((384,256)))
            h=client.call('prepare_image',rgb,observation_id='regression',camera_id='fixture')
            a=client.call('segment_prepared',h,'blue cube')
            client.call('segment_prepared',h,'blue cube',box_xyxy=(.39,.41,.47,.53))
            b=client.call('segment_prepared',h,'blue cube')
            np.testing.assert_array_equal(a.masks,b.masks)
            fresh=client.call('segment_instances',rgb,'blue cube')
            np.testing.assert_array_equal(a.masks,fresh.masks)
            assert a.masks.any()
            assert client.call('release_image',h)
            with pytest.raises(RemoteError,match='expired'):client.call('segment_prepared',h,'blue cube')
            status=client.status();client.close_client()
            other=connect_or_start(options=options, directory=directory)
            assert other.status()['pid']==status['pid'] and other.status()['loads']==1
            program='from roboeden_segmentation.runtime import connect_or_start; import json; print(json.dumps(connect_or_start(options='+repr(options)+', directory='+repr(directory)+').status()))'
            child=json.loads(subprocess.check_output([sys.executable,'-c',program],text=True))
            assert child['pid']==status['pid']
            other.close_client()
        finally:
            client = connect_or_start(options=options, directory=directory)
            client.stop()
            client.close_client()
