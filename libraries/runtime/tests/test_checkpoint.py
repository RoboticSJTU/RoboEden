"""CPU-only checkpoint storage, failure, ownership and private-IPC regressions."""

import copy
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from roboeden_runtime._io import atomic_json
from roboeden_runtime.bridge import ObservationBridgeHost
from roboeden_runtime.hosting.checkpoint import (
    Checkpoints, CheckpointHost, compare_state, request_checkpoint, tree_manifest,
)
from roboeden_runtime.hosting.session import exclusive
from roboeden_simulator_bridge._gripper_hold import GripperHold


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        hold = GripperHold(240)
        self.current = dict(step_index=3, qpos=[.2, .3], done=False, gripper_hold=hold.state())
        self.backend = SimpleNamespace(_step_index=3, _observation='fresh',
            _gripper_hold=hold,
            _scene=SimpleNamespace(physx_system=SimpleNamespace(pack=lambda: b'native')),
            _capture=Mock(return_value='recaptured'))
        self.backend.get_observation = lambda: self.backend._observation
        self.session = SimpleNamespace(_observation='initial')
        self.session.get_observation = lambda: self.session._observation
        self.host = ObservationBridgeHost(self.session, self.root / 'bridge.sock',
            token='test', camera_names=[], project_observation=lambda obs, cameras: dict(value=obs))
        self.addCleanup(self.host.close)
        self.host.applied_steps = 3
        self.manager = Checkpoints(self.backend, self.session, self.host, self.root,
                                   binding={'scene': 'fixed', 'engine': 'fixed'})
        self.manager._topology = Mock(return_value={'entities': ['robot']})
        self.manager.state = lambda: copy.deepcopy(self.current)
        self.manager._apply = Mock(side_effect=self.apply)

    def apply(self, state, packed):
        self.assertEqual(packed, b'native')
        self.current = copy.deepcopy(state)
        self.backend._step_index = state['step_index']

    def rewrite_metadata(self, **changes):
        path = self.root / 'checkpoints/parent'
        data = json.loads((path / 'checkpoint.json').read_text())
        data.update(changes)
        atomic_json(path / 'checkpoint.json', data)
        manifest = tree_manifest(path)
        manifest.pop('manifest.json')
        atomic_json(path / 'manifest.json', manifest)

    def test_names_and_overwrite(self):
        for name in ('../escape', '', '/tmp/a', 'a.b', 'a' * 65, None):
            for method in (self.manager.save, self.manager.restore):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    method(name)
        self.manager.save('parent')
        before = tree_manifest(self.root / 'checkpoints/parent')
        with self.assertRaises(FileExistsError):
            self.manager.save('parent')
        self.assertEqual(before, tree_manifest(self.root / 'checkpoints/parent'))

    def test_controller_lock_excludes_save_and_restore(self):
        with exclusive(self.root / 'control/.controller.lock', 'busy'):
            for method in (self.manager.save, self.manager.restore):
                with self.assertRaisesRegex(RuntimeError, 'disconnected_controller'):
                    method('parent')
        self.assertEqual(self.manager.list(), [])

    def test_failed_save_does_not_publish_partial_checkpoint(self):
        self.backend._scene.physx_system.pack = Mock(side_effect=OSError('failed'))
        with self.assertRaises(OSError):
            self.manager.save('parent')
        self.assertEqual(list(self.manager.directory.iterdir()), [])

    def test_corruption_rejected_before_mutation(self):
        self.manager.save('parent')
        (self.root / 'checkpoints/parent/physics.bin').write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            self.manager.restore('parent')
        self.manager._apply.assert_not_called()
        self.assertIsNone(self.host.recovery_error)

    def test_binding_and_topology_and_schema_checks(self):
        self.manager.save('parent')
        for change, error in (({'binding': {}}, 'resource_or_engine'),
                              ({'topology': {}}, 'topology'),
                              ({'schema_version': 1}, 'schema'),
                              ({'state': {}}, 'state_schema')):
            original = (self.root / 'checkpoints/parent/checkpoint.json').read_bytes()
            self.rewrite_metadata(**change)
            with self.assertRaisesRegex(ValueError, error):
                self.manager.restore('parent')
            (self.root / 'checkpoints/parent/checkpoint.json').write_bytes(original)
        self.manager._apply.assert_not_called()

    def test_invalid_gripper_window_rejected_before_mutation(self):
        self.manager.save('parent')
        state = copy.deepcopy(self.current)
        state['gripper_hold']['count'] = 1
        self.rewrite_metadata(state=state)
        with self.assertRaisesRegex(ValueError, 'gripper_hold_state_invalid'):
            self.manager.restore('parent')
        self.manager._apply.assert_not_called()

    def test_restore_rebinds_memory_and_invalidates_plans(self):
        memory = self.root / 'control/memory'
        atomic_json(memory / 'scene_memory.json', dict(schema_version=2, held='estimate',
            last_step=3, last_id='old', valid=True, planned_eef=[1], planned_joints=[2]))
        (memory / 'held.npz').write_bytes(b'held geometry')
        parent = self.manager.save('parent')
        self.current['qpos'] = [.7, .9]
        self.current['step_index'] = 8
        (memory / 'held.npz').write_bytes(b'changed')
        result = self.manager.restore('parent')
        self.assertEqual(self.current['qpos'], [.2, .3])
        self.backend._capture.assert_called_once()
        self.assertEqual(self.session._observation, 'recaptured')
        self.assertEqual((memory / 'held.npz').read_bytes(), b'held geometry')
        value = json.loads((memory / 'scene_memory.json').read_text())
        self.assertEqual(value['held'], 'estimate')
        self.assertEqual(value['last_id'], result['observation_id'])
        self.assertFalse(value['valid'])
        self.assertIsNone(value['planned_joints'])
        self.assertNotEqual(parent['observation_id'], result['observation_id'])
        rejection = self.host.handle(dict(token='test', operation='execute_trajectory',
            expected_observation_id=parent['observation_id'], positions=[[0]]))
        self.assertEqual(rejection['error'], 'stale_observation_action_not_executed')
        second = self.manager.restore('parent')
        self.assertNotEqual(second['observation_id'], result['observation_id'])

    def test_restore_empty_memory_removes_future_memory(self):
        self.manager.save('parent')
        atomic_json(self.root / 'control/memory/scene_memory.json', {})
        self.manager.restore('parent')
        self.assertFalse((self.root / 'control/memory').exists())

    def test_failure_blocks_observation_and_actions_until_recovery(self):
        self.manager.save('parent')
        self.backend._capture.side_effect = RuntimeError('render failed')
        with self.assertRaisesRegex(RuntimeError, 'render failed'):
            self.manager.restore('parent')
        for request in [dict(operation='get_observation'),
                        dict(operation='execute_trajectory', positions=[[0]],
                             expected_observation_id='any')]:
            self.assertEqual(self.host.handle(dict(token='test', **request))['error'],
                             'checkpoint_restore_failed')
        with self.assertRaisesRegex(RuntimeError, 'restore_required'):
            self.manager.save('bad')
        self.backend._capture.side_effect = None
        self.manager.restore('parent')
        self.assertTrue(self.host.handle(dict(token='test', operation='get_observation'))['ok'])

    def test_readback_mismatch_fails_closed(self):
        self.manager.save('parent')
        self.current['qpos'] = [.9, .8]
        self.manager._apply.side_effect = None
        with self.assertRaisesRegex(ValueError, 'readback_mismatch'):
            self.manager.restore('parent')
        self.assertIsNotNone(self.host.recovery_error)

    def test_native_unpack_failure_fails_closed(self):
        self.manager.save('parent')
        self.manager._apply.side_effect = RuntimeError('native failure')
        with self.assertRaisesRegex(RuntimeError, 'native failure'):
            self.manager.restore('parent')
        self.assertIsNotNone(self.host.recovery_error)

    def test_memory_write_failure_fails_closed(self):
        atomic_json(self.root / 'control/memory/scene_memory.json', dict(schema_version=2))
        self.manager.save('parent')
        with patch('roboeden_runtime.hosting.checkpoint.atomic_json', side_effect=OSError('disk')):
            with self.assertRaises(OSError):
                self.manager.restore('parent')
        self.assertIsNotNone(self.host.recovery_error)

    def test_product_bridge_rejects_development_operations(self):
        for operation in ('save', 'restore', 'list', 'checkpoint', 'reset'):
            result = self.host.handle(dict(token='test', operation=operation, name='parent'))
            self.assertEqual(result['error'], 'unsupported_operation_or_fields')

    def test_external_constraints_rejected(self):
        class Constraint:
            pass
        self.backend._scene.entities = [SimpleNamespace(name='held', components=[Constraint()])]
        fake = SimpleNamespace(physx=SimpleNamespace(PhysxJointComponent=Constraint))
        with patch.dict('sys.modules', sapien=fake):
            with self.assertRaisesRegex(RuntimeError, 'external_constraints_not_supported'):
                Checkpoints._topology(self.manager)

    def test_symlinks_rejected(self):
        memory = self.root / 'control/memory'
        memory.mkdir(parents=True)
        (memory / 'link').symlink_to(self.root / 'outside')
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.manager.save('parent')
        self.assertFalse((self.manager.directory / 'parent').exists())

    def test_import_uses_same_validation_and_has_local_name(self):
        self.manager.save('parent')
        result = self.manager.import_snapshot(self.manager.directory / 'parent')
        self.assertEqual(result['checkpoint'], 'resumed')
        self.assertIn('resumed', [v['checkpoint'] for v in self.manager.list()])

    def test_private_socket_roundtrip(self):
        server = CheckpointHost(self.manager, self.root / 'private.sock')
        self.addCleanup(server.close)
        def call(operation, name=None):
            thread = threading.Thread(target=lambda: [server.poll() for _ in range(30)])
            thread.start()
            with patch('roboeden_runtime.hosting.checkpoint.read_session',
                       return_value=dict(checkpoint_socket=str(server.path))):
                result = request_checkpoint(self.root / 'session.json', operation, name)
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            return result
        self.assertEqual(call('save', 'parent')['checkpoint'], 'parent')
        self.assertEqual(call('list')[0]['checkpoint'], 'parent')
        self.assertEqual(call('restore', 'parent')['checkpoint'], 'parent')
        with self.assertRaises(ValueError):
            server.handle(dict(operation='restore', name='parent', extra=True))

    def test_comparison_does_not_silently_truncate_lists(self):
        with self.assertRaisesRegex(ValueError, 'shape'):
            compare_state([{'q': .2}], [{'q': .2}, {'q': .3}])


if __name__ == '__main__':
    unittest.main()
