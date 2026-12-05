import json
import os
import threading
import time

import pytest
from roboeden_capture.clarification import exchange, pending, remaining_wait
from roboeden_runtime.dialogue import read_after


def test_dialogue_wakes_on_first_message(tmp_path):
    path = tmp_path / 'dialogue.md'
    writer = threading.Timer(.2, path.write_text, args=('A reply: 90°',))
    writer.start()
    try:
        receipt = read_after(path, timeout=10)
        assert receipt == {'text': 'A reply: 90°', 'cursor': len(path.read_bytes())}
        assert read_after(path, receipt['cursor'])['text'] == ''
    finally:
        writer.join()


def test_pending_survives_silence_and_only_a_new_reply_resolves_it(tmp_path):
    control = tmp_path / 'capture_control'
    control.mkdir()
    dialogue = tmp_path / 'public' / 'dialogue.md'
    dialogue.parent.mkdir()
    dialogue.write_text('Demonstration side: old reply, different scene.\n')
    (control / 'dialogue.json').write_text(json.dumps(dict(path=str(dialogue))))
    ask = 'Do both visible parts move independently?'
    exchange(tmp_path, 'ask', ask)
    with pytest.raises(ValueError, match='outstanding'):
        exchange(tmp_path, 'ask', ask)
    assert exchange(tmp_path, 'read')['subsequent_dialogue'] == ''
    assert 0 < remaining_wait(control, 60) <= 60
    os.utime(control / 'clarification_read', (time.time() - 90,) * 2)
    assert not remaining_wait(control, 60)
    for invalid in ('', ask, 'old reply', 'No answer yet'):
        with pytest.raises(ValueError, match='actual subsequent reply'):
            exchange(tmp_path, 'resolve', invalid)
    assert pending(control)['question'] == ask
    reply = 'Yes, one slides; the other rotates.'
    with dialogue.open('a') as f:
        f.write('Demonstration side: ' + reply + '\n')
    assert reply in exchange(tmp_path, 'read')['subsequent_dialogue']
    assert exchange(tmp_path, 'resolve', reply)['status'] == 'answered'
    assert pending(control) is None
    exchange(tmp_path, 'ask', 'How far can the tray travel?')
    with pytest.raises(ValueError):
        exchange(tmp_path, 'resolve', reply)
    assert exchange(tmp_path, 'withdraw', 'Operator requested static delivery only.')['status'] == 'withdrawn'
    assert pending(control) is None


def test_replacement_world_cannot_answer_an_old_question(tmp_path):
    control = tmp_path / 'capture_control'
    control.mkdir()
    ready = tmp_path / 'bridge_ready.json'
    dialogue = tmp_path / 'dialogue.md'
    channel = dict(path=str(dialogue), ready=str(ready), host_instance='first')
    (control / 'dialogue.json').write_text(json.dumps(channel))
    ready.write_text(json.dumps(dict(state='ready', host_instance='first')))
    exchange(tmp_path, 'ask', 'Which way does this door open?')
    ready.write_text(json.dumps(dict(state='ready', host_instance='replacement')))
    with dialogue.open('a') as stream:
        stream.write('Demonstration side: The scene restarted.')
    with pytest.raises(ValueError, match='different world'):
        exchange(tmp_path, 'resolve', 'The scene restarted.')
    assert pending(control)
