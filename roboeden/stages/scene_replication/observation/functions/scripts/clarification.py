"""Track a no-motion question independently of camera commands; never interpret prose."""
import argparse
import json
import time
from pathlib import Path

from roboeden_runtime._io import atomic_json
from roboeden_runtime.dialogue import read_after


def pending(control):
    ledger = control / 'clarifications.json'
    if ledger.exists():
        rows = json.loads(ledger.read_text())
        if rows and rows[-1]['status'] == 'pending':
            return rows[-1]
    return None


def remaining_wait(control, idle_timeout):
    """A live reader is activity; an abandoned pending question still times out."""
    heartbeat = control / 'clarification_read'
    if pending(control) and heartbeat.exists():
        return max(0., min(idle_timeout, idle_timeout - (time.time() - heartbeat.stat().st_mtime)))
    return 0.


def exchange(work, operation, text='', timeout=0):
    control = Path(work) / 'capture_control'
    channel = json.loads((control / 'dialogue.json').read_text())
    dialogue = Path(channel['path'])

    def verify_instance():
        if 'host_instance' in channel:
            ready = json.loads(Path(channel['ready']).read_text())
            if ready.get('state') != 'ready' or ready.get('host_instance') != channel['host_instance']:
                raise ValueError('Host changed or closed; do not use a different world to answer this question')

    verify_instance()
    ledger = control / 'clarifications.json'
    rows = json.loads(ledger.read_text()) if ledger.exists() else []
    question = rows[-1] if rows and rows[-1]['status'] == 'pending' else None
    text = text.strip()
    if operation == 'ask':
        if question or not text:
            raise ValueError('Supply a question; resolve the outstanding question before asking again')
        message = f'\n\nRecording side: {text} This is a question only; please keep the parts stationary.\n'
        dialogue.parent.mkdir(parents=True, exist_ok=True)
        with dialogue.open('ab', buffering=0) as stream:
            question = dict(status='pending', question=text, message=message, cursor=stream.tell())
            rows.append(question)
            # Persist the intent first: reconnect by reading, never resend after a lost acknowledgment.
            atomic_json(ledger, rows)
            stream.write(message.encode())
        return question
    if not question:
        raise ValueError('No outstanding clarification')
    if operation == 'withdraw':
        if not text:
            raise ValueError('Cite new public evidence or an explicit operator decision superseding this question')
        question.update(status='withdrawn', withdrawal_reason=text)
    else:
        update = read_after(dialogue, question['cursor'])
        _, posted, replies = update['text'].partition(question['message'])
        if not posted:
            raise ValueError('Question not found in dialogue; inspect both sides, do not resend automatically')
        if operation == 'read':
            (control / 'clarification_read').touch()
            if not replies and timeout:
                replies = read_after(dialogue, update['cursor'], timeout)['text']
            verify_instance()
            return dict(status='pending', question=question['question'], subsequent_dialogue=replies)
        if operation != 'resolve' or not text or text not in replies:
            raise ValueError('Quote the actual subsequent reply; silence or an earlier message is not an answer')
        question.update(status='answered', source_message=text)
    atomic_json(ledger, rows)
    return question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='working_directory from capture_status')
    commands = parser.add_subparsers(dest='operation', required=True)
    for name in ('ask', 'resolve', 'withdraw'):
        commands.add_parser(name).add_argument('text')
    commands.add_parser('read').add_argument('--timeout', type=float, default=0)
    args = parser.parse_args()
    print(json.dumps(exchange(args.work, args.operation, getattr(args, 'text', ''),
                              getattr(args, 'timeout', 0)), ensure_ascii=False))


if __name__ == '__main__':
    main()
