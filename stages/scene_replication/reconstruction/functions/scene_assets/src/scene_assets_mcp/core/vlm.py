"""Structured visual decisions through the user's existing Codex configuration."""
import json
from pathlib import Path
import subprocess


def decide(prompt, images, schema, output):
    """Call gpt-6-astra/high with images and strict JSON schema; persist receipt.

    Reuses local Codex login/provider configuration. No API key is copied. The
    model is asked for a visual decision only, with no filesystem/tool actions.
    Output must be an absent directory; subprocess and JSON errors propagate.
    """
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    (output/'prompt.txt').write_text(prompt+'\n')
    cmd=['codex','exec','--ephemeral','--skip-git-repo-check','-s','read-only',
         '-m','gpt-6-astra','-c','model_reasoning_effort="high"',
         '--output-schema',str(output/'schema.json'),'-o',str(output/'decision.json'),
         '--json','-C',str(output)]
    for path in images:cmd.extend(['-i',str(Path(path).resolve(strict=True))])
    cmd.extend(['--','-'])
    with (output/'events.jsonl').open('w') as stdout,(output/'stderr.log').open('w') as stderr:
        result=subprocess.run(cmd,input='Do not use tools, read files, or execute commands. Analyze only the attached images and prompt. '+prompt,
                              text=True,stdout=stdout,stderr=stderr,timeout=600)
    receipt={'model_requested':'gpt-6-astra','reasoning_effort':'high','provider':'existing Codex configuration',
             'returncode':result.returncode,'images':[str(Path(p).resolve()) for p in images]}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    result.check_returncode()
    decision=json.loads((output/'decision.json').read_text())
    import jsonschema
    jsonschema.validate(decision,schema)
    return decision
