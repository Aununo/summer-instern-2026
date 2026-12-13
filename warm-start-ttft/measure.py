#!/usr/bin/env python3
"""Measure warm-start TTFT from a fresh TP8 service for the arXiv v1 workloads."""
import argparse
import itertools
from pathlib import Path
import re
import json
import time
import urllib.request


MODEL = "qwen3-32b"
BASE = "http://127.0.0.1:8200"


def generate(base: str, prompt: str, max_tokens: int = 8) -> tuple[str, float, int | None, int]:
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token = None
    output = []
    prompt_tokens = None
    cached_tokens = 0
    finish_reasons = []
    event_tail = []
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            event_tail.append(chunk)
            event_tail = event_tail[-4:]
            if chunk.get("usage"):
                prompt_tokens = chunk["usage"].get("prompt_tokens")
                details = chunk['usage'].get('prompt_tokens_details') or {}
                cached_tokens = details.get('cached_tokens', 0)
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason") is not None:
                    finish_reasons.append(choice["finish_reason"])
                content = choice.get("delta", {}).get("content") or ""
                if content and first_token is None:
                    first_token = time.perf_counter()
                output.append(content)
    if first_token is None:
        raise RuntimeError(
            f"{base}: no streamed token; finish_reasons={finish_reasons!r}; "
            f"event_tail={event_tail!r}"
        )
    return "".join(output), (first_token - started) * 1000, prompt_tokens, cached_tokens


def api(endpoint, body, timeout=150):
    req = urllib.request.Request(BASE + endpoint, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        return json.load(reply)


def workers(method, *args):
    rows = api('/collective_rpc', dict(method=method, args=args, timeout=140))['results']
    assert len(rows) == 8 and {r['rank'] for r in rows} == set(range(8))
    return sorted(rows, key=lambda r: r['rank'])


def copy_stats(trace, policy, blocks):
    bulk = policy == 'bulk_async'
    aiv = policy == 'layerwise_aiv'
    n = 8 if bulk else 512
    fragments = 2 * blocks * (64 if bulk else 1)
    total = blocks * 16 * 1024**2
    lines = [line for line in trace.splitlines()
             if 'kind=H2D' in line and ('MOONCAKE_LOCAL_COPY backend=' in line or
                                         'MOONCAKE_HYBRID_COPY backend=' in line)]
    assert len(lines) == n, (policy, len(lines), n)
    marker = 'backend=aiv_h2d_load_store' if aiv else 'backend=sdma_async'
    bfield, sfield = ('aiv_bytes', 'aiv_slices') if aiv else ('bytes', 'slices')
    for line in lines:
        assert marker in line, (policy, line)
        assert re.search(rf'\b{bfield}={total // n}\b', line), line
        assert re.search(rf'\b{sfield}={fragments}\b', line), line
        if aiv:
            assert 'aiv_launches=1 ' in line and 'sdma_slices=0 ' in line, line
    waits = re.findall(r'AIV_LAYERWISE_PREFETCH_WAIT .*?layer=(\d+) wait_us=(\d+) finished=(\d+)', trace)
    expected = 0 if bulk else 512
    assert len(waits) == trace.count('AIV_LAYERWISE_SEGMENTS') == expected
    assert all(finished == '1' for _, _, finished in waits)
    for error in ('Failed to get key', 'Failed to put', 'Remote connection failed', 'Traceback (most recent'):
        assert error not in trace, error
    return dict(copy_backend=marker.split('=')[1], copy_calls=n, slices_per_call=fragments,
                h2d_bytes=total, completed_layer_waits=len(waits))


def quiet_trace(trace):
    for marker in ('AIV_LAYERWISE_SEGMENTS', 'AIV_LAYERWISE_PREFETCH_WAIT', 'MOONCAKE_LOCAL_COPY',
                   'MOONCAKE_HYBRID_COPY', 'MOONCAKE_COPY_GEOMETRY', 'MOONCAKE_FLOW_TRACE',
                   'Local copy time:', 'Failed to get key', 'Failed to put', 'Remote connection failed',
                   'Traceback (most recent'):
        assert marker not in trace, marker
    return dict(copy_backend=None, copy_calls=None, slices_per_call=None, h2d_bytes=None,
                completed_layer_waits=None)


def prompts(workload):
    head = '本次KV缓存测试标识：arXiv:2612.05370v1。\n'
    end = '\n只回答：收到。'

    def tokenize(prompt):
        return api('/tokenize', dict(model=MODEL, messages=[dict(role='user', content=prompt)],
                   chat_template_kwargs=dict(enable_thinking=False)))['tokens']

    def exact(prefix, word, length):
        count = max(1, length - len(tokenize(prefix + end)))
        for _ in range(8):
            prompt = prefix + word * count + end
            ids = tokenize(prompt)
            if len(ids) == length:
                return prompt, ids
            count += length - len(ids)
            assert count >= 0
        raise ValueError(f'Could not construct a {length}-token prompt')

    length = 3840 if workload == 'full-3840' else 6912
    seed, seed_ids = exact(head, ' context', length)
    cases = {length: seed}
    if workload == 'long-and-suffix':
        count = 3840
        for _ in range(8):
            prefix = head + ' context' * count
            probe = tokenize(prefix + ' detail' * 8 + end)
            match = next(i for i, (left, right) in enumerate(zip(seed_ids, probe)) if left != right)
            if match == 3840:
                break
            count += 3840 - match
        else:
            raise ValueError('Could not place the suffix at token 3840')
        suffix, ids = exact(prefix, ' detail', 3968)
        assert ids[:3840] == seed_ids[:3840] and ids[3840] != seed_ids[3840]
        cases[3968] = suffix
    return cases


def set_backend(mode):
    rows = workers('set_repair_mode', mode, True, 48, 0, 2097152, 8192)
    assert all(row['mode'] == mode and row['fused_c8'] and row['verified_block_dim'] == 48
               and row['launch_cap_bytes'] == 2097152 and row['copy_slice_bytes'] == 0 for row in rows)


def measure(workload, directory):
    log = directory / 'qwen3-consumer.log'
    if not log.is_file():
        raise FileNotFoundError(log)
    cross_layer = workload == 'cross-layer'
    cases = prompts(workload)
    seed_length = next(iter(cases))
    seed_blocks = seed_length // 128
    policies = ('bulk_async', 'one_aiv') if cross_layer else ('bulk_async', 'layerwise_async', 'layerwise_aiv')

    with (directory / 'samples.jsonl').open('x') as samples:
        workers('enable_replay_counter')
        set_backend('async')
        references = {}
        for length, prompt in cases.items():
            # Run the suffix's cold reference before exporting the shared prefix.
            if length != seed_length:
                answer, _, tokens, hits = generate(BASE, prompt)
                assert tokens == length and hits == 0 and answer
                references[length] = answer
        workers('set_local_cache_export', True, False, True)
        answer, _, tokens, hits = generate(BASE, cases[seed_length])
        assert tokens == seed_length and hits == 0 and answer in ('收到。', '收到')
        references[seed_length] = answer
        for _ in range(40):
            seeded = workers('set_local_cache_export', False)
            if all(row['put_calls'] == 64 and row['put_bytes'] == seed_blocks * 2 * 1024**2 for row in seeded):
                break
            time.sleep(.25)
        else:
            raise RuntimeError(f'Incomplete layer-wise Store seed: {seeded}')
        pages = workers('prepare_bulk_prefix', seed_blocks)
        assert all(row['int8_bytes'] == seed_blocks * 2 * 1024**2 and row['bulk_keys'] == seed_blocks
                   and row['layer_keys'] == seed_blocks * 64 for row in pages)

        def sample(policy, phase, round_id, position, length):
            layout, mode = policy.split('_')
            set_backend(mode)
            validate = phase == 'byte_check'
            flags = workers('set_detailed_trace', validate)
            assert all(row['detailed_trace'] is validate and row['mooncake_trace'] is validate
                       and row['layer_trace'] is validate for row in flags)
            poisoned = workers('set_prefix_load', layout, validate)
            workers('get_repair_counters', True)
            start = log.stat().st_size
            answer, ttft, tokens, hits = generate(BASE, cases[length])
            expected_hits = 3840 if length == 3968 else length - 1
            assert answer == references[length] and tokens == length and hits == expected_hits
            counters = workers('get_repair_counters', False)
            assert all(row['calls'] >= 64 and row['tokens'] >= 64 * (tokens - hits)
                       and row['graph']['mode'] == 'PIECEWISE' and row['graph']['replays'] >= 64 for row in counters)
            if cross_layer:
                counts = workers('one_counts')
                assert all(row['launches'] == (1 if layout == 'one' else 0)
                           and row['gates'] == (64 if layout == 'one' else 0) for row in counts)
            blocks = (expected_hits + 127) // 128
            checked = sum(row['checked_bytes'] for row in workers('checked_prefix_bytes', blocks)) if validate else 0
            assert not validate or checked == blocks * 16 * 1024**2
            with log.open('rb') as stream:
                stream.seek(start)
                trace = stream.read().decode(errors='replace')
                log_bytes = stream.tell() - start
            if validate and layout != 'one':
                copy_stats(trace, policy, blocks)
            elif not validate:
                quiet_trace(trace)
            row = dict(phase=phase, round=round_id, position=position, policy=policy, ttft_ms=ttft,
                       traced=validate, log_bytes=log_bytes, prompt_tokens=tokens, cached_tokens=hits,
                       output=answer, checked_bytes=checked,
                       poisoned_bytes=sum(item['poisoned_bytes'] for item in poisoned))
            samples.write(json.dumps(row, ensure_ascii=False) + '\n')
            samples.flush()
            print(f'{phase} {length} tokens round={round_id} {policy} ttft_ms={ttft:.3f}', flush=True)

        for length in cases:
            for phase in ('byte_check', 'warmup'):
                for position, policy in enumerate(policies, 1):
                    sample(policy, phase, 0, position, length)
        orders = list(itertools.permutations(policies))
        schedule = (orders + orders[::-1]) * (12 // (2 * len(orders)))
        lengths = list(cases)
        for round_id, order in enumerate(schedule, 1):
            shift = (round_id - 1) % len(lengths)
            for length in lengths[shift:] + lengths[:shift]:
                for position, policy in enumerate(order, 1):
                    sample(policy, 'measured', round_id, position, length)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workload', choices=('full-3840', 'long-and-suffix', 'cross-layer'))
    parser.add_argument('results', type=Path, help='Output directory of inference/start_servers.sh')
    args = parser.parse_args()
    measure(args.workload, args.results)
