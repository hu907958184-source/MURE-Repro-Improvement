"""Run both routes three times for the two selected groups, sequentially."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def main():
    schedule = []
    for repeat in (1, 2, 3):
        for boundary in (0, 2):
            order = ('full', 'cache') if (repeat + boundary // 2) % 2 else ('cache', 'full')
            for route in order:
                schedule.append({'boundary': boundary, 'route': route, 'repeat': repeat})
    status_path = ROOT / 'status.json'
    state = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {
        'created_utc': timestamp(), 'total': 12, 'completed': {}, 'failed': []}
    (ROOT / 'logs').mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
               TF_CPP_MIN_LOG_LEVEL='2', CUDA_VISIBLE_DEVICES='-1',
               TF_NUM_INTRAOP_THREADS='4', TF_NUM_INTEROP_THREADS='2',
               OMP_NUM_THREADS='4', TF_ENABLE_ONEDNN_OPTS='0')
    for task in schedule:
        b, route, rep = task['boundary'], task['route'], task['repeat']
        key = 'boundary%d_%s_repeat%d' % (b, route, rep)
        out = ROOT / 'results' / ('boundary_%d' % b) / ('repeat_%d' % rep)
        result = out / (route + '.json')
        if key in state['completed'] and result.exists() and (out / (route + '_labels.npz')).exists():
            continue
        path = ROOT / 'logs' / (key + '.log')
        print('START %d/12 %s' % (len(state['completed']) + 1, key), flush=True)
        t0 = time.perf_counter()
        with path.open('w', encoding='utf-8', errors='replace') as fp:
            proc = subprocess.run([sys.executable, str(ROOT / 'run_group.py'), '--boundary', str(b),
                                   '--route', route, '--repeat', str(rep)],
                                  env=env, stdout=fp, stderr=subprocess.STDOUT)
        wall = time.perf_counter() - t0
        if proc.returncode or not result.exists():
            failure = {'task': task, 'exit_code': proc.returncode, 'log': str(path),
                       'wall_seconds': wall, 'finished_utc': timestamp()}
            state['failed'].append(failure)
            state['status'] = 'failed'
            save(status_path, state)
            print('FAILED ' + json.dumps(failure), flush=True)
            print('\n'.join(path.read_text(encoding='utf-8', errors='replace').splitlines()[-20:]), flush=True)
            sys.exit(1)
        d = json.loads(result.read_text(encoding='utf-8'))
        state['completed'][key] = {'task': task, 'group_seconds': d['group_total_seconds'],
                                   'wall_seconds': wall, 'finished_utc': timestamp()}
        state['status'] = 'running' if len(state['completed']) < 12 else 'completed'
        save(status_path, state)
        print('DONE %d/12 %s group=%.2fs wall=%.2fs' %
              (len(state['completed']), key, d['group_total_seconds'], wall), flush=True)
    state['status'] = 'completed'
    state['finished_utc'] = timestamp()
    save(status_path, state)
    print('FINISHED 12/12', flush=True)


if __name__ == '__main__':
    main()
