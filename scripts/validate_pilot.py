"""Strict pilot provenance checks and failure accounting; never creates performance plots."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from specdecode_lab.policy import calibrate, choose, fingerprint


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_run(directory, expected):
    rows, parse_errors = [], []
    raw = directory / 'runs.jsonl'
    if raw.exists():
        try:
            lines = raw.read_text(encoding='utf-8').splitlines()
        except (OSError, ValueError) as error:
            lines = []
            parse_errors.append({'line': None, 'error': repr(error)})
        for line_number, line in enumerate(lines, 1):
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError('JSONL row is not an object')
                rows.append(value)
            except ValueError as error:
                parse_errors.append({'line': line_number, 'error': str(error)})
    failure_files = {}
    for name in ('failure.json', 'failure-status.json'):
        if (directory / name).exists():
            try:
                failure_files[name] = read(directory / name)
            except (OSError, ValueError) as error:
                failure_files[name] = {'parse_error': repr(error)}
    audit = {
        'run_directory': str(directory),
        'planned_requests': expected,
        'recorded_requests': len(rows),
        'recorded_failed_requests': sum(bool(row.get('error')) for row in rows),
        'unrecorded_planned_requests': max(0, expected - len(rows)),
        'parse_errors': parse_errors,
        'failure_files': failure_files,
        'completion_marker': (directory / 'completion.json').exists(),
        'scope': 'Failure accounting includes stopped/startup runs; no performance estimate for incomplete or incorrect runs.',
    }
    return rows, audit


def validate_rows(rows, prompts, methods, policy, config, data_hash):
    expected = {(source, repeat, method) for source in prompts for repeat in (0, 1) for method in methods}
    index = {(row['source_id'], row['repeat'], row['method']): row for row in rows}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError('Duplicate, missing, or unexpected source/repeat/method membership')
    outputs = {}
    for (source, repeat, method), row in index.items():
        prompt = prompts[source]
        if row['input_tokens'] != prompt['input_tokens'] or row['max_new_tokens'] != 32 or row.get('min_new_tokens') != 0:
            raise ValueError('Input/output budget differs from frozen manifest/protocol')
        if row.get('raw_logits_all_finite') is not True or row.get('binary_attention_mask_valid') is not True:
            raise ValueError('Numerical or mask guard did not pass')
        if row['config_hash'] != fingerprint(config) or row['data_hash'] != data_hash:
            raise ValueError('Raw row config/data fingerprint mismatch')
        if row['error'] or not math.isfinite(row['seconds']) or row['seconds'] <= 0:
            raise ValueError('Failed or invalid latency row')
        if type(row['output_tokens']) is not int or not 0 < row['output_tokens'] <= 32 or row['output_tokens'] != len(row['output_ids']):
            raise ValueError('Invalid generated token count')
        if any(type(token) is not int or not 0 <= token < 50304 for token in row['output_ids']):
            raise ValueError('Invalid output token IDs')
        if source in outputs and row['output_ids'] != outputs[source]:
            raise ValueError('Cross-method or cross-repeat output mismatch')
        outputs[source] = row['output_ids']
        selected, uncertain = choose(method, prompt['input_tokens'], policy, config, data_hash)
        if row['selected'] != selected or row['uncertain'] != uncertain:
            raise ValueError('Observed route does not match frozen policy')


def load_verified_pilot(calibration, observation, output):
    cal_rows, cal_audit = audit_run(calibration, 16)
    obs_rows, obs_audit = audit_run(observation, 80)
    audit = {'calibration': cal_audit, 'observation': obs_audit, 'status': 'validation pending'}
    audit_path = output / 'run-audit.json'
    audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
    try:
        for stage in (cal_audit, obs_audit):
            if stage['parse_errors'] or stage['failure_files'] or not stage['completion_marker'] or stage['recorded_requests'] != stage['planned_requests']:
                raise ValueError('Incomplete/failed run: only failure audit is valid, no performance plots')
        manifest_path = ROOT / 'data/manifest.json'
        manifest = read(manifest_path)
        data_hash = file_hash(manifest_path)
        if len(manifest) != 12 or len({row['id'] for row in manifest}) != 12:
            raise ValueError('Manifest must have twelve distinct source IDs')
        if any(row['input_tokens'] not in (32, 96) or len(row['input_ids']) != row['input_tokens'] for row in manifest):
            raise ValueError('Invalid frozen prompt lengths')
        cal_prompts = {row['id']: row for row in manifest if row['role'] == 'calibration'}
        obs_prompts = {row['id']: row for row in manifest if row['role'] == 'observation'}
        if len(cal_prompts) != 4 or len(obs_prompts) != 8 or set(cal_prompts) & set(obs_prompts):
            raise ValueError('Manifest split mismatch')
        policy = read(calibration / 'policy.json')
        config = read(calibration / 'config.json')
        meta = read(observation / 'metadata.json')
        cal_meta = read(calibration / 'metadata.json')
        if policy['data_hash'] != data_hash or policy['config_hash'] != fingerprint(config):
            raise ValueError('Current manifest/config differs from frozen calibration policy')
        for metadata in (meta, cal_meta):
            if metadata['data_hash'] != data_hash or fingerprint(metadata['config']) != fingerprint(config):
                raise ValueError('Run metadata differs from calibration configuration')
        if read(observation / 'config.json') != config:
            raise ValueError('Observation configuration file mismatch')
        validate_rows(cal_rows, cal_prompts, ('AR', 'FIXED_K4'), policy, config, data_hash)
        validate_rows(obs_rows, obs_prompts, ('AR', 'FIXED_K4', 'HF_DYNAMIC', 'GLOBAL', 'BUCKET'), policy, config, data_hash)
        def nonnegative(value):
            return type(value) in (int, float) and math.isfinite(value) and value >= 0
        cost = policy['cost']
        fits = policy['fit_seconds']
        serialization = read(calibration / 'serialization.json')['seconds']
        if set(fits) != {'GLOBAL', 'BUCKET'} or not all(nonnegative(value) for value in fits.values()):
            raise ValueError('Invalid per-policy fitting costs')
        for field in ('acquisition_seconds', 'warmup_seconds', 'total_fit_seconds', 'inclusive_seconds_before_serialization'):
            if not nonnegative(cost[field]):
                raise ValueError('Invalid calibration cost')
        if not nonnegative(serialization):
            raise ValueError('Invalid serialization cost')
        if cost['total_fit_seconds'] + 1e-12 < sum(fits.values()):
            raise ValueError('Total fit time smaller than its measured components')
        if not math.isclose(cost['inclusive_seconds_before_serialization'], cost['acquisition_seconds'] + cost['total_fit_seconds'] + cost['warmup_seconds'], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Calibration inclusive cost decomposition mismatch')
        for metadata, raw_rows, mode in ((cal_meta, cal_rows, 'calibrate'), (meta, obs_rows, 'run')):
            if metadata['row_count'] != len(raw_rows) or metadata['mode'] != mode:
                raise ValueError('Metadata run mode/count mismatch')
            for field in ('acquisition_seconds', 'warmup_seconds', 'model_load_seconds'):
                if not nonnegative(metadata[field]):
                    raise ValueError('Invalid metadata timing')
            if metadata['acquisition_seconds'] + 1e-9 < sum(row['seconds'] for row in raw_rows):
                raise ValueError('Acquisition wall time smaller than included timed requests')
        if cost['acquisition_seconds'] != cal_meta['acquisition_seconds'] or cost['warmup_seconds'] != cal_meta['warmup_seconds']:
            raise ValueError('Policy costs disagree with calibration metadata')
        run_ids = [f"{row['source_id']}:{row['repeat']}:{row['method']}" for row in cal_rows]
        if policy['calibration_run_ids'] != run_ids:
            raise ValueError('Policy calibration run IDs do not match raw evidence')
        refit = calibrate(cal_rows, config, data_hash)
        if refit['GLOBAL'] != policy['GLOBAL'] or refit['BUCKET'] != policy['BUCKET']:
            raise ValueError('Policy decisions/costs cannot be reconstructed from calibration raw rows')
        audit['status'] = 'all provenance, membership, correctness and policy reconstruction checks passed'
        audit['manifest_sha256'] = data_hash
        return obs_rows, policy, meta, manifest
    except Exception as error:
        audit['status'] = 'invalid or incomplete evidence; performance analysis prohibited'
        audit['validation_error'] = repr(error)
        raise
    finally:
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
