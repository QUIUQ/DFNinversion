from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from sampler import adapt_beta, propose


def check_output(output, config, resume):
    chain_file, old_config = output / "chain.npz", output / "config.json"
    if resume:
        if not chain_file.exists() or not old_config.exists():
            raise ValueError("Checkpoint or compatible configuration missing")
    elif chain_file.exists():
        raise FileExistsError(f"Run already exists: {output}")
    if old_config.exists() and json.loads(old_config.read_text()) != config:
        raise ValueError(f"Existing run has a different configuration: {output}")


def flatten_prediction(predictions, data):
    return np.concatenate([
        predictions[target].reshape(len(predictions[target]), -1)
        for target in data["forecast_days"]
    ], axis=1)


def diagnostics(history, burn):
    import arviz as az

    if len(history["phi"]) - burn < 4:
        return {}
    posterior = az.from_dict(posterior={
        "phi": history["phi"][burn:].T,
        "z": history["z"][burn:].transpose(1, 0, 2),
    })
    rhat = az.rhat(posterior, method="rank")
    bulk = az.ess(posterior, method="bulk")
    tail = az.ess(posterior, method="tail")

    def finite(value):
        return float(value) if np.isfinite(value) else None

    return {
        "phi": {"rhat": finite(rhat.phi.item()), "bulk_ess": finite(bulk.phi.item()),
                "tail_ess": finite(tail.phi.item())},
        "latent": {"rhat_max": finite(rhat.z.values.max()),
                   "bulk_ess_min": finite(bulk.z.values.min()),
                   "tail_ess_min": finite(tail.z.values.min())},
    }


def check_resume_config(saved_config, config, completed, extend_from=None):
    if saved_config == config:
        return False
    expected = dict(saved_config, steps=config['steps'])
    if 'forward_batch' in config:
        expected['forward_batch'] = config['forward_batch']
    if (extend_from is not None and completed == saved_config['steps'] == extend_from
            and config['steps'] > extend_from and expected == config):
        return True
    raise ValueError('Resume configuration differs; only an explicit completed-budget extension is allowed.')


def phase_deadline(output, config, resume, extend_from=None):
    extending = False
    if resume:
        with np.load(output / 'chain.npz', allow_pickle=False) as saved:
            extending = check_resume_config(json.loads(str(saved['config_json'])), config,
                                            len(saved['phi']), extend_from)
    elif extend_from is not None:
        raise ValueError('--extend-from requires --resume.')
    path = output / 'runtime.json'
    runtime = json.loads(path.read_text()) if path.exists() else None
    new_phase = extend_from is not None and (runtime or {}).get('target_steps') != config['steps']
    if new_phase and not extending:
        raise ValueError('A new extension budget requires a completed earlier checkpoint.')
    if runtime is None and resume:
        raise ValueError('Resume requires the existing runtime budget.')
    if runtime is None or new_phase:
        start = time.time()
        runtime = dict(start_unix=start, deadline_unix=start + 3600 * config['wall_budget_hours'],
                       start_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(),
                       target_steps=config['steps'], extension_from=extend_from,
                       previous_phase=runtime)
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(runtime, indent=2) + '\n')
        temporary.replace(path)
    return runtime['deadline_unix']


def metropolis(phi, candidate_phi, inverse_temperature, rng):
    log_ratio = inverse_temperature * (phi - candidate_phi)
    return np.isfinite(candidate_phi) & (np.log(rng.random(phi.shape)) < np.minimum(0., log_ratio))


def exchange(states, replica_ids, inverse_temperatures, rng, parity):
    temperatures, ladders = replica_ids.shape
    tried = np.zeros((temperatures - 1, ladders), dtype=bool)
    accepted = tried.copy()
    for lower in range(parity, temperatures - 1, 2):
        upper = lower + 1
        log_ratio = ((inverse_temperatures[lower] - inverse_temperatures[upper])
                     * (states['phi'][lower] - states['phi'][upper]))
        take = np.log(rng.random(ladders)) < np.minimum(0., log_ratio)
        tried[lower] = True
        accepted[lower] = take
        for values in (*states.values(), replica_ids):
            old = values[lower, take].copy()
            values[lower, take] = values[upper, take]
            values[upper, take] = old
    return tried, accepted


def equal_rejection_ladder(inverse_temperatures, rejection):
    barrier = np.concatenate([[0.], np.cumsum(np.maximum(rejection, 1e-3))])
    targets = np.linspace(0., barrier[-1], len(inverse_temperatures))
    ladder = np.exp(np.interp(targets, barrier, np.log(inverse_temperatures)))
    ladder[0], ladder[-1] = inverse_temperatures[0], inverse_temperatures[-1]
    return ladder


def track_round_trips(replica_ids, travel_stage, round_trips):
    ladders = np.arange(replica_ids.shape[1])
    cold_ids, hot_ids = replica_ids[0], replica_ids[-1]
    returned = travel_stage[cold_ids, ladders] == 2
    round_trips[cold_ids[returned], ladders[returned]] += 1
    travel_stage[cold_ids, ladders] = 1
    reached_hot = travel_stage[hot_ids, ladders] == 1
    travel_stage[hot_ids[reached_hot], ladders[reached_hot]] = 2


def save_checkpoint(output, history, completed, states, beta, replica_ids,
                    travel_stage, round_trips, rng, elapsed, forward_draws,
                    config, initial_phi, initial_z, inverse_temperatures):
    with (output / 'chain.npz.tmp').open('wb') as stream:
        np.savez(stream, **{k: v[:completed] for k, v in history.items()},
                 **{'replica_' + k: v for k, v in states.items()},
                 beta_next=beta[0], replica_beta_next=beta,
                 replica_ids_next=replica_ids, travel_stage=travel_stage,
                 round_trips=round_trips, rng_state=json.dumps(rng.bit_generator.state),
                 elapsed_seconds=elapsed, forward_draws=forward_draws,
                 config_json=json.dumps(config, sort_keys=True),
                 initial_z=initial_z, initial_phi=initial_phi,
                 inverse_temperatures=inverse_temperatures,
                 initial_inverse_temperatures=config['inverse_temperatures'])
    (output / 'chain.npz.tmp').replace(output / 'chain.npz')


def fresh_state(config, forward, flatten, data):
    initial_rng = np.random.default_rng(config['seed'])
    ladders = config['chains']
    z = initial_rng.standard_normal((ladders, forward.dimension))
    initial_draws = 0
    for _ in range(100):
        phi, predictions, endpoints = forward(z)
        initial_draws += ladders
        invalid = ~np.isfinite(phi)
        if not invalid.any():
            break
        z[invalid] = initial_rng.standard_normal((invalid.sum(), forward.dimension))
    else:
        raise RuntimeError('Could not initialize finite-likelihood chains')
    repeat_phi, repeat_predictions, repeat_endpoints = forward(z)
    np.testing.assert_array_equal(phi, repeat_phi)
    np.testing.assert_array_equal(endpoints, repeat_endpoints)
    for target in predictions:
        np.testing.assert_array_equal(predictions[target], repeat_predictions[target])
    digest = hashlib.sha256(z.tobytes()).hexdigest()
    print(f'INITIALIZATION: Gaussian prior; seed={config["seed"]}; initial_z_sha256={digest}', flush=True)
    print(f'Deterministic GPU repeat passed; initial {config["layout"]} Phi:', phi.tolist(), flush=True)
    current = dict(z=z, phi=phi, prediction=flatten(predictions, data), endpoints=endpoints)
    temperatures = len(config['inverse_temperatures'])
    states = {k: np.repeat(v[None], temperatures, axis=0) for k, v in current.items()}
    cold_beta = np.full(ladders, config['beta'])
    beta = np.clip(cold_beta[None] / np.sqrt(config['inverse_temperatures'])[:, None],
                   config['beta_min'], config['beta_max'])
    return states, beta, phi.copy(), z.copy(), initial_draws + ladders


def sample(config, forward, data, output, resume, deadline, stop_file, extend_from=None):
    steps, ladders = config['steps'], config['chains']
    inverse_temperatures = np.array(config['inverse_temperatures'], dtype=float)
    temperatures = len(inverse_temperatures)
    adaptation_sweeps = list(config.get('temperature_adaptation_sweeps', []))
    forward_batch = config.get('forward_batch', 0)
    step_adaptation_sweeps = config.get('step_adaptation_sweeps', config['burn_in'])
    if adaptation_sweeps and adaptation_sweeps[-1] > config['burn_in']:
        raise ValueError('The temperature ladder may only change during burn-in.')
    rng = np.random.default_rng(np.random.SeedSequence([config['seed'], config['random_namespace']]))
    completed, previous_elapsed, forward_draws = 0, 0., 0
    history = {}
    if resume:
        with np.load(output / 'chain.npz', allow_pickle=False) as saved:
            check_resume_config(json.loads(str(saved['config_json'])), config, len(saved['phi']), extend_from)
            states = {k: saved['replica_' + k].copy() for k in ('z', 'phi', 'prediction', 'endpoints')}
            beta = saved['replica_beta_next'].copy()
            replica_ids = saved['replica_ids_next'].copy()
            travel_stage, round_trips = saved['travel_stage'].copy(), saved['round_trips'].copy()
            rng.bit_generator.state = json.loads(str(saved['rng_state']))
            previous_elapsed = float(saved['elapsed_seconds'])
            forward_draws, initial_phi = int(saved['forward_draws']), saved['initial_phi'].copy()
            initial_z = saved['initial_z'].copy()
            completed = len(saved['phi'])
            inverse_temperatures = saved['inverse_temperatures'].astype(float)
            history['temperature_ladder'] = np.empty((steps, temperatures))
            history['temperature_ladder'][:completed] = (saved['temperature_ladder'] if 'temperature_ladder' in saved
                                                         else inverse_temperatures)
            for key in ('z', 'phi', 'prediction', 'endpoints', 'accepted', 'invalid', 'beta',
                        'temperature_phi', 'temperature_beta', 'temperature_accepted',
                        'temperature_invalid', 'replica_ids', 'swap_tried', 'swap_accepted'):
                values = saved[key]
                history[key] = np.empty((steps, *values.shape[1:]), dtype=values.dtype)
                history[key][:completed] = values
    else:
        states, beta, initial_phi, initial_z, forward_draws = fresh_state(config, forward, flatten_prediction, data)
        replica_ids = np.repeat(np.arange(temperatures)[:, None], ladders, axis=1)
        travel_stage = np.zeros_like(replica_ids)
        travel_stage[0] = 1
        round_trips = np.zeros_like(replica_ids)
        for key, values in states.items():
            history[key] = np.empty((steps, *values[0].shape), dtype=values.dtype)
        for key in ('accepted', 'invalid'):
            history[key] = np.zeros((steps, ladders), dtype=bool)
        history['beta'] = np.empty((steps, ladders))
        for key in ('temperature_phi', 'temperature_beta'):
            history[key] = np.empty((steps, temperatures, ladders))
        for key in ('temperature_accepted', 'temperature_invalid'):
            history[key] = np.zeros((steps, temperatures, ladders), dtype=bool)
        history['replica_ids'] = np.empty((steps, temperatures, ladders), dtype=np.int16)
        for key in ('swap_tried', 'swap_accepted'):
            history[key] = np.zeros((steps, temperatures - 1, ladders), dtype=bool)
        history['temperature_ladder'] = np.empty((steps, temperatures))

    started = time.monotonic()
    print(f'START case={config["case"]} layout={config["layout"]} mode={config["mode"]}; ladders={ladders}, '
          f'temperatures={temperatures}, batch={ladders}, '
          f'block={config["block_size"]}/{states["z"].shape[-1]}, steps={completed}/{steps}; '
          f'likelihood=sum, inflation=none; source=Gaussian prior seed 5; '
          f'cold_beta_warmup_adaptation={not config["freeze_cold_beta"]}; '
          f'beta_bounds=[{config["beta_min"]}, {config["beta_max"]}]; '
          f'adapt_until={config["burn_in"]}', flush=True)
    print('Inverse temperatures:', inverse_temperatures.tolist(), flush=True)
    stop_reason = 'complete'
    for iteration in range(completed, steps):
        if time.time() >= deadline or stop_file.exists():
            stop_reason = 'wall_budget' if time.time() >= deadline else 'stop_requested'
            break
        used_beta = beta.copy()
        local_accepted = np.zeros((temperatures, ladders), dtype=bool)
        local_invalid = local_accepted.copy()
        if forward_batch:
            candidates = np.concatenate([propose(states['z'][temperature], beta[temperature], config['block_size'], rng)
                                         for temperature in range(temperatures)])
            parts = [forward(candidates[start:start + forward_batch]) for start in range(0, len(candidates), forward_batch)]
            evaluated = dict(z=candidates, phi=np.concatenate([part[0] for part in parts]),
                             prediction=np.concatenate([flatten_prediction(part[1], data) for part in parts]),
                             endpoints=np.concatenate([part[2] for part in parts]))
        for temperature, inverse_temperature in enumerate(inverse_temperatures):
            if forward_batch:
                rows = slice(temperature * ladders, (temperature + 1) * ladders)
                proposed = {key: values[rows] for key, values in evaluated.items()}
                phi = proposed['phi']
            else:
                candidate = propose(states['z'][temperature], beta[temperature], config['block_size'], rng)
                phi, predictions, endpoints = forward(candidate)
                proposed = dict(z=candidate, phi=phi,
                                prediction=flatten_prediction(predictions, data), endpoints=endpoints)
            forward_draws += ladders
            take = metropolis(states['phi'][temperature], phi, inverse_temperature, rng)
            for key, values in proposed.items():
                states[key][temperature, take] = values[take]
            local_accepted[temperature] = take
            local_invalid[temperature] = ~np.isfinite(phi)
            if iteration < step_adaptation_sweeps and (temperature > 0 or not config['freeze_cold_beta']):
                beta[temperature] = adapt_beta(beta[temperature], take, iteration,
                    config['target_acceptance'], config['beta_min'], config['beta_max'])

        tried, swaps = exchange(states, replica_ids, inverse_temperatures, rng, iteration % 2)
        track_round_trips(replica_ids, travel_stage, round_trips)
        for key in states:
            history[key][iteration] = states[key][0]
        history['accepted'][iteration] = local_accepted[0]
        history['invalid'][iteration] = local_invalid[0]
        history['beta'][iteration] = used_beta[0]
        history['temperature_phi'][iteration] = states['phi']
        history['temperature_beta'][iteration] = used_beta
        history['temperature_accepted'][iteration] = local_accepted
        history['temperature_invalid'][iteration] = local_invalid
        history['replica_ids'][iteration] = replica_ids
        history['temperature_ladder'][iteration] = inverse_temperatures
        history['swap_tried'][iteration], history['swap_accepted'][iteration] = tried, swaps
        completed = iteration + 1
        elapsed = previous_elapsed + time.monotonic() - started
        if completed in adaptation_sweeps:
            index = adaptation_sweeps.index(completed)
            window = slice(adaptation_sweeps[index - 1] if index else 0, completed)
            tried_count = history['swap_tried'][window].sum(axis=(0, 2))
            rejection = 1. - history['swap_accepted'][window].sum(axis=(0, 2)) / np.maximum(tried_count, 1)
            old_ladder = inverse_temperatures
            inverse_temperatures = equal_rejection_ladder(old_ladder, rejection)
            for ladder in range(ladders):
                beta[:, ladder] = np.exp(np.interp(-np.log(inverse_temperatures), -np.log(old_ladder), np.log(beta[:, ladder])))
            print(f'Ladder respaced after sweep {completed}; swap rejection was {rejection.round(3).tolist()} '
                  f'(sum {rejection.sum():.2f}); new inverse temperatures: {inverse_temperatures.round(5).tolist()}', flush=True)
        if completed % config['log_every'] == 0 or completed == steps:
            recent = slice(max(0, completed - config['log_every']), completed)
            swap_counts = history['swap_accepted'][recent].sum(axis=(0, 2))
            swap_attempts = history['swap_tried'][recent].sum(axis=(0, 2))
            rates = swap_counts / np.maximum(swap_attempts, 1)
            print(f'Step {completed}/{steps}; cold_phi={states["phi"][0].round(3).tolist()}; '
                  f'beta={beta[0].round(5).tolist()}; '
                  f'recent_local_acceptance={history["accepted"][recent].mean(axis=0).round(3).tolist()}; '
                  f'swap_acceptance={rates.round(3).tolist()}; '
                  f'round_trips={round_trips.sum(axis=0).tolist()}; '
                  f'forward_draws={forward_draws}; elapsed_s={elapsed:.1f}', flush=True)
        if completed % config['save_every'] == 0:
            save_checkpoint(output, history, completed, states, beta, replica_ids, travel_stage,
                            round_trips, rng, elapsed, forward_draws, config, initial_phi, initial_z, inverse_temperatures)

    elapsed = previous_elapsed + time.monotonic() - started
    save_checkpoint(output, history, completed, states, beta, replica_ids, travel_stage,
                    round_trips, rng, elapsed, forward_draws, config, initial_phi, initial_z, inverse_temperatures)
    kept = {key: value[:completed] for key, value in history.items()}
    info = diagnostics(kept, config['burn_in'])
    import arviz as az
    if completed > config['burn_in'] + 3:
        info['producer'] = {}
        for name, column in [('T720', 23 * 6), ('T1800', 59 * 6),
                             ('C360', 360 + 23 * 6), ('C720', 360 + 47 * 6)]:
            samples = kept['prediction'][config['burn_in']:, :, column].T
            info['producer'][name] = dict(rhat=float(az.rhat(samples, method='rank')),
                bulk_ess=float(az.ess(samples, method='bulk')),
                tail_ess=float(az.ess(samples, method='tail')),
                quantiles_10_50_90=np.quantile(samples, [.1, .5, .9]).tolist())
    start = min(config['burn_in'], completed)
    tries = kept['swap_tried'][start:].sum(axis=(0, 2))
    successes = kept['swap_accepted'][start:].sum(axis=(0, 2))
    summary = dict(case=config['case'], layout=config['layout'], mode=config['mode'],
        algorithm=config['algorithm'], status='complete' if completed == steps else 'checkpointed',
        stop_reason=stop_reason, saved_steps_per_chain=completed, burn_in=config['burn_in'],
        chains=ladders, temperatures=temperatures, initialization=config['initialization'],
        inverse_temperatures=inverse_temperatures.tolist(), temperature_adaptation_sweeps=adaptation_sweeps,
        beta_bounds=[config['beta_min'], config['beta_max']],
        cold_beta_warmup_adaptation=not config['freeze_cold_beta'],
        initial_phi=initial_phi.tolist(), initial_z_sha256=hashlib.sha256(initial_z.tobytes()).hexdigest(),
        likelihood='sum', inflation='none', elapsed_seconds=elapsed, forward_draws=forward_draws,
        final_phi=states['phi'][0].tolist(),
        acceptance=kept['accepted'].mean(axis=0).tolist() if completed else [],
        invalid_proposals=kept['temperature_invalid'].sum(axis=0).tolist(),
        swap_attempts_post_warmup=tries.tolist(), swap_accepts_post_warmup=successes.tolist(),
        swap_acceptance_post_warmup=(successes / np.maximum(tries, 1)).tolist(),
        round_trips_by_ladder=round_trips.sum(axis=0).tolist(), diagnostics=info,
        surrogate_sd={k: v['surrogate_sd'] for k, v in data['targets'].items()},
        prediction_layout={k: dict(days=v.tolist(), names=data['names'].tolist())
                           for k, v in data['forecast_days'].items()},
        interpretation='Only inverse-temperature-one histories are posterior chains. '
                       'Completion, swap acceptance and round trips do not establish convergence.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'END {summary["status"]}; saved={completed}/{steps}; '
          f'stop_reason={stop_reason}; output={output}', flush=True)
