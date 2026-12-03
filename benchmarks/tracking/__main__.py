import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from simulation.kinematic.lateral import simulate
from scenarios import SCENARIO

def main(default_output=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    print("backend: kinematic  execution: historical_baseline  scene: lateral_tracking")
    summary = {}
    save_report = args.output is None
    if save_report:
        run = Path('results/tracking') / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        run.mkdir(parents=True)
        args.output = run / 'trajectory.csv'
    with args.output.open('w', newline='') as stream:
        writer = None
        for mode, feedforward in [('p', False), ('p_ff', True)]:
            rows = simulate(feedforward, args.seed)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=['mode', *rows[0]])
                writer.writeheader()
            writer.writerows({'mode': mode, **row} for row in rows)
            errors = [abs(row['error_mm']) for row in rows if row['visible'] and row['active']]
            stale = [row for row in rows if not row['visible'] and not row['active']]
            recovery = next(row for row in rows if row['time_s'] >= SCENARIO['occlusion_s'][1] and row['active'])
            summary[mode] = dict(mae_mm=float(np.mean(errors)), p95_mm=float(np.percentile(errors,95)),
                                 peak_mm=float(max(errors)), active_fraction=sum(r['active'] for r in rows)/len(rows),
                                 hold_s=stale[0]['time_s'], reacquired_s=recovery['time_s'])
            print(f'{mode}: visible/active MAE={np.mean(errors):.2f} mm, '
                  f'P95={np.percentile(errors, 95):.2f} mm, '
                  f'peak={max(errors):.2f} mm, '
                  f'hold at {stale[0]["time_s"]:.2f} s, '
                  f'reacquired at {recovery["time_s"]:.2f} s')
    if save_report:
        report = dict(seed=args.seed, scenario=SCENARIO, metrics=summary)
        args.output.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(args.output)


if __name__ == '__main__':
    main()
