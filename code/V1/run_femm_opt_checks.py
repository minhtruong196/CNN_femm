"""Compare FEMM 5 and archived FEMM 4.2 against Maxwell for all three OPT designs."""

import json
import argparse
import subprocess

from femm_model import ROOT
from run_femm_dxf_check import (
    REFERENCE, archived_reference, compare_results, cycle_metrics, read_waveforms, run_case, write_csv,
)


CASES = (
    ('opt.dxf', 'VM_6_28', 30, REFERENCE / 'VM_6_28' / 'femm_waveforms.csv'),
    ('opt1.dxf', 'VM_6_29', 28, REFERENCE / 'femm_waveforms_32.csv'),
    ('opt2.dxf', 'VM_6_30', 30, REFERENCE / 'VM_6_30' / 'femm_waveforms.csv'),
)
OUTPUT = ROOT / 'data' / 'femm5_checks'
POSITIONS = 32
LIMIT_PCT = 5
METRICS = {'average_torque_nm': 'Torque (N m)', 'pf_common_flux_derivative': 'PF',
           'sampled_torque_ripple_pct': 'Torque ripple (%)'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smart-off', action='store_true', help='Repeat the Smart Mesh off comparison')
    smart_mesh = not parser.parse_args().smart_off
    destination = OUTPUT / 'smart_on' if smart_mesh else OUTPUT
    checks = {}
    comparison = []
    ripple_comparison = []
    for filename, design, angle, legacy in CASES:
        output = destination / design
        try:
            reference = archived_reference(design)
            old_rows = read_waveforms(legacy)
            if len(old_rows) != POSITIONS:
                raise ValueError(f'{legacy} must contain {POSITIONS} positions')
            run_case(ROOT / 'data' / filename, design, POSITIONS, output,
                     smart_mesh=smart_mesh, min_angle=angle)
            result = compare_results(output=output, maxwell=reference, smart_mesh=smart_mesh)
            setup = json.loads((output / 'setup.json').read_text())
            old = cycle_metrics(old_rows, setup['frequency_hz'], result['phase_resistance_ohm'])
            errors = {key: 100 * abs(result['difference'][key] / result['maxwell'][key])
                      for key in ('average_torque_nm', 'pf_common_flux_derivative')}
            checks[design] = {'status': 'pass' if max(errors.values()) < LIMIT_PCT else 'fail',
                              'femm5_relative_error_pct': errors, 'min_angle_deg': angle,
                              'femm42_waveform': legacy.relative_to(ROOT).as_posix()}
            for key, label in METRICS.items():
                ref = result['maxwell'][key]
                old_error = 100 * abs((old[key] - ref) / ref)
                new_error = 100 * abs((result['femm'][key] - ref) / ref)
                closer = ('FEMM 5' if new_error < old_error else
                          'FEMM 4.2' if old_error < new_error else 'Tie')
                comparison.append(dict(dxf=filename, design=design, min_angle_deg=angle, metric=label,
                                       maxwell=ref, femm42=old[key], femm5=result['femm'][key],
                                       femm42_error_pct=old_error, femm5_error_pct=new_error, closer=closer))
            off = OUTPUT / design / 'comparison.json'
            if smart_mesh and off.is_file():
                key = 'sampled_torque_ripple_pct'
                smart_off = json.loads(off.read_text())
                if (smart_off['smart_mesh'] is False and smart_off['min_angle_deg'] == angle
                        and smart_off['femm_positions'] == POSITIONS):
                    ref, before, after = (result['maxwell'][key], smart_off['femm'][key],
                                          result['femm'][key])
                    ripple_comparison.append(dict(
                        dxf=filename, maxwell_pct=ref, smart_off_pct=before, smart_on_pct=after,
                        smart_off_error_pp=abs(before - ref), smart_on_error_pp=abs(after - ref)))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            checks[design] = {'status': 'incomplete', 'error': str(error)}
        print(f'{design}: {checks[design]}', flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    summary = {'solver': 'FEMM 5', 'smart_mesh': smart_mesh, 'positions_per_design': POSITIONS,
               'limit_pct': LIMIT_PCT, 'checks': checks}
    (destination / 'opt_checks.json').write_text(json.dumps(summary, indent=2) + '\n')
    if comparison:
        write_csv(destination / 'femm5_vs_femm42.csv', comparison)
    if ripple_comparison:
        write_csv(destination / 'smart_mesh_ripple.csv', ripple_comparison)
    return int(any(check['status'] != 'pass' for check in checks.values()))


if __name__ == '__main__':
    raise SystemExit(main())
