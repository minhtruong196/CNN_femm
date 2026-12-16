"""Check opt1.dxf for one electrical cycle in FEMM 5."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from femm_model import FemModel, PHASES, ROOT, maxwell_file, model_parameters, run_script, solve_cycle


DESIGN = 'VM_6_29'
DXF = ROOT / 'data' / 'opt1.dxf'
REFERENCE = ROOT / 'data' / 'femm_dxf_test'
OUTPUT = ROOT / 'data' / 'femm5_checks' / DESIGN


def read_dxf(dxf=DXF):
    lines = dxf.read_text(encoding='ascii').splitlines()
    pairs = list(zip(map(str.strip, lines[::2]), map(str.strip, lines[1::2]), strict=True))
    start = pairs.index(('2', 'ENTITIES')) + 1
    stop = pairs.index(('0', 'ENDSEC'), start)
    records = []
    for pair in pairs[start:stop]:
        if pair[0] == '0':
            records.append([])
        records[-1].append(pair)
    return pairs[:start], records, pairs[stop:]


def layer_number(fields):
    return int(fields['8'].removeprefix('Part__Feature') or '0')


def rotor_layer(layer):
    return 2 <= layer <= 29 or 55 <= layer <= 82


def section_faces(records):
    curves = defaultdict(list)
    for entity in records:
        fields = dict(entity)
        kind = fields['0']
        x, y = float(fields['10']), float(fields['20'])
        if kind == 'LINE':
            points = [(x, y), (float(fields['11']), float(fields['21']))]
        elif kind in {'ARC', 'CIRCLE'}:
            radius = float(fields['40'])
            start = float(fields.get('50', 0))
            sweep = 360 if kind == 'CIRCLE' else (float(fields['51']) - start) % 360
            angles = np.radians(np.linspace(start, start + sweep, max(3, math.ceil(sweep / 0.5) + 1)))
            points = np.column_stack((x + radius * np.cos(angles), y + radius * np.sin(angles)))
        else:
            raise ValueError(f'Unexpected DXF entity {kind}')
        curves[layer_number(fields)].append(LineString(np.round(points, 6)))
    return {layer: sorted(polygonize(unary_union(edges)), key=lambda face: face.area, reverse=True)
            for layer, edges in curves.items()}


def material_labels(faces, windings):
    labels = []
    areas = {}
    for layer in range(1, 83):
        face = faces[layer][int(layer == 42)]
        point = face.representative_point()
        moving = rotor_layer(layer)
        phase, turns, direction = '<None>', 0, 0
        material, length = 'M235-35A', 1.6
        if 30 <= layer <= 41 or 43 <= layer <= 54:
            side = 'in' if layer <= 41 else 'out'
            center = math.degrees(math.atan2(face.centroid.y, face.centroid.x))
            sector = round(center / 60)
            if center < 60 * sector:
                index = (2 * sector) % 12 or 12
            else:
                index = (2 * sector) % 12 + 1
            name = f'coil_{side}_{index}'
            areas[name] = face.area
            phase, turns = windings[name]
            material, length = 'Copper', 2.5
        if moving:
            length = 1.2
        if 55 <= layer <= 82:
            index = layer - 55
            direction = 90 + index * 360 / 28 + 180 * (index % 2)
            material = 'Y25'
        labels.append((point.x, point.y, material, phase, turns, direction, length, moving))
    if len(areas) != 24:
        raise ValueError('Expected 24 named windings in opt1.dxf')
    return labels, areas


def block_label(x, y, material, length, phase='<None>', angle=0, group=0, turns=0):
    return [f'mi_addblocklabel({x},{y})', f'mi_selectlabel({x},{y})',
            f'mi_setblockprop("{material}",0,{length},"{phase}",{angle},{group},{turns})',
            'mi_clearselected()']


def import_model(directory, dxf, labels, materials, variables, conditions,
                 smart_mesh=False, min_angle=30):
    model = directory / 'imported.fem'
    inner = float(variables['Dsin'][:-2]) / 2
    outer = float(variables['Dsout'][:-2]) / 2
    gap = float(variables['g'][:-2])
    far = float(variables['Dsout_out'][:-2]) / 2 + 10
    script = ['newdocument(0)',
              f'mi_probdef(0,"millimeters","planar",1e-8,{conditions["depth_mm"]},{min_angle})',
              f'mi_smartmesh({int(smart_mesh)})', f'mi_readdxf({dxf.as_posix()!r})',
              'mi_addboundprop("A0",0,0,0,0,0,0,0,0,0)',
              f'mi_drawarc({far},0,{-far},0,180,5)', f'mi_drawarc({-far},0,{far},0,180,5)']
    for y in (far, -far):
        script.extend((f'mi_selectarcsegment(0,{y})', 'mi_setarcsegmentprop(5,"A0",0,0)', 'mi_clearselected()'))
    for name, material in materials.items():
        lamination = 0.35 if name == 'M235-35A' else 0
        script.append(f'mi_addmaterial("{name}",1,1,{material["coercivity_a_m"]},0,'
                      f'{material["conductivity_ms_m"]},{lamination},0,{material["stacking_factor"]},0)')
        script.extend(f'mi_addbhpoint("{name}",{b},{h})' for b, h in material['bh_t_a_m'])
    for phase in PHASES:
        script.append(f'mi_addcircprop("{phase}",0,1)')
    for x, y, name, phase, turns, direction, length, moving in labels:
        script.extend(block_label(x, y, name, length, phase, direction, int(moving), turns))
    for radius in (inner + 0.24 * gap, inner + 0.76 * gap, outer - 0.24 * gap, outer - 0.76 * gap):
        script.extend(block_label(radius, 0, 'Air', 1.1))
    script.extend(block_label(far - 4, 0, 'Air', 4))
    script.extend((f'mi_selectlabel({far - 4},0)', 'mi_attachdefault()', 'mi_clearselected()',
                   f'mi_saveas({model.as_posix()!r})', 'mi_close()'))
    output = run_script(directory, 'import_dxf', '\n'.join(script) + '\n', 90)
    if not model.is_file():
        raise RuntimeError(f'FEMM 5 failed to import {dxf.name}. {output[-1000:]}')
    return FemModel(model)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_maxwell_solution(results):
    electrical, = results.glob('*_PD1_*.sd')
    mechanical, = results.glob('*_PD2_*.sd')
    if electrical.read_text().splitlines()[0].split() != ['25', '26', '27']:
        raise ValueError('Unexpected Maxwell winding order')

    def traces(path, fields):
        rows = {}
        for line in path.read_text().splitlines()[1:]:
            if not line.strip():
                continue
            time = float(line.split(maxsplit=1)[0])
            tokens = dict(re.findall(r'(\w+)\(\[\d+\s+\d+\]([^)]*)\)', line))
            rows[time] = {key: [float(value) for value in tokens[key].split()] for key in fields}
        return rows

    torque = traces(mechanical, ('MT',))
    phases = traces(electrical, ('FL', 'IC', 'IDV'))
    if list(torque) != list(phases):
        raise ValueError('Maxwell torque and flux exports use different sample times')
    return [dict(zip(('time_s', 'torque_nm', 'ia', 'ib', 'ic', 'lambda_a', 'lambda_b', 'lambda_c',
                      'induced_va', 'induced_vb', 'induced_vc'),
                     (time, torque[time]['MT'][0], *phase['IC'], *phase['FL'], *phase['IDV']), strict=True))
            for time, phase in phases.items()]


def read_waveforms(path):
    with path.open(newline='') as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def archived_reference(design):
    output = REFERENCE if design == DESIGN else REFERENCE / design
    exported = output / 'maxwell_waveforms.csv'
    if exported.is_file():
        return read_waveforms(exported)
    return read_maxwell_solution(ROOT / 'Maxwell_archive' / 'OPT.aedtresults' / f'{design}.results')


def matrix(rows, keys):
    return np.array([[row[key] for key in keys] for row in rows])


def power_factor(voltage, current):
    apparent = np.sum(np.sqrt(np.mean(voltage**2, axis=0) * np.mean(current**2, axis=0)))
    return float(np.sum(np.mean(voltage * current, axis=0)) / apparent)


def cycle_metrics(rows, frequency, resistance, closed=False):
    samples = rows[:-1] if closed else rows
    flux = matrix(samples, ('lambda_a', 'lambda_b', 'lambda_c'))
    current = matrix(samples, ('ia', 'ib', 'ic'))
    harmonics = np.arange(-7, 8)
    basis = np.exp(2j * np.pi * np.arange(256)[:, None] / 256 * harmonics)
    emf_coeff = np.fft.fft(flux, axis=0)[harmonics] / len(samples)
    emf = (basis @ ((2j * np.pi * frequency * harmonics)[:, None] * emf_coeff)).real
    current = (basis @ (np.fft.fft(current, axis=0)[harmonics] / len(samples))).real
    torque = np.array([row['torque_nm'] for row in rows])
    average = float(np.trapezoid(torque) / (len(torque) - 1) if closed else torque.mean())
    return {
        'average_torque_nm': average,
        'sampled_torque_ripple_pct': float(100 * np.ptp(torque) / abs(average)) if average else None,
        'pf_common_flux_derivative': power_factor(emf + resistance * current, current),
    }


def compare_results(suffix='', smart_mesh=False, output=OUTPUT, maxwell=None):
    setup = json.loads((output / 'setup.json').read_text())
    design = setup['design']
    variables, _, _, _ = model_parameters(maxwell_file('OPT.aedt').decode('latin-1'), design)
    femm = read_waveforms(output / f'femm_waveforms{suffix}.csv')
    if maxwell is None:
        maxwell = archived_reference(design)
    write_csv(output / 'maxwell_waveforms.csv', maxwell)
    period = 1 / setup['frequency_hz']
    for rows, endpoint in ((maxwell, True), (femm, False)):
        times = np.array([row['time_s'] for row in rows])
        if not np.allclose(times, np.arange(len(rows)) * period / (len(rows) - endpoint), atol=1e-9):
            raise ValueError('The waveform must cover one uniformly sampled electrical cycle')

    resistance = 0.0
    for turns, coil, slot, end in (('Ntc', 'coil_in_1', 'Circle12', 0.084),
                                  ('Ntc_out', 'coil_out_1', 'Circle10_Separate1', 0.140)):
        area = (2 * setup['areas_mm2'][coil] + setup['areas_mm2'][slot]) * 1e-6
        resistance += (2 * 1.72e-8 * int(variables['Ns']) * (2 * setup['depth_mm'] / 1000 + end)
                       * int(variables[turns])**2 / (3 * float(variables['kfill']) * area))

    ref = cycle_metrics(maxwell, setup['frequency_hz'], resistance, closed=True)
    test = cycle_metrics(femm, setup['frequency_hz'], resistance)
    current = matrix(maxwell[:-1], ('ia', 'ib', 'ic'))
    induced = matrix(maxwell[:-1], ('induced_va', 'induced_vb', 'induced_vc'))
    voltage = induced + resistance * current
    flux = matrix(maxwell, ('lambda_a', 'lambda_b', 'lambda_c'))
    native_emf = matrix(maxwell[1:], ('induced_va', 'induced_vb', 'induced_vc'))
    maxwell_step = period / (len(maxwell) - 1)
    backward_error = float(np.max(np.abs(np.diff(flux, axis=0) / maxwell_step - native_emf)))
    summary = {'design': design, 'dxf': setup['dxf'], 'min_angle_deg': setup['min_angle_deg'],
               'smart_mesh': smart_mesh, 'femm_positions': len(femm),
               'phase_resistance_ohm': resistance, 'common_harmonic_limit': 7,
               'maxwell': ref, 'femm': test,
               'difference': {key: test[key] - ref[key] for key in test},
               'maxwell_pf_from_native_induced_voltage': power_factor(voltage, current),
               'maxwell_backward_difference_max_error_v': backward_error,
               'femm_mesh_elements_min': int(min(row['mesh_elements'] for row in femm)),
               'femm_mesh_elements_max': int(max(row['mesh_elements'] for row in femm))}
    (output / f'comparison{suffix}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


def case_inputs(dxf, design, *, parameters=None):
    drawing = read_dxf(dxf)
    faces = section_faces(drawing[1])
    if parameters is None:
        parameters = model_parameters(maxwell_file('OPT.aedt').decode('latin-1'), design)
    variables, windings, materials, conditions = parameters
    if abs(faces[0][0].bounds[2] * 2 - float(variables['Dshaft'][:-2])) > 0.01:
        raise ValueError(f'{dxf.name} does not match the shaft of {design}')
    labels, areas = material_labels(faces, windings)
    areas.update(Circle12=faces[85][0].area, Circle10_Separate1=faces[86][0].area)
    return drawing, labels, materials, variables, conditions, areas


def run_case(dxf, design, positions, output, suffix='', smart_mesh=False, min_angle=30):
    _, labels, materials, variables, conditions, areas = case_inputs(dxf, design)
    times = np.arange(positions) / (positions * conditions['frequency_hz'])
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='femm5_dxf_') as scratch:
        directory = Path(scratch)
        model = import_model(directory, dxf, labels, materials, variables, conditions, smart_mesh, min_angle)
        models = model.position_models(directory, variables, conditions, times)
        print(f'{design}: solving {len(models)} positions in FEMM 5.', flush=True)
        rows = solve_cycle(directory, models, times)
        (output / f'{design}{suffix}.fem').write_bytes(models[0].read_bytes())
        write_csv(output / f'femm_waveforms{suffix}.csv', rows)
    (output / 'setup.json').write_text(json.dumps({'design': design, 'dxf': dxf.name,
                                                 'solver': 'FEMM 5', 'min_angle_deg': min_angle,
                                                 'areas_mm2': areas, **conditions}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-only', action='store_true')
    if not parser.parse_args().compare_only:
        run_case(DXF, DESIGN, 32, OUTPUT, min_angle=28)
    compare_results(output=OUTPUT)


if __name__ == '__main__':
    main()
