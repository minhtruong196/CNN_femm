"""Shared Maxwell inputs and FEMM 5 execution for the exported DXF models."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
MAXWELL_ARCHIVE = ROOT / 'Maxwell_archive'
PHASES = ('Phase_A', 'Phase_B', 'Phase_C')


def maxwell_file(name):
    unpacked = MAXWELL_ARCHIVE / name
    if unpacked.is_file():
        return unpacked.read_bytes()
    with ZipFile(MAXWELL_ARCHIVE.with_suffix('.zip')) as archive:
        return archive.read(name)


def material_data(source, name):
    block = source.split(f"$begin '{name}'", 1)[1].split(f"$end '{name}'", 1)[0]
    curve = re.search(r"\$begin 'BHCoordinates'\s+[^\n]+\s+Points\[\d+: ([^\]]+)\]", block)
    conductivity = re.search(r"\n\s*conductivity='([^']+)'", block)
    coercivity = re.search(r"Magnitude='(-?[\d.]+)A_per_meter'", block)
    fill = re.search(r"stacking_factor='([^']+)'", block)
    hc = abs(float(coercivity[1])) if coercivity else 0.0
    points = []
    if curve:
        values = [float(value) for value in curve[1].split(',')]
        points = [(b, h + hc) for h, b in zip(values[::2], values[1::2], strict=True)]
    return {
        'coercivity_a_m': hc,
        'conductivity_ms_m': float(conductivity[1]) / 1e6 if conductivity else 0.0,
        'stacking_factor': float(fill[1]) if fill else 1.0,
        'bh_t_a_m': points,
    }




def model_parameters(source, design_name):
    design = next(part for part in source.split("$begin 'Maxwell2DModel'")[1:]
                  if f"Name='{design_name}'" in part[:500])
    variables = dict(re.findall(r"VariableProp\('([^']+)', '[^']+', '', '([^']+)'\)", design))
    windings = {}
    phase_ids = {}
    for phase in PHASES:
        block = design.split(f"$begin '{phase}'", 1)[1].split(f"$end '{phase}'", 1)[0]
        phase_ids[int(re.search(r'\bID=(\d+)', block)[1])] = phase
    for name, block in re.findall(r"\$begin '(coil_(?:in|out)_\d+)'(.*?)\$end '\1'", design, re.S):
        if "BoundType='Coil'" in block:
            phase = phase_ids[int(re.search(r'\bWinding=(\d+)', block)[1])]
            turns = int(variables['Ntc_out' if name.startswith('coil_out') else 'Ntc'])
            windings[name] = phase, turns if "PolarityType='Positive'" in block else -turns
    if len(windings) != 24:
        raise ValueError('Expected all 24 coil sides in the Maxwell design')

    return (
        variables, windings,
        {'Air': {'coercivity_a_m': 0.0, 'conductivity_ms_m': 0.0,
                 'stacking_factor': 1.0, 'bh_t_a_m': []},
         'M235-35A': material_data(source, 'Cogent Power - M235-35A, B-H at 50Hz - Minh'),
         'Y25': material_data(source, 'Y25 - Minh'),
         'Copper': material_data(source, 'copper')},
        {'depth_mm': float(variables['Lstk'][:-2]),
         'frequency_hz': float(variables['fs'][:-2]), 'current_rms_a': float(variables['i_rms'][:-1]),
         'current_phase_deg': float(variables['gamma'][:-3]),
         'initial_rotor_deg': float(re.search(r"InitPos='([\d.]+)deg'", design)[1]),
         'speed_rpm': float(re.search(r"'Angular Velocity'='([\d.]+)rpm'", design)[1])},
    )


def femm_executable():
    return Path(os.getenv('FEMM5_EXE', r'C:\femm-qt\bin\femm_headless.exe'))


class FemmGui:
    """Own one visible FEMM 5 process and its Python binding session."""

    def __init__(self):
        executable = femm_executable().with_name('femm_gui.exe')
        binding = executable.parent.parent / 'pyfemm' / 'femm.py'
        spec = spec_from_file_location('vernier_femm5_preview', binding)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        with socket.socket() as port_socket:
            port_socket.bind(('127.0.0.1', 0))
            port = port_socket.getsockname()[1]
        self.process = subprocess.Popen([str(executable), '--port', str(port)],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(40):
            if self.process.poll() is not None:
                raise RuntimeError('FEMM 5 GUI exited during startup')
            try:
                self.session = module.FemmSession(port=port, launch=False)
                self.session._sock.settimeout(3)
                break
            except RuntimeError:
                time.sleep(0.1)
        else:
            self.process.terminate()
            self.process.wait()
            raise RuntimeError('FEMM 5 GUI did not connect')

    def close(self):
        self.session._sock.close()
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait()


class FemmPreview(FemmGui):
    """Show snapshots in one GUI without opening the workers' files."""

    def __init__(self, output):
        super().__init__()
        self.path = output / 'preview.fem'
        self.loaded = False

    def show(self, snapshot):
        if self.loaded:
            self.session.mi_close()
        self.path.write_bytes(snapshot)
        self.session.opendocument(str(self.path))
        self.loaded = True
        self.session.mi_zoomnatural()


def run_femm(program, directory, timeout):
    executable = femm_executable()
    result = subprocess.run([str(executable), '-run', str(program)], cwd=directory,
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-1500:])
    return result.stdout


def run_script(directory, name, body, timeout):
    program = directory / (name + '.py')
    program.write_text('from femm import *\n' + body, encoding='utf-8')
    return run_femm(program, directory, timeout)


def solve_models(directory, models, times):
    body = 'import json\n'
    body += f'for index, path in enumerate({[model.as_posix() for model in models]!r}):\n'
    body += (
        '    opendocument(path)\n'
        '    mi_analyze()\n'
        '    mi_loadsolution()\n'
        '    mo_groupselectblock(1)\n'
        '    torque = mo_blockintegral(22)\n'
        '    ia, _, la = mo_getcircuitproperties("Phase_A")\n'
        '    ib, _, lb = mo_getcircuitproperties("Phase_B")\n'
        '    ic, _, lc = mo_getcircuitproperties("Phase_C")\n'
        '    print("POSITION " + json.dumps([index, torque, ia, ib, ic, la, lb, lc, mo_numelements()]))\n'
        '    mo_close()\n'
        '    mi_close()\n'
    )
    output = run_script(directory, 'solve', body, max(120, 45 * len(models)))
    values = [json.loads(line.removeprefix('POSITION ')) for line in output.splitlines()
              if line.startswith('POSITION ')]
    if len(values) != len(models):
        raise RuntimeError(f'FEMM completed {len(values)}/{len(models)} positions. {output[-1000:]}')
    return waveform_rows(values, times)


def waveform_rows(values, times):
    keys = ('index', 'torque_nm', 'ia', 'ib', 'ic', 'lambda_a', 'lambda_b', 'lambda_c',
            'mesh_elements', 'time_s')
    return [dict(zip(keys, (*row, float(time)), strict=True))
            for row, time in zip(values, times, strict=True)]


def solve_models_visible(gui, models, times):
    """Run the same per-position analysis and integrals in the visible worker."""
    session = gui.session
    session._sock.settimeout(120)
    values = []
    for index, path in enumerate(models):
        try:
            session.opendocument(path.as_posix())
            session.mi_zoomnatural()
            session.mi_analyze()
            session.mi_loadsolution()
            session.mo_groupselectblock(1)
            torque = session.mo_blockintegral(22)
            ia, _, la = session.mo_getcircuitproperties('Phase_A')
            ib, _, lb = session.mo_getcircuitproperties('Phase_B')
            ic, _, lc = session.mo_getcircuitproperties('Phase_C')
            values.append((index, torque, ia, ib, ic, la, lb, lc, session.mo_numelements()))
            session.mo_close()
            session.mi_close()
        except Exception as error:
            raise RuntimeError(f'Visible FEMM failed at position {index + 1}: {error}') from error
    return waveform_rows(values, times)


def solve_cycle(directory, models, times):
    count = min(4, len(models))
    with ThreadPoolExecutor(max_workers=count) as pool:
        tasks = []
        for start in range(count):
            worker = directory / f'worker_{start}'
            worker.mkdir()
            tasks.append(pool.submit(solve_models, worker, models[start::count], times[start::count]))
        rows = sorted((row for task in tasks for row in task.result()), key=lambda row: row['time_s'])
    for index, row in enumerate(rows):
        row['index'] = index
    return rows


def rotate_xy(x, y, angle):
    return x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle)


class FemModel:
    """Edit the native FEMM 5 model while retaining its original lines and arcs."""

    sections = ('NumPoints', 'NumSegments', 'NumArcSegments', 'NumHoles', 'NumBlockLabels')

    def __init__(self, path):
        content = path.read_text(encoding='latin-1')
        self.header = content[:content.index('[NumPoints]')]
        self.geometry = {}
        for section in self.sections:
            match = re.search(rf'^\[{section}\]\s*=\s*(\d+)\n', content, re.M)
            self.geometry[section] = [line.split() for line in
                                      content[match.end():].splitlines()[:int(match[1])]]

    def write(self, path, angle=0.0, moving_band=None, currents=None):
        header = self.header
        if currents is not None:
            values = iter(currents)
            header = re.sub(r'(<TotalAmps_re>\s*=\s*)[^\n]+',
                            lambda match: match[1] + repr(next(values)), header)
        lines = [header.rstrip('\n')]
        for name, rows in self.geometry.items():
            lines.append(f'[{name}] = {len(rows)}')
            for row in rows:
                if moving_band is not None and name in ('NumPoints', 'NumBlockLabels'):
                    x, y = map(float, row[:2])
                    moving = (moving_band[0] < math.hypot(x, y) < moving_band[1]
                              if name == 'NumPoints' else row[6] == '1')
                    if moving:
                        row = [*map(repr, rotate_xy(x, y, angle)), *row[2:]]
                        if name == 'NumBlockLabels':
                            row[5] = repr(float(row[5]) + math.degrees(angle))
                lines.append('\t'.join(row))
        path.write_text('\n'.join(lines) + '\n', encoding='latin-1')

    def position_models(self, directory, variables, conditions, times):
        margin = float(variables['g'][:-2]) / 2 + 1e-6
        band = (float(variables['Dsin'][:-2]) / 2 + margin,
                float(variables['Dsout'][:-2]) / 2 - margin)
        models = []
        for index, time in enumerate(times):
            angle = math.radians(conditions['initial_rotor_deg'] + 6 * conditions['speed_rpm'] * time)
            phase = 2 * math.pi * conditions['frequency_hz'] * time + math.radians(conditions['current_phase_deg'])
            currents = [math.sqrt(2) * conditions['current_rms_a'] * math.sin(phase + offset)
                        for offset in (0, 2 * math.pi / 3, -2 * math.pi / 3)]
            path = directory / f'position_{index:02}.fem'
            self.write(path, angle, band, currents)
            models.append(path)
        return models
