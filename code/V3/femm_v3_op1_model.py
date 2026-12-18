"""OP1 inputs and V2 native CAD/solver pipeline for alternating air/steel teeth."""

from dataclasses import replace
import math

from shapely.affinity import rotate

import v3_pipeline
from femm_model import rotate_xy
from femm_v2_model import FemmV2, V2NativeGeometry
from femm_v3_op1_geometry import OP1Geometry
from ga_optimizer import GAConfig
from run_femm_dxf_check import import_model
from run_femm_ga_op1 import FemmOP1, MIN_ANGLE, SOURCE


class OP1NativeGeometry(V2NativeGeometry):
    def __init__(self, template, motor):
        # The validated OP1 stator labels lie in the fixed steel beyond the
        # design bands. Preserve their original material and mesh settings.
        fixed_labels = [row for row in template.geometry['NumBlockLabels']
                        if (row[2], row[6]) == ('2', '0')]
        super().__init__(template, motor)
        self.template.geometry['NumBlockLabels'].extend(fixed_labels)


class FemmV3(FemmOP1, FemmV2):
    """Load the validated OP1 setup and reuse V2 evaluation and worker methods."""

    def __init__(self):
        super().__init__(GAConfig(population_size=180, generations=80))
        self.motor = OP1Geometry(self)
        self.config = replace(self.config, mutation_rate=1 / self.motor.gene_count)
        self.rotor_cycle_deg = 6 * self.conditions['speed_rpm'] / self.conditions['frequency_hz']
        self.verify_rotor_period()

    def verify_rotor_period(self):
        # The stators stay fixed. A complete repeat of the rotor geometry and
        # magnetization with one current period is sufficient for any A/B pattern.
        labels = [(x, y, direction) for x, y, material, _, _, direction, _, moving in self.labels
                  if moving and material == 'Y25']
        if len(labels) != 28 or not math.isclose(self.rotor_cycle_deg, 720 / len(labels), abs_tol=1e-9):
            raise ValueError('Expected one OP1 electrical cycle to span two rotor pole pitches')
        for shape in (self.motor.rotor, self.motor.rotor_pm):
            shifted = rotate(shape, self.rotor_cycle_deg, origin=(0, 0))
            if shape.symmetric_difference(shifted).area > 0.002:
                raise ValueError('OP1 rotor geometry does not repeat over the electrical cycle')
        for x, y, direction in labels:
            a, b = rotate_xy(x, y, math.radians(self.rotor_cycle_deg))
            if not any(math.hypot(a - px, b - py) < 1e-4 and
                       abs(math.remainder(direction + self.rotor_cycle_deg - pd, 360)) < 1e-7
                       for px, py, pd in labels):
                raise ValueError('OP1 rotor PM magnetization does not repeat over the electrical cycle')

    def prepare_geometry(self):
        with self.scratch_directory('femm5_v3_op1_template_') as directory:
            template = import_model(directory, SOURCE, self.labels, self.materials, self.variables,
                                    self.conditions, smart_mesh=False, min_angle=MIN_ANGLE)
        self.native = OP1NativeGeometry(template, self.motor)

    def pm_metrics(self, topology):
        counts = self.motor.material_summary(topology)
        volume = self.motor.rotor_pm_volume_cm3
        return dict(region_counts=counts, rotor_pm_volume_cm3=volume, stator_pm_volume_inner_cm3=0.0,
                    stator_pm_volume_outer_cm3=0.0, total_pm_volume_cm3=volume, installed_stator_pm_count=0)
