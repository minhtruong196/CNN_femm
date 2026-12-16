"""NGNet and OPT tooth-domain parameters shared by the FEMM workflow."""
import math
import re
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon
from shapely.ops import unary_union


def parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    if hasattr(geometry, 'geoms'):
        return [part for item in geometry.geoms for part in parts(item)]
    return []



def source_values(path, history):
    project = path.read_bytes().decode('latin1')
    designs = project.split("$begin 'Maxwell2DModel'")[1:]
    text = next((design for design in designs if re.search(r"(?m)^\s*Name='VM_6_28'\s*$",
                                                            design[:500])), '')
    if any(term not in text for term in history):
        raise ValueError('Unrecognized VM_6_28 stator CAD history')
    variables = dict(re.findall(r"VariableProp\('([^']+)', '[^']*', '[^']*', '([^']*)'\)", text))

    def value(name, unit=''):
        token = variables[name]
        if not re.fullmatch(r'-?\d+(?:\.\d+)?' + unit, token):
            raise ValueError(f'Unexpected {name} source value {token!r}')
        return float(token.removesuffix(unit)) if unit else float(token)

    if value('Ns') != 6:
        raise ValueError('Source CAD history is expected to contain six teeth per stator')
    return value



@dataclass(frozen=True)
class Tooth:
    object_name: str
    repeats: int
    bore: float
    tip: float
    half_angle: float
    aux_depth: float
    aux_intervals: tuple
    yoke_inner: float
    yoke_outer: float
    trunk_width: float
    gap: float
    frequency_hz: float
    radial_sign: int = 1

    @classmethod
    def read_outer(cls, path):
        # AEDT serialization uses the referenced sector, rectangular trunk and
        # radial auxiliary-slot tools below. Require this construction before
        # interpreting the source parameters as the design envelope.
        history = ('Name=\'Stator_out\'', "ArcAngle='slot_ang_axout/2'",
                   "ArcAngle='slot_ang_axout * k_w_axout / No_axout'",
                   "X='Dsout/2 + slot_d_axout + slot_tipout'",
                   "RotateAngle='slot_ang_axout/2-slot_ang_axout*k_w_axout/No_axout-slot_ang_axout*(1-2*k_w_axout)/(No_axout+1)'",
                   "AngleStr='-(2*slot_ang_axout*k_w_axout/No_axout+slot_ang_axout*(1-2*k_w_axout)/(No_axout+1))'",
                   "XStart='Dsout/2 + slot_d_axout + slot_tipout/2'", "AngleStr='360deg/Ns'")
        value = source_values(path, history)
        if value('No_axout') != 2:
            raise ValueError('Expected two source auxiliary slots on each outer tooth')
        bore = value('Dsout', 'mm') / 2
        aux_depth = value('slot_d_axout', 'mm')
        span = value('slot_ang_axout', 'deg')
        ratio = value('k_w_axout')
        aux_half_width = span * ratio / 2
        center = span / 2 - aux_half_width - span * (1 - 2 * ratio) / 3
        outer = value('Dsout_out', 'mm') / 2
        return cls('Stator_out', 6, bore, bore + aux_depth + value('slot_tipout', 'mm'), span / 2,
                   aux_depth, ((-center - aux_half_width, -center + aux_half_width),
                               (center - aux_half_width, center + aux_half_width)),
                   outer - value('sta_yoke_thickout', 'mm'), outer,
                   value('slot_thickout', 'mm'), value('g', 'mm'), value('fs', 'Hz'))


    @classmethod
    def read_inner(cls, path):
        history = ("Name='stator_in'", "ArcAngle='slot_ang_axin'",
                   "ArcAngle='slot_ang_axin*k_w_axin / No_axin'", "ArcAngle='slot_ang_axin*k_w_axin'",
                   "X='Dsin/2 - slot_d_axin - slot_tipin'", "X='tip_rotate_xin'",
                   "Radius='Dshaft/2 + sta_yoke_thickin'")
        value = source_values(path, history)
        if value('No_axin') != 1 or value('slot_tip_angin', 'deg') != 0:
            raise ValueError('Expected the source inner tooth with its one radial auxiliary slot and straight shoulder')
        bore = value('Dsin', 'mm') / 2
        shaft = value('Dshaft', 'mm') / 2
        aux_depth = value('slot_d_axin', 'mm')
        half_angle = value('slot_ang_axin', 'deg')
        aux_angle = half_angle * value('k_w_axin')
        shoulder_x = bore - aux_depth - value('slot_tipin', 'mm')
        # The full angular span starts at the intersection with the shoulder.
        root = shoulder_x / math.cos(math.radians(half_angle))
        return cls('stator_in', 6, bore, root, half_angle, aux_depth, ((-aux_angle, aux_angle),),
                   shaft, shaft + value('sta_yoke_thickin', 'mm'), value('slot_thickin', 'mm'),
                   value('g', 'mm'), value('fs', 'Hz'), radial_sign=-1)


    @property
    def depth(self):
        return abs(self.tip - self.bore)


    @property
    def half_width(self):
        return math.radians(self.half_angle) * (self.bore + self.tip) / 2


    def xy(self, points):
        points = np.asarray(points)
        theta = points[:, 0] * math.radians(self.half_angle) / self.half_width
        radius = self.bore + self.radial_sign * points[:, 1]
        return np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))



class NGNet:
    def __init__(self, tooth, basis_shape, mesh_pitch_mm=0.35):
        self.tooth = tooth
        self.basis_shape = basis_shape
        self.mesh_pitch_mm = mesh_pitch_mm
        width = tooth.half_width
        circumferential, radial = basis_shape
        if min(basis_shape) < 2:
            raise ValueError('The NGNet needs at least two independent centers in each direction')
        pitch = np.array([2 * width / (circumferential - 1), tooth.depth / (radial - 1)])
        if not 0 < mesh_pitch_mm <= min(pitch) / 4:
            raise ValueError('The design mesh must resolve both directions of the basis')

        def axis(a, b, pitch):
            return np.linspace(a, b, math.ceil((b - a) / pitch) + 1)

        def grid(x, y):
            return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)

        self.centers = grid(np.linspace(-width, width, circumferential), np.linspace(0, tooth.depth, radial))
        # The extra row provides a through-cut at the bore. Its field is copied
        # from the boundary, and the cutter never touches the motion-band circle.
        x = axis(-width, width, mesh_pitch_mm)
        y = np.r_[[-tooth.gap / 3], axis(0, tooth.depth, mesh_pitch_mm)]
        self.nodes = grid(x, y)
        query = self.nodes.copy()
        query[:, 1] = np.maximum(query[:, 1], 0)
        sigma = 0.49 * pitch
        gaussian = np.exp(-0.5 * cdist(query / sigma, self.centers / sigma, 'sqeuclidean'))
        self.basis = gaussian / gaussian.sum(axis=1, keepdims=True)
        corner = np.arange(len(self.nodes)).reshape(len(y), len(x))[:-1, :-1].ravel()
        self.triangles = np.vstack([np.column_stack([corner, corner + 1, corner + len(x) + 1]),
                                    np.column_stack([corner, corner + len(x) + 1, corner + len(x)])])


    def air(self, weights):
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(self.centers),) or not np.isfinite(weights).all():
            raise ValueError('Invalid NGNet weights')
        field = self.basis @ weights
        values = field[self.triangles]
        polygons = []
        for vert, val in zip(self.nodes[self.triangles[values.min(axis=1) < 0]], values[values.min(axis=1) < 0]):
            output = []
            for i, a in enumerate(vert):
                j = (i + 1) % 3
                if val[i] <= 0:
                    output.append(a)
                if val[i] * val[j] < 0:
                    # Compute a shared edge intersection in a consistent order.
                    low, high = (i, j) if val[i] < val[j] else (j, i)
                    t = val[low] / (val[low] - val[high])
                    output.append(vert[low] + t * (vert[high] - vert[low]))
            if len(output) >= 3:
                polygons.append(Polygon(np.round(output, 9)))
        contour = unary_union(polygons).simplify(0.035, preserve_topology=True)
        # Densify in polar coordinates before mapping to Cartesian coordinates.
        contour = shapely.segmentize(contour, 0.45)
        return unary_union([Polygon(self.tooth.xy(p.exterior.coords),
                                    [self.tooth.xy(h.coords) for h in p.interiors]) for p in parts(contour)])
