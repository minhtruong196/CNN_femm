"""V2 design domains and material geometry, independent of the FEMM solver."""

from dataclasses import dataclass, replace
import math

import numpy as np
from shapely import set_precision, union_all
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from femm_ga_model import load_opt_inputs
from ga_optimizer import INNER_CENTERS, OUTER_CENTERS
from ngnet import NGNet, Tooth, parts
from run_femm_dxf_check import read_dxf, section_faces
from run_femm_to_test import SOURCE


GRID_MM = 1e-7
MIN_PM_SIDE_MM = 0.8
PM_CLEARANCE_MM = 0.2
DEFAULT_MAX_PM = 3
PM_GENES = 7


def annular_sector(radii, start, stop):
    low, high = radii
    angles = np.radians(np.linspace(start, stop, math.ceil((stop - start) / 0.1) + 1))
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    return Polygon(np.vstack((high * unit, low * unit[::-1])))


@dataclass(frozen=True)
class Magnet:
    shape: Polygon
    magnetization_deg: float

    def rotated(self, angle):
        return Magnet(rotate(self.shape, angle, origin=(0, 0)), (self.magnetization_deg + angle) % 360)


@dataclass(frozen=True)
class Topology:
    air: BaseGeometry
    steel: BaseGeometry
    magnets: tuple[Magnet, ...]
    blocked_pm: int

    def materials(self):
        return {'Air': self.air, 'Steel': self.steel, 'PM': union_all([pm.shape for pm in self.magnets])}

    def rotated(self, angle):
        return Topology(rotate(self.air, angle, origin=(0, 0)), rotate(self.steel, angle, origin=(0, 0)),
                        tuple(pm.rotated(angle) for pm in self.magnets), self.blocked_pm)


class StatorDomain:
    def __init__(self, tooth, original_centers, max_pm):
        self.tooth = tooth
        self.max_pm = max_pm
        self.sector_angle = 360 / tooth.repeats
        self.half_angle = self.sector_angle / 2
        self.radii = tuple(sorted((tooth.bore, tooth.tip)))
        self.original = annular_sector(self.radii, -tooth.half_angle, tooth.half_angle)
        self.envelope = set_precision(annular_sector(self.radii, -self.half_angle, self.half_angle), GRID_MM)
        left_opening = annular_sector(self.radii, -self.half_angle, -tooth.half_angle)
        right_opening = annular_sector(self.radii, tooth.half_angle, self.half_angle)
        self.half_slots = (left_opening, right_opening)
        # Extend contour support slightly across the radial and angular cut lines
        # so the final clipping polygon defines the material boundary.
        padded = replace(tooth, half_angle=self.half_angle + 0.15, tip=tooth.tip + 0.05 * tooth.radial_sign)
        columns, rows = original_centers
        columns = 1 + math.ceil((columns - 1) * padded.half_width / tooth.half_width)
        self.net = NGNet(padded, (columns, rows))
        self.basis_count = len(self.net.centers)
        self.gene_count = self.basis_count + PM_GENES * max_pm

    def decode(self, genes):
        genes = np.asarray(genes, dtype=float)
        if genes.shape != (self.gene_count,) or not np.isfinite(genes).all() or np.any(abs(genes) > 1):
            raise ValueError('Expected normalized finite V2 genes within [-1, 1]')
        magnets = []
        blocked = 0
        for primitive in genes[self.basis_count:].reshape(-1, PM_GENES):
            if primitive[0] <= 0:
                continue
            magnet = self._magnet((primitive[1:] + 1) / 2)
            if any(magnet.shape.distance(installed.shape) < PM_CLEARANCE_MM for installed in magnets):
                blocked += 1
                continue
            magnets.append(magnet)
        pm_area = set_precision(union_all([pm.shape for pm in magnets]), GRID_MM)
        available = self.envelope.difference(pm_area)
        cut = set_precision(self.net.air(genes[:self.basis_count]), GRID_MM)
        air = available.intersection(cut)
        steel = available.difference(air)
        return Topology(air, steel, tuple(magnets), blocked)

    def _magnet(self, genes):
        u, depth, width, length, angle, magnetization = genes
        width = MIN_PM_SIDE_MM + width * (0.48 * self.tooth.depth - MIN_PM_SIDE_MM)
        length = MIN_PM_SIDE_MM + length * (0.78 * self.tooth.depth - MIN_PM_SIDE_MM)
        inset = math.hypot(width, length) / 2 + PM_CLEARANCE_MM
        start = self.tooth.bore + self.tooth.radial_sign * inset
        radius = start + self.tooth.radial_sign * depth * (self.tooth.depth - 2 * inset)
        theta_limit = math.radians(self.half_angle) - math.asin(inset / radius)
        theta = (2 * u - 1) * theta_limit
        rect = rotate(box(-length / 2, -width / 2, length / 2, width / 2), angle * 360)
        rect = translate(rect, xoff=radius * math.cos(theta), yoff=radius * math.sin(theta))
        if not self.envelope.covers(rect):
            raise ValueError('PM rectangle escaped its design domain')
        return Magnet(rect, (360 * magnetization) % 360)


class V2Geometry:
    def __init__(self, max_pm=DEFAULT_MAX_PM):
        if max_pm < 0:
            raise ValueError('Maximum PM count must be non-negative')
        inputs = load_opt_inputs()
        faces = section_faces(read_dxf(SOURCE)[1])
        self.depth_mm = inputs['operating_conditions']['depth_mm']
        self.gap_mm = float(inputs['geometry']['g'][:-2])
        self.rotor = union_all([faces[layer][0] for layer in range(2, 30)])
        self.rotor_pm = union_all([faces[layer][0] for layer in range(55, 83)])
        self.shaft = faces[0][0]
        self.stators = {'outer': faces[42][1], 'inner': faces[1][0]}
        self.windings = {name: union_all([faces[layer][0] for layer in layers])
                         for name, layers in (('outer', range(43, 55)), ('inner', range(30, 42)))}
        self.domains = {name: StatorDomain(Tooth(**inputs['tooth_heads'][name]), centers, max_pm)
                        for name, centers in (('outer', OUTER_CENTERS), ('inner', INNER_CENTERS))}
        self.gene_count = sum(domain.gene_count for domain in self.domains.values())
        self.domain_rings = {name: union_all([rotate(domain.envelope, k * domain.sector_angle, origin=(0, 0))
                                            for k in range(domain.tooth.repeats)])
                             for name, domain in self.domains.items()}
        self.fixed_steel = {name: self.stators[name].difference(envelope)
                            for name, envelope in self.domain_rings.items()}

    @property
    def rotor_pm_volume_cm3(self):
        return self.rotor_pm.area * self.depth_mm / 1000

    def random_genes(self, rng):
        return rng.uniform(-1, 1, self.gene_count)

    def decode(self, genes):
        if len(genes) != self.gene_count:
            raise ValueError(f'Expected {self.gene_count} V2 genes')
        outer = self.domains['outer'].gene_count
        return {'outer': self.domains['outer'].decode(genes[:outer]),
                'inner': self.domains['inner'].decode(genes[outer:])}

    def replicate(self, topology):
        return {name: [topology[name].rotated(k * domain.sector_angle) for k in range(domain.tooth.repeats)]
                for name, domain in self.domains.items()}

    def material_summary(self, topology):
        return {name: {'air_regions': len(parts(item.air)), 'steel_regions': len(parts(item.steel)),
                       'pm_regions': len(item.magnets), 'pm_overlap_rejections': item.blocked_pm,
                       'installed_pm_count': len(item.magnets) * self.domains[name].tooth.repeats,
                       'pm_volume_cm3': (sum(pm.shape.area for pm in item.magnets)
                                         * self.domains[name].tooth.repeats * self.depth_mm / 1000)}
                for name, item in topology.items()}
