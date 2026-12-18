"""OP1 air/steel domains with independent alternating tooth heads."""

from dataclasses import asdict
import math

from matplotlib.colors import to_rgba
import numpy as np
from shapely import union_all
from shapely.affinity import rotate

import v3_pipeline
from femm_v2_geometry import StatorDomain, V2Geometry, annular_sector
from ga_optimizer import INNER_CENTERS, OUTER_CENTERS
from ngnet import NGNet, parts
from run_femm_v2_geometry import COLORS, draw, figure, legend, paint_motor


DOMAIN_COLORS = {'outer_A': '#36a89d', 'outer_B': '#ebb04e',
                 'inner_A': '#8274bc', 'inner_B': '#e37e83'}
AREA_TOL_MM2 = 0.002


class OP1Geometry(V2Geometry):
    def __init__(self, simulation):
        faces = simulation.faces
        self.depth_mm = simulation.conditions['depth_mm']
        self.gap_mm = float(simulation.variables['g'][:-2])
        self.rotor = union_all([faces[layer][0] for layer in range(2, 30)])
        self.rotor_pm = union_all([faces[layer][0] for layer in range(55, 83)])
        self.shaft = faces[0][0]
        self.stators = {'outer': faces[42][1], 'inner': faces[1][0]}
        self.windings = {name: union_all([faces[layer][0] for layer in layers])
                         for name, layers in (('outer', range(43, 55)), ('inner', range(30, 42)))}
        self.independent_domains = {}
        for name, net, original_centers, basis_shape in zip(
                ('outer', 'inner'), simulation.nets, (OUTER_CENTERS, INNER_CENTERS),
                ((11, 4), (10, 4)), strict=True):
            for letter in ('A', 'B'):
                domain = StatorDomain(net.tooth, original_centers, max_pm=0)
                # Refine the circumferential basis of the larger outer tooth
                # while retaining V2's expanded envelope and padded field support.
                if domain.net.basis_shape != basis_shape:
                    domain.net = NGNet(domain.net.tooth, basis_shape)
                    domain.basis_count = domain.gene_count = len(domain.net.centers)
                self.independent_domains[f'{name}_{letter}'] = domain
        # NativeEdges expects one reference sector per stator and six ordered copies.
        self.domains = {name: self.independent_domains[f'{name}_A'] for name in self.stators}
        self.gene_count = sum(domain.basis_count for domain in self.independent_domains.values())
        self.domain_rings = {name: union_all([shape for _, _, shape in self.sectors(name)])
                             for name in self.stators}
        self.fixed_steel = {name: self.stators[name].difference(ring)
                            for name, ring in self.domain_rings.items()}

    def sectors(self, name):
        for k in range(6):
            key = f'{name}_{"AB"[k % 2]}'
            angle = 60 * k
            yield key, angle, rotate(self.independent_domains[key].envelope, angle, origin=(0, 0))

    def decode(self, genes):
        genes = np.asarray(genes, dtype=float)
        if genes.shape != (self.gene_count,):
            raise ValueError(f'Expected {self.gene_count} independent OP1 weights')
        topology = {}
        offset = 0
        for name, domain in self.independent_domains.items():
            end = offset + domain.basis_count
            topology[name] = domain.decode(genes[offset:end])
            offset = end
        return topology

    def replicate(self, topology):
        return {name: [topology[key].rotated(angle) for key, angle, _ in self.sectors(name)]
                for name in self.stators}

    def material_summary(self, topology):
        return {name: {'air_regions': len(parts(item.air)), 'steel_regions': len(parts(item.steel)),
                       'pm_regions': 0, 'pm_overlap_rejections': 0,
                       'installed_pm_count': 0, 'pm_volume_cm3': 0.0}
                for name, item in topology.items()}

    def geometry_report(self):
        details = {}
        offset = 0
        for name, domain in self.independent_domains.items():
            end = offset + domain.basis_count
            columns, rows = domain.net.basis_shape
            first_center = 0 if name.endswith('_A') else 60
            details[name] = dict(basis_shape=[columns, rows], weights=domain.basis_count,
                                 weight_slice=[offset, end], repeats=3,
                                 first_center_deg=first_center,
                                 replica_center_deg=[first_center + 120 * k for k in range(3)],
                                 half_angle_deg=domain.half_angle,
                                 original_half_angle_deg=domain.tooth.half_angle,
                                 gaussian_support_half_angle_deg=domain.net.tooth.half_angle,
                                 radii_mm=list(domain.radii), area_mm2=domain.envelope.area,
                                 half_slot_areas_mm2=[slot.area for slot in domain.half_slots],
                                 gaussian_pitch_mm=[2 * domain.net.tooth.half_width / (columns - 1),
                                                    domain.net.tooth.depth / (rows - 1)])
            offset = end
        checks = {}
        for name, domain in self.domains.items():
            sectors = [shape for _, _, shape in self.sectors(name)]
            ring = self.domain_rings[name]
            overlap = max(0.0, sum(shape.area for shape in sectors) - ring.area)
            expected = annular_sector(domain.radii, -30, 330)
            gap = expected.difference(ring).area
            winding = ring.intersection(self.windings[name]).area
            rotor = ring.intersection(self.rotor.union(self.rotor_pm)).area
            if max(overlap, gap, winding, rotor) > AREA_TOL_MM2:
                raise ValueError(f'OP1 {name} design envelope does not partition the radial band safely: '
                                 f'{overlap=}, {gap=}, {winding=}, {rotor=}')
            checks[name] = dict(overlap_mm2=overlap, gap_mm2=gap,
                                winding_overlap_mm2=winding, rotor_overlap_mm2=rotor)
        return dict(design='VM_6_29', design_variables=self.gene_count, independent_centers=self.gene_count,
                    pattern='A-B-A-B-A-B', domains=details, geometry_checks=checks)


def paint_original(ax, motor, rotor_angle):
    paint_motor(ax, motor, rotor_angle)
    for shape in motor.stators.values():
        draw(ax, shape, COLORS['Fixed stator steel'], '#425461', 0.3, order=2)


def paint_sector(ax, motor, key, angle, *, show_slots=False, full_motor=False):
    domain = motor.independent_domains[key]
    primary = angle < 120
    color = DOMAIN_COLORS[key]
    draw(ax, rotate(domain.envelope, angle, origin=(0, 0)), to_rgba(color, 0.48 if primary else 0.13),
         '#203746', 1.5 if primary else 0.8, 'solid' if primary else 'dashed', order=3)
    if show_slots:
        for slot in domain.half_slots:
            draw(ax, rotate(slot, angle, origin=(0, 0)), to_rgba('#fff0ad', 0.7), '#885918', 0.9, order=4)
        draw(ax, rotate(domain.original, angle, origin=(0, 0)), 'none', '#304a84', 1.2, 'dashed', 5)

    theta = math.radians(angle)
    direction = np.array([math.cos(theta), math.sin(theta)])
    if primary:
        # Only the original A/B domains evaluate an NGNet field. Their copies
        # receive rotated topology, so no Gaussian centers are drawn on copies.
        rotation = np.array([[direction[0], -direction[1]], [direction[1], direction[0]]])
        centers = domain.net.tooth.xy(domain.net.centers) @ rotation.T
        ax.scatter(*centers.T, s=11 if full_motor else 17, marker='o' if key.endswith('_A') else 's',
                   facecolor='#122b39', edgecolor='white', linewidth=0.35, zorder=8)
        axis = np.outer(domain.radii, direction)
        ax.plot(*axis.T, color='#263442', lw=0.9, linestyle='--', zorder=6)
        center = (sum(domain.radii) / 2) * direction
        ax.scatter(*center, s=55 if full_motor else 85, marker='+', color='#c23d2d', linewidths=1.6, zorder=9)

    if full_motor:
        label_radius = domain.radii[1] + 4.7 if key.startswith('outer') else domain.radii[0] - 4.2
    else:
        label_radius = domain.radii[1] + 8.5 if key.startswith('outer') else domain.radii[0] - 6.5
    label = (f'{key[-1]}{angle // 120}' if full_motor else
             f'{key[-1]} · {domain.basis_count}\n{angle}°')
    ax.text(*(label_radius * direction), label, ha='center', va='center', fontweight='bold',
            fontsize=9 if full_motor else 10, color='#142d38', zorder=10,
            bbox=dict(boxstyle='round,pad=0.22', facecolor=to_rgba(color, 0.84),
                      edgecolor='#203746', linewidth=0.65))


def export_domains(simulation, output):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from ga_checkpoint import write_json

    motor = simulation.motor
    report = motor.geometry_report()
    report.update(ga=asdict(simulation.config), baseline=vars(simulation.baseline), rotor_cycle_deg=simulation.rotor_cycle_deg,
                  rotor_step_deg=simulation.rotor_cycle_deg / len(simulation.times), positions=len(simulation.times))
    output.mkdir(parents=True, exist_ok=True)
    rotor_angle = simulation.conditions['initial_rotor_deg']
    keys = ['Fixed stator steel', 'Winding', 'Rotor steel', 'Rotor PM', 'Air gaps', 'Shaft']

    fig = figure((9, 9), 'OP1 | Original VM_6_29 geometry')
    ax = fig.subplots()
    paint_original(ax, motor, rotor_angle)
    ax.set(xlim=(-72, 72), ylim=(-72, 72))
    legend(fig, keys)
    fig.savefig(output / 'original_op1.png', dpi=165)

    center_handles = [Line2D([], [], marker='o', color='none', markerfacecolor='#122b39',
                             markeredgecolor='white', markersize=6, label='A Gaussian center / weight'),
                      Line2D([], [], marker='s', color='none', markerfacecolor='#122b39',
                             markeredgecolor='white', markersize=6, label='B Gaussian center / weight'),
                      Line2D([], [], marker='+', color='#c23d2d', linestyle='none', markersize=9,
                             label='Design domain center'),
                      Line2D([], [], color='#263442', linestyle='--', label='Tooth centerline')]
    fig = figure((14, 8), f'OP1 V3 | Optimize only two consecutive tooth domains per stator\n'
                          f'Four independent Gaussian grids · {motor.gene_count} weights')
    for ax, name in zip(fig.subplots(1, 2), motor.domains, strict=True):
        paint_original(ax, motor, rotor_angle)
        pair = list(motor.sectors(name))[:2]
        for key, angle, _ in pair:
            paint_sector(ax, motor, key, angle, show_slots=True)
        xmin, ymin, xmax, ymax = union_all([shape for _, _, shape in pair]).bounds
        domain = motor.domains[name]
        columns, rows = domain.net.basis_shape
        ax.set(xlim=(xmin - 7, xmax + 15), ylim=(ymin - 6, ymax + 12),
               title=f'{name.title()} stator | A and B · {columns} × {rows} centers each')
    fig.legend(handles=[*center_handles, Patch(facecolor='#fff0ad', edgecolor='#885918', label='Included half-slot'),
                        Line2D([], [], color='#304a84', linestyle='--', label='Original tooth-head boundary')],
               loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(output / 'independent_domains.png', dpi=165)

    fig = figure((12, 7), 'OP1 V3 | Adjacent half-slots meet at the slot centerline')
    for ax, name in zip(fig.subplots(1, 2), motor.domains, strict=True):
        paint_original(ax, motor, rotor_angle)
        for key, angle, _ in list(motor.sectors(name))[:2]:
            paint_sector(ax, motor, key, angle, show_slots=True)
        low, high = motor.domains[name].radii
        seam = np.outer([low, high], [math.cos(math.pi / 6), math.sin(math.pi / 6)])
        ax.plot(*seam.T, color='#263442', lw=2, zorder=7, label='Common slot centerline')
        ax.legend(loc='upper right', fontsize=9)
        xmin, ymin, xmax, ymax = union_all([shape for _, _, shape in list(motor.sectors(name))[:2]]).bounds
        ax.set(xlim=(xmin - 5, xmax + 15), ylim=(ymin - 4, ymax + 12), title=f'{name.title()} A and B')
    fig.legend(handles=[*center_handles, Patch(facecolor='#fff0ad', edgecolor='#885918', label='Included half-slot opening')],
               loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(output / 'half_slot_openings.png', dpi=165)

    fig = figure((10, 10.4), 'OP1 V3 | NGNet on A0 and B0, geometry copied to other teeth\n'
                            f'{motor.gene_count} Gaussian centers · A–B pattern repeated 3 times')
    ax = fig.subplots()
    paint_original(ax, motor, rotor_angle)
    for name in motor.domains:
        for key, angle, _ in motor.sectors(name):
            paint_sector(ax, motor, key, angle, full_motor=True)
    ax.set(xlim=(-72, 72), ylim=(-72, 72))
    fig.legend(handles=[*center_handles[:3],
                        Patch(facecolor='none', edgecolor='#203746', linewidth=1.5, label='A0, B0: NGNet domains'),
                        Patch(facecolor='none', edgecolor='#203746', linestyle='--', label='A1, B1, A2, B2: copied geometry')],
               loc='outside lower center', ncols=3, frameon=False, fontsize=9)
    fig.savefig(output / 'full_motor_domains.png', dpi=165)

    fig = figure((12, 7.5), 'OP1 V3 | Four independent NGNet center grids before replication')
    for ax, (key, domain) in zip(fig.subplots(2, 2).flat, motor.independent_domains.items(), strict=True):
        net = domain.net
        scale = (net.tooth.bore + net.tooth.tip) / 2
        theta = np.degrees(net.centers[:, 0] / scale)
        depth = net.centers[:, 1]
        ax.add_patch(Rectangle((-30, 0), 60, domain.tooth.depth,
                               facecolor=to_rgba(DOMAIN_COLORS[key], 0.24), edgecolor='#203746'))
        for left, right in ((-30, -domain.tooth.half_angle), (domain.tooth.half_angle, 30)):
            ax.add_patch(Rectangle((left, 0), right - left, domain.tooth.depth,
                                   facecolor=to_rgba('#fff0ad', 0.8), edgecolor='#885918', linewidth=0.6))
        ax.scatter(theta, depth, marker='o' if key.endswith('_A') else 's', s=32,
                   facecolor='#122b39', edgecolor='white', linewidth=0.4, zorder=5)
        ax.scatter(0, domain.tooth.depth / 2, marker='+', color='#c23d2d', s=85, zorder=6)
        ax.set(xlim=(-34, 34), ylim=(-0.6, domain.tooth.depth + 0.6),
               xlabel='Angle relative to tooth center (deg)', ylabel='Depth from air gap (mm)',
               title=f'{key.replace("_", " ").title()} · {net.basis_shape[0]} × {net.basis_shape[1]} = {domain.basis_count} weights')
        ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
    fig.legend(handles=[*center_handles[:3], Patch(facecolor='#fff0ad', label='Included half-slot')],
               loc='outside lower center', ncols=4, frameon=False)
    fig.savefig(output / 'ngnet_centers_local.png', dpi=165)
    write_json(output / 'geometry_report.json', report)
