"""Export Vernier V2 Stage 1 inspection PNGs without opening FEMM."""

import json
import math

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
import numpy as np
from shapely import orient_polygons, union_all
from shapely.affinity import rotate

import shared_pipeline  # Load the shared FEMM modules from code/V1.
from femm_ga_model import load_baseline
from femm_model import ROOT
from femm_v2_geometry import PM_CLEARANCE_MM, PM_GENES, V2Geometry, annular_sector
from ngnet import parts


OUTPUT = ROOT / 'data' / 'femm5_v2_geometry'
COLORS = {'Fixed stator steel': '#657985', 'Winding': '#bd713c', 'Rotor steel': '#435265',
          'Rotor PM': '#8180b8', 'Air gaps': '#81e4ea', 'Shaft': '#e4e7ed',
          'V2 material envelope': '#bce7d7',
          'Air': '#e5f2ff', 'Steel': '#148575', 'PM': '#e46060'}
V1_COLOR = '#304a84'
SLOT_COLOR = '#ae7023'
AREA_TOL_MM2 = 0.002


def draw(ax, shape, color, edge='none', width=0.65, style='solid', order=1):
    for polygon in parts(orient_polygons(shape)):
        paths = [Path(np.asarray(ring.coords), closed=True) for ring in (polygon.exterior, *polygon.interiors)]
        ax.add_patch(PathPatch(Path.make_compound_path(*paths), facecolor=color, edgecolor=edge,
                               lw=width, ls=style, zorder=order))


def paint_motor(ax, motor, rotor_angle=0):
    for name, domain in motor.domains.items():
        bore = domain.tooth.bore
        other = bore - domain.tooth.radial_sign * motor.gap_mm
        draw(ax, annular_sector(sorted((bore, other)), 0, 360), COLORS['Air gaps'])
        draw(ax, motor.fixed_steel[name], COLORS['Fixed stator steel'])
        draw(ax, motor.windings[name], COLORS['Winding'], '#895733', 0.25)
    for name, shape in (('Shaft', motor.shaft), ('Rotor steel', motor.rotor), ('Rotor PM', motor.rotor_pm)):
        if name != 'Shaft' and rotor_angle:
            shape = rotate(shape, rotor_angle, origin=(0, 0))
        draw(ax, shape, COLORS[name], '#3b4652', 0.25)
    ax.set_aspect('equal')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')


def paint_domain(ax, domain, angle):
    for slot in domain.half_slots:
        draw(ax, rotate(slot, angle, origin=(0, 0)), 'none', SLOT_COLOR, 1, 'dotted', 4)
    draw(ax, rotate(domain.envelope, angle, origin=(0, 0)), COLORS['V2 material envelope'], '#187a65', order=3)
    draw(ax, rotate(domain.original, angle, origin=(0, 0)), 'none', V1_COLOR, 1.05, 'dashed', 5)


def paint_topology(ax, topology):
    draw(ax, topology.air, COLORS['Air'], '#85a5b7', 0.35, order=3)
    draw(ax, topology.steel, COLORS['Steel'], '#095e54', 0.35, order=3)
    for pm in topology.magnets:
        draw(ax, pm.shape, COLORS['PM'], '#9b3737', 0.45, order=4)
        center = np.asarray(pm.shape.centroid.coords[0])
        angle = math.radians(pm.magnetization_deg)
        vector = 1.35 * np.array([math.cos(angle), math.sin(angle)])
        ax.annotate('', xy=center + vector, xytext=center - vector,
                    arrowprops={'arrowstyle': '-|>', 'color': '#243045', 'lw': 1.05,
                                'shrinkA': 0, 'shrinkB': 0}, zorder=6)


def legend(fig, names, domains=False):
    handles = [Patch(facecolor=COLORS[name], label=name) for name in names]
    if domains:
        handles.extend((Line2D([0], [0], color=V1_COLOR, ls='--', label='V1 tooth head'),
                        Line2D([0], [0], color=SLOT_COLOR, ls=':', label='Original half-slot outline')))
    fig.legend(handles=handles, loc='outside lower center', ncols=4, frameon=False, fontsize=9)


def figure(size, title):
    fig = Figure(figsize=size, layout='constrained')
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontsize=15, fontweight='bold')
    return fig


def domain_images(motor):
    keys = ['Fixed stator steel', 'Winding', 'Rotor steel', 'Rotor PM', 'Air gaps',
            'V2 material envelope']
    fig = figure((12, 7), 'Vernier V2 | Independent stator domains')
    for ax, (name, domain) in zip(fig.subplots(1, 2), motor.domains.items(), strict=True):
        paint_motor(ax, motor)
        paint_domain(ax, domain, 0)
        xmin, ymin, xmax, ymax = domain.envelope.bounds
        ax.set(xlim=(xmin - 6, xmax + 7), ylim=(ymin - 5, ymax + 5),
               title=(f'{name.capitalize()} stator  |  {domain.net.basis_shape[0]} × '
                      f'{domain.net.basis_shape[1]} Gaussian basis\n'
                      'Full left and right half-slot openings'))
    legend(fig, keys, domains=True)
    fig.savefig(OUTPUT / 'independent_domains.png', dpi=165)

    fig = figure((9.3, 9.3), 'Vernier V2 | Complete motor and sixfold domain replication')
    ax = fig.subplots()
    paint_motor(ax, motor)
    for domain in motor.domains.values():
        for k in range(domain.tooth.repeats):
            paint_domain(ax, domain, k * domain.sector_angle)
    ax.set(xlim=(-72, 72), ylim=(-72, 72))
    legend(fig, [*keys, 'Shaft'], domains=True)
    fig.savefig(OUTPUT / 'full_motor_domains.png', dpi=165)


def topology_image(motor, examples):
    fig = figure((13, 7.4), 'Vernier V2 | Geometry checks for rectangular stator PMs')
    for ax, (title, topology) in zip(fig.subplots(1, 2), examples, strict=True):
        paint_motor(ax, motor)
        for copies in motor.replicate(topology).values():
            for copy in copies:
                paint_topology(ax, copy)
        summary = motor.material_summary(topology)
        ax.set(xlim=(-72, 72), ylim=(-72, 72),
               title=f"{title}\nInstalled stator PMs  {sum(row['installed_pm_count'] for row in summary.values())}")
    legend(fig, ['Air', 'Steel', 'PM', 'Fixed stator steel', 'Winding',
                 'Rotor PM', 'Air gaps'])
    fig.savefig(OUTPUT / 'representative_topologies.png', dpi=175)

    fig = figure((12, 7), 'Vernier V2 | Magnetization in the two independent domains')
    topology = examples[-1][1]
    summary = motor.material_summary(topology)
    for ax, (name, domain) in zip(fig.subplots(1, 2), motor.domains.items(), strict=True):
        paint_motor(ax, motor)
        paint_topology(ax, topology[name])
        for pm in topology[name].magnets:
            x, y = pm.shape.centroid.coords[0]
            ax.annotate(f'{pm.magnetization_deg:.0f}°', (x, y), xytext=(6, 10), textcoords='offset points',
                        fontsize=9, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85}, zorder=7)
        xmin, ymin, xmax, ymax = domain.envelope.bounds
        row = summary[name]
        ax.set(xlim=(xmin - 4, xmax + 4), ylim=(ymin - 4, ymax + 4),
               title=(f"{name.capitalize()} stator\nAir {row['air_regions']} · Steel {row['steel_regions']} "
                      f"· PM {row['pm_regions']}"))
    legend(fig, ['Air', 'Steel', 'PM', 'Fixed stator steel', 'Winding',
                 'Rotor PM', 'Air gaps'])
    fig.savefig(OUTPUT / 'independent_pm_details.png', dpi=165)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_topology(motor, topology):
    for name, copies in motor.replicate(topology).items():
        domain = motor.domains[name]
        installed = []
        occupied = []
        for k, copy in enumerate(copies):
            angle = domain.sector_angle * k
            envelope = rotate(domain.envelope, angle, origin=(0, 0))
            shapes = copy.materials()
            combined = union_all(list(shapes.values()))
            occupied.append(combined)
            check(combined.symmetric_difference(envelope).area < AREA_TOL_MM2, 'Incomplete material partition')
            check(abs(sum(shape.area for shape in shapes.values()) - combined.area) < AREA_TOL_MM2,
                  'Overlapping materials')
            check(envelope.intersection(motor.windings[name]).area < AREA_TOL_MM2, 'Winding interference')
            check(all(shape.is_valid for shape in shapes.values()), 'Invalid material polygon')
            labels = [(material, polygon.representative_point())
                      for material, shape in shapes.items() for polygon in parts(shape)]
            for material, point in labels:
                check([name for name, shape in shapes.items() if shape.contains(point)] == [material],
                      'Ambiguous CAD material label')
            for pm, original in zip(copy.magnets, topology[name].magnets, strict=True):
                check(len(pm.shape.exterior.coords) == 5 and
                      abs(pm.shape.area - pm.shape.minimum_rotated_rectangle.area) < 1e-8, 'Non-rectangular PM')
                check(envelope.covers(pm.shape) and pm.shape.distance(envelope.boundary) > PM_CLEARANCE_MM - 0.001,
                      'PM clashes with the domain boundary')
                check(all(pm.shape.distance(other) >= PM_CLEARANCE_MM - 1e-8 for other in installed), 'PM clash')
                unrotated = rotate(pm.shape, -angle, origin=(0, 0))
                check(unrotated.symmetric_difference(original.shape).area < 1e-8, 'PM rotation mismatch')
                delta = math.radians(pm.magnetization_deg - original.magnetization_deg - angle)
                check(abs(math.sin(delta)) < 1e-12 and math.cos(delta) > 0, 'Magnetization rotation mismatch')
                installed.append(pm.shape)
        # Every mid-slot seam, including the wrap from sector 5 to sector 0,
        # must cover the radial band within tolerance with no double assignment.
        for k, current in enumerate(occupied):
            following = occupied[(k + 1) % len(occupied)]
            check(current.intersection(following).area < AREA_TOL_MM2, 'Replicated sectors overlap')
            seam = domain.half_angle + k * domain.sector_angle
            strip = annular_sector(domain.radii, seam - 0.1, seam + 0.1)
            check(strip.difference(current.union(following)).area < AREA_TOL_MM2, 'Gap at replicated seam')
        full_ring = annular_sector(domain.radii, -domain.half_angle, 360 - domain.half_angle)
        check(full_ring.symmetric_difference(union_all(occupied)).area < AREA_TOL_MM2,
              'Replicated materials do not cover the complete design band')
        check(motor.domain_rings[name].intersection(motor.rotor.union(motor.rotor_pm)).area < AREA_TOL_MM2,
              'Rotor interference')


def run():
    motor = V2Geometry()
    genes = motor.random_genes(np.random.default_rng(628))
    examples = []
    # Explicit placements exercise the decoder for visualization only.
    placements = np.array([[1, -0.65, -0.1, 0.4, 0.3, -0.79, -0.75],
                           [1, 0, 0.25, -0.05, 0.15, -0.4, 0.17],
                           [1, 0.7, 0, 0.15, 0.2, 0.3, 0.7]])
    verified_counts = []
    for count in range(len(placements) + 1):
        offset = 0
        for domain in motor.domains.values():
            primitives = genes[offset + domain.basis_count:offset + domain.gene_count].reshape(-1, PM_GENES)
            primitives[:] = placements
            primitives[count:, 0] = -1
            offset += domain.gene_count
        topology = motor.decode(genes)
        check(all(len(item.magnets) == count for item in topology.values()), 'PM activation mismatch')
        verify_topology(motor, topology)
        verified_counts.append(count)
        if count in (0, len(placements)):
            examples.append((f'{count} stator PMs per independent domain', topology))
    # Also test the production random initializer and a colliding PM pair.
    rng = np.random.default_rng(629)
    for _ in range(6):
        verify_topology(motor, motor.decode(motor.random_genes(rng)))
    for domain in motor.domains.values():
        for weight, material in ((-1, 'Air'), (1, 'Steel')):
            uniform = np.full(domain.gene_count, -1.0)
            uniform[:domain.basis_count] = weight
            shape = domain.decode(uniform).materials()[material]
            check(all(slot.difference(shape).area < AREA_TOL_MM2 for slot in domain.half_slots),
                  f'A complete half-slot opening could not be assigned to {material}')
    outer = motor.domains['outer']
    duplicate = np.zeros(outer.gene_count)
    duplicate[outer.basis_count:].reshape(-1, PM_GENES)[:2] = placements[0]
    collision = outer.decode(duplicate)
    check(len(collision.magnets) == 1 and collision.blocked_pm == 1, 'PM overlap handling mismatch')

    baseline = load_baseline()
    report = dict(stage=1, femm_invoked=False, verified_pm_counts_per_domain=verified_counts,
                  random_geometries_checked=6, checked_pm_overlap_rejection=True,
                  checked_all_replication_seams=True, checked_full_half_slots_air_and_steel=True,
                  fixed_slot_opening=False,
                  magnetization_reference='global xy plane, counterclockwise from +x',
                  baseline={'torque_nm': baseline.torque, 'power_factor': baseline.power_factor,
                            'rotor_pm_volume_cm3': motor.rotor_pm_volume_cm3,
                            'torque_per_total_pm_nm_cm3': baseline.torque / motor.rotor_pm_volume_cm3},
                  total_design_variables=motor.gene_count,
                  domains={name: dict(v1_half_angle_deg=domain.tooth.half_angle,
                                      v2_half_angle_deg=domain.half_angle,
                                      gaussian_basis=list(domain.net.basis_shape),
                                      gaussian_count=domain.basis_count,
                                      pm_genes=PM_GENES * domain.max_pm,
                                      design_variables=domain.gene_count)
                           for name, domain in motor.domains.items()},
                  examples={title: motor.material_summary(topology) for title, topology in examples})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    domain_images(motor)
    topology_image(motor, examples)
    (OUTPUT / 'geometry_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Stage 1 geometry checks passed. {motor.gene_count} design variables. Outputs: {OUTPUT}')


if __name__ == '__main__':
    run()
