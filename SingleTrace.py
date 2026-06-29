# DL260605
# 3D PCB model with one signal trace over a ground plane.
# Creates physical groups for MFEM/Gmsh post-processing:
#   volumes:  trace, ground, dielectric, air
#   surfaces: exterior, trace_surfaces, ground_surfaces, trace_port_1, trace_port_2

import gmsh
import sys


def add_centered_box(cx, cy, z0, dx, dy, dz):
    """Create an OCC box centered in x/y and starting at z0."""
    return gmsh.model.occ.addBox(cx - dx / 2, cy - dy / 2, z0, dx, dy, dz)


def mapped_volumes(fragment_map, input_index):
    return [tag for dim, tag in fragment_map[input_index] if dim == 3]


def surfaces_in_box(xmin, ymin, zmin, xmax, ymax, zmax, eps=1.0e-9):
    entities = gmsh.model.getEntitiesInBoundingBox(
        xmin - eps,
        ymin - eps,
        zmin - eps,
        xmax + eps,
        ymax + eps,
        zmax + eps,
        2,
    )
    return [tag for _, tag in entities]


def volume_boundary_surfaces(volume_tags):
    boundary = gmsh.model.getBoundary([(3, v) for v in volume_tags], False, False, False)
    return sorted({tag for dim, tag in boundary if dim == 2})


def unique_tags(tag_lists):
    return sorted({tag for tags in tag_lists for tag in tags})


def set_volume_mesh_size(volume_tags, size):
    for volume in volume_tags:
        points = gmsh.model.getBoundary([(3, volume)], False, False, True)
        gmsh.model.mesh.setSize(points, size)


gmsh.initialize()
gmsh.model.add("single_trace_pcb_3d")

# Geometry dimensions in meters.
board_width = 10.0e-3
board_length = 20.0e-3
substrate_height = 1.6e-3
trace_width = 1.0e-3
trace_length = board_length
copper_thickness = 35.0e-6

air_margin_x = 3.0e-3
air_margin_y = 3.0e-3
air_margin_top = 4.0e-3
air_margin_bottom = 1.0e-3

# Mesh sizes. Tighten lc_copper if you need more elements through copper.
lc_air = 1.5e-3
lc_dielectric = 0.8e-3
lc_copper = 0.25e-3

# Coordinate convention:
#   x = board width
#   y = trace length
#   z = stack height
#   ground plane bottom touches z = 0
ground_z0 = 0.0
dielectric_z0 = ground_z0 + copper_thickness
trace_z0 = dielectric_z0 + substrate_height

air_width = board_width + 2 * air_margin_x
air_length = board_length + 2 * air_margin_y
air_height = copper_thickness + substrate_height + copper_thickness + air_margin_top + air_margin_bottom
air_z0 = -air_margin_bottom

air = add_centered_box(0.0, 0.0, air_z0, air_width, air_length, air_height)
dielectric = add_centered_box(0.0, 0.0, dielectric_z0, board_width, board_length, substrate_height)
ground = add_centered_box(0.0, 0.0, ground_z0, board_width, board_length, copper_thickness)
trace = add_centered_box(0.0, 0.0, trace_z0, trace_width, trace_length, copper_thickness)

# Fragment all boxes to make conforming interfaces between regions.
objects = [(3, air)]
tools = [(3, dielectric), (3, ground), (3, trace)]
_, fragment_map = gmsh.model.occ.fragment(objects, tools)
gmsh.model.occ.synchronize()

dielectric_volumes = mapped_volumes(fragment_map, 1)
ground_volumes = mapped_volumes(fragment_map, 2)
trace_volumes = mapped_volumes(fragment_map, 3)

all_volumes = [tag for _, tag in gmsh.model.getEntities(3)]
solid_volumes = set(dielectric_volumes + ground_volumes + trace_volumes)
air_volumes = [tag for tag in all_volumes if tag not in solid_volumes]

eps = 1.0e-9
exterior_surfaces = unique_tags(
    [
        surfaces_in_box(-air_width / 2, -air_length / 2, air_z0, -air_width / 2, air_length / 2, air_z0 + air_height, eps),
        surfaces_in_box(air_width / 2, -air_length / 2, air_z0, air_width / 2, air_length / 2, air_z0 + air_height, eps),
        surfaces_in_box(-air_width / 2, -air_length / 2, air_z0, air_width / 2, -air_length / 2, air_z0 + air_height, eps),
        surfaces_in_box(-air_width / 2, air_length / 2, air_z0, air_width / 2, air_length / 2, air_z0 + air_height, eps),
        surfaces_in_box(-air_width / 2, -air_length / 2, air_z0, air_width / 2, air_length / 2, air_z0, eps),
        surfaces_in_box(-air_width / 2, -air_length / 2, air_z0 + air_height, air_width / 2, air_length / 2, air_z0 + air_height, eps),
    ]
)
trace_boundary_surfaces = volume_boundary_surfaces(trace_volumes)
ground_boundary_surfaces = volume_boundary_surfaces(ground_volumes)
trace_port_1 = surfaces_in_box(
    -trace_width / 2,
    -trace_length / 2,
    trace_z0,
    trace_width / 2,
    -trace_length / 2,
    trace_z0 + copper_thickness,
    eps,
)
trace_port_2 = surfaces_in_box(
    -trace_width / 2,
    trace_length / 2,
    trace_z0,
    trace_width / 2,
    trace_length / 2,
    trace_z0 + copper_thickness,
    eps,
)

# Physical volume groups.
gmsh.model.addPhysicalGroup(3, trace_volumes, 1, name="trace")
gmsh.model.addPhysicalGroup(3, ground_volumes, 2, name="ground")
gmsh.model.addPhysicalGroup(3, dielectric_volumes, 3, name="dielectric")
gmsh.model.addPhysicalGroup(3, air_volumes, 4, name="air")

# Physical surface groups.
gmsh.model.addPhysicalGroup(2, exterior_surfaces, 10, name="exterior")
gmsh.model.addPhysicalGroup(2, trace_boundary_surfaces, 11, name="trace_surfaces")
gmsh.model.addPhysicalGroup(2, ground_boundary_surfaces, 12, name="ground_surfaces")
gmsh.model.addPhysicalGroup(2, trace_port_1, 13, name="trace_port_1")
gmsh.model.addPhysicalGroup(2, trace_port_2, 14, name="trace_port_2")

# Mesh sizing: assign coarse regions first, then overwrite shared conductor
# points with the finer copper size.
set_volume_mesh_size(air_volumes, lc_air)
set_volume_mesh_size(dielectric_volumes, lc_dielectric)
set_volume_mesh_size(ground_volumes, lc_copper)
set_volume_mesh_size(trace_volumes, lc_copper)

gmsh.option.setNumber("Mesh.Algorithm3D", 1)
gmsh.model.mesh.generate(3)

# MFEM/glvis commonly read MSH 2.2 cleanly.
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write("single_trace_pcb_3d.msh")

if "-nopopup" not in sys.argv:
    gmsh.fltk.run()

gmsh.finalize()
