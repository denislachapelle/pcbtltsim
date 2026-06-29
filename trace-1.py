# DL260606
# 3D PCB model with one signal trace over a ground plane.
# Creates physical groups for MFEM/Gmsh post-processing:
#   volumes:  trace, ground, dielectric, air
#   surfaces: air, trace_left, trace_right, ground_left, ground_right.
#
# The origin is at the front, left, 0,0,0
import gmsh
import sys

def add_plane(x, width, height):
    """Create a plane surface between the given bounding box coordinates."""
    p1 = gmsh.model.occ.addPoint(x, -width/2, 0)
    p2 = gmsh.model.occ.addPoint(x, width/2, 0)
    p3 = gmsh.model.occ.addPoint(x, width/2, height)
    p4 = gmsh.model.occ.addPoint(x, -width/2, height)
    l1 = gmsh.model.occ.addLine(p1, p2)
    l2 = gmsh.model.occ.addLine(p2, p3)
    l3 = gmsh.model.occ.addLine(p3, p4)
    l4 = gmsh.model.occ.addLine(p4, p1)
    cl = gmsh.model.occ.addCurveLoop([l1, l2, l3, l4])
    return gmsh.model.occ.addPlaneSurface([cl])


def add_centered_box(cx, cy, z0, dx, dy, dz):
    """Create an OCC box centered in x/y and starting at z0."""
    return gmsh.model.occ.addBox(cx - dx / 2, cy - dy / 2, z0, dx, dy, dz)


def mapped_surfaces(fragment_map, input_index):
    tags = []
    for dim, tag in fragment_map[input_index]:
        if dim == 2:
            tags.append(tag)
    return tags


def mapped_volumes(fragment_map, input_index):
    tags = []
    for dim, tag in fragment_map[input_index]:
        if dim == 3:
            tags.append(tag)
    return tags



def surfaces_in_box(xmin, ymin, zmin, xmax, ymax, zmax, eps=1.0e-5):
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

def set_surface_mesh_size(surface_tags, size):
    for surface in surface_tags:
        points = gmsh.model.getBoundary([(2, surface)], False, False, True)
        gmsh.model.mesh.setSize(points, size)


gmsh.initialize()
gmsh.model.add("single_trace_pcb_3d")

# Geometry dimensions in meters.
board_width = 1.0e-2
board_length = 12.0e-2
dielectric_thickness = 1.6e-3
trace_width = 1.0e-3
trace_length = board_length
copper_thickness = 35.0e-6

air_margin_top = 2e-3  #0.5e-2
air_margin_bottom = 2e-3 #0.5e-2
air_margin_side = 2e-3 #0.5e-2

port_gap = 1e-2


# Coordinate convention:
#   
# x = trace length
# y = board width
# z = stack height
#   ground plane bottom touches z = 0
ground_z0 = 0.0
dielectric_z0 = ground_z0 + copper_thickness
trace_z0 = dielectric_z0 + dielectric_thickness

air_width = board_width + 2 * air_margin_side
air_length = board_length
air_height = copper_thickness + dielectric_thickness + copper_thickness + air_margin_top

air_z0 = -air_margin_bottom

air = add_centered_box(0, 0, ground_z0 - air_margin_bottom, air_length, air_width, air_height + air_margin_bottom)
dielectric = add_centered_box(0.0, 0.0, dielectric_z0, board_length, board_width, dielectric_thickness)
ground = add_centered_box(0.0, 0.0, ground_z0, board_length, board_width, copper_thickness)
trace = add_centered_box(0.0, 0.0, trace_z0, trace_length, trace_width, copper_thickness)
plane_vin = add_plane(-trace_length/2+port_gap, trace_width, 2*copper_thickness + dielectric_thickness)
plane_vout = add_plane(trace_length/2-port_gap, trace_width, 2*copper_thickness + dielectric_thickness)

# Fragment all boxes to make conforming interfaces between regions.
objects = [(3, air)]
tools = [(3, dielectric), (3, ground), (3, trace), (2, plane_vin), (2, plane_vout)]
_, fragment_map = gmsh.model.occ.fragment(objects, tools)
gmsh.model.occ.synchronize()


dielectric_volumes = mapped_volumes(fragment_map, 1)
ground_volumes = mapped_volumes(fragment_map, 2)
trace_volumes = mapped_volumes(fragment_map, 3)
plane_vin = mapped_surfaces(fragment_map, 4)
plane_vout = mapped_surfaces(fragment_map, 5)

all_volumes = [tag for _, tag in gmsh.model.getEntities(3)]
solid_volumes = set(dielectric_volumes + ground_volumes + trace_volumes)
air_volumes = [tag for tag in all_volumes if tag not in solid_volumes]



air_bottom = surfaces_in_box(-air_length/2, -air_width/2, ground_z0 - air_margin_bottom,
                        air_length/2, air_width/2, ground_z0 - air_margin_bottom)
assert len(air_bottom) == 1

air_top = surfaces_in_box(-air_length/2, -air_width/2, trace_z0 + copper_thickness + air_margin_top,
                        air_length/2, air_width/2, trace_z0 + copper_thickness + air_margin_top)
assert len(air_top) == 1

all_left = surfaces_in_box(-board_length/2, -board_width/2-air_margin_side, ground_z0-air_margin_bottom,
                        -board_length/2, board_width/2+air_margin_side, trace_z0 + copper_thickness+air_margin_top)
assert len(all_left) == 4

all_right = surfaces_in_box(board_length/2, -board_width/2-air_margin_side, ground_z0-air_margin_bottom,
                        board_length/2, board_width/2+air_margin_side, trace_z0 + copper_thickness+air_margin_top)
assert len(all_right) == 4

trace_left = surfaces_in_box(-trace_length/2, -trace_width/2, trace_z0,
                        -trace_length/2, trace_width/2, trace_z0 + copper_thickness)
assert len(trace_left) == 1

trace_right = surfaces_in_box(trace_length/2, -trace_width/2, trace_z0,
                        trace_length/2, trace_width/2, trace_z0 + copper_thickness)
assert len(trace_right) == 1

ground_left = surfaces_in_box(-board_length/2, -board_width/2, ground_z0,
                        -board_length/2, board_width/2, ground_z0 + copper_thickness)
assert len(ground_left) == 1

ground_right = surfaces_in_box(board_length/2, -board_width/2, ground_z0,
                        board_length/2, board_width/2, ground_z0 + copper_thickness)
assert len(ground_right) == 1

dielectric_left = surfaces_in_box(-board_length/2, -board_width/2, dielectric_z0,
                        -board_length/2, board_width/2, dielectric_z0 + dielectric_thickness)
assert len(dielectric_left) == 1

dielectric_right = surfaces_in_box(board_length/2, -board_width/2, dielectric_z0,
                        board_length/2, board_width/2, dielectric_z0 + dielectric_thickness)
assert len(dielectric_right) == 1   

air_left = [x for x in all_left if x not in trace_left and x not in ground_left and x not in dielectric_left]
assert len(air_left) == 1

air_right = [x for x in all_right if x not in trace_right and x not in ground_right and x not in dielectric_right]
assert len(air_right) == 1



air_boundary = unique_tags([air_bottom, air_top, air_left, air_right])

gmsh.model.addPhysicalGroup(3, trace_volumes, name="trace")
gmsh.model.addPhysicalGroup(3, ground_volumes, name="ground")
gmsh.model.addPhysicalGroup(3, dielectric_volumes, name="dielectric")
gmsh.model.addPhysicalGroup(3, air_volumes, name="air")
gmsh.model.addPhysicalGroup(2, air_boundary, name="air_boundary")
gmsh.model.addPhysicalGroup(2, trace_left, name="trace_left")
gmsh.model.addPhysicalGroup(2, trace_right, name="trace_right")
gmsh.model.addPhysicalGroup(2, ground_left, name="ground_left")
gmsh.model.addPhysicalGroup(2, ground_right, name="ground_right")
gmsh.model.addPhysicalGroup(2, plane_vin, name="plane_vin")
gmsh.model.addPhysicalGroup(2, plane_vout, name="plane_vout")

# Mesh sizing: assign coarse regions first, then overwrite shared conductor
# points with the finer copper size.

print("XXXXX")

print("air_volumes:", air_volumes)
print("dielectric_volumes:", dielectric_volumes)
print("ground_volumes:", ground_volumes)
print("trace_volumes:", trace_volumes)

print("air_bottom:", air_bottom)
print("air_top:", air_top)

print("all_left:", all_left)
print("trace_left:", trace_left)
print("ground_left:", ground_left)
print("dielectric_left:", dielectric_left)
print("air_left:", air_left)

print("all_right:", all_right)
print("trace_right:", trace_right)
print("ground_right:", ground_right)
print("dielectric_right:", dielectric_right)
print("air_right:", air_right)



gmsh.option.setNumber("Mesh.Algorithm3D", 1)
gmsh.model.mesh.generate(3)

# MFEM/glvis commonly read MSH 2.2 cleanly.
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write("trace-1.msh")

if "-nopopup" not in sys.argv:
    gmsh.fltk.run()

#gmsh.finalize()
