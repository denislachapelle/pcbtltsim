# DL260606
# 3D PCB model with one signal trace over a ground plane.
# Creates physical groups for MFEM/Gmsh post-processing:
#   volumes:  trace, ground, dielectric, air
#   surfaces: air, trace_left, trace_right, ground_left, ground_right.
#
# The origin is at the front, left, 0,0,0
import gmsh
import sys

def set_volume_mesh_size(volume_tags, size):
    f = gmsh.model.mesh.field.add("Constant")
    gmsh.model.mesh.field.setNumbers(f, "VolumesList", volume_tags)
    gmsh.model.mesh.field.setNumber(f, "VIn", size)
    return f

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


def set_surface_mesh_size(surface_tags, size):
    for surface in surface_tags:
        points = gmsh.model.getBoundary([(2, surface)], False, False, True)
        gmsh.model.mesh.setSize(points, size)


gmsh.initialize()
gmsh.model.add("single_trace_pcb_3d")

# Geometry dimensions in meters.
dielectric_width = 7.0e-3
dielectric_length = 12.0e-2
dielectric_thickness = 1.6e-3
trace_width = 1.0e-3
stub_length = 2.0e-2
port_thickness = trace_width
trace_length = dielectric_length + 2 *port_thickness
copper_thickness = 0.5e-3



air_margin_top = 0.5e-2
air_margin_bottom = 0.5e-2
air_margin_side = 0.15e-2

# Keep the original board width under the through trace and add a local strip
# of the same width beneath the stub.
main_ymin = -dielectric_width / 2
main_ymax = dielectric_width / 2
stub_support_ymax = stub_length + dielectric_width / 2

port_gap = 1e-3


# Coordinate convention:
#   
# x = trace length
# y = board width
# z = stack height
#   ground plane bottom touches z = 0
ground_z0 = 0.0
dielectric_z0 = ground_z0 + copper_thickness
trace_z0 = dielectric_z0 + dielectric_thickness

main_air_ymin = main_ymin - air_margin_side
main_air_ymax = main_ymax + air_margin_side
main_air_width = main_air_ymax - main_air_ymin
stub_air_xmin = -dielectric_width / 2 - air_margin_side
stub_air_xmax = dielectric_width / 2 + air_margin_side
stub_air_ymax = stub_support_ymax + air_margin_side
air_length = dielectric_length + 2 * air_margin_side
air_height = air_margin_bottom + copper_thickness + dielectric_thickness + copper_thickness + air_margin_top

air_z0 = -air_margin_bottom

air = add_centered_box(0, 0, ground_z0 - air_margin_bottom, air_length, main_air_width, air_height)
air_stub = gmsh.model.occ.addBox(
    stub_air_xmin,
    0.0,
    ground_z0 - air_margin_bottom,
    stub_air_xmax - stub_air_xmin,
    stub_air_ymax,
    air_height,
)
air_entities, _ = gmsh.model.occ.fuse([(3, air)], [(3, air_stub)])
air = next(tag for dim, tag in air_entities if dim == 3)
dielectric = add_centered_box(0.0, 0.0, dielectric_z0, dielectric_length, dielectric_width, dielectric_thickness)
dielectric_stub_support = gmsh.model.occ.addBox(
    -dielectric_width / 2,
    0.0,
    dielectric_z0,
    dielectric_width,
    stub_support_ymax,
    dielectric_thickness,
)
dielectric_entities, _ = gmsh.model.occ.fuse(
    [(3, dielectric)], [(3, dielectric_stub_support)]
)
dielectric = next(tag for dim, tag in dielectric_entities if dim == 3)

ground = add_centered_box(0.0, 0.0, ground_z0, dielectric_length + 2 * port_thickness, dielectric_width, copper_thickness)
ground_stub_support = gmsh.model.occ.addBox(
    -dielectric_width / 2,
    0.0,
    ground_z0,
    dielectric_width,
    stub_support_ymax,
    copper_thickness,
)
ground_entities, _ = gmsh.model.occ.fuse(
    [(3, ground)], [(3, ground_stub_support)]
)
ground = next(tag for dim, tag in ground_entities if dim == 3)
trace = add_centered_box(0.0, 0.0, trace_z0, trace_length, trace_width, copper_thickness)
# The branch overlaps the main trace by half its width.  Its open face is at
# y=stub_length, so its electrical centerline length is exactly 2 cm.
stub = gmsh.model.occ.addBox(
    -trace_width / 2,
    -trace_width / 2,
    trace_z0,
    trace_width,
    stub_length + trace_width / 2,
    copper_thickness,
)
trace_entities, _ = gmsh.model.occ.fuse([(3, trace)], [(3, stub)])
trace = next(tag for dim, tag in trace_entities if dim == 3)
source_port = add_centered_box(-trace_length/2 + port_thickness/2, 0.0, dielectric_z0, port_thickness, trace_width, dielectric_thickness)
load_port = add_centered_box(trace_length/2 - port_thickness/2, 0.0, dielectric_z0, port_thickness, trace_width, dielectric_thickness)
plane_vin = add_plane(-trace_length/2+port_gap, trace_width, 2*copper_thickness + dielectric_thickness)
plane_vout = add_plane(trace_length/2-port_gap/2, trace_width, 2*copper_thickness + dielectric_thickness)

# Fragment all boxes to make conforming interfaces between regions.
objects = [(3, air)]
tools = [(3, dielectric), (3, ground), (3, trace), (3, source_port), (3, load_port), (2, plane_vin), (2, plane_vout)]
_, fragment_map = gmsh.model.occ.fragment(objects, tools)
gmsh.model.occ.synchronize()



dielectric_volumes = mapped_volumes(fragment_map, 1)
ground_volumes = mapped_volumes(fragment_map, 2)
trace_volumes = mapped_volumes(fragment_map, 3)
source_port_volumes = mapped_volumes(fragment_map, 4)
load_port_volumes = mapped_volumes(fragment_map, 5)
plane_vin = mapped_surfaces(fragment_map, 6)
plane_vout = mapped_surfaces(fragment_map, 7)

dielectric_volumes = sorted(
    set(mapped_volumes(fragment_map, 1))
    - set(source_port_volumes)
    - set(load_port_volumes)
)

assert set(dielectric_volumes).isdisjoint(load_port_volumes)
assert set(dielectric_volumes).isdisjoint(source_port_volumes)

all_volumes = [tag for _, tag in gmsh.model.getEntities(3)]
solid_volumes = set(dielectric_volumes + ground_volumes + trace_volumes + source_port_volumes + load_port_volumes)
air_volumes = [tag for tag in all_volumes if tag not in solid_volumes]



# Color all volumes
gmsh.model.setColor([(3, v) for v in dielectric_volumes], 255, 0, 0, 255)     # Red
gmsh.model.setColor([(3, v) for v in ground_volumes], 200, 200, 200, 255)     # Gray
gmsh.model.setColor([(3, v) for v in trace_volumes], 255, 165, 0, 255)        # Orange
gmsh.model.setColor([(3, v) for v in air_volumes], 0, 0, 255, 255)            # Blue
gmsh.model.setColor([(3, v) for v in source_port_volumes], 0, 255, 0, 255)    # Green
gmsh.model.setColor([(3, v) for v in load_port_volumes], 0, 255, 0, 255)      # Green

if "-nopopup" not in sys.argv:
    gmsh.fltk.run()


air_zminus = surfaces_in_box(-air_length/2, main_air_ymin, ground_z0 - air_margin_bottom,
                        air_length/2, stub_air_ymax, ground_z0 - air_margin_bottom)
assert len(air_zminus) == 1

air_zplus = surfaces_in_box(-air_length/2, main_air_ymin, trace_z0 + copper_thickness + air_margin_top,
                        air_length/2, stub_air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_zplus) == 1

air_xminus = surfaces_in_box(-air_length/2, main_air_ymin, ground_z0 - air_margin_bottom,
                      -air_length/2, main_air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_xminus) == 1

air_xplus = surfaces_in_box(air_length/2, main_air_ymin, ground_z0 - air_margin_bottom,
                       air_length/2, main_air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_xplus) == 1

air_yminus = surfaces_in_box(-air_length/2, main_air_ymin, ground_z0 - air_margin_bottom,
                       air_length/2, main_air_ymin, trace_z0 + copper_thickness + air_margin_top)
assert len(air_yminus) == 1

air_yplus = surfaces_in_box(stub_air_xmin, stub_air_ymax, ground_z0 - air_margin_bottom,
                       stub_air_xmax, stub_air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_yplus) == 1

air_stub_xminus = surfaces_in_box(stub_air_xmin, main_air_ymax, ground_z0 - air_margin_bottom,
                            stub_air_xmin, stub_air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_stub_xminus) == 1

air_stub_xplus = surfaces_in_box(stub_air_xmax, main_air_ymax, ground_z0 - air_margin_bottom,
                           stub_air_xmax, stub_air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_stub_xplus) == 1

trace_left = surfaces_in_box(-trace_length/2, -trace_width/2, trace_z0,
                        -trace_length/2, trace_width/2, trace_z0 + copper_thickness)
assert len(trace_left) == 1

trace_right = surfaces_in_box(trace_length/2, -trace_width/2, trace_z0,
                        trace_length/2, trace_width/2, trace_z0 + copper_thickness)
assert len(trace_right) == 1

ground_left = surfaces_in_box(-dielectric_length/2-port_thickness, main_ymin, ground_z0,
                        -dielectric_length/2-port_thickness, main_ymax, ground_z0 + copper_thickness)
assert len(ground_left) == 1

ground_right = surfaces_in_box(dielectric_length/2+port_thickness, main_ymin, ground_z0,
                        dielectric_length/2+port_thickness, main_ymax, ground_z0 + copper_thickness)
assert len(ground_right) == 1

source_port_top = surfaces_in_box(-dielectric_length/2 - port_thickness, -trace_width/2, trace_z0, -dielectric_length/2, trace_width/2, trace_z0)

load_port_top = surfaces_in_box(dielectric_length/2, -trace_width/2, trace_z0, dielectric_length/2 + port_thickness, trace_width/2, trace_z0)

#dielectric_left = surfaces_in_box(-dielectric_length/2, -dielectric_width/2, dielectric_z0,
#                        -dielectric_length/2, dielectric_width/2, dielectric_z0 + dielectric_thickness)
#breakpoint()
#assert len(dielectric_left) == 1

#dielectric_right = surfaces_in_box(dielectric_length/2, -dielectric_width/2, dielectric_z0,
#                        dielectric_length/2, dielectric_width/2, dielectric_z0 + dielectric_thickness)
#assert len(dielectric_right) == 1   


air_boundary = unique_tags([
    air_zminus,
    air_zplus,
    air_xminus,
    air_xplus,
    air_yminus,
    air_yplus,
    air_stub_xminus,
    air_stub_xplus,
])

gmsh.model.addPhysicalGroup(3, trace_volumes, name="trace")
gmsh.model.addPhysicalGroup(3, ground_volumes, name="ground")
gmsh.model.addPhysicalGroup(3, dielectric_volumes, name="dielectric")
gmsh.model.addPhysicalGroup(3, air_volumes, name="air")
gmsh.model.addPhysicalGroup(2, air_boundary, name="air_boundary")
gmsh.model.addPhysicalGroup(2, trace_left, name="trace_left")
gmsh.model.addPhysicalGroup(2, trace_right, name="trace_right")
gmsh.model.addPhysicalGroup(2, ground_left, name="ground_left")
gmsh.model.addPhysicalGroup(2, ground_right, name="ground_right")
gmsh.model.addPhysicalGroup(3, source_port_volumes, name="source_port")
gmsh.model.addPhysicalGroup(3, load_port_volumes, name="load_port")
gmsh.model.addPhysicalGroup(2, source_port_top, name="source_port_top")
gmsh.model.addPhysicalGroup(2, load_port_top, name="load_port_top")


gmsh.model.addPhysicalGroup(2, plane_vin, name="plane_vin")
gmsh.model.addPhysicalGroup(2, plane_vout, name="plane_vout")

# Mesh sizing: assign coarse regions first, then overwrite shared conductor
# points with the finer copper size.

print("XXXXX")

print("air_volumes:", air_volumes)
print("dielectric_volumes:", dielectric_volumes)
print("ground_volumes:", ground_volumes)
print("trace_volumes:", trace_volumes)
print("source_port_volumes:", source_port_volumes)

print("air_zminus:", air_zminus)
print("air_zplus:", air_zplus)

print("trace_left:", trace_left)
print("ground_left:", ground_left)
#print("dielectric_left:", dielectric_left)
print("air_xminus:", air_xminus)

print("trace_right:", trace_right)
print("ground_right:", ground_right)
#print("dielectric_right:", dielectric_right)
print("air_xplus:", air_xplus)

if "-nopopup" not in sys.argv:
    gmsh.fltk.run()

# #
# # set maximum mesh size objective.
# #
# fields = []
# fields.append(set_volume_mesh_size(trace_volumes, 70e-6))
# #fields.append(set_volume_mesh_size(dielectric_volumes,   1e-3))
# #fields.append(set_volume_mesh_size(air_volumes,   2.0e-3))
# #fields.append(set_volume_mesh_size(ground_volumes,   140e-6))
# fmin = gmsh.model.mesh.field.add("Min")
# gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fields)
# gmsh.model.mesh.field.setAsBackgroundMesh(fmin)

gmsh.option.setNumber("Mesh.Algorithm3D", 1)
gmsh.model.mesh.generate(3)

# MFEM/glvis commonly read MSH 2.2 cleanly.
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write("trace-3.msh")

if "-nopopup" not in sys.argv:
    gmsh.fltk.run()

#gmsh.finalize()
