# DL260606
# 3D PCB model with one signal trace over a ground plane.
#
# Usage: python3 trace-2.py [geometry option] [-slot x y] [-nopopup]
#
# Geometry options (default: straight trace centered along the x axis):
#   -90       Bend the trace, ground, dielectric, and air from +x to +y
#             at the origin, forming an L-shaped board.
#   -90fgp    Same 90-degree trace, with ground, dielectric, and air filling
#             their full rectangular footprints.
#   -cut      Implies -90fgp; remove the triangular ground portion beneath
#             the trace bend. Keep the opposite triangle; dielectric and air
#             retain their full rectangles.
#   -u        U-shaped trace with parallel legs at y=0 and y=0.01 m,
#             joined at x=0. Leg spacing is 1 cm center-to-center (a 9 mm
#             edge gap for the default 1 mm trace width). Ground, dielectric,
#             and air cover their full rectangular footprints. Both ports
#             are at the negative-x ends. Cannot combine with -90, -90fgp,
#             or -cut.
#
# Other options:
#   -slot x y Remove a rectangular opening centered at (0, 0) through the
#             ground copper only. x and y are full, positive dimensions in
#             meters. May combine with any geometry option; the remaining
#             ground must be a single volume.
#   -nopopup  Generate the mesh without opening the Gmsh GUI.
#
# Examples:
#   python3 trace-2.py -u
#   python3 trace-2.py -90fgp -slot 0.002 0.004 -nopopup
#   python3 trace-2.py -cut -nopopup
#
# Outputs (written in the current working directory, replacing existing files):
#   trace-2.msh  3D mesh in Gmsh MSH 2.2 format.
#   trace-2.txt  Input/output voltage-plane bounds in meters.
# Physical volume groups: trace, ground, dielectric, air, source_port, load_port.
# Physical surface groups: air_boundary, trace_left, trace_right, ground_left,
#   ground_right, source_port_top, load_port_top, plane_vin, plane_vout.
# Coordinates and dimensions are in meters; ground copper starts at z=0,
# with dielectric and signal trace above it. Dimensions are set below.
import gmsh
import math
import sys
from pathlib import Path

# -90 bends the trace and board from +x to +y at the origin.
# -90fgp keeps the bent trace but fills the board/enclosure bounding rectangles.
# -cut implies -90fgp and removes the triangle beneath the trace bend.
diagonal_cut = "-cut" in sys.argv
full_ground_plane = "-90fgp" in sys.argv or diagonal_cut
bend_90 = "-90" in sys.argv or full_ground_plane
# -u joins two parallel legs at x=0; their centerlines are 1 cm apart.
bend_u = "-u" in sys.argv
u_leg_spacing = 1.0e-2
if bend_u and bend_90:
    sys.exit("Use -u separately from -90, -90fgp, and -cut.")
# Optional centered ground slot: -slot x y (full dimensions in meters).
slot_size = None
if "-slot" in sys.argv:
    slot_index = sys.argv.index("-slot")
    try:
        slot_x, slot_y = map(float, sys.argv[slot_index + 1:slot_index + 3])
    except ValueError:
        sys.exit("Usage: -slot x y (two positive dimensions in meters)")
    if not all(math.isfinite(size) and size > 0 for size in (slot_x, slot_y)):
        sys.exit("Slot dimensions must be finite and positive (in meters).")
    slot_size = (slot_x, slot_y)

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


def add_board_strip(length, width, z0, thickness, fill_rectangle=False):
    """Create a straight strip, square 90-degree bend, or square U-bend."""
    if not bend_90 and not bend_u:
        return add_centered_box(0, 0, z0, length, width, thickness)
    half_length, half_width = length / 2, width / 2
    if bend_u:
        if fill_rectangle or width >= u_leg_spacing:
            return gmsh.model.occ.addBox(-half_length, -half_width, z0,
                                         half_length + half_width,
                                         u_leg_spacing + width, thickness)
        corners = [(-half_length, -half_width), (half_width, -half_width),
                   (half_width, u_leg_spacing + half_width),
                   (-half_length, u_leg_spacing + half_width),
                   (-half_length, u_leg_spacing - half_width),
                   (-half_width, u_leg_spacing - half_width),
                   (-half_width, half_width), (-half_length, half_width)]
    elif fill_rectangle:
        return gmsh.model.occ.addBox(-half_length, -half_width, z0,
                                     half_length + half_width,
                                     half_length + half_width, thickness)
    else:
        corners = [(-half_length, -half_width), (half_width, -half_width),
                   (half_width, half_length), (-half_width, half_length),
                   (-half_width, half_width), (-half_length, half_width)]
    points = [gmsh.model.occ.addPoint(x, y, z0) for x, y in corners]
    lines = [gmsh.model.occ.addLine(points[i], points[(i + 1) % len(points)])
             for i in range(len(points))]
    surface = gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(lines)])
    extruded = gmsh.model.occ.extrude([(2, surface)], 0, 0, thickness)
    return next(tag for dim, tag in extruded if dim == 3)


def output_bounds(xmin, ymin, zmin, xmax, ymax, zmax):
    """Rotate output selections with the outgoing leg."""
    if bend_u:
        return (-xmax, u_leg_spacing - ymax, zmin,
                -xmin, u_leg_spacing - ymin, zmax)
    if bend_90:
        return (-ymax, xmin, zmin, -ymin, xmax, zmax)
    return (xmin, ymin, zmin, xmax, ymax, zmax)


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
dielectric_length = 20.0e-3  # Span between the inner port edges.
dielectric_thickness = 1.6e-3
trace_width = 1.0e-3
port_thickness = trace_width
trace_length = dielectric_length + 2 *port_thickness
# Extend the ground 5 mm beyond the outer edge of each port.
ground_extension = 5.0e-3
ground_length = trace_length + 2 * ground_extension
copper_thickness = 350e-6



air_margin_top = 0.5e-2
air_margin_bottom = 0.5e-2
air_margin_side = 0.15e-2

port_gap = 1e-3


# Coordinate convention:
#   
# x = incoming trace direction (and straight trace length)
# y = board width, or outgoing trace direction with -90
# z = stack height
#   ground plane bottom touches z = 0
ground_z0 = 0.0
dielectric_z0 = ground_z0 + copper_thickness
trace_z0 = dielectric_z0 + dielectric_thickness

air_width = dielectric_width + 2 * air_margin_side
air_length = ground_length + 2 * air_margin_side
air_height = air_margin_bottom + copper_thickness + dielectric_thickness + copper_thickness + air_margin_top

air_z0 = -air_margin_bottom

air_xmin, air_xmax = -air_length/2, air_length/2
air_ymin, air_ymax = -air_width/2, air_width/2
if bend_90:
    air_xmax = dielectric_width/2 + air_margin_side
    air_ymax = air_length/2
elif bend_u:
    air_xmax = air_width/2
    air_ymax = u_leg_spacing + air_width/2

# In U mode, the ground, dielectric, and air fill their bounding rectangles.
air = add_board_strip(air_length, air_width, air_z0, air_height, full_ground_plane or bend_u)
# The dielectric footprint extends to the ground-plane ends.
dielectric = add_board_strip(ground_length, dielectric_width, dielectric_z0, dielectric_thickness, full_ground_plane or bend_u)
ground = add_board_strip(ground_length, dielectric_width, ground_z0, copper_thickness, full_ground_plane or bend_u)

if diagonal_cut:
    # Keep the upper-left triangle. The diagonal joins the lower-left and
    # upper-right corners of the ground's rectangular footprint; the removed
    # lower-right triangle contains the trace bend at (0, 0).
    xmin, xmax = -ground_length / 2, dielectric_width / 2
    ymin, ymax = -dielectric_width / 2, ground_length / 2
    corners = [(xmin, ymin), (xmax, ymin), (xmax, ymax)]
    points = [gmsh.model.occ.addPoint(x, y, ground_z0) for x, y in corners]
    lines = [gmsh.model.occ.addLine(points[i], points[(i + 1) % 3])
             for i in range(3)]
    surface = gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(lines)])
    wedge = [(dim, tag) for dim, tag in
             gmsh.model.occ.extrude([(2, surface)], 0, 0, copper_thickness)
             if dim == 3]
    cut_volumes, _ = gmsh.model.occ.cut([(3, ground)], wedge)
    assert len(cut_volumes) == 1 and cut_volumes[0][0] == 3
    ground = cut_volumes[0][1]

# Optional centered rectangular opening through the ground copper (-slot x y).
if slot_size is not None:
    opening = add_centered_box(0.0, 0.0, ground_z0, *slot_size, copper_thickness)
    cut_volumes, _ = gmsh.model.occ.cut([(3, ground)], [(3, opening)])
    assert len(cut_volumes) == 1 and cut_volumes[0][0] == 3
    ground = cut_volumes[0][1]

trace = add_board_strip(trace_length, trace_width, trace_z0, copper_thickness)
source_port = add_centered_box(-trace_length/2 + port_thickness/2, 0.0, dielectric_z0, port_thickness, trace_width, dielectric_thickness)
load_port = add_centered_box(trace_length/2 - port_thickness/2, 0.0, dielectric_z0, port_thickness, trace_width, dielectric_thickness)
plane_vin = add_plane(-trace_length/2+port_gap, trace_width, 2*copper_thickness + dielectric_thickness)
plane_vout = add_plane(trace_length/2-port_gap, trace_width, 2*copper_thickness + dielectric_thickness)

if bend_90:
    gmsh.model.occ.rotate([(3, load_port), (2, plane_vout)],
                          0, 0, 0, 0, 0, 1, math.pi/2)
elif bend_u:
    gmsh.model.occ.rotate([(3, load_port), (2, plane_vout)],
                          0, 0, 0, 0, 0, 1, math.pi)
    gmsh.model.occ.translate([(3, load_port), (2, plane_vout)],
                             0, u_leg_spacing, 0)

# Fragment all boxes to make conforming interfaces between regions.
objects = [(3, air)]
tools = [(3, dielectric), (3, ground), (3, trace), (3, source_port), (3, load_port), (2, plane_vin), (2, plane_vout)]
if bend_u:
    # Both ground terminals now share one rectangular end face. Partition it
    # midway between the legs so their physical surface groups stay distinct.
    terminal_half = add_plane(-ground_length/2,
                              (u_leg_spacing + dielectric_width)/2,
                              copper_thickness)
    gmsh.model.occ.translate([(2, terminal_half)],
                             0, (u_leg_spacing - dielectric_width)/4, 0)
    tools.append((2, terminal_half))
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


air_zminus = surfaces_in_box(air_xmin, air_ymin, ground_z0 - air_margin_bottom,
                        air_xmax, air_ymax, ground_z0 - air_margin_bottom)
assert len(air_zminus) == 1

air_zplus = surfaces_in_box(air_xmin, air_ymin, trace_z0 + copper_thickness + air_margin_top,
                        air_xmax, air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_zplus) == 1

air_xminus = surfaces_in_box(air_xmin, air_ymin, ground_z0 - air_margin_bottom,
                      air_xmin, air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_xminus) == 1

air_xplus = surfaces_in_box(air_xmax, air_ymin, ground_z0 - air_margin_bottom,
                       air_xmax, air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_xplus) == 1

air_yminus = surfaces_in_box(air_xmin, air_ymin, ground_z0 - air_margin_bottom,
                       air_xmax, air_ymin, trace_z0 + copper_thickness + air_margin_top)
assert len(air_yminus) == 1

air_yplus = surfaces_in_box(air_xmin, air_ymax, ground_z0 - air_margin_bottom,
                       air_xmax, air_ymax, trace_z0 + copper_thickness + air_margin_top)
assert len(air_yplus) == 1

trace_left = surfaces_in_box(-trace_length/2, -trace_width/2, trace_z0,
                        -trace_length/2, trace_width/2, trace_z0 + copper_thickness)
assert len(trace_left) == 1

trace_right = surfaces_in_box(*output_bounds(trace_length/2, -trace_width/2, trace_z0,
                        trace_length/2, trace_width/2, trace_z0 + copper_thickness))
assert len(trace_right) == 1

ground_end_width = ground_length/2 if full_ground_plane else dielectric_width/2
if bend_u:
    ground_end_width = u_leg_spacing/2
ground_left = surfaces_in_box(-ground_length/2, -dielectric_width/2, ground_z0,
                        -ground_length/2, ground_end_width, ground_z0 + copper_thickness)
assert len(ground_left) == 1

ground_right = surfaces_in_box(*output_bounds(ground_length/2, -dielectric_width/2, ground_z0,
                        ground_length/2, ground_end_width, ground_z0 + copper_thickness))
assert len(ground_right) == 1

source_port_top = surfaces_in_box(-dielectric_length/2 - port_thickness, -trace_width/2, trace_z0, -dielectric_length/2, trace_width/2, trace_z0)

load_port_top = surfaces_in_box(*output_bounds(dielectric_length/2, -trace_width/2, trace_z0, dielectric_length/2 + port_thickness, trace_width/2, trace_z0))

#dielectric_left = surfaces_in_box(-dielectric_length/2, -dielectric_width/2, dielectric_z0,
#                        -dielectric_length/2, dielectric_width/2, dielectric_z0 + dielectric_thickness)
#breakpoint()
#assert len(dielectric_left) == 1

#dielectric_right = surfaces_in_box(dielectric_length/2, -dielectric_width/2, dielectric_z0,
#                        dielectric_length/2, dielectric_width/2, dielectric_z0 + dielectric_thickness)
#assert len(dielectric_right) == 1   


air_boundary = unique_tags([air_zminus, air_zplus, air_xminus, air_xplus, air_yminus, air_yplus])
if bend_90 and not full_ground_plane:
    # The L-shaped enclosure has two additional walls inside the bend.
    air_inner_x = surfaces_in_box(-air_width/2, air_width/2, air_z0,
                                 -air_width/2, air_ymax, air_z0 + air_height)
    air_inner_y = surfaces_in_box(air_xmin, air_width/2, air_z0,
                                 -air_width/2, air_width/2, air_z0 + air_height)
    assert len(air_inner_x) == 1 and len(air_inner_y) == 1
    air_boundary = unique_tags([air_boundary, air_inner_x, air_inner_y])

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


if "-nopopup" not in sys.argv:
    gmsh.fltk.run()

# MFEM/glvis commonly read MSH 2.2 cleanly.
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
output_name = Path(__file__).stem
gmsh.write(f"{output_name}.msh")


#gmsh.finalize()

# Write voltage-plane bounds in meters using the defined geometry dimensions.
with open(f"{output_name}.txt", "w", encoding="utf-8") as bounds_file:
    bounds_file.write("# name xm xp ym yp zm zp (meters)\n")
    for name, x in (
        ("plane_vin", -trace_length/2 + port_gap),
        ("plane_vout", trace_length/2 - port_gap),
    ):
        bounds = (x, -trace_width/2, 0.0,
                  x, trace_width/2, 2*copper_thickness + dielectric_thickness)
        if name == "plane_vout":
            bounds = output_bounds(*bounds)
        xm, ym, zm, xp, yp, zp = bounds
        bounds_file.write(
            f"{name} {xm:.12g} {xp:.12g} {ym:.12g} {yp:.12g} {zm:.12g} {zp:.12g}\n"
        )
