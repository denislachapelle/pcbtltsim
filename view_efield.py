"""Run with pvpython to create a ParaView state for this PCB's E field."""
from pathlib import Path
from paraview.simple import *

root = Path(__file__).resolve().parent
reader = PVDReader(registrationName="PCB fields", FileName=str(
    root / "out/ParaView/pcbtltsimp_fc/pcbtltsimp_fc.pvd"))
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
time = float(reader.TimestepValues[-1])
scene.AnimationTime = time
reader.UpdatePipeline(time)

# A plane halfway through the dielectric exposes the field under the trace.
section = Slice(registrationName="E field inside dielectric", Input=reader)
section.SliceType = "Plane"
section.SliceType.Origin = [0.0, 0.0, 0.350e-3 + 1.6e-3 / 2]
section.SliceType.Normal = [0.0, 0.0, 1.0]
section.UpdatePipeline(time)
view = GetActiveViewOrCreate("RenderView")
view.ViewSize = [1400, 700]
view.ViewTime = time
view.Background = [0.12, 0.14, 0.18]
display = Show(section, view)
display.Representation = "Surface"
ColorBy(display, ("POINTS", "E", "Magnitude"))
display.RescaleTransferFunctionToDataRange(True, False)
display.SetScalarBarVisibility(view, True)
lut = GetColorTransferFunction("E")
lut.ApplyPreset("Viridis (matplotlib)", True)
legend = GetScalarBar(lut, view)
legend.Title = "Electric field |E| (V/m)"
legend.ComponentTitle = ""
Hide(reader, view)
SetActiveSource(section)
view.CameraPosition = [0.0, 0.0, 1.0]
view.CameraFocalPoint = [0.0, 0.0, 0.00115]
view.CameraViewUp = [0.0, 1.0, 0.0]
view.CameraParallelProjection = 1
view.ResetCamera()
Render()
SaveState(str(root / "efield.pvsm"))
SaveScreenshot(str(root / "efield.png"), view, ImageResolution=[1400, 700])
print("Saved efield.pvsm and efield.png at time", time)
print("Slice E magnitude range:", section.PointData["E"].GetRange(-1))
