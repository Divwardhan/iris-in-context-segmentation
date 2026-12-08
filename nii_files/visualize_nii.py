import itk
import vtk

# Path to your NII file
file_path = "D:/python/iris/IRIS/nii_files/1.nii"

# Read the NIfTI image using ITK
image = itk.imread(file_path)

# Convert ITK image to VTK format
vtk_image = itk.vtk_image_from_image(image)

# Create a viewer
viewer = vtk.vtkImageViewer2()
viewer.SetInputData(vtk_image)

# Renderer
renderer = viewer.GetRenderer()
render_window = viewer.GetRenderWindow()
interactor = vtk.vtkRenderWindowInteractor()

viewer.SetupInteractor(interactor)

render_window.Render()
interactor.Start()
