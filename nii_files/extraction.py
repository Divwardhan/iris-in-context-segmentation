import SimpleITK as sitk

img = sitk.ReadImage("1.nii")
array = sitk.GetArrayFromImage(img)

print(array)
