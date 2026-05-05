import os
import itk
import numpy as np

# input files
cl_path = "/media/NAS01/Airwaydata/ALL/cl/Airway_0438.nii.gz"
gt_path = "/media/NAS01/Airwaydata/ALL/gt/Airway_0438.nii.gz"

# output path
output_dir = "/media/ssd/wsy/Fuzzy/Lung_Mask/cl/"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "Airway_0438.nii.gz")

# read images
cl_img = itk.imread(cl_path)
gt_img = itk.imread(gt_path)

# convert to numpy
cl_arr = itk.array_view_from_image(cl_img)
gt_arr = itk.array_view_from_image(gt_img)

# check shape consistency
if cl_arr.shape != gt_arr.shape:
    raise ValueError("Input images have different shapes!")

# voxel-wise addition
sum_arr = cl_arr + gt_arr

# convert back to itk image
out_img = itk.image_view_from_array(sum_arr)

# preserve metadata from one reference image
out_img.SetSpacing(cl_img.GetSpacing())
out_img.SetOrigin(cl_img.GetOrigin())
out_img.SetDirection(cl_img.GetDirection())

# save result
itk.imwrite(out_img, output_path)

print("Saved result to:", output_path)