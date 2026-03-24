import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.feature import canny
from utils import create_line, create_mask

# load the input image
img = imread('road.jpg', as_gray = True)

# run Canny edge detector to find edge points
edges = canny(img)

H,W = img.shape # Height and width of the image taken as input for creating the mask

# create a mask for ROI by calling create_mask
mask = create_mask(H, W)

# extract edge points in ROI by multipling edge map with the mask
roi = edges * mask

### fill in the rest of the code

# perform Hough transform

theta = np.deg2rad(np.arange(-70, 70)) # Assume maximum theta can be between the mentioned  range.

diag_len = int(np.ceil(np.sqrt(H**2 + W**2)))
# Assume the maximum possible rho is equal to the diagonal of the image.
rhos = np.arange(-diag_len,diag_len +1)

accumulator = np.zeros((len(rhos),len(theta)),dtype=int)

# Voting is carried out for all the possible edges detected above != 0
ys,xs = np.nonzero(roi)


for x,y in zip(xs,ys):
        # rho = x* np.cos(theta) + y*np.sin(theta)
        rho_idx =np.round(x* np.cos(theta) + y*np.sin(theta)).astype(int) + diag_len
        accumulator[rho_idx, np.arange(len(theta))] += 1


# find the right lane by finding the peak in hough space
rho1_idx, theta1_idx = np.unravel_index(np.argmax(accumulator), accumulator.shape)
rho1 = rhos[rho1_idx]
theta1 = theta[theta1_idx]

# zero out the values in accumulator around the neighborhood of the peak

accumulator_cpy = accumulator.copy()
rho_neighborhood = 80
theta_neighborhood = 40

r_min = max(0, rho1_idx - rho_neighborhood)
r_max = min(accumulator_cpy.shape[0], rho1_idx + rho_neighborhood+1)
t_min = max(0, theta1_idx - theta_neighborhood)
t_max = min(accumulator_cpy.shape[1], theta1_idx + theta_neighborhood+1)

accumulator_cpy[r_min:r_max, t_min:t_max] = 0



# find the left lane by finding the peak in hough space

rho2_idx, theta2_idx = np.unravel_index(np.argmax(accumulator_cpy), accumulator_cpy.shape)
rho2 = rhos[rho2_idx]
theta2 = theta[theta2_idx]

l1 = create_line(rho1, theta1, img)
l2 = create_line(rho2, theta2, img)

# plot the results

# Image 1 showing the edges identified using the canny edge detector
plt.figure (figsize=(10, 10))
plt.imshow(edges, cmap='gray')
plt.title('Edges')
plt.axis('off')
plt.show() 

plt.figure (figsize=(10, 10))
plt.imshow(mask, cmap='gray')
plt.title('Mask')
plt.axis('off')
plt.show()

plt.figure (figsize=(10, 10))
plt.imshow(roi, cmap='gray')
plt.title('Edges in ROI')
plt.axis('off')
plt.show()

plt.figure(figsize=(10, 6))
plt.imshow(img, cmap='gray')
plt.plot(l1[0], l1[1], color='dodgerblue', linewidth=3)
plt.plot(l2[0], l2[1], color='orange', linewidth=3)
plt.axis('off')
plt.show()
