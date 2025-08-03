from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import cv2 as cv


def adjust_brightness(image, contrast, brightness):
    image = np.int16(image)
    image = image * (contrast/127+1) - contrast + brightness
    image = np.clip(image, 0, 255)
    image = np.uint8(image)
    return image

def outline_color(image, color):
    # convert to hsv colorspace
    hsv = cv.cvtColor(image, cv.COLOR_RGB2HSV)

    hsv_color = cv.cvtColor(np.reshape(color, (1,1,3)).astype('uint8'), cv.COLOR_RGB2HSV)
    hsv_color = np.reshape(hsv_color, (3,))
    # find the colors within the boundaries
    mask = cv.inRange(hsv, hsv_color, hsv_color)

    # Find contours from the mask
    contours, _ = cv.findContours(mask.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    return contours

def generate_contour_labels(contours, label):
    labels = list()
    for c in contours:
        # compute the center of the contour
        M = cv.moments(c)
        if M["m00"] == 0:
            continue
        
        if cv.contourArea(c) < 100:
            continue
        
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        labels.append((cX, cY, label))
        
    return labels

def create_color_label(index, color) -> str:
    return str(index) + ", " + '#%02x%02x%02x' % (int(color[0]), int(color[1]), int(color[2]))

def process_image(original_path: str, result_path: str, num_colors: int = 6) -> None:
    """
    This is the main processing function
    """
    image_path = Path(original_path)
    image = cv.imread(str(image_path))

    # Pictures tend to look a little nicer when brightess in increased
    image = adjust_brightness(image, 50, 0)

    # Denoise to get rid of jpg artifacts
    cv.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    # The HSV color scheme looks nicer when transformed
    image = cv.cvtColor(image, cv.COLOR_BGR2HSV)

    original_shape = image.shape
    row = image.shape[0]
    columns = image.shape[1]
    depth = image.shape[2]
    image = image.reshape((row * columns, depth))

    kmeans = KMeans(n_clusters=5, n_init="auto", random_state=num_colors)
    kmeans.fit(image)

    # normalize compressed image
    compressed_image = kmeans.cluster_centers_[kmeans.labels_]
    compressed_image = np.clip(compressed_image.astype('uint8'), 0, 255)
    compressed_image = compressed_image.reshape(original_shape)

    # labels are what compressed color goes in each pixel
    labels = list(kmeans.labels_)

    # centroid is alias for the k colors
    centroid = np.clip(kmeans.cluster_centers_.astype('uint8'), 0, 255)

    # Generate both contours and color number labels to place in center of contours
    # Numbers are placed in the centroid of it's contour
    contours = tuple()
    contour_labels = list()
    for color in range(len(centroid)):
        contour = outline_color(compressed_image, centroid[color])
        contours += contour
        contour_labels.append(generate_contour_labels(contour, color + 1))

    white_image = np.full(original_shape, 255, dtype='uint8')
    compressed_image = cv.addWeighted(white_image, 0.1, compressed_image, 0.9, 0)

    compressed_image = cv.drawContours(compressed_image, contours, -1, (0,0,0), 1)

    for color in contour_labels:
        for contour_label in color:
            cv.putText(compressed_image, str(contour_label[2]), (contour_label[0], contour_label[1]), cv.FONT_HERSHEY_COMPLEX_SMALL, 0.5, (0, 0, 0), 1, cv.LINE_AA)

    compressed_image = cv.cvtColor(compressed_image, cv.COLOR_HSV2BGR)
    # save compresed image
    cv.imwrite(result_path, compressed_image)

    corrected_colors = cv.cvtColor(kmeans.cluster_centers_.reshape((num_colors,1,3)).astype('uint8'), cv.COLOR_HSV2RGB)
    corrected_colors = corrected_colors.reshape((num_colors,3))
    plt.rcParams['figure.figsize'] = (20, 12)
    percent = [1/len(labels)] * len(corrected_colors) #even color sizes
    pieLabels = [create_color_label(x + 1, corrected_colors[x]) for x in range(len(corrected_colors))]
    plt.pie(percent, colors = np.array(corrected_colors/255), labels = pieLabels)
    plt.savefig(result_path + image_path + '_' + str(num_colors) +'_color_guide.png')