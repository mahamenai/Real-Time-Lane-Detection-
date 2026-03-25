import cv2 as cv
import numpy as np

left_avg  = None
right_avg = None
smoothing = 0.95

def roi(image):
    height, width = image.shape
    polygons = np.array([
        [
            (int(width * 0.1), height),
            (int(width * 0.9), height),
            (int(width * 0.50), int(height * 0.55)),
        ]
    ])
    mask = np.zeros_like(image)
    cv.fillPoly(mask, polygons, 255)
    return cv.bitwise_and(image, mask)

def make_coords(image, line_params):
    slope, intercept = line_params
    height = image.shape[0]
    y1 = height
    y2 = int(height * 0.62)  
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return [[x1, y1, x2, y2]]

def average_lines(image, lines):
    global left_avg, right_avg

    left_lines  = []
    right_lines = []

    for line in lines:
        x1, y1, x2, y2 = line[0]
        params = np.polyfit((x1, x2), (y1, y2), 1)
        slope, intercept = params
        if abs(slope) < 0.5:
            continue
        if slope < 0:
            left_lines.append(params)
        else:
            right_lines.append(params)

    averaged = []

    if left_lines:
        current = np.average(left_lines, axis=0)
        left_avg = smoothing * left_avg + (1 - smoothing) * current if left_avg is not None else current
    
    # Always draw left line if it exists, even if not detected in this frame
    if left_avg is not None:
        averaged.append(make_coords(image, left_avg))

    if right_lines:
        current = np.average(right_lines, axis=0)
        right_avg = smoothing * right_avg + (1 - smoothing) * current if right_avg is not None else current
    
    # Always draw right line if it exists, even if not detected in this frame
    if right_avg is not None:
        averaged.append(make_coords(image, right_avg))

    return averaged

def draw_lines(image, lines):
    if not lines:
        return
    
    # Fill space between left and right lanes if both exist
    if len(lines) == 2:
        left = lines[0][0]
        right = lines[1][0]
        x1_left, y1_left, x2_left, y2_left = left
        x1_right, y1_right, x2_right, y2_right = right
        
        # Create polygon points for the lane area
        lane_area = np.array([
            [x1_left, y1_left],
            [x1_right, y1_right],
            [x2_right, y2_right],
            [x2_left, y2_left]
        ], dtype=np.int32)
        
        # Fill the lane area with a transparent color (green with 15% opacity)
        overlay = image.copy()
        cv.fillPoly(overlay, [lane_area], (0, 255, 0))
        cv.addWeighted(overlay, 0.15, image, 0.85, 0, image)
    
    # Draw the lane lines
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv.line(image, (x1, y1), (x2, y2), (255, 0, 0), 8)

capture = cv.VideoCapture('drive.mp4')

fps = int(capture.get(cv.CAP_PROP_FPS))
width = int(capture.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv.CAP_PROP_FRAME_HEIGHT))
out = cv.VideoWriter('output.mp4', cv.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

while True:
    isTrue, frame = capture.read()
    if not isTrue:
        break

    gray     = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gaussian = cv.GaussianBlur(gray, (7, 7), 0)
    canny    = cv.Canny(gaussian, 50, 150)
    cropped  = roi(canny)

    lines = cv.HoughLinesP(
        cropped,
        rho=2,               # distance resolution in pixels
        theta=np.pi/180,     # angle resolution in radians
        threshold=100,       # min votes to be considered a line
        minLineLength=40,    # shortest line to detect
        maxLineGap=5         # max gap between segments to join
    )

    line_image = np.zeros_like(frame)
    if lines is not None:
        averaged = average_lines(frame, lines)
        draw_lines(line_image, averaged)

    combo = cv.addWeighted(frame, 0.8, line_image, 1, 1)


    out.write(combo)

    cv.imshow('Lane Detection', combo)
    cv.imshow('ROI', cropped)

    if cv.waitKey(25) & 0xFF == ord('d'):
        break

capture.release()
out.release()
cv.destroyAllWindows()