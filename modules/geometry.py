import numpy as np

# Lane polynomial fits are stored as 4-coefficient cubic arrays
# [a3, a2, a1, a0] so x(y) = a3*y^3 + a2*y^2 + a1*y + a0. np.polyval
# and np.polyder work uniformly across any degree (padded with zeros).

def compute_lateral_error(left_fit, right_fit, img_height, img_width,
                           pixels_per_meter=20.0):
    """
    Calculate cross-track error using dynamic perspective scaling.
    """
    if left_fit is None or right_fit is None:
        return None, None, None

    # 1. Extrapolation Fix: Evaluate at 92% of frame height (e.g., y=552 for 600px).
    # Prevents wild A*y^2 swinging when using unwarped CLRNet polynomials.
    y_eval = int(img_height * 0.92)

    left_x  = float(np.polyval(left_fit,  y_eval))
    right_x = float(np.polyval(right_fit, y_eval))

    lane_center_x  = (left_x + right_x) / 2
    vehicle_center = img_width / 2

    # Positive cte = car is LEFT of lane centre (matches PID / CARLA steer convention:
    # positive output -> steer RIGHT -> pulls a left-of-centre drift back to centre).
    cte_pixels = lane_center_x - vehicle_center

    # 2. Dynamic Metric Conversion Fix:
    # A standard highway lane is ~3.5 meters wide. By measuring the lane width
    # in pixels at this exact y-row, we get a perfect conversion factor that
    # works natively for BOTH warped and unwarped images.
    lane_width_px = abs(right_x - left_x)
    
    if lane_width_px > 10:  # Prevent division by zero
        cte_meters = (cte_pixels / lane_width_px) * 3.5
    else:
        cte_meters = cte_pixels / pixels_per_meter

    return cte_pixels, cte_meters, lane_center_x


def compute_heading_error(left_fit, right_fit, img_height):
    if left_fit is None or right_fit is None:
        return 0.0

    y_eval = int(img_height * 0.8)
    left_slope  = float(np.polyval(np.polyder(left_fit),  y_eval))
    right_slope = float(np.polyval(np.polyder(right_fit), y_eval))
    avg_slope = (left_slope + right_slope) / 2

    return float(np.arctan(-avg_slope))


def get_lane_width(left_fit, right_fit, img_height):
    if left_fit is None or right_fit is None:
        return None

    y_eval = int(img_height * 0.92)  # Match CTE evaluation height
    left_x  = float(np.polyval(left_fit,  y_eval))
    right_x = float(np.polyval(right_fit, y_eval))

    return float(abs(right_x - left_x))


def compute_signed_curvature(left_fit, right_fit, img_height,
                             pixels_per_meter=20.0):
    """
    Signed lane-tangent curvature κ = dψ/ds in 1/metre.

    Sign convention matches the controller stack (see DualController):
        κ > 0  →  lane curves such that, with a right-handed path frame, a
                  vehicle on the path rotates counter-clockwise — i.e. the
                  lane bends to the LEFT ahead.
        κ < 0  →  lane bends to the RIGHT ahead.

    Image coords have y increasing downward (ahead = smaller y). A LEFT-
    bending lane has the centreline curving toward smaller x as y decreases
    (further ahead). Working through a worked example: that gives a NEGATIVE
    d²x/dy² in image space. Mapping to standard counter-clockwise-positive
    world κ requires a sign flip: κ_world = −κ_image · (px/m).

    Used as feed-forward term by modules.nmpc_controller.
    """
    if left_fit is None or right_fit is None:
        return 0.0

    y_eval = int(img_height * 0.8)
    d1_l = float(np.polyval(np.polyder(left_fit),      y_eval))
    d1_r = float(np.polyval(np.polyder(right_fit),     y_eval))
    d2_l = float(np.polyval(np.polyder(left_fit,  2),  y_eval))
    d2_r = float(np.polyval(np.polyder(right_fit, 2),  y_eval))

    d1 = 0.5 * (d1_l + d1_r)
    d2 = 0.5 * (d2_l + d2_r)

    kappa_px = d2 / (1.0 + d1 * d1) ** 1.5     # signed κ in 1/pixel (image)
    return float(-kappa_px * pixels_per_meter)  # → signed κ in 1/metre (world)


def compute_curvature(left_fit, right_fit, img_height, pixels_per_meter=20.0):
    """
    Calculate the pseudo-radius of curvature in meters, evaluated at y_eval
    using the true cubic derivatives:
        kappa = |x''(y)| / (1 + x'(y)^2)^1.5
        R = 1 / kappa
    > 1000m = Straight | < 300m = Sharp Curve
    """
    if left_fit is None or right_fit is None:
        return 0.0

    y_eval = int(img_height * 0.8)

    d1_l = float(np.polyval(np.polyder(left_fit),      y_eval))
    d1_r = float(np.polyval(np.polyder(right_fit),     y_eval))
    d2_l = float(np.polyval(np.polyder(left_fit,  2),  y_eval))
    d2_r = float(np.polyval(np.polyder(right_fit, 2),  y_eval))

    d1 = (d1_l + d1_r) / 2.0
    d2 = (d2_l + d2_r) / 2.0

    if abs(d2) < 1e-6:
        return 9999.0   # Essentially a straight line

    rad_px = ((1.0 + d1 * d1) ** 1.5) / abs(d2)
    rad_m  = rad_px / pixels_per_meter
    return float(rad_m)