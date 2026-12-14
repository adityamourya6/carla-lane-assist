"""
roi_picker.py  —  Interactive ROI picker for both cameras
=========================================================
Run with CARLA + carla_spawn.py running.

Controls:
  Click 4 points in order: Top-Left, Bottom-Left, Bottom-Right, Top-Right
  R = Reset points
  S = Save and quit
  Q = Quit without saving
  C = Switch between Dashboard / Hood cam
"""
import os
import sys, time, threading
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carla

CAM_W, CAM_H = 800, 600

# Camera transforms
CAM_TRANSFORMS = {
    'dashboard': carla.Transform(carla.Location(x=0.3,y=0,z=1.25), carla.Rotation(pitch=-5)),
    'hood':      carla.Transform(carla.Location(x=2.0,y=0,z=1.0),  carla.Rotation(pitch=-10)),
}

OUTPUT_FILES = {
    'dashboard': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roi_config.py'),
    'hood':      os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roi_config_hood.py'),
}

_frame = [None]; _lock = threading.Lock()
_points = []
_cam_mode = ['dashboard']

def mouse_cb(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(_points) < 4:
        _points.append((x, y))
        print(f"  Point {len(_points)}: ({x}, {y})")

def save_roi(pts, cam):
    fname = OUTPUT_FILES[cam]
    content = f"""# ROI for {cam} camera — set by roi_picker.py
IMG_W = {CAM_W}
IMG_H = {CAM_H}
ROI_POINTS = [
    {pts[0]},  # Top-Left
    {pts[1]},  # Bottom-Left
    {pts[2]},  # Bottom-Right
    {pts[3]},  # Top-Right
]
"""
    with open(fname, 'w') as f:
        f.write(content)
    print(f"Saved: {fname}")

def attach_camera(world, vehicle, cam_name):
    bp = world.get_blueprint_library().find('sensor.camera.rgb')
    bp.set_attribute('image_size_x', str(CAM_W))
    bp.set_attribute('image_size_y', str(CAM_H))
    bp.set_attribute('fov', '90')
    bp.set_attribute('motion_blur_intensity', '0')
    bp.set_attribute('enable_postprocess_effects', 'true')
    bp.set_attribute('gamma', '2.2')
    def cb(img):
        arr = np.frombuffer(img.raw_data, np.uint8).reshape((img.height, img.width, 4))
        with _lock: _frame[0] = arr[:,:,:3].copy()
    cam = world.spawn_actor(bp, CAM_TRANSFORMS[cam_name], attach_to=vehicle)
    cam.listen(cb)
    return cam

def main():
    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(10.0)
    world  = client.get_world()
    actors = world.get_actors().filter('vehicle.*')
    if not len(actors):
        print("ERROR: No vehicle. Run carla_spawn.py first."); sys.exit(1)
    vehicle = actors[0]
    print(f"Vehicle: {vehicle.type_id}")

    cam_name = _cam_mode[0]
    cam = attach_camera(world, vehicle, cam_name)
    time.sleep(1.5)

    cv2.namedWindow('ROI Picker', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('ROI Picker', CAM_W, CAM_H)
    cv2.setMouseCallback('ROI Picker', mouse_cb)

    COLORS = [(0,255,255),(0,255,0),(0,0,255),(255,0,255)]
    LABELS = ['1:Top-Left','2:Bot-Left','3:Bot-Right','4:Top-Right']

    print(f"\nCamera: {cam_name.upper()}")
    print("Click 4 ROI points: Top-Left → Bottom-Left → Bottom-Right → Top-Right")
    print("R=reset  S=save  C=switch camera  Q=quit")

    while True:
        with _lock:
            frame = _frame[0].copy() if _frame[0] is not None else None
        if frame is None:
            cv2.waitKey(30); continue

        vis = frame.copy()

        # Draw instruction
        cv2.rectangle(vis, (0,0), (CAM_W, 28), (20,20,20), -1)
        cv2.putText(vis, f"CAM:{cam_name.upper()}  Click: {LABELS[len(_points)] if len(_points)<4 else 'DONE (S=save)'}",
                    (8,20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

        # Draw clicked points
        for i, pt in enumerate(_points):
            cv2.circle(vis, pt, 6, COLORS[i], -1)
            cv2.putText(vis, str(i+1), (pt[0]+8, pt[1]-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[i], 1)

        # Draw polygon when 4 points set
        if len(_points) == 4:
            cv2.polylines(vis, [np.array(_points)], True, (0,255,0), 2)
            # Show preview of warped
            src = np.float32(_points)
            pad = int(0.20 * CAM_W)
            dst = np.float32([[pad,0],[pad,CAM_H],[CAM_W-pad,CAM_H],[CAM_W-pad,0]])
            M   = cv2.getPerspectiveTransform(src, dst)
            warp= cv2.warpPerspective(frame, M, (CAM_W//2, CAM_H//2))
            vis[32:32+CAM_H//2, CAM_W//2:] = warp
            cv2.rectangle(vis, (CAM_W//2, 32), (CAM_W, 32+CAM_H//2), (0,200,0), 2)
            cv2.putText(vis, "WARP PREVIEW", (CAM_W//2+4, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)

        cv2.imshow('ROI Picker', vis)
        key = cv2.waitKey(30) & 0xFF

        if key == ord('r') or key == ord('R'):
            _points.clear(); print("Reset.")

        elif key == ord('s') or key == ord('S'):
            if len(_points) == 4:
                save_roi(_points, cam_name)
                print(f"ROI saved for {cam_name}!")
            else:
                print(f"Need 4 points (have {len(_points)})")

        elif key == ord('c') or key == ord('C'):
            cam.stop(); cam.destroy()
            _points.clear()
            cam_name = 'hood' if cam_name == 'dashboard' else 'dashboard'
            _cam_mode[0] = cam_name
            cam = attach_camera(world, vehicle, cam_name)
            time.sleep(1.0)
            print(f"\nSwitched to {cam_name.upper()}")
            print("Click 4 ROI points: Top-Left → Bottom-Left → Bottom-Right → Top-Right")

        elif key == ord('q') or key == ord('Q'):
            break

    cam.stop(); cam.destroy()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == '__main__':
    main()
