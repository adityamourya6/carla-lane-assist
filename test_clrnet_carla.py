import argparse
import os
import sys
import time
import math
import cv2
import numpy as np
import carla
import pandas as pd
from datetime import datetime

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.clrnet_torch import CLRNetDetector
from modules.geometry import get_lane_width, compute_lateral_error, compute_heading_error

# Configuration
CARLA_HOST = '127.0.0.1'
CARLA_PORT = 2000
CAM_W = 800
CAM_H = 600
CAM_FOV = 90
CLRNET_CONFIG = os.path.join(PROJECT_ROOT, 'CLRNet/configs/clrnet/clr_resnet18_culane.py')
CLRNET_CKPT = os.path.join(PROJECT_ROOT, 'weights/culane_r18.pth')

# Thresholds for metrics
TUSIMPLE_THRESH = 20  # pixels
MAX_DIST = 50.0       # meters to look ahead for ground truth

class LaneTestBench:
    def __init__(self):
        self.client = carla.Client(CARLA_HOST, CARLA_PORT)
        self.client.set_timeout(30.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.vehicle = None
        self.camera = None
        self.camera_chase = None
        self.detector = None
        self.latest_image = None
        self.latest_chase = None
        self.results = []
        self.lane_results = {} # lane_id -> list of metrics
        self.tm = None
        
        self.start_anchor_wp = None # The base spawn point
        self.distance_traveled = 0.0
        self.last_loc = None
        self.test_finished = False

    def setup_simulation(self):
        print("[Setup] Initializing CARLA simulation...")
        if "Town04" not in self.world.get_map().name:
            print("[Setup] Loading Town04...")
            self.world = self.client.load_world('Town04')
            self.map = self.world.get_map()
            time.sleep(5)

        blueprints = self.world.get_blueprint_library()
        bp = blueprints.filter('vehicle.tesla.model3')[0]
        
        # Try to find existing vehicle first
        actors = self.world.get_actors().filter('vehicle.tesla.model3')
        if actors:
            self.vehicle = actors[0]
            print("[Setup] Using existing Tesla Model 3.")
        else:
            # Try first 15 spawn points to avoid ponds
            spawn_points = self.map.get_spawn_points()
            for sp in spawn_points[:15]:
                self.vehicle = self.world.try_spawn_actor(bp, sp)
                if self.vehicle:
                    break
            if self.vehicle is None:
                raise RuntimeError("Could not spawn vehicle.")
            print("[Setup] Spawned new vehicle.")

        # Set anchor to the vehicle's ACTUAL current location
        self.start_anchor_wp = self.map.get_waypoint(self.vehicle.get_location())

        self.tm = self.client.get_trafficmanager(8000)
        self.tm.set_synchronous_mode(False)
        self.tm.set_global_distance_to_leading_vehicle(3.0)
        
        self.vehicle.set_autopilot(True, self.tm.get_port())
        self.tm.vehicle_percentage_speed_difference(self.vehicle, -30.0) 
        self.tm.auto_lane_change(self.vehicle, False) 
        
        # Attach cameras
        cam_bp = blueprints.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(CAM_W))
        cam_bp.set_attribute('image_size_y', str(CAM_H))
        cam_bp.set_attribute('fov', str(CAM_FOV))
        
        ext = self.vehicle.bounding_box.extent
        cam_transform = carla.Transform(
            carla.Location(x=ext.x * 0.45, y=0, z=ext.z * 1.90),
            carla.Rotation(pitch=-5.0)
        )
        self.camera = self.world.spawn_actor(cam_bp, cam_transform, attach_to=self.vehicle)
        self.camera.listen(self._on_camera_frame)
        
        chase_bp = blueprints.find('sensor.camera.rgb')
        chase_bp.set_attribute('image_size_x', str(CAM_W))
        chase_bp.set_attribute('image_size_y', str(CAM_H))
        chase_transform = carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-15))
        self.camera_chase = self.world.spawn_actor(chase_bp, chase_transform, attach_to=self.vehicle)
        self.camera_chase.listen(self._on_chase_frame)

        self.K = self._get_camera_intrinsic(CAM_W, CAM_H, CAM_FOV)
        print("[Setup] Ready on Town04 Highway.")

    def _on_camera_frame(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8")).reshape((image.height, image.width, 4))
        self.latest_image = array[:, :, :3]

    def _on_chase_frame(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8")).reshape((image.height, image.width, 4))
        self.latest_chase = array[:, :, :3]

    def _get_camera_intrinsic(self, w, h, fov):
        k = np.identity(3)
        k[0, 0] = k[1, 1] = w / (2 * math.tan(fov * math.pi / 360))
        k[0, 2] = w / 2; k[1, 2] = h / 2
        return k

    def setup_detector(self):
        print("[Setup] Initializing CLRNet Detector...")
        self.detector = CLRNetDetector(CLRNET_CONFIG, CLRNET_CKPT, device='cuda',
                                      img_width=CAM_W, img_height=CAM_H,
                                      cam_mode='hood', conf_threshold=0.25)

    def get_ground_truth_lanes(self):
        if self.vehicle is None or self.camera is None: return [], []
        curr_wp = self.map.get_waypoint(self.vehicle.get_location())
        left_lane_pts, right_lane_pts = [], []
        for d in np.arange(2.0, MAX_DIST, 2.0):
            wps = curr_wp.next(d)
            if not wps: break
            wp = wps[0]
            lw = wp.lane_width
            rv = wp.transform.get_right_vector()
            l_img = self._world_to_image(wp.transform.location - rv * (lw / 2.0))
            r_img = self._world_to_image(wp.transform.location + rv * (lw / 2.0))
            if l_img: left_lane_pts.append(l_img)
            if r_img: right_lane_pts.append(r_img)
        return left_lane_pts, right_lane_pts

    def _world_to_image(self, world_loc):
        sensor_tf = self.camera.get_transform()
        w2s = np.array(sensor_tf.get_inverse_matrix())
        sp = w2s @ np.array([world_loc.x, world_loc.y, world_loc.z, 1.0])
        cp = np.array([sp[1], -sp[2], sp[0]])
        if cp[2] < 0.1: return None
        ip = self.K @ cp
        ip /= ip[2]
        if 0 <= ip[0] < CAM_W and 0 <= ip[1] < CAM_H: return (int(ip[0]), int(ip[1]))
        return None

    def calculate_metrics(self, left_fit, right_fit, gt_left, gt_right):
        m = {'timestamp': time.time(), 'has_detection': left_fit is not None and right_fit is not None,
             'has_gt': len(gt_left) > 0 and len(gt_right) > 0, 'accuracy': 0.0, 'rmse': 0.0, 'cte_error': 0.0}
        if not m['has_detection'] or not m['has_gt']: return m
        errs, hits, total = [], 0, 0
        def get_x(f, y): return float(np.polyval(f, y))
        for pts, fit in [(gt_left, left_fit), (gt_right, right_fit)]:
            for px, py in pts:
                ex = abs(px - get_x(fit, py))
                errs.append(ex)
                if ex < TUSIMPLE_THRESH: hits += 1
                total += 1
        if total > 0:
            m['accuracy'] = hits / total
            m['rmse'] = math.sqrt(np.mean(np.square(errs)))
        loc = self.vehicle.get_location()
        wp = self.map.get_waypoint(loc)
        gt_cte = wp.transform.location.distance(loc)
        v_fwd = self.vehicle.get_transform().get_forward_vector()
        v_wp = wp.transform.location - loc
        if (v_fwd.x * v_wp.y - v_fwd.y * v_wp.x) > 0: gt_cte *= -1
        _, det_cte_m, _ = compute_lateral_error(left_fit, right_fit, CAM_H, CAM_W, 20)
        m['cte_error'] = abs(gt_cte - det_cte_m)
        return m

    def teleport_to_lane(self, target_lane_id):
        """Finds the highway waypoint for target_lane_id and teleports vehicle there."""
        print(f"[Nav] Teleporting to Lane {target_lane_id}...")
        
        # Search laterally for the lane ID
        search_wp = self.start_anchor_wp
        
        # Highway lanes on Town04 are usually -1, -2, -3, -4
        # We search left and right
        found = None
        
        # Try right
        curr = search_wp
        for _ in range(10):
            if curr.lane_id == target_lane_id:
                found = curr
                break
            next_wp = curr.get_right_lane()
            if not next_wp or next_wp.lane_type != carla.LaneType.Driving: break
            curr = next_wp
            
        # Try left if not found
        if not found:
            curr = search_wp
            for _ in range(10):
                if curr.lane_id == target_lane_id:
                    found = curr
                    break
                next_wp = curr.get_left_lane()
                if not next_wp or next_wp.lane_type != carla.LaneType.Driving: break
                curr = next_wp
        
        if found:
            # Disable autopilot and reset velocity to ensure teleport works
            self.vehicle.set_autopilot(False)
            self.vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
            self.vehicle.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
            
            # Teleport slightly above road to avoid clipping
            loc = found.transform.location + carla.Location(z=0.5)
            rot = found.transform.rotation
            self.vehicle.set_transform(carla.Transform(loc, rot))
            time.sleep(0.5)
            
            # Re-enable autopilot
            self.vehicle.set_autopilot(True, self.tm.get_port())
            time.sleep(0.5)
            
            self.last_loc = self.vehicle.get_location()
            self.distance_traveled = 0
            return True
        else:
            print(f"[Nav] Error: Could not find Lane {target_lane_id} near spawn point.")
            return False

    def run_test(self):
        print(f"[Test] Starting sequential lane-by-lane evaluation on Town04 highway...")
        cv2.namedWindow("CLRNet Multi-Lane Test", cv2.WINDOW_AUTOSIZE)
        
        # Highway lanes to test on Town04
        target_lanes = [-1, -2, -3, -4]
        
        for lane_id_to_test in target_lanes:
            print(f"\n{'='*60}")
            print(f"STARTING TEST FOR LANE ID: {lane_id_to_test}")
            print(f"{'='*60}")
            
            if not self.teleport_to_lane(lane_id_to_test):
                continue
            
            lane_finished = False
            start_loop_wp = self.map.get_waypoint(self.vehicle.get_location())
            
            try:
                while not lane_finished:
                    curr_loc = self.vehicle.get_location()
                    curr_wp = self.map.get_waypoint(curr_loc)
                    actual_lane_id = curr_wp.lane_id
                    
                    # Update distance
                    self.distance_traveled += curr_loc.distance(self.last_loc)
                    self.last_loc = curr_loc
                    
                    # Loop check: > 5.5km and close to lane start
                    dist_to_start = curr_loc.distance(start_loop_wp.transform.location)
                    if self.distance_traveled > 5500 and dist_to_start < 80:
                        print(f"[Nav] Loop complete for Lane {lane_id_to_test}!")
                        lane_finished = True
                        break

                    if self.latest_image is None or self.latest_chase is None:
                        time.sleep(0.01); continue
                    
                    img, chase = self.latest_image.copy(), self.latest_chase.copy()
                    t0 = time.time()
                    l_fit, r_fit, _ = self.detector.detect(img)
                    lat = (time.time() - t0) * 1000.0
                    gt_l, gt_r = self.get_ground_truth_lanes()
                    
                    m = self.calculate_metrics(l_fit, r_fit, gt_l, gt_r)
                    m['latency'] = lat; m['lane_id'] = actual_lane_id
                    self.results.append(m)
                    
                    if lane_id_to_test not in self.lane_results: 
                        self.lane_results[lane_id_to_test] = []
                    self.lane_results[lane_id_to_test].append(m)

                    # Visualization
                    overlay = self.detector.draw_lanes(img, l_fit, r_fit)
                    for pt in gt_l + gt_r: cv2.circle(overlay, pt, 3, (0, 0, 255), -1)
                    
                    cv2.putText(overlay, f"Testing Lane: {lane_id_to_test} (Current: {actual_lane_id})", (20, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(overlay, f"Dist: {self.distance_traveled:.0f}m  Acc: {m['accuracy']:.2f}", (20, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
                    
                    cv2.imshow("CLRNet Multi-Lane Test", np.hstack((overlay, chase)))
                    if cv2.waitKey(1) & 0xFF == ord('q'): 
                        self.test_finished = True
                        lane_finished = True
                        break
                    
                    if len(self.results) % 100 == 0:
                        print(f"L{lane_id_to_test} | {self.distance_traveled:.0f}m | Acc: {m['accuracy']:.2f}")

                if self.test_finished: break

            except Exception as e:
                print(f"Error during Lane {lane_id_to_test} test: {e}")
                
        self.generate_report()

    def generate_report(self):
        print("\n[Report] Generating Comprehensive Performance Report...")
        if not self.results: return
        
        df_all = pd.DataFrame(self.results)
        os.makedirs('reports', exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        def paired(table):
            return table.loc[table['has_detection'] & table['has_gt']]

        report = f"# CLRNet Performance Report — Town04 Multi-Lane (Sequential)\nDate: {datetime.now()}\n\n"
        report += "## Overall Performance\n"
        report += f"- Mean point hit fraction (paired rows): {paired(df_all)['accuracy'].mean():.4f}\n"
        report += f"- Mean CTE Error: {paired(df_all)['cte_error'].mean():.4f}m\n"
        report += f"- Detection Rate: {df_all['has_detection'].mean()*100:.2f}%\n"
        report += f"- Avg Latency: {df_all['latency'].mean():.1f}ms\n\n"
        
        report += "## Per-Lane Breakdown\n"
        report += "| Lane ID | Accuracy | CTE Err (m) | Det Rate | Frames |\n"
        report += "|---------|----------|-------------|----------|--------|\n"
        
        for lid in sorted(self.lane_results.keys()):
            df_lane = pd.DataFrame(self.lane_results[lid])
            report += (f"| {lid} | {paired(df_lane)['accuracy'].mean():.4f} | {paired(df_lane)['cte_error'].mean():.4f} | "
                       f"{df_lane['has_detection'].mean()*100:.1f}% | {len(df_lane)} |\n")
        
        report_path = f'reports/multi_lane_seq_{ts}.md'
        with open(report_path, 'w') as f: f.write(report)
        df_all.to_csv(f'reports/multi_lane_seq_{ts}.csv', index=False)
        print(f"Full report saved to {report_path}")
        print(report)

    def cleanup(self):
        print("[Cleanup] Stopping sensors...")
        if self.camera: self.camera.destroy()
        if self.camera_chase: self.camera_chase.destroy()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    bench = LaneTestBench()
    try:
        bench.setup_simulation()
        bench.setup_detector()
        bench.run_test()
    except Exception as e:
        print(f"Error: {e}"); import traceback; traceback.print_exc()
    finally:
        bench.cleanup()
