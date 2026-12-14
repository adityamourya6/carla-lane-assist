import carla
import os
import time
import random
import threading
import pyttsx3
import argparse

# ── Configuration ─────────────────────────────────────────────────────────────
CARLA_HOST = '127.0.0.1'
CARLA_PORT = 2000

# ── Audio Engine for N-Back Task ──────────────────────────────────────────────
class NBackTask:
    def __init__(self):
        self.is_running = False

    def play_number(self, number):
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass
            
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.say(str(number))
            engine.runAndWait()
            del engine
        except Exception as e:
            print(f"[N-Back] Audio error: {e}")

    def run_task(self, duration_secs=120, interval_secs=3):
        # Pre-validated 2-back sequences with high target density and balanced distractors
        # Each list is designed to be ~45 seconds long at 3s intervals.
        pool = [
            [4, 8, 2, 8, 5, 1, 9, 1, 3, 7, 3, 3, 6, 2, 6], # Varied gaps
            [1, 5, 9, 5, 5, 2, 4, 2, 2, 8, 6, 8, 3, 7, 3], # Includes 1-back distractors
            [7, 2, 7, 4, 1, 4, 4, 9, 6, 9, 3, 8, 3, 5, 2], # Irregular targets
            [3, 6, 1, 6, 6, 4, 8, 4, 2, 9, 2, 2, 5, 7, 5], # Mixed density
            [5, 1, 5, 1, 9, 4, 8, 2, 8, 6, 3, 6, 7, 9, 2], # Consecutive targets
            [2, 9, 4, 9, 2, 7, 5, 7, 7, 1, 3, 1, 8, 4, 8], # Overlapping matches
            [6, 3, 8, 3, 6, 1, 9, 1, 2, 5, 2, 7, 4, 7, 9]  # Wide distribution
        ]

        print(f"[N-Back] Starting calibrated auditory N-back task...")
        print("[N-Back] Using pre-validated match sequences.")
        print("[N-Back] EXPERIMENTER GROUND TRUTH LOG:")

        self.is_running = True
        start_time = time.time()

        # Select a random starting sequence
        current_seq = random.choice(pool)
        seq_idx = 0
        history = []
        log_buffer = ["t_offset,number,match_type,user_response,result"]
        
        # Ensure signal file is cleared before starting
        if os.path.exists("logs/nback_match.tmp"):
            os.remove("logs/nback_match.tmp")

        while time.time() - start_time < duration_secs and self.is_running:
            # Get next number from pool, or loop if we run out
            num = current_seq[seq_idx % len(current_seq)]
            seq_idx += 1
            history.append(num)

            # Calculate matches for the experimenter (2-Back Match is the target)
            match_2back = (len(history) > 2 and history[-1] == history[-3])
            match_type = "TARGET_2BACK" if match_2back else "NONE"

            t_offset = time.time() - start_time
            self.play_number(num)

            # Window for response starts now and lasts until next number
            response_received = False
            check_start = time.time()
            
            while time.time() - check_start < interval_secs and self.is_running:
                if os.path.exists("logs/nback_match.tmp"):
                    try: os.remove("logs/nback_match.tmp")
                    except Exception: pass
                    
                    if not response_received:
                        res_type = "HIT" if match_2back else "FALSE_ALARM"
                        log_buffer.append(f"{time.time()-start_time:.2f},{num},{match_type},MATCH,{res_type}")
                        print(f"  [USER RESPONSE: {res_type}]")
                        response_received = True
                    else:
                        # Extra presses in same window
                        log_buffer.append(f"{time.time()-start_time:.2f},{num},{match_type},MATCH,EXTRA_PRESS")

                try:
                    interruptible_sleep(0.05)
                except RestartScenario:
                    self.is_running = False
                    raise

            if not response_received:
                res_type = "MISS" if match_2back else "CORRECT_REJECTION"
                log_buffer.append(f"{t_offset:.2f},{num},{match_type},NONE,{res_type}")
                if res_type == "MISS": print("  [USER RESPONSE: MISS]")

        print("[N-Back] Task complete.")
        
        # Save results
        os.makedirs("logs", exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        log_path = f"logs/nback_results_{ts}.csv"
        with open(log_path, "w") as f:
            f.write("\n".join(log_buffer) + "\n")
        print(f"[N-Back] Saved ground truth to {log_path}")
        
        self.is_running = False

    def start(self):
        t = threading.Thread(target=self.run_task)
        t.daemon = True
        t.start()


# ── Scenario Orchestrator ─────────────────────────────────────────────────────
class ScenarioManager:
    def __init__(self, host=CARLA_HOST, port=CARLA_PORT):
        self.client = carla.Client(host, port)
        self.client.set_timeout(20.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.lead_vehicle = None
        self.ego_vehicle = None

    def find_ego_vehicle(self):
        actors = self.world.get_actors().filter('vehicle.*')
        # Assuming ego vehicle is the one driven by the user (or the only one if no traffic)
        # We can look for role_name='hero' or just pick the first one if we assume single-player setup
        for a in actors:
            if a.attributes.get('role_name') == 'hero' or len(actors) == 1:
                self.ego_vehicle = a
                return a
        if len(actors) > 0:
            self.ego_vehicle = actors[0]
            return actors[0]
        return None

    def setup_lighting(self, condition="day"):
        print(f"[Scenario] Setting lighting condition to: {condition.upper()}")
        weather = self.world.get_weather()
        if condition == "day":
            weather.sun_altitude_angle = 45.0
            weather.sun_azimuth_angle = 0.0
            weather.cloudiness = 10.0
            weather.precipitation = 0.0
        elif condition == "night":
            weather.sun_altitude_angle = -90.0
            weather.cloudiness = 0.0
            weather.precipitation = 0.0
        self.world.set_weather(weather)

    # ── Waypoint-following controller ─────────────────────────────────────────
    # The CARLA Traffic Manager has a poorly-tuned lateral PID on long straight
    # highways (Town04) that causes oscillation / sway leading to crashes.
    # We bypass it entirely: each lead vehicle is driven by our own P-controller
    # running in a background thread, steering toward successive map waypoints.

    # TARGET_SPEED_MPS = 11.0   # ~40 km/h  — calm, stable highway following speed
    # WP_LOOKAHEAD_M   = 8.0    # how far ahead on the path to aim the steering at
    TARGET_SPEED_MPS = 16.7   # ~60 km/h
    WP_LOOKAHEAD_M   = 13.0
    CONTROL_HZ       = 20     # controller ticks per second

    def _alive(self, v):
        """Return True only if the actor still exists in the simulation."""
        try:
            return v is not None and v.is_alive
        except Exception:
            return False

    def _follow_waypoints(self, vehicle, stop_event):
        """
        Background thread: pure-pursuit waypoint follower.
        Drives `vehicle` along its lane at TARGET_SPEED_MPS until stop_event is set.
        """
        dt = 1.0 / self.CONTROL_HZ
        KP_throttle = 0.5   # proportional gain for speed error → throttle
        KP_steer    = 0.8   # proportional gain for heading error → steer

        while not stop_event.is_set():
            if not self._alive(vehicle):
                break
            try:
                tf       = vehicle.get_transform()
                vel      = vehicle.get_velocity()
                speed    = (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5

                # ── Throttle: simple P-controller on speed error ───────────
                speed_err = self.TARGET_SPEED_MPS - speed
                throttle  = max(0.0, min(1.0, KP_throttle * speed_err))
                brake     = max(0.0, min(1.0, -KP_throttle * speed_err))

                # ── Steering: pure-pursuit toward lookahead waypoint ───────
                # Get the waypoint ahead on the road centre-line
                cur_wp   = self.map.get_waypoint(tf.location,
                                                  project_to_road=True,
                                                  lane_type=carla.LaneType.Driving)
                ahead_wps = cur_wp.next(self.WP_LOOKAHEAD_M)
                steer = 0.0
                if ahead_wps:
                    target   = ahead_wps[0].transform.location
                    # Vector from vehicle to target in vehicle-local space
                    import math
                    yaw_rad  = math.radians(tf.rotation.yaw)
                    dx       = target.x - tf.location.x
                    dy       = target.y - tf.location.y
                    # Lateral error = cross product (right is positive in CARLA)
                    lat_err  = -dx * math.sin(yaw_rad) + dy * math.cos(yaw_rad)
                    steer    = max(-1.0, min(1.0, KP_steer * lat_err / self.WP_LOOKAHEAD_M))

                control          = carla.VehicleControl()
                control.throttle = float(throttle)
                control.brake    = float(brake)
                control.steer    = float(steer)
                control.hand_brake = False
                control.manual_gear_shift = False
                vehicle.apply_control(control)

            except Exception as e:
                print(f"[WPF] Controller error (vehicle may be gone): {e}")
                break

            time.sleep(dt)

    def spawn_lead_vehicle(self, distance_ahead=30.0):
        if not self.find_ego_vehicle():
            print("[Error] Ego vehicle not found. Cannot spawn lead vehicle.")
            return

        print("[Scenario] Spawning lead vehicles across all lanes...")
        ego_tf       = self.ego_vehicle.get_transform()
        ego_waypoint = self.map.get_waypoint(ego_tf.location)

        lead_waypoints = ego_waypoint.next(distance_ahead)
        if not lead_waypoints:
            print("[Error] No valid waypoints ahead to spawn lead vehicle.")
            return

        base_wp      = lead_waypoints[0]
        wps_to_spawn = [base_wp]

        # Collect adjacent lanes in the same travel direction only
        left_wp = base_wp.get_left_lane()
        while (left_wp
               and left_wp.lane_type == carla.LaneType.Driving
               and left_wp.lane_id * base_wp.lane_id > 0):
            wps_to_spawn.append(left_wp)
            left_wp = left_wp.get_left_lane()

        right_wp = base_wp.get_right_lane()
        while (right_wp
               and right_wp.lane_type == carla.LaneType.Driving
               and right_wp.lane_id * base_wp.lane_id > 0):
            wps_to_spawn.append(right_wp)
            right_wp = right_wp.get_right_lane()

        bp_lib  = self.world.get_blueprint_library()
        lead_bp = bp_lib.filter('vehicle.lincoln.mkz_2017')[0]

        self.lead_vehicles  = []
        self._wpf_stop_evts = []   # one threading.Event per vehicle
        self._wpf_threads   = []

        for wp in wps_to_spawn:
            # Stagger FORWARD only (15–25 m) so vehicles never start beside the ego
            stagger_dist = random.uniform(15.0, 25.0)
            next_wps     = wp.next(stagger_dist)
            spawn_wp     = next_wps[0] if next_wps else wp

            spawn_tf             = spawn_wp.transform
            spawn_tf.location.z += 0.5  # lift slightly above road surface

            v = self.world.try_spawn_actor(lead_bp, spawn_tf)
            if v is None:
                print(f"[Scenario] Could not spawn in lane {wp.lane_id} — skipping.")
                continue

            print(f"[Scenario] Lead vehicle spawned in lane {wp.lane_id} (id={v.id})")

            # Briefly freeze physics so the car settles without a spawn-impulse
            v.set_simulate_physics(False)
            time.sleep(0.15)
            v.set_simulate_physics(True)

            # Give the car its initial velocity so it doesn't lurch from 0
            fwd = spawn_tf.get_forward_vector()
            v.set_target_velocity(carla.Vector3D(
                fwd.x * self.TARGET_SPEED_MPS,
                fwd.y * self.TARGET_SPEED_MPS,
                0.0
            ))

            # Start our own waypoint-following thread — NO Traffic Manager
            stop_evt = threading.Event()
            t = threading.Thread(target=self._follow_waypoints, args=(v, stop_evt),
                                 daemon=True)
            t.start()

            self.lead_vehicles.append(v)
            self._wpf_stop_evts.append(stop_evt)
            self._wpf_threads.append(t)

        if self.lead_vehicles:
            self.lead_vehicle = self.lead_vehicles[0]
            print(f"[Scenario] {len(self.lead_vehicles)} lead vehicle(s) running on waypoint follower.")
        else:
            print("[Error] No lead vehicles were spawned.")

    def trigger_sudden_braking(self):
        if not hasattr(self, 'lead_vehicles') or not self.lead_vehicles:
            print("[Error] No lead vehicles to brake.")
            return

        # Filter out any that crashed and were destroyed during the monotony phase
        alive = [v for v in self.lead_vehicles if self._alive(v)]
        if not alive:
            print("[Error] All lead vehicles were destroyed before braking event.")
            return

        print(f"[Scenario] TRIGGERING SUDDEN BRAKING on {len(alive)} vehicle(s).")

        # Stop the waypoint-follower threads first
        for evt in self._wpf_stop_evts:
            evt.set()
        for t in self._wpf_threads:
            t.join(timeout=1.0)

        # Apply full brakes
        brake_ctrl          = carla.VehicleControl()
        brake_ctrl.throttle = 0.0
        brake_ctrl.brake    = 1.0
        brake_ctrl.steer    = 0.0
        brake_ctrl.hand_brake = False

        for v in alive:
            try:
                v.apply_control(brake_ctrl)
            except Exception as e:
                print(f"[Scenario] Could not brake vehicle {v.id}: {e}")

        # Hold brakes for 15 s then restart the waypoint follower on survivors
        time.sleep(15.0)
        print("[Scenario] Releasing brakes, resuming waypoint follower.")

        self._wpf_stop_evts = []
        self._wpf_threads   = []
        for v in alive:
            if not self._alive(v):
                continue
            stop_evt = threading.Event()
            t = threading.Thread(target=self._follow_waypoints, args=(v, stop_evt),
                                 daemon=True)
            t.start()
            self._wpf_stop_evts.append(stop_evt)
            self._wpf_threads.append(t)

    def cleanup(self):
        # Stop all controller threads cleanly before destroying actors
        if hasattr(self, '_wpf_stop_evts'):
            for evt in self._wpf_stop_evts:
                evt.set()
        if hasattr(self, '_wpf_threads'):
            for t in self._wpf_threads:
                t.join(timeout=1.0)

        if hasattr(self, 'lead_vehicles'):
            destroyed = 0
            for v in self.lead_vehicles:
                if self._alive(v):
                    v.destroy()
                    destroyed += 1
            print(f"[Scenario] {destroyed} lead vehicle(s) destroyed.")
        elif self._alive(self.lead_vehicle):
            self.lead_vehicle.destroy()
            print("[Scenario] Lead vehicle destroyed.")


class RestartScenario(Exception):
    pass

def interruptible_sleep(duration_secs):
    end_time = time.time() + duration_secs
    while time.time() < end_time:
        if os.path.exists("logs/scenario_restart_req.tmp"):
            os.remove("logs/scenario_restart_req.tmp")
            raise RestartScenario()
        
        sleep_chunk = min(0.5, end_time - time.time())
        if sleep_chunk > 0:
            time.sleep(sleep_chunk)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CARLA DMS Scenario Manager")
    parser.add_argument('--phase', choices=['urban', 'highway', 'auto'], required=True, help="Phase 1 (urban), Phase 2 (highway), or Auto (Full Experiment)")
    parser.add_argument('--light', choices=['day', 'night'], default='day', help="Simulated Day or Night")
    parser.add_argument('--delay', type=int, default=180, help="Delay in seconds before triggering the event (default: 180 for 3 mins)")
    
    args = parser.parse_args()
    
    manager = ScenarioManager()
    
    if args.phase == 'auto':
        
        while True:
            try:
                print("\n" + "="*50)
                print("  AUTOMATED EXPERIMENT SEQUENCE")
                print("="*50)
                
                # Interactive Prompts
                light_choice = input("Select lighting condition [day/night] (default: day): ").strip().lower()
                if light_choice not in ['day', 'night']: light_choice = 'day'
                
                try:
                    base_min = float(input("Enter Baseline Duration in minutes (default: 2.0): ") or "2.0")
                    nback_min = float(input("Enter N-Back Duration in minutes (default: 2.0): ") or "2.0")
                    hw_min = float(input("Enter Highway Monotony Duration in minutes (default: 3.0): ") or "3.0")
                except ValueError:
                    print("[Error] Invalid input. Defaulting to 2min / 2min / 3min.")
                    base_min, nback_min, hw_min = 2.0, 2.0, 3.0
                    
                manager.setup_lighting(light_choice)
                
                print("\n" + "*"*50)
                print("SETUP COMPLETE.")
                print("1. Switch to the CARLA driving window.")
                print("2. Press 'O' to start the telemetry recording.")
                print("   (Or press 'R' in the driving window to restart this sequence)")
                print("Waiting for recording to start...")
                
                sync_file = "logs/recording_active.tmp"
                if os.path.exists(sync_file):
                    os.remove(sync_file)
                    
                while not os.path.exists(sync_file):
                    interruptible_sleep(0.5)
                    
                print("*"*50 + "\n")
                print("[Auto] Recording detected. Starting sequence...")
                
                print(f"[Phase 0] Starting {base_min} minute Baseline...")
                interruptible_sleep(base_min * 60)
                
                print(f"\n[Phase 1] Starting {nback_min} minute Cognitive Load (N-Back)...")
                nback = NBackTask()
                # Run task blocks, but NBack has its own while loop. We need to pass interruptible_sleep logic there if we want instant abort.
                # However, since NBack runs in the main thread here, we should just let it run or check for the file inside its loop.
                # For now, if the user hits R during NBack, it will abort after N-Back finishes, OR we can add the check to NBack. 
                # Let's add the check to NBack's loop inside run_task by replacing time.sleep(0.1) with interruptible_sleep(0.1)
                nback.run_task(duration_secs=int(nback_min * 60))
                
                print(f"\n[Phase 2] Starting {hw_min} minute Highway Monotony...")
                manager.spawn_lead_vehicle(distance_ahead=40.0)
                remaining = int(hw_min * 60)
                while remaining > 0:
                    sleep_time = min(60, remaining)
                    interruptible_sleep(sleep_time)
                    remaining -= sleep_time
                    if remaining > 0:
                        print(f"... {remaining} seconds remaining until braking event ...")
                        
                manager.trigger_sudden_braking()
                interruptible_sleep(10)
                manager.cleanup()
                
                print("\n" + "="*50)
                print("  EXPERIMENT COMPLETE.")
                print("  Auto-stopping telemetry recording...")
                print("="*50)
                with open("logs/recording_stop_req.tmp", "w") as f:
                    f.write("stop")
                break # Break the while True loop on successful completion
                
            except RestartScenario:
                print("\n" + "!"*50)
                print("  RESTART REQUEST DETECTED. ABORTING CURRENT SEQUENCE.")
                print("!"*50 + "\n")
                if 'nback' in locals() and nback.is_running:
                    nback.is_running = False
                manager.cleanup()
                # Clear active recording file if it was left behind
                if os.path.exists("logs/recording_active.tmp"):
                    os.remove("logs/recording_active.tmp")
                time.sleep(1) # Brief pause before restarting prompt
        
    else:
        manager.setup_lighting(args.light)
        
        if args.phase == 'urban':
            print("\n--- PHASE 1: URBAN (HIGH COGNITIVE LOAD) ---")
            print("Waiting 60 seconds before triggering N-Back task...")
            time.sleep(60)
            nback = NBackTask()
            nback.run_task(duration_secs=120)
            
        elif args.phase == 'highway':
            print("\n--- PHASE 2: HIGHWAY (MONOTONY) ---")
            manager.spawn_lead_vehicle(distance_ahead=40.0)
            
            print(f"Waiting {args.delay} seconds before unexpected braking event...")
            
            # Simple countdown loop
            remaining = args.delay
            while remaining > 0:
                sleep_time = min(60, remaining)
                time.sleep(sleep_time)
                remaining -= sleep_time
                if remaining > 0:
                    print(f"... {remaining} seconds remaining ...")
                
            manager.trigger_sudden_braking()
            
            time.sleep(10)
            manager.cleanup()