"""
carla_dms_spawn.py
==================
Companion spawn script for carla_dms_main.py.
Loads an urban/suburban map (Town10HD with Town03 fallback) instead of the
Town04 highway used by carla_spawn.py.

Run ONCE before carla_dms_main.py:
    python carla_dms_spawn.py
Press Ctrl+C to despawn and quit.
"""

import carla
import time

CARLA_HOST = '127.0.0.1'
CARLA_PORT = 2000

# Preferred urban maps in priority order (Town10HD has richer scenery; Town03
# is a compact mixed urban/suburban map that works on most CARLA installations)
MAP_PRIORITY = ['Town10HD', 'Town10HD_Opt', 'Town03', 'Town05', 'Town01']

VEHICLE_LIST = [
    'vehicle.tesla.model3',
    'vehicle.dodge.charger_police',
    'vehicle.chevrolet.impala',
    'vehicle.ford.mustang',
    'vehicle.bmw.grandtourer',
    'vehicle.audi.tt',
    'vehicle.nissan.patrol',
]

client = carla.Client(CARLA_HOST, CARLA_PORT)
client.set_timeout(60.0)

# ── Pick best available urban map ─────────────────────────────────────────────
available_maps = [m.split('/')[-1] for m in client.get_available_maps()]
chosen_map = None
for m in MAP_PRIORITY:
    if m in available_maps:
        chosen_map = m
        break

if chosen_map is None:
    # Last resort: anything that is not Town04 (highway)
    for m in available_maps:
        if 'Town04' not in m:
            chosen_map = m
            break

if chosen_map is None:
    print("WARNING: Could not find a non-highway map. Falling back to Town03.")
    chosen_map = 'Town03'

print(f"Loading map: {chosen_map}  (available: {', '.join(available_maps)})")
world = client.load_world(chosen_map)
time.sleep(4.0)

# Force async mode
settings = world.get_settings()
settings.synchronous_mode    = False
settings.fixed_delta_seconds = 0.0
world.apply_settings(settings)

world.set_weather(carla.WeatherParameters(
    cloudiness=40.0,
    precipitation=0.0,
    sun_altitude_angle=55.0,
    sun_azimuth_angle=200.0,
    fog_density=0.0,
    wetness=0.0,
))
print("Weather set — clear urban day.")
print("Async mode confirmed.")

# ── Vehicle selection ─────────────────────────────────────────────────────────
bp_lib = world.get_blueprint_library()

print("\nAvailable cars:")
for i, v in enumerate(VEHICLE_LIST):
    print(f"  [{i}] {v.split('.')[-1].upper()}")

try:
    choice = int(input("\nSelect car number (default 0): ") or "0")
    choice = max(0, min(choice, len(VEHICLE_LIST) - 1))
except Exception:
    choice = 0

car_bp = bp_lib.filter(VEHICLE_LIST[choice])[0]
print(f"Selected: {VEHICLE_LIST[choice]}")

spawns = world.get_map().get_spawn_points()
if not spawns:
    print("ERROR: No spawn points found in this map.")
    exit(1)

# ── Spawn ─────────────────────────────────────────────────────────────────────
vehicle = None
for i in range(min(20, len(spawns))):
    v = world.try_spawn_actor(car_bp, spawns[i])
    if v is not None:
        vehicle = v
        print(f"Vehicle spawned at point {i}: {vehicle.type_id}")
        break

if vehicle is None:
    print("ERROR: Could not spawn vehicle at any of the first 20 spawn points.")
    exit(1)

# Release handbrake
for _ in range(20):
    vehicle.apply_control(carla.VehicleControl(
        throttle=0.0, brake=0.0, steer=0.0,
        hand_brake=False, reverse=False,
    ))
time.sleep(0.5)
print("Handbrake released.")
print("\nVehicle is ready. Now run carla_dms_main.py in another terminal.")
print("Press Ctrl+C here to despawn.\n")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    vehicle.destroy()
    print("Vehicle despawned.")
