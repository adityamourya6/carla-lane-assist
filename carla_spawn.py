"""
carla_spawn.py
==============
Run this ONCE before carla_main.py.
Spawns a Tesla Model 3 and keeps it alive.
Press Ctrl+C to despawn and quit.

Usage:
    python carla_spawn.py
"""

import carla
import time

CARLA_HOST  = '127.0.0.1'
CARLA_PORT  = 2000
SPAWN_INDEX = 10

client  = carla.Client(CARLA_HOST, CARLA_PORT)
client.set_timeout(60.0)          # ← was 10.0
world   = client.get_world()
world   = client.load_world('Town04')   # ← reverted back from _Opt
time.sleep(4.0)                         # ← new
# Force async mode in case a previous crashed session left sync mode on
settings = world.get_settings()
settings.synchronous_mode    = False
settings.fixed_delta_seconds = 0.0
world.apply_settings(settings)
weather = carla.WeatherParameters(
    cloudiness=80.0,
    precipitation=0.0,
    sun_altitude_angle=50.0,
    sun_azimuth_angle=180.0,
    fog_density=0.0,
    wetness=100.0,
)
world.set_weather(weather)
print("Weather set - bright sunny day.")
print("Async mode confirmed.")

bp_lib  = world.get_blueprint_library()
VEHICLE_LIST = [
    'vehicle.tesla.model3',
    'vehicle.dodge.charger_police',
    'vehicle.chevrolet.impala',
    'vehicle.ford.mustang',
    'vehicle.bmw.grandtourer',
    'vehicle.audi.tt',
    'vehicle.nissan.patrol',
]

print("\nAvailable cars:")
for i, v in enumerate(VEHICLE_LIST):
    print(f"  [{i}] {v.split('.')[-1].upper()}")

try:
    choice = int(input("\nSelect car number (default 0): ") or "0")
    choice = max(0, min(choice, len(VEHICLE_LIST)-1))
except:
    choice = 0

car_bp = bp_lib.filter(VEHICLE_LIST[choice])[0]
print(f"Selected: {VEHICLE_LIST[choice]}")
spawns  = world.get_map().get_spawn_points()

# Try a few spawn points in case point 0 is blocked
vehicle = None
for i in range(min(10, len(spawns))):
    v = world.try_spawn_actor(car_bp, spawns[i])
    if v is not None:
        vehicle = v
        print(f"Vehicle spawned at point {i}: {vehicle.type_id}")
        # Turn on Headlamps
        light_state = carla.VehicleLightState.HighBeam | carla.VehicleLightState.LowBeam | carla.VehicleLightState.Position
        vehicle.set_light_state(carla.VehicleLightState(light_state))
        break

if vehicle is None:
    print("ERROR: Could not spawn vehicle at any of the first 10 spawn points.")
    exit(1)

# vehicle.set_autopilot(False)
pass

# Release handbrake - CARLA spawns with hand_brake=True by default
for _ in range(20):
    vehicle.apply_control(carla.VehicleControl(
        throttle=0.0, brake=0.0, steer=0.0,
        hand_brake=False, reverse=False
    ))
time.sleep(0.5)
print("Handbrake released.")
print("\nVehicle is ready. Now run carla_main.py in another terminal.")
print("Press Ctrl+C here to despawn.\n")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    vehicle.destroy()
    print("Vehicle despawned.")