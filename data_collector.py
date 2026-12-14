"""
data_collector.py  —  Industrial Grade  (50k+)
================================================
Collects frames across:
  • 6 CARLA towns  (Town01-06)
  • 12 weather presets  (clear/cloudy/rain/fog/wet × day/dusk/night)
  • Auto-respawn every N frames for road coverage diversity
  • Duplicate frame filter  (skip near-identical frames)
  • Annotation quality gate  (skip if <2 lanes project cleanly)
  • Resume support  (--resume appends to existing dataset)

Usage:
  # Full 50k run (leave running, ~3-5 hours):
  python data_collector.py --frames 50000 --preview

  # Quick sanity check (100 frames, one town):
  python data_collector.py --frames 100 --towns Town04 --preview

  # Resume after crash:
  python data_collector.py --frames 50000 --resume
"""

import argparse, json, math, os, queue, random, time
import carla, cv2, numpy as np

# ── Camera — matches carla_main.py hood camera ────────────────────────────────
CAM_W   = 1280
CAM_H   = 720
CAM_FOV = 90
DETECT_TRANSFORM = carla.Transform(
    carla.Location(x=1.2, y=0.0, z=1.5),
    carla.Rotation(pitch=-5.0)
)

# ── CLRNet row anchors ────────────────────────────────────────────────────────
N_ANCHORS  = 56
Y_MIN_FRAC = 0.40
ROW_ANCHORS = [int(CAM_H*(Y_MIN_FRAC + i*(1.0-Y_MIN_FRAC)/(N_ANCHORS-1)))
               for i in range(N_ANCHORS)]

# ── Towns ─────────────────────────────────────────────────────────────────────
ALL_TOWNS = ['Town01','Town02','Town03','Town04','Town05','Town06']

# ── Weather presets (name, WeatherParameters) ─────────────────────────────────
def W(**kw):
    defaults = dict(cloudiness=0,precipitation=0,precipitation_deposits=0,
                    wind_intensity=0,sun_altitude_angle=70,sun_azimuth_angle=0,
                    fog_density=0,wetness=0,scattering_intensity=0,
                    mie_scattering_scale=0,rayleigh_scattering_scale=0.0331)
    defaults.update(kw)
    return carla.WeatherParameters(**defaults)

WEATHER_PRESETS = [
    ('clear_noon',      W(cloudiness=5,   sun_altitude_angle=75)),
    ('clear_morning',   W(cloudiness=5,   sun_altitude_angle=30, sun_azimuth_angle=90)),
    ('cloudy_noon',     W(cloudiness=75,  sun_altitude_angle=70)),
    ('wet_road',        W(cloudiness=80,  sun_altitude_angle=50, sun_azimuth_angle=180,
                          precipitation_deposits=60, wetness=100)),
    ('light_rain',      W(cloudiness=90,  sun_altitude_angle=40, sun_azimuth_angle=90,
                          precipitation=30, precipitation_deposits=40,
                          wind_intensity=10, wetness=80)),
    ('heavy_rain',      W(cloudiness=100, sun_altitude_angle=20, sun_azimuth_angle=90,
                          precipitation=80, precipitation_deposits=80,
                          wind_intensity=30, fog_density=5, wetness=100)),
    ('soft_fog',        W(cloudiness=60,  sun_altitude_angle=50, fog_density=30)),
    ('dusk_clear',      W(cloudiness=10,  sun_altitude_angle=5,  sun_azimuth_angle=270)),
    ('dusk_cloudy',     W(cloudiness=60,  sun_altitude_angle=5,  sun_azimuth_angle=270)),
    ('night_clear',     W(cloudiness=0,   sun_altitude_angle=-80)),
    ('night_wet',       W(cloudiness=80,  sun_altitude_angle=-80,
                          precipitation_deposits=50, wetness=100)),
    ('night_foggy',     W(cloudiness=80,  sun_altitude_angle=-80, fog_density=40)),
]

# ── Quality thresholds ────────────────────────────────────────────────────────
DEFAULT_LANE_WIDTH = 3.6
HALF_LANE          = DEFAULT_LANE_WIDTH / 2.0
MIN_FRAME_DIFF     = 3.0   # skip frame if diff from prev < this (duplicate)
MIN_ANNOTATION_PTS = 10    # skip frame if total projected points < this

# ── Experiment Protocol (Phases) ──────────────────────────────────────────────
# 0 = Baseline Calibration (2 mins static)
# 1 = High Cognitive Load (Urban, 10 mins)
# 2 = Monotony (Highway, 15 mins)

# ── Projection ────────────────────────────────────────────────────────────────
def build_K(fov, w, h):
    f = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    return np.array([[f,0,w/2],[0,f,h/2],[0,0,1]], np.float64)

def project_point(world_loc, cam_tf, K):
    inv = np.array(cam_tf.get_inverse_matrix())
    wp  = np.array([world_loc.x, world_loc.y, world_loc.z, 1.0])
    cp  = inv @ wp
    xc, yc, zc = cp[1], -cp[2], cp[0]
    if zc < 0.3: return None
    u = K[0,0]*xc/zc + K[0,2]
    v = K[1,1]*yc/zc + K[1,2]
    return (float(u), float(v)) if 0<=u<CAM_W and 0<=v<CAM_H else None

def perp_offset(wp, offset_m):
    yaw = math.radians(wp.transform.rotation.yaw)
    loc = wp.transform.location
    return carla.Location(x=loc.x+math.cos(yaw+math.pi/2)*offset_m,
                          y=loc.y+math.sin(yaw+math.pi/2)*offset_m,
                          z=loc.z+0.15)

def build_chain(start_wp, ahead, behind, step):
    back, cur, d = [], start_wp, step
    while d <= behind:
        p = cur.previous(step)
        if not p: break
        cur=p[0]; back.append(cur); d+=step
    chain = list(reversed(back)) + [start_wp]
    cur, d = start_wp, step
    while d <= ahead:
        n = cur.next(step)
        if not n: break
        cur=n[0]; chain.append(cur); d+=step
    return chain

def get_annotations(vehicle, cmap, cam_tf, K, ahead=40, behind=5, step=1.5):
    loc = vehicle.get_location()
    wp  = cmap.get_waypoint(loc, project_to_road=True,
                             lane_type=carla.LaneType.Driving)
    if not wp: return [], [0,0,0,0]

    hw    = wp.lane_width/2.0 if wp.lane_width>0.5 else HALF_LANE
    chain = build_chain(wp, ahead, behind, step)

    lpts, rpts = [], []
    for w in chain:
        uv = project_point(perp_offset(w,-hw), cam_tf, K)
        if uv: lpts.append(uv)
        uv = project_point(perp_offset(w, hw), cam_tf, K)
        if uv: rpts.append(uv)

    flpts, frpts = [], []
    lwp = wp.get_left_lane()
    if lwp and lwp.lane_type==carla.LaneType.Driving and lwp.road_id==wp.road_id:
        lhw = lwp.lane_width/2.0 if lwp.lane_width>0.5 else HALF_LANE
        for w in build_chain(lwp, ahead, behind, step):
            uv = project_point(perp_offset(w,-lhw), cam_tf, K)
            if uv: flpts.append(uv)

    rwp = wp.get_right_lane()
    if rwp and rwp.lane_type==carla.LaneType.Driving and rwp.road_id==wp.road_id:
        rhw = rwp.lane_width/2.0 if rwp.lane_width>0.5 else HALF_LANE
        for w in build_chain(rwp, ahead, behind, step):
            uv = project_point(perp_offset(w, rhw), cam_tf, K)
            if uv: frpts.append(uv)

    def sort_pts(pts):
        return sorted(pts,key=lambda p:p[1]) if len(pts)>=2 else []

    lanes, flags = [], []
    for pts in [flpts, lpts, rpts, frpts]:
        s=sort_pts(pts); lanes.append(s); flags.append(1 if len(s)>=2 else 0)
    return lanes, flags

def write_annotation(path, lanes):
    with open(path,'w') as f:
        for pts in lanes:
            if len(pts)>=2:
                f.write(' '.join(f'{u:.1f} {v:.1f}' for u,v in pts)+'\n')

def draw_annotations(frame, lanes, flags):
    colours = [(255,100,100),(100,255,100),(100,100,255),(255,255,100)]
    labels  = ['FL','LEFT','RIGHT','FR']
    vis = frame.copy()
    for i,(pts,flag) in enumerate(zip(lanes,flags)):
        if not flag or len(pts)<2: continue
        ipts = [(int(u),int(v)) for u,v in pts]
        for j in range(len(ipts)-1):
            cv2.line(vis,ipts[j],ipts[j+1],colours[i],2)
        cv2.putText(vis,labels[i],ipts[-1],cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,colours[i],1)
    return vis


# ── Duplicate filter ──────────────────────────────────────────────────────────
class DuplicateFilter:
    def __init__(self, threshold=MIN_FRAME_DIFF):
        self.threshold = threshold
        self.last = None
    def is_duplicate(self, frame):
        g = cv2.cvtColor(cv2.resize(frame,(160,90)),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        dup = self.last is not None and np.abs(g-self.last).mean() < self.threshold
        self.last = g
        return dup
    def reset(self): self.last = None


# ── Main ──────────────────────────────────────────────────────────────────────
def collect(args):
    os.makedirs(os.path.join(args.outdir,'images'), exist_ok=True)
    os.makedirs(os.path.join(args.outdir,'labels'), exist_ok=True)

    train_path = os.path.join(args.outdir,'train.txt')
    entries    = []
    if args.resume and os.path.exists(train_path):
        with open(train_path) as f:
            entries = [l.strip() for l in f if l.strip()]
        print(f'Resuming — {len(entries)} existing frames.')

    towns  = [t.strip() for t in args.towns.split(',')]
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    K      = build_K(CAM_FOV, CAM_W, CAM_H)
    dup    = DuplicateFilter()

    total_saved   = len(entries)
    total_skipped = 0

    # Count how many frames already exist per town (for resume)
    stats = {t: 0 for t in towns}
    for e in entries:
        for t in towns:
            if os.path.basename(e.split()[0]).startswith(t.lower()):
                stats[t] += 1
                break

    # Each town gets an equal share of the TOTAL target
    frames_per_town = args.frames // len(towns)
    print(f'Frames per town: {frames_per_town}')
    for t in towns:
        already = stats[t]
        need    = max(0, frames_per_town - already)
        print(f'  {t}: {already} already collected, need {need} more')

    for t_idx, town in enumerate(towns):
        if total_saved >= args.frames: break

        already_this_town = stats.get(town, 0)
        need_this_town    = max(0, frames_per_town - already_this_town)

        if need_this_town == 0:
            print(f'\n[{t_idx+1}/{len(towns)}] {town} — already complete, skipping.')
            continue

        print(f'\n{"="*55}')
        print(f'[{t_idx+1}/{len(towns)}] {town}  need={need_this_town} more frames')

        try:
            world = client.load_world(town)
            time.sleep(3.0)
            cmap  = world.get_map()
            bp    = world.get_blueprint_library()
        except Exception as e:
            print(f'[WARN] Skip {town}: {e}'); continue

        vbp = bp.filter('vehicle.tesla.model3')[0]
        veh = None
        for sp in cmap.get_spawn_points():
            veh = world.try_spawn_actor(vbp, sp)
            if veh: break
        if not veh: print(f'[WARN] No spawn in {town}'); continue
        veh.set_autopilot(True)

        cbp = bp.find('sensor.camera.rgb')
        for k,v in [('image_size_x',str(CAM_W)),('image_size_y',str(CAM_H)),
                    ('fov',str(CAM_FOV)),('sensor_tick','0.1'),
                    ('motion_blur_intensity','0')]:
            cbp.set_attribute(k,v)
        cam = world.spawn_actor(cbp, DETECT_TRANSFORM, attach_to=veh)

        fq = queue.Queue(maxsize=2)
        def on_frame(img):
            arr = np.frombuffer(img.raw_data,np.uint8).reshape(
                (img.height,img.width,4))[:,:,:3].copy()
            if fq.full():
                try: fq.get_nowait()
                except: pass
            fq.put(arr)
        cam.listen(on_frame)
        time.sleep(2.0)

        town_saved   = 0
        w_idx        = 0
        respawn_ctr  = 0
        dup.reset()
        stats[town]  = stats.get(town, 0)

        frames_per_weather = max(50, need_this_town // len(WEATHER_PRESETS))

        try:
            while town_saved < need_this_town and total_saved < args.frames:
                wname, wparams = WEATHER_PRESETS[w_idx % len(WEATHER_PRESETS)]
                world.set_weather(wparams)
                w_frames = 0

                while (w_frames < frames_per_weather and
                       town_saved < need_this_town and
                       total_saved < args.frames):
                    try:
                        bgr = fq.get(timeout=3.0)
                    except queue.Empty:
                        print('[WARN] timeout'); continue

                    if dup.is_duplicate(bgr):
                        total_skipped += 1; continue

                    cam_tf = cam.get_transform()
                    lanes, flags = get_annotations(
                        veh, cmap, cam_tf, K,
                        args.lookahead, args.lookback, args.step)

                    total_pts = sum(len(l) for l in lanes)
                    if sum(flags)<2 or total_pts<MIN_ANNOTATION_PTS:
                        total_skipped+=1; continue

                    fname   = f'{town.lower()}_{wname}_{total_saved:06d}'
                    ir      = f'images/{fname}.jpg'
                    lr      = f'labels/{fname}.lines.txt'
                    cv2.imwrite(os.path.join(args.outdir,ir), bgr,
                                [cv2.IMWRITE_JPEG_QUALITY,92])
                    write_annotation(os.path.join(args.outdir,lr), lanes)
                    entries.append(f'{ir} {lr} {" ".join(str(f) for f in flags)}')

                    total_saved+=1; town_saved+=1
                    w_frames+=1; respawn_ctr+=1; stats[town]+=1

                    if total_saved % 200 == 0:
                        spd = veh.get_velocity()
                        kmh = 3.6*math.sqrt(spd.x**2+spd.y**2+spd.z**2)
                        pct = 100*total_saved/args.frames
                        print(f'  [{total_saved:6d}/{args.frames}] {pct:.1f}%  '
                              f'{town}/{wname}  {kmh:.0f}km/h  skip={total_skipped}')

                        # Save train.txt incrementally — safe against crashes
                        random.shuffle(entries)
                        with open(train_path,'w') as f:
                            f.write('\n'.join(entries)+'\n')

                    if respawn_ctr >= args.respawn_every:
                        respawn_ctr = 0
                        dup.reset()
                        sp = random.choice(cmap.get_spawn_points())
                        veh.set_transform(sp)
                        time.sleep(0.5)

                    if args.preview:
                        cv2.imshow('Preview', draw_annotations(bgr,lanes,flags))
                        if cv2.waitKey(1)&0xFF==ord('q'):
                            raise KeyboardInterrupt

                w_idx += 1

        except KeyboardInterrupt:
            print(f'\nInterrupted at {total_saved}.')

        finally:
            cam.stop(); cam.destroy(); veh.destroy()
            # Save progress after every town
            random.shuffle(entries)
            with open(train_path,'w') as f:
                f.write('\n'.join(entries)+'\n')

        print(f'{town}: {stats[town]} frames saved')

    # Final stats
    with open(os.path.join(args.outdir,'data_stats.json'),'w') as f:
        json.dump({
            'total_frames':total_saved,'total_skipped':total_skipped,
            'towns':towns,'weather_presets':[n for n,_ in WEATHER_PRESETS],
            'frames_per_town':stats,
            'cam_w':CAM_W,'cam_h':CAM_H,'cam_fov':CAM_FOV,
            'cam_transform':{'x':1.2,'y':0,'z':1.5,'pitch':-5},
            'lane_half_width_m':HALF_LANE,
            'lookahead_m':args.lookahead,'step_m':args.step,
            'row_anchors':ROW_ANCHORS,'n_anchors':N_ANCHORS,
        }, f, indent=2)

    if args.preview: cv2.destroyAllWindows()

    print(f'\n{"="*55}')
    print(f'Done!  Saved={total_saved}  Skipped={total_skipped}')
    print(f'Per town: {stats}')
    print(f'Next: python format_dataset.py --indir {args.outdir} --outdir culane_carla')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--host',          default='localhost')
    p.add_argument('--port',          default=2000,   type=int)
    p.add_argument('--frames',        default=50000,  type=int)
    p.add_argument('--towns',         default=','.join(ALL_TOWNS))
    p.add_argument('--outdir',        default='dataset')
    p.add_argument('--lookahead',     default=40.0,   type=float)
    p.add_argument('--lookback',      default=5.0,    type=float)
    p.add_argument('--step',          default=1.5,    type=float)
    p.add_argument('--respawn-every', default=300,    type=int)
    p.add_argument('--resume',        action='store_true')
    p.add_argument('--preview',       action='store_true')
    args = p.parse_args()
    collect(args)