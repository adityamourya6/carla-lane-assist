"""
split_dataset.py
Creates two zip files from culane_carla:
  culane_carla_part1.zip — town01 files + list + config
  culane_carla_part2.zip — town04 files + laneseg_label_w16
"""
import os, zipfile, glob

SRC       = 'culane_carla'
FRAME_DIR = os.path.join(SRC, 'driver_100_30frame')
LABEL_DIR = os.path.join(SRC, 'laneseg_label_w16')
LIST_DIR  = os.path.join(SRC, 'list')
CFG_FILE  = os.path.join(SRC, 'clrnet_config_snippet.py')

all_files = sorted(os.listdir(FRAME_DIR))
town01    = [f for f in all_files if f.startswith('town01')]
town04    = [f for f in all_files if f.startswith('town04')]

print(f'Town01 files: {len(town01)}')
print(f'Town04 files: {len(town04)}')

def make_zip(zip_path, frame_files, include_meta=False):
    total = len(frame_files)
    print(f'\nCreating {zip_path}  ({total} frame files)...')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as zf:
        for i, fname in enumerate(frame_files):
            fpath = os.path.join(FRAME_DIR, fname)
            zf.write(fpath, os.path.join('culane_carla', 'driver_100_30frame', fname))
            if (i+1) % 5000 == 0:
                pct = 100*(i+1)/total
                mb  = os.path.getsize(zip_path)/1e6
                print(f'  {i+1:6d}/{total}  {pct:.0f}%  {mb:.0f} MB so far')

        if include_meta:
            # Add list/, laneseg_label_w16/, config to part1
            print('  Adding list/ ...')
            for f in glob.glob(os.path.join(LIST_DIR, '**', '*'), recursive=True):
                if os.path.isfile(f):
                    zf.write(f, os.path.relpath(f, os.path.dirname(SRC)))

            print('  Adding laneseg_label_w16/ ...')
            for f in glob.glob(os.path.join(LABEL_DIR, '**', '*'), recursive=True):
                if os.path.isfile(f):
                    zf.write(f, os.path.relpath(f, os.path.dirname(SRC)))

            if os.path.exists(CFG_FILE):
                zf.write(CFG_FILE, os.path.relpath(CFG_FILE, os.path.dirname(SRC)))

    size_gb = os.path.getsize(zip_path)/1e9
    print(f'Done: {zip_path}  ({size_gb:.2f} GB)')

# Part 1 — town01 frames + all metadata
make_zip('culane_carla_part1.zip', town01, include_meta=True)

# Part 2 — town04 frames only (metadata already in part1)
make_zip('culane_carla_part2.zip', town04, include_meta=False)

print('\nAll done!')
print('Upload both to Google Drive root.')
print('The notebook will extract both automatically.')