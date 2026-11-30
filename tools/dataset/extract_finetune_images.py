"""Extract original JPEG messages into an independent image dataset, without re-encoding."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runtime/maintenance/extraction_deps'))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

SOURCE = Path('C:/Users/Maggie77/Desktop/VLM_Go2/datasets/20261128T144305_201568Z_run04_20min')
OUTPUT = Path('C:/Users/Maggie77/Desktop/VLM_Finetune_Data/run04_20min')
TOPIC = '/go2/camera/image_raw/full/compressed'


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def quality(jpeg):
    image = Image.open(io.BytesIO(jpeg)).convert('L')
    image.thumbnail((320, 180))
    array = np.array(image, dtype=np.float32)
    center = array[1:-1, 1:-1]
    lap = array[:-2, 1:-1] + array[2:, 1:-1] + array[1:-1, :-2] + array[1:-1, 2:] - 4 * center
    return round(float(lap.var()), 2), round(float(array.mean()), 2)


def contact_sheet(rows, destination, columns=5, thumb=(384, 216)):
    height = thumb[1] + 30
    count_rows = (len(rows) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * thumb[0], count_rows * height), '#162033')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    for index, row in enumerate(rows):
        image = Image.open(OUTPUT / row['image']).convert('RGB')
        image.thumbnail(thumb)
        x, y = (index % columns) * thumb[0], (index // columns) * height
        sheet.paste(image, (x, y))
        draw.text((x + 5, y + thumb[1] + 3),
                  f"{row['frame_index']:06d} | {float(row['video_pts_ns'])/1e9:.1f}s | Q{row['sharpness']}",
                  fill='white', font=font)
    sheet.save(destination, quality=92)


def main():
    if OUTPUT.exists():
        raise RuntimeError('Independent output folder already exists; do not overwrite it')
    OUTPUT.mkdir(parents=True)
    for name in ('images', 'metadata', 'contact_sheets', 'annotations', 'previews'):
        (OUTPUT / name).mkdir()
    with (SOURCE / 'derived_retry01/timestamps.csv').open() as stream:
        expected = list(csv.DictReader(stream))
    if len(expected) != 9015:
        raise RuntimeError('Unexpected camera frame count')
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    records, candidates = [], []
    next_second = 0
    started = time.monotonic()
    with Reader(SOURCE / 'bag') as reader:
        selected = [c for c in reader.connections if c.topic == TOPIC]
        if not selected:
            raise RuntimeError('Original SDK JPEG topic missing')
        for frame_index, (connection, receipt, raw) in enumerate(reader.messages(connections=selected)):
            msg = typestore.deserialize_cdr(raw, connection.msgtype)
            source_stamp = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
            source_row = expected[frame_index]
            if receipt != int(source_row['bag_receive_ns']) or source_stamp != int(source_row['header_stamp_ns']):
                raise RuntimeError('Camera frame/timestamp order mismatch')
            jpeg = msg.data.tobytes()
            with Image.open(io.BytesIO(jpeg)) as image:
                width, height = image.size
                if image.format != 'JPEG':
                    raise RuntimeError('Expected original JPEG')
            name = f'images/frame_{frame_index:06d}.jpg'
            (OUTPUT / name).write_bytes(jpeg)
            row = {'image':name, 'frame_index':frame_index, 'width':width, 'height':height,
                   'header_stamp_ns':str(source_stamp), 'bag_receive_ns':str(receipt),
                   'video_pts_ns':source_row['video_pts_ns'], 'frame_id':msg.header.frame_id,
                   'sha256':hashlib.sha256(jpeg).hexdigest(), 'source_topic':TOPIC,
                   'sharpness':'', 'brightness':''}
            if int(source_row['video_pts_ns']) >= next_second * 10**9:
                row['sharpness'], row['brightness'] = quality(jpeg)
                candidates.append(dict(row))
                next_second = int(source_row['video_pts_ns']) // 10**9 + 1
            records.append(row)
            if frame_index % 500 == 0:
                print(f'EXTRACTED {frame_index+1}/{len(expected)}', flush=True)
    if len(records) != len(expected):
        raise RuntimeError('Not all camera messages were extracted')
    for filename, rows in (('frames.csv', records), ('candidates_1hz.csv', candidates)):
        with (OUTPUT / 'metadata' / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(rows)
    # Broad visual overview: one reasonably sharp candidate per 20 second interval.
    overview = []
    for block in range(60):
        selected = [r for r in candidates if block*20 <= int(r['video_pts_ns'])/1e9 < (block+1)*20
                    and 25 < r['brightness'] < 230]
        if selected:
            overview.append(max(selected, key=lambda r:r['sharpness']))
    save(OUTPUT / 'metadata/overview_selection.json', overview)
    for start in range(0, len(overview), 20):
        contact_sheet(overview[start:start+20], OUTPUT / f'contact_sheets/overview_{start//20+1:02d}.jpg')
    save(OUTPUT / 'extraction_report.json', {
        'source':str(SOURCE), 'source_topic':TOPIC, 'images':len(records),
        'one_hz_candidates':len(candidates), 'original_sdk_jpeg_preserved':True,
        'reencoded':False, 'all_frame_timestamps_match_video_index':True,
        'duration_s':int(expected[-1]['video_pts_ns'])/1e9,
        'elapsed_s':round(time.monotonic()-started,1),
        'annotation_status':'pending visual selection and review',
        'camera_timestamp_note':'host receipt timestamp, not verified exposure time'})
    print('EXTRACTION_COMPLETE',len(records),'CANDIDATES',len(candidates),flush=True)


if __name__ == '__main__':
    main()
