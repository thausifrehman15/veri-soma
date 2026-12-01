"""Unit tests for SOMA-Fuse: IMU/EKF integration, Small VLM client, 3-channel disagreement, shared hazard map, and PyTorch models."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class Go2SomaFuseTests(unittest.TestCase):
    def test_urdf_has_imu_link_and_ekf_yaml_is_valid(self):
        urdf_path = REPO_ROOT / "ros2_rviz" / "go2_robot.urdf"
        root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
        links = {el.attrib["name"] for el in root.findall("link")}
        joints = {el.attrib["name"] for el in root.findall("joint")}
        self.assertIn("imu_link", links)
        self.assertIn("imu_joint", joints)

        ekf_path = REPO_ROOT / "ros2_rviz" / "ekf_go2_params.yaml"
        cfg = yaml.safe_load(ekf_path.read_text(encoding="utf-8"))
        params = cfg["ekf_filter_node"]["ros__parameters"]
        self.assertTrue(params["two_d_mode"])
        self.assertTrue(params["publish_tf"])
        self.assertEqual(params["odom0"], "/go2/odom")
        self.assertEqual(params["imu0"], "/go2/imu")
        self.assertEqual(len(params["odom0_config"]), 15)
        self.assertEqual(len(params["imu0_config"]), 15)

        layout = json.loads((REPO_ROOT / "ros2_rviz" / "go2_foxglove_layout.json").read_text(encoding="utf-8"))
        self.assertTrue(layout["configById"]["3D!go2_slam"]["topics"]["/go2/vlm/markers"]["visible"])
        self.assertEqual(
            layout["configById"]["Image!go2_vlm_hud"]["imageMode"]["imageTopic"],
            "/go2/vlm/annotated_image/compressed",
        )

    def test_soma_hud_renderer_and_keyframe_retry_gate(self):
        try:
            import cv2
            from ros2_rviz.go2_vlm_node import render_soma_hud_bgr
        except ImportError:
            self.skipTest("ROS 2 Humble Python environment not sourced")

        from vlm.sensor_context import GeoStatus, IMUKeyframeGate, IMUStatus

        gate = IMUKeyframeGate(min_dist_m=0.80, periodic_refresh_sec=10.0)
        imu_ok = IMUStatus()
        # Uncommitted trigger allows retry if VLM cold-start times out
        self.assertTrue(gate.should_trigger((0.0, 0.0, 0.0), imu_ok, 1.0, commit=False))
        self.assertTrue(gate.should_trigger((0.0, 0.0, 0.0), imu_ok, 2.0, commit=False))
        gate.commit((0.0, 0.0, 0.0), 2.0)
        self.assertFalse(gate.should_trigger((0.0, 0.0, 0.0), imu_ok, 5.0, commit=False))
        # Periodic refresh fires while stationary after 10s
        self.assertTrue(gate.should_trigger((0.0, 0.0, 0.0), imu_ok, 12.5, commit=False))

        bgr = np.zeros((360, 640, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", bgr)
        self.assertTrue(ok)
        hud = render_soma_hud_bgr(
            buf.tobytes(),
            imu_ok,
            GeoStatus(frame="map", sectors_m={"front": 2.4}),
            None,
            {
                "scene_summary": "Lab corridor",
                "objects": [
                    {"label": "door", "state": "open", "x_norm": 0.25, "approx_dist_m": 2.1, "bbox_1000": [120, 140, 380, 820]},
                    {"label": "desk", "x_norm": 0.65, "approx_dist_m": 2.1},
                ],
                "floor_path": {
                    "polygon_normalized": [[0.15, 0.65], [0.85, 0.65], [0.92, 0.96], [0.08, 0.96]],
                    "polygon_holes_normalized": [[[0.45, 0.72], [0.55, 0.72], [0.55, 0.84], [0.45, 0.84]]],
                },
            },
            latency_ms=1450.0,
            model_name="qwen3-vl:2b",
            inferring=False,
        )
        self.assertIsNotNone(hud)
        self.assertEqual(hud.shape, (360, 640, 3))

        from ros2_rviz.go2_motion_worker import apply_go2_trot_deadband
        self.assertEqual(apply_go2_trot_deadband(0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertEqual(apply_go2_trot_deadband(0.10, 0.0, 0.0), (0.22, 0.0, 0.0))
        self.assertEqual(apply_go2_trot_deadband(0.0, 0.0, -0.20), (0.0, 0.0, -0.45))

    def test_sport_imu_to_ros_imu_conversion(self):
        try:
            from builtin_interfaces.msg import Time as BuiltinTime
            from ros2_rviz.go2_rviz_bridge import sport_imu_to_ros_imu
        except ImportError:
            self.skipTest("ROS 2 Humble Python environment not sourced")

        # Unitree quaternion order is [w, x, y, z]; 90 deg yaw -> w=cos(45), z=sin(45)
        s = math.sqrt(0.5)
        msg = sport_imu_to_ros_imu((s, 0.0, 0.0, s), (0.01, -0.02, 0.35), (0.1, 0.0, 9.81), BuiltinTime(sec=10, nanosec=0))
        self.assertEqual(msg.header.frame_id, "imu_link")
        self.assertAlmostEqual(msg.orientation.w, s, places=4)
        self.assertAlmostEqual(msg.orientation.z, s, places=4)
        self.assertAlmostEqual(msg.angular_velocity.z, 0.35, places=4)
        self.assertGreater(msg.orientation_covariance[0], 0.0)
        self.assertGreater(msg.angular_velocity_covariance[8], 0.0)

    def test_imu_stability_monitor_blur_tilt_and_slip(self):
        from vlm.sensor_context import IMUStabilityMonitor

        mon = IMUStabilityMonitor()
        # Calm standing
        st0 = mon.update((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.0, 0.0, 9.81), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertEqual(st0.posture_state, "level")
        self.assertFalse(st0.blur_gate_blocked)
        self.assertFalse(st0.slip_detected)

        # Rapid yaw turn -> blocks passive VLM blur gate
        st_blur = mon.update((0.0, 0.0, 0.2), (0.0, 0.0, 0.65), (0.0, 0.0, 9.81))
        self.assertTrue(st_blur.blur_gate_blocked)

        # Normal Teleop start/turn without physical jolt/tilt must NOT false-trigger floor slip
        st_ramp = mon.update((0.0, 0.0, 0.2), (0.0, 0.0, 0.35), (0.0, 0.0, 9.81), cmd_vel=(0.30, 0.0, 0.50), actual_vel=(0.10, 0.0, 0.15))
        self.assertFalse(st_ramp.slip_detected)

        # Releasing turn joystick (cmd_vel=0 while yaw is still decelerating with minor jerk) must NOT false-trigger slippery_floor
        for _ in range(4):
            st_stop = mon.update((0.02, 0.01, 0.2), (0.35, 0.0, 0.65), (0.0, 0.0, 9.81), cmd_vel=(0.0, 0.0, 0.0), actual_vel=(0.0, 0.0, 0.65))
        self.assertFalse(st_stop.slip_detected)

        # Sustained gait slip WITH physical disturbance (roll/pitch tilt >= 6.5 deg or jerk) -> true leg slip detected!
        for _ in range(3):
            st_slip = mon.update((math.radians(8.5), 0.0, 0.2), (0.35, 0.15, 0.05), (0.0, 0.0, 9.81), cmd_vel=(0.50, 0.0, 0.0), actual_vel=(0.08, 0.0, 0.0))
        self.assertTrue(st_slip.slip_detected)

        # Severe 26 deg roll -> unsafe_tilt
        st_tilt = mon.update((math.radians(26.0), 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 9.81))
        self.assertEqual(st_tilt.posture_state, "unsafe_tilt")

    def test_disagreement_engine_and_lidar_projection(self):
        from vlm.sensor_context import (
            CrossModalDisagreementEngine,
            GeometricUncertaintyMonitor,
            IMUStabilityMonitor,
            project_vlm_object_to_map,
        )

        imu_mon = IMUStabilityMonitor()
        geo_mon = GeometricUncertaintyMonitor()
        eng = CrossModalDisagreementEngine()

        imu_calm = imu_mon.update((0.0, 0.0, 0.0), (0.0, 0.0, 0.01), (0.0, 0.0, 9.81))
        # All-clear 4.5m scan in front
        ranges = [4.5] * 360
        geo_clear = geo_mon.update("map", (1.0, 2.0, 0.0), ranges)

        # Glass door: VLM sees glass_barrier at 1.4m while LiDAR reads 4.5m -> high disagreement!
        vlm_glass = {
            "confidence": 0.90,
            "hazards": [{"type": "glass_barrier", "x_norm": 0.5, "approx_dist_m": 1.4, "confidence": 0.90}],
            "objects": [],
        }
        res_glass = eng.evaluate(imu_calm, geo_clear, vlm_glass)
        self.assertEqual(res_glass.conflict_type, "vision_vs_lidar_hazard")
        self.assertGreaterEqual(res_glass.disagreement, 0.75)

        # Object centered (x_norm=0.5) with front LiDAR hit at 2.0m from robot at (1.0, 2.0, yaw=0)
        ranges_2m = [float("inf")] * 360
        ranges_2m[180] = 2.0
        mx, my, dm, src = project_vlm_object_to_map(0.5, 3.5, (1.0, 2.0, 0.0), ranges_2m)
        self.assertEqual(src, "lidar_fused")
        self.assertAlmostEqual(dm, 2.0, places=2)
        self.assertAlmostEqual(mx, 1.0 + 0.30 + 2.0, places=2)
        self.assertAlmostEqual(my, 2.0, places=2)

    def test_semantic_map_store_dedup_hazards_and_lookup(self):
        from vlm.semantic_map import SemanticMapStore

        with tempfile.TemporaryDirectory() as tmp:
            sem_yaml = Path(tmp) / "semantic_map.yaml"
            st_yaml = Path(tmp) / "stations.yaml"
            st_yaml.write_text(
                yaml.safe_dump({
                    "frame_id": "map",
                    "stations": {2: {"id": 2, "name": "lab_bench", "goal_pose": {"x": 5.0, "y": -2.0, "yaw": 0.5}}},
                }),
                encoding="utf-8",
            )
            store = SemanticMapStore(semantic_yaml_path=sem_yaml, stations_yaml_path=st_yaml)
            store.upsert_landmark("Red Chair", (3.0, 1.0), (1.0, 1.0), confidence=0.80, notes="office chair")
            store.upsert_landmark("red chair", (3.2, 1.1), (1.0, 1.0), confidence=0.88)
            self.assertEqual(len(store.landmarks), 1)
            self.assertEqual(store.landmarks[0]["observations"], 2)

            store.upsert_hazard_zone("slippery_floor", (2.0, 1.0), radius_m=0.6, source="imu_felt")
            store.save()

            reloaded = SemanticMapStore(semantic_yaml_path=sem_yaml, stations_yaml_path=st_yaml)
            self.assertIsNotNone(reloaded.find_goal("station 2"))
            g_chair = reloaded.find_goal("red chair")
            self.assertIsNotNone(g_chair)
            # Corridor from (1.0, 1.0) -> (3.0, 1.0) passes directly over hazard at (2.0, 1.0)!
            hits = reloaded.check_corridor_hazards((1.0, 1.0), (3.0, 1.0))
            self.assertEqual(len(hits), 1)
            self.assertEqual(reloaded.clear_hazards_near((2.0, 1.0)), 1)

            # Door open/closed transition + People tracking + Auto room-zone clustering
            from vlm.sensor_context import resolve_door_open_state

            self.assertEqual(resolve_door_open_state("door", "open", 0.5, 2.0, [2.0] * 360), "open")
            self.assertEqual(resolve_door_open_state("door", "", 0.5, 1.5, [4.0] * 360), "open")
            self.assertEqual(resolve_door_open_state("door", "", 0.5, 1.5, [1.5] * 360), "closed")

            d1 = reloaded.upsert_landmark("door", (4.0, 0.0), (1.0, 0.0), state="closed")
            self.assertEqual(d1["state"], "closed")
            d2 = reloaded.upsert_landmark("door", (4.05, 0.02), (1.0, 0.0), state="open")
            self.assertEqual(d2["state"], "open")
            self.assertEqual(d2["state_change"], "closed->open")

            # Person goes into .people list (not static furniture .landmarks)
            n_lm_before = len(reloaded.landmarks)
            p1 = reloaded.upsert_landmark("person", (2.5, -0.5), (1.0, 0.0), state="standing")
            self.assertEqual(p1["category"], "person")
            self.assertEqual(len(reloaded.landmarks), n_lm_before)
            self.assertEqual(len(reloaded.people), 1)

            # Sofa + TV within 3.2m auto-infers a lounge_area room zone
            reloaded.upsert_landmark("sofa", (-3.0, 4.0), (-1.0, 4.0))
            reloaded.upsert_landmark("tv", (-3.5, 4.5), (-1.0, 4.0))
            zones = reloaded.refresh_room_zones()
            self.assertTrue(any(z["zone_type"] == "lounge_area" for z in zones))
            self.assertIsNotNone(reloaded.find_goal("lounge"))

    def test_vlm_clients_and_fenced_json_parser(self):
        from vlm.vlm_client import VLMConfig, create_vlm_client, extract_json_object

        fenced = 'Here is the analysis:\n```json\n{"scene_summary": "corridor", "confidence": 0.9}\n```'
        self.assertEqual(extract_json_object(fenced)["scene_summary"], "corridor")

        img = np.zeros((120, 160, 3), dtype=np.uint8)
        mock_cli = create_vlm_client(VLMConfig(backend="mock"))
        r_mock = mock_cli.query(img, "sys", "go to the wooden desk")
        self.assertTrue(r_mock.ok)
        self.assertEqual(r_mock.parsed["action"], "navigate_landmark")

        captured = {}

        class _FakeResp:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._payload

        def fake_ollama_post(url, json=None, timeout=None):
            captured["ollama_url"] = url
            captured["ollama_json"] = json
            return _FakeResp({"message": {"content": '{"scene_summary":"ok","confidence":0.84}'}})

        ol = create_vlm_client(VLMConfig(backend="ollama", model="qwen3-vl:2b"), post_fn=fake_ollama_post)
        r_ol = ol.query(img, "sys", "usr")
        self.assertTrue(r_ol.ok)
        self.assertTrue(captured["ollama_url"].endswith("/api/chat"))
        self.assertEqual(len(captured["ollama_json"]["messages"][1]["images"]), 1)

        def fake_oai_post(url, json=None, headers=None, timeout=None):
            captured["oai_url"] = url
            captured["oai_headers"] = headers
            return _FakeResp({"choices": [{"message": {"content": '{"scene_summary":"oai_ok","confidence":0.91}'}}]})

        oa = create_vlm_client(VLMConfig(backend="openai", base_url="http://127.0.0.1:8000/v1", api_key="k"), post_fn=fake_oai_post)
        r_oa = oa.query(img, "sys", "usr")
        self.assertTrue(r_oa.ok)
        self.assertEqual(r_oa.parsed["scene_summary"], "oai_ok")
        self.assertEqual(captured["oai_headers"]["Authorization"], "Bearer k")

        # Verify onboard CUDA llama.cpp Qwen3-VL compact-array grounding + door overlap suppression + GrabCut floor path
        synth_bgr = np.full((360, 640, 3), 210, dtype=np.uint8)
        synth_bgr[200:, :] = (140, 145, 150)  # textured floor band for GrabCut seed
        synth_bgr[205::4, ::4] = (132, 138, 144)

        def fake_llama_cpp_post(url, json=None, headers=None, timeout=None):
            captured["llama_url"] = url
            captured["llama_payload"] = json
            raw_compact = (
                '[["open door",100,120,300,820],'
                '["closed door",150,140,290,800],'
                '["chair",650,450,850,820],'
                '["path",80,580,920,980]]'
            )
            return _FakeResp({"choices": [{"message": {"content": raw_compact}, "finish_reason": "stop"}]})

        lc = create_vlm_client(
            VLMConfig(backend="llama_cpp", base_url="http://127.0.0.1:8080", model="qwen3vl-2b", qwen3_profile="scene_path"),
            post_fn=fake_llama_cpp_post,
        )
        r_lc = lc.query(synth_bgr, "sys", "TELEMETRY_JSON: {}\nTASK: go to chair")
        self.assertTrue(r_lc.ok)
        self.assertEqual(r_lc.backend, "llama_cpp")
        self.assertTrue(captured["llama_url"].endswith("/v1/chat/completions"))
        self.assertIn("grammar", captured["llama_payload"])
        # Overlapping 2nd door is suppressed by non_overlapping_doors; first open door + chair remain
        labels_states = [(o["label"], o["state"]) for o in r_lc.parsed["objects"]]
        self.assertEqual(labels_states, [("door", "open"), ("chair", "none")])
        self.assertEqual(r_lc.parsed["objects"][0]["bbox_1000"], [100, 120, 300, 820])
        self.assertAlmostEqual(r_lc.parsed["objects"][0]["x_norm"], 0.20, places=3)
        self.assertEqual(r_lc.parsed["action"], "navigate_landmark")
        self.assertEqual(r_lc.parsed["target_label"], "chair")
        self.assertIn("floor_path", r_lc.parsed)
        self.assertGreaterEqual(len(r_lc.parsed["floor_path"]["polygon_1000"]), 3)

    def test_pytorch_cogfuse_rl_qlora_export_and_ablation_pipeline(self):
        from training.dataset_utils import generate_synthetic_episodes
        from training.evaluate_ablation import evaluate_baselines
        from training.export_vlm_dataset import export_vlm_sft_jsonl
        from training.train_cogfuse import train_cogfuse_model
        from training.train_oversight_rl import train_oversight_policy
        from vlm.cogfuse_model import SomaCognitiveEngine
        from vlm.sensor_context import GeoStatus, IMUStatus

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eps = generate_synthetic_episodes(num_episodes_per_scenario=2, steps_per_episode=15, save_dir=tmp_dir / "eps")
            wm_ckpt = tmp_dir / "cogfuse.pt"
            rl_ckpt = tmp_dir / "policy.pt"

            m1 = train_cogfuse_model(eps, epochs=4, batch_size=16, device="cpu", out_ckpt=wm_ckpt)
            self.assertTrue(wm_ckpt.exists())
            self.assertGreaterEqual(m1["val_risk_accuracy"], 0.5)

            m2 = train_oversight_policy(eps, epochs=4, batch_size=32, device="cpu", out_ckpt=rl_ckpt)
            self.assertTrue(rl_ckpt.exists())
            self.assertIn("val_mean_reward_cql_dqn", m2)

            # Verify SafetyShield always forces SAFE_HOLD on severe tilt even with neural checkpoints loaded
            engine = SomaCognitiveEngine(cogfuse_ckpt=wm_ckpt, policy_ckpt=rl_ckpt, device="cpu")
            unsafe_imu = IMUStatus(tilt_deg=27.0, posture_state="unsafe_tilt", u_imu=1.0)
            geo = GeoStatus(frame="map", sectors_m={"front": 3.0})
            dec = engine.step(unsafe_imu, None, geo, None)
            self.assertEqual(dec.action, "SAFE_HOLD")
            self.assertTrue(dec.shield_triggered)

            # QLoRA JSONL export check
            sft_stats = export_vlm_sft_jsonl(sorted((tmp_dir / "eps").rglob("episode.jsonl")), tmp_dir / "sft")
            self.assertGreater(sft_stats["total_keyframes"], 0)

            # Conference ablation comparison check
            ab = evaluate_baselines(eps, cogfuse_ckpt=wm_ckpt, policy_ckpt=rl_ckpt)
            self.assertLessEqual(ab["soma_fuse"]["safety_violation_rate"], ab["lidar_only"]["safety_violation_rate"])

    def test_anti_hallucination_lidar_filter_pathways_and_multi_obs_gate(self):
        from vlm.semantic_map import SemanticMapStore
        from vlm.sensor_context import detect_straight_pathway_from_scan, verify_and_filter_vlm_objects

        # Build synthetic 360-deg scan (-pi .. +pi, 1 deg step): parallel hallway walls at y = +/- 1.0m, open straight ahead > 6m
        n = 360
        angle_min = -math.pi
        angle_inc = (2.0 * math.pi) / n
        corridor_scan = []
        for i in range(n):
            ang = angle_min + i * angle_inc
            s = abs(math.sin(ang))
            # Parallel walls at |y| = 1.0m along x in [-2m, +5.5m]; open ahead around ang=0
            if s > 0.16:
                r = 1.0 / s
                corridor_scan.append(r if r <= 6.0 else float("inf"))
            else:
                corridor_scan.append(float("inf"))

        # 1. Straight office pathway detector finds forward hallway along yaw=0
        pw = detect_straight_pathway_from_scan(corridor_scan, (0.0, 0.0, 0.0), angle_min=angle_min, angle_inc=angle_inc)
        self.assertIsNotNone(pw)
        self.assertGreaterEqual(pw["length_m"], 4.0)
        self.assertAlmostEqual(pw["width_m"], 2.0, delta=0.35)
        self.assertAlmostEqual(pw["yaw_rad"], 0.0, delta=0.15)

        # 2. Anti-hallucination filter rejects furniture/closed-door in empty corridor center (x_norm=0.5 -> inf),
        #    rejects unknown labels & stacked x_norm duplicates, and keeps LiDAR-supported side chair
        raw_objs = [
            {"label": "chair", "x_norm": 0.50, "approx_dist_m": 2.0, "confidence": 0.92},       # empty air ahead -> REJECT
            {"label": "door", "state": "closed", "x_norm": 0.50, "approx_dist_m": 2.2, "confidence": 0.90},  # no wall ahead -> REJECT
            {"label": "poster_frame", "x_norm": 0.10, "approx_dist_m": 1.5, "confidence": 0.95},  # non-whitelist -> REJECT
            {"label": "cabinet", "x_norm": 0.05, "approx_dist_m": 1.8, "confidence": 0.93},    # left wall hit ~1.7m -> KEEP
            {"label": "table", "x_norm": 0.08, "approx_dist_m": 1.8, "confidence": 0.85},      # stacked duplicate x_norm -> NMS REJECT
        ]
        kept = verify_and_filter_vlm_objects(raw_objs, corridor_scan, angle_min=angle_min, angle_inc=angle_inc)
        self.assertEqual([o["label"] for o in kept], ["cabinet"])

        # Closed door on a continuous front wall at x = 2.2m is accepted
        wall_scan = list(corridor_scan)
        for i in range(n):
            ang = angle_min + i * angle_inc
            if abs(ang) < math.radians(30.0):
                wall_scan[i] = 2.2 / max(0.5, math.cos(ang))
        kept_door = verify_and_filter_vlm_objects(
            [{"label": "door", "state": "closed", "x_norm": 0.50, "approx_dist_m": 2.2, "confidence": 0.90}],
            wall_scan,
            angle_min=angle_min,
            angle_inc=angle_inc,
        )
        self.assertEqual(len(kept_door), 1)
        self.assertEqual(kept_door[0]["state"], "closed")

        # 3. Multi-observation confirmation gate (min_confirm_observations=2) + collinear pathway merging
        with tempfile.TemporaryDirectory() as tmp:
            sem_yaml = Path(tmp) / "sem.yaml"
            store = SemanticMapStore(semantic_yaml_path=sem_yaml, min_confirm_observations=2)

            # 1st sighting stays pending (not in store.landmarks)
            r1 = store.upsert_landmark("chair", (2.0, -0.8), (0.0, 0.0), confidence=0.88)
            self.assertTrue(r1.get("pending_confirmation"))
            self.assertEqual(len(store.landmarks), 0)

            # Conflicting label flip at exact same spot resets unstable hallucination
            r_flip = store.upsert_landmark("cabinet", (2.05, -0.82), (0.0, 0.0), confidence=0.86)
            self.assertTrue(r_flip.get("pending_confirmation"))
            self.assertEqual(len(store.landmarks), 0)

            # Two consistent sightings promote landmark to confirmed map
            r_ok = store.upsert_landmark("cabinet", (2.08, -0.80), (0.0, 0.0), confidence=0.90)
            self.assertFalse(r_ok.get("pending_confirmation", False))
            self.assertEqual(len(store.landmarks), 1)
            self.assertEqual(store.landmarks[0]["label"], "cabinet")
            self.assertEqual(store.landmarks[0]["observations"], 2)

            # Collinear straight pathway segments along a long 18m corridor merge & extend cleanly into 1 pathway
            store.upsert_pathway((0.3, 0.0), (6.5, 0.0), yaw_rad=0.0, length_m=6.2, width_m=2.0)
            store.upsert_pathway((5.0, 0.2), (11.2, 0.25), yaw_rad=0.05, length_m=6.2, width_m=2.0)
            store.upsert_pathway((10.5, 0.3), (17.0, 0.4), yaw_rad=0.04, length_m=6.5, width_m=2.0)
            self.assertEqual(len(store.pathways), 1)
            self.assertGreaterEqual(store.pathways[0]["length_m"], 16.0)
            self.assertIsNotNone(store.find_goal("go to corridor pathway"))

            # LiDAR-verified doors pin immediately (req_obs=1) even when min_confirm_observations=2, and track open<->closed
            d_open = store.upsert_landmark("door", (3.0, 1.0), (1.0, 1.0), state="open", confidence=0.88)
            self.assertFalse(d_open.get("pending_confirmation", False))
            self.assertEqual(d_open["state"], "open")
            d_closed = store.upsert_landmark("door", (4.2, 1.1), (1.0, 1.0), state="closed", confidence=0.88)
            self.assertEqual(d_closed["id"], d_open["id"])
            self.assertEqual(d_closed["state"], "closed")
            self.assertEqual(d_closed["state_change"], "open->closed")

    def test_static_vs_temporary_persistence_and_object_boxes(self):
        import time
        from vlm.semantic_map import SemanticMapStore, classify_object_persistence

        self.assertEqual(classify_object_persistence("table"), "static")
        self.assertEqual(classify_object_persistence("door"), "static")
        self.assertEqual(classify_object_persistence("chair"), "temporary")
        self.assertEqual(classify_object_persistence("person"), "dynamic")

        with tempfile.TemporaryDirectory() as tmp:
            sem_yaml = Path(tmp) / "sem.yaml"
            store = SemanticMapStore(semantic_yaml_path=sem_yaml, temp_ttl_sec=60.0)
            tbl = store.upsert_landmark("table", (2.0, 0.5), (0.0, 0.0))
            door = store.upsert_landmark("door", (4.0, 0.0), (0.0, 0.0), state="closed")
            chair = store.upsert_landmark("chair", (1.8, -0.6), (0.0, 0.0))
            self.assertEqual(tbl["persistence"], "static")
            self.assertEqual(door["persistence"], "static")
            self.assertEqual(chair["persistence"], "temporary")
            store.save()

            raw_yaml = yaml.safe_load(sem_yaml.read_text(encoding="utf-8"))
            self.assertEqual(len(raw_yaml["landmarks"]), 2)
            self.assertEqual(len(raw_yaml["temporary_landmarks"]), 1)

            # After TTL expires, temporary chair is pruned while constant table & door remain
            expired_ids = store.prune_expired_temporary(now_unix=time.time() + 120.0)
            self.assertEqual(expired_ids, [chair["id"]])
            remaining_labels = sorted(x["label"] for x in store.landmarks)
            self.assertEqual(remaining_labels, ["door", "table"])

        try:
            import cv2
            from ros2_rviz.go2_vlm_node import build_3d_bbox_wireframe_points, render_soma_hud_bgr
            from vlm.sensor_context import GeoStatus, IMUStatus
        except ImportError:
            self.skipTest("ROS 2 Humble Python environment not sourced")

        # 3D wireframe bounding box has exactly 12 edges = 24 vertices
        pts = build_3d_bbox_wireframe_points(1.0, 2.0, 0.4, 1.1, 0.7, 0.75)
        self.assertEqual(len(pts), 24)

        # 2D HUD draws boxes for table/chair/door, and does NOT draw boxes for people
        bgr = np.zeros((360, 640, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", bgr)
        self.assertTrue(ok)
        imu_ok = IMUStatus()
        geo_ok = GeoStatus(frame="map", sectors_m={"front": 2.5})
        hud_empty = render_soma_hud_bgr(buf.tobytes(), imu_ok, geo_ok, None, {"scene_summary": "x", "objects": []}, 100.0, "m", False)
        hud_person = render_soma_hud_bgr(
            buf.tobytes(), imu_ok, geo_ok, None,
            {"scene_summary": "x", "objects": [{"label": "person", "x_norm": 0.5, "approx_dist_m": 1.8, "bbox_1000": [300, 200, 700, 800]}]},
            100.0, "m", False,
        )
        hud_table = render_soma_hud_bgr(
            buf.tobytes(), imu_ok, geo_ok, None,
            {"scene_summary": "x", "objects": [{"label": "table", "x_norm": 0.5, "approx_dist_m": 1.8}]},
            100.0, "m", False,
        )
        self.assertTrue(np.array_equal(hud_empty, hud_person))
        self.assertFalse(np.array_equal(hud_empty, hud_table))


if __name__ == "__main__":
    unittest.main()
